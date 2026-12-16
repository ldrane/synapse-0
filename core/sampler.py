"""SYNAPSE-0 sampler: structural fingerprinting + adaptive per-bucket sampling
+ Wald SPRT drift detection (CUSUM-clamped) + optional persistent state.

Design:
- Fingerprint = bag of structural markers (order-independent): tolerant to
  sentence-level noise, sensitive to layout, price shapes and negation.
- Sampling: burn-in at p=1.0, then p = max(p_floor, p_init * decay^(n_verified
  - burn_in_n)). Unknown or quarantined buckets always sample at 1.0.
- SPRT: cumulative LLR between H0 (divergence rate p0) and H1 (drift rate
  p1), clamped at 0 (CUSUM-style: health earns no credit) so a regime change
  trips the alarm after exactly ceil(A / ln(p1/p0)) divergences regardless
  of how many clean audits preceded them.
- Heal cooldown: per-bucket circuit-breaker counter set by the
  engine after a failed heal; while active the engine fast-fails-over to the
  oracle instead of re-running the expensive synthesis loop (anti heal-storm).
- Persistence: optional atomic state file bound to the live
  artifact version. `load()` restores only when the file's version and the
  SPRT parameters match (evidence from another statistical regime is
  discarded, never mixed). Mutations auto-persist once `attach_state()` has
  bound the sampler to a path+version; any corruption fails open to a clean
  state, never a crash at boot.
"""
import hashlib
import json
import math
import os
import re
from datetime import datetime, timezone

_DECIMAL = re.compile(r"\d+\.\d+")
_DIGITS = re.compile(r"\d+")
_NEGATION = re.compile(r"\b(?:not|no|never)\b")
_WORDS = re.compile(r"[a-z]+")
_PCT = re.compile(r"D%")
_PRICE_DECIMAL = re.compile(r"\$D\.D")
_PRICE_INT = re.compile(r"\$D\b")
_MARKERS = ("#", "$", "@", "%", ":", "-", "D.D", "NEG")

FINGERPRINT_VERSION = 2

# Ordered layout skeleton (D7): token classes of the input's start, so two
# formats that share marker flags but differ in layout hash apart.
_SKELETON_TOKEN = re.compile(
    r"<[^>]*>|(?P<dec>\d+\.\d+)|(?P<int>\d+)|(?P<word>[A-Za-z]+)|(?P<other>[^\s])"
)
_SKELETON_TAGNAME = re.compile(r"</?\s*([A-Za-z0-9:_-]+)")
_SKELETON_CHARS = 200
_SKELETON_CLASSES = 16


def _layout_skeleton(raw_text: str) -> str:
    """Ordered token-class skeleton of the first `_SKELETON_CHARS` characters:
    HTML/XML tags (`T:<name>`), words (`W`), decimals (`F`), integers (`D`) and
    any other non-space char (the char itself). Consecutive identical classes
    collapse; only the first `_SKELETON_CLASSES` are kept."""
    classes: list[str] = []
    for match in _SKELETON_TOKEN.finditer(raw_text[:_SKELETON_CHARS]):
        group = match.lastgroup
        if group == "dec":
            cls = "F"
        elif group == "int":
            cls = "D"
        elif group == "word":
            cls = "W"
        elif group == "other":
            cls = match.group(0)
        else:
            tag = _SKELETON_TAGNAME.match(match.group(0))
            cls = f"T:{tag.group(1).lower()}" if tag else "T:"
        if classes and classes[-1] == cls:
            continue
        classes.append(cls)
        if len(classes) == _SKELETON_CLASSES:
            break
    return ",".join(classes)


def structural_fingerprint(raw_text: str) -> str:
    """Deterministic structural signature of the input layout.

    Same template + different values -> same bucket (Order #302 vs #303);
    different layout -> different bucket (Record #9482). Negations are
    preserved (NEG) so 'urgent' vs 'NOT URGENT' never share a bucket. The
    ordered skeleton of the input's start separates formats that share the
    same marker flags (D7)."""
    t = raw_text.lower()
    t = _DECIMAL.sub("D.D", t)
    t = _DIGITS.sub("D", t)
    t = _NEGATION.sub("NEG", t)
    t = _WORDS.sub("W", t)

    features = set()
    for marker in _MARKERS:
        if marker in t:
            features.add(marker)
    if _PRICE_DECIMAL.search(t):
        features.add("$D.D")
    elif _PRICE_INT.search(t):
        features.add("$D")
    n_pct = len(_PCT.findall(t))
    features.add(f"pct={min(n_pct, 3)}")
    features.add("multiline" if "\n" in raw_text else "singleline")

    canonical = "|".join(sorted(features)) + "|skel:" + _layout_skeleton(raw_text)
    return hashlib.sha1(canonical.encode("utf-8")).hexdigest()[:8]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _atomic_write_json(path: str, payload: dict) -> None:
    """Atomic persist (tmp + fsync + os.replace) — registry-compatible."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class _Bucket:
    __slots__ = ("n_verified", "llr", "quarantined", "heal_cooldown_remaining")

    def __init__(self):
        self.n_verified = 0
        self.llr = 0.0
        self.quarantined = False
        self.heal_cooldown_remaining = 0


class Sampler:
    """Adaptive per-bucket sampling policy + Wald SPRT drift detector."""

    def __init__(
        self,
        *,
        burn_in_n: int = 3,
        p_init: float = 1.0,
        p_floor: float = 0.01,
        decay: float = 0.5,
        p0: float = 0.005,
        p1: float = 0.10,
        alpha: float = 0.01,
        beta: float = 0.01,
        state_path: str | None = None,
    ):
        if not 0.0 < p0 < p1 < 1.0:
            raise ValueError("SPRT requires 0 < p0 < p1 < 1")
        if not 0.0 < decay < 1.0:
            raise ValueError("decay must be in (0, 1)")
        self.burn_in_n = burn_in_n
        self.p_init = p_init
        self.p_floor = p_floor
        self.decay = decay
        self.p0 = p0
        self.p1 = p1
        self.alpha = alpha
        self.beta = beta
        self.threshold_drift = math.log((1 - beta) / alpha)    # A = ln((1-β)/α)
        self.threshold_healthy = math.log(beta / (1 - alpha))   # B = ln(β/(1-α))
        self._llr_clean = math.log((1 - p1) / (1 - p0))
        self._llr_divergent = math.log(p1 / p0)
        self._buckets: dict[str, _Bucket] = {}
        # Persistence binding (engine attaches explicitly with a live version).
        self._state_path: str | None = state_path
        self._state_version: int | None = None

    # -- sampling policy ---------------------------------------------------

    def _bucket(self, fp: str) -> _Bucket:
        return self._buckets.setdefault(fp, _Bucket())

    def probability(self, fp: str) -> float:
        """Current sampling probability for a bucket: 1.0 while unknown,
        quarantined or in burn-in; exponential decay to p_floor afterwards."""
        b = self._buckets.get(fp)
        if b is None or b.quarantined or b.n_verified < self.burn_in_n:
            return 1.0
        return max(
            self.p_floor,
            self.p_init * (self.decay ** (b.n_verified - self.burn_in_n)),
        )

    # -- SPRT --------------------------------------------------------------

    def observe_clean(self, fp: str) -> None:
        """A shadow audit confirmed the fast path. Advances the decay and
        adds its LLR evidence, clamped at 0 (health earns no credit)."""
        b = self._bucket(fp)
        if b.quarantined:
            return  # quarantine only lifts via version-change reset
        b.n_verified += 1
        b.llr = max(0.0, b.llr + self._llr_clean)
        self._autosave()

    def observe_divergence(self, fp: str) -> bool:
        """A shadow audit found a semantic divergence. Accumulates LLR;
        declares drift (quarantine) when the SPRT crosses threshold A.
        Returns the (possibly new) quarantine state."""
        b = self._bucket(fp)
        if not b.quarantined:
            b.llr += self._llr_divergent
            if b.llr >= self.threshold_drift:
                b.quarantined = True
        self._autosave()
        return b.quarantined

    def is_quarantined(self, fp: str) -> bool:
        b = self._buckets.get(fp)
        return b is not None and b.quarantined

    # -- heal cooldown (circuit breaker) -------------------------------------

    def set_heal_cooldown(self, fp: str, k: int) -> None:
        """Arm the anti-heal-storm breaker: the engine will fast-fail-over
        to the oracle for the next k failing requests of this bucket."""
        self._bucket(fp).heal_cooldown_remaining = k
        self._autosave()

    def heal_cooldown_active(self, fp: str) -> bool:
        b = self._buckets.get(fp)
        return b is not None and b.heal_cooldown_remaining > 0

    def decrement_heal_cooldown(self, fp: str) -> None:
        b = self._buckets.get(fp)
        if b is not None and b.heal_cooldown_remaining > 0:
            b.heal_cooldown_remaining -= 1
            self._autosave()

    def forget(self, fp: str) -> None:
        """Drop one bucket's evidence; a fingerprint returns to burn-in.
        Unknown fingerprints are a no-op (nothing to forget)."""
        self._buckets.pop(fp, None)
        self._autosave()

    # -- persistence ---------------------------------------------------------

    def attach_state(self, path: str, version: int | None) -> None:
        """Bind to a persistent state file under `version` and persist
        immediately (restored or clean state under this version)."""
        self._state_path = path
        self._state_version = version
        self.save(path, version)

    def detach_state(self) -> None:
        """Unbind persistence (used before a version-change reset so no
        pointless intermediate write happens under the old version)."""
        self._state_path = None
        self._state_version = None

    def save(self, path: str | None = None, version: int | None = None) -> None:
        """Atomic persist of the bucket state bound to an artifact version."""
        path = path if path is not None else self._state_path
        if path is None:
            return
        payload = {
            "version": version,
            "fingerprint_version": FINGERPRINT_VERSION,
            "saved_at_utc": _utc_now(),
            "sprt": {"p0": self.p0, "p1": self.p1, "alpha": self.alpha, "beta": self.beta},
            "buckets": {
                fp: {
                    "n_verified": b.n_verified,
                    "llr": b.llr,
                    "quarantined": b.quarantined,
                    "heal_cooldown_remaining": b.heal_cooldown_remaining,
                }
                for fp, b in self._buckets.items()
            },
        }
        _atomic_write_json(path, payload)

    def load(self, path: str | None = None, version: int | None = None) -> bool:
        """Restore bucket state. True only when the file exists, its version
        matches and the SPRT parameters match (evidence from another
        statistical regime is discarded). Corruption/mismatch -> clean state,
        never a crash. Does not bind persistence; call attach_state() after."""
        path = path if path is not None else self._state_path
        if path is None or not os.path.exists(path):
            return False
        try:
            with open(path, encoding="utf-8") as f:
                payload = json.load(f)
            if payload.get("version") != version:
                self.reset()
                return False
            if payload.get("fingerprint_version") != FINGERPRINT_VERSION:
                # State written by an older fingerprint: buckets are not
                # comparable, so the evidence is discarded (clean state).
                self.reset()
                return False
            sprt = payload.get("sprt") or {}
            if {k: sprt.get(k) for k in ("p0", "p1", "alpha", "beta")} != {
                "p0": self.p0, "p1": self.p1, "alpha": self.alpha, "beta": self.beta,
            }:
                self.reset()
                return False
            buckets = {}
            for fp, st in (payload.get("buckets") or {}).items():
                b = _Bucket()
                b.n_verified = int(st.get("n_verified", 0))
                b.llr = float(st.get("llr", 0.0))
                b.quarantined = bool(st.get("quarantined", False))
                b.heal_cooldown_remaining = int(st.get("heal_cooldown_remaining", 0))
                buckets[fp] = b
            self._buckets = buckets
            return True
        except (json.JSONDecodeError, ValueError, TypeError, OSError):
            self.reset()
            return False

    def _autosave(self) -> None:
        if self._state_path is not None and self._state_version is not None:
            self.save(self._state_path, self._state_version)

    # -- lifecycle -----------------------------------------------------------

    def reset(self) -> None:
        """Drop all bucket state. Semantics: trust never survives a version
        change. Auto-persists the clean state when bound to a file."""
        self._buckets.clear()
        self._autosave()

    def status(self) -> dict:
        return {
            fp: {
                "n_verified": b.n_verified,
                "llr": round(b.llr, 4),
                "quarantined": b.quarantined,
                "heal_cooldown_remaining": b.heal_cooldown_remaining,
            }
            for fp, b in self._buckets.items()
        }
