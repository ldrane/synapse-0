import contextlib
import json, math, os

from core._lock import file_lock

TIERS = ("gold", "silver")


class Vault:
    """Bipartite regression store: gold (human truth, immutable) + silver
    (oracle-confirmed, refinable). One instance per file path."""

    def __init__(self, path: str):
        self.path = path

    def load(self) -> list:
        if not os.path.exists(self.path):
            return []
        with open(self.path, encoding="utf-8") as f:
            cases = json.load(f)
        for case in cases:
            # Legacy migration: human-seeded cases predate the tier field.
            case.setdefault("tier", "gold")
        return cases

    def add(self, text: str, expected: dict, tier: str = "silver") -> dict:
        """Append (or refine) a regression case.

        gold  = human-seeded truth, immutable: an identical input can never be
                overwritten or re-tiered, not even by the runtime.
        silver= oracle-confirmed truth (shadow audit + reproducible heal).
                Refinable: a newer silver expectation replaces an older one.
        Returns the stored case."""
        if tier not in TIERS:
            raise ValueError(f"invalid tier: {tier!r} (allowed: {TIERS})")
        # Serialize load -> modify -> save across processes, so
        # concurrent writers never lose a regression case.
        with file_lock(f"{self.path}.lock"):
            cases = self.load()
            for i, case in enumerate(cases):
                if case["input"] == text:
                    if case["tier"] == "gold":
                        return case  # gold is immutable: refuse any overwrite
                    stored = {"input": text, "expected": expected, "tier": tier}
                    cases[i] = stored
                    self._save(cases)
                    return stored
            stored = {"input": text, "expected": expected, "tier": tier}
            cases.append(stored)
            self._save(cases)
            return stored

    def _save(self, cases: list):
        # Atomic write: tmp file next to the target, flush + fsync, then
        # os.replace. If serialization fails, the previous file stays intact,
        # no .tmp is left behind, and the exception still propagates.
        tmp = f"{self.path}.tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(cases, f, indent=2, ensure_ascii=False)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.path)
        except Exception:
            with contextlib.suppress(OSError):
                os.remove(tmp)
            raise

    @staticmethod
    def _matches(got: dict, expected: dict) -> bool:
        for k, v in expected.items():
            if k not in got:
                return False
            if isinstance(v, float):
                if not math.isclose(got[k], v, rel_tol=1e-6):
                    return False
            elif got[k] != v:
                return False
        return True

    def run_all(self, fn) -> list:
        """Replay every case (gold + silver) against `fn` (a callable
        `raw_text -> dict`; during healing it is a sandboxed closure from
        core.sandbox with a per-case timeout). Returns the failures (empty = ok)."""
        failures = []
        for i, case in enumerate(self.load()):
            try:
                got = fn(case["input"])
            except Exception as e:
                failures.append(f"Case #{i} raised {type(e).__name__}: {e}")
                continue
            if not self._matches(got, case["expected"]):
                failures.append(f"Case #{i}: expected {case['expected']}, got {got}")
        return failures
