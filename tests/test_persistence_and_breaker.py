"""Sampler state persistence (version-bound) and the quarantine
circuit-breaker (anti heal-storm). Fully offline, with mocks."""
import json

from pydantic import BaseModel, Field

from core import registry, sampler
from core.engine import SynapseEngine
from core.sampler import Sampler


class AccessLog(BaseModel):
    status_code: int = Field(ge=100, le=599, description="HTTP status code")
    latency_ms: float = Field(ge=0, description="response latency in milliseconds")
    method: str = Field(description="HTTP method, uppercase")
    is_error: bool = Field(description="true for status >= 500")


LOG_LINE = "GET /api/users 200 34ms"
TRUTH = {"status_code": 200, "latency_ms": 34.0, "method": "GET", "is_error": False}

GOOD_CODE = r'''import re

def parse_access_log(raw_text: str) -> dict:
    parts = raw_text.split()
    method = parts[0]
    status = int(parts[2])
    lat = re.search(r'(\d+)ms', raw_text)
    return {"status_code": status, "latency_ms": float(lat.group(1)) if lat else 0.0, "method": method, "is_error": status >= 500}
'''

BUGGY_CODE = r'''import re

def parse_access_log(raw_text: str) -> dict:
    parts = raw_text.split()
    method = parts[0]
    status = int(parts[2])
    lat = re.search(r'(\d+)ms', raw_text)
    return {"status_code": status, "latency_ms": float(lat.group(1)) if lat else 0.0, "method": method, "is_error": status < 500}
'''

POLICY_VIOLATION = "import os\n\ndef parse_access_log(raw_text: str) -> dict:\n    return {}\n"


def seed_live_version(engine, code):
    """Cold start refuses any candidate that disagrees with the oracle, so a
    buggy v1 cannot be synthesized. Tests that need a buggy live version (drift,
    a stale artifact) install it directly through the registry."""
    from core import registry as _registry
    return _registry.promote(code, reason="test seed", root=engine.root,
                             artifacts_dir=engine.artifacts_dir)


def make_engine(tmp_path, synth=None, oracle=None, **kw):
    return SynapseEngine(
        "parse_access_log",
        AccessLog,
        "Extract status, latency, method and error flag from an access log line.",
        root=str(tmp_path),
        synthesizer_fn=synth,
        oracle_fn=oracle,
        **kw,
        heal_strategy="rewrite",
    )


def _drive_to_steady_state(engine, text=LOG_LINE, n_audits=4):
    """Cold start plus n_audits clean shadow audits (p=1.0 during burn-in)."""
    engine.execute(text)
    for _ in range(n_audits):
        engine.execute(text)


def _state_file(tmp_path):
    return tmp_path / "artifacts" / "parse_access_log" / "sampler_state.json"


# ---------------------------------------------------------------------------
# Sampler persistence
# ---------------------------------------------------------------------------

def test_state_persists_and_restores_across_instances(tmp_path):
    engine_a = make_engine(tmp_path, synth=lambda t, f=None: GOOD_CODE,
                          oracle=lambda t: dict(TRUTH))
    _drive_to_steady_state(engine_a)

    fp = sampler.structural_fingerprint(LOG_LINE)
    assert engine_a.sampler_.probability(fp) < 1.0, "must pass burn-in"

    state = json.loads(_state_file(tmp_path).read_text())
    assert state["version"] == 1
    assert state["buckets"][fp]["n_verified"] >= 4

    # A new instance over the same directory: no re-burn-in.
    engine_b = make_engine(tmp_path, synth=lambda t, f=None: GOOD_CODE,
                          oracle=lambda t: dict(TRUTH))
    assert engine_b.sampler_.probability(fp) < 1.0, "steady state restored"
    assert not engine_b.sampler_.heal_cooldown_active(fp)


def test_state_discarded_on_version_change(tmp_path):
    engine = make_engine(tmp_path, synth=lambda t, f=None: GOOD_CODE,
                         oracle=lambda t: dict(TRUTH))
    _drive_to_steady_state(engine)
    fp = sampler.structural_fingerprint(LOG_LINE)
    assert engine.sampler_.probability(fp) < 1.0

    registry.promote(GOOD_CODE + "\n", reason="v2 manual",
                     root=str(tmp_path),
                     artifacts_dir="artifacts/parse_access_log")

    assert engine.live_version() == 2
    assert engine.sampler_.probability(fp) == 1.0, "trust does not survive a promote"
    state = json.loads(_state_file(tmp_path).read_text())
    assert state["version"] == 2
    assert state["buckets"] == {}


def test_other_tasks_promote_does_not_reset_sampler(tmp_path):
    """Cross-task isolation: promoting another task does not touch this one's state."""
    engine = make_engine(tmp_path, synth=lambda t, f=None: GOOD_CODE,
                         oracle=lambda t: dict(TRUTH))
    _drive_to_steady_state(engine)
    fp = sampler.structural_fingerprint(LOG_LINE)
    p_before = engine.sampler_.probability(fp)
    assert p_before < 1.0

    registry.promote("def other_task(raw_text):\n    return {}\n",
                     reason="another task", root=str(tmp_path),
                     artifacts_dir="artifacts/other_task")

    assert engine.sampler_.probability(fp) == p_before, "state intact"


def test_corrupt_state_file_fails_open(tmp_path):
    engine = make_engine(tmp_path, synth=lambda t, f=None: GOOD_CODE,
                         oracle=lambda t: dict(TRUTH))
    engine.execute(LOG_LINE)  # v1 exists
    _state_file(tmp_path).write_text("{corrupted json!!")

    engine_b = make_engine(tmp_path)  # boot with a corrupt file: no crash
    fp = sampler.structural_fingerprint(LOG_LINE)
    assert engine_b.sampler_.probability(fp) == 1.0  # clean state


def test_sprt_params_mismatch_discards_state(tmp_path):
    engine = make_engine(tmp_path, synth=lambda t, f=None: GOOD_CODE,
                         oracle=lambda t: dict(TRUTH))
    _drive_to_steady_state(engine)
    fp = sampler.structural_fingerprint(LOG_LINE)
    assert engine.sampler_.probability(fp) < 1.0

    # A new instance with a different statistical regime: old evidence is not mixed in.
    engine_b = make_engine(
        tmp_path, synth=lambda t, f=None: GOOD_CODE, oracle=lambda t: dict(TRUTH),
        sampler_obj=Sampler(p1=0.05),
    )
    assert engine_b.sampler_.probability(fp) == 1.0


def test_persistence_roundtrips_all_bucket_fields(tmp_path):
    path = str(tmp_path / "state.json")
    s = Sampler()
    s.attach_state(path, version=1)
    s.observe_clean("fp")
    s.observe_divergence("fp")
    s.observe_divergence("fp")            # -> quarantined
    s.set_heal_cooldown("fp", 3)

    restored = Sampler()
    assert restored.load(path, version=1) is True
    st = restored.status()["fp"]
    assert st["n_verified"] == 1
    assert st["quarantined"] is True
    assert restored.is_quarantined("fp")
    assert restored.heal_cooldown_active("fp")
    restored.decrement_heal_cooldown("fp")
    restored.decrement_heal_cooldown("fp")
    restored.decrement_heal_cooldown("fp")
    assert not restored.heal_cooldown_active("fp")


# ---------------------------------------------------------------------------
# Circuit-breaker (anti heal-storm)
# ---------------------------------------------------------------------------

def test_breaker_fast_failover_and_retry_on_k_plus_one(tmp_path):
    # the buggy v1 is seeded, so synthesis calls start at the heal.
    responses = [POLICY_VIOLATION, POLICY_VIOLATION, POLICY_VIOLATION, GOOD_CODE]
    calls = {"n": 0}

    def synth(raw_text, feedback=None):
        idx = min(calls["n"], len(responses) - 1)
        calls["n"] += 1
        return responses[idx]

    engine = make_engine(tmp_path, synth=synth, oracle=lambda t: dict(TRUTH),
                         heal_cooldown_k=2)
    fp = sampler.structural_fingerprint(LOG_LINE)

    # 1) Buggy v1 seeded as the live version.
    seed_live_version(engine, BUGGY_CODE)

    # 2) Divergence -> heal fails (3 attempts) -> cooldown armed + fallback.
    assert engine.execute(LOG_LINE)["is_error"] is False
    assert calls["n"] == 3
    assert engine.sampler_.heal_cooldown_active(fp)

    # 3-4) The next K=2 calls: fast-failover with zero synthesis.
    assert engine.execute(LOG_LINE)["is_error"] is False
    assert engine.execute(LOG_LINE)["is_error"] is False
    assert calls["n"] == 3, "the synthesizer was not invoked during the cooldown"

    s = engine.telemetry_.summary()
    assert s["fallback_served"] == 3
    assert s["heals_triggered"] == 1

    # 5) Call K+1: cooldown expired -> retries the heal (success -> v2).
    assert engine.execute(LOG_LINE)["is_error"] is False
    assert calls["n"] == 4, "K+1 retries the heal with the synthesizer"
    assert engine.live_version() == 2

    s = engine.telemetry_.summary()
    assert s["fallback_served"] == 3          # the successful heal serves no fallback
    assert s["heals_triggered"] == 2 and s["heals_succeeded"] == 1

    # The cooldown ended with the version reset; the silver case is registered.
    assert not engine.sampler_.heal_cooldown_active(fp)
    cases = engine.vault_.load()
    assert any(c["tier"] == "silver" for c in cases)

    # 6) Post-heal: a clean audit on v2 (sampler fresh after the reset).
    assert engine.execute(LOG_LINE)["is_error"] is False
    assert engine.sampler_.status()[fp]["quarantined"] is False


def test_version_change_clears_stale_quarantine_and_llr(tmp_path):
    """The engine's sampler always resets when its own version changes, so no
    quarantine or accumulated LLR survives across versions."""
    engine = make_engine(tmp_path)
    fp = "fp_manual"

    engine.sampler_.observe_divergence(fp)
    assert engine.sampler_.observe_divergence(fp) is True   # quarantined
    assert engine.sampler_.is_quarantined(fp)

    registry.promote(GOOD_CODE, reason="cold via promote", root=str(tmp_path),
                     artifacts_dir="artifacts/parse_access_log")

    assert engine.sampler_.status() == {}, "no trust survives a promote"
    state = json.loads(_state_file(tmp_path).read_text())
    assert state["version"] == 1 and state["buckets"] == {}
