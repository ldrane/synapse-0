"""Engine tests on a second domain (nginx access logs): cold start, hot path,
divergence heal to v2, and fail-safe fallback — fully offline with injected
synthesizer and oracle mocks."""
import json

import pytest
from pydantic import BaseModel, Field

from core.engine import SynapseEngine, SynapseFallbackError, crystallize
from core import registry
from examples.invoice_schema import Output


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

# Valid on 3+-part lines (cold start input A), schema-invalid on short lines
# (status 99 < ge=100) -> forces a Tier-0 failure on input B without an oracle.
SPECIAL_CODE = r'''import re

def parse_access_log(raw_text: str) -> dict:
    parts = raw_text.split()
    method = parts[0]
    status = int(parts[2]) if len(parts) > 2 else 99
    lat = re.search(r'(\d+)ms', raw_text)
    return {"status_code": status, "latency_ms": float(lat.group(1)) if lat else 0.0, "method": method, "is_error": status >= 500}
'''

POLICY_VIOLATION = "import os\n\ndef parse_access_log(raw_text: str) -> dict:\n    return {}\n"


def make_synth(responses):
    """Sequential synthesizer mock: consumes responses in order, repeats the last."""
    state = {"i": 0}

    def synth(raw_text, feedback=None):
        idx = min(state["i"], len(responses) - 1)
        state["i"] += 1
        return responses[idx]

    return synth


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


# ---------------------------------------------------------------------------
# 1. Cold start -> v1 + hot path
# ---------------------------------------------------------------------------

def test_cold_start_synthesizes_and_promotes_v1(tmp_path):
    engine = make_engine(tmp_path, synth=make_synth([GOOD_CODE]), oracle=lambda t: dict(TRUTH))
    res = engine.execute(LOG_LINE)

    assert res == TRUTH
    assert engine.live_version() == 1
    artifact = tmp_path / "artifacts" / "parse_access_log" / "pipeline_v1.py"
    assert artifact.exists()
    manifest = json.loads((tmp_path / "artifacts" / "parse_access_log" / "manifest.json").read_text())
    assert manifest["live_version"] == 1
    assert manifest["versions"]["1"]["reason"] == "cold-start synthesis"


def test_hot_path_is_zero_llm_after_cold_start(tmp_path):
    engine = make_engine(tmp_path, synth=make_synth([GOOD_CODE]), oracle=lambda t: dict(TRUTH))
    engine.execute(LOG_LINE)                       # cold start v1
    engine.sampler_.probability = lambda fp: 0.0   # sampler decides: no audit

    res = engine.execute(LOG_LINE)
    s = engine.telemetry_.summary()
    assert res == TRUTH
    assert s["fast_path_hits"] == 1                 # zero LLM calls
    assert s["shadow_audits_run"] == 0              # the oracle mock never ran
    assert s["estimated_tokens_saved"] == 0          # savings come from measured API usage; injected fakes report none, so 0.


# ---------------------------------------------------------------------------
# 2. Divergence -> auto-repair to v2 + silver case
# ---------------------------------------------------------------------------

def test_shadow_divergence_heals_to_v2_and_registers_silver(tmp_path):
    # v1 = buggy (is_error inverted), seeded as the live version.
    synth = make_synth([GOOD_CODE])                # heal fix
    engine = make_engine(tmp_path, synth=synth, oracle=lambda t: dict(TRUTH))
    seed_live_version(engine, BUGGY_CODE)

    res = engine.execute(LOG_LINE)                          # burn-in audit p=1.0

    assert res["is_error"] is False                         # healed + re-executed
    assert engine.live_version() == 2
    s = engine.telemetry_.summary()
    assert s["divergences_detected"] == 1
    assert s["heals_succeeded"] == 1

    # Silver case registered in the per-task vault...
    cases = engine.vault_.load()
    assert len(cases) == 1
    assert cases[0]["tier"] == "silver"
    assert cases[0]["expected"]["is_error"] is False
    # ...and it vetoes a future buggy patch (G2 regression):
    executor = engine._sandboxed_executor(BUGGY_CODE)
    failures = engine.vault_.run_all(executor)
    assert any("is_error" in f for f in failures)


# ---------------------------------------------------------------------------
# 3. Fail-safe routing
# ---------------------------------------------------------------------------

def test_heal_failure_serves_oracle_fallback(tmp_path):
    # v1 buggy (seeded); heal attempts always violate the AST policy.
    synth = make_synth([POLICY_VIOLATION])
    engine = make_engine(tmp_path, synth=synth, oracle=lambda t: dict(TRUTH))
    seed_live_version(engine, BUGGY_CODE)

    res = engine.execute(LOG_LINE)                          # divergence -> heal fails

    assert res == TRUTH                                     # ORACLE answer served
    s = engine.telemetry_.summary()
    assert s["fallback_served"] == 1
    assert s["heals_triggered"] == 1 and s["heals_succeeded"] == 0
    assert engine.live_version() == 1                        # pipeline not corrupted
    assert s["fast_path_hits"] == 0                          # zero savings, honest ledger


def test_heal_and_oracle_both_fail_raises_cleanly(tmp_path):
    # v1 is valid for the cold-start input but schema-invalid on short lines
    # (Tier-0 on input B, no oracle expected); heal fails and the oracle
    # answer is invalid -> honest raise, never a corrupt result.
    synth = make_synth([SPECIAL_CODE, POLICY_VIOLATION])
    # the cold start fetches truth, so the oracle answers input A correctly
    # and is invalid only on input B.
    bad_oracle = lambda t: dict(TRUTH) if t == LOG_LINE else {"status_code": 42}
    engine = make_engine(tmp_path, synth=synth, oracle=bad_oracle)

    engine.execute(LOG_LINE)                                 # cold start v1 on input A
    with pytest.raises(SynapseFallbackError, match="oracle"):
        engine.execute("GET /legacy")                        # Tier-0 -> heal fails -> fallback fails


def test_cold_start_total_failure_serves_oracle(tmp_path):
    engine = make_engine(tmp_path, synth=make_synth([POLICY_VIOLATION]),
                         oracle=lambda t: dict(TRUTH))
    res = engine.execute(LOG_LINE)

    assert res == TRUTH                        # oracle served on the very 1st request
    assert engine.live_version() is None       # nothing promoted
    assert engine.telemetry_.summary()["fallback_served"] == 1


# ---------------------------------------------------------------------------
# 4. Multi-task isolation
# ---------------------------------------------------------------------------

class Uptime(BaseModel):
    days: int = Field(gt=0)
    restarts: int = Field(ge=0)


def test_tasks_are_isolated(tmp_path):
    log_engine = make_engine(tmp_path, synth=make_synth([GOOD_CODE]),
                             oracle=lambda t: dict(TRUTH))
    uptime_engine = SynapseEngine(
        "uptime_parse", Uptime, "Parse uptime days and restart count.",
        root=str(tmp_path),
        synthesizer_fn=make_synth([r'''import re

def uptime_parse(raw_text: str) -> dict:
    d = re.search(r'(\d+) days', raw_text)
    r = re.search(r'(\d+) restarts', raw_text)
    return {"days": int(d.group(1)), "restarts": int(r.group(1)) if r else 0}
''']),
        oracle_fn=lambda t: {"days": 45, "restarts": 2},
        heal_strategy="rewrite",
    )

    assert log_engine.execute(LOG_LINE) == TRUTH
    assert uptime_engine.execute("uptime 45 days, 2 restarts") == {"days": 45, "restarts": 2}

    # Separate artifact namespaces, manifests and vaults:
    assert log_engine.live_version() == 1
    assert uptime_engine.live_version() == 1
    assert (tmp_path / "artifacts" / "parse_access_log" / "pipeline_v1.py").exists()
    assert (tmp_path / "artifacts" / "uptime_parse" / "pipeline_v1.py").exists()
    # the cold start stores its example in the task's
    # own vault, so the uptime vault may exist; isolation = no case ever crosses tasks.
    log_engine.vault_.add(LOG_LINE, TRUTH, tier="silver")
    assert (tmp_path / "vault_parse_access_log.json").exists()
    assert LOG_LINE in [c["input"] for c in log_engine.vault_.load()]
    assert LOG_LINE not in [c["input"] for c in uptime_engine.vault_.load()]
    assert "uptime 45 days, 2 restarts" not in [c["input"] for c in log_engine.vault_.load()]
    # Promoting one task never touches the other's manifest:
    registry.promote(GOOD_CODE, reason="manual", root=str(tmp_path),
                     artifacts_dir="artifacts/parse_access_log")
    assert uptime_engine.live_version() == 1  # unchanged


# ---------------------------------------------------------------------------
# 5. Decorator + schema-driven configuration
# ---------------------------------------------------------------------------

def test_crystallize_decorator_semantics(tmp_path):
    synth = make_synth([GOOD_CODE])

    @crystallize(schema=AccessLog, root=str(tmp_path), synthesizer_fn=synth,
                 oracle_fn=lambda t: dict(TRUTH), heal_strategy="rewrite")
    def parse_access_log(raw_text: str) -> dict:
        """Extract status, latency, method and error flag from a log line."""

    assert parse_access_log.engine.task_name == "parse_access_log"
    assert "log line" in parse_access_log.engine.task_description      # from docstring
    res = parse_access_log(LOG_LINE)
    assert res == TRUTH
    assert parse_access_log.engine.live_version() == 1


def test_occurrence_fields_inference_and_exclusion(tmp_path):
    engine = make_engine(tmp_path)
    assert engine.occurrence_fields == ["status_code", "latency_ms"]  # bool/str excluded

    engine2 = SynapseEngine(
        "parse_access_log", AccessLog, "d",
        root=str(tmp_path), exclude_fields=["latency_ms"],
        heal_strategy="rewrite",
    )
    assert engine2.occurrence_fields == ["status_code"]

    # Legacy invoice schema: auto-infer minus the derived total_net:
    invoice = SynapseEngine(
        "invoice_extractor", Output, "Extract invoice fields.",
        root=str(tmp_path), exclude_fields=["total_net"],
        heal_strategy="rewrite",
    )
    assert invoice.occurrence_fields == ["units", "unit_price", "discount_pct", "tax_pct"]


def test_prompts_are_schema_driven(tmp_path):
    engine = make_engine(tmp_path)
    synth_prompt = engine.build_synthesis_prompt(LOG_LINE)
    oracle_prompt = engine.build_oracle_prompt(LOG_LINE)

    assert "`parse_access_log(raw_text: str) -> dict`" in synth_prompt
    assert '"status_code": int  # HTTP status code' in synth_prompt
    assert '"latency_ms": float  # response latency in milliseconds' in oracle_prompt
    assert '"is_error": bool' in oracle_prompt
    assert "access log line" in synth_prompt          # task description present
