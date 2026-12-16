"""Derived fields are computed by the system, never by the oracle.

Regression: when the oracle extracts every semantic field correctly but
computes the derived total_net wrongly (ignoring tax), the fallback path used
to raise SynapseFallbackError and shadow_audit silently lost the Tier-2 lane
(fail-open on derived fields). The system now derives the field instead.
"""
import math
from types import SimpleNamespace

import pytest
from groq import RateLimitError

from core import auditor, engine as engine_mod
from core.engine import SynapseEngine, SynapseFallbackError
from examples.invoice_schema import Output

EVEN_TEXT = "Invoice 40 units at $120 each. Discount: 0%. Tax: 8%. Urgent: yes."
ODD_TEXT = "PO 45 containers @ $130.00 per unit. Tax: 12%. Urgent: no."

EVEN_ONLY_CODE = r'''import re

def invoice_regression(raw_text: str) -> dict:
    units_match = re.search(r'(\d+) units', raw_text)
    units = int(units_match.group(1)) if units_match else 0
    price_match = re.search(r'\$\s*(\d+(?:\.\d+)?)', raw_text)
    unit_price = float(price_match.group(1)) if price_match else 0.0
    discount_match = re.search(r'discount:\s*(\d+(?:\.\d+)?)\s*%', raw_text, re.IGNORECASE)
    discount_pct = float(discount_match.group(1)) if discount_match else 0.0
    tax_match = re.search(r'tax:\s*(\d+(?:\.\d+)?)\s*%', raw_text, re.IGNORECASE)
    tax_pct = float(tax_match.group(1)) if tax_match else 0.0
    urgent = bool(re.search(r'urgent:\s*yes', raw_text, re.IGNORECASE))
    total_net = units * unit_price * (1 - discount_pct / 100.0) * (1 + tax_pct / 100.0)
    return {"units": units, "unit_price": unit_price, "discount_pct": discount_pct, "tax_pct": tax_pct, "total_net": total_net, "urgent": urgent}
'''

POLICY_VIOLATION = "import os\n\ndef invoice_regression(raw_text: str) -> dict:\n    return {}\n"

# The oracle extracted every semantic field correctly but computed total_net
# wrong (45*130, without the 12% tax): exactly the live-crash pattern.
ORACLE_ODD_WRONG_TOTAL = {
    "units": 45, "unit_price": 130.0, "discount_pct": 0.0,
    "tax_pct": 12.0, "total_net": 5850.0, "urgent": False,
}


EVEN_TRUTH = {"units": 40, "unit_price": 120.0, "discount_pct": 0.0, "tax_pct": 8.0, "urgent": True}


def test_fallback_derives_instead_of_trusting_oracle_math(tmp_path):
    """Exact regression: the heal fails and the oracle computes the derived field
    wrong, derive recomputes it, and the fallback serves without crashing."""
    responses = [EVEN_ONLY_CODE, POLICY_VIOLATION]
    calls = {"n": 0}

    def synth(raw_text, feedback=None):
        idx = min(calls["n"], len(responses) - 1)
        calls["n"] += 1
        return responses[idx]

    engine = SynapseEngine(
        "invoice_regression", Output, "Extract invoice fields.",
        root=str(tmp_path), synthesizer_fn=synth,
        # The cold start checks v1 against oracle truth, so the oracle must
        # answer the EVEN input correctly; it still botches ODD's total.
        oracle_fn=lambda t: dict(ORACLE_ODD_WRONG_TOTAL) if t == ODD_TEXT else dict(EVEN_TRUTH),
        exclude_fields=["total_net"],
    )

    assert engine.execute(EVEN_TEXT)["units"] == 40        # cold start v1 (EVEN ok)
    res = engine.execute(ODD_TEXT)                          # Tier-0 -> heal fail -> fallback

    assert res["units"] == 45                               # the oracle's answer is served
    assert math.isclose(res["total_net"], 45 * 130.0 * 1.12, rel_tol=1e-9)  # derived by the system
    s = engine.telemetry_.summary()
    assert s["fallback_served"] == 1
    assert s["hard_failures"] == 0                          # no crash (regression)
    assert engine.live_version() == 1                       # pipeline not corrupted


def test_shadow_audit_derives_missing_total_and_declares_divergence():
    """Without derive, an oracle that omits the derived field fails open, so the
    real divergence (units 40 vs 45) is never declared and Tier-2 is dead for
    schemas with derived fields."""
    fast = {"units": 40, "unit_price": 120.0, "discount_pct": 0.0, "tax_pct": 8.0,
            "total_net": 5184.0, "urgent": True}
    oracle_raw = {"units": 45, "unit_price": 130.0, "discount_pct": 0.0,
                  "tax_pct": 12.0, "urgent": False}          # no total_net

    ok, res, reason = auditor.shadow_audit(
        "txt", fast, sample_rate=1.0,
        oracle_fn=lambda t: dict(oracle_raw), schema=Output,
    )
    assert ok is False                                       # divergence declared
    assert "units" in reason
    assert math.isclose(res["total_net"], 6552.000000000001, rel_tol=1e-9)  # derived by the system


def test_shadow_audit_wrong_oracle_total_does_not_pollute_diff():
    fast = {"units": 40, "unit_price": 120.0, "discount_pct": 0.0, "tax_pct": 8.0,
            "total_net": 5184.0, "urgent": True}
    oracle_raw = dict(ORACLE_ODD_WRONG_TOTAL)                # total_net mal, units diverge

    ok, res, reason = auditor.shadow_audit(
        "txt", fast, sample_rate=1.0,
        oracle_fn=lambda t: dict(oracle_raw), schema=Output,
    )
    assert ok is False
    assert "units" in reason
    assert "total_net" not in reason                         # derive fixed it: it does not pollute the diff


def test_derive_skipped_when_bases_missing_fail_open_preserved():
    ok, res, reason = auditor.shadow_audit(
        "txt", {"units": 1}, sample_rate=1.0,
        oracle_fn=lambda t: {"units": -3}, schema=Output,    # incomplete bases: no derivation
    )
    assert ok is True and res is None                        # fail-open preserved


def test_derived_fields_auto_excluded_from_occurrence(tmp_path):
    """A schema with derived fields but no exclude_fields made Tier-1 demand the
    literal occurrence of total_net in the text, which is impossible by
    definition. The engine now auto-excludes DERIVED_FIELDS."""
    from core.engine import SynapseEngine

    engine = SynapseEngine("invoice_auto", Output, "d", root=str(tmp_path))
    assert "total_net" not in engine.occurrence_fields
    assert engine.occurrence_fields == ["units", "unit_price", "discount_pct", "tax_pct"]

    # An explicit exclusion is still intersected in (redundant but valid):
    engine2 = SynapseEngine("invoice_auto2", Output, "d", root=str(tmp_path),
                            exclude_fields=["total_net", "units"])
    assert engine2.occurrence_fields == ["unit_price", "discount_pct", "tax_pct"]


def test_oracle_prompt_marks_derived_fields(tmp_path):
    engine = SynapseEngine("invoice_prompt_test", Output, "d", root=str(tmp_path))
    prompt = engine.build_oracle_prompt("x")
    assert "total_net" in prompt
    assert "computed by the system" in prompt                # the oracle is told it may omit it


def test_fallback_still_fails_closed_with_garbage_oracle(tmp_path):
    """derive cannot rescue a semantically invalid oracle: the engine stays
    fail-closed."""
    engine = SynapseEngine(
        "invoice_garbage", Output, "d",
        root=str(tmp_path),
        synthesizer_fn=lambda t, f=None: POLICY_VIOLATION,
        oracle_fn=lambda t: {"units": -3},
    )
    with pytest.raises(SynapseFallbackError, match="oracle"):
        engine.execute(EVEN_TEXT)                            # cold start and fallback both fail honestly


def test_rate_limit_retry_in_engine_chat(monkeypatch, tmp_path):
    """The engine tolerates provider rate limits (three attempts with backoff)."""
    monkeypatch.setattr(engine_mod.time, "sleep", lambda s: None)  # do not actually sleep
    calls = {"n": 0}

    class _FakeRateLimit(RateLimitError):
        def __init__(self):
            Exception.__init__(self, "fake rate limit")

    class FakeCompletions:
        def create(self, **kwargs):
            calls["n"] += 1
            if calls["n"] <= 2:
                raise _FakeRateLimit()
            return SimpleNamespace(choices=[SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(
                    content="```python\ndef x_task(raw_text):\n    return {}\n```"),
            )])

    class FakeClient:
        chat = SimpleNamespace(completions=FakeCompletions())

    class _Schema(Output.__class__):
        pass

    engine = SynapseEngine(
        "x_task", Output, "d", root=str(tmp_path), client=FakeClient(),
    )
    code = engine._synthesize("input", None, temperature=0.0)
    assert calls["n"] == 3                                   # two rate limits then success
    assert "def x_task" in code
