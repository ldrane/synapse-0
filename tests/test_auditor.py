"""Auditor tests: Tier-1 occurrence contract, Tier-2 shadow audit (mocked
oracle), and the end-to-end negation heal without a hardcoded check."""

import pytest
from pydantic import ValidationError

from core import auditor
from examples.invoice_schema import Output

INVOICE_FIELDS = ("units", "unit_price", "discount_pct", "tax_pct")

RAW = (
    "Record #9482 - 40 graphite pallets at $120 each. "
    "Applied discount: 5%. Regional tax: 18%. Ship urgent."
)


def make_output(**over):
    base = dict(units=40, unit_price=120.0, discount_pct=5.0, tax_pct=18.0, urgent=True)
    base.update(over)
    base.setdefault(
        "total_net",
        base["units"] * base["unit_price"]
        * (1 - base["discount_pct"] / 100) * (1 + base["tax_pct"] / 100),
    )
    return Output(**base)


# ---------------------------------------------------------------------------
# Tier-0: arithmetic contract (schemas.py)
# ---------------------------------------------------------------------------

def test_schema_arithmetic_contract_rejects_inconsistent_total():
    with pytest.raises(ValidationError, match="domain contract"):
        Output(units=40, unit_price=120.0, discount_pct=5.0, tax_pct=18.0,
               total_net=9999.0, urgent=True)


# ---------------------------------------------------------------------------
# Tier-1: numeric occurrence contract (core/auditor.py)
# ---------------------------------------------------------------------------

def test_occurrence_accepts_correct_extraction():
    assert auditor.check_occurrence(RAW, make_output(), fields=INVOICE_FIELDS) == []


def test_occurrence_catches_truncated_units():
    """The regex extracts '4' instead of '40': type-valid and arithmetically
    consistent (the helper recomputes total_net), but '4' does not occur in the text."""
    out = make_output(units=4)
    violations = auditor.check_occurrence(RAW, out, fields=INVOICE_FIELDS)
    assert any(v.startswith("units=4") for v in violations)


def test_occurrence_catches_truncated_price():
    out = make_output(unit_price=12.0)
    violations = auditor.check_occurrence(RAW, out, fields=INVOICE_FIELDS)
    assert any(v.startswith("unit_price=12.0") for v in violations)


def test_occurrence_exempts_zero_pct_from_absence():
    out = make_output(discount_pct=0.0)
    assert auditor.check_occurrence(RAW, out, fields=INVOICE_FIELDS) == []


def test_occurrence_catches_nonzero_pct_not_in_text():
    out = make_output(discount_pct=7.0)
    violations = auditor.check_occurrence(RAW, out, fields=INVOICE_FIELDS)
    assert any(v.startswith("discount_pct=7.0") for v in violations)


def test_occurrence_matches_decimal_with_trailing_zeros():
    raw = "120 steel rods @ $15.50 per unit. Tax: 8%."
    out = make_output(units=120, unit_price=15.5, discount_pct=0.0, tax_pct=8.0, urgent=False)
    assert auditor.check_occurrence(raw, out, fields=INVOICE_FIELDS) == []


def test_occurrence_rejects_digits_inside_larger_numbers():
    # '85' lives inside '#985': it must not count as an occurrence.
    raw = "Order #985: a few items at $9 each."
    out = make_output(units=85, unit_price=9.0, discount_pct=0.0, tax_pct=0.0, urgent=False)
    violations = auditor.check_occurrence(raw, out, fields=INVOICE_FIELDS)
    assert any(v.startswith("units=85") for v in violations)


# ---------------------------------------------------------------------------
# Tier-2: shadow audit (injected oracle, no network)
# ---------------------------------------------------------------------------

def _truth(**over):
    base = dict(units=40, unit_price=120.0, discount_pct=5.0, tax_pct=18.0,
                total_net=5380.8, urgent=True)
    base.update(over)
    return base


def test_shadow_not_sampled_when_rate_zero():
    calls = []

    def oracle(t):
        calls.append(t)
        return {}

    ok, res, reason = auditor.shadow_audit(RAW, {"units": 1}, sample_rate=0.0, oracle_fn=oracle, schema=Output)
    assert ok is True and res is None and reason is None
    assert calls == []


def test_shadow_match_returns_ok_with_float_tolerance():
    truth = _truth()
    fast = _truth(total_net=5380.7999999999)
    ok, res, reason = auditor.shadow_audit(RAW, fast, sample_rate=1.0, schema=Output,
                                           oracle_fn=lambda t: truth)
    assert ok is True and res is None and reason is None


def test_shadow_detects_semantic_divergence_on_bool():
    truth = _truth(urgent=False)
    fast = _truth(urgent=True)
    ok, res, reason = auditor.shadow_audit(RAW, fast, sample_rate=1.0, schema=Output,
                                           oracle_fn=lambda t: truth)
    assert ok is False
    assert res is not None and res["urgent"] is False
    assert "urgent" in reason


def test_shadow_detects_divergence_on_numbers():
    truth = _truth(units=40)
    fast = _truth(units=4, total_net=538.08)
    ok, res, reason = auditor.shadow_audit(RAW, fast, sample_rate=1.0, schema=Output,
                                           oracle_fn=lambda t: truth)
    assert ok is False
    assert "units" in reason


def test_shadow_failopen_on_invalid_oracle():
    ok, res, reason = auditor.shadow_audit(RAW, {"units": 1}, sample_rate=1.0, schema=Output,
                                           oracle_fn=lambda t: {"units": -3})
    assert ok is True and res is None


def test_shadow_failopen_when_oracle_raises():
    def exploding_oracle(t):
        raise RuntimeError("groq down")

    ok, res, reason = auditor.shadow_audit(RAW, {"units": 1}, sample_rate=1.0, schema=Output,
                                           oracle_fn=exploding_oracle)
    assert ok is True and res is None


def test_shadow_without_oracle_is_fail_open():
    ok, res, reason = auditor.shadow_audit(RAW, {"units": 1}, sample_rate=1.0, schema=Output)
    assert ok is True and res is None and reason is None


# ---------------------------------------------------------------------------
# End-to-end: negation "NOT URGENT" healed through a shadow audit (no runtime hardcode)
# ---------------------------------------------------------------------------

FAILING = (
    "Order #302: 85 titanium containers @ $450.00 per unit. "
    "Tax: 10%. Status: NOT URGENT. No discount."
)
ORACLE_TRUTH = dict(units=85, unit_price=450.0, discount_pct=0.0, tax_pct=10.0,
                    total_net=42075.0, urgent=False)
