"""Sampler tests: structural fingerprint, adaptive sampling curve, Wald SPRT."""
import math
import time

import pytest

from core import registry
from core.sampler import Sampler, structural_fingerprint

A302 = ("Order #302: 85 titanium containers @ $450.00 per unit. "
        "Tax: 10%. Status: NOT URGENT. No discount.")
A303 = ("Order #303: 120 steel rods @ $15.50 per unit. "
        "Tax: 8%. Status: NOT URGENT.")
B9482 = ("Record #9482 - 40 graphite pallets at $120 each. "
         "Applied discount: 5%. Regional tax: 18%. Ship urgent.")


# ---------------------------------------------------------------------------
# Structural fingerprint
# ---------------------------------------------------------------------------

def test_same_template_different_values_same_bucket():
    assert structural_fingerprint(A302) == structural_fingerprint(A303)


def test_different_layout_different_bucket():
    assert structural_fingerprint(B9482) != structural_fingerprint(A302)


def test_fingerprint_is_deterministic():
    assert structural_fingerprint(A302) == structural_fingerprint(A302)


def test_negation_changes_bucket():
    base = "Ship urgent. 5 pallets at $10."
    negated = "Ship not urgent. 5 pallets at $10."
    assert structural_fingerprint(base) != structural_fingerprint(negated)


def test_multiline_changes_bucket():
    single = "Order #1: 5 rods at $3. Tax: 5%."
    multi = "Order #1: 5 rods at $3.\nTax: 5%."
    assert structural_fingerprint(single) != structural_fingerprint(multi)


def test_fingerprint_performance():
    t0 = time.perf_counter()
    for _ in range(1000):
        structural_fingerprint(A302)
    elapsed = time.perf_counter() - t0
    # Budget: 1000 calls under 50 ms (0.05 ms/call); 0.15 s leaves 3x CI headroom.
    assert elapsed < 0.15, f"1000 fingerprints took {elapsed*1000:.1f}ms"


# ---------------------------------------------------------------------------
# Adaptive sampling curve
# ---------------------------------------------------------------------------

def test_unknown_bucket_samples_at_100():
    s = Sampler()
    assert s.probability("no-exists") == 1.0


def test_burn_in_then_exponential_decay():
    s = Sampler(burn_in_n=3, p_init=1.0, p_floor=0.01, decay=0.5)
    fp = "x"
    # During burn-in (n_verified < 3) and at n=3 (decay^0): p = 1.0.
    for expected_p in (1.0, 1.0, 1.0, 1.0):
        assert s.probability(fp) == expected_p
        s.observe_clean(fp)
    # After burn-in: 0.5, 0.25, 0.125, ... by the decay formula.
    assert s.probability(fp) == pytest.approx(0.5)
    s.observe_clean(fp)
    assert s.probability(fp) == pytest.approx(0.25)
    s.observe_clean(fp)
    assert s.probability(fp) == pytest.approx(0.125)


def test_decay_monotonic_and_clamped_at_floor():
    s = Sampler(burn_in_n=3, p_floor=0.01, decay=0.5)
    fp = "x"
    probs = []
    for _ in range(20):
        s.observe_clean(fp)
        probs.append(s.probability(fp))
    assert all(b <= a for a, b in zip(probs, probs[1:])), "the curve must be monotonic"
    assert probs[-1] == 0.01
    assert min(probs) >= 0.01


# ---------------------------------------------------------------------------
# Wald SPRT drift detection
# ---------------------------------------------------------------------------

def test_sprt_constants_match_spec():
    s = Sampler(p0=0.005, p1=0.10, alpha=0.01, beta=0.01)
    assert s.threshold_drift == pytest.approx(math.log(99), rel=1e-9)   # A = ln((1-β)/α)
    assert s.threshold_healthy == pytest.approx(math.log(0.01 / 0.99), rel=1e-9)
    assert s._llr_divergent == pytest.approx(math.log(20), rel=1e-9)
    assert s._llr_clean == pytest.approx(math.log(0.90 / 0.995), rel=1e-9)


def test_two_divergences_declare_drift():
    s = Sampler()
    fp = "x"
    assert s.observe_divergence(fp) is False   # S = ln(20) ≈ 3.0 < A ≈ 4.6
    assert s.observe_divergence(fp) is True    # S ≈ 6.0 >= A -> quarantine
    assert s.is_quarantined(fp)
    assert s.probability(fp) == 1.0            # quarantine audits at 100%


def test_quarantine_survives_clean_audits_until_reset():
    s = Sampler()
    fp = "x"
    s.observe_divergence(fp)
    s.observe_divergence(fp)
    assert s.is_quarantined(fp)
    s.observe_clean(fp)                          # cannot lift the quarantine
    s.observe_clean(fp)
    assert s.is_quarantined(fp)
    assert s.observe_divergence(fp) is True      # idempotent
    s.reset()                                    # only a version change lifts it
    assert not s.is_quarantined(fp)
    assert s.status() == {}


def test_clean_streak_accumulates_no_negative_credit():
    """CUSUM property: health carries no negative credit that would mask a regime
    change — after 50 clean audits, two divergences still quarantine."""
    s = Sampler()
    fp = "x"
    for _ in range(50):
        s.observe_clean(fp)
    assert s.status()[fp]["llr"] == 0.0
    assert s.observe_divergence(fp) is False
    assert s.observe_divergence(fp) is True


def test_divergence_does_not_advance_decay():
    s = Sampler(burn_in_n=1, p_floor=0.01, decay=0.5)
    fp = "x"
    s.observe_clean(fp)                     # n=1 -> p = 1.0*0.5^0 = 1.0
    assert s.probability(fp) == pytest.approx(1.0)
    s.observe_divergence(fp)                # a divergence does not advance n_verified
    assert s.probability(fp) == pytest.approx(1.0)
    s.observe_clean(fp)                     # n=2 -> 0.5^1
    assert s.probability(fp) == pytest.approx(0.5)


def test_invalid_sprt_params_rejected():
    with pytest.raises(ValueError, match="p0 < p1"):
        Sampler(p0=0.10, p1=0.005)
    with pytest.raises(ValueError, match="decay"):
        Sampler(decay=1.5)


# ---------------------------------------------------------------------------
# Registry hook: version change resets bucket state
# ---------------------------------------------------------------------------

def test_promote_resets_sampler_via_add_on_change(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    s = Sampler()
    registry.add_on_change(s.reset)
    s.observe_clean("x")
    s.observe_divergence("y")
    assert s.status() != {}
    registry.promote(
        "def extract_and_calculate(raw_text):\n    return {}\n",
        reason="sampler hook test",
    )
    assert s.status() == {}
