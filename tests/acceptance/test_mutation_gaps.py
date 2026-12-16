"""Regression tests added from a mutation audit.

Each test kills a mutant that otherwise survived the suite, so the behavior it
covers can never regress silently.
"""

from pydantic import BaseModel, Field

from core.engine import SynapseEngine
from core.sampler import Sampler


class Line(BaseModel):
    units: int = Field(gt=0)
    price: float = Field(gt=0)


TRUNCATING = '''import re
def line_task(raw_text: str) -> dict:
    u = re.search(r"(\\d)\\d* units", raw_text)
    p = re.search(r"\\$(\\d+(?:\\.\\d+)?)", raw_text)
    return {"units": int(u.group(1)) if u else 0, "price": float(p.group(1)) if p else 0.0}
'''
CORRECT = '''import re
def line_task(raw_text: str) -> dict:
    u = re.search(r"(\\d+) units", raw_text)
    p = re.search(r"\\$(\\d+(?:\\.\\d+)?)", raw_text)
    return {"units": int(u.group(1)) if u else 0, "price": float(p.group(1)) if p else 0.0}
'''
ROUNDING = '''import re
def line_task(raw_text: str) -> dict:
    u = re.search(r"(\\d+) units", raw_text)
    p = re.search(r"\\$(\\d+)", raw_text)
    return {"units": int(u.group(1)) if u else 0, "price": float(p.group(1)) if p else 0.0}
'''


def truth(t):
    import re
    return {"units": int(re.search(r"(\d+) units", t).group(1)),
            "price": float(re.search(r"\$(\d+(?:\.\d+)?)", t).group(1))}


def make_engine(tmp_path, responses):
    calls = []

    def synth(raw_text, feedback=None):
        calls.append(feedback)
        return responses[min(len(calls) - 1, len(responses) - 1)]

    e = SynapseEngine("line_task", Line, "Extract units and price.", root=str(tmp_path),
                      synthesizer_fn=synth, oracle_fn=truth, persist_sampler_state=False)
    return e, calls


def test_hot_path_tier1_catches_truncation_without_any_audit(tmp_path):
    """Kills: hot-path Tier-1 check disabled. Steady state (no audit): a truncated
    number ("40" read as "4") must still be caught by the occurrence contract."""
    e, _ = make_engine(tmp_path, [TRUNCATING, CORRECT])
    try:
        assert e.execute("5 units at $9.50") == {"units": 5, "price": 9.5}   # v1 fine on 1-digit units
        e.sampler_.probability = lambda fp: 0.0
        res = e.execute("40 units at $12.25")
        assert res["units"] == 40
        assert e.telemetry_.summary()["fast_path_hits"] == 0                 # never served as a fast path
    finally:
        e.close()


def test_shadow_audit_catches_a_small_numeric_drift(tmp_path):
    """Kills: diff tolerance loosened to 10%. A price rounded from 98.5 to 98.0
    (about 0.5% off) is a divergence."""
    e, _ = make_engine(tmp_path, [ROUNDING, CORRECT])
    try:
        e.execute("3 units at $7")                                           # cold start: integer price, v1 ok
        e.sampler_.probability = lambda fp: 1.0
        res = e.execute("3 units at $98.5")
        assert res["price"] == 98.5
        assert e.telemetry_.summary()["divergences_detected"] == 1
    finally:
        e.close()


def test_g2_compares_floats_for_real(tmp_path):
    """Kills: vault float comparison always matching. A candidate that rounds a stored
    float price must fail the regression replay."""
    e, _ = make_engine(tmp_path, [CORRECT])
    try:
        e.vault_.add("2 units at $12.5", {"units": 2, "price": 12.5}, tier="silver")
        ok, msg = e._validate_candidate(ROUNDING, "3 units at $7", {"units": 3, "price": 7.0})
        assert not ok and "G2 regression" in msg
    finally:
        e.close()


def test_quarantined_bucket_is_always_audited():
    """Kills: quarantine not forcing p=1.0. Once SPRT declares drift on a bucket that
    was already past burn-in, every request in it must be audited again."""
    s = Sampler()
    for _ in range(10):
        s.observe_clean("b")
    assert s.probability("b") < 1.0
    s.observe_divergence("b")
    s.observe_divergence("b")
    assert s.is_quarantined("b")
    assert s.probability("b") == 1.0
