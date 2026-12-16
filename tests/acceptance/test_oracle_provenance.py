"""Acceptance: oracle answers must pass the same provenance contract as parsers.

Defect pinned: disabling the occurrence check in candidate validation changed
nothing, because the oracle's answer was trusted as ground truth without any
provenance check. A hallucinated number absent from the text would then be
compiled into a parser, stored as a regression case, or served by the fallback.
"""
import pytest
from pydantic import BaseModel, Field
from typing import ClassVar

from core.engine import SynapseEngine, SynapseFallbackError


class Count(BaseModel):
    n: int = Field(gt=0)


class Priced(BaseModel):
    units: int = Field(gt=0)
    price: float = Field(gt=0)
    total: float = Field(gt=0)
    DERIVED_FIELDS: ClassVar[tuple] = ("total",)

    @classmethod
    def derive(cls, data):
        if "units" in data and "price" in data:
            data["total"] = data["units"] * data["price"]
        return data


N_EQUALS = '''import re
def count_task(raw_text: str) -> dict:
    m = re.search(r"n=(\\d+)", raw_text)
    return {"n": int(m.group(1)) if m else 0}
'''
PRICED = '''import re
def priced(raw_text: str) -> dict:
    u = int(re.search(r"(\\d+) units", raw_text).group(1))
    p = float(re.search(r"\\$(\\d+(?:\\.\\d+)?)", raw_text).group(1))
    return {"units": u, "price": p, "total": u * p}
'''


def engine_for(tmp_path, oracle, code=N_EQUALS, schema=Count, name="count_task"):
    calls = []

    def synth(raw_text, feedback=None):
        calls.append(feedback)
        return code

    e = SynapseEngine(name, schema, "Extract.", root=str(tmp_path), synthesizer_fn=synth,
                      oracle_fn=oracle, persist_sampler_state=False)
    return e, calls


def test_hallucinated_truth_blocks_cold_start(tmp_path):
    e, synth_calls = engine_for(tmp_path, lambda t: {"n": 42})     # 42 is not in "n=4 widgets"
    try:
        with pytest.raises(SynapseFallbackError, match="occurrence"):
            e.execute("n=4 widgets")
        assert synth_calls == []
        assert e.live_version() is None
        s = e.telemetry_.summary()
        assert s["hard_failures"] == 1 and s["oracle_rejections"] == 1
        assert not (tmp_path / "vault_count_task.json").exists()
    finally:
        e.close()


def test_hallucinated_truth_is_never_served_by_the_fallback(tmp_path):
    answers = {"n=5": {"n": 5}}
    e, _ = engine_for(tmp_path, lambda t: answers.get(t, {"n": 999}))
    try:
        e.execute("n=5")
        e.sampler_.probability = lambda fp: 0.0
        with pytest.raises(SynapseFallbackError):
            e.execute("count: 7")                                   # v1 fails; oracle says 999 (absent)
        assert e.live_version() == 1
        assert e.telemetry_.summary()["oracle_rejections"] == 1
    finally:
        e.close()


def test_hallucinated_audit_answer_is_ignored_not_healed_toward(tmp_path):
    answers = {"n=5": {"n": 5}}
    e, synth_calls = engine_for(tmp_path, lambda t: answers.get(t, {"n": 42}))
    try:
        e.execute("n=5")
        n_synth = len(synth_calls)
        e.sampler_.probability = lambda fp: 1.0
        res = e.execute("n=4 widgets")                              # parser right (4), oracle hallucinates 42
        assert res == {"n": 4}
        s = e.telemetry_.summary()
        assert s["divergences_detected"] == 0
        assert s["oracle_rejections"] == 1
        assert e.live_version() == 1 and len(synth_calls) == n_synth
    finally:
        e.close()


def test_honest_truth_with_derived_field_is_accepted(tmp_path):
    # total (7 * 3.5 = 24.5) never occurs in the text: derived fields are exempt.
    e, _ = engine_for(tmp_path, lambda t: {"units": 7, "price": 3.5, "total": 1.0},
                      code=PRICED, schema=Priced, name="priced")
    try:
        res = e.execute("7 units at $3.5")
        assert res["units"] == 7 and res["total"] == 24.5
        assert e.live_version() == 1
        assert e.telemetry_.summary()["oracle_rejections"] == 0
    finally:
        e.close()
