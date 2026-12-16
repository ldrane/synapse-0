"""Acceptance: no artifact is promoted without matching oracle ground truth.

Defect pinned: cold start and heals triggered by Tier-0/Tier-1/runtime
issues ran with expected=None, so any schema-valid candidate whose numbers merely occur
in the text was promoted, even with the wrong value.
"""
import pytest
from pydantic import BaseModel, Field

from core.engine import SynapseEngine, SynapseFallbackError


class Count(BaseModel):
    n: int = Field(gt=0, description="the count after the word n or count")


FIRST_NUMBER = '''import re
def count_task(raw_text: str) -> dict:
    m = re.search(r"(\\d+)", raw_text)
    return {"n": int(m.group(1)) if m else 0}
'''
LAST_NUMBER = '''import re
def count_task(raw_text: str) -> dict:
    nums = re.findall(r"\\d+", raw_text)
    return {"n": int(nums[-1]) if nums else 0}
'''
KEYED = '''import re
def count_task(raw_text: str) -> dict:
    m = re.search(r"(?:\\bn|count)\\s*[:=]?\\s*(\\d+)", raw_text)
    return {"n": int(m.group(1)) if m else 0}
'''
N_EQUALS_ONLY = '''import re
def count_task(raw_text: str) -> dict:
    return {"n": int(re.search(r"n=(\\d+)", raw_text).group(1))}
'''


class Recorder:
    def __init__(self, responses=None, value=None):
        self.responses, self.value, self.calls = responses, value, []

    def synth(self, raw_text, feedback=None):
        self.calls.append(feedback)
        return self.responses[min(len(self.calls) - 1, len(self.responses) - 1)]

    def oracle(self, raw_text):
        self.calls.append(raw_text)
        v = self.value(raw_text) if callable(self.value) else self.value
        return {"n": v}


def make_engine(tmp_path, synth, oracle, **kw):
    return SynapseEngine(
        "count_task", Count, "Extract the count n.", root=str(tmp_path),
        synthesizer_fn=synth.synth, oracle_fn=oracle.oracle,
        persist_sampler_state=False, **kw,
        heal_strategy="rewrite",
    )


def artifact(tmp_path, v):
    return (tmp_path / "artifacts" / "count_task" / f"pipeline_v{v}.py").read_text()


# --- cold start ---------------------------------------------------------------

def test_cold_start_rejects_value_wrong_candidate(tmp_path):
    synth = Recorder([FIRST_NUMBER, KEYED])
    oracle = Recorder(value=42)
    engine = make_engine(tmp_path, synth, oracle)

    res = engine.execute("order 3 has n 42")

    assert res == {"n": 42}
    assert engine.live_version() == 1
    assert artifact(tmp_path, 1) == KEYED            # FIRST_NUMBER (n=3) was never promoted
    assert len(synth.calls) == 2
    assert "ground truth" in synth.calls[1].lower()
    assert len(oracle.calls) == 1                    # one truth fetch, reused across attempts


def test_cold_start_all_candidates_wrong_serves_truth_once(tmp_path):
    synth = Recorder([FIRST_NUMBER])
    oracle = Recorder(value=42)
    engine = make_engine(tmp_path, synth, oracle, heal_attempts=3)

    res = engine.execute("order 3 has n 42")

    assert res == {"n": 42}
    assert engine.live_version() is None
    assert len(synth.calls) == 3
    assert len(oracle.calls) == 1                    # the fallback reuses the truth already fetched
    assert engine.telemetry_.summary()["fallback_served"] == 1


def test_cold_start_without_valid_truth_does_not_synthesize(tmp_path):
    synth = Recorder([KEYED])
    oracle = Recorder(value=-1)                      # invalid against the schema
    engine = make_engine(tmp_path, synth, oracle)

    with pytest.raises(SynapseFallbackError):
        engine.execute("order 3 has n 42")
    assert synth.calls == []                          # no truth -> no compilation
    assert engine.live_version() is None


# --- heals triggered by Tier-0 / Tier-1 / runtime issues ------------------------

def test_runtime_triggered_heal_is_checked_against_truth(tmp_path):
    synth = Recorder([N_EQUALS_ONLY, LAST_NUMBER, KEYED])
    oracle = Recorder(value=lambda t: 5 if "n=5" in t else 7)
    engine = make_engine(tmp_path, synth, oracle)
    engine.execute("n=5")
    engine.sampler_.probability = lambda fp: 0.0
    before = len(oracle.calls)

    res = engine.execute("count: 7 of 70")           # v1 raises; LAST_NUMBER says 70; truth is 7

    assert res == {"n": 7}
    assert engine.live_version() == 2
    assert artifact(tmp_path, 2) == KEYED
    assert len(oracle.calls) - before == 1


def test_failed_heal_costs_exactly_one_oracle_call(tmp_path):
    synth = Recorder([N_EQUALS_ONLY, LAST_NUMBER])   # every heal candidate is value-wrong
    oracle = Recorder(value=lambda t: 5 if "n=5" in t else 7)
    engine = make_engine(tmp_path, synth, oracle, heal_attempts=3)
    engine.execute("n=5")
    engine.sampler_.probability = lambda fp: 0.0
    o0, s0 = len(oracle.calls), len(synth.calls)

    res = engine.execute("count: 7 of 70")

    assert res == {"n": 7}
    assert engine.live_version() == 1
    assert len(oracle.calls) - o0 == 1
    assert len(synth.calls) - s0 == 3
    # breaker armed: the next failing request is exactly one oracle call and no synthesis
    o1, s1 = len(oracle.calls), len(synth.calls)
    assert engine.execute("count: 7 of 70") == {"n": 7}
    assert len(oracle.calls) - o1 == 1
    assert len(synth.calls) - s1 == 0


def test_heal_without_valid_truth_raises_and_does_not_synthesize(tmp_path):
    synth = Recorder([N_EQUALS_ONLY, KEYED])
    oracle = Recorder(value=lambda t: 5 if "n=5" in t else -1)
    engine = make_engine(tmp_path, synth, oracle)
    engine.execute("n=5")
    engine.sampler_.probability = lambda fp: 0.0
    s0 = len(synth.calls)

    with pytest.raises(SynapseFallbackError):
        engine.execute("count: 7")
    assert len(synth.calls) == s0
    assert engine.live_version() == 1
    assert engine.telemetry_.summary()["hard_failures"] == 1


# --- audit-triggered heals keep reusing the audit's truth ----------------------

def test_audit_triggered_heal_makes_no_extra_oracle_call(tmp_path):
    synth = Recorder([FIRST_NUMBER, KEYED])
    oracle = Recorder(value=lambda t: 5 if "n 5" in t else 42)
    engine = make_engine(tmp_path, synth, oracle)
    engine.execute("n 5")
    engine.sampler_.probability = lambda fp: 1.0
    o0 = len(oracle.calls)

    res = engine.execute("order 3 has n 42")

    assert res == {"n": 42}
    assert engine.live_version() == 2
    assert len(oracle.calls) - o0 == 1                # the shadow audit's answer is the truth
