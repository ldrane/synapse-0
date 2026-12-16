"""Acceptance: every parser failure is routed into the trust stack.

Defects pinned: a hot-path exception or a non-dict result reached the caller, and a
candidate that raised during validation aborted cold start / heal. Offline only:
synthesizer and oracle are injected fakes.
"""
import pytest
from pydantic import BaseModel, Field

from core.engine import SynapseEngine, SynapseFallbackError


class Count(BaseModel):
    n: int = Field(gt=0, description="the count")


# v1 anchored on "n=<digits>"; raises AttributeError on any other layout.
V1_RAISES = '''import re
def count_task(raw_text: str) -> dict:
    return {"n": int(re.search(r"n=(\\d+)", raw_text).group(1))}
'''
# v1 that returns None (not a dict) on any other layout.
V1_NONE = '''import re
def count_task(raw_text: str) -> dict:
    m = re.search(r"n=(\\d+)", raw_text)
    if not m:
        return None
    return {"n": int(m.group(1))}
'''
# Healed version: handles both "n=7" and "count: 7".
V2_BOTH = '''import re
def count_task(raw_text: str) -> dict:
    m = re.search(r"(?:n=|count:\\s*)(\\d+)", raw_text)
    return {"n": int(m.group(1)) if m else 0}
'''
# Candidates that fail while being validated on "n=5".
CAND_INDEX_ERROR = '''def count_task(raw_text: str) -> dict:
    return {"n": int(raw_text.split()[3])}
'''
CAND_WRONG_NAME = '''def something_else(raw_text: str) -> dict:
    return {"n": 5}
'''
CAND_NOT_DICT = '''def count_task(raw_text: str) -> dict:
    return [5]
'''


def make_synth(responses):
    calls = []

    def synth(raw_text, feedback=None):
        calls.append(feedback)
        return responses[min(len(calls) - 1, len(responses) - 1)]

    synth.calls = calls
    return synth


def make_oracle(value):
    calls = []

    def oracle(raw_text):
        calls.append(raw_text)
        return {"n": value(raw_text) if callable(value) else value}

    oracle.calls = calls
    return oracle


# cold start fetches oracle truth for its own input, so every
# oracle here answers "n=5" with 5 (the cold-start input) and the drifted input as before.
def cold5(value):
    return lambda t: 5 if t == "n=5" else value


def make_engine(tmp_path, synth, oracle, **kw):
    return SynapseEngine(
        "count_task", Count, "Extract the count n.",
        root=str(tmp_path), synthesizer_fn=synth, oracle_fn=oracle,
        persist_sampler_state=False, **kw,
        heal_strategy="rewrite",
    )


def steady_state(engine):
    """Force the sampler's steady-state decision: no shadow audit."""
    engine.sampler_.probability = lambda fp: 0.0


# --- hot-path failures --------------------------------------------------

@pytest.mark.parametrize("v1", [V1_RAISES, V1_NONE], ids=["raises", "returns_none"])
def test_hot_path_failure_is_served_by_fallback_not_raised(tmp_path, v1):
    synth = make_synth([v1])                      # heal keeps proposing v1 -> heal fails
    oracle = make_oracle(cold5(7))
    engine = make_engine(tmp_path, synth, oracle)
    assert engine.execute("n=5") == {"n": 5}      # cold start v1
    steady_state(engine)

    res = engine.execute("count: 7")              # layout v1 cannot handle

    assert res == {"n": 7}
    assert engine.live_version() == 1
    s = engine.telemetry_.summary()
    assert s["fallback_served"] == 1
    assert s["heals_triggered"] == 1 and s["heals_succeeded"] == 0


def test_hot_path_failure_triggers_a_real_heal(tmp_path):
    synth = make_synth([V1_RAISES, V2_BOTH])
    oracle = make_oracle(cold5(7))
    engine = make_engine(tmp_path, synth, oracle)
    engine.execute("n=5")
    steady_state(engine)

    res = engine.execute("count: 7")

    assert res == {"n": 7}
    assert engine.live_version() == 2             # healed, not just served by the oracle
    assert engine.telemetry_.summary()["heals_succeeded"] == 1
    # the heal feedback names the runtime failure
    assert any(f and "AttributeError" in f for f in synth.calls[1:])
    # v2 serves the new layout on the fast path
    assert engine.execute("count: 9") == {"n": 9}


def test_hot_path_failure_with_invalid_oracle_raises_fallback_error_only(tmp_path):
    synth = make_synth([V1_RAISES])

    def bad_oracle(raw_text):
        return {"n": cold5(-1)(raw_text)}         # invalid against the schema after cold start

    engine = make_engine(tmp_path, synth, bad_oracle)
    engine.execute("n=5")
    steady_state(engine)
    with pytest.raises(SynapseFallbackError):
        engine.execute("count: 7")


# --- candidate failures during validation -------------------------------

@pytest.mark.parametrize(
    "bad,marker",
    [(CAND_INDEX_ERROR, "IndexError"), (CAND_WRONG_NAME, "not defined"), (CAND_NOT_DICT, "dict")],
    ids=["index_error", "wrong_function_name", "not_a_dict"],
)
def test_failing_candidate_costs_one_attempt_not_the_request(tmp_path, bad, marker):
    good = V2_BOTH
    synth = make_synth([bad, good])
    oracle = make_oracle(5)
    engine = make_engine(tmp_path, synth, oracle)

    res = engine.execute("n=5")

    assert res == {"n": 5}
    assert engine.live_version() == 1
    assert len(synth.calls) == 2
    assert synth.calls[1] is not None and marker in synth.calls[1]
    promoted = (tmp_path / "artifacts" / "count_task" / "pipeline_v1.py").read_text()
    assert promoted == good                       # the failing candidate was never promoted


def test_all_candidates_failing_falls_back_without_raising(tmp_path):
    synth = make_synth([CAND_INDEX_ERROR])
    oracle = make_oracle(5)
    engine = make_engine(tmp_path, synth, oracle, heal_attempts=3)

    res = engine.execute("n=5")

    assert res == {"n": 5}
    assert engine.live_version() is None
    assert len(synth.calls) == 3
    assert engine.telemetry_.summary()["fallback_served"] == 1
