"""Acceptance: the engine heals by adding a parser, never by rewriting one.

Live evidence (run 2, Nemotron 3.5 Lightning): with one ever-growing parser, access_log healed 0/33
times. With heal_strategy="portfolio" each layout gets its own part, routed by fingerprint: a new
layout first tries the existing parts (a part that passes the contracts is bound and its first
request is audited), and only if none fits is a part synthesized for that layout alone. Old parts
never change, so their audit evidence survives. A layout whose heals keep failing is given up on and
served by the LLM, without more heal attempts. "rewrite" stays available and unchanged.
"""
import json
import pathlib
import sys

import pytest
from pydantic import BaseModel, Field

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests" / "acceptance"))

from core import portfolio
from core.engine import SynapseEngine
from core.sampler import structural_fingerprint as fp


class Count(BaseModel):
    n: int = Field(gt=0, description="the count")


N_EQUALS = '''import re
def count_task(raw_text: str) -> dict:
    m = re.search(r"n=(\\d+)", raw_text)
    return {"n": int(m.group(1)) if m else 0}
'''
COUNT_ONLY = '''import re
def count_task(raw_text: str) -> dict:
    m = re.search(r"count:\\s*(\\d+)", raw_text)
    return {"n": int(m.group(1)) if m else 0}
'''
KEYED = '''import re
def count_task(raw_text: str) -> dict:
    m = re.search(r"(?:n=|count:\\s*|qty\\s+)(\\d+)", raw_text)
    return {"n": int(m.group(1)) if m else 0}
'''
FIRST_NUMBER = '''import re
def count_task(raw_text: str) -> dict:
    m = re.search(r"(\\d+)", raw_text)
    return {"n": int(m.group(1)) if m else 0}
'''


class Oracle:
    def __init__(self):
        self.calls = 0

    def __call__(self, t):
        import re
        self.calls += 1
        return {"n": int(re.search(r"(?:n=|count:\s*|qty\s+)(\d+)", t).group(1))}


class Synth:
    def __init__(self, responses):
        self.responses, self.calls = responses, []

    def __call__(self, raw_text, feedback=None):
        self.calls.append(raw_text)
        return self.responses[min(len(self.calls) - 1, len(self.responses) - 1)]


class NoSynth:
    def __call__(self, raw_text, feedback=None):
        raise AssertionError("no synthesis expected")


def make(tmp_path, synth, oracle=None, **kw):
    kw.setdefault("heal_strategy", "portfolio")
    return SynapseEngine(
        "count_task", Count, "Extract the count n.", root=str(tmp_path),
        synthesizer_fn=synth, oracle_fn=oracle or Oracle(), persist_sampler_state=False, **kw,
    )


def live_sources(engine, tmp_path):
    v = engine.live_version()
    return portfolio.sources_of((tmp_path / "artifacts" / "count_task" / f"pipeline_v{v}.py").read_text())


def routes(tmp_path):
    return json.loads((tmp_path / "routes_count_task.json").read_text())


# --- strategy switch ---------------------------------------------------------------------------

def test_rewrite_mode_is_unchanged_and_unknown_strategies_are_rejected(tmp_path):
    # "rewrite" is available, byte-for-byte, when asked for explicitly.
    e = SynapseEngine("count_task", Count, "x", root=str(tmp_path), synthesizer_fn=Synth([N_EQUALS]),
                      oracle_fn=Oracle(), persist_sampler_state=False, heal_strategy="rewrite")
    try:
        assert e.heal_strategy == "rewrite"
        e.execute("n=5")
        art = (tmp_path / "artifacts" / "count_task" / "pipeline_v1.py").read_text()
        assert art == N_EQUALS and not (tmp_path / "routes_count_task.json").exists()
    finally:
        e.close()
    with pytest.raises(ValueError):
        make(tmp_path / "b", Synth([N_EQUALS]), heal_strategy="magic")


# --- cold start and heal -----------------------------------------------------------------------

def test_cold_start_promotes_a_one_part_portfolio(tmp_path):
    e = make(tmp_path, Synth([N_EQUALS]))
    try:
        assert e.execute("n=5") == {"n": 5}
        assert live_sources(e, tmp_path) == [N_EQUALS]
        assert routes(tmp_path)["routes"] == {fp("n=5"): 0}
    finally:
        e.close()


def test_a_heal_adds_a_part_and_never_rewrites_the_old_one(tmp_path):
    synth = Synth([N_EQUALS, COUNT_ONLY])
    e = make(tmp_path, synth)
    try:
        e.execute("n=5")
        e.sampler_.probability = lambda f: 0.0
        assert e.execute("count: 7") == {"n": 7}             # COUNT_ONLY: vetoed by rewrite, fine here
        assert live_sources(e, tmp_path) == [N_EQUALS, COUNT_ONLY]
        assert routes(tmp_path)["routes"] == {fp("n=5"): 0, fp("count: 7"): 1}
        assert e.execute("n=6") == {"n": 6}                    # part 0, zero LLM
        assert e.execute("count: 8") == {"n": 8}               # part 1, zero LLM
        assert len(synth.calls) == 2
        s = e.telemetry_.summary()
        assert s["portfolio_parts"] == 2 and s["portfolio_routes"] == 2
        assert s["heals_triggered"] == 1 and s["heals_succeeded"] == 1
        assert s["fast_path_hits"] == 2
    finally:
        e.close()


def test_a_known_part_is_bound_to_a_new_layout_and_its_first_request_is_audited(tmp_path):
    oracle = Oracle()
    synth = Synth([KEYED])
    e = make(tmp_path, synth, oracle)
    try:
        e.execute("n=5")
        e.sampler_.probability = lambda f: 0.0
        before = oracle.calls
        assert e.execute("count: 7") == {"n": 7}
        assert oracle.calls == before + 1                      # forced audit of the new binding
        assert routes(tmp_path)["routes"][fp("count: 7")] == 0
        assert e.execute("count: 8") == {"n": 8}
        assert oracle.calls == before + 1                      # bound and trusted: no more calls
        assert len(synth.calls) == 1                           # never synthesized again
        assert e.telemetry_.summary()["probe_binds"] == 1
    finally:
        e.close()


def test_a_binding_the_audit_refutes_gets_its_own_part(tmp_path):
    synth = Synth([FIRST_NUMBER, COUNT_ONLY])
    e = make(tmp_path, synth)
    try:
        e.execute("n=5")
        e.sampler_.probability = lambda f: 0.0
        # FIRST_NUMBER answers 9 (schema-valid, occurs in the text); the forced audit says 7.
        assert e.execute("total 9, count: 7") == {"n": 7}
        assert live_sources(e, tmp_path) == [FIRST_NUMBER, COUNT_ONLY]
        assert routes(tmp_path)["routes"][fp("total 9, count: 7")] == 1
        assert e.execute("total 3, count: 2") == {"n": 2}
    finally:
        e.close()


# --- giving up -----------------------------------------------------------------------------------

def test_a_hopeless_layout_is_given_up_and_served_by_the_llm_only(tmp_path):
    synth = Synth([N_EQUALS])                                  # never learns "qty N"
    e = make(tmp_path, synth, heal_cooldown_k=0, give_up_after=2)
    try:
        e.execute("n=5")
        e.sampler_.probability = lambda f: 0.0
        assert e.execute("qty 9") == {"n": 9}                  # heal fails: fallback
        assert e.execute("qty 8") == {"n": 8}                  # second failure: given up
        calls = len(synth.calls)
        assert e.execute("qty 7") == {"n": 7}
        assert len(synth.calls) == calls                       # no more synthesis
        s = e.telemetry_.summary()
        assert s["layouts_given_up"] == 1 and s["llm_only_served"] == 1
        assert routes(tmp_path)["llm_only"] == [fp("qty 9")]
    finally:
        e.close()
    again = make(tmp_path, NoSynth())                           # a restart keeps the decision
    try:
        assert again.execute("qty 6") == {"n": 6}
    finally:
        again.close()


# --- audit evidence ---------------------------------------------------------------------------------

def _evidence_after_a_heal(tmp_path, strategy, heal_code):
    e = make(tmp_path, Synth([N_EQUALS, heal_code]), heal_strategy=strategy)
    try:
        e.execute("n=5")
        for _ in range(6):
            e.sampler_.observe_clean(fp("n=5"))
        earned = e.sampler_.probability(fp("n=5"))
        assert earned < 1.0
        e.execute("count: 7")                                   # a heal promotes a new version
        assert e.live_version() == 2
        return earned, e.sampler_.probability(fp("n=5"))
    finally:
        e.close()


def test_untouched_parts_keep_their_audit_evidence(tmp_path):
    earned, after = _evidence_after_a_heal(tmp_path / "p", "portfolio", COUNT_ONLY)
    assert after == earned                                      # part 0 did not change
    earned, after = _evidence_after_a_heal(tmp_path / "r", "rewrite", KEYED)
    assert after == 1.0                                         # rewrite: the one parser changed


# --- restart ----------------------------------------------------------------------------------------

def test_parts_and_routes_survive_a_restart(tmp_path):
    first = make(tmp_path, Synth([N_EQUALS, COUNT_ONLY]))
    first.execute("n=5")
    first.sampler_.probability = lambda f: 0.0
    first.execute("count: 7")
    first.close()
    second = make(tmp_path, NoSynth())
    try:
        second.sampler_.probability = lambda f: 0.0
        assert second.execute("count: 9") == {"n": 9}
        assert second.execute("n=3") == {"n": 3}
    finally:
        second.close()


# --- harness -----------------------------------------------------------------------------------------

def test_harness_records_the_strategy_and_portfolio_beats_rewrite_on_a_narrow_model(tmp_path):
    from benchmarks import live_eval
    from narrow_model import NarrowModel
    out = {}
    for strategy in ("rewrite", "portfolio"):
        out[strategy] = live_eval.run_eval(
            lambda: NarrowModel(), provider="openai", model="m", runs=1, domains=["payment_notice"],
            out_path=str(tmp_path / f"{strategy}.json"), heal_strategy=strategy)
        assert out[strategy]["meta"]["heal_strategy"] == strategy
    rw, pf = out["rewrite"]["aggregates"]["synapse"], out["portfolio"]["aggregates"]["synapse"]
    assert rw["heals_succeeded"] == 0 and pf["heals_succeeded"] > 0
    assert pf["llm_calls"] < rw["llm_calls"]
    assert pf["silent_corruptions"] == 0 and pf["field_accuracy"]["all"] == 1.0
    assert live_eval._validate_doc(json.loads((tmp_path / "portfolio.json").read_text())) == []


def test_cli_defaults_to_portfolio_and_names_the_file_after_the_strategy(monkeypatch):
    from benchmarks import live_eval
    seen = {}

    class Stop(Exception):
        pass

    def fake_run_eval(make_client, **kw):
        seen.update(kw)
        raise Stop

    monkeypatch.setattr(live_eval, "run_eval", fake_run_eval)
    monkeypatch.setattr(live_eval, "_live_make_client", lambda provider: (lambda: None))
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test")
    with pytest.raises(Stop):
        live_eval.main(["--live", "--provider", "nvidia", "--model", "nvidia/x", "--runs", "1"])
    assert seen["heal_strategy"] == "portfolio" and "_portfolio_" in seen["out_path"]
    with pytest.raises(Stop):
        live_eval.main(["--live", "--provider", "nvidia", "--model", "nvidia/x", "--heal-strategy", "rewrite"])
    assert seen["heal_strategy"] == "rewrite" and "_rewrite_" in seen["out_path"]
    with pytest.raises(SystemExit):
        live_eval.main(["--live", "--provider", "nvidia", "--model", "x", "--heal-strategy", "magic"])
