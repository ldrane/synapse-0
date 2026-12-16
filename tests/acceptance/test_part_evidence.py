"""Acceptance: audit evidence is pooled per parser, not per fingerprint.

Live and offline runs show where the remaining LLM calls go: audits. access_log has ~35 layout
fingerprints but only 4-6 parts, and every fingerprint paid its own burn-in audits although the
same code served them all. Evidence now belongs to the part: a layout bound to a trusted part
pays its one forced first audit and then samples at the part's rate. Safety stays per layout:
a quarantined layout is always audited, and when a heal moves a layout off a part, that part's
pooled evidence is forgotten (it was earned or lost partly on that layout).
Offline (narrow model, 450 records, 3 seeds): SYNAPSE LLM calls ~212 -> ~112, accuracy 1.000,
0 silent errors.
"""
import json
import pathlib
import random
import sys

import pytest
from pydantic import BaseModel, Field

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests" / "acceptance"))

from core import engine as engine_mod
from core.engine import SynapseEngine
from core.sampler import Sampler, structural_fingerprint as fp


class Count(BaseModel):
    n: int = Field(gt=0, description="the count")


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
COUNT_ONLY = '''import re
def count_task(raw_text: str) -> dict:
    m = re.search(r"count:\\s*(\\d+)", raw_text)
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


def make(tmp_path, synth, oracle, strategy="portfolio"):
    return SynapseEngine(
        "count_task", Count, "Extract the count n.", root=str(tmp_path),
        synthesizer_fn=synth, oracle_fn=oracle, persist_sampler_state=False,
        heal_strategy=strategy, sampler_obj=Sampler(burn_in_n=3, decay=0.5),
    )


@pytest.fixture
def coin(monkeypatch):
    """random.random() == 0.5: an audit happens exactly when the probability is above 0.5."""
    monkeypatch.setattr(engine_mod.random, "random", lambda: 0.5)


def _earn(e, n=4):
    for i in range(n):
        e.execute(f"n={i + 6}")                       # audited while the part is in burn-in


def test_a_new_layout_on_a_trusted_part_pays_one_audit_not_a_burn_in(tmp_path, coin):
    oracle = Oracle()
    e = make(tmp_path, Synth([KEYED]), oracle)
    try:
        e.execute("n=5")
        _earn(e)
        assert e.sampler_.probability("part:0") <= 0.5
        before = oracle.calls
        assert e.execute("count: 7") == {"n": 7}       # probed onto part 0: one forced audit
        assert oracle.calls == before + 1
        for k in range(8, 12):
            assert e.execute(f"count: {k}") == {"n": k}
        assert oracle.calls == before + 1              # the part's evidence covers the new layout
        assert e.execute("qty 4") == {"n": 4}           # a third layout: again exactly one audit
        assert oracle.calls == before + 2
    finally:
        e.close()


def test_a_quarantined_layout_is_always_audited_whatever_its_part_earned(tmp_path, coin):
    oracle = Oracle()
    e = make(tmp_path, Synth([KEYED]), oracle)
    try:
        e.execute("n=5")
        _earn(e)
        e.execute("count: 7")                           # bound, audited once
        e.sampler_.observe_divergence(fp("count: 7"))
        e.sampler_.observe_divergence(fp("count: 7"))   # CUSUM: two divergences quarantine
        assert e.sampler_.is_quarantined(fp("count: 7"))
        before = oracle.calls
        e.execute("count: 8")
        e.execute("count: 9")
        assert oracle.calls == before + 2               # every request of that layout is audited
        e.execute("n=20")
        assert oracle.calls == before + 2               # other layouts of the part are not
    finally:
        e.close()


def test_a_layout_healed_off_a_part_resets_that_parts_evidence(tmp_path, coin):
    oracle = Oracle()
    e = make(tmp_path, Synth([FIRST_NUMBER, COUNT_ONLY]), oracle)
    try:
        e.execute("n=5")
        _earn(e)
        assert e.sampler_.probability("part:0") <= 0.5
        # FIRST_NUMBER answers 9 on this layout; the forced audit says 7 -> heal -> part 1.
        assert e.execute("total 9, count: 7") == {"n": 7}
        routes = json.loads((tmp_path / "routes_count_task.json").read_text())["routes"]
        assert routes[fp("total 9, count: 7")] == 1
        assert e.sampler_.probability("part:0") == 1.0  # its pooled evidence is forgotten
        assert e.sampler_.probability(fp("total 9, count: 7")) == 1.0
    finally:
        e.close()


def test_evidence_is_recorded_per_part_and_per_layout(tmp_path, coin):
    e = make(tmp_path, Synth([KEYED]), Oracle())
    try:
        e.execute("n=5")
        _earn(e, 3)
        status = e.sampler_._buckets
        assert status["part:0"].n_verified == 3
        assert status[fp("n=6")].n_verified == 3        # the layout keeps its own record too
    finally:
        e.close()


def test_rewrite_mode_keeps_per_fingerprint_evidence_only(tmp_path, coin):
    e = make(tmp_path, Synth([KEYED]), Oracle(), strategy="rewrite")
    try:
        e.execute("n=5")
        _earn(e, 3)
        assert not any(k.startswith("part:") for k in e.sampler_._buckets)
        assert e.sampler_._buckets[fp("n=6")].n_verified == 3
    finally:
        e.close()


def test_the_narrow_model_needs_far_fewer_calls_without_losing_accuracy(tmp_path):
    from benchmarks import live_eval
    from narrow_model import NarrowModel
    random.seed(0)
    res = live_eval.run_eval(lambda: NarrowModel(), provider="openai", model="m", runs=1,
                             out_path=str(tmp_path / "r.json"), heal_strategy="portfolio")
    syn = res["aggregates"]["synapse"]
    assert syn["field_accuracy"]["all"] == 1.0 and syn["silent_corruptions"] == 0
    assert syn["llm_calls"] <= 150                       # per-fingerprint evidence needed ~212
