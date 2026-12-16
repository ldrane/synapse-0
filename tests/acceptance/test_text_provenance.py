"""Acceptance: text answers must come from the text; a failed audit is not evidence.

Live run 3 (portfolio, throttled) served 11 silently wrong answers. Two causes, both pinned here
with the exact records:
1. A shadow audit whose oracle call failed (429) or returned an invalid answer was fail-open and
   counted as clean evidence: payment_notice records 96/101/104/108/111 were "audited" with 0 LLM
   calls and served currency=''. Unavailable audits must never count as clean.
2. Tier-1 only checked numbers. Wrong text answers were empty strings for required fields
   (currency='', destination='') or a fragment of another word (destination 'TY' out of
   'PRIORITY'). Every corpus text value occurs as a whole word (case-insensitive) in its record.
Booleans (paid, express) are out of scope: no occurrence rule applies to them.
"""
import pathlib
import sys
from types import SimpleNamespace

from typing import ClassVar

import pytest
from pydantic import BaseModel, Field

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core import auditor
from core.engine import SynapseEngine, SynapseFallbackError
from core.sampler import structural_fingerprint as fp


class Ship(BaseModel):
    order_id: str = Field(description="order id")
    destination: str = Field(description="2-letter country code")
    items: int = Field(gt=0)


class Note(BaseModel):
    order_id: str
    destination: str
    items: int = Field(gt=0)
    remark: str = ""                                   # optional: may be empty
    NON_LITERAL_FIELDS: ClassVar[tuple] = ("destination",)   # e.g. a normalized label


TEXT = "JP <- ORD-38433: 18 pcs / 1.6kg / PRIORITY"
TRUTH = {"order_id": "ORD-38433", "destination": "JP", "items": 18}

GOOD = '''import re
def ship_task(raw_text: str) -> dict:
    m = re.search(r"^([A-Z]{2}) <- (ORD-\\d+): (\\d+) pcs", raw_text)
    return {"order_id": m.group(2), "destination": m.group(1), "items": int(m.group(3))}
'''
FRAGMENT = '''import re
def ship_task(raw_text: str) -> dict:
    m = re.search(r"(ORD-\\d+): (\\d+) pcs", raw_text)
    return {"order_id": m.group(1), "destination": "TY", "items": int(m.group(2))}
'''
EMPTY = '''import re
def ship_task(raw_text: str) -> dict:
    m = re.search(r"(ORD-\\d+): (\\d+) pcs", raw_text)
    return {"order_id": m.group(1), "destination": "", "items": int(m.group(2))}
'''


def oracle_from_text(t):
    import re
    m = re.search(r"^([A-Z]{2}) <- (ORD-\d+): (\d+) pcs", t)
    return {"order_id": m.group(2), "destination": m.group(1), "items": int(m.group(3))}


class Synth:
    def __init__(self, responses):
        self.responses, self.calls = responses, []

    def __call__(self, raw_text, feedback=None):
        self.calls.append(feedback)
        return self.responses[min(len(self.calls) - 1, len(self.responses) - 1)]


def make(tmp_path, synth, oracle=oracle_from_text, schema=Ship, **kw):
    return SynapseEngine("ship_task", schema, "Extract the shipment.", root=str(tmp_path),
                         synthesizer_fn=synth, oracle_fn=oracle, persist_sampler_state=False, **kw)


# --- the text contract ---------------------------------------------------------------------

def test_text_values_must_occur_as_whole_words_case_insensitively():
    out = Ship(order_id="ORD-38433", destination="TY", items=18)
    assert auditor.check_text_occurrence(TEXT, out, ["order_id"]) == []
    v = auditor.check_text_occurrence(TEXT, out, ["destination"])
    assert len(v) == 1 and "destination" in v[0]                   # 'TY' only inside 'PRIORITY'
    assert auditor.check_text_occurrence("pe <- ord-1", Ship(order_id="ORD-1", destination="PE", items=1),
                                         ["order_id", "destination"]) == []
    path = SimpleNamespace(path="/auth/api?x=1")
    assert auditor.check_text_occurrence('GET "/auth/api?x=1" 200', path, ["path"]) == []
    assert auditor.check_text_occurrence('GET "/auth/apix" 200', SimpleNamespace(path="/auth/api"), ["path"])


def test_empty_text_is_a_violation_only_for_required_fields():
    out = SimpleNamespace(destination="", remark="")
    v = auditor.check_text_occurrence(TEXT, out, ["destination", "remark"], required={"destination"})
    assert len(v) == 1 and "destination" in v[0]
    assert auditor.check_text_occurrence(TEXT, SimpleNamespace(items=18, flag=True), ["items", "flag"]) == []


def test_the_engine_infers_text_fields_from_the_schema(tmp_path):
    e = make(tmp_path / "a", Synth([GOOD]))
    assert sorted(e.text_fields) == ["destination", "order_id"] and e.required_text == {"destination", "order_id"}
    n = make(tmp_path / "b", Synth([GOOD]), schema=Note)
    assert sorted(n.text_fields) == ["order_id", "remark"] and n.required_text == {"order_id"}
    x = make(tmp_path / "c", Synth([GOOD]), exclude_fields=["order_id"])
    assert x.text_fields == ["destination"]
    o = make(tmp_path / "d", Synth([GOOD]), text_fields=["order_id"])
    assert o.text_fields == ["order_id"]


# --- the contract at every gate ---------------------------------------------------------------

def test_oracle_truth_with_a_fragment_or_an_empty_value_is_never_compiled(tmp_path):
    for bad in ("TY", ""):
        e = make(tmp_path / (bad or "empty"), Synth([GOOD]), oracle=lambda t, b=bad: dict(TRUTH, destination=b))
        try:
            with pytest.raises(SynapseFallbackError):
                e.execute(TEXT)
            assert e.live_version() is None
            assert e.telemetry_.summary()["oracle_rejections"] == 1
        finally:
            e.close()


def test_a_candidate_that_invents_text_is_rejected_at_G1(tmp_path):
    synth = Synth([FRAGMENT, GOOD])
    e = make(tmp_path, synth)
    try:
        assert e.execute(TEXT) == TRUTH
        assert "G1 (occurrence)" in synth.calls[1]
        assert e.telemetry_.summary()["synthesis_rejections"] == {"G1_occurrence": 1}
    finally:
        e.close()


@pytest.mark.parametrize("strategy", ["rewrite", "portfolio"])
def test_a_parser_serving_an_empty_or_fragment_value_is_caught_on_the_hot_path(tmp_path, strategy):
    for bad in (EMPTY, FRAGMENT):
        root = tmp_path / ("e" if bad is EMPTY else "f")
        e = make(root, Synth([GOOD, bad, GOOD]), heal_strategy=strategy)
        try:
            e.execute("PE <- ORD-12245: 23 pcs / 739.8kg")
            # Simulate the drifted parser: promote the bad one directly as the live artifact.
            if strategy == "portfolio":
                from core import portfolio
                e._promote(portfolio.compose("ship_task", [bad]), reason="test: bad parser")
            else:
                e._promote(bad, reason="test: bad parser")
            e.sampler_.probability = lambda f: 0.0               # no audit: only Tier-1 can catch it
            res = e.execute("BR <- ORD-67691: 6 pcs / 350.5kg")
            assert res["destination"] == "BR"                    # never '' and never 'TY'
        finally:
            e.close()


def test_the_audit_rejects_an_oracle_answer_with_invented_text():
    rejected = []
    ok, res, reason = auditor.shadow_audit(
        TEXT, TRUTH, sample_rate=1.0, oracle_fn=lambda t: dict(TRUTH, destination="TY"), schema=Ship,
        occurrence_fields=["items"], text_fields=["destination", "order_id"],
        required_text={"destination"}, on_rejected=lambda: rejected.append(1))
    assert (ok, res, reason) == (True, None, None) and rejected == [1]


# --- an unavailable audit is not evidence -------------------------------------------------------------

def test_shadow_audit_reports_an_unavailable_oracle():
    seen = []

    def boom(t):
        raise RuntimeError("429 Too Many Requests")

    for oracle in (boom, lambda t: {"order_id": "ORD-1"}):        # raises / invalid answer
        seen.clear()
        assert auditor.shadow_audit(TEXT, TRUTH, sample_rate=1.0, oracle_fn=oracle, schema=Ship,
                                    on_unavailable=lambda: seen.append(1)) == (True, None, None)
        assert seen == [1]
    seen.clear()
    auditor.shadow_audit(TEXT, TRUTH, sample_rate=1.0, oracle_fn=oracle_from_text, schema=Ship,
                         on_unavailable=lambda: seen.append(1))
    assert seen == []                                             # a real answer is not "unavailable"


class FlakyOracle:
    """Answers correctly, except while `down` is set (like a 429 burst)."""

    def __init__(self):
        self.down = False
        self.calls = 0

    def __call__(self, t):
        self.calls += 1
        if self.down:
            raise RuntimeError("429 Too Many Requests")
        return oracle_from_text(t)


@pytest.mark.parametrize("strategy", ["rewrite", "portfolio"])
def test_an_unavailable_audit_never_counts_as_clean_evidence(tmp_path, strategy):
    oracle = FlakyOracle()
    e = make(tmp_path, Synth([GOOD]), oracle=oracle, heal_strategy=strategy)
    try:
        e.execute("PE <- ORD-12245: 23 pcs / 739.8kg")
        bucket = fp("BR <- ORD-67691: 6 pcs / 350.5kg")
        e.sampler_.probability = lambda f: 1.0
        e.execute("BR <- ORD-67691: 6 pcs / 350.5kg")             # healthy audit: evidence
        before = e.sampler_._buckets[bucket].n_verified
        oracle.down = True
        assert e.execute("BR <- ORD-11111: 7 pcs / 9.5kg")["items"] == 7   # still served (fail-open)
        assert e.sampler_._buckets[bucket].n_verified == before            # but not counted as clean
        assert e.telemetry_.summary()["audits_unavailable"] == 1
    finally:
        e.close()


def test_a_probed_binding_stays_force_audited_until_an_audit_answers(tmp_path):
    oracle = FlakyOracle()
    e = make(tmp_path, Synth([GOOD]), oracle=oracle, heal_strategy="portfolio")
    try:
        e.execute("PE <- ORD-12245: 23 pcs / 739.8kg")
        e.sampler_.probability = lambda f: 0.0
        new_layout = "XX <- ORD-5: 3 pcs"                          # another layout, GOOD handles it
        assert fp(new_layout) != fp("PE <- ORD-12245: 23 pcs / 739.8kg")
        oracle.down = True
        calls = oracle.calls
        e.execute(new_layout)                                       # bound by probing; audit unavailable
        assert oracle.calls == calls + 1
        oracle.down = False
        e.execute("YY <- ORD-6: 4 pcs")                             # same layout: audited AGAIN
        assert oracle.calls == calls + 2
        e.execute("ZZ <- ORD-7: 5 pcs")                             # evidence obtained: no more forcing
        assert oracle.calls == calls + 2
    finally:
        e.close()


def test_the_harness_labels_requests_served_under_an_unavailable_audit():
    from benchmarks import live_eval
    zero = {k: 0 for k in ("fallback_served", "heals_triggered", "shadow_audits_run", "audits_unavailable")}
    after = dict(zero, shadow_audits_run=1, audits_unavailable=1)
    assert live_eval._lane(1, {"x": 1}, zero, after) == "audit_unavailable"
    assert live_eval._lane(1, {"x": 1}, zero, dict(zero, shadow_audits_run=1)) == "audit"
