"""Acceptance: every rejected parser candidate leaves a reason.

A rejection is either a truncated synthesis (cut at the token budget; it must not
be misreported as "empty") or a gate failure (G0 / G1 / G2); the reason must not
be thrown away. These tests pin a reason class per rejected attempt, a capped
sample of the details, truncation reported as truncation, and both in the live
results file.
"""
import json
import pathlib
import sys
from types import SimpleNamespace

import pytest
from pydantic import BaseModel, Field

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests" / "acceptance"))

from core import engine as engine_mod
from core.engine import SynapseEngine
from core.telemetry import Telemetry

REASONS = {"truncated", "empty", "G0_ast", "G1_timeout", "G1_runtime", "G1_schema",
           "G1_occurrence", "G1_ground_truth", "G2_start", "G2_regression", "other"}


def _resp(text, usage=(100, 50), finish="stop"):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason=finish)],
        usage=SimpleNamespace(prompt_tokens=usage[0], completion_tokens=usage[1]),
    )


class Scripted:
    """OpenAI-shaped client answering from a fixed script, recording every prompt."""

    def __init__(self, script):
        self.script = list(script)
        self.prompts = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, *, messages, **kw):
        self.prompts.append("\n".join(str(m.get("content", "")) for m in messages))
        return self.script.pop(0)


Scripted.__module__ = "openai._client"


class Count(BaseModel):
    n: int = Field(gt=0)


GOOD = 'import re\ndef count_task(raw_text: str) -> dict:\n    m = re.search(r"n=(\\d+)", raw_text)\n    return {"n": int(m.group(1)) if m else 0}\n'
WRONG = 'def count_task(raw_text: str) -> dict:\n    return {"n": 7}\n'
FORBIDDEN = 'import os\ndef count_task(raw_text: str) -> dict:\n    return {"n": 5}\n'


def fence(code):
    return f"```python\n{code}```"


def _engine(tmp_path, client):
    return SynapseEngine("count_task", Count, "Extract n.", root=str(tmp_path), client=client,
                         persist_sampler_state=False, model_id="m", heal_attempts=4)


# --- classification ----------------------------------------------------------------------

@pytest.mark.parametrize("feedback,reason", [
    ("empty synthesis response", "empty"),
    ("G0 (AST policy): import of 'os' is not allowed", "G0_ast"),
    ("G1: candidate exceeded the sandbox timeout. If you are driving", "G1_timeout"),
    ("G1 runtime: ZeroDivisionError", "G1_runtime"),
    ("G1 runtime: expected dict result, got list", "G1_runtime"),
    ("G1 schema violation:\nCANDIDATE OUTPUT: {}", "G1_schema"),
    ("G1 (occurrence): amount=5 not found", "G1_occurrence"),
    ("G1 (ground truth): candidate does not reproduce the oracle.", "G1_ground_truth"),
    ("G2 regression: candidate worker failed to start (boom)", "G2_start"),
    ("G2 regression:\ncase 3: mismatch", "G2_regression"),
    ("something new", "other"),
])
def test_every_gate_message_maps_to_one_reason(feedback, reason):
    assert engine_mod.classify_rejection(feedback) == reason


# --- telemetry -----------------------------------------------------------------------------

def test_telemetry_counts_reasons_and_caps_samples():
    t = Telemetry()
    for i in range(25):
        t.record_synthesis_rejection("heal", "G1_ground_truth", "x" * 1000, completion_tokens=i)
    t.record_synthesis_rejection("cold_start", "truncated", "cut", completion_tokens=900)
    s = t.summary()
    assert s["synthesis_rejections"] == {"G1_ground_truth": 25, "truncated": 1}
    samples = s["synthesis_rejection_samples"]
    assert len(samples) == 20                                    # capped: the most recent 20
    assert samples[-1] == {"phase": "cold_start", "reason": "truncated", "detail": "cut",
                           "completion_tokens": 900}
    assert all(len(x["detail"]) <= 300 for x in samples)
    json.dumps(s)                                                # stays JSON-serializable
    t.reset()
    assert t.summary()["synthesis_rejections"] == {} and t.summary()["synthesis_rejection_samples"] == []


def test_unknown_reason_or_phase_is_rejected():
    with pytest.raises(ValueError):
        Telemetry().record_synthesis_rejection("heal", "G7_magic", "d")
    with pytest.raises(ValueError):
        Telemetry().record_synthesis_rejection("audit", "G0_ast", "d")


# --- engine wiring ---------------------------------------------------------------------------

def test_cold_start_rejections_are_recorded_with_reasons(tmp_path):
    client = Scripted([
        _resp(json.dumps({"n": 5})),                             # oracle truth
        _resp(fence(GOOD)[:40], usage=(400, 900), finish="length"),  # cut at the budget
        _resp(fence(FORBIDDEN)),                                 # G0
        _resp(fence(WRONG)),                                     # G1 ground truth
        _resp(fence(GOOD)),                                      # accepted
    ])
    e = _engine(tmp_path, client)
    try:
        assert e.execute("n=5 page 7")["n"] == 5                # 7 occurs: WRONG passes occurrence
        s = e.telemetry_.summary()
        assert s["synthesis_rejections"] == {"truncated": 1, "G0_ast": 1, "G1_ground_truth": 1}
        phases = {x["phase"] for x in s["synthesis_rejection_samples"]}
        assert phases == {"cold_start"}
        trunc = [x for x in s["synthesis_rejection_samples"] if x["reason"] == "truncated"][0]
        assert trunc["completion_tokens"] == 900
    finally:
        e.close()


def test_truncation_feedback_tells_the_model_it_was_cut(tmp_path):
    client = Scripted([
        _resp(json.dumps({"n": 5})),
        _resp(fence(GOOD)[:40], usage=(400, 900), finish="length"),
        _resp(fence(GOOD)),
    ])
    e = _engine(tmp_path, client)
    try:
        e.execute("n=5")
        retry_prompt = client.prompts[2]
        assert "truncat" in retry_prompt.lower()
        assert "empty synthesis response" not in retry_prompt
    finally:
        e.close()


def test_heal_rejections_are_recorded_as_heal_phase(tmp_path):
    client = Scripted([
        _resp(json.dumps({"n": 5})),                             # cold-start truth
        _resp(fence(GOOD)),                                      # v1
    ])
    e = _engine(tmp_path, client)
    try:
        e.execute("n=5")
        client.script.extend([_resp(fence(WRONG))] * 4)          # every heal attempt reproduces nothing
        assert e._heal("n=9 page 7", "divergence", {"n": 9}) is False
        s = e.telemetry_.summary()
        assert s["synthesis_rejections"] == {"G1_ground_truth": 4}
        assert {x["phase"] for x in s["synthesis_rejection_samples"]} == {"heal"}
        assert s["heals_triggered"] == 1 and s["heals_succeeded"] == 0
    finally:
        e.close()


def test_accepted_candidates_record_nothing(tmp_path):
    client = Scripted([_resp(json.dumps({"n": 5})), _resp(fence(GOOD))])
    e = _engine(tmp_path, client)
    try:
        e.execute("n=5")
        assert e.telemetry_.summary()["synthesis_rejections"] == {}
    finally:
        e.close()


# --- live results file ------------------------------------------------------------------------

from test_live_eval import FakeModel  # the shared test double


class FirstSynthesisCut(FakeModel):
    """Like FakeModel, but the first synthesis of each client is cut at the budget."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.cut_done = False
        inner = self._create

        def create(**k):
            prompt = "\n".join(str(m.get("content", "")) for m in k["messages"])
            if "program synthesis" in prompt and not self.cut_done:
                self.cut_done = True
                return _resp("```python\ndef broken(", usage=(900, 900), finish="length")
            return inner(**k)

        self.chat.completions.create = create


def test_results_file_carries_rejection_reasons(tmp_path, monkeypatch):
    monkeypatch.delenv("SYNAPSE_MIN_INTERVAL_S", raising=False)
    from benchmarks import live_eval
    out = tmp_path / "r.json"
    res = live_eval.run_eval(lambda: FirstSynthesisCut(), provider="openai", model="m", runs=1,
                             domains=["shipment", "payment_notice"], out_path=str(out))
    doc = json.loads(out.read_text())
    for dom in ("shipment", "payment_notice"):
        tel = doc["runs"][0]["domains"][dom]["telemetry"]
        assert tel["synthesis_rejections"].get("truncated") == 1
        assert tel["synthesis_rejection_samples"]
    assert res["aggregates"]["synapse"]["synthesis_rejections"]["truncated"] == 2
    assert set(res["aggregates"]["synapse"]["synthesis_rejections"]) <= REASONS
    assert live_eval._validate_doc(doc) == []
    lines = "\n".join(live_eval._summary_lines(doc, "x"))
    assert "truncated=2" in lines
