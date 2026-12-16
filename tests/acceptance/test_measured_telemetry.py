"""Acceptance: savings come from measured token usage, never from constants.

Savings must come from the API's real token usage, not a hardcoded 1,000 tokens
and $0.002 per request. Every provider call returns its measured prompt/completion
token counts.
"""
import json
import pathlib
from types import SimpleNamespace

import pytest
from pydantic import BaseModel, Field

from core.engine import SynapseEngine
from core.telemetry import Telemetry, consolidated_table

ROOT = pathlib.Path(__file__).resolve().parents[2]


def test_constant_cost_parameters_are_gone():
    with pytest.raises(TypeError):
        Telemetry(tokens_per_llm_request=1000)
    with pytest.raises(TypeError):
        Telemetry(usd_per_llm_request=0.002)
    text = (ROOT / "core" / "telemetry.py").read_text(encoding="utf-8")
    for word in ("tokens_per_llm_request", "usd_per_llm_request", "0.002"):
        assert word not in text, word


def test_savings_use_the_measured_mean_oracle_cost():
    t = Telemetry()
    t.record_llm_usage("oracle", 100, 20)
    t.record_llm_usage("oracle", 300, 40)
    t.record_llm_usage("synthesis", 900, 300)
    for _ in range(10):
        t.record_request()
        t.record_fast_path(0.01)
    s = t.summary()
    assert s["oracle_calls"] == 2 and s["synthesis_calls"] == 1
    assert s["oracle_prompt_tokens"] == 400 and s["oracle_completion_tokens"] == 60
    assert s["synthesis_prompt_tokens"] == 900 and s["synthesis_completion_tokens"] == 300
    assert s["mean_oracle_tokens"] == 230.0
    assert s["estimated_tokens_saved"] == 2300
    assert s["investment_tokens"] == 1200
    assert s["estimated_usd_saved"] is None               # no prices given: no invented dollars


def test_dollars_only_with_explicit_prices():
    t = Telemetry(usd_per_1k_prompt=0.5, usd_per_1k_completion=2.0)
    t.record_llm_usage("oracle", 100, 20)
    t.record_llm_usage("oracle", 300, 40)
    for _ in range(10):
        t.record_fast_path(0.01)
    assert t.summary()["estimated_usd_saved"] == pytest.approx(1.6)   # 10 x (0.2*0.5 + 0.03*2.0)
    t.reset()
    t.record_llm_usage("oracle", 1000, 0)
    t.record_fast_path(0.01)
    assert t.summary()["estimated_usd_saved"] == pytest.approx(0.5)   # reset keeps the prices


def test_no_measured_oracle_usage_means_no_claimed_savings():
    t = Telemetry()
    for _ in range(5):
        t.record_fast_path(0.01)
    s = t.summary()
    assert s["mean_oracle_tokens"] == 0.0 and s["estimated_tokens_saved"] == 0
    assert s["investment_tokens"] == 0


def test_unknown_usage_kind_is_rejected():
    with pytest.raises(ValueError):
        Telemetry().record_llm_usage("embedding", 1, 1)


def test_tables_render_without_prices():
    t = Telemetry()
    t.record_llm_usage("oracle", 10, 5)
    t.record_fast_path(0.01)
    assert "n/a" in t.table()
    out = consolidated_table({"a": t.summary(), "b": Telemetry().summary()})
    assert "TOTAL" in out and "n/a" in out


# --- engine wiring -----------------------------------------------------------------

def _resp(text, usage):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason="stop")],
                           usage=SimpleNamespace(prompt_tokens=usage[0], completion_tokens=usage[1]))


class FakeOpenAI:
    def __init__(self, script):
        self.script = list(script)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        return self.script.pop(0) if len(self.script) > 1 else self.script[0]


FakeOpenAI.__module__ = "openai._client"


class Count(BaseModel):
    n: int = Field(gt=0)


CODE = 'import re\ndef count_task(raw_text: str) -> dict:\n    m = re.search(r"n=(\\d+)", raw_text)\n    return {"n": int(m.group(1)) if m else 0}\n'


def test_engine_records_real_usage_per_call_kind(tmp_path):
    client = FakeOpenAI([
        _resp(json.dumps({"n": 5}), (50, 10)),               # cold-start truth (oracle)
        _resp(f"```python\n{CODE}```", (400, 200)),          # synthesis
        _resp(json.dumps({"n": 6}), (70, 10)),               # shadow audit (oracle)
    ])
    e = SynapseEngine("count_task", Count, "Extract n.", root=str(tmp_path), client=client,
                      persist_sampler_state=False, model_id="gpt-x")
    try:
        e.execute("n=5")
        e.sampler_.probability = lambda fp: 1.0
        e.execute("n=6")                                     # audited: matches
        e.sampler_.probability = lambda fp: 0.0
        for i in range(3):
            e.execute(f"n={i + 7}")                          # 3 zero-LLM fast paths
        s = e.telemetry_.summary()
        assert s["oracle_calls"] == 2 and s["synthesis_calls"] == 1
        assert s["investment_tokens"] == 600
        assert s["mean_oracle_tokens"] == 70.0               # (60 + 80) / 2
        assert s["fast_path_hits"] == 3 and s["estimated_tokens_saved"] == 210
    finally:
        e.close()


def test_injected_fakes_record_no_usage(tmp_path):
    e = SynapseEngine("count_task", Count, "Extract n.", root=str(tmp_path),
                      synthesizer_fn=lambda t, f=None: CODE, oracle_fn=lambda t: {"n": 5},
                      persist_sampler_state=False)
    try:
        e.execute("n=5")
        e.sampler_.probability = lambda fp: 0.0
        e.execute("n=5")
        s = e.telemetry_.summary()
        assert s["oracle_calls"] == 0 and s["estimated_tokens_saved"] == 0
    finally:
        e.close()
