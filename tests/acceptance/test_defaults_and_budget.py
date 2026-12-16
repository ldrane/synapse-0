"""Acceptance: portfolio is the default, and a parser has room to be written.

Portfolio is the default everywhere (engine, @crystallize, SynapseClient, harness);
"rewrite" stays available on request. The 900-token synthesis budget cut off valid
parsers (6 truncations in run 3, 5 of them on one payment_notice layout, which then
sent 11 requests back to the model), so the budget is a setting with a default of
1600. The oracle's 300-token budget is unchanged.
"""
import pathlib
import sys
from types import SimpleNamespace

import pytest
from pydantic import BaseModel, Field

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core import SynapseClient, crystallize
from core.engine import SynapseEngine


class Count(BaseModel):
    n: int = Field(gt=0)


CODE = '''import re
def count_task(raw_text: str) -> dict:
    m = re.search(r"n=(\\d+)", raw_text)
    return {"n": int(m.group(1)) if m else 0}
'''


class Recorder:
    """OpenAI-shaped client: oracle prompts get the answer, synthesis prompts get CODE."""

    def __init__(self):
        self.kwargs = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.kwargs.append(kw)
        prompt = "\n".join(str(m.get("content", "")) for m in kw["messages"])
        body = f"```python\n{CODE}```" if "program synthesis" in prompt else '{"n": 5}'
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=body), finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=10),
        )


Recorder.__module__ = "openai._client"


def _budgets(rec):
    out = {"synthesis": [], "oracle": []}
    for kw in rec.kwargs:
        prompt = "\n".join(str(m.get("content", "")) for m in kw["messages"])
        out["synthesis" if "program synthesis" in prompt else "oracle"].append(kw["max_completion_tokens"])
    return out


# --- portfolio is the default ----------------------------------------------------------------

def test_the_engine_defaults_to_portfolio(tmp_path):
    e = SynapseEngine("count_task", Count, "Extract n.", root=str(tmp_path),
                      synthesizer_fn=lambda t, f=None: CODE, oracle_fn=lambda t: {"n": 5},
                      persist_sampler_state=False)
    try:
        assert e.heal_strategy == "portfolio"
        e.execute("n=5")
        assert (tmp_path / "routes_count_task.json").exists()
    finally:
        e.close()


def test_crystallize_and_the_drop_in_client_default_to_portfolio(tmp_path):
    @crystallize(schema=Count, root=str(tmp_path / "c"), synthesizer_fn=lambda t, f=None: CODE,
                 oracle_fn=lambda t: {"n": 5}, persist_sampler_state=False)
    def count_task(raw_text: str) -> dict:
        """Extract n."""

    try:
        assert count_task("n=5") == {"n": 5}
        assert count_task.engine.heal_strategy == "portfolio"
    finally:
        count_task.engine.close()

    client = SynapseClient(Recorder(), root=str(tmp_path / "d"))
    try:
        client.chat.completions.parse(model="m", messages=[{"role": "user", "content": "n=5"}],
                                      response_format=Count)
        assert all(e.heal_strategy == "portfolio" for e in client._engines.values())
    finally:
        for e in client._engines.values():
            e.close()


def test_the_harness_defaults_to_portfolio(tmp_path):
    import inspect
    from benchmarks import live_eval
    assert inspect.signature(live_eval.run_eval).parameters["heal_strategy"].default == "portfolio"


def test_rewrite_is_still_available_on_request(tmp_path):
    e = SynapseEngine("count_task", Count, "Extract n.", root=str(tmp_path),
                      synthesizer_fn=lambda t, f=None: CODE, oracle_fn=lambda t: {"n": 5},
                      persist_sampler_state=False, heal_strategy="rewrite")
    try:
        e.execute("n=5")
        assert (tmp_path / "artifacts" / "count_task" / "pipeline_v1.py").read_text() == CODE
    finally:
        e.close()


# --- synthesis budget --------------------------------------------------------------------------

def test_synthesis_gets_1600_tokens_and_the_oracle_keeps_300(tmp_path):
    rec = Recorder()
    e = SynapseEngine("count_task", Count, "Extract n.", root=str(tmp_path), client=rec,
                      model_id="m", persist_sampler_state=False)
    try:
        assert e.synthesis_max_tokens == 1600
        e.execute("n=5")
        b = _budgets(rec)
        assert b["synthesis"] == [1600] and b["oracle"] and set(b["oracle"]) == {300}
    finally:
        e.close()


def test_the_synthesis_budget_is_configurable_and_validated(tmp_path):
    rec = Recorder()
    e = SynapseEngine("count_task", Count, "Extract n.", root=str(tmp_path), client=rec,
                      model_id="m", persist_sampler_state=False, synthesis_max_tokens=2400)
    try:
        e.execute("n=5")
        assert _budgets(rec)["synthesis"] == [2400]
    finally:
        e.close()
    for bad in (0, -5):
        with pytest.raises(ValueError):
            SynapseEngine("count_task", Count, "x", root=str(tmp_path / str(bad)),
                          synthesis_max_tokens=bad, persist_sampler_state=False)
