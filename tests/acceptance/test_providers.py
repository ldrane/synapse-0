"""Acceptance: one provider layer for Groq and OpenAI-compatible clients.

The README claims a drop-in for OpenAI and Groq, but the engine imported `groq` at
module level, retried only `groq.RateLimitError` (45/90/180 s sleeps), always sent
`max_tokens` and `temperature`, and the adapter detected Groq with an isinstance check
on the real SDK class. OpenAI was never exercised.
"""
import json
import pathlib
import subprocess
import sys
from types import SimpleNamespace

import pytest
from pydantic import BaseModel, Field

from core import providers
from core.engine import SynapseEngine

ROOT = pathlib.Path(__file__).resolve().parents[2]


def _resp(text, usage=(11, 7), finish="stop"):
    u = SimpleNamespace(prompt_tokens=usage[0], completion_tokens=usage[1]) if usage else None
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason=finish)], usage=u)


class RateLimitError(Exception):
    pass


class BadRequestError(Exception):
    pass


def _client_class(module):
    class Fake:
        def __init__(self, script):
            self.script, self.calls = list(script), []
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        def _create(self, **kw):
            self.calls.append(kw)
            item = self.script.pop(0) if len(self.script) > 1 else self.script[0]
            if isinstance(item, Exception):
                raise item
            return item

    Fake.__module__ = module
    return Fake


FakeGroq = _client_class("groq._client")
FakeOpenAI = _client_class("openai._client")


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    slept = []
    monkeypatch.setattr(providers.time, "sleep", lambda s: slept.append(s))
    providers._NO_TEMPERATURE_MODELS.clear()
    return slept


MSGS = [{"role": "user", "content": "hi"}]


def test_groq_family_gets_max_tokens_and_reasoning_effort():
    c = FakeGroq([_resp("ok")])
    out = providers.complete(c, model="m", messages=MSGS, max_tokens=50, temperature=0.0, reasoning_effort="none")
    kw = c.calls[0]
    assert kw["max_tokens"] == 50 and kw["reasoning_effort"] == "none" and kw["temperature"] == 0.0
    assert "max_completion_tokens" not in kw
    assert (out.text, out.prompt_tokens, out.completion_tokens, out.finish_reason) == ("ok", 11, 7, "stop")


def test_openai_family_gets_max_completion_tokens_and_no_groq_kwargs():
    c = FakeOpenAI([_resp("ok")])
    providers.complete(c, model="gpt-x", messages=MSGS, max_tokens=50, temperature=0.0, reasoning_effort="none")
    kw = c.calls[0]
    assert kw["max_completion_tokens"] == 50
    assert "max_tokens" not in kw and "reasoning_effort" not in kw


def test_temperature_rejection_is_retried_once_and_remembered_per_model():
    c = FakeOpenAI([BadRequestError("Unsupported value: 'temperature' does not support 0.0"), _resp("ok")])
    assert providers.complete(c, model="o-mini", messages=MSGS, max_tokens=5, temperature=0.0).text == "ok"
    assert "temperature" in c.calls[0] and "temperature" not in c.calls[1]
    c.script = [_resp("again")]
    providers.complete(c, model="o-mini", messages=MSGS, max_tokens=5, temperature=0.0)
    assert "temperature" not in c.calls[2]                      # remembered: no wasted 400
    other = FakeOpenAI([_resp("x")])
    providers.complete(other, model="gpt-x", messages=MSGS, max_tokens=5, temperature=0.0)
    assert other.calls[0]["temperature"] == 0.0                 # per model, not global


def test_other_bad_requests_are_not_retried():
    c = FakeOpenAI([BadRequestError("context length exceeded"), _resp("never")])
    with pytest.raises(BadRequestError):
        providers.complete(c, model="m", messages=MSGS, max_tokens=5, temperature=0.0)
    assert len(c.calls) == 1


def test_rate_limits_back_off_with_a_cap_for_any_sdk(no_sleep, monkeypatch):
    monkeypatch.setenv("SYNAPSE_MAX_BACKOFF_S", "60")
    c = FakeOpenAI([RateLimitError("429"), RateLimitError("429"), _resp("ok")])
    assert providers.complete(c, model="m", messages=MSGS, max_tokens=5, temperature=0.0).text == "ok"
    assert len(no_sleep) == 2 and no_sleep[1] > no_sleep[0] > 0
    assert sum(no_sleep) <= 60


def test_rate_limit_gives_up_after_three_retries(no_sleep):
    c = FakeGroq([RateLimitError("429")])
    with pytest.raises(RateLimitError):
        providers.complete(c, model="m", messages=MSGS, max_tokens=5, temperature=0.0)
    assert len(c.calls) == 4 and len(no_sleep) == 3


def test_backoff_total_respects_the_env_cap(no_sleep, monkeypatch):
    monkeypatch.setenv("SYNAPSE_MAX_BACKOFF_S", "3")
    c = FakeGroq([RateLimitError("429")])
    with pytest.raises(RateLimitError):
        providers.complete(c, model="m", messages=MSGS, max_tokens=5, temperature=0.0)
    assert sum(no_sleep) <= 3.0


def test_think_blocks_are_stripped_and_missing_usage_is_zero():
    c = FakeGroq([_resp("<think>scratch\nwork</think>\n```python\nx=1\n```", usage=None)])
    out = providers.complete(c, model="m", messages=MSGS, max_tokens=5, temperature=0.0)
    assert "<think>" not in out.text and "```python" in out.text
    assert out.prompt_tokens == 0 and out.completion_tokens == 0


class Count(BaseModel):
    n: int = Field(gt=0)


CODE = 'import re\ndef count_task(raw_text: str) -> dict:\n    m = re.search(r"n=(\\d+)", raw_text)\n    return {"n": int(m.group(1)) if m else 0}\n'


def test_engine_end_to_end_with_openai_client(tmp_path, no_sleep):
    c = FakeOpenAI([_resp(json.dumps({"n": 5})), RateLimitError("429"), _resp(f"```python\n{CODE}```")])
    e = SynapseEngine("count_task", Count, "Extract n.", root=str(tmp_path), client=c,
                      persist_sampler_state=False, model_id="gpt-x")
    try:
        assert e.execute("n=5") == {"n": 5}
        assert e.live_version() == 1
        assert all("max_completion_tokens" in kw and "reasoning_effort" not in kw for kw in c.calls)
        assert len(no_sleep) == 1
    finally:
        e.close()


def test_core_imports_without_any_provider_sdk():
    code = ("import sys; sys.modules['groq'] = None; sys.modules['openai'] = None; "
            "import core; from core import SynapseClient, SynapseEngine; from core import providers; print('ok')")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and r.stdout.strip() == "ok", r.stderr[-1500:]


def test_adapter_detects_the_family_without_importing_sdks():
    from core import SynapseClient
    g = SynapseClient(FakeGroq([_resp("x")]))
    o = SynapseClient(FakeOpenAI([_resp("x")]))
    assert g._reasoning_effort == "none" and o._reasoning_effort is None


def test_pyproject_makes_provider_sdks_optional():
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    deps = text.split("dependencies = [", 1)[1].split("]", 1)[0]
    assert "groq" not in deps and "openai" not in deps
    assert 'groq = ["groq' in text and 'openai = ["openai' in text
