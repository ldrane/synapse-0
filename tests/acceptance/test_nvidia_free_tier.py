"""Acceptance: run the live evaluation on NVIDIA's free endpoints, cleanly.

Groq's free tier caps a day at 1,000 requests / 200K tokens: the evaluation would take days and
quota failures would be recorded as model failures. NVIDIA's free endpoints (build.nvidia.com,
~40 requests/minute) fit the run in one sitting. A probe (2026-12-05) showed that
`nvidia/nemotron-3.5-lightning-30b-a3b` accepts `max_completion_tokens` and turns thinking off only
via `extra_body={"chat_template_kwargs": {"enable_thinking": False}}`. These tests pin:
the `nvidia` family, its no-thinking mapping in BOTH lanes, request pacing, and that a results file
touched by exhausted rate limits can never validate.
"""
import json
import os
import pathlib
import subprocess
import sys
import time
import types
from types import SimpleNamespace

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests" / "acceptance"))

from core import providers
from test_live_eval import FakeModel  # the shared test double

NIM = "https://integrate.api.nvidia.com/v1/"
THINKING_OFF = {"chat_template_kwargs": {"enable_thinking": False}}


class Recorder:
    """OpenAI-shaped client that records every create() kwargs and answers '{}'."""

    def __init__(self, base_url=None):
        if base_url is not None:
            self.base_url = base_url
        self.kwargs = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.kwargs.append(kw)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="{}"), finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=3, completion_tokens=1),
        )


class GroqRecorder(Recorder):
    pass


GroqRecorder.__module__ = "groq._client"


class RateLimitError(Exception):
    """Named like the SDKs' class: providers matches rate limits by class name."""


class AlwaysRateLimited(Recorder):
    def _create(self, **kw):
        self.kwargs.append(kw)
        raise RateLimitError("429 Too Many Requests")


def _call(client, effort="none"):
    return providers.complete(client, model="m", messages=[{"role": "user", "content": "x"}],
                              max_tokens=300, temperature=0.0, reasoning_effort=effort)


# --- family -----------------------------------------------------------------------------

def test_nvidia_family_is_detected_by_exact_host():
    assert providers.family(Recorder(NIM)) == "nvidia"
    assert providers.family(Recorder("https://integrate.api.nvidia.com/v1")) == "nvidia"
    assert providers.family(Recorder("https://api.openai.com/v1/")) == "openai"
    assert providers.family(Recorder()) == "openai"                     # no base_url at all
    # host match, not substring match
    assert providers.family(Recorder("https://proxy.example.com/integrate.api.nvidia.com/v1")) == "openai"
    assert providers.family(Recorder("https://integrate.api.nvidia.com.evil.io/v1")) == "openai"
    assert providers.family(GroqRecorder()) == "groq"


def test_no_thinking_setting_per_family():
    assert providers.no_thinking(GroqRecorder()) == "none"
    assert providers.no_thinking(Recorder(NIM)) == "none"
    assert providers.no_thinking(Recorder("https://api.openai.com/v1/")) is None


# --- parameter mapping ----------------------------------------------------------------------

def test_nvidia_none_turns_thinking_off_through_the_chat_template():
    c = Recorder(NIM)
    _call(c, "none")
    kw = c.kwargs[-1]
    assert kw["max_completion_tokens"] == 300 and "max_tokens" not in kw
    assert kw["extra_body"] == THINKING_OFF
    assert "reasoning_effort" not in kw


def test_nvidia_without_effort_sends_neither_setting():
    c = Recorder(NIM)
    _call(c, None)
    kw = c.kwargs[-1]
    assert "extra_body" not in kw and "reasoning_effort" not in kw
    assert kw["max_completion_tokens"] == 300


def test_openai_and_groq_mapping_unchanged():
    o = Recorder("https://api.openai.com/v1/")
    _call(o, "none")
    assert "extra_body" not in o.kwargs[-1] and "reasoning_effort" not in o.kwargs[-1]
    assert o.kwargs[-1]["max_completion_tokens"] == 300
    g = GroqRecorder()
    _call(g, "none")
    assert g.kwargs[-1]["reasoning_effort"] == "none" and g.kwargs[-1]["max_tokens"] == 300
    assert "extra_body" not in g.kwargs[-1]


def test_synapse_client_turns_thinking_off_on_nvidia(tmp_path):
    from core import SynapseClient
    assert SynapseClient(Recorder(NIM), root=str(tmp_path))._reasoning_effort == "none"
    assert SynapseClient(Recorder("https://api.openai.com/v1/"), root=str(tmp_path))._reasoning_effort is None


# --- pacing ---------------------------------------------------------------------------------

def test_min_interval_paces_every_request(monkeypatch):
    monkeypatch.setenv("SYNAPSE_MIN_INTERVAL_S", "0.25")
    c = Recorder(NIM)
    _call(c)                                   # may wait out a call made by an earlier test
    t0 = time.monotonic()
    for _ in range(3):
        _call(c)
    assert time.monotonic() - t0 >= 0.70       # 3 paced gaps of 0.25 s


def test_no_pacing_by_default(monkeypatch):
    monkeypatch.delenv("SYNAPSE_MIN_INTERVAL_S", raising=False)
    c = Recorder(NIM)
    t0 = time.monotonic()
    for _ in range(5):
        _call(c)
    assert time.monotonic() - t0 < 0.2


def test_pacing_also_applies_to_rate_limit_retries(monkeypatch):
    monkeypatch.setenv("SYNAPSE_MIN_INTERVAL_S", "0.2")
    monkeypatch.setenv("SYNAPSE_MAX_BACKOFF_S", "0")   # backoff sleeps nothing: only pacing remains
    c = AlwaysRateLimited(NIM)
    _call(Recorder(NIM))                                # settle the pacing clock
    t0 = time.monotonic()
    with pytest.raises(RateLimitError):
        _call(c)
    assert len(c.kwargs) == 4                           # 1 attempt + 3 retries, unchanged
    assert time.monotonic() - t0 >= 0.75                # 4 paced attempts of 0.2 s


# --- rate-limit accounting ------------------------------------------------------------------------

def test_exhausted_rate_limits_are_counted(monkeypatch):
    monkeypatch.setenv("SYNAPSE_MAX_BACKOFF_S", "0")
    monkeypatch.delenv("SYNAPSE_MIN_INTERVAL_S", raising=False)
    before = providers.rate_limit_failures()
    for _ in range(2):
        with pytest.raises(RateLimitError):
            _call(AlwaysRateLimited(NIM))
    _call(Recorder(NIM))                                # a success does not count
    assert providers.rate_limit_failures() - before == 2


# --- harness ---------------------------------------------------------------------------------------

class FakeNvidiaModel(FakeModel):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.base_url = NIM
        self.kwargs = []
        inner = self._create

        def recording(**k):
            self.kwargs.append(k)
            return inner(**k)

        self.chat.completions.create = recording


def test_both_lanes_send_identical_thinking_off_settings_on_nvidia(tmp_path, monkeypatch):
    monkeypatch.delenv("SYNAPSE_MIN_INTERVAL_S", raising=False)
    from benchmarks import live_eval
    made = []

    def make():
        made.append(FakeNvidiaModel())
        return made[-1]

    res = live_eval.run_eval(make, provider="nvidia", model="nvidia/nemotron-x", runs=1,
                             domains=["shipment"], out_path=str(tmp_path / "r.json"))
    calls = [k for m in made for k in m.kwargs]
    assert calls
    assert all(k.get("extra_body") == THINKING_OFF for k in calls)
    assert all("reasoning_effort" not in k and "max_tokens" not in k for k in calls)
    assert res["meta"]["provider"] == "nvidia"
    assert res["meta"]["rate_limited_calls"] == 0


def test_rate_limited_results_never_validate(tmp_path, monkeypatch):
    monkeypatch.setenv("SYNAPSE_MAX_BACKOFF_S", "0")
    monkeypatch.delenv("SYNAPSE_MIN_INTERVAL_S", raising=False)
    from benchmarks import live_eval
    out = tmp_path / "limited.json"
    res = live_eval.run_eval(lambda: AlwaysRateLimited(NIM), provider="nvidia", model="m", runs=1,
                             domains=["shipment"], out_path=str(out))
    assert res["meta"]["rate_limited_calls"] > 0
    problems = live_eval._validate_doc(json.loads(out.read_text()))
    assert any("rate_limited_calls" in p for p in problems)
    v = subprocess.run([sys.executable, "-m", "benchmarks.live_eval", "--validate", str(out)], cwd=ROOT,
                       capture_output=True, text=True, timeout=120, env=os.environ.copy())
    assert v.returncode == 1


def test_clean_results_validate_and_missing_counter_does_not(tmp_path, monkeypatch):
    monkeypatch.delenv("SYNAPSE_MIN_INTERVAL_S", raising=False)
    from benchmarks import live_eval
    out = tmp_path / "clean.json"
    live_eval.run_eval(lambda: FakeNvidiaModel(), provider="nvidia", model="m", runs=1,
                       domains=["shipment"], out_path=str(out))
    doc = json.loads(out.read_text())
    assert live_eval._validate_doc(doc) == []
    del doc["meta"]["rate_limited_calls"]
    assert any("rate_limited_calls" in p for p in live_eval._validate_doc(doc))


def test_cli_nvidia_needs_its_own_key(monkeypatch):
    env = {k: v for k, v in os.environ.items() if k not in ("NVIDIA_API_KEY",)}
    r = subprocess.run([sys.executable, "-m", "benchmarks.live_eval", "--live", "--provider", "nvidia",
                        "--model", "nvidia/nemotron-x", "--runs", "1"], cwd=ROOT,
                       capture_output=True, text=True, timeout=120, env=env)
    assert r.returncode == 2
    assert "NVIDIA_API_KEY" in r.stderr


def test_live_client_targets_nim_and_paces_under_40_rpm(monkeypatch):
    from benchmarks import live_eval
    seen = {}

    class OpenAI:
        def __init__(self, **kw):
            seen.update(kw)

    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=OpenAI))
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test")
    # setenv first so monkeypatch records the variable and undoes setdefault's 1.6 afterwards
    monkeypatch.setenv("SYNAPSE_MIN_INTERVAL_S", "0")
    monkeypatch.delenv("SYNAPSE_MIN_INTERVAL_S")
    live_eval._live_make_client("nvidia")()
    assert seen == {"base_url": "https://integrate.api.nvidia.com/v1", "api_key": "nvapi-test"}
    assert float(os.environ["SYNAPSE_MIN_INTERVAL_S"]) >= 1.5          # <= 40 requests/minute
    monkeypatch.setenv("SYNAPSE_MIN_INTERVAL_S", "3")
    live_eval._live_make_client("nvidia")
    assert os.environ["SYNAPSE_MIN_INTERVAL_S"] == "3"                  # a user override wins
