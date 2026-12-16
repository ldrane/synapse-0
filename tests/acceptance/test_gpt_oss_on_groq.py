"""Acceptance: GPT-OSS on Groq gets a reasoning setting it accepts.

A probe (2026-12-14): Groq rejects `reasoning_effort="none"` for `openai/gpt-oss-120b`
("must be one of low, medium, or high"), so every call of a second-model run would fail. GPT-OSS
cannot turn reasoning off; the closest setting is the lowest effort with the reasoning text left out
of the response (`include_reasoning=False`, per Groq's reasoning docs). These tests pin that mapping
for GPT-OSS on Groq only, and that every other model and provider is sent exactly what it was before.
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests" / "acceptance"))

from core import providers
from test_nvidia_free_tier import GroqRecorder, Recorder, NIM  # shared test doubles


def _call(client, model, effort):
    providers.complete(client, model=model, messages=[{"role": "user", "content": "x"}],
                       max_tokens=300, temperature=0.0, reasoning_effort=effort)
    return client.kwargs[-1]


def test_none_becomes_low_with_reasoning_hidden_for_gpt_oss(monkeypatch):
    monkeypatch.delenv("SYNAPSE_MIN_INTERVAL_S", raising=False)
    for model in ("openai/gpt-oss-120b", "openai/gpt-oss-20b"):
        kw = _call(GroqRecorder(), model, "none")
        assert kw["reasoning_effort"] == "low"
        assert kw["include_reasoning"] is False
        assert kw["max_tokens"] == 300


def test_an_explicit_effort_is_kept_for_gpt_oss(monkeypatch):
    monkeypatch.delenv("SYNAPSE_MIN_INTERVAL_S", raising=False)
    kw = _call(GroqRecorder(), "openai/gpt-oss-120b", "high")
    assert kw["reasoning_effort"] == "high"
    assert kw["include_reasoning"] is False
    kw = _call(GroqRecorder(), "openai/gpt-oss-120b", None)
    assert "reasoning_effort" not in kw and "include_reasoning" not in kw


def test_other_groq_models_are_unchanged(monkeypatch):
    monkeypatch.delenv("SYNAPSE_MIN_INTERVAL_S", raising=False)
    kw = _call(GroqRecorder(), "qwen/qwen3.8-27b", "none")
    assert kw["reasoning_effort"] == "none"
    assert "include_reasoning" not in kw


def test_other_providers_are_unchanged(monkeypatch):
    monkeypatch.delenv("SYNAPSE_MIN_INTERVAL_S", raising=False)
    kw = _call(Recorder(NIM), "openai/gpt-oss-120b", "none")
    assert "include_reasoning" not in kw and "reasoning_effort" not in kw
    assert kw["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
    kw = _call(Recorder("https://api.openai.com/v1/"), "gpt-oss-120b", "none")
    assert "include_reasoning" not in kw and "reasoning_effort" not in kw
