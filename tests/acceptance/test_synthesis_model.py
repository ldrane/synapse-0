"""Acceptance: one model writes the parsers, another answers and audits.

On the real-world ssh_auth run (2026-12-15) Nemotron 3.5 Lightning answered all 150 lines correctly
but could not write a parser for them: every candidate missed the host name between the time and
`sshd[`, all 36 syntheses were rejected, and SYNAPSE-0 made 170 calls where the plain model made 150.
Qwen3.8-27B wrote one parser that is correct on all 150 lines (probe, same day). A parser is written
once and runs forever, so the model that writes it can be a stronger one than the model that answers
and audits every day. These tests pin that split: every synthesis call (cold start and repair) goes
to the synthesis client and model with that client's own reasoning setting, every other call stays
on the main client, the harness records both models, and nothing changes when no split is asked for.
"""
import json
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests" / "acceptance"))

from core.engine import SynapseEngine
from benchmarks.eval_corpus import domains as corpus
from test_live_eval import FakeModel  # the shared test double

NIM = "https://integrate.api.nvidia.com/v1/"


class Rec(FakeModel):
    """FakeModel that records every call as (model, is_synthesis, kwargs)."""

    def __init__(self, base_url=None):
        super().__init__()
        if base_url is not None:
            self.base_url = base_url
        self.log = []

    def _create(self, *, messages, **kw):
        prompt = "\n".join(str(m.get("content", "")) for m in messages)
        self.log.append((kw.get("model"), "program synthesis" in prompt, kw))
        return super()._create(messages=messages, **kw)


class GroqRec(Rec):
    pass


GroqRec.__module__ = "groq._client"


def _run(tmp_path, main, synth=None, **extra):
    from benchmarks import live_eval
    kw = dict(provider="nvidia", model="main-model", runs=1, out_path=str(tmp_path / "r.json"),
              domains=["shipment"])
    if synth is not None:
        kw.update(synthesis_make_client=lambda: synth, synthesis_provider="groq", synthesis_model="synth-model")
    kw.update(extra)
    return live_eval.run_eval(lambda: main, **kw)


def test_synthesis_goes_to_the_synthesis_model_and_everything_else_stays(monkeypatch, tmp_path):
    monkeypatch.delenv("SYNAPSE_MIN_INTERVAL_S", raising=False)
    main, synth = Rec(NIM), GroqRec()
    res = _run(tmp_path, main, synth)
    assert synth.log and all(is_syn for _, is_syn, _ in synth.log)
    assert all(model == "synth-model" for model, _, _ in synth.log)
    assert main.log and not any(is_syn for _, is_syn, _ in main.log)
    assert all(model == "main-model" for model, _, _ in main.log)
    # each call is shaped for its own provider family
    assert all(kw.get("reasoning_effort") == "none" and "max_tokens" in kw for _, _, kw in synth.log)
    assert all(kw.get("extra_body") == {"chat_template_kwargs": {"enable_thinking": False}}
               for _, _, kw in main.log)
    assert res["meta"]["synthesis_provider"] == "groq"
    assert res["meta"]["synthesis_model"] == "synth-model"
    tel = res["runs"][0]["domains"]["shipment"]["telemetry"]
    assert tel["synthesis_calls"] == len(synth.log)
    # the synthesis model's calls are part of SYNAPSE-0's cost, never hidden from it
    assert res["aggregates"]["synapse"]["llm_calls"] + 150 == len(main.log) + len(synth.log)
    assert live_eval_valid(res)


def live_eval_valid(res):
    from benchmarks import live_eval
    return live_eval._validate_doc(json.loads(json.dumps(res))) == []


def test_without_a_split_one_client_does_everything(monkeypatch, tmp_path):
    monkeypatch.delenv("SYNAPSE_MIN_INTERVAL_S", raising=False)
    main = Rec(NIM)
    res = _run(tmp_path, main)
    assert any(is_syn for _, is_syn, _ in main.log) and any(not is_syn for _, is_syn, _ in main.log)
    assert all(model == "main-model" for model, _, _ in main.log)
    assert res["meta"]["synthesis_provider"] is None and res["meta"]["synthesis_model"] is None


def test_half_a_split_is_refused(tmp_path):
    with pytest.raises(ValueError):
        SynapseEngine("t", corpus.Shipment, "x", root=str(tmp_path), synthesis_client=Rec())
    with pytest.raises(ValueError):
        SynapseEngine("t", corpus.Shipment, "x", root=str(tmp_path), synthesis_model_id="m")
    with pytest.raises(ValueError):
        _run(tmp_path, Rec(NIM), None, synthesis_model="synth-model")


def test_resume_refuses_a_different_synthesis_model(monkeypatch, tmp_path):
    monkeypatch.delenv("SYNAPSE_MIN_INTERVAL_S", raising=False)
    _run(tmp_path, Rec(NIM), GroqRec())
    with pytest.raises(ValueError):
        _run(tmp_path, Rec(NIM), None, resume=True)
    with pytest.raises(ValueError):
        _run(tmp_path, Rec(NIM), GroqRec(), resume=True, synthesis_model="other")


def test_cli_wires_the_synthesis_model(monkeypatch, tmp_path):
    from benchmarks import live_eval
    seen = {}

    def fake_run_eval(make_client, **kw):
        seen.update(kw)
        return {"meta": {"complete": False, "stopped": "x"}}

    monkeypatch.setattr(live_eval, "run_eval", fake_run_eval)
    monkeypatch.setattr(live_eval, "_live_make_client", lambda provider: (lambda: provider))
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test")
    monkeypatch.setenv("GROQ_API_KEY", "gsk-test")
    base = ["--live", "--provider", "nvidia", "--model", "nvidia/x", "--runs", "1", "--domains", "ssh_auth"]
    assert live_eval.main(base + ["--synthesis-provider", "groq", "--synthesis-model", "qwen/q"]) == 3
    assert seen["synthesis_provider"] == "groq" and seen["synthesis_model"] == "qwen/q"
    assert seen["synthesis_make_client"]() == "groq"
    assert "synth-qwen-q" in pathlib.Path(seen["out_path"]).name
    seen.clear()
    assert live_eval.main(base) == 3
    assert seen.get("synthesis_make_client") is None and seen.get("synthesis_model") is None
    assert "synth" not in pathlib.Path(seen["out_path"]).name
    assert live_eval.main(base + ["--synthesis-model", "qwen/q"]) == 2            # half a split
    monkeypatch.delenv("GROQ_API_KEY")
    assert live_eval.main(base + ["--synthesis-provider", "groq", "--synthesis-model", "qwen/q"]) == 2


def test_committed_runs_still_validate():
    from benchmarks import live_eval
    for name in ("groq_qwen_portfolio_run3.json", "nvidia_nemotron_portfolio_run1.json"):
        path = ROOT / "results" / name
        if path.exists():
            assert live_eval._validate_doc(json.loads(path.read_text(encoding="utf-8"))) == [], name
