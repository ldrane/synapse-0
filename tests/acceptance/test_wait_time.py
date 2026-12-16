"""Acceptance: request latency excludes the time spent waiting on a quota.

Groq's free tier forces a pause between model calls (SYNAPSE_MIN_INTERVAL_S, 2.2 s in the clean runs)
and rate limits add backoff sleeps. The harness timed each request wall-clock, so every request that
reached the model carried that wait: the plain-LLM median of 2.5 s in run 3 is mostly our own pause.
These tests pin: providers counts every second it sleeps (pacing and backoff), the harness records
that wait per request as `wait_ms` and reports `latency_ms` without it, and the results file says so.
"""
import json
import pathlib
import sys
import time
from types import SimpleNamespace

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests" / "acceptance"))

from core import providers
from test_live_eval import FakeModel  # the shared test double


class Recorder:
    def __init__(self):
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="{}"), finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=3, completion_tokens=1),
        )


class RateLimitError(Exception):
    """Named like the SDKs' class: providers matches rate limits by class name."""


class AlwaysRateLimited(Recorder):
    def _create(self, **kw):
        raise RateLimitError("429 Too Many Requests")


def _call(client):
    return providers.complete(client, model="m", messages=[{"role": "user", "content": "x"}],
                              max_tokens=5, temperature=0.0)


@pytest.fixture
def fake_sleep(monkeypatch):
    """Record every sleep providers asks for, without sleeping."""
    asked = []
    monkeypatch.setattr(providers.time, "sleep", lambda s: asked.append(float(s)))
    return asked


# --- providers ------------------------------------------------------------------------------------

def test_no_wait_counts_nothing(monkeypatch, fake_sleep):
    monkeypatch.delenv("SYNAPSE_MIN_INTERVAL_S", raising=False)
    before = providers.waited_seconds()
    _call(Recorder())
    _call(Recorder())
    assert providers.waited_seconds() - before == 0.0
    assert fake_sleep == []


def test_pacing_waits_are_counted(monkeypatch, fake_sleep):
    monkeypatch.setenv("SYNAPSE_MIN_INTERVAL_S", "5")
    before = providers.waited_seconds()
    _call(Recorder())
    _call(Recorder())                                   # at least this one must wait the interval out
    assert fake_sleep, "the second call within 5 s must pace"
    assert providers.waited_seconds() - before == pytest.approx(sum(fake_sleep))


def test_rate_limit_backoff_is_counted(monkeypatch, fake_sleep):
    monkeypatch.delenv("SYNAPSE_MIN_INTERVAL_S", raising=False)
    monkeypatch.setenv("SYNAPSE_MAX_BACKOFF_S", "30")
    before = providers.waited_seconds()
    with pytest.raises(RateLimitError):
        _call(AlwaysRateLimited())
    assert len(fake_sleep) == 3                          # three capped backoff sleeps, then it gives up
    assert providers.waited_seconds() - before == pytest.approx(sum(fake_sleep))


def test_the_counter_only_grows():
    a = providers.waited_seconds()
    b = providers.waited_seconds()
    assert isinstance(a, float) and 0.0 <= a <= b


# --- harness --------------------------------------------------------------------------------------

class PacedModel(FakeModel):
    """Every call takes 30 ms of real time, 20 ms of which the counter reports as waiting."""

    waited = 0.0

    def _create(self, **kw):
        time.sleep(0.03)
        PacedModel.waited += 0.02
        return super()._create(**kw)


def test_rows_record_the_wait_and_latency_excludes_it(monkeypatch, tmp_path):
    from benchmarks import live_eval
    monkeypatch.delenv("SYNAPSE_MIN_INTERVAL_S", raising=False)
    monkeypatch.setattr(providers, "waited_seconds", lambda: PacedModel.waited)
    res = live_eval.run_eval(lambda: PacedModel(), provider="openai", model="m", runs=1,
                             out_path=str(tmp_path / "r.json"), domains=["shipment"])
    assert res["meta"]["latency_excludes_waits"] is True
    rows = res["runs"][0]["domains"]["shipment"]["records"]
    assert len(rows) == 150
    for row in rows:
        base, syn = row["baseline"], row["synapse"]
        assert base["wait_ms"] == pytest.approx(20.0, abs=0.01)                 # one call, one 20 ms wait
        assert 8.0 <= base["latency_ms"] < 1000.0                             # the 30 ms call minus the wait
        assert syn["wait_ms"] == pytest.approx(20.0 * syn["llm_calls"], abs=0.01 * (1 + syn["llm_calls"]))
        assert syn["latency_ms"] >= 0.0
        if syn["llm_calls"] == 0:
            assert syn["wait_ms"] == 0.0
    assert live_eval._validate_doc(json.loads(json.dumps(res))) == []


def test_rows_from_an_older_file_make_the_flag_false(monkeypatch, tmp_path):
    from benchmarks import live_eval
    monkeypatch.delenv("SYNAPSE_MIN_INTERVAL_S", raising=False)
    src = tmp_path / "source.json"
    live_eval.run_eval(lambda: FakeModel(), provider="openai", model="m", runs=1, out_path=str(src),
                       domains=["shipment"])
    old = json.loads(src.read_text())
    for row in old["runs"][0]["domains"]["shipment"]["records"]:
        row["baseline"].pop("wait_ms", None)                    # as an older file without wait_ms
    src.write_text(json.dumps(old))
    res = live_eval.run_eval(lambda: FakeModel(), provider="openai", model="m", runs=1,
                             out_path=str(tmp_path / "r.json"), domains=["shipment"],
                             baseline_from=str(src))
    assert res["meta"]["latency_excludes_waits"] is False


def test_the_committed_runs_from_older_versions_still_validate():
    from benchmarks import live_eval
    doc = json.loads((ROOT / "results" / "groq_qwen_portfolio_run3.json").read_text(encoding="utf-8"))
    assert "latency_excludes_waits" not in doc["meta"]
    assert live_eval._validate_doc(doc) == []
