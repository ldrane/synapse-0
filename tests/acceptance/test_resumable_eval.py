"""Acceptance: a live run survives a free-tier quota and spends less of it.

A run can be interrupted by a free-tier quota: if results were written only at the
end, one exhausted limit would discard every finished domain, and each run would
re-pay the 450 baseline calls already measured on the same model and corpus. These
tests pin a checkpoint after every domain, a clean stop on the first exhausted rate
limit (the interrupted domain is discarded, never half-recorded), --resume,
--domains, and reuse of an earlier baseline lane (labeled as reused,
provider/model/corpus checked).
"""
import json
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests" / "acceptance"))

from test_live_eval import FakeModel  # the shared test double


class RateLimitError(Exception):
    """Named like the SDKs' class: providers matches rate limits by class name."""


class Throttled(FakeModel):
    def __init__(self):
        super().__init__()
        self.chat.completions.create = self._refuse

    def _refuse(self, **kw):
        self.calls += 1
        raise RateLimitError("429 Too Many Requests")


@pytest.fixture(autouse=True)
def _no_waiting(monkeypatch):
    monkeypatch.setenv("SYNAPSE_MAX_BACKOFF_S", "0")
    monkeypatch.delenv("SYNAPSE_MIN_INTERVAL_S", raising=False)


def _factory(*kinds):
    made = []

    def make():
        made.append(kinds[min(len(made), len(kinds) - 1)]())
        return made[-1]

    return make, made


# --- checkpoint, stop, resume ---------------------------------------------------------------

def test_a_quota_stop_keeps_finished_domains_and_resume_completes_the_run(tmp_path):
    from benchmarks import live_eval
    out = tmp_path / "r.json"
    make, made = _factory(FakeModel, Throttled)
    res = live_eval.run_eval(make, provider="nvidia", model="m", runs=1, out_path=str(out),
                             domains=["shipment", "payment_notice"], heal_strategy="portfolio",
                             stop_on_rate_limit=True)
    assert res["meta"]["complete"] is False
    assert "payment_notice" in res["meta"]["stopped"]
    assert res["meta"]["rate_limited_calls"] == 0                 # the interrupted domain is discarded
    on_disk = json.loads(out.read_text())
    assert list(on_disk["runs"][0]["domains"]) == ["shipment"]
    assert any("complete" in p for p in live_eval._validate_doc(on_disk))
    shipment_rows = on_disk["runs"][0]["domains"]["shipment"]["records"]

    make2, made2 = _factory(FakeModel)
    done = live_eval.run_eval(make2, provider="nvidia", model="m", runs=1, out_path=str(out),
                              domains=["shipment", "payment_notice"], heal_strategy="portfolio",
                              resume=True, stop_on_rate_limit=True)
    assert len(made2) == 1                                        # shipment was not run again
    assert done["meta"]["complete"] is True
    assert set(done["runs"][0]["domains"]) == {"shipment", "payment_notice"}
    assert done["runs"][0]["domains"]["shipment"]["records"] == shipment_rows
    assert len(done["runs"][0]["domains"]["payment_notice"]["records"]) == 150
    assert live_eval._validate_doc(json.loads(out.read_text())) == []
    assert done["aggregates"]["baseline"]["llm_calls"] == 300     # aggregates span both sessions


def test_every_finished_domain_is_on_disk_before_the_next_starts(tmp_path):
    from benchmarks import live_eval
    out = tmp_path / "r.json"
    seen = []

    def make():
        if out.exists():
            seen.append(sorted(json.loads(out.read_text())["runs"][0]["domains"]))
        return FakeModel()

    live_eval.run_eval(make, provider="openai", model="m", runs=1, out_path=str(out),
                       domains=["shipment", "payment_notice", "access_log"])
    assert seen == [["shipment"], ["payment_notice", "shipment"]]


def test_resume_refuses_a_different_configuration(tmp_path):
    from benchmarks import live_eval
    out = tmp_path / "r.json"
    live_eval.run_eval(lambda: FakeModel(), provider="openai", model="m", runs=1, out_path=str(out),
                       domains=["shipment"], heal_strategy="rewrite")
    with pytest.raises(ValueError):
        live_eval.run_eval(lambda: FakeModel(), provider="openai", model="m", runs=1, out_path=str(out),
                           domains=["shipment"], heal_strategy="portfolio", resume=True)
    with pytest.raises(ValueError):
        live_eval.run_eval(lambda: FakeModel(), provider="openai", model="other", runs=1,
                           out_path=str(out), domains=["shipment"], resume=True)


def test_without_stop_on_rate_limit_exhausted_limits_are_still_recorded(tmp_path):
    from benchmarks import live_eval
    res = live_eval.run_eval(lambda: Throttled(), provider="nvidia", model="m", runs=1,
                             out_path=str(tmp_path / "r.json"), domains=["shipment"])
    assert res["meta"]["complete"] is True and res["meta"]["rate_limited_calls"] > 0


def test_files_from_older_versions_still_validate(tmp_path):
    from benchmarks import live_eval
    res = live_eval.run_eval(lambda: FakeModel(), provider="openai", model="m", runs=1,
                             out_path=str(tmp_path / "r.json"), domains=["shipment"])
    doc = json.loads(json.dumps(res))
    for key in ("complete", "baseline_from", "heal_strategy"):
        doc["meta"].pop(key, None)
    assert live_eval._validate_doc(doc) == []


# --- baseline reuse ------------------------------------------------------------------------------

def test_a_reused_baseline_costs_no_calls_and_is_labeled(tmp_path):
    from benchmarks import live_eval
    src = tmp_path / "source.json"
    live_eval.run_eval(lambda: FakeModel(), provider="nvidia", model="m", runs=1, out_path=str(src),
                       domains=["shipment"], heal_strategy="rewrite")
    source_rows = {r["idx"]: r["baseline"]
                   for r in json.loads(src.read_text())["runs"][0]["domains"]["shipment"]["records"]}

    make, made = _factory(FakeModel)
    res = live_eval.run_eval(make, provider="nvidia", model="m", runs=1, out_path=str(tmp_path / "pf.json"),
                             domains=["shipment"], heal_strategy="portfolio", baseline_from=str(src))
    rows = res["runs"][0]["domains"]["shipment"]["records"]
    synapse_calls = sum(r["synapse"]["llm_calls"] for r in rows)
    assert made[0].calls == synapse_calls                          # not one baseline call made
    for r in rows:
        assert r["baseline"]["reused"] is True
        assert {k: v for k, v in r["baseline"].items() if k != "reused"} == source_rows[r["idx"]]
    assert res["meta"]["baseline_from"]["file"] == "source.json"
    assert live_eval._validate_doc(res) == []
    assert any("reused" in line for line in live_eval._summary_lines(res, "x"))


def test_a_baseline_from_another_model_or_corpus_slice_is_refused(tmp_path):
    from benchmarks import live_eval
    src = tmp_path / "source.json"
    live_eval.run_eval(lambda: FakeModel(), provider="nvidia", model="m", runs=1, out_path=str(src),
                       domains=["shipment"])
    with pytest.raises(ValueError):
        live_eval.run_eval(lambda: FakeModel(), provider="nvidia", model="other", runs=1,
                           out_path=str(tmp_path / "a.json"), domains=["shipment"], baseline_from=str(src))
    with pytest.raises(ValueError):
        live_eval.run_eval(lambda: FakeModel(), provider="nvidia", model="m", runs=1,
                           out_path=str(tmp_path / "b.json"), domains=["payment_notice"],
                           baseline_from=str(src))


# --- domains and CLI ---------------------------------------------------------------------------------

def test_unknown_domains_are_refused(tmp_path):
    from benchmarks import live_eval
    with pytest.raises(ValueError):
        live_eval.run_eval(lambda: FakeModel(), provider="openai", model="m", runs=1,
                           out_path=str(tmp_path / "r.json"), domains=["invoices"])


def test_cli_passes_domains_resume_and_baseline_and_exits_3_when_stopped(monkeypatch, tmp_path, capsys):
    from benchmarks import live_eval
    seen = {}

    def fake_run_eval(make_client, **kw):
        seen.update(kw)
        return {"meta": {"complete": False, "stopped": "payment_notice (run 0) hit an exhausted rate limit"}}

    monkeypatch.setattr(live_eval, "run_eval", fake_run_eval)
    monkeypatch.setattr(live_eval, "_live_make_client", lambda provider: (lambda: None))
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test")
    partial = tmp_path / "partial.json"
    code = live_eval.main(["--live", "--provider", "nvidia", "--model", "nvidia/x", "--runs", "1",
                           "--domains", "shipment,access_log", "--resume", str(partial),
                           "--baseline-from", "results/run2.json"])
    assert code == 3
    assert seen["domains"] == ("shipment", "access_log")
    assert seen["resume"] is True and seen["out_path"] == str(partial)
    assert seen["baseline_from"] == "results/run2.json"
    assert seen["stop_on_rate_limit"] is True
    assert f"--resume {partial}" in capsys.readouterr().err
    assert live_eval.main(["--live", "--provider", "nvidia", "--model", "x", "--domains", "nope"]) == 2
