"""Acceptance: the harness runs one real-world domain beside the synthetic corpus.

Every clean result so far comes from the 450 generated records. `ssh_auth` is 150 real OpenSSH log
lines from Loghub, labeled from the dataset itself (structured CSV columns and a fixed rule per event
template), never by a model. These tests pin the data and that the harness accepts the
domain through --domains, run_eval and --dry-run while the default run stays the 450 synthetic records.
"""
import json
import os
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests" / "acceptance"))

from benchmarks.eval_corpus import build_ssh_auth as build
from benchmarks.eval_corpus import domains as corpus
from test_live_eval import FakeModel  # the shared test double

SYNTHETIC = ("access_log", "payment_notice", "shipment")
FAILED = {"failed_password": True, "pam_auth_failure": True, "disconnect": False,
          "connection_closed": False, "no_identification": False}


# --- data ------------------------------------------------------------------------------------

def test_the_real_corpus_is_well_formed():
    assert corpus.REAL_DOMAINS == ("ssh_auth",)
    recs = corpus.load("ssh_auth")
    assert [r["idx"] for r in recs] == list(range(1, 151))
    assert [r["regime"] for r in recs] == ["train"] * 90 + ["drift"] * 30 + ["holdout"] * 30
    assert len({r["source_line"] for r in recs}) == 150
    for rec in recs:
        assert corpus.check_record("ssh_auth", rec) == [], rec["idx"]
        exp = rec["expected"]
        assert exp["failed_auth"] is FAILED[rec["format"]]
        assert f"sshd[{exp['pid']}]" in rec["text"] and exp["time"] in rec["text"]
    seen = {r["format"] for r in recs if r["regime"] != "holdout"}
    assert {r["format"] for r in recs if r["regime"] == "holdout"}.isdisjoint(seen)
    assert {r["expected"]["failed_auth"] for r in recs if r["regime"] == "train"} == {True, False}


def test_the_build_rules_on_a_small_sample(tmp_path):
    log = tmp_path / "x.log"
    csv = tmp_path / "x.csv"
    log.write_text(
        "Dec 10 06:55:48 LabSZ sshd[24200]: Failed password for root from 1.2.3.4 port 22 ssh2\n"
        "Dec 10 06:55:49 LabSZ sshd[24201]: pam_unix(sshd:auth): authentication failure; logname= uid=0 "
        "euid=0 tty=ssh ruser= rhost=host.example.com \n"
        "Dec 10 06:55:50 LabSZ sshd[24202]: Connection closed by 5.6.7.8 [preauth]\n", encoding="utf-8")
    pam = "pam_unix(sshd:auth): authentication failure; logname= uid=<*> euid=<*> tty=ssh ruser= rhost=<*>"
    csv.write_text(
        "LineId,Date,Day,Time,Component,Pid,Content,EventId,EventTemplate\n"
        "1,Dec,10,06:55:48,LabSZ,24200,Failed password for root from 1.2.3.4 port 22 ssh2,E9,"
        "Failed password for <*> from <*> port <*> ssh2\n"
        f"2,Dec,10,06:55:49,LabSZ,24201,pam_unix(sshd:auth): authentication failure; logname= uid=0 euid=0 "
        f"tty=ssh ruser= rhost=host.example.com,E19,{pam}\n"
        "3,Dec,10,06:55:50,LabSZ,24202,Connection closed by 5.6.7.8 [preauth],E2,Connection closed by <*> [preauth]\n",
        encoding="utf-8")
    plan = [(regime, 1, templates) for regime, _, templates in build.PLAN]
    with pytest.raises(SystemExit):        # the PAM line names a host, not an IPv4 address: skipped
        build.build(str(log), str(csv), plan=plan, verify=False)
    out = build.build(str(log), str(csv), plan=[plan[0], plan[2]], verify=False)
    assert [r["expected"] for r in out] == [
        {"day": 10, "time": "06:55:48", "pid": 24200, "source_ip": "1.2.3.4", "failed_auth": True},
        {"day": 10, "time": "06:55:50", "pid": 24202, "source_ip": "5.6.7.8", "failed_auth": False},
    ]
    with pytest.raises(SystemExit):        # the real build only accepts the pinned Loghub files
        build.build(str(log), str(csv))


# --- harness -------------------------------------------------------------------------------

class SshFake(FakeModel):
    def __init__(self):
        super().__init__()
        for rec in corpus.load("ssh_auth"):
            self.by_text[rec["text"]] = ("ssh_auth", rec)


def test_run_eval_runs_the_real_domain(monkeypatch, tmp_path):
    from benchmarks import live_eval
    monkeypatch.delenv("SYNAPSE_MIN_INTERVAL_S", raising=False)
    res = live_eval.run_eval(lambda: SshFake(), provider="nvidia", model="m", runs=1,
                             out_path=str(tmp_path / "r.json"), domains=["ssh_auth"])
    assert res["meta"]["domains"] == ["ssh_auth"] and res["meta"]["complete"] is True
    rows = res["runs"][0]["domains"]["ssh_auth"]["records"]
    assert len(rows) == 150
    assert res["aggregates"]["baseline"]["field_accuracy"]["all"] == 1.0
    assert live_eval._validate_doc(json.loads(json.dumps(res))) == []


def test_the_default_run_is_still_the_synthetic_corpus():
    from benchmarks import live_eval
    assert tuple(live_eval.DOMAINS) == SYNTHETIC


def test_cli_accepts_the_real_domain_and_still_refuses_unknown_ones(monkeypatch):
    from benchmarks import live_eval
    seen = {}

    def fake_run_eval(make_client, **kw):
        seen.update(kw)
        return {"meta": {"complete": False, "stopped": "ssh_auth (run 0) hit an exhausted rate limit"}}

    monkeypatch.setattr(live_eval, "run_eval", fake_run_eval)
    monkeypatch.setattr(live_eval, "_live_make_client", lambda provider: (lambda: None))
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test")
    code = live_eval.main(["--live", "--provider", "nvidia", "--model", "x", "--runs", "1", "--domains", "ssh_auth"])
    assert code == 3 and seen["domains"] == ("ssh_auth",)          # accepted, run, stopped by the fake
    assert live_eval.main(["--live", "--provider", "nvidia", "--model", "x", "--domains", "ssh,nope"]) == 2


def test_dry_run_checks_the_real_domain_too():
    r = subprocess.run([sys.executable, "-m", "benchmarks.live_eval", "--dry-run"], cwd=ROOT,
                       capture_output=True, text=True, timeout=120, env=os.environ.copy())
    assert r.returncode == 0, r.stderr[-1500:]
    assert "total: 450 records" in r.stdout
    assert "ssh_auth: 150 records" in r.stdout
