"""Acceptance: the live evaluation harness and its corpus.

Every README number must come from a run where a real model writes and audits every
parser, on a corpus no parser was co-written with. These tests pin the corpus and
drive the harness offline with a scripted fake model; the live run needs an API key.
"""
import json
import os
import pathlib
import re
import subprocess
import sys
from types import SimpleNamespace


ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from benchmarks.eval_corpus import domains as corpus

DOMAINS = ("access_log", "payment_notice", "shipment")


# --- corpus (data) ---------------------------------------------------------

def test_corpus_is_reproducible_and_self_consistent():
    for d in DOMAINS:
        on_disk = corpus.load(d)
        assert on_disk == json.loads(json.dumps(corpus.generate(d))), d   # byte-for-byte regenerable
        assert len(on_disk) == 150
        assert [r["regime"] for r in on_disk] == ["train"] * 90 + ["drift"] * 30 + ["holdout"] * 30
        for rec in on_disk:
            assert corpus.check_record(d, rec) == [], (d, rec["idx"])
        train_drift_formats = {r["format"] for r in on_disk if r["regime"] != "holdout"}
        assert {r["format"] for r in on_disk if r["regime"] == "holdout"}.isdisjoint(train_drift_formats)


# --- scripted fake model ---------------------------------------------------------------

_TEXT = re.compile(r'(?:TEXT|EXAMPLE INPUT):\n"""(.*?)"""', re.S)
_NAME = re.compile(r"named `(\w+)\(raw_text")


def _lookup_code(func, table):
    return f"def {func}(raw_text: str) -> dict:\n    T = {table!r}\n    return dict(T.get(raw_text, {{}}))\n"


class FakeModel:
    """OpenAI-shaped. Oracle/baseline prompts get the answer key (optionally corrupted);
    synthesis prompts get a lookup-table parser. Usage is reported on every call."""

    def __init__(self, hallucinate=lambda domain, rec: False):
        self.by_text = {}
        for d in DOMAINS:
            for rec in corpus.load(d):
                self.by_text[rec["text"]] = (d, rec)
        self.hallucinate = hallucinate
        self.calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, *, messages, **kw):
        self.calls += 1
        prompt = "\n".join(str(m.get("content", "")) for m in messages)
        text = _TEXT.search(prompt).group(1)
        domain, rec = self.by_text[text]
        if "program synthesis" in prompt:
            table = {r["text"]: r["expected"] for r in corpus.load(domain)}
            body = "```python\n" + _lookup_code(_NAME.search(prompt).group(1), table) + "```"
            usage = (900, 300)
        else:
            ans = dict(rec["expected"])
            if self.hallucinate(domain, rec):
                key = {"access_log": "latency_ms", "payment_notice": "amount", "shipment": "weight_kg"}[domain]
                ans[key] = 987654.0                    # schema-valid, absent from the text
            body = json.dumps(ans)
            usage = (120, 30)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=body), finish_reason="stop")],
                               usage=SimpleNamespace(prompt_tokens=usage[0], completion_tokens=usage[1]))


FakeModel.__module__ = "openai._client"


def _run(tmp_path, runs=1, **fake_kw):
    from benchmarks import live_eval
    out = tmp_path / "results.json"
    res = live_eval.run_eval(lambda: FakeModel(**fake_kw), provider="openai", model="fake-1", runs=runs,
                             out_path=str(out))
    return res, out


# --- harness -----------------------------------------------------------------------------

def test_dry_run_validates_the_corpus_offline():
    r = subprocess.run([sys.executable, "-m", "benchmarks.live_eval", "--dry-run"], cwd=ROOT,
                       capture_output=True, text=True, timeout=120, env=os.environ.copy())
    assert r.returncode == 0, r.stderr[-1500:]
    assert "450" in r.stdout and all(d in r.stdout for d in DOMAINS)


def test_offline_run_with_a_perfect_fake_model(tmp_path):
    res, out = _run(tmp_path, runs=2)
    on_disk = json.loads(out.read_text())
    assert on_disk["meta"]["provider"] == "openai" and on_disk["meta"]["model"] == "fake-1"
    assert on_disk["meta"]["runs"] == 2 and len(on_disk["runs"]) == 2
    syn, base = on_disk["aggregates"]["synapse"], on_disk["aggregates"]["baseline"]
    for lane in (syn, base):
        for regime in ("train", "drift", "holdout", "all"):
            assert lane["field_accuracy"][regime] == 1.0
        assert lane["silent_corruptions"] == 0 and lane["hard_failures"] == 0
        assert lane["prompt_tokens"] > 0 and lane["completion_tokens"] > 0
        assert lane["latency_ms_p50"] > 0
    assert base["llm_calls"] == 2 * 450                # one call per record per run
    assert syn["llm_calls"] < base["llm_calls"]
    assert 0.0 < syn["zero_llm_share"] < 1.0
    assert syn["cold_start_ok"] == 1.0
    rec = on_disk["runs"][0]["domains"]["shipment"]["records"][0]
    assert {"idx", "regime", "format", "expected", "synapse", "baseline"} <= set(rec)
    assert rec["synapse"]["lane"] in {"cold_start", "fast", "audit", "heal", "fallback", "hard_fail"}
    assert set(rec["synapse"]["field_correct"]) == set(rec["expected"])


def test_hallucinating_model_hurts_the_baseline_not_synapse(tmp_path):
    res, _ = _run(tmp_path, runs=1, hallucinate=lambda d, rec: rec["idx"] > 1 and rec["idx"] % 7 == 0)
    syn, base = res["aggregates"]["synapse"], res["aggregates"]["baseline"]
    assert base["silent_corruptions"] > 0              # schema-valid, value-wrong, served
    assert syn["silent_corruptions"] == 0
    assert syn["oracle_rejections"] > 0


def test_validate_and_summarize(tmp_path):
    _, out = _run(tmp_path)
    v = subprocess.run([sys.executable, "-m", "benchmarks.live_eval", "--validate", str(out)], cwd=ROOT,
                       capture_output=True, text=True, timeout=120, env=os.environ.copy())
    assert v.returncode == 0, v.stdout + v.stderr
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"meta": {}}))
    v2 = subprocess.run([sys.executable, "-m", "benchmarks.live_eval", "--validate", str(bad)], cwd=ROOT,
                        capture_output=True, text=True, timeout=120, env=os.environ.copy())
    assert v2.returncode != 0
    s = subprocess.run([sys.executable, "-m", "benchmarks.live_eval", "--summarize", str(tmp_path)], cwd=ROOT,
                       capture_output=True, text=True, timeout=120, env=os.environ.copy())
    assert s.returncode == 0 and "synapse" in s.stdout and "baseline" in s.stdout and "fake-1" in s.stdout


def test_scoring_definitions():
    from benchmarks import live_eval
    from benchmarks.eval_corpus.domains import PaymentNotice
    exp = {"invoice_id": "INV-1", "amount": 12.5, "currency": "USD", "due_days": 7, "paid": False}
    assert all(live_eval.field_correct(dict(exp), exp).values())
    wrong = dict(exp, amount=12.0)
    assert live_eval.field_correct(wrong, exp)["amount"] is False
    assert live_eval.is_silent_corruption(wrong, exp, PaymentNotice) is True
    assert live_eval.is_silent_corruption(dict(exp, amount=-1.0), exp, PaymentNotice) is False   # invalid: not silent
    assert live_eval.is_silent_corruption(None, exp, PaymentNotice) is False                     # no answer: hard failure


def test_live_mode_fails_cleanly_without_credentials():
    env = {k: v for k, v in os.environ.items() if k not in ("OPENAI_API_KEY", "GROQ_API_KEY")}
    r = subprocess.run([sys.executable, "-m", "benchmarks.live_eval", "--live", "--provider", "openai",
                        "--model", "x"], cwd=ROOT, capture_output=True, text=True, timeout=120, env=env)
    assert r.returncode == 2
    msg = (r.stdout + r.stderr).lower()
    assert "openai_api_key" in msg or "pip install" in msg
