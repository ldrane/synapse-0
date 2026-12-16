"""Acceptance: honest public surface.

- Only `parse` (and `beta...parse`) is intercepted; `create(response_format=...)`
  is not a real API shape and passes through.
- One quickstart (offline by default, `--live` optional) is the only demo.
- The offline benchmark discloses that its parsers and answer-key oracle are
  hand-written, and serves no stale latency string.
"""
import os
import pathlib
import subprocess
import sys
from types import SimpleNamespace

from pydantic import BaseModel, Field

from core import SynapseClient

ROOT = pathlib.Path(__file__).resolve().parents[2]


class Log(BaseModel):
    status_code: int = Field(ge=100, le=599)


def _raw():
    calls = []

    def create(**kw):
        calls.append(kw)
        return SimpleNamespace(raw=True)

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))), calls


def test_create_always_passes_through_even_with_a_schema(tmp_path):
    raw, calls = _raw()
    client = SynapseClient(raw, root=str(tmp_path))
    resp = client.chat.completions.create(model="m", messages=[{"role": "user", "content": "GET / 200"}],
                                          response_format=Log)
    assert resp.raw is True and len(calls) == 1
    assert calls[0]["response_format"] is Log
    assert client._engines == {}                        # nothing compiled


def test_parse_is_still_intercepted(tmp_path):
    code = 'import re\ndef log(raw_text: str) -> dict:\n    return {"status_code": int(re.search(r"(\\d{3})", raw_text).group(1))}\n'
    raw, calls = _raw()
    client = SynapseClient(raw, root=str(tmp_path), synthesizer_fn=lambda t, f=None: code,
                           oracle_fn=lambda t: {"status_code": 200})
    resp = client.beta.chat.completions.parse(model="m", messages=[{"role": "user", "content": "GET / 200"}],
                                              response_format=Log)
    assert resp.choices[0].message.parsed == Log(status_code=200) and calls == []


def test_old_demos_are_gone():
    for p in ("showcase_v1.py", "examples/drop_in_openai_demo.py", "examples/access_log_sdk.py"):
        assert not (ROOT / p).exists(), p


def _run(args, cwd, timeout=120):
    return subprocess.run([sys.executable, *args], cwd=cwd, capture_output=True, text=True,
                          timeout=timeout, env=os.environ.copy())


def test_quickstart_runs_offline_from_anywhere(tmp_path):
    qs = ROOT / "examples" / "quickstart.py"
    src = qs.read_text(encoding="utf-8")
    assert "@crystallize(" in src and ".parse(" in src
    assert 'if __name__ == "__main__":' in src
    r = _run([str(qs)], cwd=tmp_path)
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
    assert "OFFLINE" in r.stdout


def test_quickstart_offers_live_mode():
    r = _run([str(ROOT / "examples" / "quickstart.py"), "--help"], cwd=ROOT)
    assert r.returncode == 0 and "--live" in r.stdout and "--provider" in r.stdout


def test_offline_pilot_discloses_what_it_measures(tmp_path):
    r = _run(["-m", "benchmarks.agent_trust_pilot", "--root", str(tmp_path / "s")], cwd=ROOT, timeout=300)
    assert r.returncode == 0, r.stderr[-1500:]
    head = "\n".join(r.stdout.splitlines()[:6])
    assert "OFFLINE HARNESS" in head
    assert "hand-written parsers" in head and "answer key" in head
    for stale in ("8-9 µs", "100-150 µs", "100-115 µs", "4,100x", "3,200x", "CTO / HackerNews", "rate cards"):
        assert stale not in r.stdout, stale


def test_offline_pilot_reports_latency_measured_in_this_run(tmp_path):
    sys.path.insert(0, str(ROOT))
    from benchmarks import agent_trust_pilot as pilot
    ledger = pilot.run(root=str(tmp_path / "s"), verbose=False)
    p50 = ledger["synapse"]["latency_us_p50"]
    assert isinstance(p50, float) and p50 > 0
