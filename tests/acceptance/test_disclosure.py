"""Acceptance: the offline disclosure tells the whole truth, and the
static lane runs the one-shot artifact itself (single source of truth).

The disclosure must state that the baseline lane is a calibrated simulation
(injected value-slips, modeled latency and prices), not claim that every number
is measured from this run. The static lane must execute HTML_ONLY_CODE itself,
not a hand-maintained copy of its regexes that can drift from the artifact.
"""
import os
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def _offline_head(tmp_path, n=8):
    r = subprocess.run([sys.executable, "-m", "benchmarks.agent_trust_pilot", "--root", str(tmp_path / "s")],
                       cwd=ROOT, capture_output=True, text=True, timeout=300, env=os.environ.copy())
    assert r.returncode == 0, r.stderr[-1500:]
    return r.stdout, "\n".join(r.stdout.splitlines()[:n])


def test_disclosure_does_not_claim_everything_is_measured(tmp_path):
    out, head = _offline_head(tmp_path)
    assert "every number below is measured" not in out.lower()
    low = head.lower()
    assert "baseline" in low and ("simulat" in low or "modeled" in low)


def test_static_lane_executes_the_one_shot_artifact(monkeypatch):
    from benchmarks import agent_trust_pilot as pilot
    sentinel = (
        "def agent_order_settlement(raw_text: str) -> dict:\n"
        "    return {'ref_id': 'SENTINEL', 'units': 777, 'unit_price': 1.0, 'discount_pct': 0.0,"
        " 'tax_pct': 0.0, 'net_settlement': 777.0, 'action_approved': False}\n"
    )
    monkeypatch.setattr(pilot, "HTML_ONLY_CODE", sentinel)
    out = pilot._run_html_only("anything")
    assert out["units"] == 777 and out["ref_id"] == "SENTINEL"


def test_static_lane_matches_the_artifact_on_the_corpus():
    from benchmarks import agent_trust_pilot as pilot
    from benchmarks.generate_corpus import load_corpus
    from core import sandbox
    for rec in load_corpus()[:50]:
        expected = sandbox.safe_execute(pilot.HTML_ONLY_CODE, "agent_order_settlement", rec["text"], mode="signal")
        assert pilot._run_html_only(rec["text"]) == expected
