"""Acceptance: both lanes get identical model settings; lanes are labeled right.

On Groq the SYNAPSE lane sends reasoning_effort="none" (SynapseClient's Groq
detection), so the baseline lane must send the same, or a thinking model would reason
on every baseline call. That would inflate the baseline's tokens and latency and make
SYNAPSE look better than it is. A failed heal followed by a fallback must be labeled
"fallback", not "heal".
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests" / "acceptance"))

from test_live_eval import FakeModel  # the shared test double


class FakeGroqModel(FakeModel):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.kwargs = []
        inner = self._create

        def recording(**k):
            self.kwargs.append(k)
            return inner(**k)

        self.chat.completions.create = recording


FakeGroqModel.__module__ = "groq._client"


def test_groq_lanes_send_identical_reasoning_settings(tmp_path):
    from benchmarks import live_eval
    made = []

    def make():
        made.append(FakeGroqModel())
        return made[-1]

    live_eval.run_eval(make, provider="groq", model="qwen-x", runs=1, domains=["shipment"],
                       out_path=str(tmp_path / "r.json"))
    calls = [k for m in made for k in m.kwargs]
    assert calls and all(k.get("reasoning_effort") == "none" for k in calls)
    assert len({(k.get("temperature"), k.get("max_tokens")) for k in calls if "program synthesis" not in str(k["messages"])}) == 1


def test_openai_lanes_never_send_groq_settings(tmp_path):
    from benchmarks import live_eval
    made = []

    def make():
        made.append(FakeModel())
        made[-1].kwargs = []
        inner = made[-1]._create
        made[-1].chat.completions.create = lambda **k: (made[-1].kwargs.append(k), inner(**k))[1]
        return made[-1]

    live_eval.run_eval(make, provider="openai", model="gpt-x", runs=1, domains=["shipment"],
                       out_path=str(tmp_path / "r.json"))
    assert all("reasoning_effort" not in k for m in made for k in m.kwargs)


def test_failed_heal_then_fallback_is_labeled_fallback():
    from benchmarks import live_eval
    zero = {k: 0 for k in ("heals_triggered", "heals_succeeded", "fallback_served", "shadow_audits_run",
                            "fast_path_hits")}
    failed = dict(zero, heals_triggered=1, fallback_served=1)
    healed = dict(zero, heals_triggered=1, heals_succeeded=1)
    assert live_eval._lane(1, {"x": 1}, zero, failed) == "fallback"
    assert live_eval._lane(1, {"x": 1}, zero, healed) == "heal"
