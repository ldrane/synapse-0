"""Acceptance: the regression vault is real.

Defect pinned: the cold-start example must be stored, or a heal replays against an
empty vault ("G2 full regression" over 0 cases) and can break the input v1 was
built from. Also pinned: Vault._save is atomic, G2 reuses one worker instead of
spawning one process per case, and the healer's reference inputs survive a restart.
"""
import json
import time
from types import SimpleNamespace

import pytest
from pydantic import BaseModel, Field

import core.vault as vault_mod
from core import sandbox
from core.engine import SynapseEngine
from core.vault import Vault


class Count(BaseModel):
    n: int = Field(gt=0, description="the count")


N_EQUALS = '''import re
def count_task(raw_text: str) -> dict:
    m = re.search(r"n=(\\d+)", raw_text)
    return {"n": int(m.group(1)) if m else 0}
'''
COUNT_ONLY = '''import re
def count_task(raw_text: str) -> dict:
    m = re.search(r"count:\\s*(\\d+)", raw_text)
    return {"n": int(m.group(1)) if m else 0}
'''
KEYED = '''import re
def count_task(raw_text: str) -> dict:
    m = re.search(r"(?:n=|count:\\s*|qty\\s+)(\\d+)", raw_text)
    return {"n": int(m.group(1)) if m else 0}
'''


def truth_from_text(t):
    import re
    m = re.search(r"(?:n=|count:\s*|qty\s+)(\d+)", t)
    return {"n": int(m.group(1))}


class Synth:
    def __init__(self, responses):
        self.responses, self.calls = responses, []

    def __call__(self, raw_text, feedback=None):
        self.calls.append(feedback)
        return self.responses[min(len(self.calls) - 1, len(self.responses) - 1)]


def make_engine(tmp_path, synth, **kw):
    return SynapseEngine(
        "count_task", Count, "Extract the count n.", root=str(tmp_path),
        synthesizer_fn=synth, oracle_fn=truth_from_text, persist_sampler_state=False, **kw,
        heal_strategy="rewrite",
    )


def vault_cases(tmp_path):
    p = tmp_path / "vault_count_task.json"
    return json.loads(p.read_text()) if p.exists() else []


# --- the cold-start example becomes a regression case ---------------------------

def test_cold_start_stores_its_example_as_silver(tmp_path):
    engine = make_engine(tmp_path, Synth([N_EQUALS]))
    try:
        engine.execute("n=5")
        cases = vault_cases(tmp_path)
        assert cases == [{"input": "n=5", "expected": {"n": 5}, "tier": "silver"}]
    finally:
        engine.close()


def test_heal_that_breaks_the_cold_start_input_is_rejected(tmp_path):
    synth = Synth([N_EQUALS, COUNT_ONLY, KEYED])
    engine = make_engine(tmp_path, synth)
    try:
        engine.execute("n=5")
        engine.sampler_.probability = lambda fp: 0.0

        res = engine.execute("count: 7")             # Tier-0: v1 returns n=0

        assert res == {"n": 7}
        assert engine.live_version() == 2
        art = (tmp_path / "artifacts" / "count_task" / "pipeline_v2.py").read_text()
        assert art == KEYED                          # COUNT_ONLY broke "n=5" and was vetoed
        assert "G2 regression" in synth.calls[2]
        assert {c["input"] for c in vault_cases(tmp_path)} == {"n=5", "count: 7"}
    finally:
        engine.close()


def test_regression_set_survives_a_restart(tmp_path):
    first = make_engine(tmp_path, Synth([N_EQUALS]))
    first.execute("n=5")
    first.close()

    synth = Synth([COUNT_ONLY, KEYED])
    second = make_engine(tmp_path, synth)            # new process, same state root
    try:
        second.sampler_.probability = lambda fp: 0.0
        assert second.execute("count: 7") == {"n": 7}
        art = (tmp_path / "artifacts" / "count_task" / "pipeline_v2.py").read_text()
        assert art == KEYED
    finally:
        second.close()


# --- atomic vault writes --------------------------------------------------------

def test_failed_vault_write_leaves_the_previous_file_intact(tmp_path):
    path = tmp_path / "v.json"
    v = Vault(str(path))
    v.add("a", {"n": 1}, tier="silver")
    before = path.read_text()

    with pytest.raises(TypeError):
        v.add("b", {"n": object()}, tier="silver")   # not JSON-serializable, fails mid-write

    assert path.read_text() == before
    assert Vault(str(path)).load() == [{"input": "a", "expected": {"n": 1}, "tier": "silver"}]
    assert not list(tmp_path.glob("*.tmp")), "temporary file left behind"


def test_vault_save_goes_through_os_replace(tmp_path, monkeypatch):
    calls = []
    real = vault_mod.os.replace
    monkeypatch.setattr(vault_mod.os, "replace", lambda a, b: (calls.append((a, b)), real(a, b)))
    Vault(str(tmp_path / "v.json")).add("a", {"n": 1})
    assert calls and calls[-1][1] == str(tmp_path / "v.json")


# --- G2 runs the whole vault in one worker ---------------------------------------

def test_g2_does_not_spawn_one_process_per_case(tmp_path, monkeypatch):
    engine = make_engine(tmp_path, Synth([KEYED]))
    try:
        for i in range(1, 41):
            engine.vault_.add(f"qty {i} pcs", {"n": i}, tier="silver")
        counter = {"safe_execute": 0}
        real = sandbox.safe_execute

        def counting(*a, **k):
            counter["safe_execute"] += 1
            return real(*a, **k)

        monkeypatch.setattr(sandbox, "safe_execute", counting)
        t0 = time.perf_counter()
        ok, msg = engine._validate_candidate(KEYED, "n=5", {"n": 5})
        elapsed = time.perf_counter() - t0

        assert ok, msg
        assert counter["safe_execute"] <= 1          # G1 only; G2 is one worker, not 40 spawns
        assert elapsed < 3.0, elapsed
        bad_ok, bad_msg = engine._validate_candidate(N_EQUALS, "n=5", {"n": 5})
        assert not bad_ok and "G2 regression" in bad_msg
    finally:
        engine.close()


# --- the healer's reference inputs come from the vault (and survive restarts) -----

class FakeClient:
    """OpenAI-shaped client: records prompts, returns queued code."""

    def __init__(self, codes):
        self.codes, self.prompts = list(codes), []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, *, messages, **kw):
        self.prompts.append(messages[-1]["content"])
        code = self.codes.pop(0) if len(self.codes) > 1 else self.codes[0]
        msg = SimpleNamespace(content=f"```python\n{code}```")
        return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")])


def test_heal_prompt_lists_recent_vault_inputs_even_after_restart(tmp_path):
    first = make_engine(tmp_path, None, client=FakeClient([N_EQUALS]))
    first.execute("n=5")
    first.close()

    client = FakeClient([KEYED])
    second = SynapseEngine(
        "count_task", Count, "Extract the count n.", root=str(tmp_path), client=client,
        oracle_fn=truth_from_text, persist_sampler_state=False,
        heal_strategy="rewrite",
    )
    try:
        second.sampler_.probability = lambda fp: 0.0
        assert second.execute("count: 7") == {"n": 7}
        heal_prompt = client.prompts[0]
        assert "EXISTING INPUTS THAT MUST KEEP WORKING" in heal_prompt
        assert '"n=5"' in heal_prompt                # remembered from disk, not from memory
    finally:
        second.close()
