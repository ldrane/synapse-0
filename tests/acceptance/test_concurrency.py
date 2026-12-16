"""Acceptance: correct under threads and multiple processes; no JSON parse per request.

Defect pinned: without locks on the manifest / vault read-modify-write, engines in
other processes never noticed a promote, every request re-parsed manifest.json, and
concurrent cold starts synthesized several times. Two related guarantees are pinned
too: G2 uses the engine's hot-path budget, and a rejected (hallucinated) audit answer
does not count as clean evidence.
"""
import json
import multiprocessing as mp
import threading
import time

from pydantic import BaseModel, Field

from core import registry
from core.engine import SynapseEngine
from core.vault import Vault


class Count(BaseModel):
    n: int = Field(gt=0)


N_EQUALS = '''import re
def count_task(raw_text: str) -> dict:
    m = re.search(r"n=(\\d+)", raw_text)
    return {"n": int(m.group(1)) if m else 0}
'''
BOTH = '''import re
def count_task(raw_text: str) -> dict:
    m = re.search(r"(?:n=|count:\\s*)(\\d+)", raw_text)
    return {"n": int(m.group(1)) if m else 0}
'''


# --- spawn-safe helpers (top level: picklable) --------------------------------

def _promote_many(root, barrier, idx, k):
    barrier.wait()
    for j in range(k):
        code = f"def count_task(raw_text):\n    return {{'n': {idx * 100 + j + 1}}}\n"
        registry.promote(code, reason=f"p{idx}-{j}", root=root,
                         artifacts_dir="artifacts/count_task")


def _vault_many(path, barrier, idx, k):
    barrier.wait()
    v = Vault(path)
    for j in range(k):
        v.add(f"input-{idx}-{j}", {"n": idx * 100 + j + 1}, tier="silver")


def _promote_one(root, code):
    registry.promote(code, reason="other process", root=root,
                     artifacts_dir="artifacts/count_task")


def _run_procs(target, args_list):
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=target, args=a) for a in args_list]
    for p in procs:
        p.start()
    for p in procs:
        p.join(120)
    return [p.exitcode for p in procs]


# --- multi-process correctness ---------------------------------------------------

def test_concurrent_promotes_from_many_processes_lose_nothing(tmp_path):
    root = str(tmp_path)
    barrier = mp.get_context("spawn").Barrier(6)
    codes = _run_procs(_promote_many, [(root, barrier, i, 5) for i in range(6)])
    assert codes == [0] * 6
    manifest = json.loads((tmp_path / "artifacts" / "count_task" / "manifest.json").read_text())
    assert len(manifest["versions"]) == 30
    assert len([h for h in manifest["history"] if h["event"] == "promote"]) == 30
    assert sorted(int(v) for v in manifest["versions"]) == list(range(1, 31))


def test_concurrent_vault_writes_from_many_processes_lose_nothing(tmp_path):
    path = str(tmp_path / "vault_count_task.json")
    barrier = mp.get_context("spawn").Barrier(6)
    codes = _run_procs(_vault_many, [(path, barrier, i, 8) for i in range(6)])
    assert codes == [0] * 6
    assert len(Vault(path).load()) == 48


def test_engine_picks_up_a_promote_made_by_another_process(tmp_path):
    def no_oracle(t):
        if t == "n=5":
            return {"n": 5}
        raise AssertionError("oracle must not be needed after the external promote")

    e = SynapseEngine("count_task", Count, "Extract n.", root=str(tmp_path),
                      synthesizer_fn=lambda t, f=None: N_EQUALS, oracle_fn=no_oracle,
                      persist_sampler_state=False, heal_strategy="rewrite")
    try:
        e.execute("n=5")
        e.sampler_.probability = lambda fp: 0.0
        assert _run_procs(_promote_one, [(str(tmp_path), BOTH)]) == [0]
        assert e.execute("count: 7") == {"n": 7}            # served by v2, no heal, no oracle
        assert e.live_version() == 2
        assert e.telemetry_.summary()["fast_path_hits"] == 1
    finally:
        e.close()


# --- threads ---------------------------------------------------------------------

def test_concurrent_cold_starts_synthesize_once(tmp_path):
    calls = []
    lock = threading.Lock()

    def synth(t, f=None):
        with lock:
            calls.append(t)
        time.sleep(0.05)                                    # widen the race window
        return N_EQUALS

    e = SynapseEngine("count_task", Count, "Extract n.", root=str(tmp_path),
                      synthesizer_fn=synth, oracle_fn=lambda t: {"n": 5},
                      persist_sampler_state=False, heal_strategy="rewrite")
    results, errors = [], []

    def worker():
        try:
            results.append(e.execute("n=5"))
        except Exception as ex:                              # surfaced below
            errors.append(ex)

    try:
        threads = [threading.Thread(target=worker) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(120)
        assert errors == []
        assert results == [{"n": 5}] * 8
        assert len(calls) == 1
        assert e.live_version() == 1
    finally:
        e.close()


# --- no JSON parse per request -----------------------------------------------------

def test_live_version_is_cached_until_the_manifest_changes(tmp_path, monkeypatch):
    root = str(tmp_path)
    registry.promote(N_EQUALS, reason="v1", root=root, artifacts_dir="artifacts/count_task")
    assert registry.live_version(root=root, artifacts_dir="artifacts/count_task") == 1
    loads = {"n": 0}
    real = json.load

    def counting(*a, **k):
        loads["n"] += 1
        return real(*a, **k)

    monkeypatch.setattr(registry.json, "load", counting)
    for _ in range(200):
        assert registry.live_version(root=root, artifacts_dir="artifacts/count_task") == 1
    assert loads["n"] == 0
    monkeypatch.setattr(registry.json, "load", real)
    registry.promote(BOTH, reason="v2", root=root, artifacts_dir="artifacts/count_task")
    assert registry.live_version(root=root, artifacts_dir="artifacts/count_task") == 2


# --- Audit follow-ups --------------------------------------------------

SLOW_CASE = '''def count_task(raw_text: str) -> dict:
    if raw_text.startswith("slow "):
        acc = 0
        for i in range(int(raw_text.split()[1])):
            acc = (acc + i) % 7
        return {"n": int(raw_text.split()[2])}
    return {"n": int(raw_text.split("=")[1])}
'''


def _iters_for(seconds):
    t0 = time.perf_counter()
    acc = 0
    for i in range(300_000):
        acc = (acc + i) % 7
    return max(50_000, int(seconds * 300_000 / (time.perf_counter() - t0)))


def test_g2_uses_the_engines_hot_path_budget(tmp_path):
    e = SynapseEngine("count_task", Count, "Extract n.", root=str(tmp_path),
                      synthesizer_fn=lambda t, f=None: SLOW_CASE, oracle_fn=lambda t: {"n": 5},
                      persist_sampler_state=False, hot_path_timeout_ms=3000, heal_strategy="rewrite")
    try:
        slow_input = f"slow {_iters_for(0.4)} 9"            # ~0.4 s: over 100 ms, well under 3 s
        e.vault_.add(slow_input, {"n": 9}, tier="silver")
        ok, msg = e._validate_candidate(SLOW_CASE, "n=5", {"n": 5})
        assert ok, msg
    finally:
        e.close()


def test_rejected_audit_answer_is_not_clean_evidence(tmp_path):
    answers = {"n=5": {"n": 5}}
    e = SynapseEngine("count_task", Count, "Extract n.", root=str(tmp_path),
                      synthesizer_fn=lambda t, f=None: N_EQUALS,
                      oracle_fn=lambda t: answers.get(t, {"n": 42}), persist_sampler_state=False, heal_strategy="rewrite")
    try:
        e.execute("n=5")
        from core.sampler import structural_fingerprint
        fp = structural_fingerprint("n=4")
        before = dict(e.sampler_.status().get(fp, {}))
        e.sampler_.probability = lambda f: 1.0
        assert e.execute("n=4") == {"n": 4}                  # oracle hallucinates 42: rejected
        s = e.telemetry_.summary()
        assert s["oracle_rejections"] == 1
        assert s["fast_path_hits"] == 0                      # an oracle call was spent: not a zero-LLM hit
        after = dict(e.sampler_.status().get(fp, {}))
        assert after.get("n_verified", 0) == before.get("n_verified", 0)
        assert after.get("llr", 0.0) == before.get("llr", 0.0)
    finally:
        e.close()
