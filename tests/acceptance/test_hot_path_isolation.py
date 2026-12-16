"""Acceptance: promoted code runs in an isolated worker process with a timeout.

Defects pinned: promoted code ran in-process with full builtins, and the hot path
had no timeout, so a catastrophic regex hung the caller.
"""
import os
import time

import pytest
from pydantic import BaseModel, Field

from core import loader as loader_mod
from core import sandbox
from core.engine import SynapseEngine

GOOD = '''import re
def count_task(raw_text: str) -> dict:
    m = re.search(r"(\\d+)", raw_text)
    return {"n": int(m.group(1)) if m else 0}
'''
REDOS = '''import re
def count_task(raw_text: str) -> dict:
    m = re.search(r"(a+)+$", raw_text)
    k = re.search(r"(\\d+)", raw_text)
    return {"n": int(k.group(1)) if k else 0}
'''
GOOD_V2 = '''import re
def count_task(raw_text: str) -> dict:
    m = re.search(r"(?:n=|count:\\s*)(\\d+)", raw_text)
    return {"n": int(m.group(1)) if m else 0}
'''
RAISES = '''def count_task(raw_text: str) -> dict:
    return {"n": int(raw_text.split()[5])}
'''
NOT_DICT = '''def count_task(raw_text: str) -> dict:
    return [1]
'''
ESCAPE = '''import re
def count_task(raw_text):
    return {"pid": re.enum.sys.modules["os"].getpid()}
'''
HOSTILE = "n=5 " + "a" * 30 + "!"


class Count(BaseModel):
    n: int = Field(gt=0)


def make_engine(tmp_path, code, oracle_value=5, **kw):
    return SynapseEngine(
        "count_task", Count, "Extract the count n.", root=str(tmp_path),
        synthesizer_fn=lambda t, f=None: code, oracle_fn=lambda t: {"n": oracle_value},
        persist_sampler_state=False, **kw,
    )


# --- SandboxWorker ------------------------------------------------------------

def test_worker_runs_out_of_process_and_persists():
    w = sandbox.SandboxWorker(GOOD, "count_task", timeout_ms=2000)
    try:
        assert w.call("n=7") == {"n": 7}
        assert w.pid is not None and w.pid != os.getpid()
        pid = w.pid
        assert w.call("n=8") == {"n": 8}
        assert w.pid == pid                     # one long-lived process, not one per call
        assert w.alive
        os.kill(pid, 0)                         # a real, running OS process
    finally:
        w.close()
    assert not w.alive
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)                         # closed = gone, not orphaned


def test_worker_call_overhead_is_ipc_not_spawn():
    w = sandbox.SandboxWorker(GOOD, "count_task", timeout_ms=2000)
    try:
        w.call("n=1")
        t0 = time.perf_counter()
        for i in range(200):
            assert w.call(f"n={i + 1}") == {"n": i + 1}
        assert time.perf_counter() - t0 < 2.0   # ~0.1 ms/call budget is 10 ms/call here
    finally:
        w.close()


def test_worker_rejects_policy_violation_at_construction():
    with pytest.raises(sandbox.SandboxPolicyError):
        sandbox.SandboxWorker(ESCAPE, "count_task")


def test_worker_timeout_kills_and_respawns():
    w = sandbox.SandboxWorker(REDOS, "count_task", timeout_ms=100)
    try:
        pid = w.pid
        t0 = time.perf_counter()
        with pytest.raises(sandbox.SandboxTimeoutError):
            w.call(HOSTILE)
        assert time.perf_counter() - t0 < 1.5
        assert w.call("n=9") == {"n": 9}        # next call works on a fresh process
        assert w.pid != pid
    finally:
        w.close()


def test_worker_reports_exceptions_and_survives():
    w = sandbox.SandboxWorker(RAISES, "count_task", timeout_ms=2000)
    try:
        pid = w.pid
        with pytest.raises(sandbox.SandboxExecError, match="IndexError"):
            w.call("too short")
        assert w.pid == pid and w.alive         # a parser exception does not kill the worker
    finally:
        w.close()


def test_worker_rejects_non_dict_results():
    w = sandbox.SandboxWorker(NOT_DICT, "count_task", timeout_ms=2000)
    try:
        with pytest.raises(sandbox.SandboxExecError, match="dict"):
            w.call("x")
    finally:
        w.close()


# --- Engine hot path ------------------------------------------------------------

def test_hot_path_never_loads_promoted_code_in_process(tmp_path, monkeypatch):
    def forbidden(*a, **k):
        raise AssertionError("promoted code was loaded in-process")

    monkeypatch.setattr(loader_mod, "_load_from", forbidden)
    engine = make_engine(tmp_path, GOOD)
    try:
        assert engine.execute("n=5") == {"n": 5}          # cold start promotes and executes
        engine.sampler_.probability = lambda fp: 0.0
        assert engine.execute("n=6") == {"n": 6}          # fast path
        w = engine.loader_.worker
        assert w is not None and w.pid != os.getpid()
    finally:
        engine.close()


def test_hot_path_redos_is_bounded_and_served(tmp_path):
    engine = make_engine(tmp_path, REDOS, oracle_value=5, heal_attempts=1)
    try:
        engine.execute("n=5")
        assert engine.live_version() == 1
        engine.sampler_.probability = lambda fp: 0.0
        t0 = time.perf_counter()
        res = engine.execute(HOSTILE)
        elapsed = time.perf_counter() - t0
        assert res == {"n": 5}                            # served (heal or fallback), never raised
        assert elapsed < 3.0, elapsed
        assert engine.execute("n=7") == {"n": 7}          # hot path still works afterwards
    finally:
        engine.close()


def test_promote_retires_the_old_worker(tmp_path):
    calls = []

    def synth(t, f=None):
        calls.append(f)
        return GOOD if len(calls) == 1 else GOOD_V2

    engine = SynapseEngine(
        "count_task", Count, "Extract the count n.", root=str(tmp_path),
        synthesizer_fn=synth, oracle_fn=lambda t: {"n": 5 if t == "n=5" else 9},
        persist_sampler_state=False,
    )
    try:
        engine.execute("n=5")
        engine.sampler_.probability = lambda fp: 1.0       # audit: oracle says 9, v1 says 3
        old = engine.loader_.worker
        assert old is not None and old.alive
        engine.execute("ref 3 count: 9")
        assert engine.live_version() == 2
        assert not old.alive                              # invalidation closed the old process
    finally:
        engine.close()


def test_engine_close_stops_the_worker(tmp_path):
    engine = make_engine(tmp_path, GOOD)
    engine.execute("n=5")
    engine.sampler_.probability = lambda fp: 0.0
    engine.execute("n=6")
    w = engine.loader_.worker
    assert w.alive
    engine.close()
    assert not w.alive


def test_inprocess_isolation_is_opt_in_and_warns(tmp_path):
    with pytest.warns(RuntimeWarning, match="inprocess"):
        engine = make_engine(tmp_path, GOOD, isolation="inprocess")
    assert engine.execute("n=5") == {"n": 5}
    engine.sampler_.probability = lambda fp: 0.0
    assert engine.execute("n=6") == {"n": 6}
    assert engine.loader_.worker is None


def test_unknown_isolation_rejected(tmp_path):
    with pytest.raises(ValueError):
        make_engine(tmp_path, GOOD, isolation="threads")
