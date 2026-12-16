"""Acceptance: a long-lived worker never fails a request for infrastructure reasons.

Defect pinned: RLIMIT_CPU is cumulative over the
worker's whole lifetime, so a persistent worker capped at ~1-2 CPU seconds is
killed by the kernel after enough ordinary traffic. The next request then
surfaces "worker died" as a parser failure, which triggers a heal (LLM calls)
for a parser that is fine. A worker that died while idle must be replaced
transparently; only a call that is actually in flight may fail.
"""
import os
import signal
import time

import pytest

from core import sandbox

BUSY = '''def busy(raw_text: str) -> dict:
    acc = 0
    for i in range(int(raw_text)):
        acc = (acc + i * i) % 1000003
    return {"acc": acc}
'''


def _calibrate_iterations(target_s=0.04):
    t0 = time.perf_counter()
    acc = 0
    for i in range(200_000):
        acc = (acc + i * i) % 1000003
    per_iter = (time.perf_counter() - t0) / 200_000
    return max(10_000, int(target_s / per_iter))


def test_cumulative_cpu_never_kills_a_healthy_worker():
    n = _calibrate_iterations()                      # ~40 ms of CPU per call
    w = sandbox.SandboxWorker(BUSY, "busy", timeout_ms=1500)
    try:
        start = time.perf_counter()
        for _ in range(90):                          # ~3.6 s of cumulative child CPU
            assert "acc" in w.call(str(n))
        assert time.perf_counter() - start > 1.5     # sanity: well past a 1-2 s CPU cap
    finally:
        w.close()


def test_worker_killed_while_idle_is_replaced_transparently():
    w = sandbox.SandboxWorker(BUSY, "busy", timeout_ms=2000)
    try:
        assert w.call("10") == w.call("10")
        old = w.pid
        os.kill(old, signal.SIGKILL)                 # dies between requests (OOM killer, SIGXCPU, ...)
        deadline = time.time() + 5
        while w.alive and time.time() < deadline:
            time.sleep(0.01)
        assert "acc" in w.call("10")                 # no request was in flight: must not fail
        assert w.pid != old
    finally:
        w.close()


def test_in_flight_crash_still_fails_that_call():
    w = sandbox.SandboxWorker(BUSY, "busy", timeout_ms=3000)
    try:
        n = _calibrate_iterations(target_s=1.0)
        import threading
        killer = threading.Timer(0.2, lambda: os.kill(w.pid, signal.SIGKILL))
        killer.start()
        with pytest.raises(sandbox.SandboxExecError):
            w.call(str(n))                           # honest failure for the in-flight request
        killer.join()
        assert "acc" in w.call("10")                 # and the next call recovers
    finally:
        w.close()
