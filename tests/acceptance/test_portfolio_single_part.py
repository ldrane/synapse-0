"""Acceptance: a one-part portfolio works.

Defect pinned: `compose` emitted `_SYNAPSE_PARTS = (_sp0_task)` for a single part,
a parenthesized name instead of a tuple, so `_SYNAPSE_PARTS[part]` raised
TypeError. A portfolio starts with exactly one part (cold start), so every
portfolio engine would have failed. Earlier tests only composed two or more parts.
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core import portfolio, sandbox

ONE = 'def task(raw_text):\n    return {"n": len(raw_text)}\n'


def test_a_single_part_portfolio_is_callable_with_and_without_a_part():
    code = portfolio.compose("task", [ONE])
    assert sandbox.validate_ast(code) == (True, "ok")
    fn = sandbox._compile_and_bind(code, "task")
    assert fn("abc") == {"n": 3}
    assert fn("abcd", 0) == {"n": 4}
    assert portfolio.sources_of(code) == [ONE]


def test_the_worker_serves_a_single_part_portfolio():
    worker = sandbox.SandboxWorker(portfolio.compose("task", [ONE]), "task")
    try:
        assert worker.call("ab", 0) == {"n": 2}
        assert worker.call("abc") == {"n": 3}
    finally:
        worker.close()


def test_every_portfolio_size_builds_a_real_tuple_of_parts():
    for size in (1, 2, 3):
        fn = sandbox._compile_and_bind(portfolio.compose("task", [ONE] * size), "task")
        for part in range(size):
            assert fn("xy", part) == {"n": 2}
