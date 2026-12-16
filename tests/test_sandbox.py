"""Tests for core.sandbox: AST policy gate + restricted execution + timeout modes."""
import time

import pytest

from core import sandbox
from core.sandbox import (
    SandboxExecError,
    SandboxPolicyError,
    SandboxTimeoutError,
    safe_execute,
    validate_ast,
)

VALID_CODE = """
import re
import math

def extract_and_calculate(raw_text):
    units_match = re.search(r'(\\d+)\\s+widgets', raw_text)
    units = int(units_match.group(1)) if units_match else 0
    return {"units": units, "sqrt_units": math.floor(math.sqrt(units + 0.25))}
"""


# ---------------------------------------------------------------------------
# Static AST gate
# ---------------------------------------------------------------------------

def test_valid_code_with_re_and_math_passes_policy():
    ok, msg = validate_ast(VALID_CODE)
    assert ok, msg


def test_valid_code_executes_fast_in_signal_mode():
    start = time.perf_counter()
    result = safe_execute(VALID_CODE, "extract_and_calculate", "57 widgets", mode="signal")
    elapsed_ms = (time.perf_counter() - start) * 1000
    assert result == {"units": 57, "sqrt_units": 7}
    assert elapsed_ms < 5, f"hot-path execution took {elapsed_ms:.3f}ms (>5ms)"


@pytest.mark.parametrize(
    ("code", "needle"),
    [
        ("import os", "os"),
        ("import sys", "sys"),
        ("import subprocess", "subprocess"),
        ("import socket", "socket"),
        ("import builtins", "builtins"),
        ("from os import path", "os"),
        ("from subprocess import run", "subprocess"),
        ("from . import x", "relative"),
        ("from math import floor", None),  # control: must PASS
    ],
)
def test_import_policy(code, needle):
    ok, msg = validate_ast(code)
    if needle is None:
        assert ok, msg
    else:
        assert not ok
        assert needle in msg


@pytest.mark.parametrize(
    "line",
    [
        "open('/etc/passwd').read()",
        "eval('1+1')",
        "exec('x=1')",
        "compile('1', 's', 'eval')",
        "getattr(int, '__subclasses__')()",
        "setattr(int, 'x', 1)",
        "delattr(int, 'x')",
        "vars()",
        "globals()",
        "locals()",
        "input()",
        "breakpoint()",
        "print('leak')",
        "type('X', (), {})",
    ],
)
def test_banned_callables_blocked(line):
    code = f"def f(raw_text):\n    return {line}"
    ok, msg = validate_ast(code)
    assert not ok, f"policy must reject: {line}"
    assert "policy" in msg


def test_dunder_attribute_blocked():
    ok, msg = validate_ast("def f(raw_text):\n    return ''.__class__.__subclasses__()")
    assert not ok
    assert "__class__" in msg or "__subclasses__" in msg


def test_dunder_name_blocked():
    ok, msg = validate_ast("def f(raw_text):\n    return __builtins__")
    assert not ok
    assert "__builtins__" in msg


def test_dunder_string_literals_are_allowed():
    # Decision: strings containing "__" are not blocked (no reflection primitive
    # can execute them; blocking would false-positive on real separators/regexes).
    code = "def f(raw_text):\n    return raw_text.split('__') if '__' in raw_text else []"
    ok, msg = validate_ast(code)
    assert ok, msg


@pytest.mark.parametrize("stmt", ["class Foo: pass", "async def g(): pass", "def g():\n    global x"])
def test_banned_statements_blocked(stmt):
    ok, msg = validate_ast(f"{stmt}\ndef f(raw_text):\n    return {{}}")
    assert not ok


def test_syntax_error_reported():
    ok, msg = validate_ast("def f(:")
    assert not ok
    assert "syntax" in msg


# ---------------------------------------------------------------------------
# Runtime isolation
# ---------------------------------------------------------------------------

def test_safe_builtins_exclude_io_and_reflection():
    for name in ("open", "eval", "exec", "getattr", "type", "print"):
        assert name not in sandbox.SAFE_BUILTINS


def test_import_outside_whitelist_blocked_at_runtime():
    # Defense in depth: even bypassing validate_ast, the runtime importer
    # cannot yield anything but re/math.
    code = "def f(raw_text):\n    import socket\n    return {}"
    with pytest.raises(SandboxPolicyError):
        safe_execute(code, "f", "", mode="signal")


def test_missing_function_raises():
    with pytest.raises(SandboxExecError, match="not defined"):
        safe_execute("def other(raw_text):\n    return {}", "extract_and_calculate", "", mode="signal")


def test_non_dict_result_raises():
    with pytest.raises(SandboxExecError, match="expected dict"):
        safe_execute("def f(raw_text):\n    return 42", "f", "", mode="signal")


def test_exception_propagates_as_sandbox_exec_error():
    # Note: in signal mode exceptions propagate natively; process mode wraps them.
    code = "def f(raw_text):\n    raise ValueError('boom')"
    with pytest.raises(ValueError):
        safe_execute(code, "f", "", mode="signal")
    with pytest.raises(sandbox.SandboxExecError, match="boom"):
        safe_execute(code, "f", "", mode="process", timeout_ms=2000)


# ---------------------------------------------------------------------------
# Timeouts
# ---------------------------------------------------------------------------

def test_infinite_loop_killed_by_signal_timeout():
    code = "def f(raw_text):\n    while True:\n        pass"
    start = time.perf_counter()
    with pytest.raises(SandboxTimeoutError):
        safe_execute(code, "f", "", timeout_ms=100, mode="signal")
    assert time.perf_counter() - start < 2.0


def test_timeout_swallowing_caught_by_posthoc_check():
    code = (
        "def f(raw_text):\n"
        "    try:\n"
        "        while True:\n"
        "            pass\n"
        "    except Exception:\n"
        "        return {'units': 1}\n"
    )
    with pytest.raises(SandboxTimeoutError, match="post-hoc"):
        safe_execute(code, "f", "", timeout_ms=100, mode="signal")


def test_catastrophic_regex_killed_by_process_mode():
    # C-level GIL-holding hang: SIGALRM cannot interrupt it, SIGKILL can.
    code = (
        "import re\n"
        "def f(raw_text):\n"
        "    return {'hit': bool(re.search(r'(a+)+$', 'a' * 30 + '!'))}\n"
    )
    start = time.perf_counter()
    with pytest.raises(SandboxTimeoutError, match="SIGKILL"):
        safe_execute(code, "f", "", timeout_ms=500, mode="process")
    elapsed = time.perf_counter() - start
    assert elapsed < 3.0, f"process kill took too long: {elapsed:.2f}s"


def test_signal_mode_requires_main_thread():
    import threading

    errors = []

    def worker():
        try:
            safe_execute(VALID_CODE, "extract_and_calculate", "1 widgets", mode="signal")
        except ValueError as e:
            errors.append(e)

    t = threading.Thread(target=worker)
    t.start()
    t.join()
    assert errors and "main thread" in str(errors[0])


def test_unknown_mode_rejected():
    with pytest.raises(ValueError, match="unknown mode"):
        safe_execute(VALID_CODE, "extract_and_calculate", "1 widgets", mode="bogus")
