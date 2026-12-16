"""SYNAPSE-0 sandbox: static AST policy gate + restricted execution with timeout.

Safety invariants:
  1. Only `import re` / `import math` (and `from re|math import ...`) survive validate_ast.
  2. Dangerous callables are rejected at the AST level and absent from SAFE_BUILTINS.
  3. Dunder attributes/names are rejected (blocks __subclasses__, __globals__, __builtins__).
  4. Runtime isolation: restricted __builtins__ + __import__ whitelist-locked to {re, math}.
  5. Time isolation:
       - signal mode: SIGALRM/setitimer, ~µs overhead, interrupts bytecode loops
         (main thread only) + post-hoc elapsed check against timeout swallowing.
       - process mode: spawn-context worker, SIGKILL on timeout — also beats C-level
         hangs such as catastrophic regex backtracking that hold the GIL.
"""
import ast
import multiprocessing
import os
import queue as _queue
import re
import signal
import threading
import time
import math
import types
from typing import Any, Callable

# ---------------------------------------------------------------------------
# Policy
# ---------------------------------------------------------------------------

# Generated code must never touch the real re/math modules: their transitive
# internals (re._compiler, re.enum, re.functools, math.__loader__, ...) are
# RCE primitives (`re.enum.sys.modules["os"]`). Proxies expose only an explicit
# allowlist of names, and the AST gate mirrors that same allowlist.
_RE_MEMBERS: dict[str, Any] = {
    "search": re.search, "match": re.match, "fullmatch": re.fullmatch,
    "findall": re.findall, "finditer": re.finditer, "sub": re.sub,
    "subn": re.subn, "split": re.split, "compile": re.compile, "escape": re.escape,
    "IGNORECASE": re.IGNORECASE, "I": re.I,
    "MULTILINE": re.MULTILINE, "M": re.M,
    "DOTALL": re.DOTALL, "S": re.S,
    "VERBOSE": re.VERBOSE, "X": re.X,
    "ASCII": re.ASCII, "A": re.A,
}
_MATH_MEMBERS: dict[str, Any] = {
    name: getattr(math, name) for name in dir(math) if not name.startswith("_")
}
RE_PROXY = types.SimpleNamespace(**_RE_MEMBERS)
MATH_PROXY = types.SimpleNamespace(**_MATH_MEMBERS)
# Derived from the proxies so the gate and the runtime namespace cannot drift.
_MODULE_ALLOWLISTS: dict[str, frozenset[str]] = {
    "re": frozenset(_RE_MEMBERS),
    "math": frozenset(_MATH_MEMBERS),
}

ALLOWED_MODULES: dict[str, Any] = {"re": RE_PROXY, "math": MATH_PROXY}

# Attribute prefixes that expose interpreter internals: frames/generators/
# coroutines/code/traceback. A single leading underscore is banned wholesale.
BANNED_ATTR_PREFIXES: tuple[str, ...] = ("_", "gi_", "cr_", "ag_", "f_", "co_", "tb_")

# Rejected as bare Names (any position) so aliasing tricks (`f = open; f(...)`) die too.
BANNED_NAMES: frozenset[str] = frozenset(
    {
        "open", "eval", "exec", "compile", "getattr", "setattr", "delattr",
        "vars", "globals", "locals", "input", "breakpoint", "print",
        "type", "object", "super",
    }
)

BANNED_NODES: tuple[type, ...] = (
    ast.ClassDef, ast.AsyncFunctionDef, ast.AsyncFor, ast.AsyncWith,
    ast.Global, ast.Nonlocal,
)


def _is_dunder(name: str) -> bool:
    return name.startswith("__") and name.endswith("__")


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class SandboxPolicyError(Exception):
    """Static AST gate rejected the source code."""


class SandboxExecError(Exception):
    """Sandboxed execution failed (bad function, bad result type, crash)."""


class SandboxTimeoutError(TimeoutError):
    """Sandboxed execution exceeded its wall-clock budget."""


# ---------------------------------------------------------------------------
# Static AST gate
# ---------------------------------------------------------------------------

def validate_ast(source_code: str) -> tuple[bool, str]:
    """Return (ok, message). ok=False means the policy rejected the code."""
    if not source_code or not source_code.strip():
        return False, "empty code"
    try:
        tree = ast.parse(source_code)
    except SyntaxError as e:
        return False, f"syntax error: {e}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in ALLOWED_MODULES:
                    return False, f"import blocked by policy: '{alias.name}' (only re, math allowed)"
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                return False, "relative import blocked by policy"
            if node.module is None or node.module not in ALLOWED_MODULES:
                return False, f"import blocked by policy: '{node.module}' (only re, math allowed)"
            allowed = _MODULE_ALLOWLISTS[node.module]
            for alias in node.names:
                if alias.name not in allowed:
                    return False, (
                        f"import blocked by policy: '{node.module}.{alias.name}' "
                        f"(not in the allowlist)"
                    )
        elif isinstance(node, ast.Name):
            if _is_dunder(node.id):
                return False, f"dunder name blocked by policy: '{node.id}'"
            if node.id in BANNED_NAMES:
                return False, f"banned callable referenced by policy: '{node.id}'"
        elif isinstance(node, ast.Attribute):
            if _is_dunder(node.attr):
                return False, f"dunder attribute blocked by policy: '.{node.attr}'"
            if node.attr.startswith(BANNED_ATTR_PREFIXES):
                return False, f"private or frame attribute blocked by policy: '.{node.attr}'"
            if isinstance(node.value, ast.Name) and node.value.id in _MODULE_ALLOWLISTS:
                allowed = _MODULE_ALLOWLISTS[node.value.id]
                if node.attr not in allowed:
                    return False, (
                        f"attribute blocked by policy: '{node.value.id}.{node.attr}' "
                        f"(not in the allowlist)"
                    )
        elif isinstance(node, BANNED_NODES):
            return False, f"statement blocked by policy: {type(node).__name__}"

    return True, "ok"


# ---------------------------------------------------------------------------
# Restricted runtime namespace
# ---------------------------------------------------------------------------

def _safe_import(name: str, *args: Any, **kwargs: Any):
    """__import__ replacement: whitelist-locked to {re, math} (defense in depth;
    validate_ast already prevents any other module from being requested)."""
    if name in ALLOWED_MODULES:
        return ALLOWED_MODULES[name]
    raise ImportError(f"sandbox: import of '{name}' blocked (only re, math allowed)")


SAFE_BUILTINS: dict[str, Any] = {
    "int": int, "float": float, "str": str, "bool": bool,
    "dict": dict, "list": list, "tuple": tuple, "set": set, "frozenset": frozenset,
    "len": len, "range": range, "min": min, "max": max, "sum": sum, "abs": abs,
    "round": round, "sorted": sorted, "reversed": reversed,
    "enumerate": enumerate, "zip": zip, "any": any, "all": all,
    "map": map, "filter": filter,
    "ValueError": ValueError, "TypeError": TypeError, "KeyError": KeyError,
    "IndexError": IndexError, "AttributeError": AttributeError,
    "ZeroDivisionError": ZeroDivisionError, "Exception": Exception,
    "__import__": _safe_import,
}


def _compile_and_bind(func_code: str, func_name: str) -> Callable[[str], Any]:
    namespace: dict[str, Any] = {
        "__builtins__": SAFE_BUILTINS, "re": RE_PROXY, "math": MATH_PROXY
    }
    exec(compile(func_code, "<sandbox>", "exec"), namespace)  # noqa: S102 - policy-gated
    fn = namespace.get(func_name)
    if not callable(fn):
        raise SandboxExecError(f"function '{func_name}' is not defined in the candidate")
    return fn


def _check_result(result: Any) -> dict:
    if not isinstance(result, dict):
        raise SandboxExecError(f"expected dict result, got {type(result).__name__}")
    return result


# ---------------------------------------------------------------------------
# Signal mode (main thread, bytecode-level loops)
# ---------------------------------------------------------------------------

def _run_signal_mode(func_code: str, func_name: str, raw_text: str, timeout_ms: int) -> dict:
    def _handler(signum, frame):  # noqa: ARG001
        raise SandboxTimeoutError(f"execution exceeded {timeout_ms}ms (signal mode)")

    fn = _compile_and_bind(func_code, func_name)
    old_handler = signal.signal(signal.SIGALRM, _handler)
    started = time.perf_counter()
    try:
        signal.setitimer(signal.ITIMER_REAL, timeout_ms / 1000.0)
        result = fn(raw_text)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, old_handler)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    if elapsed_ms > timeout_ms:
        # The alarm fired but the payload swallowed the exception: fail closed.
        raise SandboxTimeoutError(f"execution exceeded {timeout_ms}ms (post-hoc check)")
    return _check_result(result)


# ---------------------------------------------------------------------------
# Process mode (spawn; SIGKILL beats GIL-holding C calls, e.g. regex DoS)
# ---------------------------------------------------------------------------

def _process_worker(result_queue, func_code: str, func_name: str, raw_text: str) -> None:
    """Top-level (picklable) worker for the spawn context. Reports every outcome
    through the queue; never raises into the child's main loop."""
    try:
        ok, msg = validate_ast(func_code)
        if not ok:
            raise SandboxPolicyError(msg)
        fn = _compile_and_bind(func_code, func_name)
        result_queue.put(("ok", _check_result(fn(raw_text))))
    except BaseException as e:  # noqa: BLE001 - deliberate: report everything to parent
        result_queue.put(("error", type(e).__name__, str(e)))


def _run_process_mode(func_code: str, func_name: str, raw_text: str, timeout_ms: int) -> dict:
    ctx = multiprocessing.get_context("spawn")
    result_queue = ctx.Queue(maxsize=1)
    proc = ctx.Process(
        target=_process_worker,
        args=(result_queue, func_code, func_name, raw_text),
        daemon=True,
    )
    started = time.perf_counter()
    proc.start()
    proc.join(timeout_ms / 1000.0)
    if proc.is_alive():
        proc.kill()
        proc.join(5.0)
        raise SandboxTimeoutError(f"execution exceeded {timeout_ms}ms (process mode, SIGKILL)")
    try:
        payload = result_queue.get(timeout=1.0)
    except _queue.Empty:
        raise SandboxExecError("sandbox worker died without result (crash or OOM)") from None
    finally:
        result_queue.close()
        result_queue.join_thread()
    kind = payload[0]
    if kind == "ok":
        return payload[1]
    _, exc_name, exc_msg = payload
    exc_cls = {
        "SandboxPolicyError": SandboxPolicyError,
        "SandboxTimeoutError": SandboxTimeoutError,
        "SandboxExecError": SandboxExecError,
    }.get(exc_name, SandboxExecError)
    raise exc_cls(f"{exc_name}: {exc_msg}" if exc_name not in ("SandboxExecError",) else exc_msg)


# ---------------------------------------------------------------------------
# Persistent worker process (hot-path isolation)
# ---------------------------------------------------------------------------

def _apply_resource_limits() -> None:
    """Best-effort address-space cap for the worker child. RLIMIT_CPU is
    deliberately NOT set: it is cumulative over the whole process lifetime, so
    a persistent worker would be killed by the kernel after enough ordinary
    traffic. The parent's per-call wall-clock timeout is the real bound."""
    if os.name != "posix":
        return
    try:
        import resource
    except ImportError:
        return
    which = getattr(resource, "RLIMIT_AS", None)
    if which is None:
        return
    gib = 1024 * 1024 * 1024
    try:
        resource.setrlimit(which, (gib, gib))
    except (ValueError, OSError):
        return


def _worker_loop(conn, func_code: str, func_name: str) -> None:
    """Top-level (picklable) body of a hot-path worker: validate + bind once,
    signal readiness, then serve calls until the parent closes the pipe or the
    parent's timeout kills this process."""
    _apply_resource_limits()
    try:
        ok, msg = validate_ast(func_code)
        if not ok:
            conn.send(("policy", msg))
            return
        fn = _compile_and_bind(func_code, func_name)
    except BaseException as e:  # noqa: BLE001 - report every startup failure
        conn.send(("startup_error", type(e).__name__, str(e)))
        return
    conn.send(("ready",))
    while True:
        try:
            request = conn.recv()
        except EOFError:
            return
        if request is None:
            return
        try:
            if isinstance(request, tuple):
                # Portfolio call: (raw_text, part) selects one parser.
                raw_text, part = request
                result = fn(raw_text, part)
            else:
                result = fn(request)
            conn.send(("ok", _check_result(result)))
        except BaseException as e:  # noqa: BLE001 - a parser error must not kill the worker
            try:
                conn.send(("error", type(e).__name__, str(e)))
            except (EOFError, BrokenPipeError, OSError):
                return


class SandboxWorker:
    """Long-lived, policy-checked worker process for the hot path.

    One spawn-context child is started at construction (after `validate_ast`)
    and reused across calls, so a call costs IPC (~tens of µs), never a fresh
    spawn. A call that exceeds `timeout_ms` is killed and respawned on the next
    call; a parser exception is reported and the child survives. All calls are
    serialized with a lock (one in-flight request per worker).
    """

    def __init__(self, func_code: str, func_name: str, *, timeout_ms: int = 100,
                 startup_timeout_s: float = 30.0):
        ok, msg = validate_ast(func_code)
        if not ok:
            raise SandboxPolicyError(msg)
        self.func_code = func_code
        self.func_name = func_name
        self.timeout_ms = timeout_ms
        self.startup_timeout_s = startup_timeout_s
        self._lock = threading.Lock()
        self._proc: "multiprocessing.process.BaseProcess | None" = None
        self._conn = None
        self._spawn()

    # -- lifecycle -----------------------------------------------------------

    def _spawn(self) -> None:
        ctx = multiprocessing.get_context("spawn")
        parent_conn, child_conn = ctx.Pipe()
        proc = ctx.Process(
            target=_worker_loop,
            args=(child_conn, self.func_code, self.func_name),
            daemon=True,
        )
        proc.start()
        child_conn.close()
        try:
            if not parent_conn.poll(self.startup_timeout_s):
                proc.kill()
                proc.join(5.0)
                parent_conn.close()
                raise SandboxExecError(
                    f"sandbox worker did not start within {self.startup_timeout_s}s"
                )
            payload = parent_conn.recv()
        except (EOFError, BrokenPipeError, OSError):
            proc.kill()
            proc.join(5.0)
            parent_conn.close()
            raise SandboxExecError("sandbox worker died during startup") from None
        if payload[0] == "ready":
            self._proc = proc
            self._conn = parent_conn
            return
        proc.kill()
        proc.join(5.0)
        parent_conn.close()
        if payload[0] == "policy":
            raise SandboxPolicyError(payload[1])
        _, exc_name, exc_msg = payload
        raise SandboxExecError(f"{exc_name}: {exc_msg}")

    def _terminate(self) -> None:
        conn, proc = self._conn, self._proc
        self._conn = None
        self._proc = None
        if conn is not None:
            conn.close()
        if proc is not None:
            if proc.is_alive():
                proc.kill()
            proc.join(5.0)

    def close(self) -> None:
        with self._lock:
            self._terminate()

    def __del__(self):
        try:
            self._terminate()
        except Exception:
            # Interpreter shutdown: process teardown is best-effort here.
            return

    # -- introspection -------------------------------------------------------

    @property
    def pid(self):
        return self._proc.pid if self._proc is not None else None

    @property
    def alive(self) -> bool:
        return self._proc is not None and self._proc.is_alive()

    # -- calls ---------------------------------------------------------------

    def call(self, raw_text: str, part: int | None = None) -> dict:
        """Run the worker's parser. With ``part`` the request is a portfolio
        call ``(raw_text, part)``; without it the wire protocol is unchanged."""
        with self._lock:
            if self._conn is None or not self.alive:
                # The child was killed while idle (OOM killer, external signal,
                # ...). Nothing was in flight for this call, so replace it
                # silently instead of reporting an infrastructure failure.
                self._terminate()
                self._spawn()
            try:
                self._conn.send(raw_text if part is None else (raw_text, part))
            except (EOFError, BrokenPipeError, OSError):
                self._terminate()
                raise SandboxExecError(
                    "sandbox worker died without result (crash or OOM)"
                ) from None
            # Keep the raise OUTSIDE the OSError guard: SandboxTimeoutError is an
            # OSError subclass and would otherwise be swallowed by it.
            if not self._conn.poll(self.timeout_ms / 1000.0):
                self._terminate()
                raise SandboxTimeoutError(
                    f"execution exceeded {self.timeout_ms}ms (worker mode)"
                )
            try:
                payload = self._conn.recv()
            except (EOFError, BrokenPipeError, OSError):
                self._terminate()
                raise SandboxExecError(
                    "sandbox worker died without result (crash or OOM)"
                ) from None
            if payload[0] == "ok":
                return payload[1]
            _, exc_name, exc_msg = payload
            raise SandboxExecError(f"{exc_name}: {exc_msg}")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def safe_execute(
    func_code: str,
    func_name: str,
    raw_text: str,
    timeout_ms: int | None = None,
    mode: str = "auto",
) -> dict:
    """Execute `func_name(func_code, raw_text)` under the sandbox policy.

    mode: "auto" (signal on main thread, else process) | "signal" | "process".
    timeout_ms: default 100 (signal) / 500 (process, absorbs macOS spawn overhead).
    """
    if mode == "auto":
        mode = "signal" if threading.current_thread() is threading.main_thread() else "process"
    if mode not in ("signal", "process"):
        raise ValueError(f"unknown mode: {mode!r}")
    if mode == "signal" and threading.current_thread() is not threading.main_thread():
        raise ValueError("mode='signal' requires the main thread (use mode='process' instead)")
    if timeout_ms is None:
        timeout_ms = 500 if mode == "process" else 100

    ok, msg = validate_ast(func_code)
    if not ok:
        raise SandboxPolicyError(msg)

    if mode == "signal":
        return _run_signal_mode(func_code, func_name, raw_text, timeout_ms)
    return _run_process_mode(func_code, func_name, raw_text, timeout_ms)
