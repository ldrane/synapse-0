"""SYNAPSE-0 loader: a per-task cache of compiled extractor callables.

Hot path: get_extractor() returns the cached callable — zero disk I/O per
request. Invalidation is event-driven: registry fires add_on_change hooks
after promote()/rollback(), so a cache can never go stale and no writer can
forget to refresh it. Each load builds a fresh module object (no sys.modules
registration): a new version can never inherit stale globals.

TaskLoader resolves the live VERSIONED artifact; versioned artifacts are
immutable, so stale bytecode is impossible by construction.
"""
import importlib.util
import os
from typing import Callable

from core import sandbox


def _load_from(path: str, func_name: str) -> Callable[[str], dict]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"live artifact not found: {path}")
    spec = importlib.util.spec_from_file_location(f"synapse_live_{func_name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fn = getattr(module, func_name, None)
    if not callable(fn):
        raise RuntimeError(f"live artifact does not define '{func_name}'")
    return fn


class TaskLoader:
    """Per-task extractor cache. `resolver` is a zero-arg callable returning
    the path of the current live artifact; consulted only on cache misses.

    isolation:
    - "process" (default): the artifact source is read once and handed to a
      persistent, policy-checked `SandboxWorker`; hot-path calls are IPC to
      that child, which the parent can kill on timeout.
    - "inprocess": the loaded artifact runs in the host interpreter (full
      builtins). Explicit opt-in for trusted code only.
    """

    def __init__(self, resolver: Callable[[], str], func_name: str, *,
                 isolation: str = "process", timeout_ms: int = 100):
        if isolation not in ("process", "inprocess"):
            raise ValueError(
                f"unknown isolation: {isolation!r} (expected 'process' or 'inprocess')"
            )
        self._resolver = resolver
        self.func_name = func_name
        self.isolation = isolation
        self.timeout_ms = timeout_ms
        self._fn: Callable[[str], dict] | None = None
        self._extract: Callable[..., dict] | None = None
        self.worker: "sandbox.SandboxWorker | None" = None

    def get_extractor(self) -> Callable[..., dict]:
        if self.isolation == "process":
            if self.worker is None:
                path = self._resolver()
                if not os.path.exists(path):
                    raise FileNotFoundError(f"live artifact not found: {path}")
                with open(path, "r", encoding="utf-8") as fh:
                    code = fh.read()
                self.worker = sandbox.SandboxWorker(
                    code, self.func_name, timeout_ms=self.timeout_ms
                )
            # SandboxWorker.call already accepts an optional part.
            return self.worker.call
        if self._fn is None:
            self._fn = _load_from(self._resolver(), self.func_name)
        if self._extract is None:
            fn = self._fn

            def extract(raw_text: str, part: int | None = None) -> dict:
                # A composed portfolio artifact takes a part; a plain parser
                # only takes the text and must never receive an extra argument.
                if part is None:
                    return fn(raw_text)
                return fn(raw_text, part)

            self._extract = extract
        return self._extract

    def invalidate(self) -> None:
        if self.worker is not None:
            self.worker.close()
            self.worker = None
        self._fn = None
        self._extract = None
