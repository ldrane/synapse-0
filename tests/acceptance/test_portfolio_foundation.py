"""Acceptance: the foundation of a parser portfolio.

One parser per layout, routed by fingerprint, replaces the single ever-growing
parser that failed heals (the second live run healed 0/33 times on access_log,
mostly G1_schema and G2_regression). These tests cover the pieces with no engine
change: composing many parts into one sandbox-valid artifact, recovering the parts
from it, persistent routes, calling one part through the sandbox worker and the
loader, and forgetting one sampler bucket.
"""
import json
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core import portfolio, sandbox
from core.loader import TaskLoader
from core.sampler import Sampler

N_EQ = (
    "import re\n"
    "PAT = re.compile(r\"n=(\\d+)\")\n"
    "def helper(t):\n"
    "    return PAT.search(t)\n"
    "def task(raw_text: str) -> dict:\n"
    "    m = helper(raw_text)\n"
    "    return {\"n\": int(m.group(1)) if m else 0}\n"
)
COUNT = (
    "import re\n"
    "PAT = re.compile(r\"count: (\\d+)\")\n"
    "def helper(t):\n"
    "    return PAT.search(t)\n"
    "def task(raw_text: str) -> dict:\n"
    "    m = helper(raw_text)\n"
    "    return {\"n\": int(m.group(1)) if m else -1}\n"
)
# Same top-level names used as a parameter, a keyword and an except alias.
SHADOW_A = (
    "LIMIT = 3\n"
    "def clip(x, LIMIT=LIMIT):\n"
    "    return min(x, LIMIT)\n"
    "def task(raw_text):\n"
    "    try:\n"
    "        v = int(raw_text)\n"
    "    except ValueError as clip_err:\n"
    "        return {\"n\": 0, \"why\": str(len(str(clip_err)) > 0)}\n"
    "    return {\"n\": clip(v, LIMIT=2)}\n"
)
SHADOW_B = (
    "LIMIT = 100\n"
    "def clip(x):\n"
    "    return x\n"
    "def task(raw_text):\n"
    "    return {\"n\": clip(int(raw_text)) + LIMIT}\n"
)
MULTILINE = (
    "import re\n"
    "PAT = re.compile(r\"\"\"id=(\\d+)\n"
    "end\"\"\")\n"
    "def task(raw_text):\n"
    "    m = PAT.search(raw_text)\n"
    "    return {\"n\": int(m.group(1)) if m else 0}\n"
)


def _bind(code):
    return sandbox._compile_and_bind(code, "task")


# --- compose ------------------------------------------------------------------------------

def test_composite_passes_the_sandbox_policy_and_routes_by_part():
    code = portfolio.compose("task", [N_EQ, COUNT])
    assert sandbox.validate_ast(code) == (True, "ok")
    fn = _bind(code)
    assert fn("n=5", 0) == {"n": 5}
    assert fn("count: 7", 1) == {"n": 7}
    assert fn("count: 7", 0) == {"n": 0}        # parts never leak into each other
    assert fn("n=5") == {"n": 5}                # no part given: part 0


def test_helpers_with_the_same_names_never_collide():
    fn = _bind(portfolio.compose("task", [SHADOW_A, SHADOW_B]))
    assert fn("5", 0) == {"n": 2}               # A: keyword LIMIT=2 reaches A's own clip
    assert fn("5", 1) == {"n": 105}             # B: its own clip and its own LIMIT
    assert fn("x", 0) == {"n": 0, "why": "True"}


def test_string_literals_survive_composition_byte_for_byte():
    fn = _bind(portfolio.compose("task", [N_EQ, MULTILINE]))
    assert fn("id=42\nend", 1) == {"n": 42}
    assert fn("id=42 end", 1) == {"n": 0}


def test_renaming_never_touches_text_inside_strings():
    stringy = 'TAG = "TAG"\ndef task(raw_text):\n    return {"n": len(TAG), "tag": TAG}\n'
    fn = _bind(portfolio.compose("task", [N_EQ, stringy]))
    assert fn("", 1) == {"n": 3, "tag": "TAG"}       # a text-level rename would give "_sp1_TAG"


def test_part_sources_are_recoverable_from_the_artifact():
    code = portfolio.compose("task", [N_EQ, COUNT, MULTILINE])
    assert portfolio.sources_of(code) == [N_EQ, COUNT, MULTILINE]
    assert portfolio.sources_of(N_EQ) is None                      # a plain parser
    assert portfolio.sources_of("def broken(:\n") is None


def test_compose_rejects_bad_portfolios():
    with pytest.raises(ValueError):
        portfolio.compose("task", [])
    with pytest.raises(ValueError):
        portfolio.compose("task", [N_EQ, "def other(raw_text):\n    return {}\n"])


def test_composition_is_deterministic():
    assert portfolio.compose("task", [N_EQ, COUNT]) == portfolio.compose("task", [N_EQ, COUNT])


# --- routes ----------------------------------------------------------------------------------

def test_routes_persist_and_track_failures(tmp_path):
    path = tmp_path / "state" / "routes_task.json"
    store = portfolio.RouteStore(str(path))
    assert store.get("aaaa1111") is None and not store.is_llm_only("aaaa1111")
    store.bind("aaaa1111", 0)
    assert store.record_failure("bbbb2222") == 1
    assert store.record_failure("bbbb2222") == 2
    store.give_up("bbbb2222")
    store.record_failure("cccc3333")
    store.bind("cccc3333", 1)                                       # a bind clears failures

    again = portfolio.RouteStore(str(path))                          # a new process
    assert again.get("aaaa1111") == 0 and again.get("cccc3333") == 1
    assert again.is_llm_only("bbbb2222")
    assert again.record_failure("bbbb2222") == 3
    assert again.record_failure("cccc3333") == 1
    data = json.loads(path.read_text())
    assert set(data) == {"routes", "failed", "llm_only"}
    assert not list(path.parent.glob("*.tmp"))


# --- sandbox worker and loader ------------------------------------------------------------------

def test_worker_calls_one_part_and_keeps_the_plain_call():
    worker = sandbox.SandboxWorker(portfolio.compose("task", [N_EQ, COUNT]), "task")
    try:
        assert worker.call("count: 7", 1) == {"n": 7}
        assert worker.call("count: 7", part=0) == {"n": 0}
        assert worker.call("n=5") == {"n": 5}
    finally:
        worker.close()
    plain = sandbox.SandboxWorker(N_EQ, "task")                       # a single parser still works
    try:
        assert plain.call("n=9") == {"n": 9}
    finally:
        plain.close()


@pytest.mark.parametrize("isolation", ["process", "inprocess"])
def test_loader_extractor_takes_an_optional_part(tmp_path, isolation):
    art = tmp_path / "pipeline_v1.py"
    art.write_text(portfolio.compose("task", [N_EQ, COUNT]))
    loader = TaskLoader(lambda: str(art), "task", isolation=isolation)
    try:
        extract = loader.get_extractor()
        assert extract("count: 3", 1) == {"n": 3}
        assert extract("n=4") == {"n": 4}
    finally:
        loader.invalidate()


# --- sampler ----------------------------------------------------------------------------------

def test_forget_drops_one_bucket_and_keeps_the_others():
    s = Sampler(burn_in_n=2)
    for _ in range(4):
        s.observe_clean("keep0000")
        s.observe_clean("drop0000")
    before = s.probability("keep0000")
    assert before < 1.0 and s.probability("drop0000") < 1.0
    s.forget("drop0000")
    assert s.probability("drop0000") == 1.0                          # back to burn-in
    assert s.probability("keep0000") == before                        # evidence kept
    s.forget("never000")                                              # unknown bucket: no error
