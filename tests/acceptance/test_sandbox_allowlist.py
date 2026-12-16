"""Acceptance: the AST gate is an allowlist and modules are proxied.

Defect pinned: `re.enum.sys.modules["os"]` and generator-frame walks must be
rejected by validate_ast, never run inside safe_execute.
"""
import math
import re

import pytest

from core import sandbox

ESCAPE_VIA_RE_ENUM = '''import re
def f(raw_text):
    os_mod = re.enum.sys.modules["os"]
    return {"pid": os_mod.getpid()}
'''

REJECTED = {
    "re_enum": ESCAPE_VIA_RE_ENUM,
    "re_functools": "import re\ndef f(t):\n    return {'x': re.functools}\n",
    "re_copyreg": "import re\ndef f(t):\n    return {'x': re.copyreg}\n",
    "re_private_compiler": "import re\ndef f(t):\n    return {'x': re._compiler}\n",
    "math_unlisted_attr": "import math\ndef f(t):\n    return {'x': math.nonexistent_attr}\n",
    "underscore_attr_on_any_object": "def f(t):\n    return {'x': t._private}\n",
    "generator_frame": "def f(t):\n    g = (x for x in [1])\n    fr = g.gi_frame\n    return {}\n",
    "frame_back": "def f(t, fr=None):\n    return {'x': fr.f_back}\n",
    "frame_globals": "def f(t, fr=None):\n    return {'x': fr.f_globals}\n",
    "code_object": "def f(t):\n    return {'x': f.co_consts}\n",
    "traceback_frame": "def f(t, tb=None):\n    return {'x': tb.tb_frame}\n",
    "coroutine_frame": "def f(t, c=None):\n    return {'x': c.cr_frame}\n",
    "from_re_unlisted": "from re import enum\ndef f(t):\n    return {}\n",
}


@pytest.mark.parametrize("code", list(REJECTED.values()), ids=list(REJECTED))
def test_ast_gate_rejects(code):
    ok, msg = sandbox.validate_ast(code)
    assert ok is False, msg


@pytest.mark.parametrize("mode", ["signal", "process"])
def test_escape_never_runs(mode):
    with pytest.raises(sandbox.SandboxPolicyError):
        sandbox.safe_execute(ESCAPE_VIA_RE_ENUM, "f", "x", mode=mode, timeout_ms=3000)


def test_re_proxy_exposes_only_the_allowlist():
    p = sandbox.RE_PROXY
    for name in ("search", "match", "fullmatch", "findall", "finditer", "sub", "subn",
                 "split", "compile", "escape"):
        assert getattr(p, name) is getattr(re, name)
    for flag in ("IGNORECASE", "I", "MULTILINE", "M", "DOTALL", "S", "VERBOSE", "X", "ASCII", "A"):
        assert getattr(p, flag) == getattr(re, flag)
    for leaked in ("enum", "functools", "copyreg", "_compiler", "_parser", "sys"):
        assert not hasattr(p, leaked), leaked


def test_math_proxy_exposes_public_math_only():
    p = sandbox.MATH_PROXY
    assert p.isclose is math.isclose and p.floor is math.floor and p.pi == math.pi
    assert not any(hasattr(p, n) for n in ("__loader__", "__spec__", "_private"))


def test_runtime_namespace_and_import_use_the_proxies():
    assert sandbox._safe_import("re") is sandbox.RE_PROXY
    assert sandbox._safe_import("math") is sandbox.MATH_PROXY
    probe = "def f(t):\n    return {'same': re is t}\n"
    fn = sandbox._compile_and_bind(probe, "f")
    assert fn(sandbox.RE_PROXY) == {"same": True}


# A realistic parser: everything here must keep working.
REALISTIC_PARSER = r'''import re
import math
from re import IGNORECASE

PATTERN = re.compile(r"(?P<method>[A-Z]+)\s+(\S+)\s+(\d{3})\s+([\d.]+)ms", re.IGNORECASE)

def parse_line(raw_text: str) -> dict:
    t = raw_text.strip()
    m = PATTERN.search(t)
    if not m:
        return {"method": "", "status": 0, "latency_ms": 0.0, "tags": [], "slow": False}
    method, path, status, latency = m.groups()
    tags = [p.lower() for p in path.split("/") if p]
    flags = {"has_api": "api" in tags}
    flags.update({"depth": len(tags)})
    alt = re.findall(r"\d+", t, flags=IGNORECASE)
    latency_ms = round(float(latency), 1)
    label = f"{method.upper()}:{status}"
    return {
        "method": m.group("method").upper(),
        "status": int(status),
        "latency_ms": latency_ms,
        "tags": sorted(set(tags)),
        "slow": math.isclose(latency_ms, 812.0) or latency_ms > 500,
        "label": label.replace(":", "-"),
        "starts": t.startswith("POST"),
        "n_numbers": len(alt),
        "flags": flags,
    }
'''


@pytest.mark.parametrize("mode", ["signal", "process"])
def test_realistic_parser_still_runs(mode):
    ok, msg = sandbox.validate_ast(REALISTIC_PARSER)
    assert ok, msg
    out = sandbox.safe_execute(REALISTIC_PARSER, "parse_line", "  POST /api/Users 503 812.0ms ",
                               mode=mode, timeout_ms=3000)
    assert out == {
        "method": "POST", "status": 503, "latency_ms": 812.0, "tags": ["api", "users"],
        "slow": True, "label": "POST-503", "starts": True, "n_numbers": 3,
        "flags": {"has_api": True, "depth": 2},
    }
