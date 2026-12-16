"""Loader tests: the per-task TaskLoader used by every engine.

Process isolation is covered by the hot-path isolation tests.
"""
import pytest

from core import loader

CODE = "def task(raw_text):\n    return {'n': len(raw_text)}\n"


def _artifact(tmp_path, code=CODE, name="a.py"):
    p = tmp_path / name
    p.write_text(code, encoding="utf-8")
    return str(p)


def test_module_level_legacy_singleton_is_gone():
    for name in ("get_extractor", "invalidate", "_load", "PIPELINE_FILE"):
        assert not hasattr(loader, name), name


def test_inprocess_loader_caches_after_first_load(tmp_path):
    calls = []
    path = _artifact(tmp_path)

    def resolver():
        calls.append(1)
        return path

    tl = loader.TaskLoader(resolver, "task", isolation="inprocess")
    f1 = tl.get_extractor()
    f2 = tl.get_extractor()
    assert f1 is f2 and f1("abc") == {"n": 3}
    assert len(calls) == 1


def test_invalidate_forces_exactly_one_reload(tmp_path):
    calls = []
    path = _artifact(tmp_path)

    def resolver():
        calls.append(1)
        return path

    tl = loader.TaskLoader(resolver, "task", isolation="inprocess")
    tl.get_extractor()
    tl.invalidate()
    tl.get_extractor()
    assert len(calls) == 2


def test_missing_artifact_raises_clear_error(tmp_path):
    tl = loader.TaskLoader(lambda: str(tmp_path / "missing.py"), "task", isolation="inprocess")
    with pytest.raises(FileNotFoundError):
        tl.get_extractor()
