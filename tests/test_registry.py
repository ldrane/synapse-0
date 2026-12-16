"""Tests for core.registry: versioned artifacts, atomic promotion, rollback."""
import json
import os

import pytest

from core import registry

CODE_V1 = "def extract_and_calculate(raw_text):\n    return {'units': 1}\n"
CODE_V2 = "def extract_and_calculate(raw_text):\n    return {'units': 2}\n"
CODE_V3 = "def extract_and_calculate(raw_text):\n    return {'units': 3}\n"


def _read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def _live_code(tmp_path):
    v = registry.live_version(root=str(tmp_path))
    return _read(tmp_path / "artifacts" / f"pipeline_v{v}.py")


def test_promote_first_version(tmp_path):
    v = registry.promote(CODE_V1, "initial synthesis", root=str(tmp_path))
    assert v == 1
    assert _live_code(tmp_path) == CODE_V1
    assert _read(tmp_path / "artifacts" / "pipeline_v1.py") == CODE_V1
    manifest = json.loads(_read(tmp_path / "artifacts" / "manifest.json"))
    assert manifest["live_version"] == 1
    entry = manifest["versions"]["1"]
    assert entry["sha256"] == registry.sha256_of(CODE_V1)
    assert entry["reason"] == "initial synthesis"
    assert entry["promoted_at_utc"]
    assert manifest["history"][-1]["event"] == "promote"


def test_promote_increments_versions(tmp_path):
    assert registry.promote(CODE_V1, "v1", root=str(tmp_path)) == 1
    assert registry.promote(CODE_V2, "v2", root=str(tmp_path)) == 2
    assert _live_code(tmp_path) == CODE_V2
    assert (tmp_path / "artifacts" / "pipeline_v1.py").exists()
    assert (tmp_path / "artifacts" / "pipeline_v2.py").exists()
    assert registry.live_version(root=str(tmp_path)) == 2


def test_promote_is_idempotent_for_identical_bytes(tmp_path):
    registry.promote(CODE_V1, "v1", root=str(tmp_path))
    registry.promote(CODE_V1, "same bytes, new reason", root=str(tmp_path))
    assert registry.live_version(root=str(tmp_path)) == 1
    assert not (tmp_path / "artifacts" / "pipeline_v3.py").exists()
    manifest = json.loads(_read(tmp_path / "artifacts" / "manifest.json"))
    assert len(manifest["versions"]) == 1
    assert len(manifest["history"]) == 2  # both promote events are logged


def test_rollback_default_restores_previous(tmp_path):
    registry.promote(CODE_V1, "v1", root=str(tmp_path))
    registry.promote(CODE_V2, "v2", root=str(tmp_path))
    assert registry.rollback(root=str(tmp_path)) is True
    assert _live_code(tmp_path) == CODE_V1
    assert registry.live_version(root=str(tmp_path)) == 1
    manifest = json.loads(_read(tmp_path / "artifacts" / "manifest.json"))
    assert manifest["history"][-1]["event"] == "rollback"


def test_rollback_to_specific_version(tmp_path):
    for code in (CODE_V1, CODE_V2, CODE_V3):
        registry.promote(code, "x", root=str(tmp_path))
    assert registry.rollback(to_version=2, root=str(tmp_path)) is True
    assert _live_code(tmp_path) == CODE_V2


def test_rollback_fails_when_no_previous_version(tmp_path):
    registry.promote(CODE_V1, "v1", root=str(tmp_path))
    assert registry.rollback(root=str(tmp_path)) is False
    assert _live_code(tmp_path) == CODE_V1


def test_rollback_fails_on_unknown_version(tmp_path):
    registry.promote(CODE_V1, "v1", root=str(tmp_path))
    assert registry.rollback(to_version=99, root=str(tmp_path)) is False


def test_rollback_on_empty_registry_returns_false(tmp_path):
    assert registry.rollback(root=str(tmp_path)) is False
    assert registry.live_version(root=str(tmp_path)) is None


def test_promote_rejects_empty_code(tmp_path):
    with pytest.raises(ValueError, match="empty"):
        registry.promote("   ", "nope", root=str(tmp_path))


def test_tampered_artifact_without_manifest_entry_raises(tmp_path):
    # A pipeline_vN.py that the registry never wrote = integrity violation.
    os.makedirs(tmp_path / "artifacts", exist_ok=True)
    (tmp_path / "artifacts" / "pipeline_v1.py").write_text("evil()\n")
    with pytest.raises(RuntimeError, match="immutability"):
        registry.promote(CODE_V2, "v1", root=str(tmp_path))


def test_hash_tampering_detected_on_rollback(tmp_path):
    registry.promote(CODE_V1, "v1", root=str(tmp_path))
    registry.promote(CODE_V2, "v2", root=str(tmp_path))
    (tmp_path / "artifacts" / "pipeline_v1.py").write_text("tampered()\n")
    with pytest.raises(RuntimeError, match="integrity"):
        registry.rollback(root=str(tmp_path))
