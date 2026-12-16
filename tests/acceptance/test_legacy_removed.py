"""Acceptance: the legacy invoice path is gone and the package is clean.

A clean clone could not run two documented scripts (they needed an untracked
generated_pipeline.py), core/ carried invoice-specific defaults (schemas.Output,
a module-level default oracle, the flat live file), and `pip install` also
installed two generic top-level modules named `vault` and `schemas`.
"""
import importlib
import inspect
import os
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("mod", ["vault", "schemas", "runtime", "benchmark_demo", "tracer_bullet", "seed_vault"])
def test_legacy_top_level_modules_are_gone(mod):
    assert not (ROOT / f"{mod}.py").exists()
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(mod)


def test_vault_lives_in_the_package_without_module_level_delegates():
    from core import vault
    assert hasattr(vault, "Vault")
    for name in ("load", "add", "run_all", "_save", "VAULT", "_DEFAULT"):
        assert not hasattr(vault, name), name


def test_core_has_no_invoice_or_legacy_references():
    banned = ("schemas", "generated_pipeline", "flat_file", "set_default_oracle",
              "_default_oracle", "DEFAULT_OCCURRENCE_FIELDS", "extract_and_calculate")
    for path in (ROOT / "core").glob("*.py"):
        text = path.read_text(encoding="utf-8")
        for word in banned:
            assert word not in text, f"{path.name} still mentions {word!r}"


def test_core_apis_take_explicit_task_arguments():
    from core import auditor, registry
    assert "flat_file" not in inspect.signature(registry.promote).parameters
    assert "flat_file" not in inspect.signature(registry.rollback).parameters
    sig = inspect.signature(auditor.shadow_audit)
    assert sig.parameters["schema"].default is inspect.Parameter.empty
    assert inspect.signature(auditor.check_occurrence).parameters["fields"].default is inspect.Parameter.empty


def test_pyproject_ships_only_the_core_package():
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "py-modules" not in text
    assert 'packages = ["core"]' in text


def test_no_runtime_state_is_tracked():
    tracked = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True).stdout.split()
    assert not any(t.startswith("artifacts/") or t == "vault.json" or t == "generated_pipeline.py" for t in tracked)


# The one demo script: the quickstart runs offline from a clean tree.
@pytest.mark.parametrize("script", ["examples/quickstart.py"])
def test_documented_offline_scripts_run_from_a_clean_tree(script, tmp_path):
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in (os.environ.get("PYTHONPATH", ""),) if p)}
    r = subprocess.run([sys.executable, str(ROOT / script)], cwd=tmp_path, capture_output=True,
                       text=True, timeout=300, env=env)
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
