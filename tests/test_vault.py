"""Vault tests: bipartite store (gold immutable, silver refinable)."""
import json

import pytest

from core.vault import Vault


def test_legacy_cases_migrate_to_gold(tmp_path, monkeypatch):
    vault = Vault(str(tmp_path / "vault.json"))
    (tmp_path / "vault.json").write_text('[{"input": "a", "expected": {"units": 1}}]')
    cases = vault.load()
    assert cases[0]["tier"] == "gold"


def test_gold_is_immutable_against_overwrite(tmp_path, monkeypatch):
    vault = Vault(str(tmp_path / "vault.json"))
    vault.add("a", {"units": 1}, tier="gold")
    # The runtime attempts a silver overwrite: it must be refused.
    stored = vault.add("a", {"units": 2}, tier="silver")
    assert stored["expected"] == {"units": 1}
    cases = vault.load()
    assert len(cases) == 1
    assert cases[0]["tier"] == "gold"
    assert cases[0]["expected"] == {"units": 1}


def test_gold_dedupe_on_reseed(tmp_path, monkeypatch):
    vault = Vault(str(tmp_path / "vault.json"))
    vault.add("a", {"units": 1}, tier="gold")
    vault.add("a", {"units": 1}, tier="gold")
    assert len(vault.load()) == 1


def test_silver_can_be_refined(tmp_path, monkeypatch):
    vault = Vault(str(tmp_path / "vault.json"))
    vault.add("a", {"units": 1}, tier="silver")
    stored = vault.add("a", {"units": 2}, tier="silver")
    cases = vault.load()
    assert len(cases) == 1
    assert stored["expected"] == {"units": 2}
    assert cases[0]["tier"] == "silver"


def test_default_tier_is_silver(tmp_path, monkeypatch):
    vault = Vault(str(tmp_path / "vault.json"))
    vault.add("a", {"units": 1})
    assert vault.load()[0]["tier"] == "silver"


def test_invalid_tier_rejected(tmp_path, monkeypatch):
    vault = Vault(str(tmp_path / "vault.json"))
    with pytest.raises(ValueError, match="invalid tier"):
        vault.add("a", {"units": 1}, tier="bronze")


def test_run_all_covers_gold_and_silver(tmp_path, monkeypatch):
    vault = Vault(str(tmp_path / "vault.json"))
    vault.add("gold case", {"units": 1}, tier="gold")
    vault.add("silver case", {"units": 2}, tier="silver")
    # A candidate that fails only the silver case: run_all reports it (it runs every case).
    failures = vault.run_all(lambda text: {"units": 2})
    assert len(failures) == 1
    # And one that also fails the gold case:
    failures = vault.run_all(lambda text: {"units": 99})
    assert len(failures) == 2


def test_persisted_schema_has_explicit_tiers(tmp_path, monkeypatch):
    vault = Vault(str(tmp_path / "vault.json"))
    vault.add("a", {"units": 1}, tier="gold")
    with open(tmp_path / "vault.json", encoding="utf-8") as f:
        raw = json.load(f)
    assert raw[0]["tier"] == "gold"
