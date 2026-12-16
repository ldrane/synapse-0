"""Tests for core.telemetry: ledger, ROI math, table and dump rendering."""
import json

import pytest
import os

from core.telemetry import Telemetry


def test_counters_and_averages():
    t = Telemetry()
    for _ in range(3):
        t.record_request()
    t.record_fast_path(0.1)
    t.record_fast_path(0.3)
    t.record_shadow_audit(700.0)
    t.record_shadow_audit(900.0)
    t.record_divergence()
    t.record_quarantine()
    t.record_heal(True)
    t.record_heal(False)

    s = t.summary()
    assert s["total_requests"] == 3
    assert s["fast_path_hits"] == 2
    assert s["shadow_audits_run"] == 2
    assert s["divergences_detected"] == 1
    assert s["quarantines"] == 1
    assert s["heals_triggered"] == 2
    assert s["heals_succeeded"] == 1
    assert s["fast_path_latency_ms_avg"] == 0.2
    assert s["llm_latency_ms_avg"] == 800.0


def test_roi_math_is_honest():
    """Only zero-LLM hits generate savings; audits spent one model call, so
    they do not. The per-request cost is the measured mean oracle usage."""
    t = Telemetry(usd_per_1k_prompt=1.0, usd_per_1k_completion=2.0)
    for _ in range(100):
        t.record_request()
    for _ in range(90):
        t.record_fast_path(0.07)
    for _ in range(10):
        t.record_shadow_audit(800.0)   # matched: one model call, zero savings
        t.record_llm_usage("oracle", 800, 200)

    s = t.summary()
    assert s["estimated_tokens_saved"] == 90 * 1000
    assert s["estimated_usd_saved"] == pytest.approx(90 * (0.8 * 1.0 + 0.2 * 2.0))
    assert s["sampling_savings_ratio"] == 0.9


def test_fast_path_snapshot_matches_summary_including_oracle_mean_change():
    t = Telemetry()
    for _ in range(10):
        t.record_request()
    for _ in range(4):
        t.record_fast_path(0.05)
    t.record_llm_usage("oracle", 800, 200)

    s = t.summary()
    assert t.fast_path_snapshot() == (
        s["fast_path_hits"], s["estimated_tokens_saved"],
    )
    before_tokens_saved = s["estimated_tokens_saved"]

    # Oracle mean changes: a second oracle call with a different token profile.
    t.record_llm_usage("oracle", 100, 300)
    s = t.summary()
    assert s["estimated_tokens_saved"] != before_tokens_saved
    assert t.fast_path_snapshot() == (
        s["fast_path_hits"], s["estimated_tokens_saved"],
    )


def test_empty_telemetry_defaults_to_zero():
    s = Telemetry().summary()
    assert s["fast_path_latency_ms_avg"] == 0.0
    assert s["llm_latency_ms_avg"] == 0.0
    assert s["sampling_savings_ratio"] == 0.0
    assert s["estimated_tokens_saved"] == 0


def test_table_renders_key_numbers():
    # no constant costs; tokens come from recorded usage.
    t = Telemetry()
    t.record_request()
    t.record_llm_usage("oracle", 600, 400)
    t.record_fast_path(0.07)
    out = t.table()
    assert "fast_path_hits" in out
    assert "(100.0% zero-LLM)" in out
    assert "1000" in out          # tokens saved = 1 fast hit x 1000 measured oracle tokens


def test_dump_writes_atomic_json(tmp_path):
    t = Telemetry()
    t.record_request()
    t.record_fast_path(1.0)
    path = str(tmp_path / "telemetry.json")
    t.dump(path)
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    assert data["total_requests"] == 1
    assert data["fast_path_hits"] == 1
    assert not os.path.exists(path + ".tmp")   # no leftover tmp file


def test_reset_zeroes_ledger():
    t = Telemetry()
    t.record_request()
    t.record_fast_path(1.0)
    t.record_shadow_audit(2.0)
    t.reset()
    s = t.summary()
    assert s["total_requests"] == 0
    assert s["fast_path_hits"] == 0
    assert s["shadow_audits_run"] == 0
