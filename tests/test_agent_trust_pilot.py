"""Agent Trust & Drift Benchmark tests: corpus auditability, drift recovery,
blind-holdout generalization with zero recompiles, and the three-lane
comparison. Fully offline and deterministic."""
import json
import re
import time

import pytest

from benchmarks import agent_trust_pilot as pilot
from benchmarks.generate_corpus import (
    CORPUS_PATH,
    AgentOrderSettlement,
    generate,
    load_corpus,
)


# ---------------------------------------------------------------------------
# Corpus: auditability + anti-cherry-pick
# ---------------------------------------------------------------------------

def test_corpus_regenerates_byte_identical():
    """Any reviewer can regenerate and diff it: fully deterministic."""
    committed = open(CORPUS_PATH, encoding="utf-8").read()
    fresh = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in generate())
    assert committed == fresh


def test_corpus_shape_and_self_validation():
    records = load_corpus()
    assert len(records) == 120
    regimes = [r["regime"] for r in records]
    assert regimes == [1] * 40 + [2] * 40 + [3] * 40
    blocked = [r for r in records if not r["expected"]["action_approved"]]
    assert 8 <= len(blocked) <= 15                      # blocking flags present
    assert any(r["regime"] == 1 for r in blocked)       # spread across regimes
    assert any(r["regime"] == 2 for r in blocked)
    assert any(r["regime"] == 3 for r in blocked)

    for r in records:
        # Tier-0: the truth passes the schema and arithmetic contract.
        AgentOrderSettlement(**r["expected"])
        # Tier-1 (provenance): the numbers occur as tokens in the text.
        t = re.sub(r"<!--.*?-->", " ", r["text"])
        for field in ("units", "unit_price", "discount_pct", "tax_pct"):
            v = r["expected"][field]
            if v == 0:
                continue
            token = str(int(v)) if v == int(v) else str(v)
            assert re.search(rf"(?<!\d){re.escape(token)}(?!\d)", t), \
                f"idx {r['idx']}: {field}={v} does not occur in the text"
        assert r["expected"]["ref_id"] in r["text"], f"idx {r['idx']}: ref not literal"


def test_corpus_contains_drift_and_unseen_variants():
    records = {r["idx"]: r for r in load_corpus()}
    # DRIFT #1 at record 41: the HTML disappears, SWIFT text arrives.
    assert "<div" in records[40]["text"]                 # R1: HTML through record 40
    assert "SETTLEMENT" in records[41]["text"]          # R2 from record 41
    assert "<div" not in records[41]["text"]
    # Holdout: unseen variations (different tags / reversed order).
    r3_html = records[82]["text"]   # R3-A: data-quantity, reversed fields
    r3_txt = records[83]["text"]    # R3-B: compliance first, new wording
    assert "data-quantity" in r3_html and "Tax:" in r3_html.split("Discount:")[0]
    assert r3_txt.startswith(("APPROVED", "NOT APPROVED", "HOLD", "EXPIRED"))


# ---------------------------------------------------------------------------
# Pilot: the four pillars
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def pilot_ledger(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("trust_pilot"))
    t0 = time.perf_counter()
    ledger = pilot.run(root=root, verbose=False)
    ledger["wall_s"] = time.perf_counter() - t0
    return ledger


def test_pilot_runs_120_records_under_2s(pilot_ledger):
    assert pilot_ledger["records"] == 120
    assert pilot_ledger["wall_s"] < 2.0, f"pilot took {pilot_ledger['wall_s']:.2f}s"


def test_drift_at_record_41_recovers_in_one_heal(pilot_ledger):
    s = pilot_ledger["synapse"]
    assert s["drift_recovered"] is True          # record 41 servido por v2
    assert s["accuracy_r2"] == 1.0               # all of regime 2 exact


def test_blind_holdout_100_percent_no_recompiles(pilot_ledger):
    s = pilot_ledger["synapse"]
    assert s["accuracy_holdout"] == 1.0
    assert s["versions_holdout"] == [2]          # live_version frozen
    assert s["holdout_recompiles"] == 0           # zero v3


def test_zero_silent_corruptions_and_full_consistency(pilot_ledger):
    s = pilot_ledger["synapse"]
    assert s["silent_corruptions"] == 0
    assert s["consistency"] == 1.0
    assert s["accuracy_stream"] == 1.0


def test_baseline_shows_silent_corruptions_and_variance(pilot_ledger):
    """The failure mode SOB measured (arXiv:2604.25359) must be visible in the
    baseline lane: schema-valid but value-wrong, plus run-to-run variance."""
    b = pilot_ledger["baseline"]
    assert b["silent_corruptions"] > 0
    assert b["consistency"] < 1.0
    assert b["llm_calls"] == 120


def test_static_lane_collapses_from_record_41(pilot_ledger):
    st = pilot_ledger["static"]
    assert st["accuracy_stream"] == pytest.approx(0.5)   # R1 perfect, R2 dead
    assert st["accuracy_holdout"] == 0.0                  # holdout: 0%
    assert st["llm_calls"] == 1


def test_call_reduction_and_bucket_transparency(pilot_ledger):
    s = pilot_ledger["synapse"]
    b = pilot_ledger["baseline"]
    reduction = b["llm_calls"] / s["llm_calls"]
    assert reduction >= 1.5                    # honest short run (burn-in tax included)
    assert pilot_ledger["buckets"] >= 5        # the fragmentation is reported, not hidden
    assert s["llm_calls"] < b["llm_calls"]


# ---------------------------------------------------------------------------
# Live Arena: the visual instrument must serve the real payload.
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def arena_payload():
    from benchmarks import live_arena
    return live_arena.build_payload()


def test_live_arena_payload_is_real_engine_output(arena_payload):
    """The arena payload is a real engine run: 120x3 rows, with the four pillars
    measured and the contrast lanes populated."""
    lanes = arena_payload["lanes"]
    assert arena_payload["meta"]["records"] == 120
    assert {k: len(v["rows"]) for k, v in lanes.items()} == {
        "baseline": 120, "static": 120, "synapse": 120,
    }

    syn = lanes["synapse"]["summary"]
    assert syn["accuracy"] == 1.0
    assert syn["silent_corruptions"] == 0
    assert syn["drift"]["record"] == 41
    assert (syn["drift"]["from"], syn["drift"]["to"]) == (1, 2)
    assert syn["drift"]["downtime"] == 0
    assert syn["holdout_versions"] == [2]
    assert syn["recompiles"] == 0
    assert syn["fast_hits"] > 0 and syn["e2e_us_p50"] > 0

    base = lanes["baseline"]["summary"]
    assert base["silent_corruptions"] == 7      # run 0 of seed 2026
    assert base["accuracy_stream"] == pytest.approx(0.9375)
    assert base["accuracy_holdout"] == pytest.approx(0.95)

    st = lanes["static"]["summary"]
    assert st["correct"] == 40 and st["hard_failures"] == 80
    assert st["accuracy_holdout"] == 0.0

    assert arena_payload["cards"]["holdout"]["value"] == "100.0%"
    assert all(isinstance(r["engine_us"], float) for r in lanes["synapse"]["rows"])


def test_live_arena_http_serves_page_and_json(arena_payload):
    import json as _json
    import threading
    import urllib.request

    from benchmarks import live_arena

    httpd = live_arena.make_server(port=0, payload=arena_payload)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{httpd.server_address[1]}"
        html = urllib.request.urlopen(base_url + "/", timeout=10).read().decode("utf-8")
        assert "SYNAPSE-0" in html
        assert "RUN 120-RECORD COLLISION" in html
        assert "#07090E" in html and "#10B981" in html   # obsidian + emerald tokens
        assert "LIVE PAYLOAD" in html
        # recording contract + evidence-preserving compaction + rich diffs
        assert "DRIFT_HOLD_MS" in html and "compactAll" in html
        assert 'QS.get("speed")' in html and 'QS.get("autoplay")' in html
        assert "<del>" in html and ".corrupt" in html
        assert "~480" not in html        # no stale hardcoded latency label
        # cards must start blank: no final KPI baked into the served HTML
        assert "fillCard" in html and "resolves at #41" in html
        assert "100.0%" not in html and "1 request" not in html

        # recording URL must serve the page, not a 404 (query string regression)
        for query in ("?autoplay=1&speed=1", "?autoplay=1&speed=instant", "?pause=0"):
            with urllib.request.urlopen(base_url + "/" + query, timeout=10) as resp:
                assert resp.status == 200
                assert b"SYNAPSE-0" in resp.read()

        raw = urllib.request.urlopen(base_url + "/api/payload", timeout=10).read()
        served = _json.loads(raw)
        assert len(served["lanes"]["synapse"]["rows"]) == 120
        assert served["cards"]["cpu"]["value"].endswith("\u00b5s")
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_live_arena_strict_regime_and_slip_contracts(arena_payload):
    """R1 is flawless, the collapse is exactly at #41, and no corruption falls
    outside the 12 calibrated slip points. The version timeline is exact."""
    from benchmarks import live_arena

    lanes = arena_payload["lanes"]

    st_rows = lanes["static"]["rows"]
    assert all(r["ok"] for r in st_rows[:40])                 # R1: 40/40
    assert next(r["idx"] for r in st_rows if not r["ok"]) == 41
    assert not any(r["ok"] for r in st_rows[40:])             # R2+R3: 0/80

    base_rows = lanes["baseline"]["rows"]
    corrupted = [r["idx"] for r in base_rows if not r["ok"]]
    assert set(corrupted) <= set(live_arena.pilot.SLIP_MODES)
    assert len(corrupted) == lanes["baseline"]["summary"]["silent_corruptions"]
    for r in base_rows:
        for e in r["events"]:
            if e["kind"] == "corruption":
                assert {"field", "expected", "got"} <= set(e)

    versions = {r["idx"]: r["version"] for r in lanes["synapse"]["rows"]}
    assert all(versions[i] == 1 for i in range(1, 41))
    assert all(versions[i] == 2 for i in range(41, 121))


def test_live_arena_cards_are_derived_and_dual_contrast(arena_payload):
    """The cards cannot be hardcoded text: they are derived from the payload and
    mark the comparative numbers for typographic contrast. The CPU headline uses
    the fast-path P50 (stable), not the P50 mixed with audits (which swings with
    load)."""
    syn = arena_payload["lanes"]["synapse"]["summary"]
    cards = arena_payload["cards"]
    assert cards["holdout"]["value"] == f"{syn['accuracy_holdout'] * 100:.1f}%"
    assert cards["cpu"]["value"] == f"{syn['e2e_fast_us_p50']:.0f} \u00b5s"
    assert "fast-path P50" in cards["cpu"]["sub"]
    assert syn["e2e_fast_us_p50"] > 0
    assert syn["e2e_fast_n"] == syn["fast_hits"]     # one sample per fast path
    assert cards["drift"]["value"] == f"{syn['drift']['attempts']} request"
    assert all("<strong>" in c["sub"] for c in cards.values())
    assert str(syn["llm_calls"]) in cards["reduction"]["sub"]
    assert "projected" in cards["reduction"]["sub"]   # a projection, not a measurement


def test_live_arena_check_exits_zero():
    from benchmarks import live_arena
    assert live_arena.check(verbose=False) == 0

