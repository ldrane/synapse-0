"""README acceptance: every measured number on the front page matches its results file.

The README states measured results (calls, tokens, accuracy, silent errors, latency). Each one is
tagged with the expression that produces it from a committed results file; this test fails if any
number drifts from its data, if the headline runs are not clean validated runs, or if the limits
section disappears.
"""
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import check_readme_numbers as checker

README = ROOT / "README.md"


def test_every_tagged_number_matches_its_results_file():
    assert checker.check(README) == []
    assert len(checker.TAG.findall(README.read_text(encoding="utf-8"))) >= 40


def test_a_tampered_number_is_caught(tmp_path):
    text = README.read_text(encoding="utf-8")
    assert "**166**<!--" in text
    bad = tmp_path / "README.md"
    bad.write_text(text.replace("**166**<!--", "**106**<!--", 1), encoding="utf-8")
    problems = checker.check(bad)
    assert len(problems) == 1 and "106" in problems[0]


def test_the_headline_runs_are_clean_validated_runs():
    from benchmarks import live_eval
    sources = dict(
        pair.split("=", 1)
        for pair in checker.SOURCES.search(README.read_text(encoding="utf-8")).group(1).split()
    )
    headline = {alias: path for alias, path in sources.items() if re.fullmatch(r"r\d+|nm|rn|rs", alias)}
    assert headline, "the README must cite at least one clean run (aliases r1, r2, ...)"
    for alias, path in headline.items():
        doc = json.loads((ROOT / path).read_text(encoding="utf-8"))
        assert live_eval._validate_doc(doc) == [], (alias, path)
        assert doc["meta"]["rate_limited_calls"] == 0


def test_the_limits_stay_on_the_front_page():
    text = README.read_text(encoding="utf-8")
    assert "### Limits, stated plainly" in text
    for limit in ("Two models, few runs", "synthetic corpus", "True/false fields"):
        assert limit in text


def test_latency_statistics_come_from_the_per_record_rows():
    doc = {"runs": [{"domains": {"d": {"records": [
        {"synapse": {"lane": "fast" if i < 18 else "heal", "latency_ms": float(i + 1)},
         "baseline": {"lane": "per_request", "latency_ms": 100.0 + i}}
        for i in range(20)
    ]}}}]}
    docs = {"r9": doc}
    assert checker.evaluate("mean_ms(r9, synapse)", docs) == 10.5
    assert checker.evaluate("p95_ms(r9, synapse)", docs) == 19.0      # nearest rank: 19th of 20
    assert checker.evaluate("max_ms(r9, synapse, fast)", docs) == 18.0
    assert checker.evaluate("1 - mean_ms(r9, synapse) / mean_ms(r9, baseline)", docs) == 1 - 10.5 / 109.5
    for bad in ("mean_ms(r9)", "mean_ms(r8, synapse)", "mean_ms(r9, oracle)", "max_ms(r9, synapse, cold)"):
        try:
            checker.evaluate(bad, docs)
        except Exception:
            continue
        raise AssertionError(f"{bad} should be rejected")


def test_wrong_answers_are_counted_per_lane():
    rows = [{"synapse": {"lane": lane, "field_correct": {"a": ok, "b": True}}}
            for lane, ok in (("fast", False), ("fast", True), ("fallback", False), ("heal", True))]
    docs = {"r9": {"runs": [{"domains": {"d": {"records": rows}}}]}}
    assert checker.evaluate("wrong(r9, synapse)", docs) == 2
    assert checker.evaluate("wrong(r9, synapse, fast)", docs) == 1
    assert checker.evaluate("wrong(r9, synapse, audit)", docs) == 0
    for bad in ("wrong(r9)", "wrong(r9, oracle)", "wrong(r8, synapse)"):
        try:
            checker.evaluate(bad, docs)
        except Exception:
            continue
        raise AssertionError(f"{bad} should be rejected")
