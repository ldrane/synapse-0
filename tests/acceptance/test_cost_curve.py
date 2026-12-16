"""Cost-curve acceptance: the README's figure is generated from its results file.

The figure carries the project's central claim (model calls flatten as layouts are learned and rise
only when something new arrives), so it may never be drawn or edited by hand.
"""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import check_readme_numbers as checker
import plot_cost_curve as plot


def test_the_committed_figure_matches_its_data():
    doc = json.loads(plot.SOURCE.read_text(encoding="utf-8"))
    assert plot.OUT.read_text(encoding="utf-8") == plot.render(doc)


def test_the_curves_end_at_the_measured_totals():
    doc = json.loads(plot.SOURCE.read_text(encoding="utf-8"))
    totals = sum(plot.cumulative_calls(doc, d)[-1] for d, _, _ in plot.DOMAINS)
    assert totals == doc["aggregates"]["synapse"]["llm_calls"]
    for d, _, _ in plot.DOMAINS:
        assert [r for r, _, _ in plot.regime_spans(doc, d)] == ["train", "drift", "holdout"]


def test_the_readme_shows_the_figure():
    assert "](docs/cost_curve.svg)" in (ROOT / "README.md").read_text(encoding="utf-8")


def test_call_counts_over_a_slice_of_records():
    doc = {"runs": [{"domains": {"d": {"records": [{"synapse": {"llm_calls": i % 3}} for i in range(10)]}}}]}
    docs = {"r9": doc}
    assert checker.evaluate("calls(r9, d, 0, 10)", docs) == sum(i % 3 for i in range(10))
    assert checker.evaluate("calls(r9, d, 3, 6)", docs) == 0 + 1 + 2
    for bad in ("calls(r9, d, 0)", "calls(r9, d, 5, 5)", "calls(r9, d, 0, 11)", "calls(r8, d, 0, 1)",
                "calls(r9, d, 0.5, 2)"):
        try:
            checker.evaluate(bad, docs)
        except Exception:
            continue
        raise AssertionError(f"{bad} should be rejected")
