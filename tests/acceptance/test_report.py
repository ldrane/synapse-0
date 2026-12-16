"""Report acceptance: every measured number in docs/REPORT.md matches its results file."""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import check_readme_numbers as checker

REPORT = ROOT / "docs" / "REPORT.md"


def test_every_tagged_number_in_the_report_matches_its_results_file():
    assert checker.check(REPORT) == []
    assert len(checker.TAG.findall(REPORT.read_text(encoding="utf-8"))) >= 50


def test_the_report_keeps_its_failures_section():
    text = REPORT.read_text(encoding="utf-8")
    assert "## 5. What failed" in text and "Unverifiable fields propagate errors" in text
