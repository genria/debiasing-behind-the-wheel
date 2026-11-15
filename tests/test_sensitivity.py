"""Tests for Table 11's adult subsampling and its comparison with the paper, on synthetic outcomes."""

import random

from dbtw.evaluation.sensitivity import ADULT_PROPORTIONS, SensitivityRow, subsample_rows
from dbtw.parity.layer1 import PAPER_ERRORS, compare_sensitivity, failures, within
from dbtw.parity.paper import PaperCell, read_paper_tables


def test_children_are_kept_whole_and_adults_drawn_at_each_proportion() -> None:
    """The child MR never changes; with identical adults every draw gives the same adult MR."""
    outcomes = [(0, 0.9)] * 100 + [(1, 0.5)] * 10
    rows = subsample_rows("yolox", outcomes, random.Random(0), draws=5)
    assert [row.proportion for row in rows] == list(ADULT_PROPORTIONS)
    for row in rows:
        assert abs(row.child_mr - 0.5) < 1e-12
        assert abs(row.adult_mr_min - 0.1) < 1e-12 and abs(row.adult_mr_max - 0.1) < 1e-12
        assert abs(row.eod_min - -0.4) < 1e-12


def test_same_seed_gives_the_same_draws() -> None:
    """The draws depend only on the seed."""
    outcomes = [(0, float(i % 2)) for i in range(50)] + [(1, 0.0)] * 5
    first = subsample_rows("csp", outcomes, random.Random(7), draws=20)
    second = subsample_rows("csp", outcomes, random.Random(7), draws=20)
    assert first == second


def test_adult_cells_pass_inside_the_range_and_child_cells_must_be_exact() -> None:
    """Paper adult MR within our range passes; a child MR one hundredth off fails."""
    row = SensitivityRow("yolox", 0.8, 0.4247, 0.1250, 0.1290, -0.2997, -0.2957, 1.0)
    cells = [
        PaperCell("11", "age", "adult80", "yolox", "mr_privileged", "12.68", True),
        PaperCell("11", "age", "adult80", "yolox", "mr_unprivileged", "42.48", True),
        PaperCell("11", "age", "adult80", "yolox", "eod", "-29.79", True),
    ]
    adult, child, eod = compare_sensitivity(cells, [row])
    assert adult["value_matches"] == "1" and adult["significance_matches"] == "1"
    assert child["value_matches"] == "0"
    assert eod["value_matches"] == "1"
    assert within("12.90", 0.1250, 0.1290) and not within("12.91", 0.1250, 0.1290)


def test_every_listed_paper_error_is_a_printed_cell() -> None:
    """Each documented paper error names a cell that exists in the paper's tables."""
    printed = {(c.table, c.attribute, c.scenario, c.detector, c.metric) for c in read_paper_tables()}
    unknown = sorted(set(PAPER_ERRORS) - printed)
    assert not unknown, f"Paper errors that are not printed cells: {unknown}"


def line(cell: tuple[str, str, str, str, str], paper: str, ours: str, significance: str = "1") -> dict[str, str]:
    """A comparison line as layer 1 writes it."""
    table, attribute, scenario, detector, metric = cell
    return {
        "table": table,
        "attribute": attribute,
        "scenario": scenario,
        "detector": detector,
        "metric": metric,
        "paper_percent": paper,
        "ours_percent": ours,
        "value_matches": str(int(paper == ours)),
        "significance_matches": significance,
    }


def test_failures_require_listed_paper_errors_to_equal_the_predicted_value() -> None:
    """A listed paper error passes only with the value its evidence predicts; a match with the paper fails."""
    cell = ("8", "skin", "day", "average", "mr_privileged")
    predicted = PAPER_ERRORS[cell][0]
    assert failures([line(cell, "27.31", predicted)]) == []
    assert failures([line(cell, "27.31", "27.31")]) != []
    assert failures([line(cell, "27.31", "27.20")]) != []


def test_failures_report_value_and_significance_differences() -> None:
    """Any other cell fails on a value or a significance difference."""
    cell = ("7", "age", "all", "yolox", "eod")
    assert failures([line(cell, "-29.83", "-29.83")]) == []
    assert len(failures([line(cell, "-29.83", "-29.84")])) == 1
    assert len(failures([line(cell, "-29.83", "-29.83", significance="0")])) == 1
