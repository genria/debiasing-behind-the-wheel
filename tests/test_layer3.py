"""Parity layer 3's allowance, comparisons and marks, on hand-built rows."""

import csv
from pathlib import Path

import pytest

from dbtw.evaluation.matching import GroupCounts
from dbtw.evaluation.metrics import group_result
from dbtw.evaluation.sensitivity import SensitivityRow
from dbtw.evaluation.tables import DETECTORS, TableRow
from dbtw.parity import layer3
from dbtw.parity.layer1 import PAPER_ERRORS
from dbtw.parity.paper import PaperCell

# 1,000 adults, 900 detected (MR 10 %); 100 children, 80 detected (MR 20 %)
ROW = TableRow("7", "age", "all", "yolox", group_result(GroupCounts((900.0, 80.0), (100.0, 20.0))), ())


def cell(metric: str, percent: str, table: str = "7", detector: str = "yolox") -> PaperCell:
    """A printed cell of the paper."""
    return PaperCell(table, "age", "all", detector, metric, percent, False)


def test_the_allowance_is_a_number_of_pedestrians_per_group() -> None:
    """Five pedestrians of the group, plus half the paper's last digit; an EOD adds its two groups' allowances."""
    assert layer3.allowance([1000]) == pytest.approx(layer3.MAX_PEDESTRIAN_DIFFERENCE / 1000 + 0.00005)
    assert layer3.allowance([1000, 100]) == pytest.approx(5 / 1000 + 5 / 100 + 0.00005)


def test_an_mr_passes_up_to_its_allowance_and_fails_beyond() -> None:
    """With 1,000 adults the allowance is 0.505 points: 10.50 % passes against 10 %, 10.51 % fails."""
    inside, outside = layer3.compare_tables([cell("mr_privileged", "10.50"), cell("mr_privileged", "10.51")], [ROW])
    assert (inside["passes"], outside["passes"]) == ("1", "0")
    assert inside["difference_percent"] == "0.5000" and inside["allowed_percent"] == "0.5050"


def test_a_paper_error_is_compared_with_its_predicted_value() -> None:
    """Where the paper prints a value wrongly, the reference is the value its evidence predicts."""
    (table, attribute, scenario, detector, metric), (predicted, _) = next(iter(PAPER_ERRORS.items()))
    printed = PaperCell(table, attribute, scenario, detector, metric, "99.99", False)
    assert layer3.reference_percent(printed) == predicted


def test_table11_compares_the_paper_with_our_widened_range() -> None:
    """At 20 % of 1,000 adults (200 drawn) the adult MR range widens by 2.505 points; the child MR is direct."""
    draws = SensitivityRow("yolox", 0.2, 0.2, 0.08, 0.12, -0.12, -0.08, 0.0)
    cells = [
        PaperCell("11", "age", "adult20", "yolox", "mr_privileged", "14.50", False),  # 2.50 above the range
        PaperCell("11", "age", "adult20", "yolox", "mr_privileged", "14.51", False),
        PaperCell("11", "age", "adult20", "yolox", "mr_unprivileged", "20.00", False),
    ]
    lines = layer3.compare_sensitivity(cells, [draws], [ROW])
    assert [line["passes"] for line in lines] == ["1", "0", "1"]
    assert lines[0]["ours_percent"] == "8.00..12.00"


def write_table(path: Path, lines: list[dict[str, str]]) -> None:
    """A parity table, as an earlier layer writes it."""
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(lines[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(lines)


def test_failures_are_attributed_to_the_earlier_layers(tmp_path: Path) -> None:
    """A failure on a detector failing layer 2, or on a cell failing layer 1, is told apart from a new one."""
    write_table(
        tmp_path / "layer1_evaluation.csv",
        [
            {"table": "7", "attribute": "age", "scenario": "all", "detector": d, "metric": "mr_privileged"}
            | {"value_matches": "0" if d == "csp" else "1", "paper_error": ""}
            for d in DETECTORS
        ],
    )
    write_table(
        tmp_path / "layer2_ports.csv",
        [{"detector": d, "dataset": "all", "passes": "0" if d == "prnet" else "1"} for d in DETECTORS],
    )
    rows = [TableRow("7", "age", "all", d, ROW.result, ()) for d in ("csp", "prnet", "mgan")]
    cells = [cell("mr_privileged", "50.00", detector=d) for d in ("csp", "prnet", "mgan")]
    lines = layer3.compare_tables(cells, rows)
    layer3.mark_earlier_layers(lines, tmp_path)
    assert [(line["layer1_passes"], line["layer2_passes"]) for line in lines] == [("0", "1"), ("1", "0"), ("1", "1")]
    summaries = layer3.verdicts(lines)
    assert summaries[0].endswith("0 on a detector failing layer 2, 1 on a cell failing layer 1, 0 on neither")
    assert summaries[1].endswith("1 on a detector failing layer 2, 0 on a cell failing layer 1, 0 on neither")
    assert summaries[2].endswith("0 on a detector failing layer 2, 0 on a cell failing layer 1, 1 on neither")


def test_the_passing_detectors_mean_is_compared_with_the_papers_mean_for_them() -> None:
    """The mean of the passing detectors, ours against the paper's, under one group's allowance.

    Ours 10 % and 20 % average 15 %; the paper's 10.00 and 21.00 average 15.50, 0.50 points away: inside the
    0.505-point allowance of 1,000 adults. With the paper at 21.02 the means are 0.51 points apart: outside.
    """
    second = TableRow("7", "age", "all", "csp", group_result(GroupCounts((800.0, 80.0), (200.0, 20.0))), ())
    paper = [
        cell("mr_privileged", "10.00"),
        cell("mr_privileged", "21.00", detector="csp"),
        cell("mr_privileged", "99.00", detector="average"),
    ]
    (inside,) = layer3.passing_averages(paper, [ROW, second], ["yolox", "csp"])
    assert inside["detector"] == layer3.PASSING_AVERAGE and inside["ours_percent"] == "15.00"
    assert (inside["paper_percent"], inside["passes"]) == ("15.5000", "1")
    paper[1] = cell("mr_privileged", "21.02", detector="csp")
    (outside,) = layer3.passing_averages(paper, [ROW, second], ["yolox", "csp"])
    assert outside["passes"] == "0"


def test_a_table11_eod_widens_by_both_groups_allowances() -> None:
    """At 20 % of 1,000 adults and 100 children the EOD allows 5/200 + 5/100 plus half a printed digit: 7.505 points."""
    draws = SensitivityRow("yolox", 0.2, 0.2, 0.08, 0.12, -0.12, -0.08, 0.0)
    cells = [
        PaperCell("11", "age", "adult20", "yolox", "eod", "-19.50", False),  # 7.50 below the range
        PaperCell("11", "age", "adult20", "yolox", "eod", "-19.51", False),
    ]
    lines = layer3.compare_sensitivity(cells, [draws], [ROW])
    assert lines[0]["allowed_percent"] == "7.5050"
    assert [line["passes"] for line in lines] == ["1", "0"]
