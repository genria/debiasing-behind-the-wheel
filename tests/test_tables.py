"""Tests for table assembly and the layer-1 comparison, on synthetic folders in the authors' layout."""

from pathlib import Path

import pytest

from dbtw.evaluation.matching import GroupCounts
from dbtw.evaluation.tables import (
    DATASETS,
    RUNS,
    DetectionSource,
    read_runs,
    released_detections,
    rq1_tables,
    scenario_table,
    sum_counts,
)
from dbtw.parity.layer1 import compare
from dbtw.parity.paper import PaperCell, as_printed_percent, read_paper_tables

HIT = "0.9 0 0 10 10\n"  # a detection exactly on the pedestrian below
PEDESTRIAN_BOX = "0 0 10 10"


def write_image(gt: Path, image: str, groups: list[int]) -> None:
    """One label file with one pedestrian per group code, all on the same box."""
    gt.mkdir(parents=True, exist_ok=True)
    (gt / f"{image}.txt").write_text("".join(f"{g} {PEDESTRIAN_BOX}\n" for g in groups))


def write_detections(dt: Path, image: str, hit_runs: range) -> None:
    """A detection file per run: a hit in `hit_runs`, an empty file in the others."""
    for run in range(RUNS):
        folder = dt / f"results_{run}"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{image}.txt").write_text(HIT if run in hit_runs else "")


def scenario_runs(dt: Path) -> DetectionSource:
    """The ten runs under `dt/<detector>/results_<k>`, whatever the scenario."""
    return lambda scenario, detector: read_runs([[dt / detector / f"results_{k}"] for k in range(RUNS)])


def test_table7_pools_datasets_by_summing_their_averaged_counts(tmp_path: Path) -> None:
    """Two adults and one child per dataset; the adult is always detected, the child in half the runs."""
    for dataset in DATASETS:
        gt = tmp_path / "RQ1_overall" / "GT" / dataset
        for attribute in ("gender", "age", "skin"):
            write_image(gt / attribute, f"{dataset}_a", [0])
            write_image(gt / attribute, f"{dataset}_b", [0, 1])
        dt = tmp_path / "RQ1_overall" / "DT" / dataset / "yolox"
        write_detections(dt, f"{dataset}_a", range(RUNS))
        write_detections(dt, f"{dataset}_b", range(RUNS // 2))
    all_rows = rq1_tables(tmp_path, released_detections(tmp_path), detectors=("yolox",))
    rows = {(r.attribute, r.detector): r for r in all_rows if r.table == "7"}
    age = rows[("age", "yolox")].result
    # per dataset: adults 1.5 detected of 2, child 0.5 of 1; four datasets pooled
    assert age.counts == GroupCounts(detected=(6.0, 2.0), missed=(2.0, 2.0))
    assert age.miss_rate == pytest.approx((0.25, 0.5), abs=1e-12)
    assert age.eod == pytest.approx(-0.25, abs=1e-12)
    skin = rows[("skin", "yolox")].result  # BDD100k only
    assert skin.counts == GroupCounts(detected=(1.5, 0.5), missed=(0.5, 0.5))
    assert rows[("age", "average")].result.counts == age.counts
    # Figs. 2-3: each dataset on its own, gender and age only, no Average row
    figures = {(r.table, r.attribute, r.scenario, r.detector): r for r in all_rows if r.table != "7"}
    assert sorted({(t, a) for t, a, _, _ in figures}) == [("fig2", "gender"), ("fig3", "age")]
    assert {d for _, _, _, d in figures} == {"yolox"}
    for dataset in DATASETS:
        figure_age = figures[("fig3", "age", dataset, "yolox")]
        assert figure_age.result.counts == GroupCounts(detected=(1.5, 0.5), missed=(0.5, 0.5))
        assert len(figure_age.run_counts) == RUNS


def test_average_row_is_the_mean_of_the_detectors_counts(tmp_path: Path) -> None:
    """The average of one always-detecting and one never-detecting detector."""
    gt = tmp_path / "GT"
    write_image(gt / "age", "img", [0, 1])
    write_detections(tmp_path / "DT" / "yolox", "img", range(RUNS))
    write_detections(tmp_path / "DT" / "csp", "img", range(0))
    rows = scenario_table("8", {"day": gt}, scenario_runs(tmp_path / "DT"), detectors=("yolox", "csp"))
    average = next(r for r in rows if r.detector == "average")
    assert average.result.counts == GroupCounts(detected=(0.5, 0.5), missed=(0.5, 0.5))
    assert average.result.miss_rate == pytest.approx((0.5, 0.5), abs=1e-12)


def test_runs_merge_folders_by_image_name_and_refuse_clashes(tmp_path: Path) -> None:
    """Weather detections come from several dataset folders; a name in two of them is an error."""
    write_detections(tmp_path / "a" / "yolox", "one", range(RUNS))
    write_detections(tmp_path / "b" / "yolox", "two", range(RUNS))
    runs = read_runs([[tmp_path / "a" / "yolox" / "results_0", tmp_path / "b" / "yolox" / "results_0"]])
    assert sorted(runs[0]) == ["one", "two"]
    write_detections(tmp_path / "b" / "yolox", "one", range(RUNS))
    with pytest.raises(ValueError, match="more than one"):
        read_runs([[tmp_path / "a" / "yolox" / "results_0", tmp_path / "b" / "yolox" / "results_0"]])


def test_sum_counts_adds_each_group() -> None:
    """Pooling sums detected and missed per group."""
    parts = [GroupCounts((1.0, 2.0), (3.0, 4.0)), GroupCounts((0.5, 0.0), (0.0, 1.0))]
    assert sum_counts(parts) == GroupCounts((1.5, 2.0), (3.0, 5.0))


@pytest.mark.parametrize(
    ("fraction", "printed"),
    [
        (0.12345, "12.35"),
        (-0.12345, "-12.35"),
        (0.0978, "9.78"),
        (-0.2014, "-20.14"),
        (0.00001, "0.00"),
        (-0.00001, "0.00"),
    ],
)
def test_values_are_rounded_as_printed(fraction: float, printed: str) -> None:
    """Percent with two decimals, halves away from zero, using the decimal the binary value stands for."""
    assert as_printed_percent(fraction) == printed


def test_paper_tables_hold_every_printed_cell() -> None:
    """Tables 7-10: 8 detectors and the average, 3 metrics, per attribute and scenario; Table 11: 8 detectors x 4."""
    cells = read_paper_tables()
    per_table = {table: sum(c.table == table for c in cells) for table in ("7", "8", "9", "10", "11")}
    assert per_table == {"7": 81, "8": 162, "9": 243, "10": 162, "11": 96}
    age_eod = next(c for c in cells if (c.table, c.attribute, c.detector, c.metric) == ("7", "age", "average", "eod"))
    assert (age_eod.percent, age_eod.shaded) == ("-20.14", True)  # paper Table 7 and §4.1


def test_compare_flags_value_and_significance_separately(tmp_path: Path) -> None:
    """A cell can match in value and differ in significance; a cell with no row of ours fails both."""
    gt = tmp_path / "GT"
    write_image(gt / "age", "img", [0, 1])
    write_detections(tmp_path / "DT" / "yolox", "img", range(RUNS))
    rows = scenario_table("8", {"day": gt}, scenario_runs(tmp_path / "DT"), detectors=("yolox",))
    cells = [
        PaperCell("8", "age", "day", "yolox", "mr_privileged", "0.00", True),
        PaperCell("8", "age", "night", "yolox", "mr_privileged", "0.00", False),
    ]
    matched, missing = compare(cells, rows)
    assert (matched["value_matches"], matched["significance_matches"]) == ("1", "0")
    assert (missing["value_matches"], missing["significance_matches"]) == ("0", "0")
