"""`make evaluate` end to end on synthetic folders in the authors' label layout and our detection layout."""

import csv
from pathlib import Path

import pytest

from dbtw import evaluate
from dbtw.evaluation.matching import GroupCounts
from dbtw.evaluation.metrics import group_result
from dbtw.evaluation.tables import DATASETS, DETECTORS, TableRow, scenario_ground_truth

ADULTS_PER_IMAGE = 5


def write_labels(folder: Path, image: str) -> None:
    """Five adults side by side and one child, in one label file."""
    folder.mkdir(parents=True, exist_ok=True)
    adults = [f"0 {x} 0 {x + 10} 30\n" for x in range(0, 20 * ADULTS_PER_IMAGE, 20)]
    (folder / f"{image}.txt").write_text("".join(adults) + "1 200 0 210 30\n")


def write_detections(folder: Path, image: str, adults: int) -> None:
    """Hits on the first `adults` adults; never on the child."""
    folder.mkdir(parents=True, exist_ok=True)
    lines = [f"0.9 {x} 0 {x + 10} 30\n" for x in range(0, 20 * adults, 20)]
    if lines:
        (folder / f"{image}.txt").write_text("".join(lines))


@pytest.fixture
def roots(tmp_path: Path) -> tuple[Path, Path]:
    """Labels for every dataset and scenario, and our detections: YOLOX finds every adult, the others four of five."""
    labels = tmp_path / "labels"
    detections = tmp_path / "detections"
    for dataset in DATASETS:
        image = f"{dataset}_img"
        for attribute in ("gender", "age", "skin"):
            write_labels(labels / "RQ1_overall" / "GT" / dataset / attribute, image)
        for detector in DETECTORS:
            (detections / detector / dataset).mkdir(parents=True)
            write_detections(detections / detector / dataset, image, 5 if detector == "yolox" else 4)
    for scenarios in scenario_ground_truth(labels).values():
        for folder in scenarios.values():
            write_labels(folder / "age", "citypersons_img")
    return labels, detections


def run(tmp_path: Path, roots: tuple[Path, Path], out: str) -> int:
    """Run the entry point into `tmp_path / out`."""
    labels, detections = roots
    args = ["--labels-root", str(labels), "--detections-root", str(detections), "--out-dir", str(tmp_path / out)]
    return evaluate.main([*args, "--run-manifest", str(tmp_path / "run_manifest.json")])


def test_evaluate_writes_every_table_and_records_its_run(
    tmp_path: Path, roots: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tables 7-11, the one-to-one table and Figs. 2-4 are written, with the pooled counts; the run is recorded."""
    monkeypatch.setenv("DBTW_IMAGE_ID", "sha256-of-the-test-image")
    assert run(tmp_path, roots, "tables") == 0
    names = sorted(path.name for path in (tmp_path / "tables").iterdir())
    figures = ["figure2.csv", "figure3.csv", "figure4.csv"]
    assert names == [*figures, "one_to_one.csv", "table10.csv", "table11.csv", "table7.csv", "table8.csv", "table9.csv"]
    with (tmp_path / "tables" / "table7.csv").open() as f:
        rows = {(r["attribute"], r["detector"]): r for r in csv.DictReader(f)}
    yolox, csp = rows[("age", "yolox")], rows[("age", "csp")]
    assert (yolox["detected_privileged"], yolox["total_privileged"], yolox["mr_privileged"]) == ("20", "20", "0.00")
    assert (csp["detected_privileged"], csp["mr_privileged"], csp["mr_unprivileged"]) == ("16", "20.00", "100.00")
    assert rows[("skin", "csp")]["total_privileged"] == "5"  # skin is labelled on BDD100K only
    assert "make evaluate" in (tmp_path / "run_manifest.json").read_text()


def test_evaluate_writes_the_figures_tables(
    tmp_path: Path, roots: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fig. 3 per dataset without an Average row, Fig. 4 as cells of box counts, and no figure in one_to_one.csv.

    Every box is 10 x 30 px, in the first cell of each dimension. Over four datasets: 20 adults and 4 children; the 16
    adults every detector finds; the 4 children no detector finds (YOLOX finds each fifth adult, the others do not).
    """
    monkeypatch.setenv("DBTW_IMAGE_ID", "sha256-of-the-test-image")
    assert run(tmp_path, roots, "tables") == 0
    with (tmp_path / "tables" / "figure3.csv").open() as f:
        figure3 = list(csv.DictReader(f))
    assert len(figure3) == len(DATASETS) * len(DETECTORS)
    by_key = {(r["scenario"], r["detector"]): r for r in figure3}
    assert (by_key[("bdd100k", "csp")]["detected_privileged"], by_key[("bdd100k", "csp")]["total_privileged"]) == (
        "4",
        "5",
    )
    with (tmp_path / "tables" / "figure4.csv").open() as f:
        columns = ("group", "dimension", "from_px", "to_px", "pedestrians")
        figure4 = [tuple(r[c] for c in columns) for r in csv.DictReader(f)]
    assert figure4 == [
        ("adult", "width", "0", "50", "20"),
        ("adult", "height", "0", "50", "20"),
        ("child", "width", "0", "50", "1 to 9"),  # 4 children: written as a range (D7)
        ("child", "height", "0", "50", "1 to 9"),
        ("detected", "width", "0", "50", "16"),
        ("detected", "height", "0", "50", "16"),
        ("undetected", "width", "0", "50", "1 to 9"),
        ("undetected", "height", "0", "50", "1 to 9"),
    ]
    with (tmp_path / "tables" / "one_to_one.csv").open() as f:
        assert {r["table"] for r in csv.DictReader(f)} == {"7", "8", "9", "10"}


def test_two_runs_write_identical_tables(
    tmp_path: Path, roots: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same detections give byte-identical tables, Table 11's seeded draws included."""
    monkeypatch.setenv("DBTW_IMAGE_ID", "sha256-of-the-test-image")
    assert run(tmp_path, roots, "first") == 0
    assert run(tmp_path, roots, "second") == 0
    for path in sorted((tmp_path / "first").iterdir()):
        assert path.read_bytes() == (tmp_path / "second" / path.name).read_bytes(), path.name


def test_holm_families_are_the_tables() -> None:
    """Each table's p-values are corrected among themselves: one row per table gives an unchanged p-value."""
    result = group_result(GroupCounts((90.0, 70.0), (10.0, 30.0)))
    rows = [TableRow(table, "age", "all", "yolox", result, ()) for table in ("7", "8")]
    lines = evaluate.table_lines(rows)
    assert [line["p_holm"] for line in lines] == [line["p_value"] for line in lines]
    doubled = evaluate.table_lines([rows[0], TableRow("7", "gender", "all", "yolox", result, ())])
    assert float(doubled[0]["p_holm"]) == pytest.approx(2 * result.p_value, rel=1e-3)


def test_an_average_count_is_written_exactly() -> None:
    """A mean of eight counts keeps its three decimals; a whole count has none."""
    assert evaluate.count_text(7108.125) == "7108.125"
    assert evaluate.count_text(12345.5) == "12345.5"
    assert evaluate.count_text(20.0) == "20"
