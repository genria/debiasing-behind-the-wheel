"""`make report` on synthetic tables in the layout `make evaluate` and parity layer 3 write."""

import csv
import json
from pathlib import Path

import pytest

from dbtw import report
from dbtw.evaluation.tables import ATTRIBUTES, DATASETS, DETECTORS

FIGURES = sorted(
    [f"{kind}_table{table}.svg" for kind in ("mr", "eod") for table in report.TABLES]
    + [f"{kind}_figure{figure}.svg" for kind in ("mr", "eod") for figure in ("2", "3")]
    + ["figure4.svg", "table11.svg", "parity_layer3.svg"]
)
INPUTS = sorted(
    [f"table{table}.csv" for table in (*report.TABLES, "11")]
    + [f"figure{figure}.csv" for figure in ("2", "3", "4")]
    + ["layer3_end_to_end.csv"]
)


def write_csv(path: Path, lines: list[dict[str, str]]) -> None:
    """Write dictionaries with one shared header."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(lines[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(lines)


def table_line(table: str, attribute: str, scenario: str, detector: str) -> dict[str, str]:
    """One line of Tables 7-10: MRs of 10 % and 20 %, an EOD of -10 % and its intervals."""
    return {
        "table": table,
        "attribute": attribute,
        "scenario": scenario,
        "detector": detector,
        "mr_privileged": "10.00",
        "mr_unprivileged": "20.00",
        "eod": "-10.00",
        "significant": "1" if detector == "yolox" else "0",
        "mr_privileged_ci_low": "8.00",
        "mr_privileged_ci_high": "12.00",
        "mr_unprivileged_ci_low": "17.00",
        "mr_unprivileged_ci_high": "23.00",
        "eod_ci_low": "-13.00",
        "eod_ci_high": "-7.00",
    }


@pytest.fixture
def results(tmp_path: Path) -> tuple[Path, Path]:
    """Tables 7-11 for every detector and the Average row, Figs. 2-4, and layer 3's cells for two detectors."""
    tables = tmp_path / "tables"
    parity = tmp_path / "parity"
    for table in report.TABLES:
        write_csv(
            tables / f"table{table}.csv",
            [
                table_line(table, attribute, scenario, detector)
                for attribute in ATTRIBUTES
                for scenario in report.SCENARIOS[table]
                for detector in (*DETECTORS, "average")
            ],
        )
    for figure, attribute in (("2", "gender"), ("3", "age")):
        write_csv(
            tables / f"figure{figure}.csv",
            [
                table_line(f"fig{figure}", attribute, dataset, detector)
                for dataset in DATASETS
                for detector in DETECTORS
            ],
        )
    write_csv(
        tables / "figure4.csv",
        [
            {"group": group, "dimension": dimension, "from_px": low, "to_px": high, "pedestrians": count}
            for group in ("adult", "child", "detected", "undetected")
            for dimension in ("width", "height")
            for low, high, count in (("0", "50", "12"), ("50", "150", "1 to 9"))
        ],
    )
    write_csv(
        tables / "table11.csv",
        [
            {
                "detector": d,
                "adult_percent": str(p),
                "mr_child": "40.00",
                "mr_adult_min": "9.00",
                "mr_adult_max": "11.00",
            }
            for d in DETECTORS
            for p in (80, 60, 40, 20)
        ],
    )
    write_csv(
        parity / "layer3_end_to_end.csv",
        [
            {"table": "7", "detector": "yolox", "metric": "mr_privileged", "reference_percent": "10.00",
             "ours_percent": "10.01", "layer2_passes": "1"},
            {"table": "7", "detector": "prnet", "metric": "eod", "reference_percent": "-5.00",
             "ours_percent": "-8.00", "layer2_passes": "0"},
            {"table": "11", "detector": "yolox", "metric": "mr_adult", "reference_percent": "12.29..13.10",
             "ours_percent": "12.50", "layer2_passes": "1"},
            {"table": "7", "detector": "average", "metric": "eod", "reference_percent": "-6.00",
             "ours_percent": "-6.50", "layer2_passes": ""},
            {"table": "7", "detector": "average_layer2_passing", "metric": "eod", "reference_percent": "-7.00",
             "ours_percent": "-7.00", "layer2_passes": "1"},
        ],
    )  # fmt: skip
    return tables, parity


def run(tmp_path: Path, results: tuple[Path, Path], out: str) -> int:
    """Run the entry point into `tmp_path / out`."""
    tables, parity = results
    args = ["--tables-dir", str(tables), "--parity-dir", str(parity), "--out-dir", str(tmp_path / out)]
    return report.main([*args, "--run-manifest", str(tmp_path / "run_manifest.json")])


def test_report_draws_every_figure_and_records_its_run(
    tmp_path: Path, results: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The figures are written as SVG without trailing whitespace; the run records its inputs' hashes, and no seed."""
    monkeypatch.setenv("DBTW_IMAGE_ID", "sha256-of-the-test-image")
    assert run(tmp_path, results, "figures") == 0
    assert sorted(path.name for path in (tmp_path / "figures").iterdir()) == FIGURES
    texts = [(tmp_path / "figures" / name).read_text() for name in FIGURES]
    assert all(text.startswith("<?xml") for text in texts)
    assert not [
        name
        for name, text in zip(FIGURES, texts, strict=True)
        if any(line != line.rstrip() for line in text.splitlines())
    ]
    entries = json.loads((tmp_path / "run_manifest.json").read_text())
    assert [(entry["stage"], entry["seed"], entry["exit_status"]) for entry in entries] == [("make report", None, 0)]
    assert sorted(entries[0]["derived_files"]) == INPUTS


def test_report_gives_identical_files_from_the_same_tables(
    tmp_path: Path, results: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two runs on the same tables write byte-identical figures: no date, fixed element IDs."""
    monkeypatch.setenv("DBTW_IMAGE_ID", "sha256-of-the-test-image")
    assert run(tmp_path, results, "first") == 0
    assert run(tmp_path, results, "second") == 0
    for name in FIGURES:
        assert (tmp_path / "first" / name).read_bytes() == (tmp_path / "second" / name).read_bytes(), name


def test_report_stops_when_a_detector_line_is_missing(
    tmp_path: Path, results: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A table without one detector's line is an error naming the detector, and nothing is written."""
    monkeypatch.setenv("DBTW_IMAGE_ID", "sha256-of-the-test-image")
    tables, _ = results
    path = tables / "table8.csv"
    path.write_text("".join(line for line in path.read_text().splitlines(keepends=True) if ",mgan," not in line))
    assert run(tmp_path, results, "figures") == 1
    assert "mgan" in capsys.readouterr().err
    assert not (tmp_path / "figures").exists()


def test_report_refuses_without_an_image_id(
    tmp_path: Path, results: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without `DBTW_IMAGE_ID` nothing is drawn and nothing is recorded."""
    monkeypatch.delenv("DBTW_IMAGE_ID", raising=False)
    assert run(tmp_path, results, "figures") == 1
    assert not (tmp_path / "figures").exists()
    assert not (tmp_path / "run_manifest.json").exists()


def test_parity_points_keep_only_the_detectors_of_tables_7_to_10(results: tuple[Path, Path]) -> None:
    """Table 11's ranges and both Average rows are left out; the layer 2 outcome splits the rest."""
    _, parity = results
    lines = report.read_csv(parity / "layer3_end_to_end.csv")
    assert report.parity_points(lines, "mr", layer2_passes=True) == [(10.0, 10.01)]
    assert report.parity_points(lines, "eod", layer2_passes=False) == [(-5.0, -8.0)]
    assert report.parity_points(lines, "eod", layer2_passes=True) == []
