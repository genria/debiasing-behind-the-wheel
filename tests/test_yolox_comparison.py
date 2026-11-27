"""`make parity` (the YOLOX comparison) and `make yolox-report` end to end, on synthetic data and weights."""

import csv
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from dbtw import yolox_comparison, yolox_report
from dbtw.detectors import yolox
from dbtw.evaluation.tables import DATASETS

TABLES = ["fairness_gaps.csv", "group_metrics.csv", "height_bins.csv", "reliability.csv", "roc.csv"]


def write_labels(folder: Path, image: str) -> None:
    """Two privileged pedestrians and one unprivileged, side by side."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{image}.txt").write_text("0 0 0 10 30\n0 20 0 30 30\n1 40 0 50 30\n")


@pytest.fixture
def roots(tmp_path: Path) -> dict[str, Path]:
    """Labels for every dataset; the authors' YOLOX-X finds both privileged pedestrians, plus one false positive."""
    labels = tmp_path / "labels"
    for dataset in DATASETS:
        image = f"{dataset}_img"
        for attribute in ("gender", "age", "skin"):
            write_labels(labels / "RQ1_overall" / "GT" / dataset / attribute, image)
        dt = labels / "RQ1_overall" / "DT" / dataset / "yolox" / "results_0"
        dt.mkdir(parents=True)
        (dt / f"{image}.txt").write_text("0.9 0 0 10 30\n0.8 20 0 30 30\n0.7 44 0 54 30\n")
    return {"labels": labels, "detections": tmp_path / "detections", "images": tmp_path / "images"}


def run(tmp_path: Path, roots: dict[str, Path], out: str, *extra: str) -> int:
    """Run the entry point into `tmp_path / out`."""
    args = ["--labels-root", str(roots["labels"]), "--detections-root", str(roots["detections"])]
    args += ["--images-root", str(roots["images"]), "--out-dir", str(tmp_path / out)]
    args += ["--baseline-weights", str(tmp_path / "base.pt"), "--finetuned-weights", str(tmp_path / "tuned.pt")]
    return yolox_comparison.main([*args, "--run-manifest", str(tmp_path / "run_manifest.json"), *extra])


def read(path: Path) -> list[dict[str, str]]:
    """A written table."""
    with path.open() as f:
        return list(csv.DictReader(f))


def test_authors_yolox_x_alone_gives_every_table_by_hand(
    tmp_path: Path, roots: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Privileged TPR 1, unprivileged 0; the false positive (IoU 0.43 with the unprivileged pedestrian) is theirs."""
    monkeypatch.setenv("DBTW_IMAGE_ID", "sha256-of-the-test-image")
    assert run(tmp_path, roots, "tables", "--model", "yolox_x") == 0
    assert sorted(p.name for p in (tmp_path / "tables").iterdir()) == TABLES
    groups = {(r["dataset"], r["attribute"], r["group"]): r for r in read(tmp_path / "tables" / "group_metrics.csv")}
    assert groups[("bdd100k", "age", "adult")]["tpr"] == "1.000000"
    assert groups[("bdd100k", "age", "child")]["fpr"] == "1.000000"
    assert groups[("all", "gender", "female")]["pedestrians"] == "4"  # pooled over the four dataset folders
    assert ("all", "skin", "dark") not in groups  # skin is labelled on BDD100K only: nothing to pool
    gaps = {(r["dataset"], r["attribute"], r["metric"]): r for r in read(tmp_path / "tables" / "fairness_gaps.csv")}
    assert gaps[("all", "age", "equal_opportunity")]["difference"] == "-1.000000"
    assert gaps[("all", "age", "predictive_parity")]["difference"] == "-1.000000"
    assert gaps[("all", "age", "equalized_odds")]["difference"] == "1.000000"
    heights = read(tmp_path / "tables" / "height_bins.csv")
    assert {r["pedestrians"] for r in heights} == {"0", "1 to 9"}  # 30 px boxes, fewer than MIN_CELL per group
    assert "make parity" in (tmp_path / "run_manifest.json").read_text()


def write_images_and_weights(tmp_path: Path, roots: dict[str, Path]) -> None:
    """One grey image per dataset; YOLOX-S state dicts of seeded random weights."""
    for dataset in DATASETS:
        folder = roots["images"] / dataset
        folder.mkdir(parents=True)
        cv2.imwrite(str(folder / f"{dataset}_img.png"), np.full((64, 96, 3), 120, dtype=np.uint8))
    torch.manual_seed(0)  # pyright: ignore[reportUnknownMemberType]  # its Generator return type is partly unknown
    for name in ("base.pt", "tuned.pt"):
        torch.save(yolox.build().state_dict(), tmp_path / name)


def test_yolox_s_checkpoints_run_and_two_runs_give_identical_tables(
    tmp_path: Path, roots: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both checkpoints write a detection folder per dataset; a rerun reusing them writes byte-identical tables."""
    monkeypatch.setenv("DBTW_IMAGE_ID", "sha256-of-the-test-image")
    write_images_and_weights(tmp_path, roots)
    assert run(tmp_path, roots, "first") == 0
    for model in yolox_comparison.YOLOX_S_MODELS:
        assert sorted(p.name for p in (roots["detections"] / model).iterdir()) == sorted(DATASETS)
    assert run(tmp_path, roots, "second", "--reuse-detections") == 0
    for name in TABLES:
        assert (tmp_path / "first" / name).read_bytes() == (tmp_path / "second" / name).read_bytes(), name
    models = {r["model"] for r in read(tmp_path / "first" / "group_metrics.csv")}
    assert models == set(yolox_comparison.MODELS)


def test_a_missing_checkpoint_fails_and_is_recorded(
    tmp_path: Path, roots: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """No weights file: exit status 1, and the run manifest records the failure."""
    monkeypatch.setenv("DBTW_IMAGE_ID", "sha256-of-the-test-image")
    assert run(tmp_path, roots, "tables", "--model", "yolox_s_baseline") == 1
    assert '"exit_status": 1' in (tmp_path / "run_manifest.json").read_text()


def make_report(tmp_path: Path, out: str) -> int:
    """Write the report from the tables in `tmp_path / "tables"` into `tmp_path / out`."""
    args = ["--tables-dir", str(tmp_path / "tables"), "--out-dir", str(tmp_path / out)]
    return yolox_report.main([*args, "--run-manifest", str(tmp_path / "run_manifest.json")])


def test_report_is_byte_identical_and_shows_every_figure(
    tmp_path: Path, roots: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two runs give the same bytes; the report links every figure and has no trailing whitespace."""
    monkeypatch.setenv("DBTW_IMAGE_ID", "sha256-of-the-test-image")
    assert run(tmp_path, roots, "tables", "--model", "yolox_x") == 0
    assert make_report(tmp_path, "first") == 0
    assert make_report(tmp_path, "second") == 0
    first = sorted(p.relative_to(tmp_path / "first") for p in (tmp_path / "first").rglob("*") if p.is_file())
    for path in first:
        assert (tmp_path / "first" / path).read_bytes() == (tmp_path / "second" / path).read_bytes(), path
        assert all(line == line.rstrip() for line in (tmp_path / "first" / path).read_text().splitlines()), path
    text = (tmp_path / "first" / "report.md").read_text()
    figures = sorted(p.name for p in (tmp_path / "first" / "figures").iterdir())
    assert len(figures) == 27  # nine figures for each of the three attributes
    assert all(f"(figures/{name})" in text for name in figures)
    assert "YOLOX-S" not in text.split("## Definitions")[0]  # models absent from the tables are left out


def test_missing_tables_stop_the_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """No tables: exit status 1."""
    monkeypatch.setenv("DBTW_IMAGE_ID", "sha256-of-the-test-image")
    assert make_report(tmp_path, "report") == 1
