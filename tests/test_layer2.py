"""Parity layer 2's pairing and verdict, on hand-written detections."""

from pathlib import Path

import pytest

from dbtw.data.authors_files import Box, Detection
from dbtw.parity import layer2


def det(score: float, x1: float, y1: float, x2: float, y2: float) -> Detection:
    """A detection, written out by hand."""
    return Detection(score, Box(x1, y1, x2, y2))


def test_identical_detections_all_agree() -> None:
    """The same two detections on both sides make two agreeing pairs and no disagreement."""
    same = [det(0.9, 0, 0, 20, 50), det(0.6, 100, 0, 120, 50)]
    result = layer2.pair_image(same, same)
    assert (result.pairs, result.agreeing_pairs, result.disagreeing) == (2, 2, 0)


def test_a_pair_beyond_a_tolerance_disagrees() -> None:
    """A score 0.02 apart, or a box at IoU 0.8, pairs but disagrees; both detections then count as disagreeing."""
    theirs = [det(0.90, 0, 0, 20, 50)]
    assert layer2.pair_image([det(0.88, 0, 0, 20, 50)], theirs).disagreeing == 2
    assert layer2.pair_image([det(0.90, 0, 0, 16, 50)], theirs).disagreeing == 2  # IoU 16 / 20 = 0.8
    assert layer2.pair_image([det(0.90 - layer2.SCORE_TOLERANCE / 2, 0, 0, 19, 50)], theirs).disagreeing == 0


def test_detections_below_the_pairing_iou_stay_unpaired() -> None:
    """Two boxes at IoU 1/3 are different detections: each side has one unpaired."""
    result = layer2.pair_image([det(0.9, 10, 0, 30, 50)], [det(0.9, 0, 0, 20, 50)])
    assert (result.pairs, result.disagreeing) == (0, 2)


def test_pairing_is_greedy_from_the_authors_best_score() -> None:
    """The authors' best detection takes our closest box first; their second takes what is left."""
    ours = [det(0.8, 0, 0, 20, 50), det(0.8, 2, 0, 22, 50)]
    theirs = [det(0.7, 2, 0, 22, 50), det(0.8, 1, 0, 21, 50)]
    result = layer2.pair_image(ours, theirs)
    assert result.pairs == 2


def test_an_image_with_a_file_on_one_side_only_counts_its_detections_as_disagreeing() -> None:
    """No file means no detections: the other side's detections are all unpaired."""
    result = layer2.compare_folders({"a": [det(0.9, 0, 0, 20, 50)]}, {"b": [det(0.9, 0, 0, 20, 50)]})
    assert (result.ours, result.authors, result.disagreeing) == (1, 1, 2)


def test_the_verdict_compares_the_disagreeing_share_with_its_maximum() -> None:
    """A detector passes at the maximum share and fails just above it."""
    at_limit = layer2.Comparison(ours=1000, authors=1000, pairs=995, agreeing_pairs=995)
    assert at_limit.disagreeing_share == pytest.approx(layer2.MAX_DISAGREEING_SHARE)
    line = layer2.csv_line("yolox", "all", at_limit)
    assert line["passes"] == "1"
    above = layer2.Comparison(ours=1000, authors=1000, pairs=994, agreeing_pairs=994)
    assert layer2.csv_line("yolox", "all", above)["passes"] == "0"


def test_main_writes_one_line_per_dataset_and_one_for_all(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """With matching files for one detector, layer 2 exits 0 and writes five lines for it."""
    monkeypatch.setenv("DBTW_IMAGE_ID", "sha256-of-the-test-image")
    labels = tmp_path / "labels"
    ours = tmp_path / "ours"
    for dataset in ("citypersons", "eurocity_day", "eurocity_night", "bdd100k"):
        theirs_dir = labels / "RQ1_overall" / "DT" / dataset / "csp" / "results_0"
        ours_dir = ours / "csp" / dataset
        for folder in (theirs_dir, ours_dir):
            folder.mkdir(parents=True)
            (folder / "img.txt").write_text("0.9 0 0 20 50\n")
    out = tmp_path / "out"
    args = ["--detector", "csp", "--labels-root", str(labels), "--detections-root", str(ours), "--out-dir", str(out)]
    args += ["--run-manifest", str(tmp_path / "run_manifest.json")]
    assert layer2.main(args) == 0
    lines = (out / "layer2_ports.csv").read_text().splitlines()
    assert len(lines) == 1 + 5 and lines[-1].startswith("csp,all,4,4,4,4,0,")
