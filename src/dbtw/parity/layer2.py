"""Parity layer 2: each port's detections against the authors' released detections, image by image.

Usage:
    python -m dbtw.parity.layer2 [--detector NAME ...] [--labels-root PATH] [--detections-root PATH] [--out-dir PATH]
                                 [--run-manifest PATH]

Steps, for each ported detector and each dataset:

1. Read our detection files (`make detect`) and the authors' first released run, `results_0`; the ten released runs
   give identical counts (layer 1).
2. In each image, pair the detections greedily: the authors' detections in descending score order, each with the
   unpaired detection of ours of highest IoU, when that IoU is at least `PAIR_IOU`.
3. A pair agrees when its IoU is at least `BOX_IOU_TOLERANCE` and its scores differ by at most
   `SCORE_TOLERANCE`. Every other detection, on either side, disagrees: a pair outside the tolerances, or a detection
   left unpaired.
4. Write `layer2_ports.csv`: one line per detector and dataset, and one for all four datasets, with the counts and
   the worst pair.

A detector passes when, over all four datasets, the disagreeing detections are at most `MAX_DISAGREEING_SHARE` of
all detections (ours plus the authors'). Both files hold only scores above 0.5, so a detection whose score lies near
0.5 can be kept on one side only; the share allows for those. Exits with status 1 if any ported detector fails.
Every output is aggregate: counts and extremes per detector and dataset.
"""

import argparse
import csv
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path

from ..data.authors_files import AuthorsFileError, Detection, read_detection_folder
from ..detection import PORTED
from ..evaluation.matching import iou
from ..evaluation.tables import DATASETS
from ..run_manifest import RUN_MANIFEST, RunManifestError, data_manifest_hashes, finish_run, refuse, start_run

logger = logging.getLogger(__name__)

# Tolerances fixed from the first port, RetinaNet, before the other ports were judged. Its 23,225 detections all pair,
# with IoU >= 0.9968 and scores within 2.6e-6.
PAIR_IOU = 0.5  # ours: two detections overlapping less are not the same detection
BOX_IOU_TOLERANCE = 0.9  # ours: allows a one-pixel truncation flip on a 20-pixel-wide pedestrian
SCORE_TOLERANCE = 0.01  # ours: float differences between GPUs and kernels, far above those observed
MAX_DISAGREEING_SHARE = 0.005  # ours: detections near the 0.5 cut-off, kept on one side only
RELEASED_RUN = "results_0"  # layer 1: the ten released runs give identical counts


@dataclass
class Comparison:
    """Counts from pairing our detections with the authors', and the worst pair seen."""

    ours: int = 0
    authors: int = 0
    pairs: int = 0
    agreeing_pairs: int = 0
    min_iou: float = 1.0
    max_score_difference: float = 0.0

    @property
    def disagreeing(self) -> int:
        """Detections, on either side, not in an agreeing pair."""
        return self.ours + self.authors - 2 * self.agreeing_pairs

    @property
    def disagreeing_share(self) -> float:
        """Disagreeing detections as a share of all detections; 0 when there are none."""
        total = self.ours + self.authors
        return self.disagreeing / total if total else 0.0

    def add(self, other: "Comparison") -> None:
        """Add another comparison's counts to this one."""
        self.ours += other.ours
        self.authors += other.authors
        self.pairs += other.pairs
        self.agreeing_pairs += other.agreeing_pairs
        self.min_iou = min(self.min_iou, other.min_iou)
        self.max_score_difference = max(self.max_score_difference, other.max_score_difference)


def pair_image(ours: list[Detection], authors: list[Detection]) -> Comparison:
    """Pair one image's detections (module docstring, steps 2-3) and count the result."""
    result = Comparison(ours=len(ours), authors=len(authors))
    unpaired = list(range(len(ours)))
    for theirs in sorted(authors, key=lambda d: -d.score):
        best_index = -1
        best_iou = 0.0
        for index in unpaired:
            overlap = iou(theirs.box, ours[index].box)
            if overlap > best_iou:
                best_index, best_iou = index, overlap
        if best_index < 0 or best_iou < PAIR_IOU:
            continue
        unpaired.remove(best_index)
        difference = abs(theirs.score - ours[best_index].score)
        result.pairs += 1
        result.min_iou = min(result.min_iou, best_iou)
        result.max_score_difference = max(result.max_score_difference, difference)
        if best_iou >= BOX_IOU_TOLERANCE and difference <= SCORE_TOLERANCE:
            result.agreeing_pairs += 1
    return result


def compare_folders(ours: dict[str, list[Detection]], authors: dict[str, list[Detection]]) -> Comparison:
    """Pair every image's detections; an image with no file on one side has no detections there."""
    total = Comparison()
    for image in sorted(set(ours) | set(authors)):
        total.add(pair_image(ours.get(image, []), authors.get(image, [])))
    return total


def csv_line(detector: str, dataset: str, comparison: Comparison) -> dict[str, str]:
    """One line of `layer2_ports.csv`."""
    return {
        "detector": detector,
        "dataset": dataset,
        "ours": str(comparison.ours),
        "authors": str(comparison.authors),
        "pairs": str(comparison.pairs),
        "agreeing_pairs": str(comparison.agreeing_pairs),
        "disagreeing": str(comparison.disagreeing),
        "disagreeing_share": f"{comparison.disagreeing_share:.6f}",
        "min_pair_iou": f"{comparison.min_iou:.6f}" if comparison.pairs else "",
        "max_score_difference": f"{comparison.max_score_difference:.3g}" if comparison.pairs else "",
        "passes": "" if dataset != "all" else str(int(comparison.disagreeing_share <= MAX_DISAGREEING_SHARE)),
    }


def main(argv: list[str]) -> int:
    """Run layer 2 for every ported detector; return 0 only if each passes."""
    parser = argparse.ArgumentParser(prog="python -m dbtw.parity.layer2", description="Parity layer 2.")
    parser.add_argument("--detector", action="append", choices=PORTED, help="repeatable; default: every port")
    parser.add_argument("--labels-root", type=Path, default=None, help="default: $DATA_DIR/labels/labels")
    parser.add_argument("--detections-root", type=Path, default=None, help="default: $DATA_DIR/detections")
    parser.add_argument("--out-dir", type=Path, default=Path("results/parity"))
    parser.add_argument("--run-manifest", type=Path, default=RUN_MANIFEST, help="the run manifest to append to")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    data_dir = Path(os.environ["DATA_DIR"]) if os.environ.get("DATA_DIR") else None
    labels_root: Path | None = args.labels_root or (data_dir / "labels" / "labels" if data_dir else None)
    detections_root: Path | None = args.detections_root or (data_dir / "detections" if data_dir else None)
    if labels_root is None or detections_root is None:
        print("Set DATA_DIR or pass --labels-root and --detections-root", file=sys.stderr)
        return 1
    try:
        run = start_run("make parity", ["python -m dbtw.parity.layer2", *argv], None, args.run_manifest)
    except RunManifestError as e:
        return refuse(e)
    detectors: list[str] = args.detector or list(PORTED)
    status = compare_ports(detectors, labels_root, detections_root, args.out_dir)
    derived = {f"detections/{detector}": detections_root / detector for detector in detectors}
    finish_run(run, status, data_manifest_hashes("make parity"), derived, args.run_manifest)
    return status


def compare_ports(detectors: list[str], labels_root: Path, detections_root: Path, out_dir: Path) -> int:
    """Steps 1-4 of the module docstring; return the exit status."""
    lines: list[dict[str, str]] = []
    failed: list[str] = []
    for detector in detectors:
        overall = Comparison()
        for dataset in DATASETS:
            try:
                ours = read_detection_folder(detections_root / detector / dataset)
                authors = read_detection_folder(labels_root / "RQ1_overall" / "DT" / dataset / detector / RELEASED_RUN)
            except AuthorsFileError as e:
                print(f"Cannot compare {detector} on {dataset}: {e}", file=sys.stderr)
                return 1
            comparison = compare_folders(ours, authors)
            overall.add(comparison)
            lines.append(csv_line(detector, dataset, comparison))
        lines.append(csv_line(detector, "all", overall))
        verdict = "passes" if overall.disagreeing_share <= MAX_DISAGREEING_SHARE else "fails"
        print(
            f"{detector}: {overall.agreeing_pairs} agreeing pairs of {overall.ours} ours and {overall.authors} theirs;"
            f" {overall.disagreeing_share:.4%} disagree; min pair IoU {overall.min_iou:.4f}, max score difference"
            f" {overall.max_score_difference:.3g}; {verdict}"
        )
        if verdict == "fails":
            failed.append(detector)

    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "layer2_ports.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(lines[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(lines)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
