"""Compare the miss rate of YOLOX-X and two YOLOX-S checkpoints between day and night: the `make parity` entry point.

Usage:
    python -m dbtw.yolox_comparison [--model NAME ...] [--baseline-weights PATH] [--finetuned-weights PATH]
                                    [--reuse-detections] [--gt-attribute {age,gender,skin}]
                                    [--labels-root PATH] [--images-root PATH] [--detections-root PATH]
                                    [--out-dir PATH] [--run-manifest PATH]

Expected layout (the `brightness.zip` structure):

    <labels-root>/                  default $DATA_DIR/brightness/day_night
        GT/<day|night>/<age|gender|skin>/<image>.txt     labels: "class x1 y1 x2 y2"
        DT/<day|night>/<model>/results_<n>/<image>.txt   the authors' detections: "score x1 y1 x2 y2"
    <images-root>/<day|night>/      default $DATA_DIR/brightness/images; only needed to run a YOLOX-S model
    <detections-root>/<model>/<day|night>/               default $DATA_DIR/detections; written for the YOLOX-S models

The three models (`MODELS`):

- `yolox_x`: the authors' released YOLOX-X detections, their first run (`results_0`; the ten runs are identical).
  Nothing is run for it.
- `yolox_s_baseline`: YOLOX-S from `--baseline-weights` (default: the COCO checkpoint converted by
  `scripts/convert_yolox.py`, `$DATA_DIR/converted/yolox_s.pt`).
- `yolox_s_finetuned`: YOLOX-S from `--finetuned-weights` (default: the age-debiased nuImages fine-tune,
  `results/yolox_s_agedebias_earlystop/yolox_tuned_best.pth`).

Steps:

1. For each YOLOX-S model, run it on every test image of the `day` and `night` folders, deterministically, and write
   its detections in the authors' format to `<detections-root>/<model>/<condition>/` (`dbtw.detection`): only scores
   above 0.5, as in the authors' files, so the three models are scored on the same footing. `--reuse-detections`
   skips this step for a model whose folders all exist.
2. Match each model's detections with the labels of each condition (`dbtw.evaluation.fairness`). The comparison is
   day against night only: every pedestrian of a condition is counted, whatever their age, gender or skin tone.
   Which label set supplies the pedestrians is chosen with `--gt-attribute` (default `age`, the largest set; the
   three sets are not subsets of each other, so the pedestrian counts differ between them).
3. Write to the output folder:
   - `miss_rate.csv`: per model and condition: pedestrians, detected, missed, miss rate (FNR) with its Wilson 95 %
     interval.
   - `miss_rate_gap.csv`: per model, the day and night miss rates, their difference (night minus day) and the
     two-proportion z-test's p-value.
4. Append the run to the run manifest, with the hashes of the checkpoints and detection folders.

Every output is aggregate; no per-pedestrian outcome is written.
"""

import argparse
import csv
import logging
import math
import os
import sys
from pathlib import Path

import torch

from .data.authors_files import AuthorsFileError, read_detection_folder, read_label_folder
from .detection import SEED, detect_folder, load_detector, make_deterministic
from .evaluation.additional import wilson_interval
from .evaluation.fairness import Outcomes, group_metrics, outcomes
from .evaluation.metrics import two_proportion_p_value
from .run_manifest import RUN_MANIFEST, RunManifestError, data_manifest_hashes, finish_run, refuse, start_run

logger = logging.getLogger(__name__)

MODELS = ("yolox_x", "yolox_s_baseline", "yolox_s_finetuned")
YOLOX_S_MODELS = ("yolox_s_baseline", "yolox_s_finetuned")
CONDITIONS = ("day", "night")  # the two folders under GT/ and DT/
GT_ATTRIBUTES = ("age", "gender", "skin")  # the label sets under GT/<condition>/
DEFAULT_GT_ATTRIBUTE = "age"
AUTHORS_MODEL = "yolox"  # the authors' folder name for YOLOX-X
AUTHORS_RUN = "results_0"  # layer 1: the ten released runs give identical counts
FINETUNED_WEIGHTS = Path("results/yolox_s_agedebias_earlystop/yolox_tuned_best.pth")

Key = tuple[str, str]  # (model, condition)


def detection_folders(model: str, labels_root: Path, detections_root: Path) -> dict[str, Path]:
    """Each condition's detection folder for a model."""
    if model == "yolox_x":
        dt = labels_root / "DT"
        return {condition: dt / condition / AUTHORS_MODEL / AUTHORS_RUN for condition in CONDITIONS}
    return {condition: detections_root / model / condition for condition in CONDITIONS}


def run_detector(weights: Path, images_root: Path, out_dir: Path) -> None:
    """Step 1 for one YOLOX-S checkpoint.

    Raises:
        OSError, RuntimeError, ValueError: The weights or an image cannot be read, or the weights do not fit.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    detector = load_detector("yolox", weights, device)
    for condition in CONDITIONS:
        written = detect_folder(detector, images_root / condition, out_dir / condition, integer_coordinates=True)
        logger.info("%s %s: %d detection files", out_dir.name, condition, written)


def check_not_empty(model: str, condition: str, folder: Path) -> None:
    """Refuse an empty detection folder: it would score every pedestrian as missed.

    Raises:
        ValueError: The folder has no detection files.
    """
    if not any(p.suffix == ".txt" for p in folder.glob("*.txt")):
        raise ValueError(f"{model}: the {condition} detection folder {folder} has no detection files")


def match_all(labels_root: Path, folders: dict[str, dict[str, Path]], gt_attribute: str) -> dict[Key, Outcomes]:
    """Step 2: outcomes per (model, condition), over every pedestrian of the condition.

    Raises:
        AuthorsFileError: A label or detection folder is missing or malformed.
        ValueError: A detection folder is empty.
    """
    gt = labels_root / "GT"
    result: dict[Key, Outcomes] = {}
    for condition in CONDITIONS:
        labels = read_label_folder(gt / condition / gt_attribute)
        for model, by_condition in folders.items():
            logger.info("Matching %s on %s", model, condition)
            check_not_empty(model, condition, by_condition[condition])
            detections = read_detection_folder(by_condition[condition])
            result[(model, condition)] = outcomes(labels, detections)
    return result


def number(value: float) -> str:
    """A value as written: six decimals, empty when undefined."""
    return "" if math.isnan(value) else f"{value:.6f}"


def interval(successes: int, total: int) -> tuple[str, str]:
    """The Wilson interval as written, empty when the total is 0."""
    if not total:
        return "", ""
    low, high = wilson_interval(successes, total)
    return number(low), number(high)


def p_value(successes: tuple[int, int], totals: tuple[int, int]) -> str:
    """The two-proportion z-test as written, empty when a condition is empty."""
    if not all(totals):
        return ""
    value = two_proportion_p_value((float(successes[0]), float(successes[1])), (float(totals[0]), float(totals[1])))
    return "" if math.isnan(value) else f"{value:.6g}"  # significant digits: a p-value can be 1e-97


def miss_counts(outcome: Outcomes) -> tuple[int, int]:
    """(pedestrians, missed) over all pedestrians of one condition (group `None` is everyone)."""
    m = group_metrics(outcome, None)
    return m.pedestrians, m.pedestrians - m.detected


def ordered(result: dict[Key, Outcomes]) -> list[Key]:
    """The keys in model, condition order."""
    return sorted(result, key=lambda k: (MODELS.index(k[0]), CONDITIONS.index(k[1])))


def miss_rate_lines(result: dict[Key, Outcomes]) -> list[dict[str, str]]:
    """`miss_rate.csv`."""
    lines: list[dict[str, str]] = []
    for model, condition in ordered(result):
        pedestrians, missed = miss_counts(result[(model, condition)])
        fnr = missed / pedestrians if pedestrians else math.nan
        low, high = interval(missed, pedestrians)
        lines.append(
            {
                "model": model,
                "condition": condition,
                "pedestrians": str(pedestrians),
                "detected": str(pedestrians - missed),
                "missed": str(missed),
                "miss_rate": number(fnr),
                "miss_rate_low": low,
                "miss_rate_high": high,
            }
        )
    return lines


def miss_rate_gap_lines(result: dict[Key, Outcomes]) -> list[dict[str, str]]:
    """`miss_rate_gap.csv`: per model, night minus day."""
    lines: list[dict[str, str]] = []
    for model in (m for m in MODELS if (m, CONDITIONS[0]) in result):
        (n_day, miss_day), (n_night, miss_night) = (miss_counts(result[(model, c)]) for c in CONDITIONS)
        day = miss_day / n_day if n_day else math.nan
        night = miss_night / n_night if n_night else math.nan
        lines.append(
            {
                "model": model,
                "day_miss_rate": number(day),
                "night_miss_rate": number(night),
                "difference": number(night - day),
                "p_value": p_value((miss_day, miss_night), (n_day, n_night)),
            }
        )
    return lines


def write_csv(path: Path, lines: list[dict[str, str]]) -> None:
    """Write dictionaries with one shared header."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(lines[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(lines)


def write_tables(result: dict[Key, Outcomes], out_dir: Path) -> None:
    """Step 3."""
    write_csv(out_dir / "miss_rate.csv", miss_rate_lines(result))
    write_csv(out_dir / "miss_rate_gap.csv", miss_rate_gap_lines(result))


def main(argv: list[str]) -> int:
    """Run the YOLOX-S checkpoints, score the three models, and write the tables; return 0 on success."""
    parser = argparse.ArgumentParser(
        prog="python -m dbtw.yolox_comparison",
        description="Compare the day and night miss rate of YOLOX-X and two YOLOX-S checkpoints.",
    )
    parser.add_argument("--model", action="append", choices=MODELS, help="repeatable; default: all three")
    parser.add_argument("--baseline-weights", type=Path, default=None, help="default: $DATA_DIR/converted/yolox_s.pt")
    parser.add_argument("--finetuned-weights", type=Path, default=FINETUNED_WEIGHTS)
    parser.add_argument("--reuse-detections", action="store_true", help="skip inference where detections exist")
    parser.add_argument(
        "--gt-attribute",
        choices=GT_ATTRIBUTES,
        default=DEFAULT_GT_ATTRIBUTE,
        help="which GT/<condition>/<attribute> label set supplies the pedestrians (default: age)",
    )
    parser.add_argument("--labels-root", type=Path, default=None, help="holds GT/ and DT/; default: $DATA_DIR/brightness/day_night")
    parser.add_argument("--images-root", type=Path, default=None, help="holds day/ and night/; default: $DATA_DIR/brightness/images")
    parser.add_argument("--detections-root", type=Path, default=None, help="default: $DATA_DIR/detections")
    parser.add_argument("--out-dir", type=Path, default=Path("results/yolox_comparison"))
    parser.add_argument("--run-manifest", type=Path, default=RUN_MANIFEST, help="the run manifest to append to")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    data_dir = Path(os.environ["DATA_DIR"]) if os.environ.get("DATA_DIR") else None
    labels_root: Path | None = args.labels_root or (data_dir / "brightness" / "day_night" if data_dir else None)
    images_root: Path | None = args.images_root or (data_dir / "brightness" / "images" if data_dir else None)
    detections_root: Path | None = args.detections_root or (data_dir / "detections" if data_dir else None)
    baseline: Path | None = args.baseline_weights or (data_dir / "converted" / "yolox_s.pt" if data_dir else None)
    if labels_root is None or images_root is None or detections_root is None or baseline is None:
        print(
            "Set DATA_DIR or pass --labels-root, --images-root, --detections-root and --baseline-weights",
            file=sys.stderr,
        )
        return 1
    weights = {"yolox_s_baseline": baseline, "yolox_s_finetuned": Path(args.finetuned_weights)}
    models: list[str] = [m for m in MODELS if m in (args.model or MODELS)]
    try:
        run = start_run("make parity", ["python -m dbtw.yolox_comparison", *argv], SEED, args.run_manifest)
    except RunManifestError as e:
        return refuse(e)

    make_deterministic(SEED)
    folders = {model: detection_folders(model, labels_root, detections_root) for model in models}
    status = 0
    try:
        for model in models:
            if model not in YOLOX_S_MODELS:
                continue
            if args.reuse_detections and all(folder.is_dir() for folder in folders[model].values()):
                logger.info("%s: reusing the detections in %s", model, detections_root / model)
                continue
            run_detector(weights[model], images_root, detections_root / model)
        result = match_all(labels_root, folders, args.gt_attribute)
        write_tables(result, args.out_dir)
        print(f"Tables written to {args.out_dir}")
    except (AuthorsFileError, OSError, RuntimeError, ValueError) as e:
        print(f"YOLOX comparison failed: {e}", file=sys.stderr)
        status = 1
    derived = {f"weights/{m}": weights[m] for m in models if m in YOLOX_S_MODELS}
    derived |= {f"detections/{m}": detections_root / m for m in models if m in YOLOX_S_MODELS}
    finish_run(run, status, data_manifest_hashes("make parity"), derived, args.run_manifest)
    return status


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
