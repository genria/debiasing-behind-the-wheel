"""Compare YOLOX-X with two YOLOX-S checkpoints on the paper's test sets: the `make parity` entry point.

Usage:
    python -m dbtw.yolox_comparison [--model NAME ...] [--baseline-weights PATH] [--finetuned-weights PATH]
                                    [--reuse-detections] [--labels-root PATH] [--images-root PATH]
                                    [--detections-root PATH] [--out-dir PATH] [--run-manifest PATH]

The three models (`MODELS`):

- `yolox_x`: the authors' released YOLOX-X detections, their first run (`results_0`; the ten runs are identical).
  Nothing is run for it.
- `yolox_s_baseline`: YOLOX-S from `--baseline-weights` (default: the COCO checkpoint converted by
  `scripts/convert_yolox.py`, `$DATA_DIR/converted/yolox_s.pt`).
- `yolox_s_finetuned`: YOLOX-S from `--finetuned-weights` (default: the age-debiased nuImages fine-tune,
  `results/yolox_s_agedebias_earlystop/yolox_tuned_best.pth`).

Steps:

1. For each YOLOX-S model, run it on every test image of the four dataset folders, deterministically, and write its
   detections in the authors' format to `$DATA_DIR/detections/<model>/<dataset>/` (`dbtw.detection`): only scores
   above 0.5, as in the authors' files, so the three models are scored on the same footing. `--reuse-detections`
   skips this step for a model whose folders all exist.
2. Match each model's detections with the authors' labels, per dataset and attribute (gender and age on all four
   dataset folders, skin tone on BDD100K), and pool the dataset folders per attribute
   (`dbtw.evaluation.fairness`).
3. Compute the group metrics and the gaps between groups, and write to the output folder:
   - `group_metrics.csv`: per model, dataset, attribute and group (and "all"): pedestrians, TPR with its Wilson 95 %
     interval, FNR, detections, false positives, FPR (false positives per pedestrian), precision with its Wilson
     interval, AUROC and ECE.
   - `fairness_gaps.csv`: per model, dataset and attribute, each fairness metric's privileged and unprivileged value
     and their difference (unprivileged minus privileged), with the two-proportion z-test's p-value for TPR, FNR
     and precision gaps.
   - `roc.csv`: each group's TPR and FPR at score thresholds from 1 down to 0.5, then 0.
   - `reliability.csv`: each group's detections per score bin, with mean score and precision.
   - `height_bins.csv`: each group's pedestrians and detection rate per box-height bin.
   Counts below `MIN_CELL` in the binned tables are written as a range, and their rates left empty (Deviation D7's
   rule).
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
from .evaluation.box_sizes import MIN_CELL, disclosed
from .evaluation.fairness import (
    HEIGHT_BINS,
    Outcomes,
    group_metrics,
    height_bin_counts,
    outcomes,
    pooled,
    roc_points,
    score_bins,
    standardised_rates,
    sufficiency_gap,
)
from .evaluation.metrics import two_proportion_p_value
from .evaluation.tables import ATTRIBUTES, DATASETS, DATASETS_BY_ATTRIBUTE
from .run_manifest import RUN_MANIFEST, RunManifestError, data_manifest_hashes, finish_run, refuse, start_run

logger = logging.getLogger(__name__)

MODELS = ("yolox_x", "yolox_s_baseline", "yolox_s_finetuned")
YOLOX_S_MODELS = ("yolox_s_baseline", "yolox_s_finetuned")
AUTHORS_MODEL = "yolox"  # the authors' folder name for YOLOX-X
AUTHORS_RUN = "results_0"  # layer 1: the ten released runs give identical counts
FINETUNED_WEIGHTS = Path("results/yolox_s_agedebias_earlystop/yolox_tuned_best.pth")
POOLED = "all"  # the dataset name of the rows pooled over the dataset folders
GROUP_NAMES = {"gender": ("male", "female"), "age": ("adult", "child"), "skin": ("light", "dark")}

Key = tuple[str, str, str]  # (model, dataset, attribute)


def detection_folders(model: str, labels_root: Path, detections_root: Path) -> dict[str, Path]:
    """Each dataset's detection folder for a model."""
    if model == "yolox_x":
        dt = labels_root / "RQ1_overall" / "DT"
        return {dataset: dt / dataset / AUTHORS_MODEL / AUTHORS_RUN for dataset in DATASETS}
    return {dataset: detections_root / model / dataset for dataset in DATASETS}


def run_detector(weights: Path, images_root: Path, out_dir: Path) -> None:
    """Step 1 for one YOLOX-S checkpoint.

    Raises:
        OSError, RuntimeError, ValueError: The weights or an image cannot be read, or the weights do not fit.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    detector = load_detector("yolox", weights, device)
    for dataset in DATASETS:
        written = detect_folder(detector, images_root / dataset, out_dir / dataset, integer_coordinates=True)
        logger.info("%s %s: %d detection files", out_dir.name, dataset, written)


def match_all(labels_root: Path, folders: dict[str, dict[str, Path]]) -> dict[Key, Outcomes]:
    """Step 2: outcomes per (model, dataset, attribute), with the pooled rows.

    Raises:
        AuthorsFileError: A label or detection folder is missing or malformed.
    """
    gt = labels_root / "RQ1_overall" / "GT"
    result: dict[Key, Outcomes] = {}
    for dataset in DATASETS:
        labels = {a: read_label_folder(gt / dataset / a) for a in ATTRIBUTES if dataset in DATASETS_BY_ATTRIBUTE[a]}
        for model, by_dataset in folders.items():
            logger.info("Matching %s on %s", model, dataset)
            detections = read_detection_folder(by_dataset[dataset])
            for attribute, attribute_labels in labels.items():
                result[(model, dataset, attribute)] = outcomes(attribute_labels, detections)
    for model in folders:
        for attribute in ATTRIBUTES:
            datasets = DATASETS_BY_ATTRIBUTE[attribute]
            if len(datasets) > 1:
                result[(model, POOLED, attribute)] = pooled([result[(model, d, attribute)] for d in datasets])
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
    """The two-proportion z-test as written, empty when a group is empty."""
    if not all(totals):
        return ""
    value = two_proportion_p_value((float(successes[0]), float(successes[1])), (float(totals[0]), float(totals[1])))
    return "" if math.isnan(value) else f"{value:.6g}"  # significant digits: a p-value can be 1e-97


def ordered(result: dict[Key, Outcomes]) -> list[Key]:
    """The keys in model, dataset (pooled last), attribute order."""
    datasets = (*DATASETS, POOLED)
    return sorted(result, key=lambda k: (MODELS.index(k[0]), datasets.index(k[1]), ATTRIBUTES.index(k[2])))


def group_lines(result: dict[Key, Outcomes]) -> list[dict[str, str]]:
    """`group_metrics.csv`."""
    lines: list[dict[str, str]] = []
    for model, dataset, attribute in ordered(result):
        for group, name in [(0, GROUP_NAMES[attribute][0]), (1, GROUP_NAMES[attribute][1]), (None, "all")]:
            m = group_metrics(result[(model, dataset, attribute)], group)
            tpr_low, tpr_high = interval(m.detected, m.pedestrians)
            precision_low, precision_high = interval(m.correct, m.detections)
            lines.append(
                {
                    "model": model,
                    "dataset": dataset,
                    "attribute": attribute,
                    "group": name,
                    "pedestrians": str(m.pedestrians),
                    "detected": str(m.detected),
                    "tpr": number(m.tpr),
                    "tpr_low": tpr_low,
                    "tpr_high": tpr_high,
                    "fnr": number(m.fnr),
                    "detections": str(m.detections),
                    "false_positives": str(m.false_positives),
                    "fpr": number(m.fpr),
                    "precision": number(m.precision),
                    "precision_low": precision_low,
                    "precision_high": precision_high,
                    "auroc": number(m.auroc),
                    "ece": number(m.ece),
                }
            )
    return lines


def gap_line(key: Key, metric: str, values: tuple[float, float], difference: float, p: str) -> dict[str, str]:
    """One line of `fairness_gaps.csv`."""
    model, dataset, attribute = key
    return {
        "model": model,
        "dataset": dataset,
        "attribute": attribute,
        "metric": metric,
        "privileged": number(values[0]),
        "unprivileged": number(values[1]),
        "difference": number(difference),
        "p_value": p,
    }


def gap_lines(result: dict[Key, Outcomes]) -> list[dict[str, str]]:
    """`fairness_gaps.csv`.

    Differences are unprivileged minus privileged; equalised odds and sufficiency are magnitudes.
    """
    nan2 = (math.nan, math.nan)
    lines: list[dict[str, str]] = []
    for key in ordered(result):
        outcome = result[key]
        privileged, unprivileged = group_metrics(outcome, 0), group_metrics(outcome, 1)
        detected = (privileged.detected, unprivileged.detected)
        pedestrians = (privileged.pedestrians, unprivileged.pedestrians)
        tpr = (privileged.tpr, unprivileged.tpr)
        fpr = (privileged.fpr, unprivileged.fpr)
        rate_p = p_value(detected, pedestrians)
        csp = standardised_rates(outcome.pedestrians)
        lines += [
            gap_line(key, "demographic_parity", tpr, tpr[1] - tpr[0], rate_p),
            gap_line(key, "conditional_statistical_parity", csp, csp[1] - csp[0], ""),
            gap_line(key, "equal_opportunity", tpr, tpr[1] - tpr[0], rate_p),
            gap_line(key, "equalized_odds", nan2, max(abs(tpr[1] - tpr[0]), abs(fpr[1] - fpr[0])), ""),
            gap_line(
                key,
                "predictive_parity",
                (privileged.precision, unprivileged.precision),
                unprivileged.precision - privileged.precision,
                p_value((privileged.correct, unprivileged.correct), (privileged.detections, unprivileged.detections)),
            ),
            gap_line(key, "sufficiency", nan2, sufficiency_gap(outcome.detections), ""),
            gap_line(key, "fnr", (privileged.fnr, unprivileged.fnr), unprivileged.fnr - privileged.fnr, rate_p),
            gap_line(key, "fpr", fpr, fpr[1] - fpr[0], ""),
            gap_line(key, "auroc", (privileged.auroc, unprivileged.auroc), unprivileged.auroc - privileged.auroc, ""),
            gap_line(key, "ece", (privileged.ece, unprivileged.ece), unprivileged.ece - privileged.ece, ""),
        ]
    return lines


def roc_lines(result: dict[Key, Outcomes]) -> list[dict[str, str]]:
    """`roc.csv`."""
    lines: list[dict[str, str]] = []
    for model, dataset, attribute in ordered(result):
        for group in (0, 1):
            for threshold, tpr, fpr in roc_points(result[(model, dataset, attribute)], group):
                lines.append(
                    {
                        "model": model,
                        "dataset": dataset,
                        "attribute": attribute,
                        "group": GROUP_NAMES[attribute][group],
                        "threshold": f"{threshold:.2f}",
                        "tpr": number(tpr),
                        "fpr": number(fpr),
                    }
                )
    return lines


def reliability_lines(result: dict[Key, Outcomes]) -> list[dict[str, str]]:
    """`reliability.csv`: a bin with fewer than `MIN_CELL` detections gets its count as a range and no rates."""
    lines: list[dict[str, str]] = []
    for model, dataset, attribute in ordered(result):
        for group in (0, 1):
            detections = [d for d in result[(model, dataset, attribute)].detections if d.group == group]
            for b in score_bins(detections):
                shown = b.count >= MIN_CELL
                lines.append(
                    {
                        "model": model,
                        "dataset": dataset,
                        "attribute": attribute,
                        "group": GROUP_NAMES[attribute][group],
                        "score_low": f"{b.low:.2f}",
                        "score_high": f"{b.high:.2f}",
                        "detections": disclosed(b.count),
                        "mean_score": number(b.mean_score) if shown else "",
                        "precision": number(b.precision) if shown else "",
                    }
                )
    return lines


def height_lines(result: dict[Key, Outcomes]) -> list[dict[str, str]]:
    """`height_bins.csv`: a bin with fewer than `MIN_CELL` pedestrians gets its count as a range and no rate."""
    lines: list[dict[str, str]] = []
    for model, dataset, attribute in ordered(result):
        for group in (0, 1):
            counts = height_bin_counts(result[(model, dataset, attribute)].pedestrians, group)
            for k, (total, detected) in enumerate(counts):
                shown = total >= MIN_CELL
                lines.append(
                    {
                        "model": model,
                        "dataset": dataset,
                        "attribute": attribute,
                        "group": GROUP_NAMES[attribute][group],
                        "height_low": f"{HEIGHT_BINS[k]:.0f}",
                        "height_high": "" if math.isinf(HEIGHT_BINS[k + 1]) else f"{HEIGHT_BINS[k + 1]:.0f}",
                        "pedestrians": disclosed(total),
                        "tpr": number(detected / total) if shown else "",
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
    write_csv(out_dir / "group_metrics.csv", group_lines(result))
    write_csv(out_dir / "fairness_gaps.csv", gap_lines(result))
    write_csv(out_dir / "roc.csv", roc_lines(result))
    write_csv(out_dir / "reliability.csv", reliability_lines(result))
    write_csv(out_dir / "height_bins.csv", height_lines(result))


def main(argv: list[str]) -> int:
    """Run the YOLOX-S checkpoints, score the three models, and write the tables; return 0 on success."""
    parser = argparse.ArgumentParser(
        prog="python -m dbtw.yolox_comparison", description="Compare YOLOX-X with two YOLOX-S checkpoints."
    )
    parser.add_argument("--model", action="append", choices=MODELS, help="repeatable; default: all three")
    parser.add_argument("--baseline-weights", type=Path, default=None, help="default: $DATA_DIR/converted/yolox_s.pt")
    parser.add_argument("--finetuned-weights", type=Path, default=FINETUNED_WEIGHTS)
    parser.add_argument("--reuse-detections", action="store_true", help="skip inference where detections exist")
    parser.add_argument("--labels-root", type=Path, default=None, help="default: $DATA_DIR/labels/labels")
    parser.add_argument("--images-root", type=Path, default=None, help="default: $DATA_DIR/overall/overall")
    parser.add_argument("--detections-root", type=Path, default=None, help="default: $DATA_DIR/detections")
    parser.add_argument("--out-dir", type=Path, default=Path("results/yolox_comparison"))
    parser.add_argument("--run-manifest", type=Path, default=RUN_MANIFEST, help="the run manifest to append to")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    data_dir = Path(os.environ["DATA_DIR"]) if os.environ.get("DATA_DIR") else None
    labels_root: Path | None = args.labels_root or (data_dir / "labels" / "labels" if data_dir else None)
    images_root: Path | None = args.images_root or (data_dir / "overall" / "overall" if data_dir else None)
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
        result = match_all(labels_root, folders)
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
