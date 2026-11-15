"""Assemble the paper's Tables 7-10 from per-image labels and detections, as the authors' scripts and workbooks do.

One call of the authors' evaluation.py scores one ground-truth folder (a dataset, or one scenario partition) for
every detector, averaging each group's counts over the runs. Their workbooks then build the tables:

- Table 7 pools the four datasets: for each detector and group, the averaged counts of the datasets are summed and
  MR, EOD and the z-test are computed from the sums (e.g. the YOLOX adult total is `H3+H11+H19+H27` in
  `RQ1-overall.xlsx`).
- Tables 8-10 score each scenario partition on its own.
- The "Average" row averages the eight detectors' counts (`AVERAGE()` over the detector rows) and computes MR, EOD
  and the z-test from those averages.
"""

from dataclasses import dataclass
from pathlib import Path

from ..data.authors_files import Detection, LabelledPedestrian, read_detection_folder, read_label_folder
from .matching import GroupCounts, count_groups, mean_counts
from .metrics import GroupResult, group_result

# The authors' detector folder names, in their evaluation.py DT_TYPES order, which is also the paper's row order.
DETECTORS = ("yolox", "retinanet", "faster_rcnn", "cascade_rcnn", "alfnet", "csp", "mgan", "prnet")
AVERAGE = "average"
RUNS = 10  # paper §3.4 "repeated 10 times": the ten stored outputs results_0 ... results_9 per detector

ATTRIBUTES = ("gender", "age", "skin")
# Datasets as the authors' RQ1 folders name them. Skin tone is labelled on BDD100k only.
DATASETS = ("citypersons", "eurocity_day", "eurocity_night", "bdd100k")
DATASETS_BY_ATTRIBUTE = {"gender": DATASETS, "age": DATASETS, "skin": ("bdd100k",)}


@dataclass(frozen=True)
class TableRow:
    """One detector's (or the average's) result for one attribute in one scenario of one table."""

    table: str
    attribute: str
    scenario: str
    detector: str
    result: GroupResult
    run_counts: tuple[GroupCounts, ...]


def run_counts(
    labels: dict[str, list[LabelledPedestrian]], runs: list[dict[str, list[Detection]]]
) -> list[GroupCounts]:
    """Count each run's detected and missed pedestrians per group."""
    return [count_groups(labels, detections) for detections in runs]


def read_runs(run_folders: list[list[Path]]) -> list[dict[str, list[Detection]]]:
    """Read each run's detections, merging the run's folders into one mapping keyed by image name.

    Raises:
        ValueError: An image name appears in two folders of the same run.
    """
    runs: list[dict[str, list[Detection]]] = []
    for folders in run_folders:
        merged: dict[str, list[Detection]] = {}
        for folder in folders:
            detections = read_detection_folder(folder)
            clash = sorted(merged.keys() & detections.keys())
            if clash:
                raise ValueError(f"{len(clash)} image names appear in more than one of {[f.name for f in folders]}")
            merged.update(detections)
        runs.append(merged)
    return runs


def average_row(table: str, attribute: str, scenario: str, rows: list[TableRow]) -> TableRow:
    """The "Average" row: the mean of the detectors' counts, and the metrics computed from it."""
    counts = mean_counts([row.result.counts for row in rows])
    return TableRow(table, attribute, scenario, AVERAGE, group_result(counts), ())


def sum_counts(parts: list[GroupCounts]) -> GroupCounts:
    """Pool counts by summing them, as Table 7 pools the four datasets."""
    return GroupCounts(
        (sum(p.detected[0] for p in parts), sum(p.detected[1] for p in parts)),
        (sum(p.missed[0] for p in parts), sum(p.missed[1] for p in parts)),
    )


def table7(labels_root: Path, detectors: tuple[str, ...] = DETECTORS) -> list[TableRow]:
    """Table 7: each attribute over the datasets that label it, pooled, from the authors' RQ1 folders.

    `labels_root` is the folder holding `RQ1_overall/`.
    """
    gt = labels_root / "RQ1_overall" / "GT"
    dt = labels_root / "RQ1_overall" / "DT"
    per_dataset: dict[tuple[str, str], list[GroupCounts]] = {}  # (attribute, detector) -> one mean per dataset
    runs_kept: dict[tuple[str, str], list[list[GroupCounts]]] = {}  # (attribute, detector) -> runs per dataset
    for dataset in DATASETS:
        attributes = [a for a in ATTRIBUTES if dataset in DATASETS_BY_ATTRIBUTE[a]]
        labels = {a: read_label_folder(gt / dataset / a) for a in attributes}
        for detector in detectors:
            runs = read_runs([[dt / dataset / detector / f"results_{k}"] for k in range(RUNS)])
            for attribute in attributes:
                counts = run_counts(labels[attribute], runs)
                per_dataset.setdefault((attribute, detector), []).append(mean_counts(counts))
                runs_kept.setdefault((attribute, detector), []).append(counts)
    rows: list[TableRow] = []
    for attribute in ATTRIBUTES:
        detector_rows = [
            TableRow(
                "7",
                attribute,
                "all",
                detector,
                group_result(sum_counts(per_dataset[(attribute, detector)])),
                # run k pooled over the datasets, so the spread across runs is the spread of the pooled table
                tuple(sum_counts(list(run)) for run in zip(*runs_kept[(attribute, detector)], strict=True)),
            )
            for detector in detectors
        ]
        rows += [*detector_rows, average_row("7", attribute, "all", detector_rows)]
    return rows


def scenario_table(
    table: str,
    scenarios: dict[str, tuple[Path, list[Path]]],
    detectors: tuple[str, ...] = DETECTORS,
) -> list[TableRow]:
    """Tables 8-10: each attribute within each scenario partition.

    `scenarios` maps a scenario name to its ground-truth folder (holding one folder per attribute) and the folders
    whose `<detector>/results_<k>` subfolders hold its detections. More than one detection folder is merged by
    image name.
    """
    rows: list[TableRow] = []
    for scenario, (gt_folder, dt_folders) in scenarios.items():
        attributes = [a for a in ATTRIBUTES if (gt_folder / a).is_dir()]
        labels = {a: read_label_folder(gt_folder / a) for a in attributes}
        by_attribute: dict[str, list[TableRow]] = {a: [] for a in attributes}
        for detector in detectors:
            runs = read_runs([[folder / detector / f"results_{k}" for folder in dt_folders] for k in range(RUNS)])
            for attribute in attributes:
                counts = run_counts(labels[attribute], runs)
                by_attribute[attribute].append(
                    TableRow(table, attribute, scenario, detector, group_result(mean_counts(counts)), tuple(counts))
                )
        for attribute in attributes:
            rows += [*by_attribute[attribute], average_row(table, attribute, scenario, by_attribute[attribute])]
    return rows


def released_scenarios(labels_root: Path) -> dict[str, dict[str, tuple[Path, list[Path]]]]:
    """The scenario partitions of Tables 8-10 in the authors' `RQ2_partitioned/` folders.

    The weather partition has ground truth but no detection folder in the authors' archive, so its detections are
    looked up by image name in the four RQ1 dataset folders (Deviation D4).
    """
    rq2 = labels_root / "RQ2_partitioned"
    brightness = rq2 / "brightness" / "day_night"
    contrast = rq2 / "contrast" / "3_contrast_levels"
    weather = rq2 / "weather"
    rq1_dt = [labels_root / "RQ1_overall" / "DT" / dataset for dataset in DATASETS]
    return {
        "8": {s: (brightness / "GT" / s, [brightness / "DT" / s]) for s in ("day", "night")},
        "9": {s: (contrast / "GT" / s, [contrast / "DT" / s]) for s in ("level3", "level2", "level1")},
        # Deviation D4: weather detections taken from the RQ1 folders by image name
        "10": {s: (weather / "GT" / s, rq1_dt) for s in ("non-rainy", "rainy")},
    }
