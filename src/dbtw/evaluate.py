"""Score our detections with the paper's protocol and write the metric tables: the `make evaluate` entry point.

Usage:
    python -m dbtw.evaluate [--labels-root PATH] [--detections-root PATH] [--out-dir PATH] [--run-manifest PATH]

Steps:

1. Read our detections (`make detect`): one run per detector, `$DATA_DIR/detections/<detector>/<dataset>/`. Our
   inference is deterministic, so one run stands for the authors' ten identical ones.
2. Assemble Tables 7-10 from the authors' labels and scenario partitions as their workbooks do, and the
   per-dataset rows of Figs. 2-3 (`dbtw.evaluation.tables`). A scenario partition finds each image's detections by
   name in the four dataset folders.
3. Draw Table 11 from one recorded seed (`dbtw.evaluation.sensitivity`, Deviation D2).
4. Add the additional statistics, ours (`dbtw.evaluation.additional`): for every row of Tables 7-10, Wilson 95 %
   intervals for each group's MR, Newcombe's interval for the EOD, and Holm-corrected p-values with one family per
   table; and Tables 7-10 again with one-to-one matching.
5. Count the box widths and heights of Fig. 4 in cells of at least `MIN_CELL` boxes (`dbtw.evaluation.box_sizes`,
   Deviation D7): adults, children, and the pedestrians every detector detects or every detector misses.
6. Write `table7.csv` ... `table11.csv`, `one_to_one.csv` (Tables 7-10), `figure2.csv`, `figure3.csv` and
   `figure4.csv` to the output folder.

Rates are written in percent, rounded as the paper prints them (two decimals, halves away from zero), and only when
written. Every output is aggregate: counts, rates, intervals and p-values per group, and boxes per cell of D7.
No per-pedestrian outcome is written.
"""

import argparse
import csv
import logging
import math
import os
import sys
from pathlib import Path

from .data.authors_files import AuthorsFileError
from .evaluation.additional import holm, newcombe_interval, wilson_interval
from .evaluation.box_sizes import group_sizes, size_lines
from .evaluation.matching import count_groups, count_groups_one_to_one
from .evaluation.metrics import SIGNIFICANCE_LEVEL
from .evaluation.sensitivity import SEED, SensitivityRow, table11
from .evaluation.tables import (
    DATASETS,
    DETECTORS,
    FIGURES,
    Counter,
    DetectionSource,
    TableRow,
    read_runs,
    rq1_tables,
    scenario_ground_truth,
    scenario_table,
)
from .parity.paper import as_printed_percent
from .run_manifest import RUN_MANIFEST, RunManifestError, data_manifest_hashes, finish_run, refuse, start_run

logger = logging.getLogger(__name__)

TABLES = ("7", "8", "9", "10")  # the tables built from per-group counts; Table 11 is drawn


def our_detections(detections_root: Path) -> DetectionSource:
    """Our one run of a detector on one dataset."""
    return lambda dataset, detector: read_runs([[detections_root / detector / dataset]])


def our_scenario_detections(detections_root: Path) -> DetectionSource:
    """Our one run of a detector on a scenario partition: every dataset folder, found by image name."""
    return lambda scenario, detector: read_runs([[detections_root / detector / dataset for dataset in DATASETS]])


def replication_tables(labels_root: Path, detections_root: Path, count: Counter = count_groups) -> list[TableRow]:
    """Tables 7-10 and the rows of Figs. 2-3 from our detections, in table order."""
    logger.info("Table 7 and Figs. 2-3")
    rows = rq1_tables(labels_root, our_detections(detections_root), count=count)
    for table, ground_truth in scenario_ground_truth(labels_root).items():
        logger.info("Table %s", table)
        rows += scenario_table(table, ground_truth, our_scenario_detections(detections_root), count=count)
    return rows


def sensitivity_table(labels_root: Path, detections_root: Path) -> list[SensitivityRow]:
    """Table 11 from our detections."""
    logger.info("Table 11")
    return table11(labels_root, our_detections(detections_root))


def percent(fraction: float) -> str:
    """A rate as written in the tables: percent, rounded as the paper prints it."""
    return as_printed_percent(fraction)


def count_text(count: float) -> str:
    """A count as written: an integer without decimals; an Average row's mean of eight counts exactly (k / 8)."""
    return f"{count:.3f}".rstrip("0").rstrip(".")


def p_text(p: float) -> str:
    """A p-value with four significant digits; empty when there is no test."""
    return "" if math.isnan(p) else f"{p:.4g}"


def table_lines(rows: list[TableRow]) -> list[dict[str, str]]:
    """One CSV line per row, with the additional statistics; Holm's family is each table."""
    adjusted: dict[int, float] = {}
    for table in dict.fromkeys(row.table for row in rows):
        members = [i for i, row in enumerate(rows) if row.table == table]
        adjusted |= dict(zip(members, holm([rows[i].result.p_value for i in members]), strict=True))
    lines: list[dict[str, str]] = []
    for i, row in enumerate(rows):
        result = row.result
        detected, total = result.counts.detected, result.counts.total
        rate_intervals = [wilson_interval(detected[g], total[g]) for g in (0, 1)]
        eod_low, eod_high = newcombe_interval(detected, total)
        lines.append(
            {
                "table": row.table,
                "attribute": row.attribute,
                "scenario": row.scenario,
                "detector": row.detector,
                "detected_privileged": count_text(detected[0]),
                "total_privileged": count_text(total[0]),
                "detected_unprivileged": count_text(detected[1]),
                "total_unprivileged": count_text(total[1]),
                "mr_privileged": percent(result.miss_rate[0]),
                "mr_unprivileged": percent(result.miss_rate[1]),
                "eod": percent(result.eod),
                "p_value": p_text(result.p_value),
                "significant": str(int(result.p_value < SIGNIFICANCE_LEVEL)),
                # MR = 1 - detection rate, so its interval is the detection rate's, reflected
                "mr_privileged_ci_low": percent(1 - rate_intervals[0][1]),
                "mr_privileged_ci_high": percent(1 - rate_intervals[0][0]),
                "mr_unprivileged_ci_low": percent(1 - rate_intervals[1][1]),
                "mr_unprivileged_ci_high": percent(1 - rate_intervals[1][0]),
                "eod_ci_low": percent(eod_low),
                "eod_ci_high": percent(eod_high),
                "p_holm": p_text(adjusted[i]),
                "significant_holm": str(int(adjusted[i] < SIGNIFICANCE_LEVEL)),
            }
        )
    return lines


def sensitivity_lines(rows: list[SensitivityRow]) -> list[dict[str, str]]:
    """One CSV line per detector and adult proportion of Table 11."""
    return [
        {
            "detector": row.detector,
            "adult_percent": str(round(row.proportion * 100)),
            "mr_child": percent(row.child_mr),
            "mr_adult_min": percent(row.adult_mr_min),
            "mr_adult_max": percent(row.adult_mr_max),
            "eod_min": percent(row.eod_min),
            "eod_max": percent(row.eod_max),
            "significant_share": f"{row.significant_share:.3f}",
        }
        for row in rows
    ]


def write_csv(path: Path, lines: list[dict[str, str]]) -> None:
    """Write dictionaries with one shared header."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(lines[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(lines)


def evaluate(labels_root: Path, detections_root: Path, out_dir: Path) -> int:
    """Steps 1-6 of the module docstring; return the exit status."""
    try:
        rows = replication_tables(labels_root, detections_root)
        sensitivity = sensitivity_table(labels_root, detections_root)
        logger.info("Tables 7-10 with one-to-one matching")
        one_to_one = replication_tables(labels_root, detections_root, count_groups_one_to_one)
        logger.info("Fig. 4")
        sizes = group_sizes(labels_root, our_detections(detections_root))
    except (AuthorsFileError, ValueError, OSError) as e:
        print(f"Cannot score our detections: {e}", file=sys.stderr)
        return 1
    for table in TABLES:
        write_csv(out_dir / f"table{table}.csv", table_lines([row for row in rows if row.table == table]))
    write_csv(out_dir / "table11.csv", sensitivity_lines(sensitivity))
    write_csv(out_dir / "one_to_one.csv", table_lines([row for row in one_to_one if row.table in TABLES]))
    for figure in FIGURES.values():
        write_csv(out_dir / f"figure{figure[-1]}.csv", table_lines([row for row in rows if row.table == figure]))
    write_csv(out_dir / "figure4.csv", size_lines(sizes))
    for row in rows:
        if row.table == "7" and row.detector == "average":
            privileged, unprivileged = (percent(rate) for rate in row.result.miss_rate)
            print(
                f"Table 7 {row.attribute}: average MR {privileged} % (privileged) and {unprivileged} % (unprivileged),"
                f" EOD {percent(row.result.eod)} %"
            )
    print(f"Tables written to {out_dir}")
    return 0


def main(argv: list[str]) -> int:
    """Score our detections and write the tables; return 0 on success."""
    parser = argparse.ArgumentParser(prog="python -m dbtw.evaluate", description="Score our detections.")
    parser.add_argument("--labels-root", type=Path, default=None, help="default: $DATA_DIR/labels/labels")
    parser.add_argument("--detections-root", type=Path, default=None, help="default: $DATA_DIR/detections")
    parser.add_argument("--out-dir", type=Path, default=Path("results/tables"))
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
        run = start_run("make evaluate", ["python -m dbtw.evaluate", *argv], SEED, args.run_manifest)
    except RunManifestError as e:
        return refuse(e)
    status = evaluate(labels_root, detections_root, args.out_dir)
    derived = {f"detections/{detector}": detections_root / detector for detector in DETECTORS}
    finish_run(run, status, data_manifest_hashes("make evaluate"), derived, args.run_manifest)
    return status


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
