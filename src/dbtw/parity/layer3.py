"""Parity layer 3: our detections, scored by our evaluation, against the paper's Tables 7-11 and Figs. 2-4.

Usage:
    python -m dbtw.parity.layer3 [--labels-root PATH] [--detections-root PATH] [--authors-repo PATH]
                                 [--parity-dir PATH] [--run-manifest PATH]

Steps:

1. Score our detections (`make detect`) as `make evaluate` does (`dbtw.evaluate`): Tables 7-10, and Table 11 from
   seeded draws (Deviation D2).
2. Compare every printed MR and EOD of the paper with ours. Where the paper prints a value wrongly (`PAPER_ERRORS` in
   layer 1), ours is compared with the value its evidence predicts. A group's MR may differ from the paper's by at
   most `MAX_PEDESTRIAN_DIFFERENCE` pedestrians of that group, plus half the paper's last printed digit; an EOD by
   the sum of its two groups' allowances. In Table 11 the paper's adult MR and EOD must lie within the range of our
   draws widened by the same allowance; the child MR, which subsampling does not change, is compared directly.
3. Beside the paper's Average row, compare the mean of our detectors that pass layer 2 (when any does) with the mean
   of the paper's values for the same detectors, under the same allowance (`average_layer2_passing`, ours). It shows
   whether the detectors that reproduce the authors' detections also reproduce the paper's averages.
4. Mark each line with whether the same cell passes layer 1 and whether its detector passes layer 2, read from
   their tables in the parity folder, so a failure an earlier layer explains is told apart from one that starts in
   this layer.
5. Figs. 2-4 (`dbtw.parity.figures`): compare each per-dataset MR and EOD of Figs. 2-3 with the one the authors'
   `RQ1-overall.xlsx` counts give, under the same allowance; compare how many children's and undetected
   pedestrians' boxes exceed the bound the paper states for Fig. 4 with the authors' files; and write the paper's
   statements on the significant gaps of Figs. 2-3 beside ours, not judged.
6. Write `layer3_end_to_end.csv` and `layer3_figures.csv` to the parity folder, and print each detector's verdict.

Significance marks, and the paper's counts of significant gaps, are written but not judged: an EOD near the 0.05
cut-off can change its mark within the allowance. Exits with status 1 if any cell or judged figure check fails
(`failed`). Every output is aggregate: rates per group, and box counts written as `box_sizes.disclosed` allows.
"""

import argparse
import csv
import logging
import os
import sys
from pathlib import Path

from ..data.authors_files import AuthorsFileError
from ..data.workbook import WorkbookError
from ..evaluate import our_detections, replication_tables, sensitivity_table
from ..evaluation.box_sizes import group_sizes
from ..evaluation.metrics import SIGNIFICANCE_LEVEL
from ..evaluation.sensitivity import SEED, SensitivityRow
from ..evaluation.tables import DETECTORS, TableRow
from ..run_manifest import RUN_MANIFEST, RunManifestError, data_manifest_hashes, finish_run, refuse, start_run
from .figures import (
    AUTHORS_BOX_SIZES,
    AUTHORS_WORKBOOK,
    compare_small_boxes,
    compare_statements,
    rate_lines,
    read_workbook,
    statement_lines,
)
from .layer1 import PAPER_ERRORS, metric_value, scenario_name, write_csv
from .paper import PaperCell, as_printed_percent, read_paper_tables

logger = logging.getLogger(__name__)

# Fixed from the six detectors that pass layer 2, before ALFNet and PRNet were judged: their largest difference from
# the paper in any MR cell of Tables 7-10 is 3 pedestrians (CSP), and YOLOX, RetinaNet, Faster R-CNN and Cascade
# R-CNN match every cell exactly. The margin above 3 allows a detection near a threshold to change on another GPU.
MAX_PEDESTRIAN_DIFFERENCE = 5  # ours
PRINT_ROUNDING = 0.00005  # half of the paper's last printed digit, 0.01 %, as a fraction
PASSING_AVERAGE = "average_layer2_passing"


def allowance(totals: list[float]) -> float:
    """The largest difference allowed for a value built from groups of these sizes, as a fraction."""
    return sum(MAX_PEDESTRIAN_DIFFERENCE / n for n in totals) + PRINT_ROUNDING


def reference_percent(cell: PaperCell) -> str:
    """The paper's value, or the value the evidence predicts where the paper prints it wrongly."""
    error = PAPER_ERRORS.get((cell.table, cell.attribute, cell.scenario, cell.detector, cell.metric))
    return error[0] if error else cell.percent


def group_totals(row: TableRow, metric: str) -> list[float]:
    """The sizes of the groups a metric is built from."""
    total = row.result.counts.total
    if metric == "mr_privileged":
        return [total[0]]
    if metric == "mr_unprivileged":
        return [total[1]]
    return [total[0], total[1]]


def line(cell: PaperCell, ours: float, ours_text: str, difference: float, allowed: float) -> dict[str, str]:
    """One comparison line, before the layer 1 and layer 2 marks."""
    return {
        "table": cell.table,
        "attribute": cell.attribute,
        "scenario": cell.scenario,
        "detector": cell.detector,
        "metric": cell.metric,
        "paper_percent": cell.percent,
        "reference_percent": reference_percent(cell),
        "ours_percent": ours_text,
        "ours_value": repr(ours),
        "difference_percent": f"{difference * 100:.4f}",
        "allowed_percent": f"{allowed * 100:.4f}",
        "passes": str(int(difference <= allowed)),
    }


def compare_tables(cells: list[PaperCell], rows: list[TableRow]) -> list[dict[str, str]]:
    """Tables 7-10: each printed cell against ours (step 2), with significance marks."""
    ours = {(r.table, r.attribute, r.scenario, r.detector): r for r in rows}
    lines: list[dict[str, str]] = []
    for cell in cells:
        row = ours[(cell.table, cell.attribute, cell.scenario, cell.detector)]
        value = metric_value(row, cell.metric)
        difference = abs(value - float(reference_percent(cell)) / 100)
        lines.append(
            line(cell, value, as_printed_percent(value), difference, allowance(group_totals(row, cell.metric)))
            | {
                "paper_significant": str(int(cell.shaded)),
                "ours_significant": str(int(row.result.p_value < SIGNIFICANCE_LEVEL)),
            }
        )
    return lines


def passing_averages(cells: list[PaperCell], rows: list[TableRow], passing: list[str]) -> list[dict[str, str]]:
    """Tables 7-10: the mean of the layer-2-passing detectors, ours against the paper's (step 3)."""
    ours = {(r.table, r.attribute, r.scenario, r.detector): r for r in rows}
    paper = {(c.table, c.attribute, c.scenario, c.detector, c.metric): c for c in cells}
    lines: list[dict[str, str]] = []
    for cell in cells:
        if cell.detector != "average":
            continue
        key = (cell.table, cell.attribute, cell.scenario)
        ours_mean = sum(metric_value(ours[(*key, d)], cell.metric) for d in passing) / len(passing)
        paper_mean = sum(float(paper[(*key, d, cell.metric)].percent) for d in passing) / len(passing) / 100
        average_cell = PaperCell(*key, PASSING_AVERAGE, cell.metric, f"{paper_mean * 100:.4f}", False)
        # every detector has the same group totals, so any detector's row gives them
        allowed = allowance(group_totals(ours[(*key, passing[0])], cell.metric))
        lines.append(
            line(average_cell, ours_mean, as_printed_percent(ours_mean), abs(ours_mean - paper_mean), allowed)
            | {"paper_significant": "", "ours_significant": ""}
        )
    return lines


def compare_sensitivity(
    cells: list[PaperCell], rows: list[SensitivityRow], table7_rows: list[TableRow]
) -> list[dict[str, str]]:
    """Table 11: the child MR directly; the adult MR and EOD within our range of draws, widened (step 2)."""
    ours = {(r.detector, scenario_name(r.proportion)): r for r in rows}
    totals = {r.detector: r.result.counts.total for r in table7_rows if r.table == "7" and r.attribute == "age"}
    lines: list[dict[str, str]] = []
    for cell in cells:
        row = ours[(cell.detector, cell.scenario)]
        adults, children = totals[cell.detector]
        sampled = round(row.proportion * adults)
        paper = float(cell.percent) / 100
        if cell.metric == "mr_unprivileged":
            low = high = row.child_mr
            allowed = allowance([children])
        elif cell.metric == "mr_privileged":
            low, high = row.adult_mr_min, row.adult_mr_max
            allowed = allowance([sampled])
        else:
            low, high = row.eod_min, row.eod_max
            allowed = allowance([sampled, children])
        difference = max(low - paper, paper - high, 0.0)  # distance from the paper's value to our range
        text = as_printed_percent(low) if low == high else f"{as_printed_percent(low)}..{as_printed_percent(high)}"
        significant = "1" if row.significant_share == 1.0 else "0" if row.significant_share == 0.0 else "mixed"
        lines.append(
            line(cell, low, text, difference, allowed)
            | {"paper_significant": str(int(cell.shaded)), "ours_significant": significant}
        )
    return lines


def read_csv(path: Path) -> list[dict[str, str]]:
    """Every line of a parity table."""
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def layer2_verdicts(parity_dir: Path) -> dict[str, bool]:
    """Whether each detector passes layer 2, from its table in the parity folder.

    Raises:
        OSError: The table is missing: run the layers in order.
        ValueError: A detector has no verdict.
    """
    layer2 = {
        c["detector"]: c["passes"] == "1" for c in read_csv(parity_dir / "layer2_ports.csv") if c["dataset"] == "all"
    }
    missing = [d for d in DETECTORS if d not in layer2]
    if missing:
        raise ValueError(f"layer2_ports.csv has no verdict for {missing}; run layer 2 on every detector")
    return layer2


def mark_earlier_layers(lines: list[dict[str, str]], parity_dir: Path) -> None:
    """Add whether the cell passes layer 1 and whether its detector passes layer 2 (step 4).

    An average passes layer 2 when every detector it averages does.

    Raises:
        OSError: A layer's table is missing: run the layers in order.
    """
    layer1 = {
        (c["table"], c["attribute"], c["scenario"], c["detector"], c["metric"]): c["value_matches"] == "1"
        or bool(c["paper_error"])
        for c in read_csv(parity_dir / "layer1_evaluation.csv")
    }
    layer2 = layer2_verdicts(parity_dir)
    layer2["average"] = all(layer2[d] for d in DETECTORS)
    layer2[PASSING_AVERAGE] = True
    for entry in lines:
        key = (entry["table"], entry["attribute"], entry["scenario"], entry["detector"], entry["metric"])
        entry["layer1_passes"] = "" if entry["detector"] == PASSING_AVERAGE else str(int(layer1[key]))
        entry["layer2_passes"] = str(int(layer2[entry["detector"]]))


def verdicts(lines: list[dict[str, str]]) -> list[str]:
    """One summary line per detector and average, in table order, saying which earlier layer explains each failure."""
    summaries: list[str] = []
    for detector in dict.fromkeys(entry["detector"] for entry in lines):
        mine = [entry for entry in lines if entry["detector"] == detector]
        failing = [entry for entry in mine if entry["passes"] != "1"]
        summary = f"{detector}: {len(mine) - len(failing)}/{len(mine)} cells within the allowance"
        if failing:
            by_layer2 = sum(e["layer2_passes"] == "0" for e in failing)
            by_layer1 = sum(e["layer2_passes"] != "0" and e["layer1_passes"] == "0" for e in failing)
            summary += (
                f"; of the {len(failing)} outside, {by_layer2} on a detector failing layer 2, {by_layer1} on a cell"
                f" failing layer 1, {len(failing) - by_layer2 - by_layer1} on neither"
            )
        summaries.append(summary)
    return summaries


def failed(lines: list[dict[str, str]]) -> list[dict[str, str]]:
    """The judged lines that do not pass; a line with an empty verdict is not judged."""
    return [entry for entry in lines if entry["passes"] and entry["passes"] != "1"]


def figure_lines(
    rows: list[TableRow], labels_root: Path, detections_root: Path, authors_repo: Path
) -> list[dict[str, str]]:
    """Step 5: Figs. 2-4, ours against the authors' workbook and box-size files, and the paper's statements."""
    sizes = group_sizes(labels_root, our_detections(detections_root))
    lines = rate_lines(read_workbook(authors_repo / AUTHORS_WORKBOOK), rows, allowance)
    lines += statement_lines(compare_small_boxes(sizes, authors_repo / AUTHORS_BOX_SIZES), judged=True)
    # Like the tables' significance marks, a count of significant gaps can change within the allowance
    lines += statement_lines(compare_statements(rows), judged=False)
    return lines


def score_and_compare(labels_root: Path, detections_root: Path, authors_repo: Path, parity_dir: Path) -> int:
    """Steps 1-6 of the module docstring; return the exit status."""
    try:
        rows = replication_tables(labels_root, detections_root)
        sensitivity = sensitivity_table(labels_root, detections_root)
        figures = figure_lines(rows, labels_root, detections_root, authors_repo)
    except (AuthorsFileError, WorkbookError, ValueError, OSError) as e:
        print(f"Cannot score our detections: {e}", file=sys.stderr)
        return 1
    cells = read_paper_tables()
    tables = [c for c in cells if c.table != "11"]
    try:
        passing = [
            c["detector"]
            for c in read_csv(parity_dir / "layer2_ports.csv")
            if c["dataset"] == "all" and c["passes"] == "1"
        ]
        lines = compare_tables(tables, rows)
        if passing:
            lines += passing_averages(tables, rows, passing)
        lines += compare_sensitivity([c for c in cells if c.table == "11"], sensitivity, rows)
        mark_earlier_layers(lines, parity_dir)
        layer2 = layer2_verdicts(parity_dir)
        for entry in figures:
            entry["layer2_passes"] = str(int(layer2[entry["detector"]])) if entry["detector"] else ""
    except (OSError, ValueError) as e:
        print(f"Cannot read an earlier layer's table (run the layers in order): {e}", file=sys.stderr)
        return 1
    write_csv(parity_dir / "layer3_end_to_end.csv", lines)
    write_csv(parity_dir / "layer3_figures.csv", figures)
    for summary in verdicts(lines):
        print(summary)
    judged = [entry for entry in figures if entry["passes"]]
    failing = failed(figures)
    print(f"Figs. 2-4: {len(judged) - len(failing)}/{len(judged)} checks within the allowance")
    return 1 if failing or failed(lines) else 0


def main(argv: list[str]) -> int:
    """Run layer 3 and write its table; return 0 only if every cell is within its allowance."""
    parser = argparse.ArgumentParser(prog="python -m dbtw.parity.layer3", description="Parity layer 3.")
    parser.add_argument("--labels-root", type=Path, default=None, help="default: $DATA_DIR/labels/labels")
    parser.add_argument("--detections-root", type=Path, default=None, help="default: $DATA_DIR/detections")
    parser.add_argument("--authors-repo", type=Path, default=None, help="default: $DATA_DIR/authors-repo")
    parser.add_argument("--parity-dir", type=Path, default=Path("results/parity"), help="layers 1-2 in, layer 3 out")
    parser.add_argument("--run-manifest", type=Path, default=RUN_MANIFEST, help="the run manifest to append to")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    data_dir = Path(os.environ["DATA_DIR"]) if os.environ.get("DATA_DIR") else None
    labels_root: Path | None = args.labels_root or (data_dir / "labels" / "labels" if data_dir else None)
    detections_root: Path | None = args.detections_root or (data_dir / "detections" if data_dir else None)
    authors_repo: Path | None = args.authors_repo or (data_dir / "authors-repo" if data_dir else None)
    if labels_root is None or detections_root is None or authors_repo is None:
        print("Set DATA_DIR or pass --labels-root, --detections-root and --authors-repo", file=sys.stderr)
        return 1
    try:
        run = start_run("make parity", ["python -m dbtw.parity.layer3", *argv], SEED, args.run_manifest)
    except RunManifestError as e:
        return refuse(e)
    status = score_and_compare(labels_root, detections_root, authors_repo, args.parity_dir)
    derived = {f"detections/{detector}": detections_root / detector for detector in DETECTORS}
    finish_run(run, status, data_manifest_hashes("make parity"), derived, args.run_manifest)
    return status


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
