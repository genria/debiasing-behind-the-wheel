"""Parity layer 1: our protocol code on the authors' released detections, against the paper's Tables 7-11, Figs. 2-4.

Usage:
    python -m dbtw.parity.layer1 [--labels-root PATH] [--images-root PATH] [--authors-repo PATH] [--out-dir PATH]
                                 [--run-manifest PATH]

Steps:

1. Score the authors' released detections (ten runs per detector) with our matching and metrics, and assemble
   Tables 7-10 as the authors' workbooks do (`dbtw.evaluation.tables`), and Table 11 from seeded draws
   (`dbtw.evaluation.sensitivity`).
2. Compare every printed cell of the paper with ours, rounded as the paper prints it, and the paper's shading with
   our z-test at the significance level. In Table 11 the adult MRs and EODs are compared with the range of our
   draws (Deviation D2).
3. Compare Figs. 2-4, which the paper draws without printing values (`dbtw.parity.figures`): the counts of Figs.
   2-3 with the authors' `RQ1-overall.xlsx`, the box sizes of Fig. 4 with the authors' `fig3/` files cell by cell, and
   the paper's statements on the figures with ours.
4. Write `layer1_evaluation.csv` (one line per cell), `layer1_runs.csv` (whether the ten released runs give the same
   counts) and `layer1_figures.csv` (one line per figure check) to the output folder, and print a summary per table.

Exits with status 1 if any cell or figure check differs, apart from the cells listed in `PAPER_ERRORS` with their
evidence, where ours must equal the value the evidence predicts. Every output is aggregate: counts, rates and p-values
per group, and boxes per cell of D7, written as `box_sizes.disclosed` allows.
"""

import argparse
import csv
import logging
import os
import sys
from decimal import Decimal
from pathlib import Path

from ..data.authors_files import AuthorsFileError
from ..data.workbook import WorkbookError
from ..evaluation.box_sizes import group_sizes
from ..evaluation.contrast import CONTRAST_LEVELS, as_written, contrast_levels, level_edges, rms_contrast
from ..evaluation.metrics import SIGNIFICANCE_LEVEL
from ..evaluation.sensitivity import SEED, SensitivityRow, table11
from ..evaluation.tables import (
    ATTRIBUTES,
    DATASETS,
    TableRow,
    released_detections,
    released_scenario_detections,
    rq1_tables,
    scenario_ground_truth,
    scenario_table,
)
from ..run_manifest import RUN_MANIFEST, RunManifestError, data_manifest_hashes, finish_run, refuse, start_run
from .figures import (
    AUTHORS_BOX_SIZES,
    AUTHORS_WORKBOOK,
    compare_box_sizes,
    compare_counts,
    compare_small_boxes,
    compare_statements,
    read_workbook,
)
from .paper import PaperCell, as_printed_percent, read_paper_tables

logger = logging.getLogger(__name__)

LAYER1_TABLES = ("7", "8", "9", "10", "11")

# Printed cells that are wrong in the paper: the value the evidence predicts for ours, and the evidence. A listed
# cell passes only when ours equals that predicted value; it is reported as a paper error, never as a match.
_TABLE8_EVIDENCE = (
    "The authors' RQ2-partitioned.xlsx, sheet Day-Night-skin, types the Average row's light-skin total as 2319"
    " (cell E11) while every detector row has 2313; 1 - AVERAGE(F3:F10)/2319 = 27.31 %, /2313 = 27.12 %, which"
    " is also the mean of the paper's own eight detector MRs"
)
PAPER_ERRORS: dict[tuple[str, str, str, str, str], tuple[str, str]] = {
    ("8", "skin", "day", "average", "mr_privileged"): ("27.12", _TABLE8_EVIDENCE),
    ("8", "skin", "day", "average", "eod"): ("-0.04", _TABLE8_EVIDENCE),
}


def metric_value(row: TableRow, metric: str) -> float:
    """One metric of a row, as a fraction."""
    if metric == "mr_privileged":
        return row.result.miss_rate[0]
    if metric == "mr_unprivileged":
        return row.result.miss_rate[1]
    return row.result.eod


def compare(cells: list[PaperCell], rows: list[TableRow]) -> list[dict[str, str]]:
    """One comparison line per printed cell. A cell with no row of ours is reported as missing."""
    ours = {(r.table, r.attribute, r.scenario, r.detector): r for r in rows}
    lines: list[dict[str, str]] = []
    for cell in cells:
        row = ours.get((cell.table, cell.attribute, cell.scenario, cell.detector))
        line = {
            "table": cell.table,
            "attribute": cell.attribute,
            "scenario": cell.scenario,
            "detector": cell.detector,
            "metric": cell.metric,
            "paper_percent": cell.percent,
            "paper_significant": str(int(cell.shaded)),
            "paper_error": PAPER_ERRORS.get(
                (cell.table, cell.attribute, cell.scenario, cell.detector, cell.metric), ("", "")
            )[1],
        }
        if row is None:
            lines.append(
                line
                | {
                    "ours_percent": "",
                    "ours_value": "",
                    "p_value": "",
                    "ours_significant": "",
                    "value_matches": "0",
                    "significance_matches": "0",
                }
            )
            continue
        value = metric_value(row, cell.metric)
        significant = row.result.p_value < SIGNIFICANCE_LEVEL
        printed = as_printed_percent(value)
        lines.append(
            line
            | {
                "ours_percent": printed,
                "ours_value": repr(value),
                "p_value": repr(row.result.p_value),
                "ours_significant": str(int(significant)),
                "value_matches": str(int(printed == cell.percent)),
                "significance_matches": str(int(significant == cell.shaded)),
            }
        )
    return lines


def failures(lines: list[dict[str, str]]) -> list[str]:
    """Every comparison line that fails, by name.

    A line fails when its value or its significance mark differs from the paper's, unless the cell is a listed
    paper error. A listed paper error fails unless ours equals the value its evidence predicts.
    """
    problems: list[str] = []
    for line in lines:
        key = (line["table"], line["attribute"], line["scenario"], line["detector"], line["metric"])
        name = "/".join(key)
        if key in PAPER_ERRORS:
            if line["ours_percent"] != PAPER_ERRORS[key][0]:
                problems.append(
                    f"{name}: ours is {line['ours_percent']}, the paper-error evidence predicts {PAPER_ERRORS[key][0]}"
                )
        elif line["value_matches"] != "1":
            problems.append(f"{name}: paper {line['paper_percent']}, ours {line['ours_percent']}")
        if line["significance_matches"] != "1":
            problems.append(f"{name}: significance differs")
    return problems


def scenario_name(proportion: float) -> str:
    """The paper-table scenario name of an adult proportion, e.g. 0.8 -> "adult80"."""
    return f"adult{round(proportion * 100)}"


def within(printed: str, low: float, high: float) -> bool:
    """Whether a printed percent lies in the printed range of [low, high] (fractions)."""
    return Decimal(as_printed_percent(low)) <= Decimal(printed) <= Decimal(as_printed_percent(high))


def compare_sensitivity(cells: list[PaperCell], rows: list[SensitivityRow]) -> list[dict[str, str]]:
    """Table 11 (Deviation D2): child MRs exactly; adult MRs and EODs within the range of our draws.

    A shaded cell must be significant in every draw, an unshaded one in none.
    """
    ours = {(r.detector, scenario_name(r.proportion)): r for r in rows}
    lines: list[dict[str, str]] = []
    for cell in cells:
        row = ours.get((cell.detector, cell.scenario))
        line = {
            "table": cell.table,
            "attribute": cell.attribute,
            "scenario": cell.scenario,
            "detector": cell.detector,
            "metric": cell.metric,
            "paper_percent": cell.percent,
            "paper_significant": str(int(cell.shaded)),
            "paper_error": "",
        }
        if row is None:
            lines.append(
                line
                | {
                    "ours_percent": "",
                    "ours_value": "",
                    "p_value": "",
                    "ours_significant": "",
                    "value_matches": "0",
                    "significance_matches": "0",
                }
            )
            continue
        if cell.metric == "mr_unprivileged":
            printed = as_printed_percent(row.child_mr)
            value, matches = repr(row.child_mr), printed == cell.percent
        elif cell.metric == "mr_privileged":
            printed = f"{as_printed_percent(row.adult_mr_min)}..{as_printed_percent(row.adult_mr_max)}"
            value, matches = printed, within(cell.percent, row.adult_mr_min, row.adult_mr_max)
        else:
            printed = f"{as_printed_percent(row.eod_min)}..{as_printed_percent(row.eod_max)}"
            value, matches = printed, within(cell.percent, row.eod_min, row.eod_max)
        significant = row.significant_share == 1.0 if cell.shaded else row.significant_share == 0.0
        lines.append(
            line
            | {
                "ours_percent": printed,
                "ours_value": value,
                "p_value": f"significant in {row.significant_share:.3f} of draws",
                "ours_significant": str(int(row.significant_share == 1.0)),
                "value_matches": str(int(matches)),
                "significance_matches": str(int(significant)),
            }
        )
    return lines


PAPER_CONTRAST_COUNTS = {1: 1163, 2: 3933, 3: 837}  # paper Table 5, levels 1-3
PAPER_CONTRAST_RANGE = (11.42, 89.45)  # paper §3.3.3: the RMS contrast range the three levels divide
AUTHORS_CONTRAST_VALUES = Path("evaluation/scripts/scenario_split/contrast-level.txt")  # in the authors' repository


def labelled_images(labels_root: Path) -> dict[str, str]:
    """Every image with a labelled pedestrian in any attribute, mapped to its dataset folder."""
    images: dict[str, str] = {}
    for dataset in DATASETS:
        for attribute in ATTRIBUTES:
            folder = labels_root / "RQ1_overall" / "GT" / dataset / attribute
            if folder.is_dir():
                images.update({path.stem: dataset for path in folder.glob("*.txt")})
    return images


def authors_partition(labels_root: Path) -> dict[str, int]:
    """The level of each image in the authors' contrast partition folders (`GT/level<n>/<attribute>`)."""
    gt = labels_root / "RQ2_partitioned" / "contrast" / "3_contrast_levels" / "GT"
    levels: dict[str, int] = {}
    for level in range(1, CONTRAST_LEVELS + 1):
        for attribute in ATTRIBUTES:
            folder = gt / f"level{level}" / attribute
            if folder.is_dir():
                levels.update({path.stem: level for path in folder.glob("*.txt")})
    return levels


def check_contrast(labels_root: Path, images_root: Path, authors_values: Path) -> list[dict[str, str]]:
    """Our RMS contrast and levels against the authors' values, their partition folders and the paper's counts.

    The image set is the authors' list of images with person labels (`contrast-level.txt`, 5,933 names). It cannot
    be rebuilt from the label files: some listed images have no labelled pedestrian, so no label file.

    Raises:
        ValueError: An image in the authors' list is not under `images_root`, or OpenCV cannot read one.
    """
    theirs = {
        line.rsplit(": ", 1)[0].removesuffix(".png"): float(line.rsplit(": ", 1)[1])
        for line in authors_values.read_text().splitlines()
    }
    paths: dict[str, Path] = {}
    for path in sorted(images_root.glob("*/*.png")):
        if path.stem in paths:
            raise ValueError(f"Image {path.name} appears in two dataset folders under {images_root}")
        paths[path.stem] = path
    missing = sorted(theirs.keys() - paths.keys())
    if missing:
        raise ValueError(f"{len(missing)} images in the authors' contrast list are not under {images_root}")
    ours = {name: as_written(rms_contrast(paths[name])) for name in sorted(theirs)}
    labelled = labelled_images(labels_root)
    levels = contrast_levels(ours)
    partition = authors_partition(labels_root)
    edges = level_edges(list(ours.values()))
    checks = [
        ("images in the authors' contrast list", str(sum(PAPER_CONTRAST_COUNTS.values())), str(len(theirs))),
        (
            "listed images with a label file",
            str(len(authors_partition(labels_root))),
            str(len(labelled.keys() & theirs.keys())),
        ),
        (
            "values equal to the authors' at two decimals",
            str(len(theirs)),
            str(sum(ours[n] == theirs.get(n) for n in ours)),
        ),
        (
            "contrast range",
            f"{min(theirs.values()):.2f}..{max(theirs.values()):.2f}",
            f"{min(ours.values()):.2f}..{max(ours.values()):.2f}",
        ),
        (
            "images in the same level as the authors' partition folders",
            str(len(partition)),
            str(sum(levels.get(n) == lv for n, lv in partition.items())),
        ),
    ]
    checks += [
        (f"level {lv} images (paper Table 5)", str(count), str(sum(v == lv for v in levels.values())))
        for lv, count in PAPER_CONTRAST_COUNTS.items()
    ]
    lines = [
        {"check": name, "expected": expected, "ours": got, "matches": str(int(expected == got))}
        for name, expected, got in checks
    ]
    paper_edges = " ".join(f"{e:.4f}" for e in level_edges([PAPER_CONTRAST_RANGE[0], PAPER_CONTRAST_RANGE[1]]))
    ours_edges = " ".join(f"{e:.4f}" for e in edges)
    lines.append(
        {
            "check": "bin edges",
            "expected": paper_edges,
            "ours": ours_edges,
            "matches": str(int(paper_edges == ours_edges)),
        }
    )
    return lines


def run_spread(rows: list[TableRow]) -> list[dict[str, str]]:
    """Whether the released runs of each detector row give identical counts, with the range of each group's MR."""
    lines: list[dict[str, str]] = []
    for row in rows:
        if not row.run_counts:
            continue  # the Average row has no runs of its own
        rates = [[1 - c.detected[g] / c.total[g] for c in row.run_counts] for g in (0, 1)]
        lines.append(
            {
                "table": row.table,
                "attribute": row.attribute,
                "scenario": row.scenario,
                "detector": row.detector,
                "runs": str(len(row.run_counts)),
                "runs_identical": str(int(len(set(row.run_counts)) == 1)),
                "mr_privileged_min": repr(min(rates[0])),
                "mr_privileged_max": repr(max(rates[0])),
                "mr_unprivileged_min": repr(min(rates[1])),
                "mr_unprivileged_max": repr(max(rates[1])),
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


def main(argv: list[str]) -> int:
    """Run layer 1 and write its tables; return 0 only if every printed cell is reproduced."""
    parser = argparse.ArgumentParser(prog="python -m dbtw.parity.layer1", description="Parity layer 1.")
    parser.add_argument("--labels-root", type=Path, default=None, help="default: $DATA_DIR/labels/labels")
    parser.add_argument("--images-root", type=Path, default=None, help="default: $DATA_DIR/overall/overall")
    parser.add_argument("--authors-repo", type=Path, default=None, help="default: $DATA_DIR/authors-repo")
    parser.add_argument("--out-dir", type=Path, default=Path("results/parity"))
    parser.add_argument("--run-manifest", type=Path, default=RUN_MANIFEST, help="the run manifest to append to")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    data_dir = Path(os.environ["DATA_DIR"]) if os.environ.get("DATA_DIR") else None
    labels_root: Path | None = args.labels_root or (data_dir / "labels" / "labels" if data_dir else None)
    images_root: Path | None = args.images_root or (data_dir / "overall" / "overall" if data_dir else None)
    authors_repo: Path | None = args.authors_repo or (data_dir / "authors-repo" if data_dir else None)
    if labels_root is None or images_root is None or authors_repo is None:
        print("Set DATA_DIR or pass --labels-root, --images-root and --authors-repo", file=sys.stderr)
        return 1
    try:
        run = start_run("make parity", ["python -m dbtw.parity.layer1", *argv], SEED, args.run_manifest)
    except RunManifestError as e:
        return refuse(e)
    status = score_and_compare(labels_root, images_root, authors_repo, args.out_dir)
    finish_run(run, status, data_manifest_hashes("make parity"), {}, args.run_manifest)
    return status


def score_and_compare(labels_root: Path, images_root: Path, authors_repo: Path, out_dir: Path) -> int:
    """Steps 1-3 of the module docstring; return the exit status."""
    try:
        logger.info("Table 7")
        rows = rq1_tables(labels_root, released_detections(labels_root))
        for table, ground_truth in scenario_ground_truth(labels_root).items():
            logger.info("Table %s", table)
            rows += scenario_table(table, ground_truth, released_scenario_detections(labels_root))
        logger.info("Table 11")
        sensitivity = table11(labels_root, released_detections(labels_root))
        logger.info("Contrast partition")
        contrast = check_contrast(labels_root, images_root, authors_repo / AUTHORS_CONTRAST_VALUES)
        logger.info("Figs. 2-4")
        sizes = group_sizes(labels_root, released_detections(labels_root))
        figures = compare_counts(read_workbook(authors_repo / AUTHORS_WORKBOOK), rows) + compare_statements(rows)
        figures += compare_box_sizes(sizes, authors_repo / AUTHORS_BOX_SIZES)
        figures += compare_small_boxes(sizes, authors_repo / AUTHORS_BOX_SIZES)
    except (AuthorsFileError, WorkbookError, ValueError, OSError) as e:
        print(f"Cannot score the released detections: {e}", file=sys.stderr)
        return 1

    cells = read_paper_tables()
    lines = compare([c for c in cells if c.table != "11"], rows)
    lines += compare_sensitivity([c for c in cells if c.table == "11"], sensitivity)
    write_csv(out_dir / "layer1_evaluation.csv", lines)
    write_csv(out_dir / "layer1_runs.csv", run_spread(rows))
    write_csv(out_dir / "layer1_contrast.csv", contrast)
    write_csv(out_dir / "layer1_figures.csv", figures)

    for table in LAYER1_TABLES:
        mine = [line for line in lines if line["table"] == table]
        values = sum(line["value_matches"] == "1" for line in mine)
        shading = sum(line["significance_matches"] == "1" for line in mine)
        errors = sum(bool(line["paper_error"]) for line in mine)
        print(
            f"Table {table}: {values}/{len(mine)} values and {shading}/{len(mine)} significance marks match;"
            f" {errors} printed values are paper errors"
        )
    contrast_ok = sum(line["matches"] == "1" for line in contrast)
    print(f"Contrast partition: {contrast_ok}/{len(contrast)} checks match")
    for figure in ("fig2", "fig3", "fig4"):
        mine = [line for line in figures if line["figure"] == figure]
        print(f"Fig. {figure[-1]}: {sum(line['matches'] == '1' for line in mine)}/{len(mine)} checks match")
    problems = failures(lines) + [f"contrast: {line['check']}" for line in contrast if line["matches"] != "1"]
    problems += [f"{line['figure']}: {line['check']}" for line in figures if line["matches"] != "1"]
    for problem in problems:
        print(f"  differs: {problem}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
