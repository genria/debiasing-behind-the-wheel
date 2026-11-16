"""Parity for the paper's Figs. 2-4, whose values the paper draws but does not print.

- Figs. 2-3 show each dataset's MRs by gender and by age. The authors' `RQ1-overall.xlsx` holds the counts behind them
  (sheets `Gender-Graph` and `Age-Graph`): per dataset, detector and group, the pedestrians and those detected. The
  workbook is read from the authors' repository at run time and never copied; the parity tables hold its aggregate
  counts beside ours, as the other layer 1 tables hold the paper's values.
- Fig. 4 plots box sizes from the authors' `fig3/` CSV files, which are counted in our cells and compared with ours
  (`dbtw.evaluation.box_sizes`, Deviation D7). Counts are written through `disclosed`, so no line holds a count of
  1 to `MIN_CELL` - 1 boxes; whether they match is decided on the exact counts.
- The paper's text states a few results read off the figures; each is a named constant here with its source.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ..data.authors_files import read_box_sizes
from ..data.workbook import read_sheet
from ..evaluation.box_sizes import (
    PAPER_SMALL_BOX,
    PAPER_SMALL_GROUPS,
    Size,
    cells,
    count_in,
    disclosed,
    larger_than,
    pooled,
    values,
)
from ..evaluation.metrics import SIGNIFICANCE_LEVEL
from ..evaluation.tables import DATASETS, DETECTORS, FIGURES, TableRow
from .paper import as_printed_percent

Allowance = Callable[[list[float]], float]  # the largest difference allowed for groups of these sizes (layer 3)

AUTHORS_WORKBOOK = Path("results/RQ1/RQ1-overall.xlsx")  # in the authors' repository
AUTHORS_BOX_SIZES = Path("evaluation/scripts/fig3")  # in the authors' repository

# The workbook's layout: per attribute, the sheet, the detector and dataset columns, and the columns of the
# privileged group's total and detected, then the unprivileged group's. Each sheet has one block of eight detector
# rows per dataset, from row 3, the dataset named on its first row.
WORKBOOK_LAYOUT = {
    "gender": ("Gender-Graph", "C", "E", ("G", "H", "J", "K")),
    "age": ("Age-Graph", "E", "G", ("H", "I", "K", "L")),
}
WORKBOOK_FIRST_ROW = 3
WORKBOOK_DATASETS = {
    "Citypersons": "citypersons",
    "Eurocity_day": "eurocity_day",
    "Eurocity_night": "eurocity_night",
    "BDD100k": "bdd100k",
}
WORKBOOK_DETECTORS = {
    "YOLOX": "yolox",
    "RetinaNet": "retinanet",
    "Faster RCNN": "faster_rcnn",
    "Cascade RCNN": "cascade_rcnn",
    "ALFNet": "alfnet",
    "CSP": "csp",
    "MGAN": "mgan",
    "PRNet": "prnet",
}

# What the paper's text says the figures show: how many of the eight detectors have a significant gap, on one dataset
# or over all four, and whether only gaps against the unprivileged group count.
PAPER_SIGNIFICANT: list[tuple[str, str, bool, int]] = [
    ("fig2", "citypersons", False, 0),  # §4.1: in CityPersons and EuroCity-Day "only one detector in the
    ("fig2", "eurocity_day", False, 1),  # EuroCity-Day dataset exhibits significant gender bias"
    (
        "fig2",
        "eurocity_night",
        True,
        7,
    ),  # Fig. 2: "seven out of eight detectors show significantly higher MRs for females"
    ("fig3", "all", True, 30),  # Fig. 3: "In 30 out of 32 scenarios ... children have significantly higher MRs"
]

# The authors' Fig. 4 files: the group, the file, and its width and height columns. Their per-dataset files of
# detected and undetected pedestrians head the columns "Height,Width" but hold the width first, so only their row
# counts are compared; the pooled files, which their plot.py reads, are headed correctly.
AUTHORS_SIZE_FILES = {
    "adult": ("adult_labels.csv", "width", "height"),
    "child": ("child_labels.csv", "width", "height"),
    "detected": ("detected.csv", "Width", "Height"),
    "undetected": ("undetected.csv", "Width", "Height"),
}


@dataclass(frozen=True)
class WorkbookRow:
    """One detector's counts for one attribute on one dataset, as the authors' workbook holds them."""

    attribute: str
    dataset: str
    detector: str
    total: tuple[int, int]
    detected: tuple[int, int]


def whole(text: str) -> int:
    """A workbook count, which must be a whole number.

    Raises:
        ValueError: The cell holds a fraction, as an averaged count would.
    """
    value = float(text)
    if not value.is_integer():
        raise ValueError(f"expected a whole count, found {text}")
    return int(value)


def read_workbook(path: Path) -> list[WorkbookRow]:
    """The counts behind Figs. 2-3 from the authors' `RQ1-overall.xlsx`.

    Raises:
        WorkbookError: The workbook or a sheet cannot be read.
        ValueError: A sheet does not have the layout `WORKBOOK_LAYOUT` describes.
    """
    rows: list[WorkbookRow] = []
    for attribute, (sheet, detector_column, dataset_column, columns) in WORKBOOK_LAYOUT.items():
        cells = read_sheet(path, sheet)
        for block in range(len(DATASETS)):
            first = WORKBOOK_FIRST_ROW + block * len(DETECTORS)
            try:
                dataset = WORKBOOK_DATASETS[cells[f"{dataset_column}{first}"]]
                for k in range(len(DETECTORS)):
                    row = first + k
                    detector = WORKBOOK_DETECTORS[cells[f"{detector_column}{row}"]]
                    total_0, detected_0, total_1, detected_1 = (whole(cells[f"{c}{row}"]) for c in columns)
                    rows.append(WorkbookRow(attribute, dataset, detector, (total_0, total_1), (detected_0, detected_1)))
            except KeyError as e:
                raise ValueError(f"{path.name}, sheet {sheet}: unexpected layout near row {first} ({e})") from None
    return rows


def figure_rows(rows: list[TableRow]) -> dict[tuple[str, str, str], TableRow]:
    """Our Figs. 2-3 rows, keyed by (attribute, dataset, detector)."""
    return {(r.attribute, r.scenario, r.detector): r for r in rows if r.table in FIGURES.values()}


def check(figure: str, name: str, expected: str, ours: str) -> dict[str, str]:
    """One exact comparison line."""
    return {"figure": figure, "check": name, "expected": expected, "ours": ours, "matches": str(int(expected == ours))}


def check_count(figure: str, name: str, theirs: int, ours: int) -> dict[str, str]:
    """A comparison of box counts: written through `disclosed`, matched on the exact counts."""
    return check(figure, name, disclosed(theirs), disclosed(ours)) | {"matches": str(int(theirs == ours))}


def compare_counts(workbook: list[WorkbookRow], rows: list[TableRow]) -> list[dict[str, str]]:
    """Figs. 2-3: each group's pedestrians and detected pedestrians, the workbook's against ours."""
    ours = figure_rows(rows)
    lines: list[dict[str, str]] = []
    for entry in workbook:
        counts = ours[(entry.attribute, entry.dataset, entry.detector)].result.counts
        for group, name in ((0, "privileged"), (1, "unprivileged")):
            prefix = f"{entry.attribute} {entry.dataset} {entry.detector} {name}"
            figure = FIGURES[entry.attribute]
            lines.append(check(figure, f"{prefix} pedestrians", str(entry.total[group]), f"{counts.total[group]:g}"))
            lines.append(check(figure, f"{prefix} detected", str(entry.detected[group]), f"{counts.detected[group]:g}"))
    return lines


def significant_detectors(rows: list[TableRow], figure: str, dataset: str, unprivileged_only: bool) -> int:
    """How many (dataset, detector) cells of a figure have a significant gap; `dataset` "all" counts every dataset."""
    return sum(
        r.result.p_value < SIGNIFICANCE_LEVEL and (not unprivileged_only or r.result.eod < 0)
        for r in rows
        if r.table == figure and dataset in ("all", r.scenario)
    )


def compare_statements(rows: list[TableRow]) -> list[dict[str, str]]:
    """The paper's statements on Figs. 2-3 (`PAPER_SIGNIFICANT`) against ours."""
    lines: list[dict[str, str]] = []
    for figure, dataset, unprivileged_only, count in PAPER_SIGNIFICANT:
        direction = "against the unprivileged group" if unprivileged_only else "in either direction"
        name = f"detectors with a significant gap {direction}, {dataset}"
        lines.append(
            check(figure, name, str(count), str(significant_detectors(rows, figure, dataset, unprivileged_only)))
        )
    return lines


def compare_small_boxes(sizes: dict[tuple[str, str], list[Size]], authors_dir: Path) -> list[dict[str, str]]:
    """Fig. 4: the children's and undetected pedestrians' boxes above `PAPER_SMALL_BOX`, the authors' against ours.

    The paper says none exceeds that bound; the authors' own files hold some that do, so the files are the reference.

    Raises:
        AuthorsFileError: An authors' file is missing or malformed.
    """
    width, height = PAPER_SMALL_BOX
    lines: list[dict[str, str]] = []
    for group in PAPER_SMALL_GROUPS:
        file, width_column, height_column = AUTHORS_SIZE_FILES[group]
        theirs = larger_than(read_box_sizes(authors_dir / file, width_column, height_column), PAPER_SMALL_BOX)
        ours = larger_than(pooled(sizes, group), PAPER_SMALL_BOX)
        name = f"{group} boxes wider than {width:g} px or higher than {height:g} px"
        lines.append(check_count("fig4", name, theirs, ours))
    return lines


def compare_box_sizes(sizes: dict[tuple[str, str], list[Size]], authors_dir: Path) -> list[dict[str, str]]:
    """Fig. 4: per group and dimension, the authors' boxes in each of our cells against ours; then per dataset.

    The detected and undetected pedestrians of each dataset are compared with the row counts of the authors'
    per-dataset files.

    Raises:
        AuthorsFileError: An authors' file is missing or malformed.
    """
    theirs = {
        group: read_box_sizes(authors_dir / file, width_column, height_column)
        for group, (file, width_column, height_column) in AUTHORS_SIZE_FILES.items()
    }
    lines: list[dict[str, str]] = []
    for cell in cells(sizes):
        theirs_count = count_in(values(theirs[cell.group], cell.dimension), cell.low, cell.high)
        name = f"{cell.group} boxes {cell.low}-{cell.high} px in {cell.dimension}"
        lines.append(check_count("fig4", name, theirs_count, cell.count))
    for group in ("detected", "undetected"):
        for dataset in DATASETS:
            theirs_count = len(read_box_sizes(authors_dir / f"{group}_{dataset}.csv", "Height", "Width"))
            name = f"{group} pedestrians, {dataset}"
            lines.append(check_count("fig4", name, theirs_count, len(sizes[(group, dataset)])))
    return lines


def rate_lines(workbook: list[WorkbookRow], rows: list[TableRow], allowed: Allowance) -> list[dict[str, str]]:
    """Figs. 2-3 for layer 3: each MR and EOD the workbook's counts give, against ours, within `allowed(totals)`.

    Values are in percent.
    """
    ours = figure_rows(rows)
    lines: list[dict[str, str]] = []
    for entry in workbook:
        row = ours[(entry.attribute, entry.dataset, entry.detector)]
        theirs_mr = [1 - entry.detected[g] / entry.total[g] for g in (0, 1)]
        values = {
            "mr_privileged": (theirs_mr[0], row.result.miss_rate[0], [entry.total[0]]),
            "mr_unprivileged": (theirs_mr[1], row.result.miss_rate[1], [entry.total[1]]),
            "eod": (theirs_mr[0] - theirs_mr[1], row.result.eod, [entry.total[0], entry.total[1]]),
        }
        for metric, (expected, value, totals) in values.items():
            limit = allowed([float(t) for t in totals])
            lines.append(
                {
                    "figure": FIGURES[entry.attribute],
                    "attribute": entry.attribute,
                    "dataset": entry.dataset,
                    "detector": entry.detector,
                    "metric": metric,
                    "expected": as_printed_percent(expected),
                    "ours": as_printed_percent(value),
                    "difference": f"{abs(value - expected) * 100:.4f}",
                    "allowed": f"{limit * 100:.4f}",
                    "passes": str(int(abs(value - expected) <= limit)),
                }
            )
    return lines


def statement_lines(checks: list[dict[str, str]], judged: bool) -> list[dict[str, str]]:
    """Exact checks in layer 3's layout; a statement that is not judged keeps its result with an empty verdict."""
    return [
        {
            "figure": c["figure"],
            "attribute": "",
            "dataset": "",
            "detector": "",
            "metric": c["check"],
            "expected": c["expected"],
            "ours": c["ours"],
            "difference": "",
            "allowed": "",
            "passes": c["matches"] if judged else "",
        }
        for c in checks
    ]
