"""Fig. 4: the box sizes of adults and children, and of the pedestrians every detector finds or every detector misses.

The paper's Fig. 4 (§4.1) plots each pedestrian's box width against its height, from four files the authors'
`fig3/plot.py` reads: `adult_labels.csv`, `child_labels.csv`, `detected.csv` and `undetected.csv`. No released script
writes them; these groups reproduce their row counts and sizes (parity layer 1):

- **adult**, **child**: every pedestrian of the age labels, over the four datasets
- **detected**, **undetected**: the pedestrians of the age labels that each of the eight detectors detects, or that
  none does, under the matching rule of `dbtw.evaluation.matching`; with each detector's first run, the authors'
  ten being identical

A box is `x2 - x1` pixels wide and `y2 - y1` high. Deviation D7: instead of drawing each pedestrian, each group's
widths and heights are counted separately, in steps of `BIN_PIXELS` merged from the smallest up until every cell holds
at least `MIN_CELL` boxes, so that no committed cell narrows a child down to a few boxes. A count from 1 to
`MIN_CELL` - 1 is written as a range (`disclosed`). The groups' sizes are only ever returned to be counted.
"""

import math
from dataclasses import dataclass
from pathlib import Path

from ..data.authors_files import LabelledPedestrian, read_label_folder
from .matching import is_detected
from .tables import DATASETS, DETECTORS, DetectionSource

BIN_PIXELS = 50  # Deviation D7: the step in which widths and heights are counted, in pixels (ours)
MIN_CELL = 10  # Deviation D7: the fewest boxes a committed cell holds (ours)
GROUPS = ("adult", "child", "detected", "undetected")
DIMENSIONS = ("width", "height")
# Paper §4.1, on Fig. 4: "the undetected bounding boxes and the ground-truth bounding boxes for children do not exceed
# 400 pixels in height and 200 pixels in width". The authors' own files hold boxes above it (parity layer 1).
PAPER_SMALL_BOX = (200.0, 400.0)  # (width, height)
PAPER_SMALL_GROUPS = ("child", "undetected")

Size = tuple[float, float]  # (width, height) in pixels


@dataclass(frozen=True)
class Cell:
    """The boxes of one group whose width or height lies in [low, high) pixels."""

    group: str
    dimension: str
    low: int
    high: int
    count: int


def size(pedestrian: LabelledPedestrian) -> Size:
    """A labelled box's width and height."""
    box = pedestrian.box
    return (box.x2 - box.x1, box.y2 - box.y1)


def group_sizes(
    labels_root: Path, detections: DetectionSource, detectors: tuple[str, ...] = DETECTORS
) -> dict[tuple[str, str], list[Size]]:
    """The box sizes of each group (`GROUPS`) on each dataset, keyed by (group, dataset), datasets in `DATASETS` order.

    `labels_root` is the folder holding `RQ1_overall/`; `detections` is called with each dataset and detector.
    """
    sizes: dict[tuple[str, str], list[Size]] = {(g, d): [] for g in GROUPS for d in DATASETS}
    for dataset in DATASETS:
        labels = read_label_folder(labels_root / "RQ1_overall" / "GT" / dataset / "age")
        first_runs = {detector: detections(dataset, detector)[0] for detector in detectors}
        for image, pedestrians in sorted(labels.items()):
            for pedestrian in pedestrians:
                sizes[("adult" if pedestrian.group == 0 else "child", dataset)].append(size(pedestrian))
                found = [is_detected(pedestrian, first_runs[d].get(image, [])) for d in detectors]
                if all(found):
                    sizes[("detected", dataset)].append(size(pedestrian))
                elif not any(found):
                    sizes[("undetected", dataset)].append(size(pedestrian))
    return sizes


def pooled(sizes: dict[tuple[str, str], list[Size]], group: str) -> list[Size]:
    """One group's sizes over every dataset."""
    return [s for (g, _), group_list in sorted(sizes.items()) if g == group for s in group_list]


def values(sizes: list[Size], dimension: str) -> list[float]:
    """The widths or the heights."""
    return [width if dimension == "width" else height for width, height in sizes]


def merged_edges(sizes: list[float]) -> list[tuple[int, int]]:
    """Contiguous [low, high) ranges from 0, in steps of `BIN_PIXELS`, each holding at least `MIN_CELL` of the values.

    Steps are merged from the smallest up until a range holds `MIN_CELL` values; a remainder at the top joins the last
    range. A list of fewer than `MIN_CELL` values gives one range.
    """
    if not sizes:
        return []
    counts: dict[int, int] = {}
    for value in sizes:
        step = math.floor(value / BIN_PIXELS)
        counts[step] = counts.get(step, 0) + 1
    ranges: list[tuple[int, int]] = []
    start, held = 0, 0
    for step in range(max(counts) + 1):
        held += counts.get(step, 0)
        if held >= MIN_CELL:
            ranges.append((start * BIN_PIXELS, (step + 1) * BIN_PIXELS))
            start, held = step + 1, 0
    top = (max(counts) + 1) * BIN_PIXELS
    if held or not ranges:
        if ranges:
            ranges[-1] = (ranges[-1][0], top)
        else:
            ranges.append((0, top))
    return ranges


def count_in(sizes: list[float], low: int, high: int) -> int:
    """How many values lie in [low, high)."""
    return sum(low <= value < high for value in sizes)


def disclosed(count: int) -> str:
    """A count as a committed file may hold it: exact when 0 or at least `MIN_CELL`, else the range below it."""
    return str(count) if count == 0 or count >= MIN_CELL else f"1 to {MIN_CELL - 1}"


def cells(sizes: dict[tuple[str, str], list[Size]]) -> list[Cell]:
    """Fig. 4: per group, pooled over the datasets, and per dimension, the boxes in each merged range."""
    result: list[Cell] = []
    for group in GROUPS:
        for dimension in DIMENSIONS:
            group_values = values(pooled(sizes, group), dimension)
            for low, high in merged_edges(group_values):
                result.append(Cell(group, dimension, low, high, count_in(group_values, low, high)))
    return result


def larger_than(sizes: list[Size], limit: Size) -> int:
    """How many boxes are wider or higher than the limit."""
    return sum(width > limit[0] or height > limit[1] for width, height in sizes)


def size_lines(sizes: dict[tuple[str, str], list[Size]]) -> list[dict[str, str]]:
    """The table of Fig. 4: one line per cell (`cells`)."""
    return [
        {
            "group": cell.group,
            "dimension": cell.dimension,
            "from_px": str(cell.low),
            "to_px": str(cell.high),
            "pedestrians": disclosed(cell.count),
        }
        for cell in cells(sizes)
    ]
