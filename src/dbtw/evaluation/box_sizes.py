"""Fig. 4: the box sizes of adults and children, and of the pedestrians every detector finds or every detector misses.

The paper's Fig. 4 (§4.1) plots each pedestrian's box width against its height, from four files the authors'
`fig3/plot.py` reads: `adult_labels.csv`, `child_labels.csv`, `detected.csv` and `undetected.csv`. No released script
writes them; these groups reproduce their row counts and sizes (parity layer 1):

- **adult**, **child**: every pedestrian of the age labels, over the four datasets
- **detected**, **undetected**: the pedestrians of the age labels that each of the eight detectors detects, or that
  none does, under the matching rule of `dbtw.evaluation.matching`; with each detector's first run, the authors'
  ten being identical

A box is `x2 - x1` pixels wide and `y2 - y1` high. Deviation D7: the sizes are counted in square bins of
`BIN_PIXELS` instead of drawn pedestrian by pedestrian, because a committed table or figure holds no individual's
demographic label. The groups' sizes are only ever returned to be binned or counted.
"""

import math
from pathlib import Path

from ..data.authors_files import LabelledPedestrian, read_label_folder
from .matching import is_detected
from .tables import DATASETS, DETECTORS, DetectionSource

BIN_PIXELS = 50  # Deviation D7: counts in square bins of this side, in pixels (ours)
GROUPS = ("adult", "child", "detected", "undetected")
# Paper §4.1, on Fig. 4: "the undetected bounding boxes and the ground-truth bounding boxes for children do not exceed
# 400 pixels in height and 200 pixels in width". The authors' own files hold boxes above it (parity layer 1).
PAPER_SMALL_BOX = (200.0, 400.0)  # (width, height)
PAPER_SMALL_GROUPS = ("child", "undetected")

Size = tuple[float, float]  # (width, height) in pixels
Bin = tuple[int, int]  # the lower edges of a bin's width and height, in pixels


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


def binned(sizes: list[Size]) -> dict[Bin, int]:
    """The number of boxes in each bin that holds any, keyed by the bin's lower edges, in sorted order."""
    counts: dict[Bin, int] = {}
    for width, height in sizes:
        key = (math.floor(width / BIN_PIXELS) * BIN_PIXELS, math.floor(height / BIN_PIXELS) * BIN_PIXELS)
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def larger_than(sizes: list[Size], limit: Size) -> int:
    """How many boxes are wider or higher than the limit."""
    return sum(width > limit[0] or height > limit[1] for width, height in sizes)


def size_lines(sizes: dict[tuple[str, str], list[Size]]) -> list[dict[str, str]]:
    """The table of Fig. 4: per group, pooled over the datasets, the boxes in each bin that holds any."""
    return [
        {"group": group, "width_from": str(width), "height_from": str(height), "pedestrians": str(count)}
        for group in GROUPS
        for (width, height), count in binned(pooled(sizes, group)).items()
    ]
