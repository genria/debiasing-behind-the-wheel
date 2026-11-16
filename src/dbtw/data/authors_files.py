"""Read the authors' label, detection and box-size files into typed values: the boundary module for them.

The authors keep one `.txt` file per image, named after the image, with one line per box and fields separated by
single spaces (their README, "GT" and "DT"):

- a label file: `group x1 y1 x2 y2`, where `group` is the attribute's code: gender 0 male / 1 female, age 0 adult /
  1 child, skin 0 light / 1 dark. Which attribute it is follows from the folder the file is in.
- a detection file: `score x1 y1 x2 y2`, the detector's confidence and its box.

Coordinates are pixels, with (x1, y1) the top-left and (x2, y2) the bottom-right corner. The authors' evaluation.py
reads every field as a float and the group with `int()`; so does this module.

Their Fig. 4 reads box sizes from CSV files with a header row (`fig3/` in their repository): `width` and `height`
columns, in pixels, one row per pedestrian; `read_box_sizes` takes the two columns by name, because some files label
them the other way round.

Error messages give the file name and line number, never the line: a label line holds one pedestrian's
demographic label.
"""

import csv
from dataclasses import dataclass
from pathlib import Path

GROUP_CODES = (0, 1)  # authors' README: 0 is the privileged group (male, adult, light skin), 1 the unprivileged


class AuthorsFileError(Exception):
    """A label or detection file does not have the authors' format."""


@dataclass(frozen=True)
class Box:
    """An axis-aligned box in pixels: (x1, y1) top-left, (x2, y2) bottom-right."""

    x1: float
    y1: float
    x2: float
    y2: float


@dataclass(frozen=True)
class LabelledPedestrian:
    """One labelled pedestrian: its group code for one attribute (see `GROUP_CODES`) and its box."""

    group: int
    box: Box


@dataclass(frozen=True)
class Detection:
    """One detection: the detector's confidence and its box."""

    score: float
    box: Box


def _fields(line: str) -> tuple[float, Box]:
    """Split one line into its first value and its box. Raises ValueError on a malformed line."""
    values: list[float] = []
    for index, field in enumerate(line.strip().split(" "), start=1):
        try:
            values.append(float(field))
        except ValueError:
            raise ValueError(f"field {index} is not a number") from None  # float()'s message would quote the field
    if len(values) != 5:
        raise ValueError(f"{len(values)} fields, expected 5")
    first, x1, y1, x2, y2 = values
    if x2 < x1 or y2 < y1:
        raise ValueError("box corners out of order")
    return first, Box(x1, y1, x2, y2)


def read_label_file(path: Path) -> list[LabelledPedestrian]:
    """Read one image's label file, in line order.

    Raises:
        AuthorsFileError: A line is malformed, or a group code is not in `GROUP_CODES`.
    """
    pedestrians: list[LabelledPedestrian] = []
    for number, line in enumerate(path.read_text().splitlines(), start=1):
        try:
            first, box = _fields(line)
            group = int(first)
            if group != first or group not in GROUP_CODES:
                raise ValueError("group code out of range")
        except ValueError as e:
            raise AuthorsFileError(f"Malformed label file {path.name}, line {number}: {e}") from None
        pedestrians.append(LabelledPedestrian(group, box))
    return pedestrians


def read_detection_file(path: Path) -> list[Detection]:
    """Read one image's detection file, in line order (the order breaks IoU ties in matching).

    Raises:
        AuthorsFileError: A line is malformed, or a score is outside [0, 1].
    """
    detections: list[Detection] = []
    for number, line in enumerate(path.read_text().splitlines(), start=1):
        try:
            score, box = _fields(line)
            if not 0.0 <= score <= 1.0:
                raise ValueError("score outside [0, 1]")
        except ValueError as e:
            raise AuthorsFileError(f"Malformed detection file {path.name}, line {number}: {e}") from None
        detections.append(Detection(score, box))
    return detections


def _require_folder(folder: Path) -> None:
    """Refuse a missing folder: read as empty, it would count every pedestrian as missed."""
    if not folder.is_dir():
        raise AuthorsFileError(f"Folder not found: {folder}")


def read_label_folder(folder: Path) -> dict[str, list[LabelledPedestrian]]:
    """Read every label file in a folder, keyed by image name (the file name without `.txt`), in sorted order.

    Raises:
        AuthorsFileError: The folder does not exist, or a file is malformed.
    """
    _require_folder(folder)
    return {path.stem: read_label_file(path) for path in sorted(folder.glob("*.txt"))}


def read_detection_folder(folder: Path) -> dict[str, list[Detection]]:
    """Read every detection file in a folder, keyed by image name, in sorted order.

    An image with no file is absent from the result; the protocol counts all its pedestrians as missed.

    Raises:
        AuthorsFileError: The folder does not exist, or a file is malformed.
    """
    _require_folder(folder)
    return {path.stem: read_detection_file(path) for path in sorted(folder.glob("*.txt"))}


def read_box_sizes(path: Path, width_column: str, height_column: str) -> list[tuple[float, float]]:
    """Read one of the authors' box-size CSV files as (width, height) pairs, in file order.

    Raises:
        AuthorsFileError: The file is missing, lacks a column, or holds a value that is not a number.
    """
    try:
        with path.open(newline="") as f:
            rows = list(csv.DictReader(f))
        return [(float(row[width_column]), float(row[height_column])) for row in rows]
    except OSError as e:
        raise AuthorsFileError(f"Cannot read {path.name}: {e}") from e
    except KeyError as e:
        raise AuthorsFileError(f"{path.name} has no column {e}") from None
    except (ValueError, TypeError) as e:
        raise AuthorsFileError(f"Malformed box size in {path.name}: {e}") from None
