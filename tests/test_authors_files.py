"""Tests for the boundary module that reads the authors' label and detection files, on synthetic files."""

from pathlib import Path

import pytest

from dbtw.data.authors_files import (
    AuthorsFileError,
    Box,
    Detection,
    LabelledPedestrian,
    read_detection_file,
    read_detection_folder,
    read_label_file,
    read_label_folder,
)


def write(path: Path, text: str) -> Path:
    """Write a synthetic file in the authors' layout."""
    path.write_text(text)
    return path


@pytest.mark.parametrize("group", [0, 1])
# The box is the worked example in the authors' README ("GT" format), not a value from a label file.
def test_label_file_reads_each_group_code(tmp_path: Path, group: int) -> None:
    """Both group codes are read, with the box in x1 y1 x2 y2 order."""
    path = write(tmp_path / "img.txt", f"{group} 787 257 1068 768\n")
    assert read_label_file(path) == [LabelledPedestrian(group, Box(787.0, 257.0, 1068.0, 768.0))]


def test_detection_file_reads_score_and_box_in_line_order(tmp_path: Path) -> None:
    """Detections keep the file's order and their float values."""
    path = write(tmp_path / "img.txt", "0.91 10 20 30.5 40\n0.5 1 2 3 4\n")
    assert read_detection_file(path) == [
        Detection(0.91, Box(10.0, 20.0, 30.5, 40.0)),
        Detection(0.5, Box(1.0, 2.0, 3.0, 4.0)),
    ]


def test_empty_files_hold_no_boxes(tmp_path: Path) -> None:
    """An empty file is an image with no labelled pedestrian or no detection."""
    path = write(tmp_path / "img.txt", "")
    assert read_label_file(path) == []
    assert read_detection_file(path) == []


@pytest.mark.parametrize(
    "line",
    ["2 1 2 3 4", "-1 1 2 3 4", "0.5 1 2 3 4", "0 1 2 3", "0 1 2 3 4 5", "x 1 2 3 4", "0 5 2 3 4", "", "0  1 2 3 4"],
    ids=[
        "code-2",
        "code-negative",
        "code-fraction",
        "four-fields",
        "six-fields",
        "not-a-number",
        "x-reversed",
        "blank-line",
        "double-space",
    ],
)
def test_malformed_label_line_is_an_error_without_its_content(tmp_path: Path, line: str) -> None:
    """A malformed label line names the file and line number, and never echoes the line."""
    path = write(tmp_path / "img.txt", f"0 1 2 3 4\n{line}\n")
    with pytest.raises(AuthorsFileError, match=r"img\.txt, line 2") as raised:
        read_label_file(path)
    message = str(raised.value)
    assert line.strip() == "" or line not in message
    assert not any(field in message.split(":", 1)[1] for field in line.split() if not field.isdigit())


@pytest.mark.parametrize("line", ["1.5 1 2 3 4", "-0.1 1 2 3 4", "0.9 1 5 3 4", "0.9 1 2 3"])
def test_malformed_detection_line_is_an_error(tmp_path: Path, line: str) -> None:
    """A score outside [0, 1], reversed corners or a missing field are errors."""
    path = write(tmp_path / "img.txt", f"{line}\n")
    with pytest.raises(AuthorsFileError, match=r"img\.txt, line 1"):
        read_detection_file(path)


def test_folders_are_keyed_by_image_name_in_sorted_order(tmp_path: Path) -> None:
    """A folder becomes a dict keyed by file stem, in sorted order; other files are ignored."""
    write(tmp_path / "b_leftImg8bit.txt", "1 0 0 10 10\n")
    write(tmp_path / "a_leftImg8bit.txt", "0 0 0 10 10\n")
    write(tmp_path / "notes.md", "ignored")
    labels = read_label_folder(tmp_path)
    assert list(labels) == ["a_leftImg8bit", "b_leftImg8bit"]
    detections = read_detection_folder(tmp_path)
    assert [len(boxes) for boxes in detections.values()] == [1, 1]


def test_missing_folder_is_an_error(tmp_path: Path) -> None:
    """A missing folder is refused rather than read as an image set with no labels or detections."""
    with pytest.raises(AuthorsFileError, match="Folder not found"):
        read_label_folder(tmp_path / "absent")
    with pytest.raises(AuthorsFileError, match="Folder not found"):
        read_detection_folder(tmp_path / "absent")
