"""Writing detection files in the authors' format, from a stand-in detector on generated images."""

from pathlib import Path

import cv2
import numpy as np
import torch

from dbtw.data.authors_files import read_detection_file
from dbtw.detection import DETECTION_FILE_THRESHOLD, detect_folder, detection_lines


def test_lines_keep_scores_above_the_threshold_only() -> None:
    """A score equal to the threshold is not written; one just above is."""
    boxes = torch.tensor([[0.0, 0.0, 10.0, 20.0], [5.0, 5.0, 15.0, 25.0]])
    scores = torch.tensor([DETECTION_FILE_THRESHOLD, 0.5001])
    lines = detection_lines(boxes, scores, integer_coordinates=True)
    assert lines == ["0.5001 5 5 15 25"]


def test_integer_coordinates_are_truncated_and_float_ones_kept_as_float32() -> None:
    """MMDetection and Pedestron files truncate (10.9 -> 10); ALFNet and PRNet files keep the float32 value."""
    boxes = torch.tensor([[10.9, 20.5, 30.99, 40.0]])
    scores = torch.tensor([0.75])
    assert detection_lines(boxes, scores, integer_coordinates=True) == ["0.75 10 20 30 40"]
    assert detection_lines(boxes, scores, integer_coordinates=False) == ["0.75 10.9 20.5 30.99 40.0"]


def write_png(folder: Path, name: str, value: int) -> None:
    """A small constant-grey PNG."""
    cv2.imwrite(str(folder / f"{name}.png"), np.full((8, 8, 3), value, dtype=np.uint8))


def test_detect_folder_writes_a_file_only_for_images_with_detections_and_empties_the_folder_first(
    tmp_path: Path,
) -> None:
    """A stand-in detector finds one box in bright images only: dark images get no file, and old files go."""
    images = tmp_path / "images"
    images.mkdir()
    write_png(images, "bright", 200)
    write_png(images, "dark", 10)
    out = tmp_path / "out"
    out.mkdir()
    (out / "stale.txt").write_text("0.9 0 0 1 1\n")

    def detector(image: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        found = image.mean() > 100
        boxes = torch.tensor([[1.0, 1.0, 5.0, 7.0]]) if found else torch.zeros(0, 4)
        scores = torch.tensor([0.8]) if found else torch.zeros(0)
        return boxes, scores

    assert detect_folder(detector, images, out, integer_coordinates=True) == 1
    assert sorted(p.name for p in out.iterdir()) == ["bright.txt"]
    (detection,) = read_detection_file(out / "bright.txt")
    assert detection.score == 0.8 and (detection.box.x1, detection.box.y2) == (1.0, 7.0)
