"""Tests for RMS contrast and the three contrast levels, on generated images and hand-picked values."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from dbtw.evaluation.contrast import as_written, contrast_levels, level_edges, rms_contrast


def write_png(path: Path, grey: np.ndarray) -> Path:
    """Write a generated greyscale image as an RGB PNG, with the same value in every channel."""
    cv2.imwrite(str(path), np.repeat(grey[:, :, None], 3, axis=2))
    return path


def test_rms_contrast_of_a_constant_image_is_zero(tmp_path: Path) -> None:
    """No variation, no contrast."""
    assert rms_contrast(write_png(tmp_path / "flat.png", np.full((8, 8), 120, np.uint8))) == 0.0


def test_rms_contrast_of_a_half_black_half_white_image_is_half_the_range(tmp_path: Path) -> None:
    """Half 0 and half 200: mean 100, every pixel 100 away, so the RMS contrast is 100."""
    grey = np.zeros((4, 8), np.uint8)
    grey[:, 4:] = 200
    assert rms_contrast(write_png(tmp_path / "split.png", grey)) == pytest.approx(100.0, abs=1e-12)


def test_unreadable_image_is_an_error(tmp_path: Path) -> None:
    """A file OpenCV cannot decode is refused with its name."""
    (tmp_path / "broken.png").write_bytes(b"not a png")
    with pytest.raises(ValueError, match=r"broken\.png"):
        rms_contrast(tmp_path / "broken.png")


def test_values_are_binned_at_two_decimals() -> None:
    """The authors bin the values as written, so 37.434 and 37.426 both become 37.43."""
    assert as_written(37.434) == 37.43
    assert as_written(37.426) == 37.43


def test_level_edges_over_the_papers_range() -> None:
    """Over [11.42, 89.45]: width 26.01; the lowest edge is moved down by 0.1 % of the range, as pandas.cut does."""
    edges = level_edges([11.42, 50.0, 89.45])
    assert edges == pytest.approx([11.42 - 0.07803, 37.43, 63.44, 89.45], abs=1e-9)


def test_levels_are_right_closed_and_include_both_endpoints() -> None:
    """The minimum is in level 1, the maximum in level 3, and a value on an interior edge in the lower level."""
    values = {"min": 11.42, "edge1": 37.43, "above1": 37.44, "edge2": 63.44, "above2": 63.45, "max": 89.45}
    assert contrast_levels(values) == {"min": 1, "edge1": 1, "above1": 2, "edge2": 2, "above2": 3, "max": 3}
