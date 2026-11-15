"""The ports' shared parts, on hand-worked boxes and small generated images."""

from typing import Any

import numpy as np
import pytest
import torch

from dbtw.detectors import keras_parts, mmdet_parts, pedestron_parts, prnet, torchvision_ops


def values(tensor: torch.Tensor) -> Any:
    """A tensor's values as nested Python lists (torch types `tolist` only partly)."""
    return tensor.numpy().tolist()


def test_mmdet_resize_fits_the_test_scale_and_rounds_each_side() -> None:
    """2048 x 1024 fits 1333 x 800 by its width (factor 0.6509); 1280 x 720 by its long side as well."""
    image = np.zeros((1024, 2048, 3), dtype=np.uint8)
    resized, scale_x, scale_y = mmdet_parts.rescale_keep_ratio(image, (1333, 800))
    assert resized.shape[:2] == (667, 1333)  # int(1024 * 1333 / 2048 + 0.5) = 667
    assert scale_x == pytest.approx(1333 / 2048) and scale_y == pytest.approx(667 / 1024)
    resized, _, _ = mmdet_parts.rescale_keep_ratio(np.zeros((720, 1280, 3), dtype=np.uint8), (1333, 800))
    assert resized.shape[:2] == (750, 1333)


def test_mmdet_prepare_normalises_rgb_and_pads_to_the_size_divisor() -> None:
    """A constant BGR image becomes per-channel constants in RGB order, zero-padded right and bottom to 32."""
    image = np.zeros((40, 50, 3), dtype=np.uint8)
    image[:, :, 0] = 255  # blue
    prepared = mmdet_parts.prepare(image, (50, 40), torch.device("cpu"))
    assert prepared.tensor.shape == (1, 3, 64, 64)
    assert (prepared.height, prepared.width) == (40, 50)
    blue = prepared.tensor[0, 2, 0, 0].item()
    assert blue == pytest.approx((255 - mmdet_parts.MEAN_RGB[2]) / mmdet_parts.STD_RGB[2])
    assert prepared.tensor[0, :, 40:, :].abs().sum().item() == 0.0


def test_mmdet_base_anchors_are_ratio_major_and_centred_on_zero() -> None:
    """Stride 8, scale 8, ratios 0.5 and 2: a 90.5 x 45.3 box, then a 45.3 x 90.5 box, both centred on (0, 0)."""
    anchors = mmdet_parts.base_anchors(8, [8.0], [0.5, 2.0])
    side = 64 * float(np.sqrt(2))
    expected = torch.tensor(
        [[-side / 2, -side / 4, side / 2, side / 4], [-side / 4, -side / 2, side / 4, side / 2]], dtype=torch.float32
    )
    assert torch.allclose(anchors, expected, atol=1e-4)


def test_mmdet_grid_anchors_go_row_by_row_with_all_anchors_of_a_cell_together() -> None:
    """Two anchors on a 2 x 3 grid at stride 10: cell (row 1, column 2) holds rows 10 and 11 of the result."""
    base = torch.tensor([[-1.0, -1.0, 1.0, 1.0], [-2.0, -2.0, 2.0, 2.0]])
    grid = mmdet_parts.grid_anchors(base, 10, 2, 3)
    assert grid.shape == (12, 4)
    assert values(grid[10]) == [19.0, 9.0, 21.0, 11.0]
    assert values(grid[11]) == [18.0, 8.0, 22.0, 12.0]


def test_mmdet_decode_keeps_a_box_for_zero_deltas_and_clips_to_the_image_edge() -> None:
    """Zero deltas return the prior; a prior beyond the image is clipped to its width and height, not width - 1."""
    priors = torch.tensor([[10.0, 10.0, 30.0, 50.0], [90.0, 40.0, 130.0, 80.0]])
    boxes = mmdet_parts.decode_deltas(priors, torch.zeros(2, 4), (1.0, 1.0, 1.0, 1.0), 60, 100)
    assert values(boxes) == [[10.0, 10.0, 30.0, 50.0], [90.0, 40.0, 100.0, 60.0]]


def test_mmdet_top_scores_needs_more_than_the_threshold_and_keeps_the_best_first() -> None:
    """Scores equal to the threshold are dropped; the rest come best first with their box and class."""
    scores = torch.tensor([[0.05, 0.9], [0.3, 0.06]])
    kept, boxes, classes = mmdet_parts.top_scores(scores, 0.05, 10)
    assert values(kept) == pytest.approx([0.9, 0.3, 0.06])
    assert values(boxes) == [0, 1, 1] and values(classes) == [1, 0, 1]
    kept, _, _ = mmdet_parts.top_scores(scores, 0.05, 2)
    assert values(kept) == pytest.approx([0.9, 0.3])


def test_mmdet_nms_suppresses_within_a_class_only() -> None:
    """Two overlapping boxes of one class keep one; the same box in another class survives."""
    boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 10.0, 9.0], [0.0, 0.0, 10.0, 9.0]])
    kept, scores, labels = mmdet_parts.class_nms(
        boxes, torch.tensor([0.9, 0.8, 0.7]), torch.tensor([0, 0, 1]), 0.5, 100
    )
    assert values(scores) == pytest.approx([0.9, 0.7]) and values(labels) == [0, 1]
    assert kept.shape == (2, 4)


def test_pedestron_prepare_keeps_one_scalar_factor() -> None:
    """1280 x 720 at (2048, 1024) is scaled by 1024 / 720 on both axes and padded to a multiple of 128."""
    prepared = pedestron_parts.prepare(np.zeros((720, 1280, 3), dtype=np.uint8), (2048, 1024), 128, torch.device("cpu"))
    assert (prepared.height, prepared.width) == (1024, 1820)
    assert prepared.scale_x == prepared.scale_y == pytest.approx(1024 / 720)
    assert prepared.tensor.shape == (1, 3, 1024, 1920)


def test_legacy_nms_counts_pixels_inclusively() -> None:
    """[0, 9] and [5, 14] overlap by 5 of 10 pixels: IoU 5 / 15 = 1/3 with legacy widths (5 / 14 = 0.357 without)."""
    boxes = torch.tensor([[0.0, 0.0, 9.0, 9.0], [5.0, 0.0, 14.0, 9.0]])
    scores = torch.tensor([0.9, 0.8])
    assert values(pedestron_parts.legacy_nms(boxes, scores, 0.34)) == [0, 1]
    assert values(pedestron_parts.legacy_nms(boxes, scores, 0.33)) == [0]


def test_legacy_decode_keeps_a_box_for_zero_deltas_and_clips_to_the_last_pixel() -> None:
    """Zero deltas return the box; clipping stops at width - 1 and height - 1."""
    rois = torch.tensor([[10.0, 10.0, 29.0, 49.0], [90.0, 40.0, 130.0, 80.0]])
    boxes = pedestron_parts.legacy_delta2bbox(rois, torch.zeros(2, 4), (0.1, 0.1, 0.2, 0.2), 60, 100)
    assert values(boxes) == [[10.0, 10.0, 29.0, 49.0], [90.0, 40.0, 99.0, 59.0]]


@pytest.mark.parametrize(("size", "expected"), [(23, (1, 1)), (40, (0, 1)), (512, (0, 1))])
def test_tf_same_pad_puts_the_extra_pixel_at_the_end(size: int, expected: tuple[int, int]) -> None:
    """A 3x3 stride-2 "same" layer pads 2 for an odd size (1 each side) and 1 for an even one (at the end)."""
    padded = keras_parts.tf_same_pad(torch.ones(1, 1, size, 4), 3, 2)
    rows = padded[0, 0, :, 1]
    assert (int((rows[: expected[0]] == 0).sum()), int((rows[rows.shape[0] - expected[1] :] == 0).sum())) == expected
    assert padded.shape[2] == size + sum(expected)


def test_keras_prepare_subtracts_bgr_means_only() -> None:
    """A pixel of value 200 in each channel becomes 200 minus each channel's mean, in BGR order."""
    image = np.full((2, 3, 3), 200, dtype=np.uint8)
    tensor = keras_parts.prepare(image, torch.device("cpu"))
    assert tensor.shape == (1, 3, 2, 3)
    assert values(tensor[0, :, 0, 0]) == pytest.approx([200 - m for m in keras_parts.BGR_MEAN], abs=1e-4)


def test_keras_anchors_match_alfnet_at_the_first_cell() -> None:
    """Stride 8, sizes 16 and 24: widths 16 and 24, heights 2 x round(8 / 0.41) = 40 and 60, centred on 3.5."""
    anchors = keras_parts.anchors([(2, 2), (1, 1), (1, 1), (1, 1)], 64, 64)
    assert anchors.shape == (2 * 2 * 2 + 3 * 1 * 2, 4)  # 2 anchors per cell: 4 cells, then 1 cell on 3 levels
    assert values(anchors[0]) == [0.0, 0.0, 11.0, 23.0]  # (-4, -16, 11, 23) clipped at 0
    assert values(anchors[1]) == [0.0, 0.0, 15.0, 33.0]  # (-8, -26, 15, 33) clipped at 0
    assert values(anchors[2]) == [4.0, 0.0, 19.0, 23.0]  # the next cell, 8 pixels right


def test_keras_decode_moves_the_far_corner_out_by_one_pixel_for_zero_deltas() -> None:
    """ALFNet's `bbox_transform_inv` has no -1 on x2 and y2: a zero delta turns [0, 9] into [0, 10]."""
    boxes = keras_parts.decode(torch.tensor([[0.0, 0.0, 9.0, 19.0]]), torch.zeros(1, 4))
    assert values(boxes) == [[0.0, 0.0, 10.0, 20.0]]


def test_keras_nms_drops_a_box_at_exactly_the_threshold() -> None:
    """[0, 9] and [5, 14] have legacy IoU 1/3: dropped at threshold 1/3, kept above it."""
    boxes = torch.tensor([[0.0, 0.0, 9.0, 9.0], [5.0, 0.0, 14.0, 9.0]])
    scores = torch.tensor([0.9, 0.8])
    assert values(keras_parts.legacy_nms_at_least(boxes, scores, 1 / 3)) == [0]
    assert values(keras_parts.legacy_nms_at_least(boxes, scores, 0.34)) == [0, 1]


def test_prnet_aspect_constrained_decode_widens_narrow_boxes_and_lengthens_wide_ones() -> None:
    """With zero deltas: a 10 x 100 box widens about its centre to 41.41 wide; a 50 x 50 box grows downwards."""
    boxes = prnet.decode_aspect_constrained(
        torch.tensor([[0.0, 0.0, 9.0, 99.0], [0.0, 0.0, 49.0, 49.0]]), torch.zeros(2, 4)
    )
    narrow, wide = values(boxes)
    assert narrow[2] - narrow[0] == pytest.approx(0.41 * 100, abs=1e-3) and (
        narrow[0] + narrow[2]
    ) / 2 == pytest.approx(5.0)
    assert wide[1] == 0.0 and (wide[2] - wide[0]) / (wide[3] - wide[1]) == pytest.approx(0.41, abs=1e-4)


def test_roi_align_restores_the_deterministic_flag() -> None:
    """The flag is off during torchvision's RoIAlign only: after the call it is on again, as it was before."""
    before = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        features = torch.arange(16.0).reshape(1, 1, 4, 4)
        pooled = torchvision_ops.roi_align(features, torch.tensor([[0.0, 0.0, 0.0, 4.0, 4.0]]), 2, 1.0, 1, True)
        assert pooled.shape == (1, 1, 2, 2)
        assert torch.are_deterministic_algorithms_enabled()
    finally:
        torch.use_deterministic_algorithms(before)
