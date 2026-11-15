"""Tests for matching, miss rate, EOD and the z-test, on hand-worked synthetic images."""

import math

import pytest

from dbtw.data.authors_files import Box, Detection, LabelledPedestrian
from dbtw.evaluation.matching import GroupCounts, count_groups, iou, is_detected, mean_counts
from dbtw.evaluation.metrics import group_result, miss_rate, two_proportion_p_value

# A 10 x 10 pedestrian at the origin. Shifting a same-size box right by s gives IoU (10 - s) / (10 + s).
PEDESTRIAN = Box(0, 0, 10, 10)
HALF_IOU = Box(10 / 3, 0, 10 + 10 / 3, 10)  # IoU exactly 0.5


def adult(box: Box = PEDESTRIAN) -> LabelledPedestrian:
    """A pedestrian in group 0."""
    return LabelledPedestrian(0, box)


def child(box: Box = PEDESTRIAN) -> LabelledPedestrian:
    """A pedestrian in group 1."""
    return LabelledPedestrian(1, box)


def test_iou_of_identical_disjoint_and_half_overlapping_boxes() -> None:
    """IoU is 1 for the same box, 0 for disjoint boxes, and 0.5 for the shifted box above."""
    assert iou(PEDESTRIAN, PEDESTRIAN) == 1.0
    assert iou(PEDESTRIAN, Box(20, 20, 30, 30)) == 0.0
    assert iou(PEDESTRIAN, HALF_IOU) == pytest.approx(0.5, abs=1e-12)


def test_iou_must_exceed_the_threshold_strictly() -> None:
    """A detection at IoU 0.5 does not detect the pedestrian; slightly more does."""
    assert iou(PEDESTRIAN, Box(3.3, 0, 13.3, 10)) > 0.5
    assert not is_detected(adult(), [Detection(0.9, Box(10 / 3 + 1e-9, 0, 10 + 10 / 3 + 1e-9, 10))])
    assert is_detected(adult(), [Detection(0.9, Box(3.3, 0, 13.3, 10))])


def test_score_at_the_threshold_counts() -> None:
    """A score of exactly 0.5 counts; just below does not."""
    assert is_detected(adult(), [Detection(0.5, PEDESTRIAN)])
    assert not is_detected(adult(), [Detection(0.4999, PEDESTRIAN)])


def test_only_the_highest_iou_detection_is_considered() -> None:
    """A low-score detection with the best IoU hides a high-score one with a lower but sufficient IoU."""
    best_but_weak = Detection(0.3, PEDESTRIAN)
    good_enough = Detection(0.9, Box(1, 0, 11, 10))
    assert not is_detected(adult(), [good_enough, best_but_weak])


def test_ties_go_to_the_first_detection_in_file_order() -> None:
    """Two detections with the same IoU: the first one's score decides."""
    assert not is_detected(adult(), [Detection(0.3, PEDESTRIAN), Detection(0.9, PEDESTRIAN)])
    assert is_detected(adult(), [Detection(0.9, PEDESTRIAN), Detection(0.3, PEDESTRIAN)])


def test_one_detection_can_match_several_pedestrians() -> None:
    """Matching is not one-to-one: two overlapping pedestrians are both detected by one box."""
    labels = {"img": [adult(PEDESTRIAN), child(Box(1, 0, 11, 10))]}
    counts = count_groups(labels, {"img": [Detection(0.9, Box(0.5, 0, 10.5, 10))]})
    assert counts == GroupCounts(detected=(1.0, 1.0), missed=(0.0, 0.0))


def test_image_without_a_detection_file_counts_all_its_pedestrians_as_missed() -> None:
    """An image absent from the detections misses every pedestrian in it."""
    labels = {"seen": [adult()], "unseen": [adult(), child()]}
    counts = count_groups(labels, {"seen": [Detection(0.9, PEDESTRIAN)]})
    assert counts == GroupCounts(detected=(1.0, 0.0), missed=(1.0, 1.0))


def test_counts_are_averaged_over_runs_before_any_rate() -> None:
    """The mean of the runs' counts, not of their rates."""
    runs = [GroupCounts((3.0, 1.0), (1.0, 1.0)), GroupCounts((4.0, 2.0), (0.0, 0.0))]
    assert mean_counts(runs) == GroupCounts((3.5, 1.5), (0.5, 0.5))


def test_eod_is_unprivileged_minus_privileged_recall() -> None:
    """Children detected less often than adults give a negative EOD."""
    result = group_result(GroupCounts(detected=(80.0, 60.0), missed=(20.0, 40.0)))
    assert result.miss_rate == pytest.approx((0.2, 0.4), abs=1e-12)
    assert result.eod == pytest.approx(-0.2, abs=1e-12)


def test_two_proportion_z_test_worked_example() -> None:
    """80/100 against 60/100: pooled p = 0.7, z = 0.2 / sqrt(0.7 * 0.3 * 0.02) = 3.0861, two-sided p = 0.0020."""
    z = 0.2 / math.sqrt(0.7 * 0.3 * 0.02)
    assert z == pytest.approx(3.0861, abs=1e-4)
    assert two_proportion_p_value((80.0, 60.0), (100.0, 100.0)) == pytest.approx(0.002028, abs=1e-6)


def test_z_test_with_no_variance_is_nan() -> None:
    """Every pedestrian detected in both groups leaves the test undefined."""
    assert math.isnan(two_proportion_p_value((10.0, 5.0), (10.0, 5.0)))


def test_miss_rate_of_an_empty_group_is_an_error() -> None:
    """A group with no pedestrians has no miss rate."""
    with pytest.raises(ValueError, match="no pedestrians"):
        miss_rate(0.0, 0.0)
