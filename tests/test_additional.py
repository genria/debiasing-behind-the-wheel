"""The additional statistics, ours: one-to-one matching, Wilson and Newcombe intervals, Holm's correction."""

import math

import pytest

from dbtw.data.authors_files import Box, Detection, LabelledPedestrian
from dbtw.evaluation.additional import holm, newcombe_interval, wilson_interval
from dbtw.evaluation.matching import GroupCounts, count_groups, count_groups_one_to_one

ADULT = LabelledPedestrian(0, Box(0, 0, 10, 10))
CHILD = LabelledPedestrian(1, Box(1, 0, 11, 10))  # beside the adult: IoU 9/11 with it


def test_one_detection_matches_only_one_pedestrian() -> None:
    """A detection over two pedestrians detects both under the authors' rule and one under one-to-one matching."""
    labels = {"img": [ADULT, CHILD]}
    between = {"img": [Detection(0.9, Box(0.5, 0, 10.5, 10))]}  # IoU 19/21 with each
    assert count_groups(labels, between) == GroupCounts((1.0, 1.0), (0.0, 0.0))
    assert count_groups_one_to_one(labels, between) == GroupCounts((1.0, 0.0), (0.0, 1.0))  # tie: the first


def test_the_best_detection_chooses_first() -> None:
    """Detections are taken best first, each taking its best unmatched pedestrian, so the order decides the count."""
    labels = {"img": [ADULT, CHILD]}
    near_both = Box(0.2, 0, 10.2, 10)  # IoU 0.96 with the adult, 0.85 with the child
    adult_only = Box(-3, 0, 7, 10)  # IoU 0.54 with the adult, 0.43 with the child
    near_both_first = {"img": [Detection(0.6, adult_only), Detection(0.8, near_both)]}
    assert count_groups_one_to_one(labels, near_both_first) == GroupCounts((1.0, 0.0), (0.0, 1.0))
    adult_only_first = {"img": [Detection(0.8, adult_only), Detection(0.6, near_both)]}
    assert count_groups_one_to_one(labels, adult_only_first) == GroupCounts((1.0, 1.0), (0.0, 0.0))


def test_one_to_one_keeps_the_papers_thresholds() -> None:
    """A score of exactly 0.5 counts, a lower one does not; an IoU of exactly 0.5 does not count."""
    labels = {"img": [ADULT]}
    assert count_groups_one_to_one(labels, {"img": [Detection(0.5, Box(0, 0, 10, 10))]}).detected == (1.0, 0.0)
    assert count_groups_one_to_one(labels, {"img": [Detection(0.4999, Box(0, 0, 10, 10))]}).detected == (0.0, 0.0)
    half = Detection(0.9, Box(10 / 3, 0, 10 + 10 / 3, 10))  # IoU exactly 0.5
    assert count_groups_one_to_one(labels, {"img": [half]}).detected == (0.0, 0.0)
    assert count_groups_one_to_one(labels, {}).missed == (1.0, 0.0)  # no detection file


def test_wilson_interval_of_eight_in_ten() -> None:
    """The textbook Wilson 95 % interval of 8/10 is 0.4902 to 0.9433."""
    low, high = wilson_interval(8, 10)
    assert (low, high) == pytest.approx((0.4902, 0.9433), abs=1e-4)
    assert wilson_interval(0, 10)[0] == pytest.approx(0.0, abs=1e-12)
    assert wilson_interval(10, 10)[1] == pytest.approx(1.0, abs=1e-12)


def test_newcombe_interval_matches_his_worked_example() -> None:
    """Newcombe (1998), method 10, for 56/70 - 48/80: 0.0524 to 0.3339. The EOD is rate[1] - rate[0]."""
    assert newcombe_interval((48, 56), (80, 70)) == pytest.approx((0.0524, 0.3339), abs=1e-4)


def test_holm_steps_down_and_skips_missing_tests() -> None:
    """Sorted p-values times m, m-1, ...; an adjusted value never falls below the one before it; NaN stays NaN."""
    adjusted = holm([0.01, 0.04, 0.03, math.nan])
    assert adjusted[:3] == pytest.approx([0.03, 0.06, 0.06], abs=1e-12)
    assert math.isnan(adjusted[3])
    assert holm([0.6, 0.7]) == [1.0, 1.0]
