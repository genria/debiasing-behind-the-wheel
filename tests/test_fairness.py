"""The fairness metrics of `dbtw.evaluation.fairness`, on hand-worked synthetic images."""

import math

import pytest

from dbtw.data.authors_files import Box, Detection, LabelledPedestrian
from dbtw.evaluation.fairness import (
    DetectionOutcome,
    Outcomes,
    PedestrianOutcome,
    auroc,
    expected_calibration_error,
    group_metrics,
    height_bin_index,
    outcomes,
    roc_points,
    score_bin_index,
    standardised_rates,
    sufficiency_gap,
)
from dbtw.evaluation.matching import is_detected


def person(group: int, x: float, height: float = 30.0) -> LabelledPedestrian:
    """A 10 px wide pedestrian at x."""
    return LabelledPedestrian(group, Box(x, 0.0, x + 10.0, height))


def hit(score: float, x: float, height: float = 30.0) -> Detection:
    """A detection exactly on the pedestrian at x."""
    return Detection(score, Box(x, 0.0, x + 10.0, height))


def test_pedestrian_outcomes_follow_the_authors_matching() -> None:
    """Score = the highest-IoU detection's when IoU > 0.5; detected exactly when `is_detected` says so."""
    pedestrians = [person(0, 0), person(1, 100), person(1, 200)]
    detections = [hit(0.9, 0), Detection(0.95, Box(100, 0, 110, 12)), hit(0.4, 200)]  # IoU 0.4; a low score
    result = outcomes({"a": pedestrians}, {"a": detections})
    assert [p.score for p in result.pedestrians] == [0.9, 0.0, 0.4]
    assert [p.detected for p in result.pedestrians] == [is_detected(p, detections) for p in pedestrians]


def test_detection_outcomes_are_attributed_to_the_most_overlapped_pedestrian() -> None:
    """Correct when IoU > 0.5; a false positive takes the group it overlaps most, or none; low scores are dropped."""
    pedestrians = [person(0, 0), person(1, 100)]
    detections = [
        hit(0.9, 0),  # correct, adult
        Detection(0.8, Box(100, 0, 110, 12)),  # IoU 0.4 with the child: a false positive of the child's group
        hit(0.7, 500),  # overlaps nobody
        hit(0.3, 0),  # below the score threshold
    ]
    result = outcomes({"a": pedestrians}, {"a": detections})
    assert result.detections == [
        DetectionOutcome(0, 0.9, True),
        DetectionOutcome(1, 0.8, False),
        DetectionOutcome(None, 0.7, False),
    ]


def test_an_image_without_detections_misses_everyone_and_unlabelled_images_are_not_scored() -> None:
    """Pedestrians in an image with no detection file score 0; detections in an unlabelled image are ignored."""
    result = outcomes({"a": [person(0, 0)]}, {"b": [hit(0.9, 0)]})
    assert result.pedestrians == [PedestrianOutcome(0, 0.0, 30.0)]
    assert result.detections == []


def test_group_metrics_by_hand() -> None:
    """Two adults (one detected), one child (detected); an adult false positive and an unattributed one."""
    result = Outcomes(
        [PedestrianOutcome(0, 0.9, 30), PedestrianOutcome(0, 0.0, 30), PedestrianOutcome(1, 0.6, 30)],
        [
            DetectionOutcome(0, 0.9, True),
            DetectionOutcome(0, 0.7, False),
            DetectionOutcome(1, 0.6, True),
            DetectionOutcome(None, 0.8, False),
        ],
    )
    adults = group_metrics(result, 0)
    assert (adults.tpr, adults.fnr, adults.fpr, adults.precision) == (0.5, 0.5, 0.5, 0.5)
    assert adults.auroc == pytest.approx(0.5)  # 0.9 beats 0.7, 0.0 loses
    everyone = group_metrics(result, None)
    assert (everyone.pedestrians, everyone.detections, everyone.false_positives) == (3, 4, 2)


def test_auroc_counts_ties_as_half_and_is_undefined_without_negatives() -> None:
    """Mann-Whitney on hand-sorted lists."""
    assert auroc([0.9, 0.6], [0.6]) == pytest.approx(0.75)
    assert auroc([1.0], [0.5, 0.7]) == 1.0
    assert math.isnan(auroc([0.9], []))


def test_score_bins_cover_the_threshold_and_one() -> None:
    """0.5 opens the first bin, 1.0 closes the last; scores outside [0.5, 1] are refused."""
    assert score_bin_index(0.5) == 0
    assert score_bin_index(0.55) == 1
    assert score_bin_index(0.6) == 2  # 0.6 - 0.5 is 0.0999... in floating point
    assert score_bin_index(1.0) == 9
    with pytest.raises(ValueError):
        score_bin_index(0.49)


def test_ece_by_hand() -> None:
    """Bin [0.95, 1]: mean score 0.98, precision 0.5; bin [0.5, 0.55): mean 0.5, precision 1. ECE = (2*0.48 + 0.5)/3."""
    detections = [DetectionOutcome(0, 0.96, True), DetectionOutcome(0, 1.0, False), DetectionOutcome(0, 0.5, True)]
    assert expected_calibration_error(detections) == pytest.approx((2 * 0.48 + 0.5) / 3)


def test_sufficiency_gap_weights_shared_bins_by_their_detections() -> None:
    """Bin 9: adults 2/2 correct, children 0/1; bin 0 only adults (ignored). Gap = |0 - 1| = 1."""
    detections = [
        DetectionOutcome(0, 0.95, True),
        DetectionOutcome(0, 0.96, True),
        DetectionOutcome(1, 0.97, False),
        DetectionOutcome(0, 0.5, False),
    ]
    assert sufficiency_gap(detections) == pytest.approx(1.0)


def test_standardised_rates_remove_a_gap_that_height_explains() -> None:
    """Both groups detect every tall pedestrian and miss every short one; children are mostly short.

    The raw rates differ (adults 3/4, children 1/4) but within each height bin the groups are equal.
    """
    pedestrians = [PedestrianOutcome(0, 0.9, 120)] * 3 + [PedestrianOutcome(0, 0.0, 20)]
    pedestrians += [PedestrianOutcome(1, 0.9, 120)] + [PedestrianOutcome(1, 0.0, 20)] * 3
    privileged, unprivileged = standardised_rates(pedestrians)
    assert privileged == pytest.approx(unprivileged) == pytest.approx(0.5)
    assert height_bin_index(49.9) == 0 and height_bin_index(50.0) == 1 and height_bin_index(1e6) == 3


def test_roc_reaches_every_false_positive_at_the_threshold_and_every_pedestrian_at_zero() -> None:
    """FPR is 1 at 0.5, and TPR 1 at 0 (the misses score 0)."""
    result = Outcomes([PedestrianOutcome(0, 0.9, 30), PedestrianOutcome(0, 0.0, 30)], [DetectionOutcome(0, 0.7, False)])
    points = {threshold: (tpr, fpr) for threshold, tpr, fpr in roc_points(result, 0)}
    assert points[1.0] == (0.0, 0.0)
    assert points[0.7] == (0.5, 1.0)
    assert points[0.0] == (1.0, 1.0)
