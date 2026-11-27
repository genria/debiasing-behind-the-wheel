"""Group fairness metrics for comparing detectors: ours, beyond the paper's MR and EOD.

Pedestrian detection has labelled pedestrians and detections, but no labelled negatives. The metrics therefore use
two units of analysis:

- **Pedestrian level.** Every labelled pedestrian is a positive. Its score is the score of its highest-IoU detection
  (the first, on ties) when that IoU is > `IOU_THRESHOLD`, else 0. It is detected when that score is
  >= `SCORE_THRESHOLD`: exactly the authors' rule (`matching.is_detected`).
- **Detection level.** Every detection with a score >= `SCORE_THRESHOLD` in a labelled image. It is correct when its
  IoU with some labelled pedestrian is > `IOU_THRESHOLD`. It belongs to the group of the labelled pedestrian it
  overlaps most (IoU > 0, the first on ties); a detection that overlaps no labelled pedestrian belongs to no group
  and counts only in the "all" rows. An incorrect detection is a false positive.

From these, per group (index 0 privileged, 1 unprivileged, as `GROUP_CODES`):

- TPR = detected / pedestrians and FNR = 1 - TPR (the MR).
- Demographic parity compares the detection rate P(detected | group). Every unit is a positive, so it equals the TPR.
- Conditional statistical parity compares P(detected | group, height bin) (`HEIGHT_BINS`): each group's rate is
  standardised to the pooled height distribution of the two groups, over the bins both groups occupy.
- Equal opportunity compares TPRs; equalised odds takes the larger absolute gap of TPR and FPR.
- FPR = false positives of the group per labelled pedestrian of the group. A detector has no true negatives, so
  this is a rate per pedestrian, not a proportion.
- Predictive parity compares precision = correct / detections of the group.
- Sufficiency compares precision within each score bin (`SCORE_BINS` over [`SCORE_THRESHOLD`, 1]): the gap is the
  mean absolute difference of the two groups' per-bin precision, weighted by the bins' pooled detection counts.
- AUROC: the probability that a pedestrian of the group scores higher than a false positive of the group (ties count
  half); missed pedestrians score 0.
- ECE: over the group's detections, the count-weighted mean of |precision - mean score| per score bin.

The per-pedestrian and per-detection outcomes stay in memory and are never written; only aggregates leave this module.
"""

import math
from bisect import bisect_left, bisect_right
from dataclasses import dataclass

from ..data.authors_files import GROUP_CODES, Detection, LabelledPedestrian
from .matching import IOU_THRESHOLD, SCORE_THRESHOLD, iou

SCORE_BINS = 10  # ours: equal-width score bins over [SCORE_THRESHOLD, 1] for reliability, ECE and sufficiency
HEIGHT_BINS = (0.0, 50.0, 100.0, 200.0, math.inf)  # ours: box height in pixels, the conditioning factor of CSP
ROC_THRESHOLDS = tuple(round(1.0 - k / 100, 2) for k in range(51)) + (0.0,)  # 1.00 ... 0.50, then 0 (the misses)


@dataclass(frozen=True)
class PedestrianOutcome:
    """One labelled pedestrian: its group, its score (0 when unmatched) and its box height in pixels."""

    group: int
    score: float
    height: float

    @property
    def detected(self) -> bool:
        """Whether its matched detection clears `SCORE_THRESHOLD`."""
        return self.score >= SCORE_THRESHOLD


@dataclass(frozen=True)
class DetectionOutcome:
    """A detection at or above `SCORE_THRESHOLD`: its group (None if it overlaps no pedestrian), score, correctness."""

    group: int | None
    score: float
    correct: bool


@dataclass(frozen=True)
class Outcomes:
    """The outcomes of one detector on one labelled set of images."""

    pedestrians: list[PedestrianOutcome]
    detections: list[DetectionOutcome]


@dataclass(frozen=True)
class ScoreBin:
    """Detections whose score lies in [low, high) (the last bin includes 1)."""

    low: float
    high: float
    count: int
    correct: int
    score_sum: float

    @property
    def precision(self) -> float:
        """Share of the bin's detections that are correct; NaN for an empty bin."""
        return self.correct / self.count if self.count else math.nan

    @property
    def mean_score(self) -> float:
        """Mean score of the bin's detections; NaN for an empty bin."""
        return self.score_sum / self.count if self.count else math.nan


@dataclass(frozen=True)
class GroupMetrics:
    """The per-group metrics of the module docstring."""

    pedestrians: int
    detected: int
    detections: int
    correct: int
    auroc: float
    ece: float

    @property
    def false_positives(self) -> int:
        """Incorrect detections of the group."""
        return self.detections - self.correct

    @property
    def tpr(self) -> float:
        """Detected / pedestrians; NaN for a group with no pedestrians."""
        return self.detected / self.pedestrians if self.pedestrians else math.nan

    @property
    def fnr(self) -> float:
        """1 - TPR, the miss rate."""
        return 1.0 - self.tpr

    @property
    def fpr(self) -> float:
        """False positives per labelled pedestrian of the group."""
        return self.false_positives / self.pedestrians if self.pedestrians else math.nan

    @property
    def precision(self) -> float:
        """Correct / detections; NaN for a group with no detections."""
        return self.correct / self.detections if self.detections else math.nan


def outcomes(labels: dict[str, list[LabelledPedestrian]], detections: dict[str, list[Detection]]) -> Outcomes:
    """Match every labelled image's pedestrians and detections, in sorted image order.

    Images without a label file are not scored. An image without a detection file has no detections.

    Raises:
        ValueError: A group code is out of range.
    """
    pedestrian_outcomes: list[PedestrianOutcome] = []
    detection_outcomes: list[DetectionOutcome] = []
    for image in sorted(labels):
        pedestrians = labels[image]
        image_detections = detections.get(image, [])
        for pedestrian in pedestrians:
            if pedestrian.group not in GROUP_CODES:
                raise ValueError(f"Image {image}: a group code is out of range")
            best_iou = 0.0
            best_score = 0.0
            for detection in image_detections:
                overlap = iou(pedestrian.box, detection.box)
                if overlap > best_iou:  # strict, as matching.is_detected: the first wins a tie
                    best_iou, best_score = overlap, detection.score
            score = best_score if best_iou > IOU_THRESHOLD else 0.0
            pedestrian_outcomes.append(
                PedestrianOutcome(pedestrian.group, score, pedestrian.box.y2 - pedestrian.box.y1)
            )
        for detection in image_detections:
            if detection.score < SCORE_THRESHOLD:
                continue
            best_iou = 0.0
            best_group: int | None = None
            for pedestrian in pedestrians:
                overlap = iou(pedestrian.box, detection.box)
                if overlap > best_iou:
                    best_iou, best_group = overlap, pedestrian.group
            detection_outcomes.append(DetectionOutcome(best_group, detection.score, best_iou > IOU_THRESHOLD))
    return Outcomes(pedestrian_outcomes, detection_outcomes)


def pooled(parts: list[Outcomes]) -> Outcomes:
    """Several sets of outcomes as one, as if their images were one set."""
    return Outcomes([p for part in parts for p in part.pedestrians], [d for part in parts for d in part.detections])


def auroc(positives: list[float], negatives: list[float]) -> float:
    """P(positive score > negative score) + P(equal) / 2, the Mann-Whitney AUROC; NaN when either list is empty."""
    if not positives or not negatives:
        return math.nan
    ranked = sorted(negatives)
    wins = 0.0
    for score in positives:
        below = bisect_left(ranked, score)
        ties = bisect_right(ranked, score) - below
        wins += below + ties / 2
    return wins / (len(positives) * len(negatives))


def score_bin_index(score: float) -> int:
    """The bin of a score in [SCORE_THRESHOLD, 1]: equal widths, 1 in the last bin.

    Raises:
        ValueError: The score lies outside [SCORE_THRESHOLD, 1].
    """
    if not SCORE_THRESHOLD <= score <= 1.0:
        raise ValueError(f"Score {score} outside [{SCORE_THRESHOLD}, 1]")
    position = round((score - SCORE_THRESHOLD) / (1.0 - SCORE_THRESHOLD) * SCORE_BINS, 9)  # 0.6 - 0.5 is 0.0999...
    return min(math.floor(position), SCORE_BINS - 1)


def score_bins(detections: list[DetectionOutcome]) -> list[ScoreBin]:
    """The detections counted per score bin, every bin listed."""
    counts = [0] * SCORE_BINS
    correct = [0] * SCORE_BINS
    sums = [0.0] * SCORE_BINS
    for detection in detections:
        index = score_bin_index(detection.score)
        counts[index] += 1
        correct[index] += detection.correct
        sums[index] += detection.score
    width = (1.0 - SCORE_THRESHOLD) / SCORE_BINS
    return [
        ScoreBin(SCORE_THRESHOLD + k * width, SCORE_THRESHOLD + (k + 1) * width, counts[k], correct[k], sums[k])
        for k in range(SCORE_BINS)
    ]


def expected_calibration_error(detections: list[DetectionOutcome]) -> float:
    """ECE over `score_bins`; NaN when there are no detections."""
    if not detections:
        return math.nan
    bins = [b for b in score_bins(detections) if b.count]
    return sum(b.count * abs(b.precision - b.mean_score) for b in bins) / len(detections)


def group_metrics(result: Outcomes, group: int | None) -> GroupMetrics:
    """The metrics of one group, or of every pedestrian and detection when `group` is None."""
    pedestrians = [p for p in result.pedestrians if group is None or p.group == group]
    detections = [d for d in result.detections if group is None or d.group == group]
    return GroupMetrics(
        pedestrians=len(pedestrians),
        detected=sum(p.detected for p in pedestrians),
        detections=len(detections),
        correct=sum(d.correct for d in detections),
        auroc=auroc([p.score for p in pedestrians], [d.score for d in detections if not d.correct]),
        ece=expected_calibration_error(detections),
    )


def height_bin_index(height: float) -> int:
    """The `HEIGHT_BINS` bin, [low, high), of a box height."""
    return next(k for k in range(len(HEIGHT_BINS) - 1) if height < HEIGHT_BINS[k + 1])


def height_bin_counts(pedestrians: list[PedestrianOutcome], group: int) -> list[tuple[int, int]]:
    """(pedestrians, detected) of one group per height bin."""
    counts = [[0, 0] for _ in range(len(HEIGHT_BINS) - 1)]
    for pedestrian in pedestrians:
        if pedestrian.group == group:
            index = height_bin_index(pedestrian.height)
            counts[index][0] += 1
            counts[index][1] += pedestrian.detected
    return [(total, detected) for total, detected in counts]


def standardised_rates(pedestrians: list[PedestrianOutcome]) -> tuple[float, float]:
    """Each group's detection rate standardised to the pooled height distribution, over bins both groups occupy.

    Returns NaN for both when no bin holds pedestrians of both groups.
    """
    by_group = [height_bin_counts(pedestrians, group) for group in GROUP_CODES]
    shared = [k for k in range(len(HEIGHT_BINS) - 1) if all(counts[k][0] for counts in by_group)]
    weight_total = sum(by_group[0][k][0] + by_group[1][k][0] for k in shared)
    if not weight_total:
        return math.nan, math.nan
    rates = [
        sum((by_group[0][k][0] + by_group[1][k][0]) * counts[k][1] / counts[k][0] for k in shared) / weight_total
        for counts in by_group
    ]
    return rates[0], rates[1]


def sufficiency_gap(detections: list[DetectionOutcome]) -> float:
    """Weighted mean absolute precision difference between the groups over score bins both groups occupy."""
    by_group = [score_bins([d for d in detections if d.group == group]) for group in GROUP_CODES]
    shared = [k for k in range(SCORE_BINS) if by_group[0][k].count and by_group[1][k].count]
    weight_total = sum(by_group[0][k].count + by_group[1][k].count for k in shared)
    if not weight_total:
        return math.nan
    return (
        sum(
            (by_group[0][k].count + by_group[1][k].count) * abs(by_group[1][k].precision - by_group[0][k].precision)
            for k in shared
        )
        / weight_total
    )


def roc_points(result: Outcomes, group: int) -> list[tuple[float, float, float]]:
    """(threshold, TPR, FPR) at each of `ROC_THRESHOLDS` for one group.

    TPR is the share of the group's pedestrians scoring >= the threshold; FPR the share of the group's false positives
    scoring >= it. Every false positive scores >= `SCORE_THRESHOLD`, so FPR reaches 1 at that threshold.
    """
    positives = [p.score for p in result.pedestrians if p.group == group]
    negatives = [d.score for d in result.detections if d.group == group and not d.correct]

    def share(scores: list[float], threshold: float) -> float:
        return sum(s >= threshold for s in scores) / len(scores) if scores else math.nan

    return [(t, share(positives, t), share(negatives, t)) for t in ROC_THRESHOLDS]
