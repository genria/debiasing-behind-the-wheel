"""Match labelled pedestrians to detections and count them per group, as the authors' evaluation.py does.

For each labelled pedestrian, the detection with the highest IoU in the same image is found; ties go to the first
in file order. The pedestrian is detected when that IoU is > `IOU_THRESHOLD` and that detection's score is
>= `SCORE_THRESHOLD`. Matching is not one-to-one: one detection can match several pedestrians. An image with no
detection file counts all its pedestrians as missed.
"""

from dataclasses import dataclass

from ..data.authors_files import GROUP_CODES, Box, Detection, LabelledPedestrian

IOU_THRESHOLD = 0.5  # paper §3.4; authors' evaluation.py IOU_THRES, compared with ">"
SCORE_THRESHOLD = 0.5  # authors' evaluation.py PRED_THRES, compared with ">="


@dataclass(frozen=True)
class GroupCounts:
    """Detected and missed pedestrians per group, indexed by group code (0 privileged, 1 unprivileged).

    Counts are floats because the authors average them over ten runs before computing any rate.
    """

    detected: tuple[float, float]
    missed: tuple[float, float]

    @property
    def total(self) -> tuple[float, float]:
        """Pedestrians per group."""
        return (self.detected[0] + self.missed[0], self.detected[1] + self.missed[1])


def iou(a: Box, b: Box) -> float:
    """Intersection over union, computed as the authors' `cal_iou` does (box areas taken as absolute values)."""
    inter = max(min(a.x2, b.x2) - max(a.x1, b.x1), 0.0) * max(min(a.y2, b.y2) - max(a.y1, b.y1), 0.0)
    if inter == 0:
        return 0.0
    area_a = abs((a.x2 - a.x1) * (a.y2 - a.y1))
    area_b = abs((b.x2 - b.x1) * (b.y2 - b.y1))
    return inter / (area_a + area_b - inter)


def is_detected(pedestrian: LabelledPedestrian, detections: list[Detection]) -> bool:
    """Whether the highest-IoU detection (the first, on ties) clears both thresholds."""
    best_iou = 0.0
    best_score = 0.0
    for detection in detections:
        overlap = iou(pedestrian.box, detection.box)
        if overlap > best_iou:  # strict: an equal IoU later in the file does not replace the first
            best_iou = overlap
            best_score = detection.score
    return best_iou > IOU_THRESHOLD and best_score >= SCORE_THRESHOLD


def count_groups(labels: dict[str, list[LabelledPedestrian]], detections: dict[str, list[Detection]]) -> GroupCounts:
    """Count detected and missed pedestrians per group over every labelled image.

    `labels` and `detections` are keyed by image name. An image absent from `detections` (no detection file) counts
    all its pedestrians as missed; an image present with no detections counts them the same way.
    """
    detected = [0, 0]
    missed = [0, 0]
    for image in sorted(labels):
        image_detections = detections.get(image, [])
        for pedestrian in labels[image]:
            if pedestrian.group not in GROUP_CODES:
                raise ValueError(f"Image {image}: a group code is out of range")
            if is_detected(pedestrian, image_detections):
                detected[pedestrian.group] += 1
            else:
                missed[pedestrian.group] += 1
    return GroupCounts((float(detected[0]), float(detected[1])), (float(missed[0]), float(missed[1])))


def mean_counts(runs: list[GroupCounts]) -> GroupCounts:
    """Average the counts of several runs, as the authors do before computing MR, EOD and the z-test."""
    if not runs:
        raise ValueError("No runs to average")
    n = len(runs)

    def mean(values: list[float]) -> float:
        return sum(values) / n

    return GroupCounts(
        (mean([r.detected[0] for r in runs]), mean([r.detected[1] for r in runs])),
        (mean([r.missed[0] for r in runs]), mean([r.missed[1] for r in runs])),
    )


def detection_rates(
    labels: dict[str, list[LabelledPedestrian]], runs: list[dict[str, list[Detection]]]
) -> list[tuple[int, float]]:
    """Each pedestrian's group and the share of runs that detected it, in sorted image order then file order.

    Used only for resampling within one group; the outcomes stay in memory and are never written.
    """
    outcomes: list[tuple[int, float]] = []
    for image in sorted(labels):
        for pedestrian in labels[image]:
            hits = sum(is_detected(pedestrian, run.get(image, [])) for run in runs)
            outcomes.append((pedestrian.group, hits / len(runs)))
    return outcomes


def count_groups_one_to_one(
    labels: dict[str, list[LabelledPedestrian]], detections: dict[str, list[Detection]]
) -> GroupCounts:
    """Count detected and missed pedestrians per group with one-to-one matching: an additional statistic, ours.

    In each image, the detections whose score is >= `SCORE_THRESHOLD` are taken best first (file order on equal
    scores); each matches the unmatched pedestrian of highest IoU (the first, on ties), when that IoU is
    > `IOU_THRESHOLD`. A pedestrian is detected when a detection matches it. Only the pedestrians labelled for the
    attribute take part, so a detection that belongs to an unlabelled pedestrian can match a labelled one.
    """
    detected = [0, 0]
    missed = [0, 0]
    for image in sorted(labels):
        pedestrians = labels[image]
        matched = [False] * len(pedestrians)
        ranked = sorted(
            (d for d in detections.get(image, []) if d.score >= SCORE_THRESHOLD), key=lambda d: -d.score
        )  # sorted is stable: equal scores keep file order
        for detection in ranked:
            best_index = -1
            best_iou = IOU_THRESHOLD
            for index, pedestrian in enumerate(pedestrians):
                overlap = iou(pedestrian.box, detection.box)
                if not matched[index] and overlap > best_iou:
                    best_index, best_iou = index, overlap
            if best_index >= 0:
                matched[best_index] = True
        for pedestrian, hit in zip(pedestrians, matched, strict=True):
            if pedestrian.group not in GROUP_CODES:
                raise ValueError(f"Image {image}: a group code is out of range")
            if hit:
                detected[pedestrian.group] += 1
            else:
                missed[pedestrian.group] += 1
    return GroupCounts((float(detected[0]), float(detected[1])), (float(missed[0]), float(missed[1])))
