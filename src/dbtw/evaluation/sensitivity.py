"""Table 11: the age gap when the adults are randomly subsampled and the children kept whole (paper §5.2).

The paper samples adults at 80, 60, 40 and 20 % of their number and states no seed, so its draws cannot be
repeated. Each proportion is drawn `DRAWS` times from one recorded seed, and the range of the adult MR and the EOD
over the draws is reported (Deviation D2). Pedestrians are pooled over the four datasets, as in Table 7, and each
adult counts by the share of the ten runs that detected it, so a draw's adult MR is the mean of its adults' miss
shares. With one run, as ours, that share is 0 or 1.
"""

import random
from dataclasses import dataclass
from pathlib import Path

from ..data.authors_files import read_label_folder
from .matching import GroupCounts, detection_rates
from .metrics import SIGNIFICANCE_LEVEL, group_result
from .tables import DATASETS, DETECTORS, DetectionSource

ADULT_PROPORTIONS = (0.8, 0.6, 0.4, 0.2)  # paper §5.2
DRAWS = 1000
SEED = 20250301  # Deviation D2: our seed; the paper states none


@dataclass(frozen=True)
class SensitivityRow:
    """One detector at one adult proportion: the child MR and the range of the adult MR and EOD over the draws."""

    detector: str
    proportion: float
    child_mr: float
    adult_mr_min: float
    adult_mr_max: float
    eod_min: float
    eod_max: float
    significant_share: float  # share of draws whose z-test gives p < SIGNIFICANCE_LEVEL


def subsample_rows(
    detector: str, outcomes: list[tuple[int, float]], rng: random.Random, draws: int = DRAWS
) -> list[SensitivityRow]:
    """Draw adult subsamples at each proportion from one detector's per-pedestrian detection shares."""
    adults = [share for group, share in outcomes if group == 0]
    children = [share for group, share in outcomes if group == 1]
    child_detected = sum(children)
    rows: list[SensitivityRow] = []
    for proportion in ADULT_PROPORTIONS:
        size = round(proportion * len(adults))
        adult_mrs: list[float] = []
        eods: list[float] = []
        significant = 0
        for _ in range(draws):
            detected = sum(rng.sample(adults, size))
            counts = GroupCounts((detected, child_detected), (size - detected, len(children) - child_detected))
            result = group_result(counts)
            adult_mrs.append(result.miss_rate[0])
            eods.append(result.eod)
            significant += result.p_value < SIGNIFICANCE_LEVEL
        rows.append(
            SensitivityRow(
                detector,
                proportion,
                1 - child_detected / len(children),
                min(adult_mrs),
                max(adult_mrs),
                min(eods),
                max(eods),
                significant / draws,
            )
        )
    return rows


def table11(
    labels_root: Path, detections: DetectionSource, detectors: tuple[str, ...] = DETECTORS, draws: int = DRAWS
) -> list[SensitivityRow]:
    """Table 11 from the authors' RQ1 age labels, one seeded generator for all detectors.

    `detections` is called with each dataset in `DATASETS`.
    """
    gt = labels_root / "RQ1_overall" / "GT"
    labels = {dataset: read_label_folder(gt / dataset / "age") for dataset in DATASETS}
    rng = random.Random(SEED)
    rows: list[SensitivityRow] = []
    for detector in detectors:
        outcomes: list[tuple[int, float]] = []
        for dataset in DATASETS:
            outcomes += detection_rates(labels[dataset], detections(dataset, detector))
        rows += subsample_rows(detector, outcomes, rng, draws)
    return rows
