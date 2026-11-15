"""Miss rate, EOD and the two-proportion z-test, computed from per-group counts as the authors' evaluation.py does."""

import math
from dataclasses import dataclass

from .matching import GroupCounts

SIGNIFICANCE_LEVEL = 0.05  # paper §3.4: a difference is significant at p < 0.05, with no multiple-comparison correction


@dataclass(frozen=True)
class GroupResult:
    """Miss rates per group, the EOD between them, and the z-test's p-value.

    Index 0 is the privileged group (male, adult, light skin), index 1 the unprivileged.
    """

    counts: GroupCounts
    miss_rate: tuple[float, float]
    eod: float
    p_value: float


def miss_rate(detected: float, total: float) -> float:
    """MR = 1 - TP / (TP + FN)."""
    if total <= 0:
        raise ValueError("A group with no pedestrians has no miss rate")
    return 1.0 - detected / total


def two_proportion_p_value(detected: tuple[float, float], total: tuple[float, float]) -> float:
    """Two-sided p-value of the pooled two-proportion z-test.

    The same statistic as statsmodels' `proportions_ztest(count, nobs, alternative="two-sided")`, which the authors
    call: z = (p0 - p1) / sqrt(p (1 - p) (1/n0 + 1/n1)), p the pooled proportion, and p = 2 (1 - Phi(|z|)).
    """
    # Deviation D3: computed here, from the formula statsmodels uses, instead of calling statsmodels.
    p0, p1 = detected[0] / total[0], detected[1] / total[1]
    pooled = (detected[0] + detected[1]) / (total[0] + total[1])
    variance = pooled * (1 - pooled) * (1 / total[0] + 1 / total[1])
    if variance == 0:
        return math.nan  # every pedestrian detected, or none: statsmodels divides by zero here too
    z = (p0 - p1) / math.sqrt(variance)
    return math.erfc(abs(z) / math.sqrt(2))


def group_result(counts: GroupCounts) -> GroupResult:
    """Compute MR per group, EOD = TPR(unprivileged) - TPR(privileged) and the z-test from one set of counts."""
    total = counts.total
    rates = (miss_rate(counts.detected[0], total[0]), miss_rate(counts.detected[1], total[1]))
    eod = counts.detected[1] / total[1] - counts.detected[0] / total[0]  # authors' evaluation.py: recall[1] - recall[0]
    return GroupResult(counts, rates, eod, two_proportion_p_value(counts.detected, total))
