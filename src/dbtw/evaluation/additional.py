"""Additional statistics, ours: reported beside the replication, never in place of it.

- Wilson 95 % confidence intervals for each group's detection rate, and so for its MR.
- Newcombe's hybrid score interval (his method 10) for the difference of two detection rates, the EOD.
- Holm's step-down correction of the z-test p-values within one family of tests (one table).

The one-to-one matching is `count_groups_one_to_one` in `matching.py`.
"""

import math
from statistics import NormalDist

CONFIDENCE = 0.95  # ours: the level of every interval
Z = NormalDist().inv_cdf(1 - (1 - CONFIDENCE) / 2)


def wilson_interval(successes: float, total: float) -> tuple[float, float]:
    """The Wilson score interval of a proportion successes / total, at `CONFIDENCE`.

    Raises:
        ValueError: The total is not positive, or the successes lie outside [0, total].
    """
    if total <= 0 or not 0 <= successes <= total:
        raise ValueError(f"No proportion for {successes} of {total}")
    p = successes / total
    centre = (p + Z * Z / (2 * total)) / (1 + Z * Z / total)
    half = Z / (1 + Z * Z / total) * math.sqrt(p * (1 - p) / total + Z * Z / (4 * total * total))
    return max(0.0, centre - half), min(1.0, centre + half)


def newcombe_interval(detected: tuple[float, float], total: tuple[float, float]) -> tuple[float, float]:
    """Newcombe's interval for rate[1] - rate[0], the EOD (unprivileged minus privileged detection rate).

    Built from each group's Wilson interval: with rates p and limits (l, u),
    [d - sqrt((p1 - l1)^2 + (u0 - p0)^2), d + sqrt((u1 - p1)^2 + (p0 - l0)^2)].
    """
    p0, p1 = detected[0] / total[0], detected[1] / total[1]
    l0, u0 = wilson_interval(detected[0], total[0])
    l1, u1 = wilson_interval(detected[1], total[1])
    difference = p1 - p0
    return (
        difference - math.sqrt((p1 - l1) ** 2 + (u0 - p0) ** 2),
        difference + math.sqrt((u1 - p1) ** 2 + (p0 - l0) ** 2),
    )


def holm(p_values: list[float]) -> list[float]:
    """Holm-adjusted p-values, in the input order. A NaN p-value (no test) stays NaN and does not count."""
    ranked = sorted((p, i) for i, p in enumerate(p_values) if not math.isnan(p))
    m = len(ranked)
    adjusted = [math.nan] * len(p_values)
    running = 0.0
    for rank, (p, index) in enumerate(ranked):
        running = max(running, min(1.0, (m - rank) * p))  # step-down: an adjusted value never falls
        adjusted[index] = running
    return adjusted
