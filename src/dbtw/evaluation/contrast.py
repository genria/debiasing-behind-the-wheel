"""The contrast partition: RMS contrast of each image with labelled pedestrians, binned into three levels.

This follows the authors' `contrast-rms.py`. Each image is read in greyscale by OpenCV, its RMS contrast is
sqrt(mean((I - mean(I))^2)), the value is written with two decimals, and the two-decimal values are cut into
`CONTRAST_LEVELS` equal-width bins as `pandas.cut(values, 3)` does: right-closed bins over [min, max], with the
lowest edge moved down by 0.1 % of the range so that the minimum falls in the first bin. Level 1 is the lowest
contrast (paper §3.3.3: a higher level means greater contrast).

OpenCV is used, not another decoder: its greyscale PNG read differs slightly from other RGB-to-grey conversions,
and with it the authors' published values are reproduced to their two decimals.
"""

from pathlib import Path

import cv2
import numpy as np

CONTRAST_LEVELS = 3  # authors' contrast-rms.py num_classes; paper Table 5
PANDAS_CUT_MARGIN = 0.001  # pandas.cut extends the lowest edge by 0.1 % of the range


def rms_contrast(image: Path) -> float:
    """RMS contrast of an image read in greyscale, as the authors' `getTheContrast` computes it.

    Raises:
        ValueError: OpenCV cannot read the file.
    """
    grey = cv2.imread(str(image), cv2.IMREAD_GRAYSCALE)
    if grey is None:
        raise ValueError(f"OpenCV cannot read {image.name}")
    mean = float(cv2.mean(grey)[0])
    return float(np.sqrt(np.mean((grey.astype(np.float64) - mean) ** 2)))


def as_written(value: float) -> float:
    """The value as the authors' contrast-level.txt stores it, and as their binning reads it back: two decimals."""
    return float(f"{value:.2f}")


def level_edges(values: list[float]) -> list[float]:
    """The bin edges `pandas.cut(values, CONTRAST_LEVELS)` uses: equal widths, the lowest edge moved down."""
    low, high = min(values), max(values)
    # numpy.linspace, as pandas.cut uses, so that an interior edge has the same floating-point value
    edges = [float(edge) for edge in np.linspace(low, high, CONTRAST_LEVELS + 1)]
    edges[0] -= (high - low) * PANDAS_CUT_MARGIN
    return edges


def contrast_levels(values: dict[str, float]) -> dict[str, int]:
    """Assign each image its level, 1 (lowest contrast) to `CONTRAST_LEVELS`, from its two-decimal value."""
    edges = level_edges(list(values.values()))
    levels: dict[str, int] = {}
    for name, value in values.items():
        # right-closed: (edge[i], edge[i + 1]]
        levels[name] = next(i for i in range(1, CONTRAST_LEVELS + 1) if value <= edges[i])
    return levels
