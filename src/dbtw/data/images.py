"""Read the test images: the boundary module for image files.

The authors' test images are PNG files in one folder per dataset (`overall/overall/<dataset>/`). They are read
with OpenCV in colour, as BGR `uint8`, which is how MMDetection's `LoadImageFromFile` reads them.
"""

from pathlib import Path

import cv2
import numpy as np


def image_paths(folder: Path) -> list[Path]:
    """The PNG images in a folder, sorted by name.

    Raises:
        FileNotFoundError: The folder does not exist.
    """
    if not folder.is_dir():
        raise FileNotFoundError(f"Image folder not found: {folder}")
    return sorted(folder.glob("*.png"))


def read_bgr(path: Path) -> np.ndarray:
    """Read an image as (H, W, 3) uint8, channels in BGR order.

    Raises:
        ValueError: OpenCV cannot read the file.
    """
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"OpenCV cannot read {path.name}")
    return image
