"""Read nuImages: the boundary module for the nuImages devkit (DEBIASING ADDITION).

The devkit is untyped, so this is the one place that touches it. It returns plain typed values (`Frame`,
`Annotation`) that the rest of the code, and the tests, use without the devkit or the dataset.

nuImages has no age attribute. Its pedestrian categories are the only age signal, so the age groups below are a
PROXY: "child" is `human.pedestrian.child` and `human.pedestrian.stroller`; every other person category is "adult".
The stroller and the wheelchair and personal-mobility categories are not strictly children or adults. Edit the two
tuples to change the proxy; the method differences in the README name it.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

# What counts as a person in nuImages, and which of those count as "child". Edit here to change the proxy.
CHILD_CATEGORIES = ("human.pedestrian.child", "human.pedestrian.stroller")
ADULT_CATEGORIES = (
    "human.pedestrian.adult",
    "human.pedestrian.construction_worker",
    "human.pedestrian.personal_mobility",
    "human.pedestrian.police_officer",
    "human.pedestrian.wheelchair",
)


@dataclass(frozen=True)
class Annotation:
    """One person in one image.

    Attributes:
        box: Left, top, right, bottom in pixels of the original image.
        is_child: Whether the category is in `CHILD_CATEGORIES`.
    """

    box: tuple[float, float, float, float]
    is_child: bool


@dataclass(frozen=True)
class Frame:
    """One image and the people annotated in it."""

    path: Path
    annotations: tuple[Annotation, ...]

    @property
    def has_child(self) -> bool:
        """Whether any annotated person in the image is a child (the sampler boosts these images)."""
        return any(a.is_child for a in self.annotations)


def load_frames(root: Path, split: str) -> list[Frame]:
    """The key frames of a nuImages split that show at least one person, sorted by file name.

    Args:
        root: The nuImages folder (holding `samples/`, `v1.0-train/` and so on).
        split: "train" or "val". Only "train" is used for training: the official training split, as the README rules.

    Raises:
        FileNotFoundError: `root` does not exist.
    """
    if not root.is_dir():
        raise FileNotFoundError(f"nuImages folder not found: {root}")
    from nuimages import NuImages  # imported here so the rest of the package works without the devkit installed

    nuim: Any = NuImages(dataroot=str(root), version=f"v1.0-{split}", verbose=False, lazy=True)
    names: dict[str, str] = {c["token"]: c["name"] for c in nuim.category}
    people = set(CHILD_CATEGORIES) | set(ADULT_CATEGORIES)
    by_image: dict[str, list[Annotation]] = {}
    for ann in nuim.object_ann:
        name = names[ann["category_token"]]
        if name not in people:
            continue
        left, top, right, bottom = (float(v) for v in ann["bbox"])
        by_image.setdefault(ann["sample_data_token"], []).append(Annotation((left, top, right, bottom), name in CHILD_CATEGORIES))
    frames = [
        Frame(root / sd["filename"], tuple(by_image[sd["token"]]))
        for sd in nuim.sample_data
        if sd["is_key_frame"] and sd["token"] in by_image
    ]
    return sorted(frames, key=lambda f: f.path)
