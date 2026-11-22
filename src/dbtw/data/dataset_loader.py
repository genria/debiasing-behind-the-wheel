"""PyTorch dataset for Slownite/ChildDetectionDataset, already downloaded to disk.

Expected layout (as on the Hugging Face repo)::

    <root>/detect_child/{train,test}/images/<name>.<ext>
    <root>/detect_child/{train,test}/labels/<name>.txt

`root` can be the downloaded repo folder (the one containing `detect_child`), the `detect_child` folder itself, or
a folder directly containing `train` and `test`. Each label line is YOLO format, normalised to [0, 1]:
`class x_center y_center width height`. There is a single class, 0 = child.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler, Sampler
from nuimages import NuImages
from ..detectors import yolox
from .images import read_bgr
from .nuimages import Frame, load_frames

MIN_BOX_SIDE = 1.0  # pixels in the 640 x 640 input: smaller boxes are dropped, as the YOLOX training code does
FLIP_PROBABILITY = 0.5  # the only augmentation: mosaic and mixup are left out of this fine-tuning
TARGET_COLUMNS = 6  # class, centre x, centre y, width, height, is_child


class NuImagesDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(self, frames: Sequence[Frame], train: bool):
        """Keep the frames; `train` turns on the random horizontal flip."""
        self.frames = list(frames)
        self.train = train

    def __len__(self) -> int:
            """The number of images."""
            return len(self.frames)


    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        """One image as a (3, 640, 640) float tensor, and its targets as (people, 6): class, cx, cy, w, h, is_child."""
        frame = self.frames[index]
        image = read_bgr(frame.path)
        boxes = np.array([a.box for a in frame.annotations], dtype=np.float32).reshape(-1, 4)
        is_child = np.array([a.is_child for a in frame.annotations], dtype=np.float32)
        if self.train and float(torch.rand(1)) < FLIP_PROBABILITY:  # flip image and boxes together
            width = image.shape[1]
            image = np.ascontiguousarray(image[:, ::-1])
            boxes = np.stack([width - boxes[:, 2], boxes[:, 1], width - boxes[:, 0], boxes[:, 3]], axis=1)
        prepared = yolox.prepare(image, torch.device("cpu"))
        boxes[:, [0, 2]] = (boxes[:, [0, 2]] * prepared.scale_x).clip(0, prepared.width)
        boxes[:, [1, 3]] = (boxes[:, [1, 3]] * prepared.scale_y).clip(0, prepared.height)
        width_px, height_px = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
        keep = np.minimum(width_px, height_px) > MIN_BOX_SIDE       
        targets = np.zeros((int(keep.sum()), TARGET_COLUMNS), dtype=np.float32)
        targets[:, 0] = yolox.PERSON
        targets[:, 1] = (boxes[keep, 0] + boxes[keep, 2]) / 2
        targets[:, 2] = (boxes[keep, 1] + boxes[keep, 3]) / 2
        targets[:, 3] = width_px[keep]
        targets[:, 4] = height_px[keep]
        targets[:, 5] = is_child[keep]

        return prepared.tensor[0], torch.from_numpy(targets)


def collate(batch: Sequence[tuple[torch.Tensor, torch.Tensor]]) -> tuple[torch.Tensor, torch.Tensor]:
    """Stack images (B, 3, 640, 640) and pad targets with zero rows to (B, most people in one image, 6).

    The loss reads the zero rows as "no box", so the padding must stay at the end of each image's rows.
    """
    images = torch.stack([image for image, _ in batch])
    most = max(1, max(len(targets) for _, targets in batch))
    padded = torch.zeros((len(batch), most, TARGET_COLUMNS))
    for i, (_, targets) in enumerate(batch):
        padded[i, : len(targets)] = targets

    return images, padded

def image_sampling_weights(frames: Sequence[Frame], child_image_boost: float) -> list[float]:
    """One sampling weight per image: `child_image_boost` for an image with a child in it, 1 for the others."""
    return [child_image_boost if frame.has_child else 1.0 for frame in frames]

def make_sampler(dataset: NuImagesDataset, child_image_boost: float, seed: int) -> Sampler[int]:
    """The order in which training images are drawn each epoch.

    With a boost of 1 this is a plain shuffle (every image once per epoch), so a run with no debiasing settings is
    the control. With a larger boost it draws with replacement, children's images `child_image_boost` times as often.
    """
    generator = torch.Generator().manual_seed(seed)
    if child_image_boost == 1.0:
        return RandomSampler(dataset, generator=generator)
    weights = torch.tensor(image_sampling_weights(dataset.frames, child_image_boost), dtype=torch.double)
    return WeightedRandomSampler(weights, num_samples=len(dataset), replacement=True, generator=generator)


def make_loader(dataset: NuImagesDataset, batch_size: int, sampler: Sampler[int]) -> DataLoader[tuple[torch.Tensor, torch.Tensor]]:
    """A loader with no worker processes, so the flip draws from the seeded main-process generator."""
    return DataLoader(dataset, batch_size=batch_size, sampler=sampler, collate_fn=collate, num_workers=0)


def load_train_dataset(root: Path) -> NuImagesDataset:
    """The nuImages training split, with augmentation."""
    return NuImagesDataset(load_frames(root, "train"), train=True)

    