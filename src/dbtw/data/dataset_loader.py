"""PyTorch dataset for Slownite/ChildDetectionDataset, already downloaded to disk.

Expected layout (as on the Hugging Face repo)::

    <root>/detect_child/{train,test}/images/<name>.<ext>
    <root>/detect_child/{train,test}/labels/<name>.txt

`root` can be the downloaded repo folder (the one containing `detect_child`), the `detect_child` folder itself, or
a folder directly containing `train` and `test`. Each label line is YOLO format, normalised to [0, 1]:
`class x_center y_center width height`. There is a single class, 0 = child.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from nuimages import NuImages

class NuImagesDataset(Dataset):
    def __init__(self, root: str | Path, split: str, preproc: bool):
        self.root = Path(root)
        self.nuim = NuImages(
            dataroot=str(root),
            version=f"v1.0-{split}",
            lazy=True
        )

        self.preproc = preproc
        self.classes = [
            "human.pedestrian.adult",
            "human.pedestrian.child",
            "human.pedestrian.construction_worker",
            "human.pedestrian.personal_mobility",
            "human.pedestrian.police_officer",
            "human.pedestrian.stroller",
            "human.pedestrian.wheelchair",
        ]
        self.class_to_id = {name: idx for idx, name in enumerate(self.classes)}


        self.samples = []
        self.anns_per_img = {}
        for ann in self.nuim.object_ann:
            self.anns_per_img.setdefault(ann["sample_data_token"], []).append(ann)

        for sample in self.nuim.sample_data:
            if sample['is_key_frame'] is False:
                continue

            token = sample['token']
            if token not in self.anns_per_img:
                continue

            self.samples.append(sample)


    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]

        image_path = self.root / sample["filename"]

        image = cv2.imread(str(image_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        h, w = image.shape[:2]

        targets = []
        for ann in self.anns_per_img[samples["token"]]:
            category = self.nuim.get("category", ann["category_token"])

            name = category["name"]

            if name not in self.classes:
                continue

            xmin, ymin, xmax, ymax = ann["bbox"]

            targets.append([xmin, ymin, xmax, ymax, self.class_to_id[name]])
            targets = nq.array(targets, dtype=np.float32)

        if self.preproc:
            pass

        return image, targets