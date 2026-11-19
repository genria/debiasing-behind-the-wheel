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
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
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
        self.adult_classes = [
            "human.pedestrian.adult",
            "human.pedestrian.construction_worker",
            "human.pedestrian.personal_mobility",
            "human.pedestrian.police_officer",
            "human.pedestrian.wheelchair",
        ]
        self.child_classes = [
            "human.pedestrian.child",
            "human.pedestrian.stroller",
        ]
        adult_class_to_id = {name_a: 0 for name_a in self.adult_classes}
        child_class_to_id = {name_c: 1 for name_c in self.child_classes}
        self.class_to_id = adult_class_to_id | child_class_to_id

        # Build a lookup table for category tokens
        category_lookup = {
            cat["token"]: cat["name"]
            for cat in self.nuim.category
        }

        self.samples = []
        self.anns_per_img = {}

        # Keep only annotations belonging to the desired classes
        for ann in self.nuim.object_ann:
            class_name = category_lookup[ann["category_token"]]

            if class_name not in self.class_to_id:
                continue

            self.anns_per_img.setdefault(ann["sample_data_token"], []).append(ann)

        # Keep only keyframes with at least one desired annotation
        for sample in self.nuim.sample_data:

            if not sample["is_key_frame"]:
                continue

            token = sample["token"]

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

        bboxes, classes = [], []
        print(sample["token"])
        for ann in self.anns_per_img[sample["token"]]:
            category = self.nuim.get("category", ann["category_token"])

            name = category["name"]

            if name not in self.class_to_id.keys():
                continue

            xmin, ymin, xmax, ymax = ann["bbox"]

            bboxes.append([xmin, ymin, xmax, ymax])
            classes.append(self.class_to_id[name])

        bboxes = np.array(bboxes)
        classes = np.array(classes)
        targets = self._convert_labels(classes, bboxes)
        
        if self.preproc:
            pass

        return image, targets

    def get_weighted_sampler(self):
        
        num_adults = 0
        num_childs = 0
        for sample in self.samples:
            for ann in self.anns_per_img[sample["token"]]:
                category = self.nuim.get("category", ann["category_token"])
                name = category["name"]

                if name in self.adult_classes: num_adults += 1
                if name in self.child_classes: num_childs += 1

        class_weights = {
            0: 1.0 / num_adults,
            1: 1.0 / num_childs
        }

        sample_weights = torch.tensor(
            [class_weights[label] for label in self.labels],
            dtype=torch.float
        )

        return WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True
        )

    def _convert_labels(self, classes, bboxes):
        w, h = bboxes[:, 2] - bboxes[:, 0], bboxes[:, 3] - bboxes[:, 1]
        keep = np.minimum(w, h) > 1
        boxes, w, h, classes = bboxes[keep], w[keep], h[keep], classes[keep]

        order = np.argsort(-(w*h))
        labels = torch.zeros(len(order), 5)
        labels[:, 0] = torch.from_numpy(classes[order])
        labels[:, 1] = torch.from_numpy((boxes[order, 0] + boxes[order, 2]) / 2)
        labels[:, 2] = torch.from_numpy((boxes[order, 1] + boxes[order, 3]) / 2)
        labels[:, 3] = torch.from_numpy(w[order])
        labels[:, 4] = torch.from_numpy(h[order])

        return labels
        