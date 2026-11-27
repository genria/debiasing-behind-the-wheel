"""PyTorch dataset for Slownite/ChildDetectionDataset, already downloaded to disk.

Expected layout (as on the Hugging Face repo)::

    <root>/detect_child/{train,test}/images/<name>.<ext>
    <root>/detect_child/{train,test}/labels/<name>.txt

`root` can be the downloaded repo folder (the one containing `detect_child`), the `detect_child` folder itself, or
a folder directly containing `train` and `test`. Each label line is YOLO format, normalised to [0, 1]:
`class x_center y_center width height`. There is a single class, 0 = child.
"""

# new
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import csv
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from nuimages import NuImages

class NuImagesDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        split: str,
        return_group: bool = False,
        person_only: bool = False,
        age_debiasing: bool = False,
    ):
        self.root = Path(root)
        self.age_debiasing = age_debiasing
        label_file = self.root / f"{split}_label_inspection.csv"

        self.day_night_labels = {}
        if label_file.exists():  # only the (commented-out) day/night sampler reads these labels
            with open(label_file, newline="", encoding="utf-8-sig") as f:
                self.day_night_labels = {
                     row["filename"].replace("\\", "/"): row["label"]
                     for row in csv.DictReader(f)
             }

        if return_group and not self.day_night_labels:
            raise ValueError(
                f"Day/night labels missing: {label_file}"
            )
        self.nuim = NuImages(
            dataroot=str(root),
            version=f"v1.0-{split}",
            lazy=True
        )

        self.person_only = person_only
        self.return_group = return_group

        self.group_to_id = {"day": 0, "night": 1}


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

        image, scale = self.preproc_image(image_path)

        bboxes, classes, is_child = [], [], []
        for ann in self.anns_per_img[sample["token"]]:
            category = self.nuim.get("category", ann["category_token"])

            name = category["name"]

            if name not in self.class_to_id.keys():
                continue
            if self.age_debiasing and name in self.child_classes:
                is_child.append(True)
            elif self.age_debiasing and name in self.adult_classes:
                is_child.append(False)

            xmin, ymin, xmax, ymax = ann["bbox"]

            bboxes.append([xmin, ymin, xmax, ymax])
            classes.append(self.class_to_id[name])

        bboxes = np.array(bboxes)
        classes = np.array(classes)
        is_child = np.array(is_child)
        targets = self._convert_labels(classes, bboxes, is_child)
        # Scale bounding boxes
        targets[:, 1:5] *= scale


        #  to detect pedestrians map adult & child to COCO person(0)
        if self.person_only and targets.numel() > 0:
            targets[:, 0] = 0

            
        if self.return_group:
                        filename = sample["filename"].replace("\\", "/")

                        label = self.day_night_labels.get(filename)

                        if label not in self.group_to_id:
                                raise ValueError(
                                        f"Invalid day/night label for {filename}: {label}"
                )

                        group_id = self.group_to_id[label]

                        return image, targets, group_id

        return image, targets
      

    def preproc_image(self, image_path: str):
        input_size = 640
        image = cv2.imread(str(image_path))

        if image is None:
            raise FileNotFoundError(
                f"Cannot load image: {image_path}"
            )

        h, w = image.shape[:2]

        scale = min(input_size / h, input_size / w)

        new_h = int(h * scale)
        new_w = int(w * scale)

        resized = cv2.resize(
            image,
            (new_w, new_h),
            interpolation=cv2.INTER_LINEAR
        )

        padded = np.full(
            (input_size, input_size, 3),
            114,
            dtype=np.uint8
        )

        padded[:new_h, :new_w] = resized

        image = torch.from_numpy(
            padded.transpose(2, 0, 1).copy()
        ).float()

        return image, scale
  
    
    def get_weighted_sampler(self):
        num_adults = 0
        num_children = 0
        sample_classes = []

        for sample in self.samples:
            classes = set()

            for ann in self.anns_per_img[sample["token"]]:
                name = self.nuim.get(
                    "category", ann["category_token"]
                )["name"]

                if name in self.adult_classes:
                    num_adults += 1
                    classes.add(0)

                if name in self.child_classes:
                    num_children += 1
                    classes.add(1)

            sample_classes.append(classes)

        class_weights = {
            0: 1.0 / max(num_adults, 1),
            1: 1.0 / max(num_children, 1),
        }

        sample_weights = torch.tensor(
            [
                max(class_weights[c] for c in classes)
                for classes in sample_classes
            ],
            dtype=torch.float,
        )

        return WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True,
        )

    
    #def get_day_night_sampler(self):
        # labels = [
            # self.day_night_labels[
                # sample["filename"].replace("\\", "/")
            # ]
           #  for sample in self.samples
         #]

       #  counts = {
         #    "day": labels.count("day"),
           #  "night": labels.count("night"),
       #  }

       #  if counts["day"] == 0 or counts["night"] == 0:
           #  raise ValueError("Both day and night images are required.")

        # sample_weights = torch.tensor(
          #  [1.0 / counts[label] for label in labels],
          # dtype=torch.double,
       # )

      #  return WeightedRandomSampler(
          #  weights=sample_weights,
          #  num_samples=len(self.samples),
          #  replacement=True,
       # ) 


    def _convert_labels(self, classes, bboxes, is_child):
        w, h = bboxes[:, 2] - bboxes[:, 0], bboxes[:, 3] - bboxes[:, 1]
        keep = np.minimum(w, h) > 1
        boxes, w, h, classes = bboxes[keep], w[keep], h[keep], classes[keep]
        if self.age_debiasing:  # is_child is empty otherwise
            is_child = is_child[keep]

        order = np.argsort(-(w*h))
        labels = torch.zeros(len(order), 6)
        labels[:, 0] = torch.from_numpy(classes[order])
        labels[:, 1] = torch.from_numpy((boxes[order, 0] + boxes[order, 2]) / 2)
        labels[:, 2] = torch.from_numpy((boxes[order, 1] + boxes[order, 3]) / 2)
        labels[:, 3] = torch.from_numpy(w[order])
        labels[:, 4] = torch.from_numpy(h[order])
        if self.age_debiasing:
            labels[:, 5] = torch.from_numpy(is_child[order])
        else:
            labels[:, 5] = 1.0

        return labels

def yolox_collate_fn(batch):

    has_groups = len(batch[0]) == 3

    if has_groups:
        images, targets, group_ids = zip(*batch)
    else:
        images, targets = zip(*batch)

    images = torch.stack(images, dim=0)

    max_boxes = max(t.shape[0] for t in targets)

    padded_targets = torch.zeros(
        (len(targets), max_boxes, targets[0].shape[1]),
        dtype=torch.float32
    )

    for i, target in enumerate(targets):
        padded_targets[i, :target.shape[0]] = target

    if has_groups:
        group_ids = torch.tensor(
            group_ids, dtype=torch.long
        )

        return images, padded_targets, group_ids

    return images, padded_targets
 

def make_weighted_sampler(dataset: NuImagesDataset, child_image_boost: float, seed: int):
    """Draw images with any child annotation `child_image_boost` times more often than the others.

    One weight per image (per entry of `dataset.samples`), so the weights line up with the dataset's indices.
    """
    generator = torch.Generator().manual_seed(seed)
    child_tokens = {cat["token"] for cat in dataset.nuim.category if cat["name"] in dataset.child_classes}

    weights = [
        child_image_boost
        if any(ann["category_token"] in child_tokens for ann in dataset.anns_per_img[sample["token"]])
        else 1.0
        for sample in dataset.samples
    ]

    return WeightedRandomSampler(
        torch.tensor(weights, dtype=torch.double),
        num_samples=len(dataset),
        replacement=True,
        generator=generator,
    )
