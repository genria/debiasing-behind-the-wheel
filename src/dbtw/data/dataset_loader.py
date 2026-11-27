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
import random

import cv2
import csv
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler, Sampler
from nuimages import NuImages

class NuImagesDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        split: str,
        return_group: bool = False,
        person_only: bool = False,
        age_debiasing: bool = False,
        night_debiasing: bool = False,
        night_day_labels: str | Path | None = None,
        undersample_adults_num: int = -1,
        undersample_day_num: int = -1,
    ):
        self.root = Path(root)
        self.age_debiasing = age_debiasing
        self.undersample_adults_num = undersample_adults_num
        self.undersample_day_num = undersample_day_num
        self.night_day_labels = {}

        if night_day_labels is None:
            night_day_labels = (
                self.root / f"{split}_label_inspection.csv"
            )

        if Path(night_day_labels).exists():
            with open(
                night_day_labels,
                newline="",
                encoding="utf-8-sig"
            ) as f:
                self.night_day_labels = {
                    row["filename"].replace("\\", "/"): row["label"]
                    for row in csv.DictReader(f)
                }

        if (
            return_group
            or night_debiasing
            or undersample_day_num > 0
        ) and not self.night_day_labels:
            raise ValueError(
                f"Day/night labels missing: {night_day_labels}"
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
        self.group_to_id = {"day": 0, "night": 1}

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

        self.undersample_adults()
        self.undersample_day()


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
            label = self.night_day_labels.get(filename)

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
  

    def undersample_adults(self):
        if self.undersample_adults_num <= 0:
            return
            
        child_samples = []
        adult_only_samples = []
        for sample in self.samples:
            anns = self.anns_per_img[sample["token"]]
            has_child = any(
                self.nuim.get("category", ann["category_token"])["name"] in self.child_classes
                for ann in anns
            )
            if has_child:
                child_samples.append(sample)
            else:
                adult_only_samples.append(sample)

        if len(adult_only_samples) > self.undersample_adults_num:
            adult_only_samples = np.random.choice(
                adult_only_samples,
                size=self.undersample_adults_num,
                replace=False
            ).tolist()
        
        self.samples = child_samples + adult_only_samples
        random.shuffle(self.samples)
            
    def undersample_day(self):
        if self.undersample_day_num <= 0:
            return

        is_night = night_mask(self)

        night_samples = [
            sample for sample, night in zip(self.samples, is_night)
            if night
        ]

        day_samples = [
            sample for sample, night in zip(self.samples, is_night)
            if not night
        ]

        if len(day_samples) > self.undersample_day_num:
            day_samples = np.random.choice(
                day_samples,
                size=self.undersample_day_num,
                replace=False
            ).tolist()

        self.samples = night_samples + day_samples
        random.shuffle(self.samples)

    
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


def night_mask(dataset: NuImagesDataset):
    labels = [
        dataset.night_day_labels.get(
            sample["filename"].replace("\\", "/")
        )
        for sample in dataset.samples
    ]

    missing = sum(
        label not in ("day", "night")
        for label in labels
    )

    if missing:
        raise ValueError(
            f"{missing} images have missing or invalid day/night labels."
        )

    return np.array(
        [label == "night" for label in labels],
        dtype=bool
    )

class NightSampler(Sampler):
    """
    Create batches containing both daytime and nighttime images
    without oversampling or undersampling.
    """

    def __init__(self, is_night, batch_size=8, seed=0):
        is_night = np.asarray(is_night, dtype=bool)

        self.night = np.flatnonzero(is_night)
        self.day = np.flatnonzero(~is_night)

        self.batch_size = batch_size
        self.seed = seed
        self.epoch = 0

        if batch_size < 2:
            raise ValueError("Batch size must be at least 2.")

        self.num_samples = len(is_night)

        self.num_batches = int(
            np.ceil(self.num_samples / batch_size)
        )

        if min(len(self.night), len(self.day)) < self.num_batches:
            raise ValueError(
                "Not enough images from both groups "
                "to guarantee mixed batches."
            )

        if self.num_samples % batch_size == 1:
            raise ValueError(
                "The final batch would contain only one image. "
                "Choose a different batch size."
            )

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.num_batches

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)

        night = rng.permutation(self.night)
        day = rng.permutation(self.day)

        batch_sizes = np.full(
            self.num_batches,
            self.batch_size,
            dtype=int
        )

        remainder = self.num_samples % self.batch_size

        if remainder:
            batch_sizes[-1] = remainder

        # Initially assign one nighttime image to every batch
        night_counts = np.ones(
            self.num_batches,
            dtype=int
        )

        remaining_night = len(night) - self.num_batches

        # Distribute remaining nighttime images across batches
        while remaining_night > 0:
            available = np.flatnonzero(
                night_counts < batch_sizes - 1
            )

            rng.shuffle(available)

            for batch_idx in available:
                if remaining_night == 0:
                    break

                night_counts[batch_idx] += 1
                remaining_night -= 1

        batches = []
        night_idx = 0
        day_idx = 0

        for size, n_night in zip(batch_sizes, night_counts):
            n_day = size - n_night

            batch = np.concatenate([
                night[night_idx:night_idx + n_night],
                day[day_idx:day_idx + n_day]
            ])

            night_idx += n_night
            day_idx += n_day

            rng.shuffle(batch)

            batches.append(batch.tolist())

        rng.shuffle(batches)

        yield from batches