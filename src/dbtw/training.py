import os
import sys
import math
import copy
import random
import time
import argparse
from pathlib import Path

import cv2
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from .detectors import yolox
from .data.dataset_loader import (
    NuImagesDataset,
    yolox_collate_fn,
    make_weighted_sampler,
    NightSampler,
    night_mask,
)
from .data.group_dro import GroupDRO

SEED = 0
LOSS_KEYS = ("total_loss", "iou_loss", "conf_loss", "cls_loss", "l1_loss")
LEARNING_RATE = 0.001
WARMUP_EPOCHS = 1
MOMENTUM = 0.9
WEIGHT_DECAY = 5e-4
EMA_DECAY = 0.9995
L1_LAST_EPOCHS = 2
MIN_LEARNING_RATE = 1e-5
EARLY_STOP_PATIENCE = 3  # epochs without a new best validation loss tolerated before stopping (--early-stop)

def config_backend(seed: int, deterministic: bool):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # needed by deterministic cuBLAS
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    else:
        torch.backends.cudnn.benchmark = True # fixed 640x640 inputs, so autotuning pays off
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True


def init_worker(worker_id: int):
    cv2.setNumThreads(0)
    seed = torch.initial_seed() % 2**32
    np.random.seed(SEED)
    random.seed(SEED)


def load_weights(model, weights, device):
    # load pre-trained weights
    raw = torch.load(weights, map_location=device)
    source = raw.get("state_dict", raw.get("model", raw))
    own = model.state_dict()
    loaded = {k: v for k, v in source.items() if k in own and own[k].shape == v.shape}
    skipped = set(own) - set(loaded)
    model.load_state_dict(loaded, strict=False)

     # Fresh class/objectness predictors get the repo's prior-probability bias (p = 0.01).
    #network starts predicting "almost nothing is an object"; prevents first losses from exploding
    bias = -math.log((1 - 0.01) / 0.01)
    for name, m in model.named_modules():
        if isinstance(m, nn.Conv2d) and f"{name}.bias" in skipped and ("conv_cls" in name or "conv_obj" in name):
            nn.init.constant_(m.bias, bias)
    print(f"loaded {len(loaded)} tensors, re-initialised {len(skipped)}")


@torch.no_grad()
def validate(model, loader, device, use_amp):
    model.eval()
    model.training = True
    model.bbox_head.training = True
    # Keep the L1 term out so the validation loss is comparable across epochs (early stopping compares them).
    model.bbox_head.use_l1 = False
    total, batches = torch.zeros((), device=device), 0


    for imgs, targets in loader:
        imgs = imgs.to(device, non_blocking=True).float()
        targets = targets.to(device, non_blocking=True).float()

        with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
            outputs = model(imgs, targets)

        total += outputs["total_loss"].float()
        batches += 1

    model.eval()

    return (total / max(batches, 1)).item()


def with_loss_weights(targets, ratio):
    """Write each box's loss weight into column 5 of the collated (B, N, 6) targets.

    A child box (column 5 > 0) gets `ratio`, an adult box 1, a padding row (width 0) 0; the weights are then divided
    by their mean over the real boxes of the batch, so they average 1.
    """
    is_child = targets[..., 5]
    is_valid = (targets[..., 3] > 0).float()
    raw = torch.where(
        is_child > 0,
        torch.full_like(is_child, ratio),
        torch.ones_like(is_child)
    ) * is_valid
    mean = (raw.sum() / is_valid.sum().clamp(min=1.0)).clamp(min=1e-8)

    weighted = targets.clone()
    weighted[..., 5] = raw / mean

    return weighted



def tuned_optimizer(model, lr, weight_decay = 5e-4):
    decay, no_decay = [], []
    for p in model.parameters():
        if p.requires_grad:
            (no_decay if p.ndim <= 1 else decay).append(p)

    optim = torch.optim.SGD(
        [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=lr, momentum=0.9, nesterov=True
    )

    return optim


class ModelEMA:
    """ Exponential moving average of all floating-point tensors, updated with fused foreach kernels."""
    def __init__(self, model, decay=0.9995, tau = 2000.0):
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.decay = decay
        self.tau = tau
        self.updates = 0

        self._ema = [v for v in self.module.state_dict().values() if v.dtype.is_floating_point]
        self._src = [v for v in model.state_dict().values() if v.dtype.is_floating_point]

    @torch.no_grad()
    def update(self):
        self.updates += 1
        d = self.decay * (1 - math.exp(-self.updates / self.tau))
        torch._foreach_mul_(self._ema, d)
        torch._foreach_add_(self._ema, self._src, alpha=1 - d)


def set_up_dataloader(dataset, use_night_sampler, batch_size, device_type, sampler_boost):
    workers = 0 if os.name == "nt" else min(
        8, max(0, (os.cpu_count() or 1) - 1)
    )

    loader_kwargs = dict(
        num_workers=workers,
        pin_memory=device_type == "cuda",
        collate_fn=yolox_collate_fn,
        persistent_workers=workers > 0,
        worker_init_fn=init_worker if workers > 0 else None
    )

    if workers > 0:
        loader_kwargs["prefetch_factor"] = 4

    dataloader = None
    night_sampler = None

    if use_night_sampler:
        is_night = night_mask(dataset)

        night_sampler = NightSampler(
            is_night=is_night,
            batch_size=batch_size,
            seed=SEED
        )

        dataloader = DataLoader(
            dataset,
            batch_sampler=night_sampler,
            **loader_kwargs
        )

        print(f"Daytime images: {(~is_night).sum()}")
        print(f"Nighttime images: {is_night.sum()}")

    else:
        sampler = (
            make_weighted_sampler(dataset, sampler_boost, SEED)
            if dataset.age_debiasing else None
        )

        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            shuffle=(sampler is None),
            drop_last=True,
            **loader_kwargs
        )

    return dataloader, night_sampler, workers


def train_yolox_tuned(
        model,
        weights,
        dataset_dir,
        output_dir,
        epochs,
        batch_size: int,
        device,
        preproc=True,
        person_only=True,
        age_debiasing=False,
        weight_obj=False,
        age_loss_ratio=1.0,
        sampler_boost=1.0,
        undersample_adults_num=-1,
        night_debias=False,
        dro_step_size=0.0001,
        undersample_day_num=-1,
        use_night_sampler=False,
        night_day_labels=None,
        early_stop_patience=None,

):


    """Fine-tune YOLOX for at most `epochs` epochs.

    With `early_stop_patience` set, training stops once that many consecutive epochs fail to lower the
    validation loss strictly below the best so far. None trains for the full `epochs`.
    """
    device_type = device.type
    use_amp = device_type == "cuda"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    load_weights(model, weights, device)
    model.to(device)

    if device_type == "cuda":
        model.to(memory_format=torch.channels_last)

    # BatchNorm settings YOLOX uses (eps 1e-3, momentum 0.03).
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            # momentum controls how fast the running mean and variance update (set it slower than pytorch default)
            # eps added to variance for stability
            m.eps, m.momentum = 1e-3, 0.03

    model.train()


    if age_debiasing and use_night_sampler:
        raise ValueError(
            "Age sampling and night sampling cannot be combined."
        )

    # ----- Setup Dataset & DataLoader -----
    dataset = NuImagesDataset(
        root=dataset_dir,
        split="train",
        person_only=True,
        age_debiasing=age_debiasing,
        night_debiasing=night_debias,
        night_day_labels=night_day_labels,
        undersample_day_num=undersample_day_num,
        undersample_adults_num=undersample_adults_num
    )

    dataloader, night_sampler, workers = set_up_dataloader(
        dataset, use_night_sampler, batch_size, device_type, sampler_boost
    )

    print(f"Total training images: {len(dataset)}")
    print(f"Batches per epoch: {len(dataloader)}")

    validation_dataset = NuImagesDataset(root=dataset_dir, split="val", person_only=True)
    validation_dataloader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        num_workers=workers,
        pin_memory=device_type == "cuda",
        collate_fn=yolox_collate_fn,
        persistent_workers=workers > 0,
        shuffle=False,
        worker_init_fn=init_worker if workers > 0 else None,
    )

    group_dro = None

    if night_debias:
        group_dro = GroupDRO(
            step_size=dro_step_size
        ).to(device)

        print("Day/night Group DRO enabled")
        print(f"Group DRO step size: {dro_step_size}")

    # Setup training (lr, optimizer, lr-schedule)
    iters_per_epoch = len(dataloader)
    total_iters = epochs * iters_per_epoch
    warmup_steps = len(dataloader) * (WARMUP_EPOCHS if epochs > 1 else 0)

    lr = (0.001 / 64) * batch_size
    #lr = 0.000125
    optimizer = tuned_optimizer(model, lr=lr, weight_decay=WEIGHT_DECAY)
    scaler = torch.amp.GradScaler(device_type, enabled=use_amp)
    ema = ModelEMA(model, decay=0.9995, tau=2000.0)
    scheduler = SequentialLR(
        optimizer,
        schedulers=[
            LinearLR(optimizer, start_factor=0.01, total_iters=warmup_steps),
            CosineAnnealingLR(optimizer, T_max=total_iters - warmup_steps, eta_min=1e-5)
        ],
        milestones=[warmup_steps]
    )

    if night_debias:
        model_name = "yolox_group_dro"
    elif age_debiasing:
        model_name = "yolox_age_debias"
    else:
        model_name = "yolox_tuned"

    best_val, best_epoch = float("inf"), 0

    for epoch in range(epochs):
        if night_sampler is not None:
            night_sampler.set_epoch(epoch)
        if age_debiasing and weight_obj:
            model.bbox_head.weight_objectness = True
        model.train()
        model.bbox_head.use_l1 = (
            epoch >= epochs - L1_LAST_EPOCHS
        )

        running = torch.zeros(
            len(LOSS_KEYS),
            device=device,
            dtype=torch.float32
        )

        robust_running = torch.zeros((), device=device, dtype=torch.float32)

        window = 0
        t0 = time.time()

        for i, batch in enumerate(dataloader):

            # Unpack the batch
            if night_debias:
                imgs, targets, group_ids = batch
                group_ids = group_ids.to(device, non_blocking=True)
            else:
                imgs, targets = batch

            # load images
            imgs = imgs.to(device, non_blocking=True).float()

            if device_type == "cuda":
                imgs = imgs.to(memory_format=torch.channels_last)

            # load targets
            if age_debiasing:
                targets = with_loss_weights(targets, age_loss_ratio)
            targets = targets.to(device, non_blocking=True)


            with torch.autocast(device_type, dtype=torch.float16, enabled=use_amp):
                outputs = model(imgs, targets)

            # Select the optimization objective
            if night_debias:
                loss = group_dro(
                    outputs["per_image_loss_sum"].float(),
                    outputs["per_image_fg_count"],
                    group_ids
                )
            else:
                loss = outputs["total_loss"]

            # Backpropagation for all training modes
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            ema.update()

            # Accumulate standard YOLOX losses
            running += torch.stack([
                torch.as_tensor(outputs[k], device=device).detach().float()
                for k in LOSS_KEYS
            ])

            robust_running += loss.detach().float()
            window += 1

            # Log every 50 batches or at the end of the epoch
            if (i + 1) % 50 == 0 or (i + 1) == iters_per_epoch:

                tot, iou, obj, cls, l1 = (running / window).tolist()

                print(
                    f"epoch {epoch + 1}/{epochs} "
                    f"iter {i + 1}/{iters_per_epoch} "
                    f"lr {optimizer.param_groups[0]['lr']:.2e} "
                    f"total {tot:.3f} "
                    f"iou {iou:.3f} "
                    f"obj {obj:.3f} "
                    f"cls {cls:.3f} "
                    f"l1 {l1:.3f}"
                )

                # Group DRO diagnostics
                if night_debias:
                    with torch.no_grad():
                        group_losses, group_present = (
                            group_dro.compute_group_losses(
                                outputs["per_image_loss_sum"].float(),
                                outputs["per_image_fg_count"],
                                group_ids
                            )
                        )

                        day_loss = (
                            f"{group_losses[0].item():.4f}"
                            if group_present[0] else "N/A"
                        )

                        night_loss = (
                            f"{group_losses[1].item():.4f}"
                            if group_present[1] else "N/A"
                        )

                        print(
                            f"Average Group DRO loss: "
                            f"{(robust_running / window).item():.4f} | "
                            f"Day loss: {day_loss} | "
                            f"Night loss: {night_loss} | "
                            f"Day weight: {group_dro.group_weights[0].item():.6f} | "
                            f"Night weight: {group_dro.group_weights[1].item():.6f}"
                        )

                running.zero_()
                robust_running.zero_()
                window = 0

        # End of epoch
        print(f"epoch {epoch + 1} done in {(time.time() - t0) / 60:.1f} min")

        save_path = output_dir / (f"{model_name}_epoch{epoch + 1}.pth")

        torch.save(ema.module.state_dict(), save_path)

        # Validation
        val_loss = validate(
            ema.module,
            validation_dataloader,
            device,
            use_amp
        )

        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch + 1

            torch.save(ema.module.state_dict(), output_dir / f"{model_name}_best.pth")

            print(f"epoch {epoch + 1}: val loss {val_loss:.4f} (new best, saved)"
            )

        else:
            print(f"epoch {epoch + 1}: val loss {val_loss:.4f} (best {best_val:.4f} @ epoch {best_epoch})")

            if (
                early_stop_patience is not None
                and epoch + 1 - best_epoch >= early_stop_patience
            ):
                print(f"Stopping early: no improvement for {epoch + 1 - best_epoch} epochs")
                break

def main():
    parser = argparse.ArgumentParser(description="Run YOLOX training")

    parser.add_argument("--nuimages-root", type=str, default=None, help="Path to nuimages folder (has samples folder & v1.0-{split} folder)")
    parser.add_argument("--weights-dir", type=str, default=None, help="Path to weights folder")
    parser.add_argument("--num-epochs", type=int, default=75, help="maximum number of epochs to fine-tune")
    parser.add_argument(
        "--early-stop",
        action="store_true",
        help=(
            f"stop early, tolerating {EARLY_STOP_PATIENCE} epoch(s) in a row without a strictly lower "
            "validation loss; off by default"
        ),
    )
    parser.add_argument("--batch-size", type=int, default=32, help="size of training batches")
    parser.add_argument("--output-dir", type=str, default=None, help="path to outputted weights directory ")

    parser.add_argument("--age-debias", action="store_true", help="fine-tune to debias age")
    parser.add_argument("--age-weight-obj", action="store_true", help="Whether to weight the object loss")
    parser.add_argument("--age-loss-ratio", type=float, default=1.0, help="a child's box counts this many times an adult's")
    parser.add_argument("--age-sampler-boost", type=float, default=1.0, help="draw images with children this many times more often")
    parser.add_argument("--undersample-adults-num", type=int, default=-1, help="Maximum number of adult only training images")

    parser.add_argument("--night-debias", action="store_true", help="fine-tune to debias night")
    parser.add_argument("--dro-step-size", type=float, default=0.0001, help="step size for DRO updates")
    parser.add_argument("--undersample-day-num", type=int, default=-1, help="Maximum number of daytime training images")
    parser.add_argument("--night-sampler", action="store_true", help="Guarantee mixed day/night batches without replacement")
    parser.add_argument("--night-day-labels", type=str, default=None, help="Path to the day/night labels CSV")


    args = parser.parse_args()

    nuimages_dir: Path = Path(args.nuimages_root)
    weights_dir: Path = Path(args.weights_dir) if args.weights_dir else None
    yolox_weights: Path = weights_dir / "yolox_s_person.pt" if weights_dir else None
    output_dir: Path = Path(args.output_dir) if args.output_dir else None

    config_backend(SEED, deterministic=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    training_kwargs = dict

    if args.age_debias:
        # alpha 1: with_loss_weights already applies the ratio; alpha = ratio would apply it twice
        yolox_model = yolox.build(weight_alpha=1.0, num_classes=1)
        train_yolox_tuned(
            yolox_model, yolox_weights, nuimages_dir, output_dir, args.num_epochs, args.batch_size, device,
            age_debiasing=True,
            age_loss_ratio=args.age_loss_ratio,
            sampler_boost=args.age_sampler_boost,
            early_stop_patience=EARLY_STOP_PATIENCE if args.early_stop else None,
        )
    elif args.night_debias:
        yolox_model = yolox.build(num_classes=1)
        train_yolox_tuned(
            yolox_model, yolox_weights, nuimages_dir, output_dir, args.num_epochs, args.batch_size, device,
            night_debias=True,
            dro_step_size=args.dro_step_size,
            early_stop_patience=EARLY_STOP_PATIENCE if args.early_stop else None,
        )
    else:
        yolox_model = yolox.build(num_classes=1)

    train_yolox_tuned(
        model=yolox_model,
        weights=yolox_weights,
        dataset_dir=nuimages_dir,
        output_dir=output_dir,
        epochs=args.num_epochs,
        batch_size=args.batch_size,
        device=device,
        age_debiasing=args.age_debias,
        weight_obj=args.age_weight_obj,
        age_loss_ratio=args.age_loss_ratio,
        sampler_boost=args.age_sampler_boost,
        undersample_adults_num=args.undersample_adults_num,
        night_debias=args.night_debias,
        dro_step_size=args.dro_step_size,
        use_night_sampler=args.night_sampler,
        undersample_day_num=args.undersample_day_num,
        night_day_labels=args.night_day_labels,
        early_stop_patience = EARLY_STOP_PATIENCE if args.early_stop else None
    )

if __name__ == "__main__":
    main()
