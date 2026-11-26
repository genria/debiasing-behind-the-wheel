import os
import sys
import math
import copy
import random
import torch
import torch.nn as nn
import numpy as np
import argparse
from pathlib import Path
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from src.dbtw.data.dataset_loader import NuImagesDataset, yolox_collate_fn
from src.dbtw.data.group_dro import GroupDRO

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from .detectors import yolox
from .data.dataset_loader import NuImagesDataset, yolox_collate_fn

SEED = 0 

def make_deterministic(seed: int) -> None:
    """Seed Python, NumPy and torch, and choose deterministic, full-precision kernels."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # needed by deterministic cuBLAS
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # pyright: ignore[reportUnknownMemberType]  # its Generator return type is partly unknown
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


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
    


def get_optimizer(model, batch_size):
    # Optimiser as the repo: SGD + nesterov, no weight decay on BN weights and biases.
    bn_weights, weights, biases = [], [], []
    for m in model.modules():
        if hasattr(m, "bias") and isinstance(m.bias, nn.Parameter):
            biases.append(m.bias)
        if isinstance(m, nn.BatchNorm2d):
            bn_weights.append(m.weight)
        elif hasattr(m, "weight") and isinstance(m.weight, nn.Parameter):
            weights.append(m.weight)
    base_lr = (0.01 / 64) * batch_size
    optimizer = torch.optim.SGD(bn_weights, lr=base_lr, momentum=momentum, nesterov=True)
    optimizer.add_param_group({"params": weights, "weight_decay": 5e-4})
    optimizer.add_param_group({"params": biases})

    return optimizer


def lr_at(it: int, base_lr, iters_per_epoch) -> float:
    min_lr = base_lr * min_lr_ratio
    warmup_iters = 1 * iters_per_epoch
    no_aug_iters = 5 * iters_per_epoch

    # warmup calc
    if it < warmup_iters:
        return base_lr * (it / warmup_iters) ** 2

    # no_aug calc
    if it >= total_iters - no_aug_iters:
        return min_lr

    # middle stage
    progress = (it - warmup_iters) / (total_iters - warmup_iters - no_aug_iters)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))



def train_yolox_complex(model, weights, dataset_dir, output_dir, epochs, batch_size, device, age_debiasing_ratio=1):
    device_type = torch.device(device).type
    load_weights(model, weights, device)
    model.to(device)
    
    # BatchNorm settings YOLOX uses (eps 1e-3, momentum 0.03).
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            # momentum controls how fast the running mean and variance update (set it slower than pytorch default)
            # eps added to variance for stability
            m.eps, m.momentum = 1e-3, 0.03

   
    # load training data
    training_dataset = NuImagesDataset(
    root=dataset_dir,
    split="train",
    preproc=True,
    person_only=True
)

    training_dataloader = DataLoader(
    training_dataset,
    batch_size=batch_size,
    shuffle=True,
    collate_fn=yolox_collate_fn,
    pin_memory=True
)


    # calculate iteration counts for learning rate scehduler
    iters_per_epoch = len(training_dataloader)
    total_iters = epochs * iters_per_epoch


    #optimizer
    optimizer = get_optimizer(model, batch_size)


    # learning rates base to calculate each stage & iteration lr
    base_lr = (0.01 / 64) * batch_size
    

    # EMA -> copy to average into
    ema = copy.deepcopy(model).eval()
    for p in ema.parameter():
        p.requires_grad_(False)
    ema_updates = 0


    # use scaler to multiply loss before backward pass to stop small f16 gradients underflowing to 0
    scaler = torch.amp.GradScaler(device_type, enabled=amp and device_type == "cuda")
    best_ap = -1.0


    for epoch in epochs:
        model.train()
        model.bbox_head.use_l1 = epoch >= epochs - 5 #(no_aug_epochs)

        for i, (imgs, targets) in enumerate(training_dataloader):
            # get currently learning rate
            iter = epoch * iters_per_epoch + i
            for group in optimizer.param_groups:
                group["lr"] = lr_at(iter+1, base_lr, iters_per_epoch)

            # get model outputs
            imgs = imgs.to(device)
            targets = targets.to(device)

            with torch.autocast(device_type):
                outputs = model(imgs, targets)


            # get loss and do backward pass
            loss = outputs["total_loss"]
            loss = torch.where(targets[:, 0] == 1, loss * age_debiasing_ratio, loss * (1.0 / age_debiasing_ratio))


            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            # ema updating
            ema_updates += 1
            decay = 0.9998 * (1 - math.exp(-ema_updates / 2000))

            with torch.no_grad():
                current = model.state_dict()
                for k, v in ema.state_dict().items():
                    if v.dtype.is_floating_point:
                        v *= decay
                        v += (1 - decay) * current[k].detach()


            # log progress
            if (i + 1) % 50 == 0:
                print(
                    f"epoch {epoch + 1}/{epochs} iter {i + 1}/{iters_per_epoch} lr {lr:.2e} "
                    f"total {float(outputs["total_loss"]):.2f} iou {float(outputs["iou_loss"]):.2f} obj {float(outputs["conf_loss"]):.2f} "
                    f"cls {float(outputs["cls_loss"]):.2f} l1 {float(outputs["l1_loss"]):.2f} fg {float(outputs["num_fg"]):.1f}"
                )

        # save the current ema weights
        state = {"model": ema.state_dict(), "epoch": epoch + 1}
        torch.save(state, os.path.join(output_dir, "latest.pth"))


        ap = evaluate(ema)
        print(f"epoch {epoch + 1}: AP {ap:.4f}")
        if ap > best_ap:
            best_ap = ap
            torch.save(state, os.path.join(output_dir, "best.pth"))


# ===========================================Step size must be adjusted ====
def train_yolox_simple(model, weights, dataset_dir, output_dir, epochs, batch_size, device, age_debiasing_ratio=1.0,  night_debias=False,  dro_step_size=0.01):
    load_weights(model, weights, device)
    model.to(device)
    
    # BatchNorm settings YOLOX uses (eps 1e-3, momentum 0.03).
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            # momentum controls how fast the running mean and variance update (set it slower than pytorch default)
            # eps added to variance for stability
            m.eps, m.momentum = 1e-3, 0.03

    
    # load training data
    training_dataset = NuImagesDataset(
        root=dataset_dir,
        split="train",
        preproc=True,
        person_only=True
        return_group=night_debias
    )

    training_dataloader = DataLoader(
        training_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=yolox_collate_fn,
        pin_memory=True
    )

    group_dro = None

    if night_debias:
        group_dro = GroupDRO(
            step_size=dro_step_size).to(device)

        print("Day/night Group DRO enabled")
        print(f"Group DRO step size: {dro_step_size}")
    
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=0.001,          # Fine-tuning LR
        momentum=0.9,
        weight_decay=5e-4,
        nesterov=True,
    )

    # Warm up linearly, then cosine down. Stepped every iteration (not every epoch) so the warmup works.
    total_steps = epochs * len(training_dataloader)
    warmup_epochs = 1 if epochs > 1 else 0
    warmup_steps = warmup_epochs * len(training_dataloader)
    scheduler = SequentialLR(
        optimizer,
        schedulers=[
            LinearLR(optimizer, start_factor=0.01, total_iters=warmup_steps),
            CosineAnnealingLR(optimizer, T_max=total_steps - warmup_steps, eta_min=1e-5),
        ],
        milestones=[warmup_steps],
    )

    # EMA -> copy to average into
    ema = AveragedModel(
        model,
        multi_avg_fn=get_ema_multi_avg_fn(0.999),
        use_buffers=True
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if night_debias:
        save_path = output_dir / "yolox_s_group_dro.pth"
    else:
        save_path = output_dir / "yolox_s_baseline.pth"

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0

        loss_box = 0.0
        loss_obj = 0.0
        loss_cls = 0.0
        loss_l1 = 0.0
        loss_total = 0.0

        for batch_idx, batch in enumerate(training_dataloader):

            if night_debias:
                images, targets, group_ids = batch
                group_ids = group_ids.to(device, non_blocking=True)
            else:
                images, targets = batch

            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            outputs = model(images, targets)

            loss = outputs["total_loss"]

            #loss = torch.where(targets[:, 0] == 1, loss * age_debiasing_ratio, loss * (1.0 / age_debiasing_ratio))

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            ema.update_parameters(model)


            loss_total += float(outputs["total_loss"].detach())
            epoch_loss += loss.item()
            loss_box += float(outputs["iou_loss"].detach())
            loss_obj += float(outputs["conf_loss"].detach())
            loss_cls += float(outputs["cls_loss"].detach())
            loss_l1 += float(outputs["l1_loss"].detach()) if torch.is_tensor(outputs["l1_loss"]) else float(outputs["l1_loss"])

            if batch_idx % 20 == 0:
                print(
                    f"Epoch [{epoch + 1}/{epochs}] "
                    f"Batch [{batch_idx + 1}/{len(training_dataloader)}] "
                    f"Loss: {loss.item():.4f}"
                )

                if night_debias:
                    with torch.no_grad():
                        group_losses, group_present = (
                            group_dro.compute_group_losses(
                                outputs["per_image_loss_sum"],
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
                            f"Day loss: {day_loss} | "
                            f"Night loss: {night_loss} | "
                            f"Day weight: {group_dro.group_weights[0].item():.6f} | "
                            f"Night weight: {group_dro.group_weights[1].item():.6f}"
                        )

        n = len(training_dataloader)

        print(
            f"Epoch {epoch + 1}: "
            f"total {loss_total / n:.3f} "
            f"box {loss_box / n:.3f} "
            f"obj {loss_obj / n:.3f} "
            f"cls {loss_cls / n:.3f} "
            f"l1 {loss_l1 / n:.3f} "
            f"lr {optimizer.param_groups[0]['lr']:.2e}"
        )

        if night_debias:
            print(
                f"Average Group DRO loss: {epoch_loss / n:.4f}"
            )

    if night_debias:
        print(
            f"Final day weight: "
            f"{group_dro.group_weights[0].item():.6f} | "
            f"Final night weight: "
            f"{group_dro.group_weights[1].item():.6f}"
        )

    torch.save(ema.module.state_dict(), save_path)


def main():
    parser = argparse.ArgumentParser(description="Run YOLOX training")

    parser.add_argument("--nuimages-root", type=str, default=None, help="Path to nuimages folder (has samples folder & v1.0-{split} folder)")
    parser.add_argument("--weights-dir", type=str, default=None, help="Path to weights folder")
    parser.add_argument("--age-debias", action="store_true", help="fine-tune to debias age")
    parser.add_argument("--night-debias", action="store_true", help="fine-tune to debias night")
    parser.add_argument("--num-epochs", type=int, default=75, help="number of epochs to fine-tune")
    parser.add_argument("--batch-size", type=int, default=4, help="size of training batches")
    parser.add_argument("--output-dir", type=str, default=None, help="path to outputted weights directory ")
    parser.add_argument("--dro-step-size", type=float, default=0.01, help="Group DRO group weight update step size")
    args = parser.parse_args()

    nuimages_dir: Path = Path(args.nuimages_root)
    weights_dir: Path = Path(args.weights_dir) if args.weights_dir else None
    yolox_weights: Path = weights_dir / "yolox_s.pt" if weights_dir else None
    output_dir: Path = Path(args.output_dir) if args.output_dir else None

    make_deterministic(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    yolox_model = yolox.build()

    train_yolox_simple(yolox_model, yolox_weights, nuimages_dir, output_dir, args.num_epochs, args.batch_size, device,  night_debias=args.night_debias, dro_step_size=args.dro_step_size)

if __name__ == "__main__":
    main()