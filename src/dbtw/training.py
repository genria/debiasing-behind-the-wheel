import os
import sys
import math
import copy
import random
import torch
import numpy as np
import argparse
import logging
from pathlib import Path
from torch import nn
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from .data.dataset_loader import load_train_dataset, make_loader, make_sampler
from .detection import make_deterministic
from .yolox_loss import compute_loss
from .run_manifest import RUN_MANIFEST, RunManifestError, data_manifest_hashes, finish_run, refuse, start_run

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from .detectors import yolox
from .data.dataset_loader import NuImagesDataset

SEED = 0 

EPOCHS = 10
BATCH_SIZE = 8
LEARNING_RATE = 1e-3
MIN_LEARNING_RATE = 1e-5
WARMUP_EPOCHS = 1
MOMENTUM = 0.9
WEIGHT_DECAY = 5e-4
EMA_DECAY = 0.999
BN_MOMENTUM = 0.03  
L1_LAST_EPOCHS = 2  
LOG_EVERY = 50
AGE_DEBIAS_DEFAULT = 2.0

def age_loss_weights(is_child: torch.Tensor, valid: torch.Tensor, ratio: float) -> torch.Tensor:
    """Return a weight for each person in the batch, to multiply the loss by.

    Args:
        is_child: (B, N) tensor of 0/1, 1 for a child's box.
        valid: (B, N) bool tensor, true for a real box and false for padding.
        ratio: How many times more a child's box counts than an adult's. Weights are rescaled to mean 1 over the real
            boxes, so debiasing changes who counts more and not the overall loss size. 1 gives weight 1 everywhere.

    """
    raw= torch.where(is_child > 0.5, torch.full_like(is_child, ratio), torch.ones_like(is_child))*valid
    mean=(raw.sum() / valid.sum().clamp(min=1.0)).clamp(min=1e-8)
    return raw / mean

def with_loss_weights(targets: torch.Tensor, ratio: float) -> torch.Tensor:
    """Targets (B, N, 6) with column 5, `is_child`, replaced by the loss weight `age_loss_weights` gives."""
    weighted = targets.clone()
    weighted[..., 5] = age_loss_weights(targets[..., 5], targets[..., 3] > 0, ratio)
    return weighted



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
    optimizer = torch.optim.SGD(bn_weights, lr=base_lr, momentum=MOMENTUM, nesterov=True)
    optimizer.add_param_group({"params": weights, "weight_decay": WEIGHT_DECAY})
    optimizer.add_param_group({"params": biases})

    return optimizer


def lr_at(it: int, base_lr, iters_per_epoch, total_iters) -> float:
    min_lr = MIN_LEARNING_RATE
    warmup_iters = WARMUP_EPOCHS * iters_per_epoch
    no_aug_iters = L1_LAST_EPOCHS * iters_per_epoch

    # warmup calc
    if it < warmup_iters:
        return base_lr * (it / warmup_iters) ** 2

    # no_aug calc
    if it >= total_iters - no_aug_iters:
        return min_lr

    # middle stage
    progress = (it - warmup_iters) / max(1, total_iters - warmup_iters - no_aug_iters)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))



def train_yolox_complex(model, weights, dataset_dir, output_dir, epochs, batch_size, device, age_debiasing_ratio=1, sampler_boost=1.0, amp=False, evaluate=None, seed=SEED):
    device_type = torch.device(device).type
    load_weights(model, weights, device)
    model.to(device)
    output_dir.mkdir(parents=True, exist_ok=True)

    
    # BatchNorm settings YOLOX uses (eps 1e-3, momentum 0.03).
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            # momentum controls how fast the running mean and variance update (set it slower than pytorch default)
            # eps added to variance for stability
            m.eps, m.momentum = 1e-3, 0.03

   
    # load training data
    training_dataset = load_train_dataset(dataset_dir)
    weight_sampler = make_sampler(training_dataset, sampler_boost, seed)
    training_dataloader = make_loader(training_dataset, batch_size, weight_sampler)


    # calculate iteration counts for learning rate scehduler
    iters_per_epoch = len(training_dataloader)
    total_iters = epochs * iters_per_epoch


    #optimizer
    optimizer = get_optimizer(model, batch_size)


    # learning rates base to calculate each stage & iteration lr
    base_lr = (0.01 / 64) * batch_size
    

    # EMA -> copy to average into
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    ema_updates = 0


    # use scaler to multiply loss before backward pass to stop small f16 gradients underflowing to 0
    scaler = torch.amp.GradScaler(device_type, enabled=amp and device_type == "cuda")
    best_ap = -1.0


    for epoch in range(epochs):
        model.train()
        use_l1 = epoch >= epochs - L1_LAST_EPOCHS

        for i, (imgs, targets) in enumerate(training_dataloader):
            # get currently learning rate
            iter = epoch * iters_per_epoch + i
            lr = lr_at(iter+1, base_lr, iters_per_epoch, total_iters)
            for group in optimizer.param_groups:
                group["lr"] = lr

            # get model outputs
            imgs = imgs.to(device)
            targets = with_loss_weights(targets, age_debiasing_ratio).to(device)

            with torch.autocast(device_type, enabled=amp):
                outputs = model(imgs)
            outputs=[(c.float(), r.float(), o.float()) for c, r, o in outputs]
            losses= compute_loss(outputs, targets, use_l1)
    

            # get loss and do backward pass
            loss = losses.total
            #loss = torch.where(targets[:, 0] == 1, loss * age_debiasing_ratio, loss * (1.0 / age_debiasing_ratio))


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

            #changed so losses are attr of headlosses, not dict entries
            if (i + 1) % LOG_EVERY == 0:
                print(
                    f"epoch {epoch + 1}/{epochs} iter {i + 1}/{iters_per_epoch} lr {lr:.2e} "
                    f"total {float(losses.total):.2f} iou {float(losses.iou):.2f} obj {float(losses.obj):.2f} "
                    f"cls {float(losses.cls):.2f} l1 {float(losses.l1):.2f} fg {float(losses.fg_per_gt):.1f}"
                )

        # save the current ema weights
        state = {"model": ema.state_dict(), "epoch": epoch + 1}
        torch.save(state, os.path.join(output_dir, "latest.pth"))
        torch.save(ema.state_dict(), output_dir / "yolox.pt")

        if evaluate is not None:
            ap = evaluate(ema)
            print(f"epoch {epoch + 1}: AP {ap:.4f}")
            if ap > best_ap:
                best_ap = ap
                torch.save(state, os.path.join(output_dir, "best.pth"))
                torch.save(ema.state_dict(), output_dir / "yolox_best.pt")



def train_yolox_simple(model, weights, dataset_dir, output_dir, epochs, batch_size, device, age_debiasing_ratio=1.0, sampler_boost=1.0, seed=SEED):
    load_weights(model, weights, device)
    model.to(device)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # BatchNorm settings YOLOX uses (eps 1e-3, momentum 0.03).
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            # momentum controls how fast the running mean and variance update (set it slower than pytorch default)
            # eps added to variance for stability
            m.eps, m.momentum = 1e-3, 0.03

    
    # load training data
    training_dataset = load_train_dataset(dataset_dir)
    weight_sampler = make_sampler(training_dataset, sampler_boost, seed)
    training_dataloader = make_loader(training_dataset, batch_size, weight_sampler)
    
    
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=0.001,          # Fine-tuning LR
        momentum=0.9,
        weight_decay=5e-4,
        nesterov=True,
    )

    # Warm up linearly, then cosine down. Stepped every iteration (not every epoch) so the warmup works.
    total_steps = epochs * len(training_dataloader)
    warmup_steps = WARMUP_EPOCHS * len(training_dataloader)
    scheduler = SequentialLR(
        optimizer,
        schedulers=[
            LinearLR(optimizer, start_factor=0.01, total_iters=warmup_steps),
            CosineAnnealingLR(optimizer, T_max=total_steps - warmup_steps, eta_min=1e-5),
        ],
        milestones=[warmup_steps],
    )

    # EMA -> copy to average into
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.999), use_buffers=True)
    save_path = output_dir / "yolox.pth"

    for epoch in range(epochs):
        model.train()
        use_l1= epoch >= epochs - L1_LAST_EPOCHS

        epoch_loss = 0.0

        loss_box = 0.0
        loss_obj = 0.0
        loss_cls = 0.0
        loss_l1 = 0.0
        loss_total = 0.0

        for batch_idx, (images, targets) in enumerate(training_dataloader):
            images=images.to(device)
            targets=with_loss_weights(targets, age_debiasing_ratio).to(device)
            outputs = model(images)

            losses= compute_loss(outputs, targets, use_l1)


            loss = losses.total

            #loss = torch.where(targets[:, 0] == 1, loss * age_debiasing_ratio, loss * (1.0 / age_debiasing_ratio))

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            ema.update_parameters(model)


            loss_total += float(losses.total)
            loss_box += float(losses.iou)
            loss_obj += float(losses.obj)
            loss_cls += float(losses.cls)
            loss_l1 += float(losses.l1)

            if batch_idx % 20 == 0:
                print(f"Epoch [{epoch + 1}/{epochs}] Batch [{batch_idx}/{len(training_dataloader)}] Loss: {loss.item():.4f}")

        n = len(training_dataloader)
        print(
            f"Epoch {epoch + 1}: total {loss_total / n:.3f} box {loss_box / n:.3f} "
            f"obj {loss_obj / n:.3f} cls {loss_cls / n:.3f} l1 {loss_l1 / n:.3f} "
            f"lr {optimizer.param_groups[0]['lr']:.2e}"
        )
        torch.save(ema.module.state_dict(), save_path)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Run YOLOX training")

    parser.add_argument("--nuimages-root", type=str, default=None, help="Path to nuimages folder (has samples folder & v1.0-{split} folder)")
    parser.add_argument("--weights-dir", type=str, default=None, help="Path to weights folder")
    parser.add_argument("--age-debias", action="store_true", help="fine-tune to debias age")
    parser.add_argument("--night-debias", action="store_true", help="fine-tune to debias night")
    parser.add_argument("--loss-ratio", type=float, default=None, help="a child's box counts this many times an adult's")
    parser.add_argument("--sampler-boost", type=float, default=None, help="draw images with children this many times more often")
    parser.add_argument("--recipe", choices=["simple", "complex"], default="simple", help="which training function to run")
    parser.add_argument("--num-epochs", type=int, default=75, help="number of epochs to fine-tune")
    parser.add_argument("--batch-size", type=int, default=32, help="size of training batches")
    parser.add_argument("--output-dir", type=str, default=None, help="path to outputted weights directory ")
    parser.add_argument("--seed", type=int, default=SEED, help="recorded in the run manifest, for reproducibility")
    parser.add_argument("--run-manifest", type=Path, default=RUN_MANIFEST, help="the run manifest to append to")
    args = parser.parse_args()

    data_dir= Path(os.environ["DATA_DIR"]) if os.environ.get("DATA_DIR") else None
    nuimages_dir= Path(args.nuimages_root) if args.nuimages_root else (data_dir / "nuimages" if data_dir else None)
    weights_dir= Path(args.weights_dir) if args.weights_dir else (data_dir / "converted" if data_dir else None)
    #yolox_weights: Path = weights_dir / f"yolox.pt" if weights_dir else None
    output_dir= Path(args.output_dir) if args.output_dir else (data_dir / "method" / "converted" if data_dir else None)

    if nuimages_dir is None or weights_dir is None or output_dir is None:
        print("Set DATA_DIR or pass --nuimages-root, --weights-dir and --output-dir", file=sys.stderr)
        return 1
    yolox_weights: Path = weights_dir / "yolox.pt"

    # If the user didn't pass a loss ratio or sampler boost, use the default of 2.0 if age debiasing is on, else 1.0.
    default = AGE_DEBIAS_DEFAULT if args.age_debias else 1.0
    loss_ratio = args.loss_ratio if args.loss_ratio is not None else default
    sampler_boost = args.sampler_boost if args.sampler_boost is not None else default
    if loss_ratio < 1.0 or sampler_boost < 1.0:
        print("--loss-ratio and --sampler-boost are at least 1 (1 switches the lever off)", file=sys.stderr)
        return 1

    #every experiment entry point records itself in the run manifest
    try:
        run = start_run("make train", ["python -m dbtw.training", *argv], args.seed, args.run_manifest)
    except RunManifestError as e:
        return refuse(e)


    make_deterministic(args.seed)
    torch.uses_deterministic_algorithms(True, warn_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    yolox_model = yolox.build()

    train = train_yolox_complex if args.recipe == "complex" else train_yolox_simple


    print(f"loss ratio {loss_ratio}, sampler boost {sampler_boost}, recipe {args.recipe}")
    status = 0
    try:
        train(yolox_model, yolox_weights, nuimages_dir, output_dir, args.num_epochs, args.batch_size, device,
              loss_ratio, sampler_boost, seed=args.seed)
    except (OSError, ValueError, RuntimeError) as e:
        print(f"Training failed: {e}", file=sys.stderr)
        status = 1
    derived = {"converted/yolox.pt": yolox_weights, "method/converted/yolox.pt": output_dir / "yolox.pt"}
    finish_run(run, status, data_manifest_hashes("make train"), derived, args.run_manifest)
    return status

if __name__ == "__main__":
    main()