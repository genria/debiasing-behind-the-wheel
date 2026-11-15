"""Parts shared by the ports of the two Keras detectors (ALFNet, PRNet).

Both come from Keras 2.0.6 on TensorFlow 1.4 and share ALFNet's code: a Caffe-style ResNet-50
(`keras_alfnet/model/resnet50.py`), anchors (`data_generators.get_anchors`) and the box functions of
`bbox_transform.py` and `bbox_process.py`. Their weights are HDF5 files of named Keras layers. The conversion
scripts store each layer under its Keras name in one `nn.ModuleDict`, `layers`: a convolution's kernel transposed from
(H, W, in, out) to (out, in, H, W), and a batch norm's `running_std`, which holds the variance, as `running_var`.

Behaviour kept from Keras and TensorFlow:

- Images are read by OpenCV as BGR and only the channel means (103.939, 116.779, 123.68) are subtracted.
- A stride-2 layer with TensorFlow's "same" padding pads the bottom and right by more than the top and left; it is
  padded explicitly here (`tf_same_pad`).
- Batch norm uses epsilon 0.001 (`FixedBatchNormalization`).
- Boxes follow the legacy pixel convention (a box from x1 to x2 is x2 - x1 + 1 wide) and are clipped to the last
  pixel; NMS keeps the best box and drops every box whose IoU with it is at least the threshold (`cpu_nms.pyx`).
"""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

BGR_MEAN = (103.939, 116.779, 123.68)  # ALFNet and PRNet config.py, img_channel_mean
BN_EPS = 0.001  # FixedBatchNormalization default epsilon
ANCHOR_STRIDES = (8, 16, 32, 64)  # data_generators.get_anchors, downscale
ANCHOR_SIZES = ((16, 24), (32, 48), (64, 80), (128, 160))  # config.py, anchor_box_scales
ANCHOR_RATIO = 0.41  # config.py, anchor_ratios: width over height
REGR_STDS = (0.1, 0.1, 0.2, 0.2)  # config.py, classifier_regr_std
MIN_BOX_SIZE = 16  # config.py, roi_stride: boxes narrower or shorter than this are dropped before NMS
PRE_NMS_TOP_N = 6000  # config.py, pre_nms_topN
POST_NMS_TOP_N = 100  # config.py, post_nms_topN
NMS_IOU = 0.5  # config.py, overlap_thresh


def prepare(image_bgr: np.ndarray, device: torch.device) -> torch.Tensor:
    """The image as Keras saw it, as a (1, 3, H, W) tensor: BGR float32 minus the channel means."""
    image = torch.as_tensor(image_bgr).to(device).float()
    image = image - torch.tensor(BGR_MEAN, device=device)
    return image.permute(2, 0, 1).unsqueeze(0)


def tf_same_pad(x: torch.Tensor, kernel_size: int, stride: int, value: float = 0.0) -> torch.Tensor:
    """Pad as TensorFlow's "same" padding does: the extra pixel, if any, goes to the bottom and right."""
    padding: list[int] = []
    for size in (x.shape[3], x.shape[2]):  # F.pad takes the last dimension first
        total = max((math.ceil(size / stride) - 1) * stride + kernel_size - size, 0)
        padding += [total // 2, total - total // 2]
    return F.pad(x, padding, value=value)


def conv(in_channels: int, out_channels: int, kernel_size: int, stride: int = 1) -> nn.Conv2d:
    """A Keras `Convolution2D` with bias: "same" padding for stride 1, none (see `tf_same_pad`) otherwise."""
    padding = kernel_size // 2 if stride == 1 else 0
    return nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)


def bn(channels: int) -> nn.BatchNorm2d:
    """ALFNet's `FixedBatchNormalization`: frozen statistics, epsilon 0.001."""
    return nn.BatchNorm2d(channels, eps=BN_EPS)


def resnet50_layers() -> dict[str, nn.Module]:
    """The layers of the Caffe-style ResNet-50 (`resnet50.nn_base`), by Keras name.

    Stage 2 has blocks a-c, stage 3 a-d, stage 4 a-f and stage 5 a-c. Block a of each stage has a projection shortcut
    (`res<s>a_branch1`) and its stride, 1 in stage 2 and 2 elsewhere, on the first 1x1 convolution.
    """
    layers: dict[str, nn.Module] = {"conv1": nn.Conv2d(3, 64, 7, stride=2), "bn_conv1": bn(64)}
    in_channels = 64
    for stage, blocks, width in ((2, "abc", 64), (3, "abcd", 128), (4, "abcdef", 256), (5, "abc", 512)):
        for block in blocks:
            name = f"{stage}{block}"
            stride = 2 if block == "a" and stage > 2 else 1
            layers[f"res{name}_branch2a"] = nn.Conv2d(in_channels, width, 1, stride=stride)
            layers[f"bn{name}_branch2a"] = bn(width)
            layers[f"res{name}_branch2b"] = conv(width, width, 3)
            layers[f"bn{name}_branch2b"] = bn(width)
            layers[f"res{name}_branch2c"] = nn.Conv2d(width, width * 4, 1)
            layers[f"bn{name}_branch2c"] = bn(width * 4)
            if block == "a":
                layers[f"res{name}_branch1"] = nn.Conv2d(in_channels, width * 4, 1, stride=stride)
                layers[f"bn{name}_branch1"] = bn(width * 4)
            in_channels = width * 4
    return layers


def resnet50_stages(layers: nn.ModuleDict, x: torch.Tensor) -> list[torch.Tensor]:
    """Run the ResNet-50 and return stages 3, 4 and 5 (strides 8, 16, 32)."""
    x = F.pad(x, (3, 3, 3, 3))  # ZeroPadding2D((3, 3)) before conv1
    x = F.relu(layers["bn_conv1"](layers["conv1"](x)))
    x = F.max_pool2d(tf_same_pad(x, 3, 2, value=float("-inf")), 3, stride=2)
    outputs: list[torch.Tensor] = []
    for stage, blocks in ((2, "abc"), (3, "abcd"), (4, "abcdef"), (5, "abc")):
        for block in blocks:
            name = f"{stage}{block}"
            y = F.relu(layers[f"bn{name}_branch2a"](layers[f"res{name}_branch2a"](x)))
            y = F.relu(layers[f"bn{name}_branch2b"](layers[f"res{name}_branch2b"](y)))
            y = layers[f"bn{name}_branch2c"](layers[f"res{name}_branch2c"](y))
            shortcut = layers[f"bn{name}_branch1"](layers[f"res{name}_branch1"](x)) if block == "a" else x
            x = F.relu(y + shortcut)
        if stage > 2:
            outputs.append(x)
    return outputs


def anchors(level_sizes: list[tuple[int, int]], height: int, width: int) -> torch.Tensor:
    """All anchors, as ALFNet's `data_generators.get_anchors`, for an image of `height` x `width`.

    Per level: a base box of the level's stride, reshaped to width over height 0.41 (height rounded), scaled to the
    level's two sizes, centred on ((stride - 1) / 2, (stride - 1) / 2), shifted to every cell, row by row, and clipped
    to the image (x2 to width - 1 and y2 to height - 1 when beyond).

    Args:
        level_sizes: (rows, columns) of the four prediction maps.
        height: Image height.
        width: Image width.

    Returns:
        (N, 4) float64, x1 y1 x2 y2, in the order of the predictions.
    """
    all_anchors: list[np.ndarray] = []
    for stride, sizes, (rows, columns) in zip(ANCHOR_STRIDES, ANCHOR_SIZES, level_sizes, strict=True):
        centre = 0.5 * (stride - 1)
        ratio_w = float(stride)
        ratio_h = float(np.round(ratio_w / ANCHOR_RATIO))
        base: list[list[float]] = []
        for size in sizes:
            w = ratio_w * (size / stride)
            h = ratio_h * (size / stride)
            base.append(
                [centre - 0.5 * (w - 1), centre - 0.5 * (h - 1), centre + 0.5 * (w - 1), centre + 0.5 * (h - 1)]
            )
        shift_x, shift_y = np.meshgrid(np.arange(columns) * stride, np.arange(rows) * stride)
        shifts = np.stack([shift_x.ravel(), shift_y.ravel(), shift_x.ravel(), shift_y.ravel()], axis=1)
        level = (np.array(base)[None, :, :] + shifts[:, None, :]).reshape(-1, 4)
        level[:, 0][level[:, 0] < 0] = 0
        level[:, 1][level[:, 1] < 0] = 0
        level[:, 2][level[:, 2] >= width] = width - 1
        level[:, 3][level[:, 3] >= height] = height - 1
        all_anchors.append(level)
    return torch.as_tensor(np.concatenate(all_anchors))


def decode(boxes: torch.Tensor, deltas: torch.Tensor) -> torch.Tensor:
    """ALFNet's `bbox_transform_inv` on deltas scaled by `REGR_STDS`: legacy widths, no -1 on the far corner.

    Args:
        boxes: (N, 4) x1 y1 x2 y2.
        deltas: (N, 4) raw regression outputs.
    """
    deltas = deltas * deltas.new_tensor(REGR_STDS)
    widths = boxes[:, 2] - boxes[:, 0] + 1.0
    heights = boxes[:, 3] - boxes[:, 1] + 1.0
    ctr_x = boxes[:, 0] + 0.5 * widths
    ctr_y = boxes[:, 1] + 0.5 * heights
    pred_x = deltas[:, 0] * widths + ctr_x
    pred_y = deltas[:, 1] * heights + ctr_y
    pred_w = deltas[:, 2].exp() * widths
    pred_h = deltas[:, 3].exp() * heights
    return torch.stack([pred_x - 0.5 * pred_w, pred_y - 0.5 * pred_h, pred_x + 0.5 * pred_w, pred_y + 0.5 * pred_h], 1)


def clip(boxes: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Clip boxes to the image's last pixel, as `bbox_transform.clip_boxes`."""
    limit = boxes.new_tensor([width - 1, height - 1, width - 1, height - 1])
    return torch.minimum(boxes, limit).clamp(min=0)


def legacy_nms_at_least(boxes: torch.Tensor, scores: torch.Tensor, threshold: float) -> torch.Tensor:
    """Greedy NMS as ALFNet's `cpu_nms.pyx`: legacy widths; a box goes when its IoU with a kept box is >= threshold.

    Deviation D1: the Cython loop is replaced by this one, over an IoU matrix computed in float32.

    Returns:
        Indices of the kept boxes, in descending score order.
    """
    order = scores.argsort(descending=True, stable=True)
    boxes = boxes[order]
    areas = (boxes[:, 2] - boxes[:, 0] + 1) * (boxes[:, 3] - boxes[:, 1] + 1)
    inter_w = torch.minimum(boxes[:, None, 2], boxes[None, :, 2]) - torch.maximum(boxes[:, None, 0], boxes[None, :, 0])
    inter_h = torch.minimum(boxes[:, None, 3], boxes[None, :, 3]) - torch.maximum(boxes[:, None, 1], boxes[None, :, 1])
    inter = (inter_w + 1).clamp(min=0) * (inter_h + 1).clamp(min=0)
    overlaps = (inter / (areas[:, None] + areas[None, :] - inter) >= threshold).cpu().numpy()
    suppressed = np.zeros(boxes.shape[0], dtype=bool)
    kept: list[int] = []
    for i in range(boxes.shape[0]):
        if not suppressed[i]:
            kept.append(i)
            suppressed[i + 1 :] |= overlaps[i, i + 1 :]
    return order[torch.tensor(kept, dtype=torch.long, device=boxes.device)]


def final_detections(
    proposals: torch.Tensor, scores: torch.Tensor, deltas: torch.Tensor, score_thr: float, height: int, width: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """The last step's detections, as `bbox_process.pred_det` (ALFNet) and `pred_fr` (PRNet).

    Decode the deltas from the previous step's boxes, clip, drop boxes smaller than `MIN_BOX_SIZE`, keep the
    `PRE_NMS_TOP_N` best, keep scores above `score_thr`, run NMS, keep the `POST_NMS_TOP_N` best.

    Returns:
        Boxes (N, 4) and scores (N,), best first.
    """
    boxes = clip(decode(proposals, deltas), height, width)
    sized = ((boxes[:, 2] - boxes[:, 0] + 1) >= MIN_BOX_SIZE) & ((boxes[:, 3] - boxes[:, 1] + 1) >= MIN_BOX_SIZE)
    boxes, scores = boxes[sized], scores[sized]
    order = scores.argsort(descending=True, stable=True)[:PRE_NMS_TOP_N]
    boxes, scores = boxes[order], scores[order]
    above = scores > score_thr
    boxes, scores = boxes[above], scores[above]
    if boxes.numel() == 0:
        return boxes, scores
    keep = legacy_nms_at_least(boxes, scores, NMS_IOU)[:POST_NMS_TOP_N]
    return boxes[keep], scores[keep]
