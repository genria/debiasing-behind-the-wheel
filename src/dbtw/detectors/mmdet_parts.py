"""Parts shared by the ports of the four MMDetection detectors (YOLOX, RetinaNet, Faster R-CNN, Cascade R-CNN).

Each part follows MMDetection 3.1.0, the version the authors ran (their README), and mmcv 2.0, on which it runs.
The settings come from the configuration each checkpoint carries in its `meta["config"]`; the 3.1.0 configurations
of the same models give the same test settings. Module and attribute names follow MMDetection's, so the checkpoints'
keys load unchanged: an mmcv `ConvModule` keeps its convolution under `.conv`, which `ConvModule` here mirrors.

Test-time preprocessing, as MMDetection's `LoadImageFromFile`, `Resize(keep_ratio=True)` and `DetDataPreprocessor`:

1. read the image with OpenCV, as BGR `uint8`
2. resize it with `cv2.resize` (bilinear) to the largest size that fits the test scale, each side rounded as
   `int(side * factor + 0.5)`
3. convert to RGB, subtract the mean and divide by the standard deviation
4. pad on the right and bottom with zeros to a multiple of the size divisor

Boxes are predicted on the resized image, clipped to it, and divided by the resize factors of width and height.
"""

from dataclasses import dataclass

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .torchvision_ops import ResNet, batched_nms

MEAN_RGB = (123.675, 116.28, 103.53)  # checkpoints' config, Normalize mean
STD_RGB = (58.395, 57.12, 57.375)  # checkpoints' config, Normalize std
SIZE_DIVISOR = 32  # checkpoints' config, Pad size_divisor
WH_RATIO_CLIP = 16 / 1000  # MMDetection DeltaXYWHBBoxCoder default: largest log-scale change of a box side


@dataclass(frozen=True)
class Prepared:
    """An image ready for a detector, and what is needed to map its boxes back.

    Attributes:
        tensor: (1, 3, H, W) float32, the normalised, padded image.
        height: Height of the resized image before padding (MMDetection's `img_shape`).
        width: Width of the resized image before padding.
        scale_x: Resized width over original width.
        scale_y: Resized height over original height.
    """

    tensor: torch.Tensor
    height: int
    width: int
    scale_x: float
    scale_y: float


def rescale_keep_ratio(image: np.ndarray, scale: tuple[int, int]) -> tuple[np.ndarray, float, float]:
    """Resize an image to the largest size within `scale` (long side, short side), as mmcv's `imrescale`.

    Returns the resized image and the resize factors of width and height.
    """
    height, width = image.shape[:2]
    factor = min(max(scale) / max(height, width), min(scale) / min(height, width))
    new_width, new_height = int(width * factor + 0.5), int(height * factor + 0.5)
    resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
    return resized, new_width / width, new_height / height


def prepare(image_bgr: np.ndarray, scale: tuple[int, int], device: torch.device) -> Prepared:
    """Resize, normalise and pad an image as MMDetection's test pipeline does (module docstring, steps 2-4).

    Args:
        image_bgr: (H, W, 3) uint8, as OpenCV reads it.
        scale: The test scale, (long side, short side).
        device: Where to put the tensor.
    """
    resized, scale_x, scale_y = rescale_keep_ratio(image_bgr, scale)
    height, width = resized.shape[:2]
    rgb = torch.as_tensor(np.ascontiguousarray(resized[:, :, ::-1])).to(device)
    tensor = rgb.permute(2, 0, 1).float()
    mean = torch.tensor(MEAN_RGB, device=device).view(3, 1, 1)
    std = torch.tensor(STD_RGB, device=device).view(3, 1, 1)
    tensor = (tensor - mean) / std
    pad_h = -height % SIZE_DIVISOR
    pad_w = -width % SIZE_DIVISOR
    tensor = F.pad(tensor, (0, pad_w, 0, pad_h), value=0.0)
    return Prepared(tensor.unsqueeze(0), height, width, scale_x, scale_y)


class ConvModule(nn.Module):
    """A convolution with an optional ReLU, named as mmcv's `ConvModule` (its weights under `.conv`)."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, relu: bool = False):
        """Build a convolution with bias and "same" padding."""
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=kernel_size // 2)
        self.relu = relu

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the convolution, then the ReLU if any."""
        x = self.conv(x)
        return F.relu(x) if self.relu else x


class FPN(nn.Module):
    """MMDetection's `FPN` for in_channels (256, 512, 1024, 2048) and 256 output channels.

    Lateral 1x1 convolutions, a top-down path with nearest upsampling to the lower level's size, 3x3 output
    convolutions, and extra levels: max pooling for the R-CNNs (`add_extra_convs=False`), or stride-2 convolutions
    on C5 then on the previous output for RetinaNet (`add_extra_convs="on_input"`).
    """

    def __init__(self, start_level: int, extra_convs_on_input: bool, num_outs: int = 5):
        """Build the FPN.

        Args:
            start_level: First backbone stage used (0 uses C2, 1 starts at C3).
            extra_convs_on_input: Whether the extra levels are convolutions on C5 (RetinaNet) or max pooling.
            num_outs: Number of output levels.
        """
        super().__init__()
        in_channels = (256, 512, 1024, 2048)[start_level:]
        self.start_level = start_level
        self.num_outs = num_outs
        self.extra_convs_on_input = extra_convs_on_input
        self.lateral_convs = nn.ModuleList(ConvModule(c, 256, 1) for c in in_channels)
        fpn_convs = [ConvModule(256, 256, 3) for _ in in_channels]
        if extra_convs_on_input:
            extra = num_outs - len(in_channels)
            fpn_convs += [ConvModule(2048 if i == 0 else 256, 256, 3, stride=2) for i in range(extra)]
        self.fpn_convs = nn.ModuleList(fpn_convs)

    def forward(self, features: list[torch.Tensor]) -> list[torch.Tensor]:
        """Map backbone features C2-C5 to the pyramid levels, finest first."""
        inputs = features[self.start_level :]
        laterals = [conv(x) for conv, x in zip(self.lateral_convs, inputs, strict=True)]
        for i in range(len(laterals) - 1, 0, -1):
            laterals[i - 1] = laterals[i - 1] + F.interpolate(laterals[i], size=laterals[i - 1].shape[2:])
        outs = [self.fpn_convs[i](lateral) for i, lateral in enumerate(laterals)]
        if self.extra_convs_on_input:
            outs.append(self.fpn_convs[len(laterals)](inputs[-1]))
            for i in range(len(laterals) + 1, self.num_outs):
                outs.append(self.fpn_convs[i](outs[-1]))
        else:
            while len(outs) < self.num_outs:
                outs.append(F.max_pool2d(outs[-1], 1, stride=2))
        return outs


def resnet_stages(backbone: ResNet, x: torch.Tensor) -> list[torch.Tensor]:
    """Run a torchvision ResNet's stem and four stages, returning C2-C5 (its pooling and classifier are unused)."""
    x = backbone.maxpool(backbone.relu(backbone.bn1(backbone.conv1(x))))
    outs: list[torch.Tensor] = []
    for stage in (backbone.layer1, backbone.layer2, backbone.layer3, backbone.layer4):
        x = stage(x)
        outs.append(x)
    return outs


def base_anchors(base_size: float, scales: list[float], ratios: list[float]) -> torch.Tensor:
    """Anchors centred on (0, 0), as MMDetection's `AnchorGenerator.gen_single_level_base_anchors`.

    Ratio-major order (`scale_major=True`): all scales of the first ratio, then the next. A ratio is height over
    width. Returns (len(ratios) * len(scales), 4) float32, x1 y1 x2 y2.
    """
    scale_t = torch.tensor(scales, dtype=torch.float32)
    h_ratios = torch.sqrt(torch.tensor(ratios, dtype=torch.float32))
    w_ratios = 1 / h_ratios
    ws = (base_size * w_ratios[:, None] * scale_t[None, :]).reshape(-1)
    hs = (base_size * h_ratios[:, None] * scale_t[None, :]).reshape(-1)
    return torch.stack([-0.5 * ws, -0.5 * hs, 0.5 * ws, 0.5 * hs], dim=-1)


def grid_anchors(base: torch.Tensor, stride: int, height: int, width: int) -> torch.Tensor:
    """Shift base anchors to every cell of a feature map, row by row, all anchors of a cell together.

    Returns (height * width * A, 4), on the base anchors' device.
    """
    shift_x = torch.arange(width, device=base.device, dtype=torch.float32) * stride
    shift_y = torch.arange(height, device=base.device, dtype=torch.float32) * stride
    yy, xx = torch.meshgrid(shift_y, shift_x, indexing="ij")
    shifts = torch.stack([xx.reshape(-1), yy.reshape(-1), xx.reshape(-1), yy.reshape(-1)], dim=-1)
    return (shifts[:, None, :] + base[None, :, :]).reshape(-1, 4)


def decode_deltas(
    priors: torch.Tensor,
    deltas: torch.Tensor,
    stds: tuple[float, float, float, float],
    max_height: int,
    max_width: int,
) -> torch.Tensor:
    """Apply (dx, dy, dw, dh) deltas to boxes and clip to the image, as MMDetection's `delta2bbox`.

    Args:
        priors: (N, 4) anchors or proposals, x1 y1 x2 y2.
        deltas: (N, 4) predicted deltas; the means are zero in every config used here.
        stds: The coder's target standard deviations.
        max_height: Height to clip to.
        max_width: Width to clip to.

    Returns:
        (N, 4) boxes, x1 y1 x2 y2.
    """
    deltas = deltas * deltas.new_tensor(stds)
    centres = (priors[:, :2] + priors[:, 2:]) * 0.5
    sizes = priors[:, 2:] - priors[:, :2]
    max_ratio = abs(float(np.log(WH_RATIO_CLIP)))
    new_centres = centres + sizes * deltas[:, :2]
    new_sizes = sizes * deltas[:, 2:].clamp(min=-max_ratio, max=max_ratio).exp()
    boxes = torch.cat([new_centres - new_sizes * 0.5, new_centres + new_sizes * 0.5], dim=-1)
    boxes[:, 0::2] = boxes[:, 0::2].clamp(min=0, max=max_width)
    boxes[:, 1::2] = boxes[:, 1::2].clamp(min=0, max=max_height)
    return boxes


def top_scores(scores: torch.Tensor, score_thr: float, topk: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Keep the `topk` highest (box, class) scores above `score_thr`, as MMDetection's `filter_scores_and_topk`.

    Args:
        scores: (N, C) class scores.
        score_thr: Scores must be greater than this.
        topk: How many to keep at most.

    Returns:
        The kept scores, the index of each one's box, and its class, in descending score order.
    """
    valid = scores > score_thr
    kept = scores[valid]
    indices = torch.nonzero(valid)
    kept, order = kept.sort(descending=True)
    count = min(topk, indices.shape[0])
    picked = indices[order[:count]]
    return kept[:count], picked[:, 0], picked[:, 1]


def class_nms(
    boxes: torch.Tensor, scores: torch.Tensor, labels: torch.Tensor, iou_threshold: float, max_per_img: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Non-maximum suppression within each class, then the `max_per_img` best, as mmcv's `batched_nms`.

    Deviation D1: mmcv's NMS kernel is replaced by torchvision's `batched_nms`; both suppress a box whose IoU with a
    higher-scoring box of its class is greater than the threshold.

    Returns:
        The kept boxes, scores and labels, in descending score order.
    """
    if boxes.numel() == 0:
        return boxes, scores, labels
    keep = batched_nms(boxes, scores, labels, iou_threshold)[:max_per_img]
    return boxes[keep], scores[keep], labels[keep]


def to_original(boxes: torch.Tensor, prepared: Prepared) -> torch.Tensor:
    """Map boxes on the resized image back to the original image's pixels."""
    return boxes / boxes.new_tensor([prepared.scale_x, prepared.scale_y, prepared.scale_x, prepared.scale_y])
