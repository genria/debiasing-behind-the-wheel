"""Parts shared by the ports of the two Pedestron detectors (CSP, MGAN).

Pedestron is built on MMDetection 1.x and mmcv 0.x. Its test path (`mmdet.apis.inference_detector`, as its
`tools/demo.py` calls it) differs from MMDetection 3.x in three ways that change outputs:

- `ImageTransform` resizes with mmcv's `imrescale`, like MMDetection 3.x, but keeps one scalar resize factor (the
  `min()` in `imrescale`) instead of one per axis.
- Its NMS kernel computes IoU in the legacy pixel convention, where a box from x1 to x2 is x2 - x1 + 1 pixels wide.
- Its box decoders clip to the image's last pixel (width - 1, height - 1), not to its edge.

Normalisation and padding are as MMDetection 3.x: RGB, the ImageNet mean and standard deviation, zero padding on the
right and bottom to a multiple of the size divisor.
"""

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from .mmdet_parts import MEAN_RGB, STD_RGB, Prepared
from .torchvision_ops import nms


def prepare(image_bgr: np.ndarray, scale: tuple[int, int], size_divisor: int, device: torch.device) -> Prepared:
    """Resize, normalise and pad an image as Pedestron's `ImageTransform` (keep ratio, no flip).

    `Prepared.scale_x` and `scale_y` both hold the scalar resize factor, which Pedestron divides boxes by.
    """
    height, width = image_bgr.shape[:2]
    factor = min(max(scale) / max(height, width), min(scale) / min(height, width))
    new_width, new_height = int(width * factor + 0.5), int(height * factor + 0.5)
    resized = cv2.resize(image_bgr, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
    rgb = torch.as_tensor(np.ascontiguousarray(resized[:, :, ::-1])).to(device)
    tensor = rgb.permute(2, 0, 1).float()
    mean = torch.tensor(MEAN_RGB, device=device).view(3, 1, 1)
    std = torch.tensor(STD_RGB, device=device).view(3, 1, 1)
    tensor = (tensor - mean) / std
    tensor = F.pad(tensor, (0, -new_width % size_divisor, 0, -new_height % size_divisor), value=0.0)
    return Prepared(tensor.unsqueeze(0), new_height, new_width, factor, factor)


def legacy_nms(boxes: torch.Tensor, scores: torch.Tensor, iou_threshold: float) -> torch.Tensor:
    """NMS with Pedestron's IoU, in which a box from x1 to x2 is x2 - x1 + 1 pixels wide.

    Deviation D1: Pedestron's CUDA kernel is replaced by torchvision's `nms` on the boxes with their far edges moved
    out by one pixel, which gives the legacy IoU exactly. Both suppress a box whose IoU with a higher-scoring kept box
    is greater than the threshold.

    Returns:
        Indices of the kept boxes, in descending score order.
    """
    return nms(boxes + boxes.new_tensor([0.0, 0.0, 1.0, 1.0]), scores, iou_threshold)


def legacy_delta2bbox(
    rois: torch.Tensor,
    deltas: torch.Tensor,
    stds: tuple[float, float, float, float],
    max_height: int,
    max_width: int,
) -> torch.Tensor:
    """Apply deltas to boxes as mmdet 1.x's `delta2bbox`: legacy pixel widths, clipped to the last pixel.

    Args:
        rois: (N, 4) boxes, x1 y1 x2 y2.
        deltas: (N, 4) deltas (the means are zero in every config used here).
        stds: The coder's target standard deviations.
        max_height: Height of the image the boxes lie on.
        max_width: Width of the image the boxes lie on.

    Returns:
        (N, 4) boxes, x1 y1 x2 y2.
    """
    deltas = deltas * deltas.new_tensor(stds)
    max_ratio = abs(float(np.log(16 / 1000)))  # mmdet 1.x delta2bbox default wh_ratio_clip
    dw = deltas[:, 2].clamp(min=-max_ratio, max=max_ratio)
    dh = deltas[:, 3].clamp(min=-max_ratio, max=max_ratio)
    px = (rois[:, 0] + rois[:, 2]) * 0.5
    py = (rois[:, 1] + rois[:, 3]) * 0.5
    pw = rois[:, 2] - rois[:, 0] + 1.0
    ph = rois[:, 3] - rois[:, 1] + 1.0
    gw = pw * dw.exp()
    gh = ph * dh.exp()
    gx = px + pw * deltas[:, 0]
    gy = py + ph * deltas[:, 1]
    return torch.stack(
        [
            (gx - gw * 0.5 + 0.5).clamp(min=0, max=max_width - 1),
            (gy - gh * 0.5 + 0.5).clamp(min=0, max=max_height - 1),
            (gx + gw * 0.5 - 0.5).clamp(min=0, max=max_width - 1),
            (gy + gh * 0.5 - 0.5).clamp(min=0, max=max_height - 1),
        ],
        dim=-1,
    )
