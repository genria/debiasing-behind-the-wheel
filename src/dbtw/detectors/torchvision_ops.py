"""Typed access to the torchvision parts the ports use: the boundary module for torchvision, which ships no type stubs.

The ports replace the original frameworks' operators with these (Deviation D1): NMS, class-wise NMS and RoIAlign, and
torchvision's ResNet, whose layer names are those of MMDetection's and Pedestron's ResNets.
"""

import torch
from torchvision import ops  # pyright: ignore[reportMissingTypeStubs]  # torchvision ships no type stubs
from torchvision.models.resnet import (  # pyright: ignore[reportMissingTypeStubs]  # torchvision ships no type stubs
    Bottleneck,
    ResNet,
)

__all__ = ["Bottleneck", "ResNet", "batched_nms", "nms", "roi_align"]


def nms(boxes: torch.Tensor, scores: torch.Tensor, iou_threshold: float) -> torch.Tensor:
    """Indices of the boxes kept by NMS, in descending score order; a box goes when its IoU is > the threshold."""
    return ops.nms(boxes, scores, iou_threshold)


def batched_nms(boxes: torch.Tensor, scores: torch.Tensor, groups: torch.Tensor, iou_threshold: float) -> torch.Tensor:
    """NMS within each group (class or level); indices in descending score order."""
    return ops.batched_nms(boxes, scores, groups, iou_threshold)


def roi_align(
    features: torch.Tensor,
    rois: torch.Tensor,
    output_size: int,
    spatial_scale: float,
    sampling_ratio: int,
    aligned: bool,
) -> torch.Tensor:
    """RoIAlign of (N, 5) rois (batch index, x1, y1, x2, y2) on (1, C, H, W) features: (N, C, size, size).

    With deterministic algorithms on, torchvision replaces its CUDA kernel by a Python version it compiles with
    `torch.compile`, so that the backward pass is deterministic; compiling needs a C compiler, which the image does
    not have. The CUDA forward kernel computes each output value in one thread, without atomic additions, so it is
    deterministic already, and inference runs no backward pass. The flag is therefore off for this call only.
    """
    enabled = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(False)
    try:
        return ops.roi_align(  # pyright: ignore[reportUnknownMemberType]  # output_size's type alias is not exported
            features, rois, output_size, spatial_scale=spatial_scale, sampling_ratio=sampling_ratio, aligned=aligned
        )
    finally:
        torch.use_deterministic_algorithms(enabled)
