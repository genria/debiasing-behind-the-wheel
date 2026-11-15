"""Cascade R-CNN with a ResNeXt-101 64x4d FPN backbone, ported from MMDetection: the box branch of a Cascade Mask R-CNN.

The checkpoint is the model zoo's `cascade_mask_rcnn_x101_64x4d_fpn_mstrain_3x_coco_20210719_210311-d3e64ba0.pth`,
whose embedded config is `cascade_mask_rcnn_x101_64x4d_fpn_mstrain_3x_coco.py`. The paper calls the detector
Cascade R-CNN; the authors' checkpoint is a Cascade *Mask* R-CNN. Its mask heads (`roi_head.mask_head.*`) are dropped
by the conversion script: they run after the boxes are final and do not change them, and the protocol reads boxes
only. The other layer names are MMDetection's, so the rest of the state dict loads without renaming.

The backbone, neck, RPN, RoI extraction and box heads are Faster R-CNN's (`faster_rcnn`). The RoI head has three
stages, each a `Shared2FCBBoxHead` with class-agnostic deltas, with coder standard deviations (0.1, 0.1, 0.2, 0.2),
(0.05, 0.05, 0.1, 0.1) and (0.033, 0.033, 0.067, 0.067). At test time, as MMDetection's `CascadeRoIHead`:

1. Stage 1 runs on the RPN's proposals; stages 2 and 3 on the boxes the previous stage regressed, each clipped to
   the resized image.
2. The class logits of the three stages are averaged.
3. The final boxes are stage 3's deltas applied to the boxes stage 3 ran on; then softmax, score threshold 0.05,
   NMS at IoU 0.5 per class and the 100 best, as in Faster R-CNN.

Deviation D1: as Faster R-CNN's port.
"""

import torch
from torch import nn

from .faster_rcnn import (
    ROI_STRIDES,
    RPN_RATIOS,
    RPN_SCALES,
    RPNHead,
    Shared2FCBBoxHead,
    final_detections,
    proposals,
    roi_features,
)
from .mmdet_parts import FPN, Prepared, decode_deltas, resnet_stages
from .retinanet import resnext101_64x4d

TEST_SCALE = (1333, 800)  # checkpoint config, test_pipeline img_scale
STAGE_STDS = (
    (0.1, 0.1, 0.2, 0.2),
    (0.05, 0.05, 0.1, 0.1),
    (0.033, 0.033, 0.067, 0.067),
)  # checkpoint config, roi_head bbox_head[i] bbox_coder target_stds


class CascadeRoIHead(nn.Module):
    """Holds the three stages' box heads under MMDetection's name, `roi_head.bbox_head.<stage>`."""

    def __init__(self):
        """Build one class-agnostic box head per stage."""
        super().__init__()
        self.bbox_head = nn.ModuleList(Shared2FCBBoxHead(class_agnostic=True) for _ in STAGE_STDS)


class CascadeRCNN(nn.Module):
    """The detector without its mask branch, with MMDetection's attribute names."""

    def __init__(self):
        """Build the backbone, neck and heads; weights come from `load_state_dict`."""
        super().__init__()
        self.backbone = resnext101_64x4d()
        del self.backbone.fc  # the classifier is not part of the detector
        self.neck = FPN(start_level=0, extra_convs_on_input=False)
        self.rpn_head = RPNHead(len(RPN_SCALES) * len(RPN_RATIOS))
        self.roi_head = CascadeRoIHead()

    def features(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Pyramid levels P2-P6 for a (1, 3, H, W) image."""
        return self.neck(resnet_stages(self.backbone, x))


def build() -> CascadeRCNN:
    """The Cascade R-CNN, in eval mode, without weights."""
    return CascadeRCNN().eval()


@torch.no_grad()
def detect(model: CascadeRCNN, prepared: Prepared) -> tuple[torch.Tensor, torch.Tensor]:
    """Person detections for one prepared image (`mmdet_parts.prepare` at `TEST_SCALE`).

    Returns:
        Boxes (N, 4) float32, x1 y1 x2 y2 in original-image pixels, and their scores (N,), best first.
    """
    levels = model.features(prepared.tensor)
    rois = proposals([model.rpn_head(level) for level in levels], prepared)
    if rois.numel() == 0:
        return rois, rois.new_zeros(0)
    heads = model.roi_head.bbox_head
    logits_1, deltas = heads[0](roi_features(levels[: len(ROI_STRIDES)], rois))
    rois = decode_deltas(rois, deltas, STAGE_STDS[0], prepared.height, prepared.width)
    logits_2, deltas = heads[1](roi_features(levels[: len(ROI_STRIDES)], rois))
    rois = decode_deltas(rois, deltas, STAGE_STDS[1], prepared.height, prepared.width)
    logits_3, deltas = heads[2](roi_features(levels[: len(ROI_STRIDES)], rois))
    mean_logits = (logits_1 + logits_2 + logits_3) / len(STAGE_STDS)
    return final_detections(rois, mean_logits, deltas, STAGE_STDS[2], prepared)
