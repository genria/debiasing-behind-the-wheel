"""Faster R-CNN with a ResNeXt-101 64x4d FPN backbone, ported from MMDetection.

The checkpoint is the model zoo's `faster_rcnn_x101_64x4d_fpn_mstrain_3x_coco_20210524_124528-26c63de6.pth` (D5),
whose embedded config is `faster_rcnn_x101_64x4d_fpn_mstrain_3x_coco.py`. Layer names are MMDetection's
(`backbone.*`, `neck.*`, `rpn_head.*`, `roi_head.bbox_head.*`), so its state dict loads without renaming. The region
proposal network, RoI feature extraction and box head defined here are also Cascade R-CNN's.

- Backbone: ResNeXt-101 64x4d, as RetinaNet's.
- Neck: FPN from C2, with one extra level by max pooling, giving P2-P6.
- RPN: a 3x3 convolution with ReLU, then 3 anchors (scale 8, ratios 0.5, 1, 2) x 1 sigmoid score and 3 x 4 deltas
  per location. Per level the 1,000 best anchors; boxes decoded and clipped; boxes with zero width or height dropped;
  NMS at IoU 0.7 within each level; the 1,000 best proposals kept, on the resized image.
- RoI head: RoIAlign 7x7 (aligned, adaptive sampling) on P2-P5, each proposal on level
  floor(log2(sqrt(area) / 56 + 1e-6)) clamped to 0-3; two shared 1,024-wide FC layers with ReLU; 81 softmax scores
  (the last is background) and 80 x 4 class-specific deltas (stds 0.1, 0.1, 0.2, 0.2).
- Test: boxes decoded, clipped and mapped to the original image; every (box, class) score above 0.05; NMS at IoU
  0.5 per class; the 100 best kept.

Deviation D1: mmcv's RoIAlign is replaced by `torchvision.ops.roi_align` (aligned, the same adaptive sampling), and
the other MMDetection operators by plain PyTorch and torchvision (see `mmdet_parts`).
"""

import torch
from torch import nn
from torch.nn import functional as F

from .mmdet_parts import FPN, Prepared, base_anchors, class_nms, decode_deltas, grid_anchors, resnet_stages, to_original
from .retinanet import NUM_CLASSES, PERSON, resnext101_64x4d
from .torchvision_ops import batched_nms, roi_align

TEST_SCALE = (1333, 800)  # checkpoint config, test_pipeline img_scale
RPN_STRIDES = (4, 8, 16, 32, 64)  # checkpoint config, rpn_head anchor_generator strides
RPN_SCALES = (8.0,)  # checkpoint config, rpn_head anchor_generator scales
RPN_RATIOS = (0.5, 1.0, 2.0)  # checkpoint config, rpn_head anchor_generator ratios
RPN_NMS_PRE = 1000  # checkpoint config, test_cfg rpn nms_pre
RPN_NMS_IOU = 0.7  # checkpoint config, test_cfg rpn nms iou_threshold
RPN_MAX_PER_IMG = 1000  # checkpoint config, test_cfg rpn max_per_img
RPN_STDS = (1.0, 1.0, 1.0, 1.0)  # checkpoint config, rpn_head bbox_coder target_stds
ROI_STRIDES = (4, 8, 16, 32)  # checkpoint config, bbox_roi_extractor featmap_strides
ROI_SIZE = 7  # checkpoint config, RoIAlign output_size
FINEST_SCALE = 56  # MMDetection SingleRoIExtractor default finest_scale
RCNN_STDS = (0.1, 0.1, 0.2, 0.2)  # checkpoint config, bbox_head bbox_coder target_stds
RCNN_SCORE_THR = 0.05  # checkpoint config, test_cfg rcnn score_thr
RCNN_NMS_IOU = 0.5  # checkpoint config, test_cfg rcnn nms iou_threshold
RCNN_MAX_PER_IMG = 100  # checkpoint config, test_cfg rcnn max_per_img


class RPNHead(nn.Module):
    """MMDetection's `RPNHead` with one convolution: shared over pyramid levels."""

    def __init__(self, num_anchors: int):
        """Build the head for `num_anchors` anchors per location."""
        super().__init__()
        self.rpn_conv = nn.Conv2d(256, 256, 3, padding=1)
        self.rpn_cls = nn.Conv2d(256, num_anchors, 1)
        self.rpn_reg = nn.Conv2d(256, num_anchors * 4, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Objectness logits (1, A, H, W) and deltas (1, A*4, H, W) for one level."""
        x = F.relu(self.rpn_conv(x))
        return self.rpn_cls(x), self.rpn_reg(x)


class Shared2FCBBoxHead(nn.Module):
    """MMDetection's `Shared2FCBBoxHead`: two shared FC layers, then class scores and box deltas."""

    def __init__(self, class_agnostic: bool):
        """Build the head; `class_agnostic` gives one set of deltas instead of one per class."""
        super().__init__()
        self.shared_fcs = nn.ModuleList([nn.Linear(256 * ROI_SIZE * ROI_SIZE, 1024), nn.Linear(1024, 1024)])
        self.fc_cls = nn.Linear(1024, NUM_CLASSES + 1)
        self.fc_reg = nn.Linear(1024, 4 if class_agnostic else NUM_CLASSES * 4)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Class logits (N, 81) and deltas (N, 4 or 320) for (N, 256, 7, 7) RoI features."""
        x = x.flatten(1)
        for fc in self.shared_fcs:
            x = F.relu(fc(x))
        return self.fc_cls(x), self.fc_reg(x)


class StandardRoIHead(nn.Module):
    """Holds the box head under MMDetection's name, `roi_head.bbox_head`."""

    def __init__(self):
        """Build the class-specific box head."""
        super().__init__()
        self.bbox_head = Shared2FCBBoxHead(class_agnostic=False)


def proposals(rpn_outputs: list[tuple[torch.Tensor, torch.Tensor]], prepared: Prepared) -> torch.Tensor:
    """The RPN's proposals on the resized image, as MMDetection's `RPNHead.predict_by_feat` (module docstring).

    Returns:
        (N, 4) boxes, x1 y1 x2 y2, best first.
    """
    anchors = [base_anchors(stride, list(RPN_SCALES), list(RPN_RATIOS)) for stride in RPN_STRIDES]
    boxes: list[torch.Tensor] = []
    scores: list[torch.Tensor] = []
    levels: list[torch.Tensor] = []
    for level, ((logits, deltas), base, stride) in enumerate(zip(rpn_outputs, anchors, RPN_STRIDES, strict=True)):
        height, width = logits.shape[2:]
        priors = grid_anchors(base.to(logits.device), stride, height, width)
        level_scores = logits[0].permute(1, 2, 0).reshape(-1).sigmoid()
        level_deltas = deltas[0].permute(1, 2, 0).reshape(-1, 4)
        if level_scores.shape[0] > RPN_NMS_PRE:
            level_scores, order = level_scores.sort(descending=True)
            level_scores = level_scores[:RPN_NMS_PRE]
            level_deltas = level_deltas[order[:RPN_NMS_PRE]]
            priors = priors[order[:RPN_NMS_PRE]]
        boxes.append(decode_deltas(priors, level_deltas, RPN_STDS, prepared.height, prepared.width))
        scores.append(level_scores)
        levels.append(torch.full_like(level_scores, level, dtype=torch.long))
    all_boxes, all_scores, all_levels = torch.cat(boxes), torch.cat(scores), torch.cat(levels)
    sized = (all_boxes[:, 2] > all_boxes[:, 0]) & (all_boxes[:, 3] > all_boxes[:, 1])  # min_bbox_size=0
    all_boxes, all_scores, all_levels = all_boxes[sized], all_scores[sized], all_levels[sized]
    keep = batched_nms(all_boxes, all_scores, all_levels, RPN_NMS_IOU)[:RPN_MAX_PER_IMG]
    return all_boxes[keep]


def roi_features(levels: list[torch.Tensor], rois: torch.Tensor) -> torch.Tensor:
    """RoIAlign features for each box from its pyramid level, as MMDetection's `SingleRoIExtractor`.

    Args:
        levels: P2-P5, each (1, 256, H, W).
        rois: (N, 4) boxes on the resized image.

    Returns:
        (N, 256, 7, 7).
    """
    scale = torch.sqrt((rois[:, 2] - rois[:, 0]) * (rois[:, 3] - rois[:, 1]))
    target = torch.floor(torch.log2(scale / FINEST_SCALE + 1e-6)).clamp(min=0, max=len(ROI_STRIDES) - 1).long()
    features = rois.new_zeros(rois.shape[0], 256, ROI_SIZE, ROI_SIZE)
    indexed = torch.cat([rois.new_zeros(rois.shape[0], 1), rois], dim=1)  # batch index 0
    for level, (feature, stride) in enumerate(zip(levels, ROI_STRIDES, strict=False)):
        chosen = torch.nonzero(target == level).squeeze(1)
        if chosen.numel() > 0:
            features[chosen] = roi_align(
                feature, indexed[chosen], ROI_SIZE, spatial_scale=1 / stride, sampling_ratio=0, aligned=True
            )
    return features


def final_detections(
    rois: torch.Tensor,
    logits: torch.Tensor,
    deltas: torch.Tensor,
    stds: tuple[float, float, float, float],
    prepared: Prepared,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Person detections from the last box head, as MMDetection's `BBoxHead.predict_by_feat` and `multiclass_nms`.

    Args:
        rois: (N, 4) boxes the deltas apply to, on the resized image.
        logits: (N, 81) class logits.
        deltas: (N, 4) class-agnostic or (N, 320) class-specific deltas.
        stds: The last head's coder standard deviations.
        prepared: The image's resize factors and resized size.

    Returns:
        Boxes (M, 4) in original-image pixels and their scores (M,), best first.
    """
    scores = F.softmax(logits, dim=-1)[:, :NUM_CLASSES]
    per_class = deltas.shape[1] // 4
    repeated = rois.repeat_interleave(per_class, dim=0)
    boxes = decode_deltas(repeated, deltas.reshape(-1, 4), stds, prepared.height, prepared.width)
    boxes = to_original(boxes, prepared).reshape(rois.shape[0], per_class, 4)
    boxes = boxes.expand(rois.shape[0], NUM_CLASSES, 4).reshape(-1, 4)
    labels = torch.arange(NUM_CLASSES, device=scores.device).repeat(rois.shape[0])
    flat = scores.reshape(-1)
    valid = flat > RCNN_SCORE_THR
    boxes, flat, labels = class_nms(boxes[valid], flat[valid], labels[valid], RCNN_NMS_IOU, RCNN_MAX_PER_IMG)
    person = labels == PERSON
    return boxes[person], flat[person]


class FasterRCNN(nn.Module):
    """The whole detector, with MMDetection's attribute names."""

    def __init__(self):
        """Build the backbone, neck and heads; weights come from `load_state_dict`."""
        super().__init__()
        self.backbone = resnext101_64x4d()
        del self.backbone.fc  # the classifier is not part of the detector
        self.neck = FPN(start_level=0, extra_convs_on_input=False)
        self.rpn_head = RPNHead(len(RPN_SCALES) * len(RPN_RATIOS))
        self.roi_head = StandardRoIHead()

    def features(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Pyramid levels P2-P6 for a (1, 3, H, W) image."""
        return self.neck(resnet_stages(self.backbone, x))


def build() -> FasterRCNN:
    """The Faster R-CNN, in eval mode, without weights."""
    return FasterRCNN().eval()


@torch.no_grad()
def detect(model: FasterRCNN, prepared: Prepared) -> tuple[torch.Tensor, torch.Tensor]:
    """Person detections for one prepared image (`mmdet_parts.prepare` at `TEST_SCALE`).

    Returns:
        Boxes (N, 4) float32, x1 y1 x2 y2 in original-image pixels, and their scores (N,), best first.
    """
    levels = model.features(prepared.tensor)
    rois = proposals([model.rpn_head(level) for level in levels], prepared)
    if rois.numel() == 0:
        return rois, rois.new_zeros(0)
    logits, deltas = model.roi_head.bbox_head(roi_features(levels[: len(ROI_STRIDES)], rois))
    return final_detections(rois, logits, deltas, RCNN_STDS, prepared)
