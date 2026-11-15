"""RetinaNet with a ResNeXt-101 64x4d FPN backbone, ported from MMDetection.

The checkpoint is the model zoo's `retinanet_x101_64x4d_fpn_mstrain_3x_coco_20210719_051838-022c2187.pth`, whose
embedded config is `retinanet_x101_64x4d_fpn_mstrain_640-800_3x_coco.py`. Layer names are MMDetection's
(`backbone.*`, `neck.*`, `bbox_head.*`), so its state dict loads without renaming.

- Backbone: ResNeXt-101, 64 groups of width 4, stride on the 3x3 convolution (`style="pytorch"`), batch norm
  frozen. This is torchvision's `ResNet` with the same layer names.
- Neck: FPN from C3, with two extra stride-2 convolutions starting from C5 (`add_extra_convs="on_input"`), giving
  P3-P7.
- Head: four 3x3 convolutions with ReLU per branch, then 9 anchors x 80 classes (sigmoid) and 9 x 4 deltas.
- Test: the image resized to fit (1333, 800); per level the 1,000 best (anchor, class) scores above 0.05; boxes
  decoded and clipped; boxes with zero width or height dropped; NMS at IoU 0.5 per class; the 100 best kept.

Deviation D1: the MMDetection operators are replaced by plain PyTorch and torchvision (see `mmdet_parts`).
"""

import torch
from torch import nn

from .mmdet_parts import (
    FPN,
    ConvModule,
    Prepared,
    base_anchors,
    class_nms,
    decode_deltas,
    grid_anchors,
    resnet_stages,
    to_original,
    top_scores,
)
from .torchvision_ops import Bottleneck, ResNet

TEST_SCALE = (1333, 800)  # checkpoint config, test_pipeline img_scale
NUM_CLASSES = 80  # COCO
PERSON = 0  # COCO class index of "person"
STRIDES = (8, 16, 32, 64, 128)  # checkpoint config, anchor_generator strides
OCTAVE_BASE_SCALE = 4  # checkpoint config, anchor_generator
SCALES_PER_OCTAVE = 3  # checkpoint config, anchor_generator
RATIOS = (0.5, 1.0, 2.0)  # checkpoint config, anchor_generator
NMS_PRE = 1000  # checkpoint config, test_cfg nms_pre
SCORE_THR = 0.05  # checkpoint config, test_cfg score_thr
NMS_IOU = 0.5  # checkpoint config, test_cfg nms iou_threshold
MAX_PER_IMG = 100  # checkpoint config, test_cfg max_per_img
DELTA_STDS = (1.0, 1.0, 1.0, 1.0)  # checkpoint config, bbox_coder target_stds


def resnext101_64x4d() -> ResNet:
    """ResNeXt-101 64x4d as torchvision builds it; MMDetection's has the same layers and names."""
    return ResNet(Bottleneck, [3, 4, 23, 3], groups=64, width_per_group=4)


class RetinaHead(nn.Module):
    """MMDetection's `RetinaHead`: shared over pyramid levels, with separate classification and box branches."""

    def __init__(self, num_anchors: int):
        """Build the head for `num_anchors` anchors per location."""
        super().__init__()
        self.cls_convs = nn.ModuleList(ConvModule(256, 256, 3, relu=True) for _ in range(4))
        self.reg_convs = nn.ModuleList(ConvModule(256, 256, 3, relu=True) for _ in range(4))
        self.retina_cls = nn.Conv2d(256, num_anchors * NUM_CLASSES, 3, padding=1)
        self.retina_reg = nn.Conv2d(256, num_anchors * 4, 3, padding=1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Class logits (1, A*80, H, W) and deltas (1, A*4, H, W) for one level."""
        cls = x
        for conv in self.cls_convs:
            cls = conv(cls)
        reg = x
        for conv in self.reg_convs:
            reg = conv(reg)
        return self.retina_cls(cls), self.retina_reg(reg)


class RetinaNet(nn.Module):
    """The whole detector, with MMDetection's attribute names."""

    def __init__(self):
        """Build the backbone, neck and head; weights come from `load_state_dict`."""
        super().__init__()
        self.backbone = resnext101_64x4d()
        del self.backbone.fc  # the classifier is not part of the detector
        self.neck = FPN(start_level=1, extra_convs_on_input=True)
        scales = [OCTAVE_BASE_SCALE * 2 ** (i / SCALES_PER_OCTAVE) for i in range(SCALES_PER_OCTAVE)]
        self.anchors = [base_anchors(stride, scales, list(RATIOS)) for stride in STRIDES]
        self.bbox_head = RetinaHead(len(RATIOS) * SCALES_PER_OCTAVE)

    def forward(self, x: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Per pyramid level, the head's class logits and deltas for a (1, 3, H, W) image."""
        levels = self.neck(resnet_stages(self.backbone, x))
        return [self.bbox_head(level) for level in levels]


def build() -> RetinaNet:
    """The RetinaNet, in eval mode, without weights."""
    return RetinaNet().eval()


@torch.no_grad()
def detect(model: RetinaNet, prepared: Prepared) -> tuple[torch.Tensor, torch.Tensor]:
    """Person detections for one prepared image (`mmdet_parts.prepare` at `TEST_SCALE`).

    Returns:
        Boxes (N, 4) float32, x1 y1 x2 y2 in original-image pixels, and their scores (N,), best first.
    """
    all_boxes: list[torch.Tensor] = []
    all_scores: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []
    for (logits, deltas), base, stride in zip(model(prepared.tensor), model.anchors, STRIDES, strict=True):
        height, width = logits.shape[2:]
        priors = grid_anchors(base.to(logits.device), stride, height, width)
        scores = logits[0].permute(1, 2, 0).reshape(-1, NUM_CLASSES).sigmoid()
        level_deltas = deltas[0].permute(1, 2, 0).reshape(-1, 4)
        kept, box_index, labels = top_scores(scores, SCORE_THR, NMS_PRE)
        boxes = decode_deltas(priors[box_index], level_deltas[box_index], DELTA_STDS, prepared.height, prepared.width)
        all_boxes.append(boxes)
        all_scores.append(kept)
        all_labels.append(labels)
    boxes = to_original(torch.cat(all_boxes), prepared)
    scores = torch.cat(all_scores)
    labels = torch.cat(all_labels)
    sized = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])  # test_cfg min_bbox_size=0
    boxes, scores, labels = class_nms(boxes[sized], scores[sized], labels[sized], NMS_IOU, MAX_PER_IMG)
    person = labels == PERSON
    return boxes[person], scores[person]
