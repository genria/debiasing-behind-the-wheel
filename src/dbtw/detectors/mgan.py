"""MGAN (Mask-Guided Attention Network) with a VGG-16 backbone, ported from Pedestron.

The checkpoint is the authors' `MGAN.pth`, Pedestron's CityPersons model; its test settings are those of Pedestron's
`configs/elephant/cityperson/mgan_vgg.py`. Layer names are Pedestron's (`backbone.features.*`, `rpn_head.*`,
`mgan_head.*`, `bbox_head.*`), so its state dict loads without renaming. MGAN is a Faster R-CNN in mmdet 1.x's
legacy pixel convention (see `pedestron_parts`):

- Backbone: VGG-16's convolutions with ReLU and max pools (ceil mode), skipping the fourth pool and without the
  fifth, giving conv5_3 at stride 8.
- RPN: a 3x3 convolution with ReLU, then 11 anchors x 1 sigmoid score and 11 x 4 deltas per location. The anchors
  have base size 8, ratio (height over width) 2.44 and scales 4 to 80, centred on (3.5, 3.5) and rounded, as mmdet
  1.x's `AnchorGenerator`. The 12,000 best anchors; boxes decoded and clipped to the last pixel; legacy NMS at IoU
  0.7; the 2,000 best proposals.
- RoI features: legacy RoIAlign 7x7 at stride 8 with 2 x 2 samples per bin, the box's far edges at x2 + 1, y2 + 1.
- MGAN head: two 3x3 convolutions with ReLU, then a 1x1 convolution whose sigmoid multiplies their output.
- Box head: two shared 1,024-wide FC layers with ReLU; softmax over background and person; class-specific deltas
  (stds 0.1, 0.1, 0.2, 0.2), decoded and clipped to the last pixel, divided by the resize factor; scores above 0;
  legacy NMS at IoU 0.5; the 100 best.
- Test: the image resized to fit (2048, 1024) and padded to a multiple of 32.

Deviation D1: Pedestron's RoIAlign kernel is replaced by `torchvision.ops.roi_align` (unaligned, 2 samples per bin,
on boxes whose far edges are moved out by one pixel). The two differ only for a box narrower or shorter than one
feature cell, which torchvision widens to one cell. Pedestron's NMS kernel is replaced by
`pedestron_parts.legacy_nms`.
"""

import torch
from torch import nn
from torch.nn import functional as F

from .mmdet_parts import Prepared
from .pedestron_parts import legacy_delta2bbox, legacy_nms
from .torchvision_ops import roi_align

TEST_SCALE = (2048, 1024)  # Pedestron mgan_vgg.py, data.test img_scale
SIZE_DIVISOR = 32  # Pedestron mgan_vgg.py, data.test size_divisor
STRIDE = 8  # Pedestron mgan_vgg.py, rpn_head anchor_strides
ANCHOR_SCALES = (4.0, 5.4, 7.2, 9.8, 13.2, 17.9, 24.2, 33.0, 44.1, 59.6, 80.0)  # mgan_vgg.py, anchor_scales
ANCHOR_RATIO = 2.44  # Pedestron mgan_vgg.py, anchor_ratios
RPN_NMS_PRE = 12000  # Pedestron mgan_vgg.py, test_cfg rpn nms_pre
RPN_NMS_POST = 2000  # Pedestron mgan_vgg.py, test_cfg rpn nms_post and max_num
RPN_NMS_IOU = 0.7  # Pedestron mgan_vgg.py, test_cfg rpn nms_thr
ROI_SIZE = 7  # Pedestron mgan_vgg.py, RoIAlign out_size
ROI_SAMPLES = 2  # Pedestron mgan_vgg.py, RoIAlign sample_num
RCNN_STDS = (0.1, 0.1, 0.2, 0.2)  # Pedestron mgan_vgg.py, bbox_head target_stds
RCNN_SCORE_THR = 0.0  # Pedestron mgan_vgg.py, test_cfg rcnn score_thr
RCNN_NMS_IOU = 0.5  # Pedestron mgan_vgg.py, test_cfg rcnn nms iou_thr
RCNN_MAX_PER_IMG = 100  # Pedestron mgan_vgg.py, test_cfg rcnn max_per_img
VGG16_LAYERS = (64, 64, "M", 128, 128, "M", 256, 256, 256, "M", 512, 512, 512, "M", 512, 512, 512)  # mmcv VGG depth 16


class VGG(nn.Module):
    """mmcv's VGG-16 without its last pool, as `backbone.features`: convolutions, ReLUs and max pools in sequence."""

    def __init__(self):
        """Build the layers in mmcv's order, so their indices match the checkpoint's keys."""
        super().__init__()
        layers: list[nn.Module] = []
        in_channels = 3
        for item in VGG16_LAYERS:
            if item == "M":
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2, ceil_mode=True))
            else:
                layers += [nn.Conv2d(in_channels, int(item), 3, padding=1), nn.ReLU()]
                in_channels = int(item)
        self.features = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """conv5_3 after ReLU, at stride 8: the fourth pool (layer 23) is skipped, as in Pedestron's `VGG`."""
        for index, layer in enumerate(self.features):
            if index != 23:
                x = layer(x)
        return x


class RPNHead(nn.Module):
    """mmdet 1.x's `RPNHead`, with its attribute names."""

    def __init__(self):
        """Build the head for 11 anchors per location."""
        super().__init__()
        self.rpn_conv = nn.Conv2d(512, 512, 3, padding=1)
        self.rpn_cls = nn.Conv2d(512, len(ANCHOR_SCALES), 1)
        self.rpn_reg = nn.Conv2d(512, len(ANCHOR_SCALES) * 4, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Objectness logits (1, 11, H, W) and deltas (1, 44, H, W)."""
        x = F.relu(self.rpn_conv(x))
        return self.rpn_cls(x), self.rpn_reg(x)


class ConvReLU(nn.Module):
    """mmdet 1.x's `ConvModule` without norm: a 3x3 convolution with bias under `.conv`, then ReLU."""

    def __init__(self, channels: int):
        """Build the convolution."""
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Convolution, ReLU."""
        return F.relu(self.conv(x))


class MGANHead(nn.Module):
    """Pedestron's `MGANHead`: two convolutions, then a spatial attention map that multiplies their output."""

    def __init__(self):
        """Build the two convolutions and the attention logits."""
        super().__init__()
        self.convs = nn.ModuleList([ConvReLU(512), ConvReLU(512)])
        self.conv_logits = nn.Conv2d(512, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Attention-weighted RoI features, (N, 512, 7, 7)."""
        for conv in self.convs:
            x = conv(x)
        return self.conv_logits(x).sigmoid() * x


class SharedFCBBoxHead(nn.Module):
    """mmdet 1.x's `SharedFCBBoxHead` with two FC layers, for background and person."""

    def __init__(self):
        """Build the shared layers and the two predictors."""
        super().__init__()
        self.shared_fcs = nn.ModuleList([nn.Linear(512 * ROI_SIZE * ROI_SIZE, 1024), nn.Linear(1024, 1024)])
        self.fc_cls = nn.Linear(1024, 2)
        self.fc_reg = nn.Linear(1024, 8)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Class logits (N, 2), background first, and class-specific deltas (N, 8)."""
        x = x.flatten(1)
        for fc in self.shared_fcs:
            x = F.relu(fc(x))
        return self.fc_cls(x), self.fc_reg(x)


class MGAN(nn.Module):
    """The whole detector, with Pedestron's attribute names."""

    def __init__(self):
        """Build the backbone and heads; weights come from `load_state_dict`."""
        super().__init__()
        self.backbone = VGG()
        self.rpn_head = RPNHead()
        self.mgan_head = MGANHead()
        self.bbox_head = SharedFCBBoxHead()


def build() -> MGAN:
    """The MGAN, in eval mode, without weights."""
    return MGAN().eval()


def base_anchors() -> torch.Tensor:
    """The 11 anchors at the first cell, as mmdet 1.x's `AnchorGenerator.gen_base_anchors`: (11, 4), rounded."""
    scales = torch.tensor(ANCHOR_SCALES, dtype=torch.float32)
    h_ratio = torch.sqrt(torch.tensor([ANCHOR_RATIO], dtype=torch.float32))
    w_ratio = 1 / h_ratio
    ws = (STRIDE * w_ratio[:, None] * scales[None, :]).reshape(-1)
    hs = (STRIDE * h_ratio[:, None] * scales[None, :]).reshape(-1)
    centre = 0.5 * (STRIDE - 1)
    anchors = [centre - 0.5 * (ws - 1), centre - 0.5 * (hs - 1), centre + 0.5 * (ws - 1), centre + 0.5 * (hs - 1)]
    return torch.stack(anchors, dim=-1).round()


@torch.no_grad()
def detect(model: MGAN, prepared: Prepared) -> tuple[torch.Tensor, torch.Tensor]:
    """Person detections for one image prepared by `pedestron_parts.prepare` at `TEST_SCALE` and `SIZE_DIVISOR`.

    Returns:
        Boxes (N, 4) float32, x1 y1 x2 y2 in original-image pixels, and their scores (N,), best first.
    """
    features = model.backbone(prepared.tensor)
    logits, deltas = model.rpn_head(features)
    height, width = logits.shape[2:]
    ys, xs = torch.meshgrid(
        torch.arange(height, device=logits.device, dtype=torch.float32) * STRIDE,
        torch.arange(width, device=logits.device, dtype=torch.float32) * STRIDE,
        indexing="ij",
    )
    shifts = torch.stack([xs.reshape(-1), ys.reshape(-1), xs.reshape(-1), ys.reshape(-1)], dim=-1)
    anchors = (shifts[:, None, :] + base_anchors().to(logits.device)[None, :, :]).reshape(-1, 4)
    scores = logits[0].permute(1, 2, 0).reshape(-1).sigmoid()
    deltas = deltas[0].permute(1, 2, 0).reshape(-1, 4)
    if scores.shape[0] > RPN_NMS_PRE:
        scores, top = scores.topk(RPN_NMS_PRE)
        anchors, deltas = anchors[top], deltas[top]
    proposals = legacy_delta2bbox(anchors, deltas, (1.0, 1.0, 1.0, 1.0), prepared.height, prepared.width)
    keep = legacy_nms(proposals, scores, RPN_NMS_IOU)[:RPN_NMS_POST]
    rois = proposals[keep]

    # Legacy RoIAlign spans x1 to x2 + 1 and y1 to y2 + 1, with no shift by half a pixel.
    far_edges = rois + rois.new_tensor([0.0, 0.0, 1.0, 1.0])
    indexed = torch.cat([rois.new_zeros(rois.shape[0], 1), far_edges], dim=1)
    roi_feats = roi_align(features, indexed, ROI_SIZE, 1 / STRIDE, ROI_SAMPLES, aligned=False)
    cls, reg = model.bbox_head(model.mgan_head(roi_feats))
    person_scores = F.softmax(cls, dim=1)[:, 1]
    boxes = legacy_delta2bbox(rois, reg[:, 4:8], RCNN_STDS, prepared.height, prepared.width) / prepared.scale_x
    valid = person_scores > RCNN_SCORE_THR
    boxes, person_scores = boxes[valid], person_scores[valid]
    if boxes.numel() == 0:
        return boxes, person_scores
    keep = legacy_nms(boxes, person_scores, RCNN_NMS_IOU)[:RCNN_MAX_PER_IMG]
    return boxes[keep], person_scores[keep]
