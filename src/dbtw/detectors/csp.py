"""CSP (Center and Scale Prediction) with a ResNet-50 backbone, ported from Pedestron.

The checkpoint is the authors' `CSP.pth.stu`, Pedestron's CityPersons model; its test settings are those of
Pedestron's `configs/elephant/cityperson/csp_r50.py`. Layer names are Pedestron's (`backbone.*`, `neck.*`,
`bbox_head.*`), so its state dict loads without renaming.

- Backbone: ResNet-50 with stage 4 dilated instead of strided (strides 1, 2, 2, 1; dilations 1, 1, 1, 2), giving C3
  at stride 8 and C4, C5 at stride 16. Every block of stage 4 has dilation 2.
- Neck: each of C3, C4, C5 upsampled to stride 4 by a transposed convolution to 256 channels, L2-normalised per
  location and scaled per channel (initial scale 10), then concatenated to 768 channels.
- Head: three branches, each a 3x3 convolution with group norm (32 groups) and ReLU, then a 3x3 convolution: one
  centre logit, one log-height, and a (y, x) offset, the last two through a learned scalar scale.
- Test: the image resized to fit (2048, 1024) and padded to a multiple of 128. Per location, a box of height
  exp(log-height) x 4, width 0.41 x height, centred on the location's point (its cell's top-left corner plus 2
  pixels) plus offset x 4, clipped to the resized image's last pixel; the 1,000 best centre scores; scores above 0.1;
  Pedestron's NMS at IoU 0.5; the 100 best. Boxes are then divided by the resize factor.

Pedestron's `CSP.simple_test` asks its head for boxes with `rescale=False` (marked "TODO: Handle rescalling"), which
leaves them on the resized image. The authors' released detections are on the original image: on BDD100K, the one
dataset resized at this scale (by 1.42), they match ours only with the boxes divided by the factor (parity layer 2).
So the port divides them.

Deviation D1: Pedestron's NMS kernel is replaced by `pedestron_parts.legacy_nms`.
"""

import torch
from torch import nn
from torch.nn import functional as F

from .mmdet_parts import Prepared, resnet_stages
from .pedestron_parts import legacy_nms
from .torchvision_ops import Bottleneck, ResNet

TEST_SCALE = (2048, 1024)  # Pedestron csp_r50.py, data.test img_scale
SIZE_DIVISOR = 128  # Pedestron csp_r50.py, data.test size_divisor
STRIDE = 4  # Pedestron csp_r50.py, bbox_head strides
WH_RATIO = 0.41  # Pedestron CSPHead default wh_ratio: width over height
NMS_PRE = 1000  # Pedestron csp_r50.py, test_cfg nms_pre
SCORE_THR = 0.1  # Pedestron csp_r50.py, test_cfg score_thr
NMS_IOU = 0.5  # Pedestron csp_r50.py, test_cfg nms iou_thr
MAX_PER_IMG = 100  # Pedestron csp_r50.py, test_cfg max_per_img


def pedestron_resnet50_dilated() -> ResNet:
    """ResNet-50 with stage 4 dilated, as Pedestron's `ResNet(strides=(1, 2, 2, 1), dilations=(1, 1, 1, 2))`.

    torchvision's `replace_stride_with_dilation` keeps dilation 1 in the first block of the dilated stage; Pedestron
    dilates every block, so the first block's 3x3 convolution is set to dilation 2 here.
    """
    backbone = ResNet(Bottleneck, [3, 4, 6, 3], replace_stride_with_dilation=[False, False, True])
    first = backbone.layer4[0]
    assert isinstance(first, Bottleneck)
    first.conv2.dilation = (2, 2)
    first.conv2.padding = (2, 2)
    del backbone.fc  # the classifier is not part of the detector
    return backbone


class L2Norm(nn.Module):
    """Pedestron's `L2Norm`: each location's channel vector divided by its L2 norm (plus 1e-10), times `weight`."""

    def __init__(self, channels: int):
        """Build the per-channel scale."""
        super().__init__()
        self.weight = nn.Parameter(torch.empty(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalise and scale."""
        norm = x.pow(2).sum(dim=1, keepdim=True).sqrt() + 1e-10
        return self.weight.view(1, -1, 1, 1) * (x / norm)


class CSPNeck(nn.Module):
    """Pedestron's `CSPNeck`, with its attribute names."""

    def __init__(self):
        """Build the three transposed convolutions and their L2 norms."""
        super().__init__()
        self.p3 = nn.ConvTranspose2d(512, 256, kernel_size=4, stride=2, padding=1)
        self.p4 = nn.ConvTranspose2d(1024, 256, kernel_size=4, stride=4, padding=0)
        self.p5 = nn.ConvTranspose2d(2048, 256, kernel_size=4, stride=4, padding=0)
        self.p3_l2 = L2Norm(256)
        self.p4_l2 = L2Norm(256)
        self.p5_l2 = L2Norm(256)

    def forward(self, c3: torch.Tensor, c4: torch.Tensor, c5: torch.Tensor) -> torch.Tensor:
        """The 768-channel map at stride 4."""
        return torch.cat([self.p3_l2(self.p3(c3)), self.p4_l2(self.p4(c4)), self.p5_l2(self.p5(c5))], dim=1)


class ConvGNReLU(nn.Module):
    """mmdet 1.x's `ConvModule` with group norm and ReLU: a 3x3 convolution without bias, `.conv` and `.gn`."""

    def __init__(self, in_channels: int, out_channels: int):
        """Build the convolution and its group norm (32 groups)."""
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.gn = nn.GroupNorm(32, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Convolution, group norm, ReLU."""
        return F.relu(self.gn(self.conv(x)))


class Scale(nn.Module):
    """A learned scalar multiplier, mmdet's `Scale`."""

    def __init__(self):
        """Build the scalar."""
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Multiply by the scalar."""
        return x * self.scale


class CSPHead(nn.Module):
    """Pedestron's `CSPHead` with one stacked convolution per branch and one level, with its attribute names."""

    def __init__(self):
        """Build the three branches and the two scales."""
        super().__init__()
        self.cls_convs = nn.ModuleList([ConvGNReLU(768, 256)])
        self.reg_convs = nn.ModuleList([ConvGNReLU(768, 256)])
        self.offset_convs = nn.ModuleList([ConvGNReLU(768, 256)])
        self.csp_cls = nn.Conv2d(256, 1, 3, padding=1)
        self.csp_reg = nn.Conv2d(256, 1, 3, padding=1)
        self.csp_offset = nn.Conv2d(256, 2, 3, padding=1)
        self.reg_scales = nn.ModuleList([Scale()])
        self.offset_scales = nn.ModuleList([Scale()])

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Centre logits (1, 1, H, W), log-heights (1, 1, H, W) and (y, x) offsets (1, 2, H, W)."""
        cls = self.csp_cls(self.cls_convs[0](x))
        reg = self.reg_scales[0](self.csp_reg(self.reg_convs[0](x)))
        offset = self.offset_scales[0](self.csp_offset(self.offset_convs[0](x)))
        return cls, reg, offset


class CSP(nn.Module):
    """The whole detector, with Pedestron's attribute names."""

    def __init__(self):
        """Build the backbone, neck and head; weights come from `load_state_dict`."""
        super().__init__()
        self.backbone = pedestron_resnet50_dilated()
        self.neck = CSPNeck()
        self.bbox_head = CSPHead()

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The head's outputs for a (1, 3, H, W) image."""
        _, c3, c4, c5 = resnet_stages(self.backbone, x)
        return self.bbox_head(self.neck(c3, c4, c5))


def build() -> CSP:
    """The CSP, in eval mode, without weights."""
    return CSP().eval()


@torch.no_grad()
def detect(model: CSP, prepared: Prepared) -> tuple[torch.Tensor, torch.Tensor]:
    """Person detections for one image prepared by `pedestron_parts.prepare` at `TEST_SCALE` and `SIZE_DIVISOR`.

    Returns:
        Boxes (N, 4) float32, x1 y1 x2 y2 in original-image pixels, and their scores (N,), best first.
    """
    cls, reg, offset = model(prepared.tensor)
    height, width = cls.shape[2:]
    ys, xs = torch.meshgrid(
        torch.arange(0, height * STRIDE, STRIDE, device=cls.device, dtype=torch.float32),
        torch.arange(0, width * STRIDE, STRIDE, device=cls.device, dtype=torch.float32),
        indexing="ij",
    )
    points = torch.stack([xs.reshape(-1), ys.reshape(-1)], dim=-1) + STRIDE // 2
    scores = cls[0].permute(1, 2, 0).reshape(-1).sigmoid()
    heights = reg[0].permute(1, 2, 0).reshape(-1).exp()
    offsets = offset[0].permute(1, 2, 0).reshape(-1, 2)
    if scores.shape[0] > NMS_PRE:
        _, top = scores.topk(NMS_PRE)
        points, scores, heights, offsets = points[top], scores[top], heights[top], offsets[top]
    x = points[:, 0] + offsets[:, 1] * STRIDE
    y = points[:, 1] + offsets[:, 0] * STRIDE
    heights = heights * STRIDE
    boxes = torch.stack(
        [
            (x - WH_RATIO * heights / 2).clamp(min=0, max=prepared.width - 1),
            (y - heights * 0.5).clamp(min=0, max=prepared.height - 1),
            (x + WH_RATIO * heights / 2).clamp(min=0, max=prepared.width - 1),
            (y + heights * 0.5).clamp(min=0, max=prepared.height - 1),
        ],
        dim=-1,
    )
    boxes = boxes / prepared.scale_x  # see the module docstring: the authors' boxes are on the original image
    valid = scores > SCORE_THR
    boxes, scores = boxes[valid], scores[valid]
    if boxes.numel() == 0:
        return boxes, scores
    keep = legacy_nms(boxes, scores, NMS_IOU)[:MAX_PER_IMG]
    return boxes[keep], scores[keep]
