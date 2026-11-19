"""YOLOX-X, ported from MMDetection.

The checkpoint is the model zoo's `yolox_x_8x8_300e_coco_20211126_140254-1ef88d67.pth`, whose embedded config is
`yolox_x_8x8_300e_coco.py` (deepen factor 1.33, widen factor 1.25). Layer names are MMDetection's (`backbone.*`,
`neck.*`, `bbox_head.*`), so its state dict loads without renaming. Every convolution outside the final predictors is
an mmcv `ConvModule` with batch norm (eps 0.001) and Swish (SiLU), its weights under `.conv` and `.bn`.

- Backbone: CSPDarknet. A Focus stem (the four pixel phases stacked into channels, then a 3x3 convolution) and four
  stages, each a stride-2 3x3 convolution and a CSP layer of 4, 12, 12 and 4 Darknet bottlenecks; the last stage
  has spatial pyramid pooling (max pools of 5, 9 and 13) before its CSP layer, and no residual connections.
- Neck: YOLOX's PAFPN: a top-down path with nearest 2x upsampling, a bottom-up path with stride-2 convolutions, CSP
  layers of 4 blocks without residuals, and 1x1 output convolutions to 320 channels at strides 8, 16 and 32.
- Head: per level, two 3x3 convolutions per branch, then 80 class logits, 4 box values and 1 objectness logit per
  location.
- Test, as MMDetection's `YOLOXHead.predict_by_feat`: the image is resized to fit (640, 640) and padded on the right
  and bottom to 640 x 640 with the value 114; it is neither converted to RGB nor normalised. A location's prior is its
  cell's top-left corner and its stride; its box centre is prior + offset x stride and its size exp(value) x stride.
  Each location keeps only its best class, scored class probability x objectness, when that score is at least 0.01.
  Boxes are mapped to the original image (not clipped) and NMS at IoU 0.65 runs per class, with no limit on the
  number kept.

Deviation D1: the MMDetection operators are replaced by plain PyTorch and torchvision (see `mmdet_parts`).
"""

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .mmdet_parts import Prepared, rescale_keep_ratio
from .torchvision_ops import batched_nms

TEST_SIZE = 640  # checkpoint config, img_scale (640, 640)
PAD_VALUE = 114  # checkpoint config, test_pipeline Pad pad_val
NUM_CLASSES = 80  # COCO
PERSON = 0  # COCO class index of "person"
STRIDES = (8, 16, 32)  # MMDetection YOLOXHead default strides
SCORE_THR = 0.01  # checkpoint config, test_cfg score_thr
NMS_IOU = 0.65  # checkpoint config, test_cfg nms iou_threshold
BN_EPS = 0.001  # checkpoint config norm_cfg: MMDetection's YOLOX default, BN eps=0.001


class IOUloss(nn.Module):
    def __init__(self, reduction="none", loss_type="iou"):
        super(IOUloss, self).__init__()
        self.reduction = reduction
        self.loss_type = loss_type

    def forward(self, pred, target):
        assert pred.shape[0] == target.shape[0]

        pred = pred.view(-1, 4)
        target = target.view(-1, 4)
        tl = torch.max(
            (pred[:, :2] - pred[:, 2:] / 2), (target[:, :2] - target[:, 2:] / 2)
        )
        br = torch.min(
            (pred[:, :2] + pred[:, 2:] / 2), (target[:, :2] + target[:, 2:] / 2)
        )

        area_p = torch.prod(pred[:, 2:], 1)
        area_g = torch.prod(target[:, 2:], 1)

        en = (tl < br).type(tl.type()).prod(dim=1)
        area_i = torch.prod(br - tl, 1) * en
        area_u = area_p + area_g - area_i
        iou = (area_i) / (area_u + 1e-16)

        if self.loss_type == "iou":
            loss = 1 - iou ** 2
        elif self.loss_type == "giou":
            c_tl = torch.min(
                (pred[:, :2] - pred[:, 2:] / 2), (target[:, :2] - target[:, 2:] / 2)
            )
            c_br = torch.max(
                (pred[:, :2] + pred[:, 2:] / 2), (target[:, :2] + target[:, 2:] / 2)
            )
            area_c = torch.prod(c_br - c_tl, 1)
            giou = iou - (area_c - area_u) / area_c.clamp(1e-16)
            loss = 1 - giou.clamp(min=-1.0, max=1.0)

        if self.reduction == "mean":
            loss = loss.mean()
        elif self.reduction == "sum":
            loss = loss.sum()

        return loss

class ConvBNSwish(nn.Module):
    """mmcv's `ConvModule` with batch norm and Swish: a convolution without bias, `.conv` and `.bn`."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1):
        """Build the convolution with "same" padding, and its batch norm."""
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, kernel_size // 2, bias=False)
        self.bn = nn.BatchNorm2d(out_channels, eps=BN_EPS)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Convolution, batch norm, Swish."""
        return F.silu(self.bn(self.conv(x)))


class Focus(nn.Module):
    """The stem: the four pixel phases of the image stacked into channels, then a 3x3 convolution."""

    def __init__(self, out_channels: int):
        """Build the stem's convolution, on 12 input channels."""
        super().__init__()
        self.conv = ConvBNSwish(12, out_channels, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Stack top-left, bottom-left, top-right and bottom-right phases, in MMDetection's order."""
        x = torch.cat((x[..., ::2, ::2], x[..., 1::2, ::2], x[..., ::2, 1::2], x[..., 1::2, 1::2]), dim=1)
        return self.conv(x)


class DarknetBottleneck(nn.Module):
    """A 1x1 then a 3x3 convolution, with a residual connection when `add_identity`."""

    def __init__(self, channels: int, add_identity: bool):
        """Build a bottleneck that keeps the channel count."""
        super().__init__()
        self.conv1 = ConvBNSwish(channels, channels, 1)
        self.conv2 = ConvBNSwish(channels, channels, 3)
        self.add_identity = add_identity

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply both convolutions and add the input if the block has a residual."""
        out = self.conv2(self.conv1(x))
        return out + x if self.add_identity else out


class CSPLayer(nn.Module):
    """MMDetection's `CSPLayer`: a main path through bottlenecks and a short path, concatenated and fused."""

    def __init__(self, in_channels: int, out_channels: int, num_blocks: int, add_identity: bool):
        """Build the layer; both paths have half of `out_channels`."""
        super().__init__()
        mid = out_channels // 2
        self.main_conv = ConvBNSwish(in_channels, mid, 1)
        self.short_conv = ConvBNSwish(in_channels, mid, 1)
        self.final_conv = ConvBNSwish(2 * mid, out_channels, 1)
        self.blocks = nn.Sequential(*(DarknetBottleneck(mid, add_identity) for _ in range(num_blocks)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Main path, short path, concatenation (main first), fusion."""
        return self.final_conv(torch.cat((self.blocks(self.main_conv(x)), self.short_conv(x)), dim=1))


class SPPBottleneck(nn.Module):
    """Spatial pyramid pooling: a 1x1 convolution, max pools of 5, 9 and 13 concatenated, a 1x1 convolution."""

    def __init__(self, channels: int):
        """Build the two convolutions around the pools."""
        super().__init__()
        self.conv1 = ConvBNSwish(channels, channels // 2, 1)
        self.conv2 = ConvBNSwish(channels // 2 * 4, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Reduce, pool at three sizes, concatenate with the unpooled input, fuse."""
        x = self.conv1(x)
        pools = [F.max_pool2d(x, size, stride=1, padding=size // 2) for size in (5, 9, 13)]
        return self.conv2(torch.cat([x, *pools], dim=1))


class CSPDarknet(nn.Module):
    """The backbone, with stage attributes `stem` and `stage1`-`stage4` as in MMDetection."""

    def __init__(self):
        """Build YOLOX-X's backbone: widths 80-1280, 4/12/12/4 bottlenecks."""
        super().__init__()
        self.stem = Focus(80)
        self.stage1 = nn.Sequential(ConvBNSwish(80, 160, 3, 2), CSPLayer(160, 160, 4, add_identity=True))
        self.stage2 = nn.Sequential(ConvBNSwish(160, 320, 3, 2), CSPLayer(320, 320, 12, add_identity=True))
        self.stage3 = nn.Sequential(ConvBNSwish(320, 640, 3, 2), CSPLayer(640, 640, 12, add_identity=True))
        self.stage4 = nn.Sequential(
            ConvBNSwish(640, 1280, 3, 2), SPPBottleneck(1280), CSPLayer(1280, 1280, 4, add_identity=False)
        )

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """The outputs of stages 2-4 (strides 8, 16, 32)."""
        c2 = self.stage2(self.stage1(self.stem(x)))
        c3 = self.stage3(c2)
        return [c2, c3, self.stage4(c3)]


class YOLOXPAFPN(nn.Module):
    """The neck, with MMDetection's attribute names."""

    def __init__(self):
        """Build the neck for inputs of 320, 640 and 1280 channels."""
        super().__init__()
        self.reduce_layers = nn.ModuleList([ConvBNSwish(1280, 640, 1), ConvBNSwish(640, 320, 1)])
        self.top_down_blocks = nn.ModuleList(
            [CSPLayer(1280, 640, 4, add_identity=False), CSPLayer(640, 320, 4, add_identity=False)]
        )
        self.downsamples = nn.ModuleList([ConvBNSwish(320, 320, 3, 2), ConvBNSwish(640, 640, 3, 2)])
        self.bottom_up_blocks = nn.ModuleList(
            [CSPLayer(640, 640, 4, add_identity=False), CSPLayer(1280, 1280, 4, add_identity=False)]
        )
        self.out_convs = nn.ModuleList([ConvBNSwish(c, 320, 1) for c in (320, 640, 1280)])

    def forward(self, inputs: list[torch.Tensor]) -> list[torch.Tensor]:
        """Fuse the three backbone outputs; return 320-channel maps at strides 8, 16, 32."""
        c3, c4, c5 = inputs
        reduced5 = self.reduce_layers[0](c5)
        top4 = self.top_down_blocks[0](torch.cat([F.interpolate(reduced5, scale_factor=2.0), c4], 1))
        reduced4 = self.reduce_layers[1](top4)
        out3 = self.top_down_blocks[1](torch.cat([F.interpolate(reduced4, scale_factor=2.0), c3], 1))
        out4 = self.bottom_up_blocks[0](torch.cat([self.downsamples[0](out3), reduced4], 1))
        out5 = self.bottom_up_blocks[1](torch.cat([self.downsamples[1](out4), reduced5], 1))
        return [conv(x) for conv, x in zip(self.out_convs, (out3, out4, out5), strict=True)]


class YOLOXHead(nn.Module):
    """The head: separate convolutions per level, with MMDetection's `multi_level_*` names."""

    def __init__(self):
        """Build two 3x3 convolutions per branch and the three predictors, for each of the three levels."""
        super().__init__()
        levels = range(len(STRIDES))
        self.use_l1 = False
        self.decode_in_inference = True
        self.multi_level_cls_convs = nn.ModuleList(
            nn.Sequential(ConvBNSwish(320, 320, 3), ConvBNSwish(320, 320, 3)) for _ in levels
        )
        self.multi_level_reg_convs = nn.ModuleList(
            nn.Sequential(ConvBNSwish(320, 320, 3), ConvBNSwish(320, 320, 3)) for _ in levels
        )
        self.multi_level_conv_cls = nn.ModuleList(nn.Conv2d(320, NUM_CLASSES, 1) for _ in levels)
        self.multi_level_conv_reg = nn.ModuleList(nn.Conv2d(320, 4, 1) for _ in levels)
        self.multi_level_conv_obj = nn.ModuleList(nn.Conv2d(320, 1, 1) for _ in levels)

        self.l1_loss = nn.L1Loss(reduction="none")
        self.bcewithlog_loss = nn.BCEWithLogitsLoss(reduction="none")
        self.iou_loss = IOUloss(reduction="none")


    def forward(self, levels: list[torch.Tensor], labels=None, imgs=None) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Per level: class logits (1, 80, H, W), box values (1, 4, H, W), objectness logits (1, 1, H, W)."""
        outputs, origin_preds, x_shifts, y_shifts, expanded_strides = [], [], [], [], []

        for k (x, stride) in enumerate(zip(levels, STRIDES, strict=True)):
            cls_feat = self.multi_level_cls_convs[k](x)
            reg_feat = self.multi_level_reg_convs[k](x)

            cls_output = self.multi_level_conv_cls[k](cls_feat)
            reg_output = self.multi_level_conv_reg[k](reg_feat)
            obj_output = self.multi_level_conv_obj[k](reg_feat)

            if self.training:
                output = torch.cat([reg_output, obj_output, cls_output], 1)
                output, grid = self.get_output_and_grid(output, stride)

                x_shifts.append(grid[:, :, 0])
                y_shifts.append(grid[:, :, 1])

                expanded_strides.append(torch.full((1, grid.shape[1]), float(stride), device=x.device, dtype=x.dtype))

                if self.use_l1:
                    b, _, h, w = reg_output.shape
                    origin_preds.append(reg_output.permute(0, 2, 3, 1).reshape(b, h*w, 4).clone())

            else:
                output = torch.cat([reg_output, obj_output.sigmoid(), cls_output.sigmoid()], 1)

            outputs.append(output)

        if self.training:
            return self.get_losses(
                imgs, x_shifts, y_shifts, expanded_strides, labels,
                torch.cat(outputs, 1), origin_preds, dtype=levels[0].dtype,
            )

        self.hw = [o.shape[-2:] for o in outputs]
        out = torch.cat([o.flatten(start_dim=2) for o in outputs], dim=2).permute(0, 2, 1)
        return self.decode_outputs(out) if self.decode_in_inference else out
        
        # outputs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        
        # for i, x in enumerate(levels):
        #     cls_feat = self.multi_level_cls_convs[i](x)
        #     reg_feat = self.multi_level_reg_convs[i](x)
        #     outputs.append(
        #         (
        #             self.multi_level_conv_cls[i](cls_feat),
        #             self.multi_level_conv_reg[i](reg_feat),
        #             self.multi_level_conv_obj[i](reg_feat),
        #         )
        #     )
        # return outputs

    
    def get_output_and_grid(self, output, stride):
        b, _, h, w = output.shape
        yv, xv = torch.meshgrid(torch.arange(h, device=output.device), torch.arange(w, device=output.device), indexing="ij")
        grid = torch.stack((xv, yv), 2).view(1, h * w, 2).to(output.dtype)
        output = output.permute(0, 2, 3, 1).reshape(b, h * w, 5 + NUM_CLASSES)  # n_anchors == 1
        xy = (output[..., :2] + grid) * stride
        wh = torch.exp(output[..., 2:4]) * stride
        return torch.cat([xy, wh, output[..., 4:]], -1), grid

    def decode_outputs(self, outputs):
        grids, strides = [], []
        for (h, w), stride in zip(self.hw, STRIDES, strict=True):
            yv, xv = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
            grids.append(torch.stack((xv, yv), 2).view(1, -1, 2))
            strides.append(torch.full((1, h * w, 1), float(stride)))
        grids = torch.cat(grids, 1).to(outputs.device, outputs.dtype)
        strides = torch.cat(strides, 1).to(outputs.device, outputs.dtype)
        xy = (outputs[..., :2] + grids) * strides
        wh = torch.exp(outputs[..., 2:4]) * strides
        return torch.cat([xy, wh, outputs[..., 4:]], -1)

    def get_losses(
        self,
        imgs,
        x_shifts,
        y_shifts,
        expanded_strides,
        labels,
        outputs,
        origin_preds,
        dtype,
    ):
        bbox_preds = outputs[:, :, :4]  # [batch, n_anchors_all, 4]
        obj_preds = outputs[:, :, 4:5]  # [batch, n_anchors_all, 1]
        cls_preds = outputs[:, :, 5:]  # [batch, n_anchors_all, n_cls]

        # calculate targets
        nlabel = (labels.sum(dim=2) > 0).sum(dim=1)  # number of objects

        total_num_anchors = outputs.shape[1]
        x_shifts = torch.cat(x_shifts, 1)  # [1, n_anchors_all]
        y_shifts = torch.cat(y_shifts, 1)  # [1, n_anchors_all]
        expanded_strides = torch.cat(expanded_strides, 1)
        if self.use_l1:
            origin_preds = torch.cat(origin_preds, 1)

        cls_targets = []
        reg_targets = []
        l1_targets = []
        obj_targets = []
        fg_masks = []

        num_fg = 0.0
        num_gts = 0.0

        for batch_idx in range(outputs.shape[0]):
            num_gt = int(nlabel[batch_idx])
            num_gts += num_gt
            if num_gt == 0:
                cls_target = outputs.new_zeros((0, self.num_classes))
                reg_target = outputs.new_zeros((0, 4))
                l1_target = outputs.new_zeros((0, 4))
                obj_target = outputs.new_zeros((total_num_anchors, 1))
                fg_mask = outputs.new_zeros(total_num_anchors).bool()
            else:
                gt_bboxes_per_image = labels[batch_idx, :num_gt, 1:5]
                gt_classes = labels[batch_idx, :num_gt, 0]
                bboxes_preds_per_image = bbox_preds[batch_idx]

                try:
                    (
                        gt_matched_classes,
                        fg_mask,
                        pred_ious_this_matching,
                        matched_gt_inds,
                        num_fg_img,
                    ) = self.get_assignments(  # noqa
                        batch_idx,
                        num_gt,
                        gt_bboxes_per_image,
                        gt_classes,
                        bboxes_preds_per_image,
                        expanded_strides,
                        x_shifts,
                        y_shifts,
                        cls_preds,
                        obj_preds,
                    )
                except RuntimeError as e:
                    # TODO: the string might change, consider a better way
                    if "CUDA out of memory. " not in str(e):
                        raise  # RuntimeError might not caused by CUDA OOM

                    print(
                        "OOM RuntimeError is raised due to the huge memory cost during label assignment. \
                           CPU mode is applied in this batch. If you want to avoid this issue, \
                           try to reduce the batch size or image size."
                    )
                    torch.cuda.empty_cache()
                    (
                        gt_matched_classes,
                        fg_mask,
                        pred_ious_this_matching,
                        matched_gt_inds,
                        num_fg_img,
                    ) = self.get_assignments(  # noqa
                        batch_idx,
                        num_gt,
                        gt_bboxes_per_image,
                        gt_classes,
                        bboxes_preds_per_image,
                        expanded_strides,
                        x_shifts,
                        y_shifts,
                        cls_preds,
                        obj_preds,
                        "cpu",
                    )

                torch.cuda.empty_cache()
                num_fg += num_fg_img

                cls_target = F.one_hot(
                    gt_matched_classes.to(torch.int64), self.num_classes
                ) * pred_ious_this_matching.unsqueeze(-1)
                obj_target = fg_mask.unsqueeze(-1)
                reg_target = gt_bboxes_per_image[matched_gt_inds]
                if self.use_l1:
                    l1_target = self.get_l1_target(
                        outputs.new_zeros((num_fg_img, 4)),
                        gt_bboxes_per_image[matched_gt_inds],
                        expanded_strides[0][fg_mask],
                        x_shifts=x_shifts[0][fg_mask],
                        y_shifts=y_shifts[0][fg_mask],
                    )

            cls_targets.append(cls_target)
            reg_targets.append(reg_target)
            obj_targets.append(obj_target.to(dtype))
            fg_masks.append(fg_mask)
            if self.use_l1:
                l1_targets.append(l1_target)

        cls_targets = torch.cat(cls_targets, 0)
        reg_targets = torch.cat(reg_targets, 0)
        obj_targets = torch.cat(obj_targets, 0)
        fg_masks = torch.cat(fg_masks, 0)
        if self.use_l1:
            l1_targets = torch.cat(l1_targets, 0)

        num_fg = max(num_fg, 1)
        loss_iou = (
            self.iou_loss(bbox_preds.view(-1, 4)[fg_masks], reg_targets)
        ).sum() / num_fg
        loss_obj = (
            self.bcewithlog_loss(obj_preds.view(-1, 1), obj_targets)
        ).sum() / num_fg
        loss_cls = (
            self.bcewithlog_loss(
                cls_preds.view(-1, self.num_classes)[fg_masks], cls_targets
            )
        ).sum() / num_fg
        if self.use_l1:
            loss_l1 = (
                self.l1_loss(origin_preds.view(-1, 4)[fg_masks], l1_targets)
            ).sum() / num_fg
        else:
            loss_l1 = 0.0

        reg_weight = 5.0
        loss = reg_weight * loss_iou + loss_obj + loss_cls + loss_l1

        return (
            loss,
            reg_weight * loss_iou,
            loss_obj,
            loss_cls,
            loss_l1,
            num_fg / max(num_gts, 1),
        )


class YOLOX(nn.Module):
    """The whole detector, with MMDetection's attribute names."""

    def __init__(self):
        """Build the backbone, neck and head; weights come from `load_state_dict`."""
        super().__init__()
        self.backbone = CSPDarknet()
        self.neck = YOLOXPAFPN()
        self.bbox_head = YOLOXHead()

    def forward(self, x: torch.Tensor, targets = None) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """The head's outputs per level for a (1, 3, 640, 640) image."""
        fpn_outs = self.neck(self.backbone(x))

        if self.training and targets is not None:
            loss, iou_loss, conf_loss, cls_loss, l1_loss, num_fg = self.bbox_head(fpn_outs, targets, x)

            outputs = {
                "total_loss": loss,
                "iou_loss": iou_loss,
                "l1_loss": l1_loss,
                "conf_loss": conf_loss,
                "cls_loss": cls_loss,
                "num_fg": num_fg,
            }
        else:
            outputs = self.head(fpn_outs)

        return outputs
        # return self.bbox_head(self.neck(self.backbone(x)))


def build() -> YOLOX:
    """The YOLOX-X, in eval mode, without weights."""
    return YOLOX().eval()


def prepare(image_bgr: np.ndarray, device: torch.device) -> Prepared:
    """Resize to fit 640 x 640 and pad to that square with 114, as YOLOX's test pipeline; BGR, not normalised."""
    resized, scale_x, scale_y = rescale_keep_ratio(image_bgr, (TEST_SIZE, TEST_SIZE))
    height, width = resized.shape[:2]
    padded = cv2.copyMakeBorder(
        resized, 0, TEST_SIZE - height, 0, TEST_SIZE - width, cv2.BORDER_CONSTANT, value=(PAD_VALUE,) * 3
    )
    tensor = torch.as_tensor(padded).to(device).permute(2, 0, 1).float().unsqueeze(0)
    return Prepared(tensor, height, width, scale_x, scale_y)


@torch.no_grad()
def detect(model: YOLOX, prepared: Prepared) -> tuple[torch.Tensor, torch.Tensor]:
    """Person detections for one image prepared by this module's `prepare`.

    Returns:
        Boxes (N, 4) float32, x1 y1 x2 y2 in original-image pixels, and their scores (N,), best first.
    """
    all_cls: list[torch.Tensor] = []
    all_boxes: list[torch.Tensor] = []
    all_obj: list[torch.Tensor] = []
    for (cls, reg, obj), stride in zip(model(prepared.tensor), STRIDES, strict=True):
        height, width = cls.shape[2:]
        ys, xs = torch.meshgrid(
            torch.arange(height, device=cls.device, dtype=torch.float32) * stride,
            torch.arange(width, device=cls.device, dtype=torch.float32) * stride,
            indexing="ij",
        )
        priors = torch.stack([xs.reshape(-1), ys.reshape(-1)], dim=-1)
        values = reg[0].permute(1, 2, 0).reshape(-1, 4)
        centres = values[:, :2] * stride + priors
        sizes = values[:, 2:].exp() * stride
        all_boxes.append(torch.cat([centres - sizes / 2, centres + sizes / 2], dim=-1))
        all_cls.append(cls[0].permute(1, 2, 0).reshape(-1, NUM_CLASSES))
        all_obj.append(obj[0].permute(1, 2, 0).reshape(-1))
    class_scores = torch.cat(all_cls).sigmoid()
    objectness = torch.cat(all_obj).sigmoid()
    max_scores, labels = class_scores.max(dim=1)
    valid = objectness * max_scores >= SCORE_THR
    boxes = torch.cat(all_boxes)[valid]
    scale = boxes.new_tensor([prepared.scale_x, prepared.scale_y, prepared.scale_x, prepared.scale_y])
    boxes = boxes / scale
    scores = max_scores[valid] * objectness[valid]
    labels = labels[valid]
    if boxes.numel() == 0:
        return boxes, scores
    keep = batched_nms(boxes, scores, labels, NMS_IOU)  # Deviation D1: torchvision's NMS for mmcv's
    person = labels[keep] == PERSON
    return boxes[keep][person], scores[keep][person]
