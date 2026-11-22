"""YOLOX's training loss with a per-ground-truth weight: the age-debiasing hook (DEBIASING ADDITION, its own module).

The baseline port (`detectors/yolox.py`) is inference-only and is NOT modified. This module reads what its model already
returns, the raw per-level outputs of `YOLOX.forward`, and computes the loss from them, so nothing the baseline,
`make detect` or the parity layers depend on can change. Everything here follows YOLOX / MMDetection's training loss
(SimOTA label assignment, IoU + objectness + class loss, optional L1) except the one addition marked WEIGHT.
"""

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .detectors.yolox import NUM_CLASSES, STRIDES

SIMOTA_CENTER_RADIUS = 2.5  # checkpoint config, train_cfg assigner SimOTAAssigner center_radius
SIMOTA_IOU_WEIGHT = 3.0  # SimOTAAssigner iou_weight
SIMOTA_CANDIDATE_TOPK = 10  # SimOTAAssigner candidate_topk (the dynamic-k estimate uses the 10 best IoUs)
SIMOTA_INF = 100000.0  # SimOTAAssigner cost of an anchor outside the ground truth's box and centre region
LOSS_WEIGHT_IOU = 5.0  # checkpoint config, loss_bbox loss_weight (loss_obj, loss_cls and loss_l1 weigh 1.0)
EPS = 1e-8

LevelOutput = tuple[torch.Tensor, torch.Tensor, torch.Tensor]  # (class logits, box values, objectness logit)


@dataclass(frozen=True)
class HeadLosses:
    """The loss terms of one training batch.

    Attributes:
        total: The sum the optimiser minimises (IoU term weighted by 5, as the checkpoint's config).
        iou: Box loss, `1 - IoU^2` per matched anchor.
        obj: Objectness loss over all anchors.
        cls: Class loss over matched anchors.
        l1: L1 loss on the raw box values; zero unless `use_l1` (the last epochs).
        fg_per_gt: Matched anchors per ground-truth box, to watch that the assignment finds anchors.
    """

    total: torch.Tensor
    iou: torch.Tensor
    obj: torch.Tensor
    cls: torch.Tensor
    l1: torch.Tensor
    fg_per_gt: float


def cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    """(N, 4) boxes as centre x, centre y, width, height -> left, top, right, bottom."""
    half = boxes[:, 2:] / 2
    return torch.cat([boxes[:, :2] - half, boxes[:, :2] + half], dim=1)


def pairwise_iou(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """IoU of every box in `a` (N, 4) with every box in `b` (M, 4), all as left, top, right, bottom -> (N, M)."""
    area_a = (a[:, 2] - a[:, 0]).clamp(min=0) * (a[:, 3] - a[:, 1]).clamp(min=0)
    area_b = (b[:, 2] - b[:, 0]).clamp(min=0) * (b[:, 3] - b[:, 1]).clamp(min=0)
    top_left = torch.max(a[:, None, :2], b[None, :, :2])
    bottom_right = torch.min(a[:, None, 2:], b[None, :, 2:])
    size = (bottom_right - top_left).clamp(min=0)
    inter = size[..., 0] * size[..., 1]
    return inter / (area_a[:, None] + area_b[None, :] - inter + EPS)


def iou_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """`1 - IoU^2` of each predicted box against its target, (N, 4) each as centre x, centre y, width, height -> (N,)."""
    a, b = cxcywh_to_xyxy(pred), cxcywh_to_xyxy(target)
    size = (torch.min(a[:, 2:], b[:, 2:]) - torch.max(a[:, :2], b[:, :2])).clamp(min=0)
    inter = size[:, 0] * size[:, 1]
    union = pred[:, 2] * pred[:, 3] + target[:, 2] * target[:, 3] - inter
    return 1 - (inter / (union + 1e-16)) ** 2


@torch.no_grad()
def assign(
    gt_boxes: torch.Tensor,
    gt_classes: torch.Tensor,
    bbox_preds: torch.Tensor,
    obj_preds: torch.Tensor,
    cls_preds: torch.Tensor,
    x_shift: torch.Tensor,
    y_shift: torch.Tensor,
    stride: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """SimOTA, as MMDetection's `SimOTAAssigner`, for one image. Not differentiable.

    Candidate anchors are those whose centre lies inside a ground-truth box or within `SIMOTA_CENTER_RADIUS` strides of
    its centre. Each ground truth takes its k cheapest candidates (cost = class cost + 3 x -log IoU, with a large penalty
    outside box AND centre region), k estimated from the sum of its 10 best IoUs. An anchor wanted by several ground
    truths goes to the cheapest.

    Args:
        gt_boxes: (n, 4) centre x, centre y, width, height.
        gt_classes: (n,) class indices.
        bbox_preds: (anchors, 4) decoded boxes, same format.
        obj_preds: (anchors, 1) objectness logits.
        cls_preds: (anchors, classes) class logits.
        x_shift: (anchors,) cell column of each anchor.
        y_shift: (anchors,) cell row of each anchor.
        stride: (anchors,) stride of each anchor's level.

    Returns:
        fg_mask: (anchors,) bool, the matched anchors.
        matched: (matched anchors,) index of the ground truth of each, in anchor order.
        matched_iou: (matched anchors,) IoU of each anchor's box with its ground truth.
    """
    n_gt, n_anchors = gt_boxes.shape[0], bbox_preds.shape[0]
    centre_x, centre_y = (x_shift + 0.5) * stride, (y_shift + 0.5) * stride  # anchor centres in input pixels
    gt_xyxy = cxcywh_to_xyxy(gt_boxes)
    in_box = torch.stack(
        [
            centre_x[:, None] - gt_xyxy[None, :, 0],
            centre_y[:, None] - gt_xyxy[None, :, 1],
            gt_xyxy[None, :, 2] - centre_x[:, None],
            gt_xyxy[None, :, 3] - centre_y[:, None],
        ],
        dim=-1,
    ).min(-1).values > 0  # (anchors, n)
    radius = SIMOTA_CENTER_RADIUS * stride[:, None]
    in_centre = ((centre_x[:, None] - gt_boxes[None, :, 0]).abs() < radius) & (
        (centre_y[:, None] - gt_boxes[None, :, 1]).abs() < radius
    )
    candidate = in_box.any(1) | in_centre.any(1)
    fg_mask = torch.zeros(n_anchors, dtype=torch.bool, device=gt_boxes.device)
    if not bool(candidate.any()):
        empty = gt_boxes.new_zeros(0)
        return fg_mask, empty.to(torch.int64), empty
    in_both = (in_box & in_centre)[candidate].T  # (n, candidates)

    ious = pairwise_iou(gt_xyxy, cxcywh_to_xyxy(bbox_preds[candidate]))  # (n, candidates)
    iou_cost = -torch.log(ious + 1e-7) * SIMOTA_IOU_WEIGHT
    scores = (cls_preds[candidate].float().sigmoid() * obj_preds[candidate].float().sigmoid()).sqrt()
    onehot = F.one_hot(gt_classes.to(torch.int64), NUM_CLASSES).float()
    cls_cost = F.binary_cross_entropy(
        scores[None].expand(n_gt, -1, -1), onehot[:, None, :].expand(-1, scores.shape[0], -1), reduction="none"
    ).sum(-1)
    cost = cls_cost + iou_cost + (~in_both) * SIMOTA_INF

    # Dynamic-k matching: each ground truth takes its k cheapest candidates, k from the sum of its best IoUs.
    matching = torch.zeros_like(cost, dtype=torch.bool)
    topk_ious = torch.topk(ious, min(SIMOTA_CANDIDATE_TOPK, ious.shape[1]), dim=1).values
    dynamic_k = torch.clamp(topk_ious.sum(1).int(), min=1)
    for g in range(n_gt):
        cheapest = torch.topk(cost[g], k=int(dynamic_k[g]), largest=False).indices
        matching[g, cheapest] = True
    contested = matching.sum(0) > 1  # an anchor taken by several ground truths goes to the cheapest
    if bool(contested.any()):
        best = cost[:, contested].argmin(0)
        matching[:, contested] = False
        matching[best, contested.nonzero().squeeze(1)] = True
    taken = matching.any(0)
    matched = matching[:, taken].to(torch.int64).argmax(0)
    matched_iou = (matching.to(ious.dtype) * ious).sum(0)[taken]
    fg_mask[candidate.nonzero().squeeze(1)[taken]] = True
    return fg_mask, matched, matched_iou


def l1_target(boxes: torch.Tensor, stride: torch.Tensor, x_shift: torch.Tensor, y_shift: torch.Tensor) -> torch.Tensor:
    """The ground truth in the head's raw output space (offset in cells, log size in strides)."""
    return torch.stack(
        [
            boxes[:, 0] / stride - x_shift,
            boxes[:, 1] / stride - y_shift,
            torch.log(boxes[:, 2] / stride + EPS),
            torch.log(boxes[:, 3] / stride + EPS),
        ],
        dim=1,
    )


def compute_loss(per_level: list[LevelOutput], labels: torch.Tensor, use_l1: bool = False) -> HeadLosses:
    """The training loss of a batch, from the raw outputs of `YOLOX.forward`, with a weight per ground truth.

    Args:
        per_level: What `YOLOX.forward` returned: per level, class logits, box values and an objectness logit.
        labels: (batch, max_boxes, 5 or 6) float. Columns: class, centre x, centre y, width, height (pixels of the
            640 x 640 network input), and optionally a loss weight. Rows are padded with zeros at the end.
            Without the sixth column every box weighs 1, which is the unmodified YOLOX loss.
        use_l1: Add the L1 loss on the raw box values (YOLOX turns it on for the last epochs).

    WEIGHT (the age-debiasing addition): the weight of a ground truth multiplies the box, class and L1 loss of every
    anchor assigned to it, so a box with weight 2 counts as two boxes. Objectness is weighted the same way on the anchors
    assigned to it; background anchors keep weight 1, because background has no age.
    """
    # --- Flatten the levels into (batch, all anchors, ...) and decode the boxes, as inference does. ---
    decoded: list[torch.Tensor] = []
    raw_boxes: list[torch.Tensor] = []
    x_shifts: list[torch.Tensor] = []
    y_shifts: list[torch.Tensor] = []
    strides: list[torch.Tensor] = []
    for (cls_out, reg_out, obj_out), stride in zip(per_level, STRIDES, strict=True):
        batch, _, h, w = reg_out.shape
        flat = torch.cat([reg_out, obj_out, cls_out], dim=1).permute(0, 2, 3, 1).reshape(batch, h * w, 5 + NUM_CLASSES)
        ys, xs = torch.meshgrid(torch.arange(h, device=flat.device), torch.arange(w, device=flat.device), indexing="ij")
        grid = torch.stack((xs, ys), dim=2).reshape(1, h * w, 2).to(flat.dtype)
        centre = (flat[..., :2] + grid) * stride  # prior (cell top-left) + offset x stride, as `detect`
        size = torch.exp(flat[..., 2:4]) * stride
        decoded.append(torch.cat([centre, size, flat[..., 4:]], dim=-1))
        raw_boxes.append(flat[..., :4])
        x_shifts.append(grid[..., 0])
        y_shifts.append(grid[..., 1])
        strides.append(torch.full((1, h * w), float(stride), device=flat.device, dtype=flat.dtype))
    outputs = torch.cat(decoded, dim=1)  # (batch, anchors, 4 + 1 + classes)
    raw = torch.cat(raw_boxes, dim=1)  # (batch, anchors, 4), before decoding: the L1 loss compares these
    x_shift = torch.cat(x_shifts, dim=1)[0]  # (anchors,) cell column
    y_shift = torch.cat(y_shifts, dim=1)[0]
    stride_all = torch.cat(strides, dim=1)[0]
    bbox_preds, obj_preds, cls_preds = outputs[..., :4], outputs[..., 4:5], outputs[..., 5:]
    n_anchors = outputs.shape[1]

    # --- Per image: assign anchors to ground truths (SimOTA), and collect targets and weights. ---
    has_weights = labels.shape[2] > 5
    n_boxes = (labels[..., :5].sum(dim=2) > 0).sum(dim=1)
    reg_targets: list[torch.Tensor] = []
    cls_targets: list[torch.Tensor] = []
    l1_targets: list[torch.Tensor] = []
    fg_masks: list[torch.Tensor] = []
    fg_weights: list[torch.Tensor] = []
    obj_weights: list[torch.Tensor] = []
    n_gt_total = 0
    for i in range(outputs.shape[0]):
        n_gt = int(n_boxes[i])
        n_gt_total += n_gt
        if n_gt == 0:
            fg_masks.append(outputs.new_zeros(n_anchors, dtype=torch.bool))
            obj_weights.append(outputs.new_ones(n_anchors))
            continue
        gt_boxes = labels[i, :n_gt, 1:5]
        gt_classes = labels[i, :n_gt, 0]
        gt_weights = labels[i, :n_gt, 5] if has_weights else outputs.new_ones(n_gt)  # WEIGHT: per-box weight
        fg_mask, matched, matched_iou = assign(
            gt_boxes, gt_classes, bbox_preds[i], obj_preds[i], cls_preds[i], x_shift, y_shift, stride_all
        )
        fg_masks.append(fg_mask)
        matched_boxes = gt_boxes[matched]
        reg_targets.append(matched_boxes)
        cls_targets.append(F.one_hot(gt_classes[matched].to(torch.int64), NUM_CLASSES) * matched_iou.unsqueeze(-1))
        if use_l1:
            l1_targets.append(l1_target(matched_boxes, stride_all[fg_mask], x_shift[fg_mask], y_shift[fg_mask]))
        weight_fg = gt_weights[matched]  # WEIGHT: the weight of the ground truth each foreground anchor was matched to
        fg_weights.append(weight_fg)
        weight_all = outputs.new_ones(n_anchors)  # background anchors weigh 1
        weight_all[fg_mask] = weight_fg
        obj_weights.append(weight_all)

    fg_all = torch.cat(fg_masks)
    num_fg = max(float(fg_all.sum()), 1.0)
    weight_fg_all = torch.cat(fg_weights) if fg_weights else outputs.new_zeros(0)
    weight_obj_all = torch.cat(obj_weights)
    obj_targets = fg_all.unsqueeze(-1).to(outputs.dtype)
    reg_target = torch.cat(reg_targets) if reg_targets else outputs.new_zeros((0, 4))
    cls_target = torch.cat(cls_targets) if cls_targets else outputs.new_zeros((0, NUM_CLASSES))

    # --- Weighted losses: sum over anchors of weight x loss, divided by the number of matched anchors. ---
    loss_iou = (iou_loss(bbox_preds.reshape(-1, 4)[fg_all], reg_target) * weight_fg_all).sum() / num_fg
    obj_loss = F.binary_cross_entropy_with_logits(obj_preds.reshape(-1, 1), obj_targets, reduction="none")
    loss_obj = (obj_loss.squeeze(1) * weight_obj_all).sum() / num_fg
    cls_loss = F.binary_cross_entropy_with_logits(cls_preds.reshape(-1, NUM_CLASSES)[fg_all], cls_target, reduction="none")
    loss_cls = (cls_loss.sum(1) * weight_fg_all).sum() / num_fg
    if use_l1 and l1_targets:
        l1 = F.l1_loss(raw.reshape(-1, 4)[fg_all], torch.cat(l1_targets), reduction="none")
        loss_l1 = (l1.sum(1) * weight_fg_all).sum() / num_fg
    else:
        loss_l1 = outputs.new_zeros(())
    total = LOSS_WEIGHT_IOU * loss_iou + loss_obj + loss_cls + loss_l1
    return HeadLosses(total, loss_iou, loss_obj, loss_cls, loss_l1, num_fg / max(n_gt_total, 1))
