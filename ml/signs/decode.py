"""Anchor-free grid decoding and pure-PyTorch per-class NMS."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def box_iou_xyxy(boxes1: torch.Tensor, boxes2: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Compute pairwise IoU between [N, 4] and [M, 4] xyxy tensors."""
    area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=0.0) * (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0.0)
    area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=0.0) * (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0.0)

    lt = torch.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = torch.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = (rb - lt).clamp(min=0.0)
    inter = wh[:, :, 0] * wh[:, :, 1]
    union = area1[:, None] + area2[None, :] - inter + eps
    return inter / union


def nms_xyxy(boxes: torch.Tensor, scores: torch.Tensor, iou_thresh: float = 0.45) -> torch.Tensor:
    """Pure-PyTorch greedy Non-Maximum Suppression returning kept indices."""
    if boxes.numel() == 0:
        return torch.empty((0,), dtype=torch.long, device=boxes.device)

    order = torch.argsort(scores, descending=True)
    keep: list[int] = []
    while order.numel() > 0:
        i = int(order[0].item())
        keep.append(i)
        if order.numel() == 1:
            break
        rest = order[1:]
        ious = box_iou_xyxy(boxes[i : i + 1], boxes[rest]).squeeze(0)
        order = rest[ious <= iou_thresh]
    return torch.tensor(keep, dtype=torch.long, device=boxes.device)


@torch.no_grad()
def decode_predictions(
    outputs: dict[str, torch.Tensor],
    stride: int = 8,
    input_w: int = 384,
    input_h: int = 216,
    conf_thresh: float = 0.25,
    nms_iou: float = 0.45,
    max_det: int = 50,
) -> list[dict[str, torch.Tensor]]:
    """Decode SignCNN grid outputs into per-image boxes, scores, labels (in input coords)."""
    obj_prob = torch.sigmoid(outputs["obj"])       # [B, 1, H, W]
    cls_prob = torch.sigmoid(outputs["cls"])       # [B, C, H, W]
    pred_ltrb = F.softplus(outputs["box"]) * float(stride)  # [B, 4, H, W]

    batch_size, num_classes, grid_h, grid_w = cls_prob.shape
    device = obj_prob.device

    ys = (torch.arange(grid_h, device=device, dtype=torch.float32) + 0.5) * float(stride)
    xs = (torch.arange(grid_w, device=device, dtype=torch.float32) + 0.5) * float(stride)
    cy_grid, cx_grid = torch.meshgrid(ys, xs, indexing="ij")

    results: list[dict[str, torch.Tensor]] = []
    for b in range(batch_size):
        scores_map = obj_prob[b] * cls_prob[b]  # [C, H, W]
        x1 = (cx_grid - pred_ltrb[b, 0]).clamp(0.0, float(input_w))
        y1 = (cy_grid - pred_ltrb[b, 1]).clamp(0.0, float(input_h))
        x2 = (cx_grid + pred_ltrb[b, 2]).clamp(0.0, float(input_w))
        y2 = (cy_grid + pred_ltrb[b, 3]).clamp(0.0, float(input_h))
        boxes_grid = torch.stack([x1, y1, x2, y2], dim=-1)  # [H, W, 4]

        all_boxes = []
        all_scores = []
        all_labels = []

        for c in range(num_classes):
            s_c = scores_map[c]
            mask = s_c >= conf_thresh
            if not mask.any():
                continue
            b_c = boxes_grid[mask]
            sc_c = s_c[mask]
            valid_wh = (b_c[:, 2] - b_c[:, 0] >= 2.0) & (b_c[:, 3] - b_c[:, 1] >= 2.0)
            b_c = b_c[valid_wh]
            sc_c = sc_c[valid_wh]
            if b_c.numel() == 0:
                continue
            keep = nms_xyxy(b_c, sc_c, iou_thresh=nms_iou)
            all_boxes.append(b_c[keep])
            all_scores.append(sc_c[keep])
            all_labels.append(torch.full((keep.numel(),), c, dtype=torch.long, device=device))

        if all_boxes:
            cat_b = torch.cat(all_boxes, dim=0)
            cat_s = torch.cat(all_scores, dim=0)
            cat_l = torch.cat(all_labels, dim=0)
            if cat_s.numel() > max_det:
                top = torch.argsort(cat_s, descending=True)[:max_det]
                cat_b, cat_s, cat_l = cat_b[top], cat_s[top], cat_l[top]
        else:
            cat_b = torch.zeros((0, 4), dtype=torch.float32, device=device)
            cat_s = torch.zeros((0,), dtype=torch.float32, device=device)
            cat_l = torch.zeros((0,), dtype=torch.long, device=device)

        results.append({"boxes": cat_b, "scores": cat_s, "labels": cat_l})
    return results
