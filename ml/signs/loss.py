"""Anchor-free grid target assignment, focal objectness loss, and GIoU+SmoothL1 box loss."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def giou_loss_xyxy(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Elementwise 1 - GIoU loss for aligned [N, 4] xyxy boxes."""
    px1, py1, px2, py2 = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
    tx1, ty1, tx2, ty2 = target[:, 0], target[:, 1], target[:, 2], target[:, 3]

    inter_x1 = torch.maximum(px1, tx1)
    inter_y1 = torch.maximum(py1, ty1)
    inter_x2 = torch.minimum(px2, tx2)
    inter_y2 = torch.minimum(py2, ty2)
    inter = (inter_x2 - inter_x1).clamp(min=0.0) * (inter_y2 - inter_y1).clamp(min=0.0)

    area_p = (px2 - px1).clamp(min=0.0) * (py2 - py1).clamp(min=0.0)
    area_t = (tx2 - tx1).clamp(min=0.0) * (ty2 - ty1).clamp(min=0.0)
    union = area_p + area_t - inter + eps
    iou = inter / union

    enc_x1 = torch.minimum(px1, tx1)
    enc_y1 = torch.minimum(py1, ty1)
    enc_x2 = torch.maximum(px2, tx2)
    enc_y2 = torch.maximum(py2, ty2)
    enc_area = (enc_x2 - enc_x1).clamp(min=0.0) * (enc_y2 - enc_y1).clamp(min=0.0) + eps

    giou = iou - (enc_area - union) / enc_area
    return 1.0 - giou


def binary_focal_loss_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    alpha: float = 0.25,
    gamma: float = 2.0,
) -> torch.Tensor:
    """Binary focal loss for severe positive/negative grid imbalance."""
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    prob = torch.sigmoid(logits)
    pt = targets * prob + (1.0 - targets) * (1.0 - prob)
    alpha_t = targets * alpha + (1.0 - targets) * (1.0 - alpha)
    return alpha_t * ((1.0 - pt) ** gamma) * bce


class SignDetectionLoss(nn.Module):
    """Single-scale anchor-free detection loss (stride=8).

    Positive assignment:
      - Center cell of each GT box + 3x3 neighbors whose centers lie strictly inside the box.
      - Collision rule: if two boxes cover the same cell, the smaller-area box owns the cell.
    Negative weighting:
      - Binary focal loss (alpha=0.25, gamma=2.0) down-weights easy background cells.
    Box regression:
      - 1 - GIoU on decoded xyxy boxes + 0.25 * SmoothL1 on (l, t, r, b) in stride units.
    """

    def __init__(
        self,
        num_classes: int = 1,
        stride: int = 8,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
        box_weight: float = 2.0,
        cls_weight: float = 0.5,
        center_radius: int = 1,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.stride = int(stride)
        self.focal_alpha = float(focal_alpha)
        self.focal_gamma = float(focal_gamma)
        self.box_weight = float(box_weight)
        self.cls_weight = float(cls_weight)
        self.center_radius = int(center_radius)

    def build_targets(
        self,
        targets: list[dict],
        grid_h: int,
        grid_w: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size = len(targets)
        obj_target = torch.zeros((batch_size, 1, grid_h, grid_w), dtype=torch.float32, device=device)
        box_target_ltrb = torch.zeros((batch_size, 4, grid_h, grid_w), dtype=torch.float32, device=device)
        box_target_xyxy = torch.zeros((batch_size, 4, grid_h, grid_w), dtype=torch.float32, device=device)
        cls_target = torch.zeros((batch_size, self.num_classes, grid_h, grid_w), dtype=torch.float32, device=device)

        s = float(self.stride)

        for b_idx, t in enumerate(targets):
            boxes = t["boxes"]
            labels = t["labels"]
            if boxes.numel() == 0:
                continue

            # Track smallest assigned area per cell to resolve overlapping-box collisions
            best_area = torch.full((grid_h, grid_w), float("inf"), dtype=torch.float32)

            boxes_cpu = boxes.detach().cpu()
            labels_cpu = labels.detach().cpu()

            for k in range(boxes_cpu.shape[0]):
                x1, y1, x2, y2 = [float(v) for v in boxes_cpu[k]]
                cls_id = int(labels_cpu[k])
                bw = max(x2 - x1, 1e-3)
                bh = max(y2 - y1, 1e-3)
                area = bw * bh

                cx = 0.5 * (x1 + x2)
                cy = 0.5 * (y1 + y2)
                cgx = max(0, min(grid_w - 1, int(cx // s)))
                cgy = max(0, min(grid_h - 1, int(cy // s)))

                for dy in range(-self.center_radius, self.center_radius + 1):
                    gy = cgy + dy
                    if gy < 0 or gy >= grid_h:
                        continue
                    cell_cy = (gy + 0.5) * s
                    for dx in range(-self.center_radius, self.center_radius + 1):
                        gx = cgx + dx
                        if gx < 0 or gx >= grid_w:
                            continue
                        cell_cx = (gx + 0.5) * s
                        is_center = (dx == 0 and dy == 0)
                        inside = (x1 < cell_cx < x2) and (y1 < cell_cy < y2)
                        if not (is_center or inside):
                            continue
                        if area >= best_area[gy, gx]:
                            continue

                        best_area[gy, gx] = area
                        obj_target[b_idx, 0, gy, gx] = 1.0
                        l = max(0.0, (cell_cx - x1) / s)
                        t_d = max(0.0, (cell_cy - y1) / s)
                        r = max(0.0, (x2 - cell_cx) / s)
                        b_d = max(0.0, (y2 - cell_cy) / s)
                        box_target_ltrb[b_idx, 0, gy, gx] = l
                        box_target_ltrb[b_idx, 1, gy, gx] = t_d
                        box_target_ltrb[b_idx, 2, gy, gx] = r
                        box_target_ltrb[b_idx, 3, gy, gx] = b_d
                        box_target_xyxy[b_idx, 0, gy, gx] = x1
                        box_target_xyxy[b_idx, 1, gy, gx] = y1
                        box_target_xyxy[b_idx, 2, gy, gx] = x2
                        box_target_xyxy[b_idx, 3, gy, gx] = y2
                        cls_target[b_idx, :, gy, gx] = 0.0
                        cls_target[b_idx, cls_id, gy, gx] = 1.0

        return obj_target, box_target_ltrb, box_target_xyxy, cls_target

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        targets: list[dict],
    ) -> dict[str, torch.Tensor]:
        obj_logits = outputs["obj"]
        box_raw = outputs["box"]
        cls_logits = outputs["cls"]
        device = obj_logits.device
        _, _, grid_h, grid_w = obj_logits.shape

        obj_t, box_ltrb_t, box_xyxy_t, cls_t = self.build_targets(targets, grid_h, grid_w, device)

        pos_mask = obj_t[:, 0] > 0.5  # [B, H, W]
        num_pos = int(pos_mask.sum().item())
        normalizer = float(max(num_pos, 1))

        focal_map = binary_focal_loss_with_logits(
            obj_logits, obj_t, alpha=self.focal_alpha, gamma=self.focal_gamma
        )
        loss_obj = focal_map.sum() / normalizer

        if num_pos > 0:
            s = float(self.stride)
            ys = (torch.arange(grid_h, device=device, dtype=torch.float32) + 0.5) * s
            xs = (torch.arange(grid_w, device=device, dtype=torch.float32) + 0.5) * s
            cy_grid, cx_grid = torch.meshgrid(ys, xs, indexing="ij")

            pred_ltrb = F.softplus(box_raw)  # [B, 4, H, W] in stride units
            pred_x1 = cx_grid.unsqueeze(0) - pred_ltrb[:, 0] * s
            pred_y1 = cy_grid.unsqueeze(0) - pred_ltrb[:, 1] * s
            pred_x2 = cx_grid.unsqueeze(0) + pred_ltrb[:, 2] * s
            pred_y2 = cy_grid.unsqueeze(0) + pred_ltrb[:, 3] * s
            pred_xyxy = torch.stack([pred_x1, pred_y1, pred_x2, pred_y2], dim=1)  # [B, 4, H, W]

            # Gather positive cells -> [N_pos, 4]
            pred_xyxy_pos = pred_xyxy.permute(0, 2, 3, 1)[pos_mask]
            gt_xyxy_pos = box_xyxy_t.permute(0, 2, 3, 1)[pos_mask]
            pred_ltrb_pos = pred_ltrb.permute(0, 2, 3, 1)[pos_mask]
            gt_ltrb_pos = box_ltrb_t.permute(0, 2, 3, 1)[pos_mask]

            loss_giou = giou_loss_xyxy(pred_xyxy_pos, gt_xyxy_pos).mean()
            loss_l1 = F.smooth_l1_loss(pred_ltrb_pos, gt_ltrb_pos, beta=0.5)
            loss_box = loss_giou + 0.25 * loss_l1

            cls_pos = cls_logits.permute(0, 2, 3, 1)[pos_mask]
            cls_t_pos = cls_t.permute(0, 2, 3, 1)[pos_mask]
            loss_cls = F.binary_cross_entropy_with_logits(cls_pos, cls_t_pos)
        else:
            loss_box = obj_logits.new_tensor(0.0)
            loss_cls = obj_logits.new_tensor(0.0)

        total = loss_obj + self.box_weight * loss_box + self.cls_weight * loss_cls
        return {
            "loss": total,
            "loss_obj": loss_obj.detach(),
            "loss_box": loss_box.detach(),
            "loss_cls": loss_cls.detach(),
            "num_pos": obj_logits.new_tensor(float(num_pos)),
        }
