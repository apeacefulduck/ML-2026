"""Detection evaluation metrics: 1-to-1 IoU matching, Precision/Recall/F1, AP50, AP50:95, PR curve."""

from __future__ import annotations

import numpy as np


def iou_matrix_np(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between [N, 4] and [M, 4] xyxy float arrays."""
    if boxes_a.shape[0] == 0 or boxes_b.shape[0] == 0:
        return np.zeros((boxes_a.shape[0], boxes_b.shape[0]), dtype=np.float32)

    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(0.0, boxes_a[:, 3] - boxes_a[:, 1])
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(0.0, boxes_b[:, 3] - boxes_b[:, 1])

    lt = np.maximum(boxes_a[:, None, :2], boxes_b[None, :, :2])
    rb = np.minimum(boxes_a[:, None, 2:], boxes_b[None, :, 2:])
    wh = np.maximum(0.0, rb - lt)
    inter = wh[:, :, 0] * wh[:, :, 1]
    union = area_a[:, None] + area_b[None, :] - inter + 1e-7
    return inter / union


def compute_ap_at_iou(
    predictions: list[dict],
    ground_truths: list[dict],
    iou_thresh: float = 0.50,
    class_id: int = 0,
) -> dict:
    """Compute all-point interpolated AP and full PR curve for a single class.

    Each item in predictions: {"image_id": int, "boxes": np.ndarray[K,4], "scores": np.ndarray[K], "labels": np.ndarray[K]}
    Each item in ground_truths: {"image_id": int, "boxes": np.ndarray[M,4], "labels": np.ndarray[M]}
    """
    gt_by_img: dict[int, np.ndarray] = {}
    matched_by_img: dict[int, np.ndarray] = {}
    total_gt = 0

    for gt in ground_truths:
        img_id = int(gt["image_id"])
        mask = gt["labels"] == class_id
        boxes = gt["boxes"][mask].astype(np.float32).reshape(-1, 4)
        gt_by_img[img_id] = boxes
        matched_by_img[img_id] = np.zeros((boxes.shape[0],), dtype=bool)
        total_gt += boxes.shape[0]

    flat_preds: list[tuple[float, int, np.ndarray]] = []
    for pred in predictions:
        img_id = int(pred["image_id"])
        mask = pred["labels"] == class_id
        boxes = pred["boxes"][mask].astype(np.float32).reshape(-1, 4)
        scores = pred["scores"][mask].astype(np.float32)
        for k in range(boxes.shape[0]):
            flat_preds.append((float(scores[k]), img_id, boxes[k]))

    flat_preds.sort(key=lambda x: x[0], reverse=True)

    if total_gt == 0:
        return {"ap": 0.0, "total_gt": 0, "scores": [], "precisions": [], "recalls": [], "f1s": []}
    if not flat_preds:
        return {"ap": 0.0, "total_gt": total_gt, "scores": [], "precisions": [], "recalls": [], "f1s": []}

    tp = np.zeros((len(flat_preds),), dtype=np.float32)
    fp = np.zeros((len(flat_preds),), dtype=np.float32)
    scores_arr = np.zeros((len(flat_preds),), dtype=np.float32)

    for idx, (score, img_id, pbox) in enumerate(flat_preds):
        scores_arr[idx] = score
        gt_boxes = gt_by_img.get(img_id, np.zeros((0, 4), dtype=np.float32))
        if gt_boxes.shape[0] == 0:
            fp[idx] = 1.0
            continue
        ious = iou_matrix_np(pbox[None, :], gt_boxes)[0]
        best_gt = int(np.argmax(ious))
        if ious[best_gt] >= iou_thresh and not matched_by_img[img_id][best_gt]:
            tp[idx] = 1.0
            matched_by_img[img_id][best_gt] = True
        else:
            fp[idx] = 1.0

    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)
    recalls = cum_tp / float(total_gt)
    precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-9)
    f1s = 2.0 * precisions * recalls / np.maximum(precisions + recalls, 1e-9)

    # All-point interpolation (COCO / VOC2010+)
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(mpre.size - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    change = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[change + 1] - mrec[change]) * mpre[change + 1]))

    return {
        "ap": ap,
        "total_gt": int(total_gt),
        "scores": scores_arr.tolist(),
        "precisions": precisions.tolist(),
        "recalls": recalls.tolist(),
        "f1s": f1s.tolist(),
    }


def compute_coco_ap(
    predictions: list[dict],
    ground_truths: list[dict],
    class_id: int = 0,
) -> dict:
    """Compute AP50, AP75, and AP50:95 (0.50 to 0.95 step 0.05)."""
    iou_thresholds = [round(0.50 + 0.05 * i, 2) for i in range(10)]
    aps = {}
    pr50 = None
    for thr in iou_thresholds:
        res = compute_ap_at_iou(predictions, ground_truths, iou_thresh=thr, class_id=class_id)
        aps[f"AP{int(round(thr * 100))}"] = res["ap"]
        if abs(thr - 0.50) < 1e-6:
            pr50 = res

    return {
        "AP50": aps["AP50"],
        "AP75": aps["AP75"],
        "AP50_95": float(np.mean(list(aps.values()))),
        "per_iou": aps,
        "pr50": pr50,
    }


def select_best_threshold_from_pr(
    pr50: dict,
    min_precision: float = 0.0,
) -> dict:
    """Select confidence threshold maximizing F1 on the validation PR curve."""
    scores = pr50.get("scores", [])
    precs = pr50.get("precisions", [])
    recs = pr50.get("recalls", [])
    f1s = pr50.get("f1s", [])
    if not scores:
        return {"threshold": 0.5, "precision": 0.0, "recall": 0.0, "f1": 0.0}

    best_idx = -1
    best_f1 = -1.0
    for i, (sc, p, r, f1) in enumerate(zip(scores, precs, recs, f1s)):
        if p < min_precision:
            continue
        if f1 > best_f1 or (abs(f1 - best_f1) < 1e-6 and sc > scores[best_idx]):
            best_f1 = f1
            best_idx = i
    if best_idx < 0:
        best_idx = int(np.argmax(f1s))

    # Pick midpoint between best_idx score and next lower score for clean margin
    chosen_score = float(scores[best_idx])
    if best_idx + 1 < len(scores):
        chosen_score = 0.5 * (chosen_score + float(scores[best_idx + 1]))

    return {
        "threshold": round(float(np.clip(chosen_score, 0.05, 0.95)), 4),
        "precision": float(precs[best_idx]),
        "recall": float(recs[best_idx]),
        "f1": float(f1s[best_idx]),
    }


def evaluate_at_threshold(
    predictions: list[dict],
    ground_truths: list[dict],
    conf_thresh: float,
    iou_thresh: float = 0.50,
    class_id: int = 0,
) -> dict:
    """Strict 1-to-1 greedy evaluation at a fixed confidence threshold and IoU threshold."""
    pred_by_img = {int(p["image_id"]): p for p in predictions}

    tp_total = 0
    fp_total = 0
    fn_total = 0
    pos_frames = 0
    pos_frames_hit = 0
    neg_frames = 0
    neg_frames_fp = 0

    per_image: list[dict] = []

    for gt in ground_truths:
        img_id = int(gt["image_id"])
        g_mask = gt["labels"] == class_id
        g_boxes = gt["boxes"][g_mask].astype(np.float32).reshape(-1, 4)

        pred = pred_by_img.get(img_id)
        if pred is None:
            p_boxes = np.zeros((0, 4), dtype=np.float32)
            p_scores = np.zeros((0,), dtype=np.float32)
        else:
            p_mask = (pred["labels"] == class_id) & (pred["scores"] >= conf_thresh)
            p_boxes = pred["boxes"][p_mask].astype(np.float32).reshape(-1, 4)
            p_scores = pred["scores"][p_mask].astype(np.float32)
            order = np.argsort(-p_scores)
            p_boxes = p_boxes[order]
            p_scores = p_scores[order]

        matched_gt = np.zeros((g_boxes.shape[0],), dtype=bool)
        img_tp = 0
        img_fp = 0
        matched_ious = []

        for k in range(p_boxes.shape[0]):
            if g_boxes.shape[0] == 0:
                img_fp += 1
                continue
            ious = iou_matrix_np(p_boxes[k : k + 1], g_boxes)[0]
            best_g = int(np.argmax(ious))
            if ious[best_g] >= iou_thresh and not matched_gt[best_g]:
                matched_gt[best_g] = True
                img_tp += 1
                matched_ious.append(float(ious[best_g]))
            else:
                img_fp += 1

        img_fn = int((~matched_gt).sum())
        tp_total += img_tp
        fp_total += img_fp
        fn_total += img_fn

        is_pos = g_boxes.shape[0] > 0
        if is_pos:
            pos_frames += 1
            if img_tp > 0:
                pos_frames_hit += 1
        else:
            neg_frames += 1
            if img_fp > 0:
                neg_frames_fp += 1

        per_image.append(
            {
                "image_id": img_id,
                "file_name": gt.get("file_name", ""),
                "is_positive": is_pos,
                "gt_count": int(g_boxes.shape[0]),
                "pred_count": int(p_boxes.shape[0]),
                "tp": img_tp,
                "fp": img_fp,
                "fn": img_fn,
                "max_score": float(p_scores[0]) if p_scores.size > 0 else 0.0,
                "mean_tp_iou": float(np.mean(matched_ious)) if matched_ious else 0.0,
            }
        )

    precision = tp_total / max(tp_total + fp_total, 1)
    recall = tp_total / max(tp_total + fn_total, 1)
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-9)

    return {
        "conf_thresh": float(conf_thresh),
        "iou_thresh": float(iou_thresh),
        "tp": int(tp_total),
        "fp": int(fp_total),
        "fn": int(fn_total),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "pos_frames_total": int(pos_frames),
        "pos_frames_detected": int(pos_frames_hit),
        "pos_frame_detection_rate": float(pos_frames_hit / max(pos_frames, 1)),
        "neg_frames_total": int(neg_frames),
        "neg_frames_false_alarm": int(neg_frames_fp),
        "neg_frame_false_alarm_rate": float(neg_frames_fp / max(neg_frames, 1)),
        "per_image": per_image,
    }
