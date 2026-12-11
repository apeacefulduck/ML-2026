"""Independent test set evaluation for SignCNN with partial/full breakdown, PR curve, and visual overlays."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from ml.signs.dataset import SignCocoDataset, collate_sign_batch
from ml.signs.decode import decode_predictions
from ml.signs.metrics import compute_coco_ap, evaluate_at_threshold
from ml.signs.model import SignCNN
from ml.signs.preprocess import boxes_input_to_orig


def is_partial_by_edge(box_xyxy: np.ndarray, img_w: int = 1280, img_h: int = 720, margin: float = 3.0) -> bool:
    """Geometric partial-sign criterion: box touches image boundary within margin px."""
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    return (x1 <= margin) or (y1 <= margin) or (x2 >= img_w - margin) or (y2 >= img_h - margin)


def draw_pr_curve(pr50: dict, ap50: float, chosen_thresh: float, chosen_p: float, chosen_r: float, out_path: Path) -> None:
    W, H = 680, 520
    canvas = np.full((H, W, 3), 255, dtype=np.uint8)
    x0, y0, pw, ph = 75, 55, 550, 400
    cv2.rectangle(canvas, (x0, y0), (x0 + pw, y0 + ph), (200, 200, 200), 1)
    cv2.putText(canvas, f"Test Precision-Recall Curve (IoU=0.50, AP50={ap50:.4f})", (x0, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (20, 20, 20), 2, cv2.LINE_AA)

    for g in range(5):
        gy = y0 + int(ph * g / 4)
        gx = x0 + int(pw * g / 4)
        cv2.line(canvas, (x0, gy), (x0 + pw, gy), (238, 238, 238), 1)
        cv2.line(canvas, (gx, y0), (gx, y0 + ph), (238, 238, 238), 1)
        cv2.putText(canvas, f"{1.0 - g/4:.2f}", (18, gy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (80, 80, 80), 1)
        cv2.putText(canvas, f"{g/4:.2f}", (gx - 12, y0 + ph + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (80, 80, 80), 1)

    recs = pr50.get("recalls", [])
    precs = pr50.get("precisions", [])
    if recs:
        pts = [(x0 + int(r * pw), y0 + ph - int(p * ph)) for r, p in zip(recs, precs)]
        for i in range(1, len(pts)):
            cv2.line(canvas, pts[i - 1], pts[i], (190, 90, 20), 2, cv2.LINE_AA)

    # Mark operating point (chosen from validation PR)
    op_x = x0 + int(chosen_r * pw)
    op_y = y0 + ph - int(chosen_p * ph)
    cv2.circle(canvas, (op_x, op_y), 6, (0, 0, 220), -1)
    cv2.putText(
        canvas,
        f"Val-chosen thr={chosen_thresh:.3f} (P={chosen_p:.3f}, R={chosen_r:.3f})",
        (x0 + 10, y0 + ph - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (0, 0, 180),
        2,
    )
    cv2.putText(canvas, "Recall", (x0 + pw // 2 - 25, H - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (50, 50, 50), 1)
    cv2.putText(canvas, "Prec", (12, y0 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (50, 50, 50), 1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)


def draw_overlay(img_bgr: np.ndarray, gt_boxes: np.ndarray, pred_boxes: np.ndarray, pred_scores: np.ndarray, title: str) -> np.ndarray:
    vis = img_bgr.copy()
    for b in gt_boxes:
        x1, y1, x2, y2 = [int(round(v)) for v in b]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 220, 0), 3)
        cv2.putText(vis, "GT", (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 0), 2, cv2.LINE_AA)
    for b, sc in zip(pred_boxes, pred_scores):
        x1, y1, x2, y2 = [int(round(v)) for v in b]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(vis, f"STOP {sc:.2f}", (x1, min(vis.shape[0] - 8, y2 + 22)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2, cv2.LINE_AA)
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 32), (0, 0, 0), -1)
    cv2.putText(vis, title, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2, cv2.LINE_AA)
    return vis


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("experiments/sign_stop_v1"))
    parser.add_argument("--partial-overrides-json", type=Path, default=None, help="Optional manual partial/full map {file_name: bool}")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required.")
    device = torch.device("cuda:0")

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    input_w = int(ckpt["input_w"])
    input_h = int(ckpt["input_h"])
    conf_thresh = float(ckpt["conf_thresh"])
    nms_iou = float(ckpt["nms_iou"])
    class_names = tuple(ckpt["class_names"])

    model = SignCNN(num_classes=int(ckpt["num_classes"]), base_channels=int(ckpt["base_channels"])).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    test_dir = args.data_root / "test"
    test_ds = SignCocoDataset(
        test_dir,
        input_w=input_w,
        input_h=input_h,
        class_names=class_names,
        augment=False,
        cache_in_ram=False,
    )
    test_loader = DataLoader(test_ds, batch_size=8, shuffle=False, num_workers=0, collate_fn=collate_sign_batch)

    predictions: list[dict] = []
    ground_truths: list[dict] = []

    with torch.inference_mode():
        for imgs, targets in test_loader:
            imgs = imgs.to(device)
            outputs = model(imgs)
            decoded = decode_predictions(
                outputs,
                stride=model.stride,
                input_w=input_w,
                input_h=input_h,
                conf_thresh=0.01,
                nms_iou=nms_iou,
                max_det=50,
            )
            for dec, tgt in zip(decoded, targets):
                p_boxes_orig = boxes_input_to_orig(dec["boxes"].detach().cpu().numpy(), tgt["meta"])
                predictions.append(
                    {
                        "image_id": int(tgt["image_id"]),
                        "file_name": tgt["file_name"],
                        "boxes": p_boxes_orig,
                        "scores": dec["scores"].detach().cpu().numpy(),
                        "labels": dec["labels"].detach().cpu().numpy(),
                    }
                )
                ground_truths.append(
                    {
                        "image_id": int(tgt["image_id"]),
                        "file_name": tgt["file_name"],
                        "boxes": tgt["boxes_orig"].detach().cpu().numpy(),
                        "labels": tgt["labels"].detach().cpu().numpy(),
                    }
                )

    coco_res = compute_coco_ap(predictions, ground_truths, class_id=0)
    eval_res = evaluate_at_threshold(predictions, ground_truths, conf_thresh=conf_thresh, iou_thresh=0.50, class_id=0)

    # Partial vs Full sign breakdown on the 50 positive test images
    manual_overrides: dict[str, bool] = {}
    if args.partial_overrides_json and args.partial_overrides_json.exists():
        manual_overrides = json.loads(args.partial_overrides_json.read_text(encoding="utf-8"))

    per_img_by_id = {r["image_id"]: r for r in eval_res["per_image"]}
    gt_by_id = {g["image_id"]: g for g in ground_truths}
    pred_by_id = {p["image_id"]: p for p in predictions}

    partial_stats = {"total": 0, "detected": 0, "missed": 0, "files": []}
    full_stats = {"total": 0, "detected": 0, "missed": 0, "files": []}

    # Also build a contact sheet of all 50 positive test frames so partial/full can be manually verified
    pos_tiles = []
    for gt in ground_truths:
        if gt["boxes"].shape[0] == 0:
            continue
        img_id = gt["image_id"]
        fname = gt["file_name"]
        box = gt["boxes"][0]
        if fname in manual_overrides:
            is_partial = bool(manual_overrides[fname])
        else:
            is_partial = is_partial_by_edge(box, 1280, 720, margin=3.0)

        rec = per_img_by_id[img_id]
        bucket = partial_stats if is_partial else full_stats
        bucket["total"] += 1
        if rec["tp"] > 0:
            bucket["detected"] += 1
        else:
            bucket["missed"] += 1
        bucket["files"].append(
            {
                "image_id": img_id,
                "file_name": fname,
                "bbox": [round(float(v), 1) for v in box],
                "detected": rec["tp"] > 0,
                "max_score": round(rec["max_score"], 4),
                "iou": round(rec["mean_tp_iou"], 4),
            }
        )

        # Crop around GT for contact sheet
        im = cv2.imread(str(test_dir / fname))
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        pad = 35
        cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
        cx2, cy2 = min(im.shape[1], x2 + pad), min(im.shape[0], y2 + pad)
        crop = im[cy1:cy2, cx1:cx2].copy()
        cv2.rectangle(crop, (x1 - cx1, y1 - cy1), (x2 - cx1, y2 - cy1), (0, 255, 0), 2)
        crop = cv2.resize(crop, (160, 120), interpolation=cv2.INTER_AREA)
        tag = f"{'PART' if is_partial else 'FULL'} {'OK' if rec['tp']>0 else 'MISS'} #{img_id}"
        col = (0, 200, 255) if is_partial else (0, 255, 0)
        if rec["tp"] == 0:
            col = (0, 0, 255)
        cv2.rectangle(crop, (0, 0), (160, 18), (0, 0, 0), -1)
        cv2.putText(crop, tag, (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)
        pos_tiles.append(crop)

    partial_stats["recall"] = partial_stats["detected"] / max(partial_stats["total"], 1)
    full_stats["recall"] = full_stats["detected"] / max(full_stats["total"], 1)

    # Save contact sheet of all 50 positive test crops (5 rows x 10 cols)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if pos_tiles:
        cols = 10
        rows = (len(pos_tiles) + cols - 1) // cols
        blank = np.zeros_like(pos_tiles[0])
        while len(pos_tiles) < rows * cols:
            pos_tiles.append(blank)
        sheet = np.vstack([np.hstack(pos_tiles[r * cols : (r + 1) * cols]) for r in range(rows)])
        cv2.imwrite(str(args.out_dir / "test_50_positives_partial_check.jpg"), sheet)

    # Save visual overlays: missed (FN), false positives (FP), and sample true positives (TP)
    overlays_dir = args.out_dir / "test_overlays"
    overlays_dir.mkdir(parents=True, exist_ok=True)
    fn_saved, fp_saved, tp_saved = 0, 0, 0
    for rec in eval_res["per_image"]:
        img_id = rec["image_id"]
        gt = gt_by_id[img_id]
        pr = pred_by_id[img_id]
        keep = pr["scores"] >= conf_thresh
        p_boxes = pr["boxes"][keep]
        p_scores = pr["scores"][keep]

        kind = None
        if rec["fn"] > 0:
            kind = "FN_missed"
            fn_saved += 1
        elif rec["fp"] > 0:
            kind = "FP_false_alarm"
            fp_saved += 1
        elif rec["tp"] > 0 and tp_saved < 8:
            kind = "TP_detected"
            tp_saved += 1

        if kind is not None:
            im = cv2.imread(str(test_dir / rec["file_name"]))
            title = f"{kind} | id={img_id} | TP={rec['tp']} FP={rec['fp']} FN={rec['fn']} | thr={conf_thresh:.3f}"
            vis = draw_overlay(im, gt["boxes"], p_boxes, p_scores, title)
            out_name = f"{kind}_{img_id:03d}_{Path(rec['file_name']).stem}.jpg"
            cv2.imwrite(str(overlays_dir / out_name), vis)

    draw_pr_curve(
        coco_res["pr50"],
        coco_res["AP50"],
        conf_thresh,
        eval_res["precision"],
        eval_res["recall"],
        args.out_dir / "test_pr_curve.png",
    )

    # Save raw predictions
    raw_preds_out = []
    for pr in predictions:
        raw_preds_out.append(
            {
                "image_id": pr["image_id"],
                "file_name": pr["file_name"],
                "boxes": pr["boxes"].tolist(),
                "scores": pr["scores"].tolist(),
                "labels": pr["labels"].tolist(),
            }
        )
    (args.out_dir / "test_raw_predictions.json").write_text(
        json.dumps(raw_preds_out, indent=2), encoding="utf-8"
    )

    summary = {
        "ckpt": str(args.ckpt),
        "best_epoch": int(ckpt["best_epoch"]),
        "conf_thresh_from_val": conf_thresh,
        "nms_iou": nms_iou,
        "AP50": round(coco_res["AP50"], 4),
        "AP75": round(coco_res["AP75"], 4),
        "AP50_95": round(coco_res["AP50_95"], 4),
        "per_iou_ap": {k: round(v, 4) for k, v in coco_res["per_iou"].items()},
        "at_val_threshold_iou50": {
            "tp": eval_res["tp"],
            "fp": eval_res["fp"],
            "fn": eval_res["fn"],
            "precision": round(eval_res["precision"], 4),
            "recall": round(eval_res["recall"], 4),
            "f1": round(eval_res["f1"], 4),
            "pos_frames_detected": eval_res["pos_frames_detected"],
            "pos_frames_total": eval_res["pos_frames_total"],
            "pos_frame_detection_rate": round(eval_res["pos_frame_detection_rate"], 4),
            "neg_frames_false_alarm": eval_res["neg_frames_false_alarm"],
            "neg_frames_total": eval_res["neg_frames_total"],
            "neg_frame_false_alarm_rate": round(eval_res["neg_frame_false_alarm_rate"], 4),
        },
        "partial_vs_full": {
            "method": "manual_override+edge_margin3px" if manual_overrides else "edge_margin3px_geometric",
            "partial": {k: v for k, v in partial_stats.items() if k != "files"},
            "full": {k: v for k, v in full_stats.items() if k != "files"},
            "partial_files": partial_stats["files"],
            "full_files": full_stats["files"],
        },
        "overlays_saved": {"fn": fn_saved, "fp": fp_saved, "tp_sample": tp_saved},
    }
    (args.out_dir / "test_metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "partial_vs_full"}, indent=2, ensure_ascii=False))
    print("Partial vs Full:", json.dumps({
        "method": summary["partial_vs_full"]["method"],
        "partial": summary["partial_vs_full"]["partial"],
        "full": summary["partial_vs_full"]["full"],
    }, indent=2))


if __name__ == "__main__":
    main()
