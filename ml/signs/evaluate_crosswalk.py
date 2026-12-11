"""Independent test evaluation for crosswalk SignCNN with stage-wise breakdown and error reporting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from ml.signs.dataset import SignYoloDataset, collate_sign_batch
from ml.signs.decode import decode_predictions
from ml.signs.evaluate import draw_pr_curve
from ml.signs.metrics import compute_coco_ap, evaluate_at_threshold, iou_matrix_np
from ml.signs.model import SignCNN
from ml.signs.preprocess import boxes_input_to_orig
from ml.signs.train_crosswalk import classify_crosswalk_stage, parse_simple_data_yaml


def draw_crosswalk_overlay(
    img_bgr: np.ndarray,
    gt_boxes: np.ndarray,
    pred_boxes: np.ndarray,
    pred_scores: np.ndarray,
    title: str,
) -> np.ndarray:
    vis = img_bgr.copy()
    for b in gt_boxes:
        x1, y1, x2, y2 = [int(round(v)) for v in b]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 220, 0), 3)
        cv2.putText(vis, "GT", (x1, max(22, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 0), 2, cv2.LINE_AA)
    for b, sc in zip(pred_boxes, pred_scores):
        x1, y1, x2, y2 = [int(round(v)) for v in b]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 200, 255), 2)
        cv2.putText(
            vis,
            f"CROSSWALK {sc:.2f}",
            (x1, min(vis.shape[0] - 8, y2 + 22)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 200, 255),
            2,
            cv2.LINE_AA,
        )
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 32), (0, 0, 0), -1)
    cv2.putText(vis, title, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    return vis


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-yaml", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("experiments/sign_crosswalk_v1"))
    parser.add_argument("--conf-thresh", type=float, default=None, help="Optional override; default uses val-locked ckpt threshold")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required.")
    device = torch.device("cuda:0")

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    input_w = int(ckpt["input_w"])
    input_h = int(ckpt["input_h"])
    conf_thresh = float(args.conf_thresh if args.conf_thresh is not None else ckpt["conf_thresh"])
    nms_iou = float(ckpt["nms_iou"])
    class_names = tuple(ckpt["class_names"])

    model = SignCNN(num_classes=int(ckpt["num_classes"]), base_channels=int(ckpt["base_channels"])).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    data_cfg = parse_simple_data_yaml(args.data_yaml)
    data_root = Path(data_cfg["path"])
    test_ds = SignYoloDataset(
        data_root=data_root,
        split_rel=data_cfg["test"],
        input_w=input_w,
        input_h=input_h,
        class_names=class_names,
        augment=False,
        allow_hflip=False,
        cache_in_ram=False,
    )
    test_loader = DataLoader(test_ds, batch_size=8, shuffle=False, num_workers=0, collate_fn=collate_sign_batch)

    predictions: list[dict] = []
    ground_truths: list[dict] = []
    img_path_by_id = {s["image_id"]: s["img_path"] for s in test_ds.samples}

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

    per_img_by_id = {r["image_id"]: r for r in eval_res["per_image"]}
    gt_by_id = {g["image_id"]: g for g in ground_truths}
    pred_by_id = {p["image_id"]: p for p in predictions}

    stage_stats = {
        "ilk_giris": {"total": 0, "detected": 0, "missed": 0, "missed_files": []},
        "belirgin": {"total": 0, "detected": 0, "missed": 0, "missed_files": []},
        "cikis": {"total": 0, "detected": 0, "missed": 0, "missed_files": []},
    }
    fn_errors: list[dict] = []
    fp_errors: list[dict] = []

    for gt in ground_truths:
        img_id = gt["image_id"]
        fname = gt["file_name"]
        rec = per_img_by_id[img_id]
        pr = pred_by_id[img_id]

        keep = pr["scores"] >= conf_thresh
        above_boxes = pr["boxes"][keep]
        above_scores = pr["scores"][keep]

        # Top raw prediction (even below threshold) for diagnostic insight
        top_raw = None
        if pr["scores"].size > 0:
            best_i = int(np.argmax(pr["scores"]))
            top_raw = {
                "box_xyxy": [round(float(v), 1) for v in pr["boxes"][best_i]],
                "score": round(float(pr["scores"][best_i]), 4),
            }

        if gt["boxes"].shape[0] > 0:
            box = gt["boxes"][0]
            st = classify_crosswalk_stage(box, img_h=720)
            stage_stats[st]["total"] += 1
            if rec["tp"] > 0:
                stage_stats[st]["detected"] += 1
            else:
                stage_stats[st]["missed"] += 1
                best_iou = 0.0
                if pr["boxes"].shape[0] > 0:
                    best_iou = float(np.max(iou_matrix_np(pr["boxes"], gt["boxes"])))
                err = {
                    "file_name": fname,
                    "stage": st,
                    "gt_box_xyxy": [round(float(v), 1) for v in box],
                    "preds_above_thresh": [
                        {"box_xyxy": [round(float(v), 1) for v in b], "score": round(float(s), 4)}
                        for b, s in zip(above_boxes, above_scores)
                    ],
                    "top_raw_pred": top_raw,
                    "max_raw_iou": round(best_iou, 4),
                }
                stage_stats[st]["missed_files"].append(err)
                fn_errors.append(err)

        if rec["fp"] > 0:
            fp_errors.append(
                {
                    "file_name": fname,
                    "is_positive_frame": gt["boxes"].shape[0] > 0,
                    "gt_boxes_xyxy": [[round(float(v), 1) for v in b] for b in gt["boxes"]],
                    "preds_above_thresh": [
                        {"box_xyxy": [round(float(v), 1) for v in b], "score": round(float(s), 4)}
                        for b, s in zip(above_boxes, above_scores)
                    ],
                }
            )

    for st, d in stage_stats.items():
        d["recall"] = round(d["detected"] / max(d["total"], 1), 4)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    overlays_dir = args.out_dir / "test_overlays"
    overlays_dir.mkdir(parents=True, exist_ok=True)
    tp_saved = 0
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
        elif rec["fp"] > 0:
            kind = "FP_false_alarm"
        elif rec["tp"] > 0 and tp_saved < 8:
            kind = "TP_detected"
            tp_saved += 1

        if kind is not None:
            im = cv2.imread(str(img_path_by_id[img_id]))
            title = f"{kind} | {rec['file_name']} | TP={rec['tp']} FP={rec['fp']} FN={rec['fn']} | thr={conf_thresh:.3f}"
            vis = draw_crosswalk_overlay(im, gt["boxes"], p_boxes, p_scores, title)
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

    raw_preds_out = [
        {
            "image_id": pr["image_id"],
            "file_name": pr["file_name"],
            "boxes": pr["boxes"].tolist(),
            "scores": pr["scores"].tolist(),
            "labels": pr["labels"].tolist(),
        }
        for pr in predictions
    ]
    (args.out_dir / "test_raw_predictions.json").write_text(json.dumps(raw_preds_out, indent=2), encoding="utf-8")

    summary = {
        "ckpt": str(args.ckpt),
        "best_epoch": int(ckpt["best_epoch"]),
        "input_size": [input_w, input_h],
        "conf_thresh_from_val": conf_thresh,
        "nms_iou": nms_iou,
        "mAP50": round(coco_res["AP50"], 4),
        "AP75": round(coco_res["AP75"], 4),
        "mAP50_95": round(coco_res["AP50_95"], 4),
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
            "neg_frames_false_alarm": eval_res["neg_frames_false_alarm"],
            "neg_frames_total": eval_res["neg_frames_total"],
        },
        "stage_breakdown": stage_stats,
        "fn_errors": fn_errors,
        "fp_errors": fp_errors,
    }
    (args.out_dir / "test_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
