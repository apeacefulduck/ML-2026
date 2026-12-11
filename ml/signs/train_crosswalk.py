"""Train from-scratch SignCNN for crosswalk detection on Windows GTX 1650 CUDA.

- Reads YOLO-format data.yaml (preserving empty label files as valid negatives).
- Uses 512x288 (exact 16:9, stride=8 -> 64x36 grid, no top-crop) to preserve thin top-edge crosswalks.
- Handles CUDA OOM by stepping down batch size automatically.
- Selects best checkpoint and confidence threshold strictly on validation (balancing early-entry recall
  and empty-track false alarms).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from ml.signs.dataset import SignYoloDataset, collate_sign_batch
from ml.signs.decode import decode_predictions
from ml.signs.loss import SignDetectionLoss
from ml.signs.metrics import compute_coco_ap, evaluate_at_threshold, select_best_threshold_from_pr
from ml.signs.model import SignCNN
from ml.signs.preprocess import boxes_input_to_orig
from ml.signs.train import draw_training_curves, run_inference_on_loader, set_seed


def parse_simple_data_yaml(yaml_path: Path) -> dict:
    """Minimal zero-dependency parser for standard YOLO data.yaml."""
    text = yaml_path.read_text(encoding="utf-8")
    cfg: dict = {"names": {}}
    in_names = False
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if in_names:
            if raw_line.startswith(" ") or raw_line.startswith("\t"):
                k, v = line.split(":", 1)
                cfg["names"][int(k.strip())] = v.strip().strip("'\"")
                continue
            else:
                in_names = False
        if ":" in line:
            k, v = line.split(":", 1)
            k = k.strip()
            v = v.strip().strip("'\"")
            if k == "names" and not v:
                in_names = True
            else:
                cfg[k] = v
    if "path" not in cfg or not cfg["path"]:
        cfg["path"] = str(yaml_path.parent)
    return cfg


def classify_crosswalk_stage(box_xyxy: np.ndarray, img_h: int = 720, edge_margin: float = 5.0) -> str:
    """Classify a crosswalk GT box into lifecycle stage: ilk_giris / belirgin / cikis."""
    _, y1, _, y2 = [float(v) for v in box_xyxy]
    if y1 <= edge_margin:
        return "ilk_giris"
    if y2 >= img_h - edge_margin:
        return "cikis"
    return "belirgin"


def stage_breakdown(eval_res: dict, ground_truths: list[dict], img_h: int = 720) -> dict:
    per_img = {r["image_id"]: r for r in eval_res["per_image"]}
    stages = {
        "ilk_giris": {"total": 0, "detected": 0, "missed": 0},
        "belirgin": {"total": 0, "detected": 0, "missed": 0},
        "cikis": {"total": 0, "detected": 0, "missed": 0},
    }
    for gt in ground_truths:
        if gt["boxes"].shape[0] == 0:
            continue
        st = classify_crosswalk_stage(gt["boxes"][0], img_h=img_h)
        rec = per_img[gt["image_id"]]
        stages[st]["total"] += 1
        if rec["tp"] > 0:
            stages[st]["detected"] += 1
        else:
            stages[st]["missed"] += 1
    for st, d in stages.items():
        d["recall"] = round(d["detected"] / max(d["total"], 1), 4)
    return stages


def select_validation_threshold(
    val_preds: list[dict],
    val_gts: list[dict],
    pr50: dict,
) -> tuple[dict, list[dict]]:
    """Select confidence threshold on validation balancing early-entry detection and zero/low empty-track FP."""
    pr_best = select_best_threshold_from_pr(pr50, min_precision=0.95)

    # Build candidate thresholds: dense grid + PR midpoint
    cand_set = {round(0.15 + 0.05 * i, 4) for i in range(16)}
    cand_set.add(round(float(pr_best["threshold"]), 4))
    # Also add midpoints around all predicted scores on val
    all_scores = sorted(
        {float(s) for p in val_preds for s in p["scores"].tolist() if 0.05 <= float(s) <= 0.98}
    )
    for i in range(len(all_scores) - 1):
        mid = round(0.5 * (all_scores[i] + all_scores[i + 1]), 4)
        cand_set.add(mid)
    candidates = sorted(cand_set)

    sweep_rows: list[dict] = []
    for thr in candidates:
        ev = evaluate_at_threshold(val_preds, val_gts, conf_thresh=thr, iou_thresh=0.50, class_id=0)
        st = stage_breakdown(ev, val_gts)
        sweep_rows.append(
            {
                "threshold": thr,
                "precision": round(ev["precision"], 4),
                "recall": round(ev["recall"], 4),
                "f1": round(ev["f1"], 4),
                "tp": ev["tp"],
                "fp": ev["fp"],
                "fn": ev["fn"],
                "neg_fp": ev["neg_frames_false_alarm"],
                "neg_total": ev["neg_frames_total"],
                "entry_detected": st["ilk_giris"]["detected"],
                "entry_total": st["ilk_giris"]["total"],
                "entry_recall": st["ilk_giris"]["recall"],
                "prominent_recall": st["belirgin"]["recall"],
                "exit_recall": st["cikis"]["recall"],
            }
        )

    # Prefer thresholds with 0 false alarms on negative validation frames (and 0 total FP if possible)
    zero_neg_fp = [r for r in sweep_rows if r["neg_fp"] == 0 and r["fp"] == 0]
    pool = zero_neg_fp if zero_neg_fp else [r for r in sweep_rows if r["neg_fp"] == 0]
    if not pool:
        pool = sweep_rows

    # Maximize: (F1, entry_recall, recall)
    best_score_tuple = max((r["f1"], r["entry_recall"], r["recall"]) for r in pool)
    tied = [
        r for r in pool
        if (r["f1"], r["entry_recall"], r["recall"]) == best_score_tuple
    ]
    # Among tied optimal thresholds, pick the midpoint of the tied interval for maximum margin
    if len(tied) > 1:
        mid_thr = round(0.5 * (tied[0]["threshold"] + tied[-1]["threshold"]), 4)
        ev_mid = evaluate_at_threshold(val_preds, val_gts, conf_thresh=mid_thr, iou_thresh=0.50, class_id=0)
        st_mid = stage_breakdown(ev_mid, val_gts)
        chosen = {
            "threshold": mid_thr,
            "precision": round(ev_mid["precision"], 4),
            "recall": round(ev_mid["recall"], 4),
            "f1": round(ev_mid["f1"], 4),
            "tp": ev_mid["tp"],
            "fp": ev_mid["fp"],
            "fn": ev_mid["fn"],
            "neg_fp": ev_mid["neg_frames_false_alarm"],
            "neg_total": ev_mid["neg_frames_total"],
            "entry_detected": st_mid["ilk_giris"]["detected"],
            "entry_total": st_mid["ilk_giris"]["total"],
            "entry_recall": st_mid["ilk_giris"]["recall"],
            "prominent_recall": st_mid["belirgin"]["recall"],
            "exit_recall": st_mid["cikis"]["recall"],
            "tied_range": [tied[0]["threshold"], tied[-1]["threshold"]],
            "pr_curve_suggested": pr_best,
        }
    else:
        chosen = dict(tied[0])
        chosen["tied_range"] = [tied[0]["threshold"], tied[0]["threshold"]]
        chosen["pr_curve_suggested"] = pr_best

    # Compact grid summary (0.15..0.90 step 0.05) for readable report
    grid_summary = [r for r in sweep_rows if any(abs(r["threshold"] - (0.15 + 0.05 * i)) < 1e-4 for i in range(16))]
    return chosen, grid_summary


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def train_with_batch_size(
    args: argparse.Namespace,
    train_ds: SignYoloDataset,
    val_ds: SignYoloDataset,
    class_names: tuple[str, ...],
    batch_size: int,
    device: torch.device,
    log_lines: list[str],
) -> tuple[dict, list[dict], int, float, float, list[dict], list[dict]]:
    def log(msg: str) -> None:
        print(msg, flush=True)
        log_lines.append(msg)

    set_seed(args.seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
        collate_fn=collate_sign_batch,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        collate_fn=collate_sign_batch,
    )

    model = SignCNN(num_classes=len(class_names), base_channels=args.base_channels).to(device)
    criterion = SignDetectionLoss(num_classes=len(class_names), stride=model.stride)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    gpu_name = torch.cuda.get_device_name(0)
    param_device = str(next(model.parameters()).device)
    sample_x = torch.zeros((1, 3, args.input_h, args.input_w), device=device)
    tensor_device = str(sample_x.device)
    log(f"[ENV] torch={torch.__version__} | gpu={gpu_name} | param_device={param_device} | tensor_device={tensor_device}")
    log(f"[MODEL] SignCNN(num_classes={len(class_names)}, base_channels={args.base_channels}, stride={model.stride}) | params={model.count_parameters():,}")
    log(f"[DATA] train={len(train_ds)} | val={len(val_ds)} | input={args.input_w}x{args.input_h} | batch={batch_size} | hflip={args.hflip}")

    history: list[dict] = []
    best_val_ap50 = -1.0
    best_val_ap50_95 = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    best_state: dict | None = None
    epochs_no_improve = 0

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.time()
        model.train()
        tr_loss_sum = 0.0
        tr_obj_sum = 0.0
        tr_box_sum = 0.0
        tr_cls_sum = 0.0
        n_batches = 0

        for imgs, targets in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(imgs)
            ld = criterion(outputs, targets)
            ld["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            tr_loss_sum += float(ld["loss"].item())
            tr_obj_sum += float(ld["loss_obj"].item())
            tr_box_sum += float(ld["loss_box"].item())
            tr_cls_sum += float(ld["loss_cls"].item())
            n_batches += 1

        scheduler.step()
        tr_loss = tr_loss_sum / max(n_batches, 1)
        tr_obj = tr_obj_sum / max(n_batches, 1)
        tr_box = tr_box_sum / max(n_batches, 1)
        tr_cls = tr_cls_sum / max(n_batches, 1)

        val_loss, val_preds, val_gts = run_inference_on_loader(
            model, val_loader, criterion, device, args.input_w, args.input_h, conf_thresh=0.01, nms_iou=args.nms_iou
        )
        val_coco = compute_coco_ap(val_preds, val_gts, class_id=0)
        val_ap50 = val_coco["AP50"]
        val_ap50_95 = val_coco["AP50_95"]
        ep_sec = time.time() - ep_t0

        row = {
            "epoch": epoch,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_loss": round(tr_loss, 5),
            "train_obj": round(tr_obj, 5),
            "train_box": round(tr_box, 5),
            "train_cls": round(tr_cls, 5),
            "val_loss": round(val_loss, 5),
            "val_ap50": round(val_ap50, 5),
            "val_ap50_95": round(val_ap50_95, 5),
            "epoch_sec": round(ep_sec, 2),
        }
        history.append(row)

        improved = (
            (val_ap50 > best_val_ap50 + 1e-5)
            or (abs(val_ap50 - best_val_ap50) <= 1e-5 and val_ap50_95 > best_val_ap50_95 + 1e-5)
            or (
                abs(val_ap50 - best_val_ap50) <= 1e-5
                and abs(val_ap50_95 - best_val_ap50_95) <= 1e-5
                and val_loss < best_val_loss - 1e-5
            )
        )
        mark = ""
        if improved:
            best_val_ap50 = val_ap50
            best_val_ap50_95 = val_ap50_95
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
            mark = " *BEST*"
        else:
            epochs_no_improve += 1

        if epoch == 1 or epoch % 5 == 0 or improved or epochs_no_improve >= args.patience:
            log(
                f"Epoch {epoch:02d}/{args.epochs} | tr_loss={tr_loss:.4f} (obj={tr_obj:.4f} box={tr_box:.4f}) "
                f"| val_loss={val_loss:.4f} | val_AP50={val_ap50:.4f} | val_AP50:95={val_ap50_95:.4f} | {ep_sec:.1f}s{mark}"
            )

        if epochs_no_improve >= args.patience and epoch >= args.min_epochs:
            log(f"[EARLY STOP] No validation AP improvement for {args.patience} epochs (best epoch={best_epoch}).")
            break

    assert best_state is not None
    model.load_state_dict(best_state)
    _, val_preds, val_gts = run_inference_on_loader(
        model, val_loader, None, device, args.input_w, args.input_h, conf_thresh=0.01, nms_iou=args.nms_iou
    )
    return best_state, history, best_epoch, best_val_ap50, best_val_ap50_95, val_preds, val_gts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-yaml", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("experiments/sign_crosswalk_v1"))
    parser.add_argument("--ckpt-out", type=Path, default=Path("checkpoints/sign_crosswalk_v1_512x288_best.pt"))
    parser.add_argument("--input-w", type=int, default=512)
    parser.add_argument("--input-h", type=int, default=288)
    parser.add_argument("--base-channels", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--min-epochs", type=int, default=35)
    parser.add_argument("--patience", type=int, default=18)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--nms-iou", type=float, default=0.45)
    parser.add_argument("--hflip", action="store_true", default=True)
    parser.add_argument("--no-hflip", dest="hflip", action="store_false")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for training on Windows PC. Refusing silent CPU fallback.")

    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    torch.backends.cudnn.benchmark = True

    data_cfg = parse_simple_data_yaml(args.data_yaml)
    data_root = Path(data_cfg["path"])
    names_map = data_cfg["names"]
    class_names = tuple(names_map[k] for k in sorted(names_map.keys()))

    train_ds = SignYoloDataset(
        data_root=data_root,
        split_rel=data_cfg["train"],
        input_w=args.input_w,
        input_h=args.input_h,
        class_names=class_names,
        augment=True,
        allow_hflip=args.hflip,
        cache_in_ram=True,
        seed=args.seed,
    )
    val_ds = SignYoloDataset(
        data_root=data_root,
        split_rel=data_cfg["val"],
        input_w=args.input_w,
        input_h=args.input_h,
        class_names=class_names,
        augment=False,
        allow_hflip=False,
        cache_in_ram=True,
        seed=args.seed,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.ckpt_out.parent.mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    t_start = time.time()
    batch_size = int(args.batch_size)
    while True:
        try:
            best_state, history, best_epoch, best_val_ap50, best_val_ap50_95, val_preds, val_gts = train_with_batch_size(
                args, train_ds, val_ds, class_names, batch_size, device, log_lines
            )
            break
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if batch_size <= 2:
                raise
            next_bs = max(2, batch_size // 2)
            msg = f"[OOM] CUDA out of memory at batch_size={batch_size}; retrying with batch_size={next_bs}"
            print(msg, flush=True)
            log_lines.append(msg)
            batch_size = next_bs

    val_coco = compute_coco_ap(val_preds, val_gts, class_id=0)
    chosen_thr, grid_summary = select_validation_threshold(val_preds, val_gts, val_coco["pr50"])

    ckpt_payload = {
        "model_state_dict": best_state,
        "arch": "SignCNN",
        "num_classes": len(class_names),
        "base_channels": args.base_channels,
        "stride": 8,
        "input_w": args.input_w,
        "input_h": args.input_h,
        "class_names": list(class_names),
        "preprocess": {
            "crop_top_frac": 0.0,
            "letterbox": True,
            "color_space": "RGB",
            "scale_0_1": True,
        },
        "conf_thresh": chosen_thr["threshold"],
        "nms_iou": args.nms_iou,
        "best_epoch": best_epoch,
        "val_ap50": round(val_coco["AP50"], 5),
        "val_ap75": round(val_coco["AP75"], 5),
        "val_ap50_95": round(val_coco["AP50_95"], 5),
        "val_threshold_info": chosen_thr,
        "train_gpu": gpu_name,
        "train_batch_size": batch_size,
        "seed": args.seed,
    }
    torch.save(ckpt_payload, args.ckpt_out)
    ckpt_sha256 = sha256_file(args.ckpt_out)

    total_sec = time.time() - t_start
    summary_msg = (
        f"[DONE] total={total_sec:.1f}s | best_epoch={best_epoch} | "
        f"val_AP50={val_coco['AP50']:.4f} | val_AP50:95={val_coco['AP50_95']:.4f} | "
        f"chosen_thr={chosen_thr['threshold']:.4f} (val P={chosen_thr['precision']:.4f}, "
        f"R={chosen_thr['recall']:.4f}, F1={chosen_thr['f1']:.4f}, "
        f"neg_fp={chosen_thr['neg_fp']}/{chosen_thr['neg_total']}, "
        f"entry={chosen_thr['entry_detected']}/{chosen_thr['entry_total']})"
    )
    print(summary_msg, flush=True)
    log_lines.append(summary_msg)
    log_lines.append(f"[CKPT] path={args.ckpt_out} | sha256={ckpt_sha256}")

    (args.out_dir / "train.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    (args.out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (args.out_dir / "val_threshold_sweep.json").write_text(
        json.dumps({"chosen": chosen_thr, "grid": grid_summary}, indent=2), encoding="utf-8"
    )
    (args.out_dir / "train_config.json").write_text(
        json.dumps(
            {
                "data_yaml": str(args.data_yaml),
                "data_root": str(data_root),
                "class_names": list(class_names),
                "input_w": args.input_w,
                "input_h": args.input_h,
                "base_channels": args.base_channels,
                "batch_size_used": batch_size,
                "epochs": args.epochs,
                "patience": args.patience,
                "lr": args.lr,
                "weight_decay": args.weight_decay,
                "nms_iou": args.nms_iou,
                "hflip": args.hflip,
                "seed": args.seed,
                "gpu_name": gpu_name,
                "torch_version": torch.__version__,
                "best_epoch": best_epoch,
                "val_ap50": round(val_coco["AP50"], 5),
                "val_ap75": round(val_coco["AP75"], 5),
                "val_ap50_95": round(val_coco["AP50_95"], 5),
                "val_threshold_info": chosen_thr,
                "ckpt_out": str(args.ckpt_out),
                "ckpt_sha256": ckpt_sha256,
                "total_train_sec": round(total_sec, 1),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    draw_training_curves(history, args.out_dir / "training_curves.png")


if __name__ == "__main__":
    main()
