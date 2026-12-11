"""Train from-scratch SignCNN on Windows CUDA GPU, select best checkpoint by val AP50 and threshold from val PR curve."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from ml.signs.dataset import SignCocoDataset, collate_sign_batch
from ml.signs.decode import decode_predictions
from ml.signs.loss import SignDetectionLoss
from ml.signs.metrics import compute_coco_ap, evaluate_at_threshold, select_best_threshold_from_pr
from ml.signs.model import SignCNN
from ml.signs.preprocess import boxes_input_to_orig


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def draw_training_curves(history: list[dict], out_path: Path) -> None:
    """Render clean training/val loss & val AP50 curve PNG using OpenCV."""
    W, H = 1200, 480
    canvas = np.full((H, W, 3), 255, dtype=np.uint8)
    if not history:
        cv2.imwrite(str(out_path), canvas)
        return

    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]
    val_ap50 = [h["val_ap50"] for h in history]
    max_ep = max(epochs[-1], 2)

    # Left panel: Train & Val Loss
    lx0, ly0, lw, lh = 70, 50, 490, 370
    cv2.rectangle(canvas, (lx0, ly0), (lx0 + lw, ly0 + lh), (210, 210, 210), 1)
    cv2.putText(canvas, "Loss (Train vs Val)", (lx0, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2, cv2.LINE_AA)

    max_loss = max(max(train_loss), max(val_loss), 1e-3) * 1.08
    for g in range(5):
        gy = ly0 + int(lh * g / 4)
        cv2.line(canvas, (lx0, gy), (lx0 + lw, gy), (238, 238, 238), 1)
        val_lbl = max_loss * (1.0 - g / 4)
        cv2.putText(canvas, f"{val_lbl:.2f}", (10, gy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (80, 80, 80), 1, cv2.LINE_AA)

    def plot_series(vals: list[float], x0: int, y0: int, w: int, h: int, vmax: float, color: tuple[int, int, int]) -> None:
        pts = []
        for ep, v in zip(epochs, vals):
            px = x0 + int((ep - 1) / max(max_ep - 1, 1) * w)
            py = y0 + h - int(min(v / max(vmax, 1e-6), 1.0) * h)
            pts.append((px, py))
        for i in range(1, len(pts)):
            cv2.line(canvas, pts[i - 1], pts[i], color, 2, cv2.LINE_AA)

    plot_series(train_loss, lx0, ly0, lw, lh, max_loss, (200, 90, 30))   # blue-ish BGR
    plot_series(val_loss, lx0, ly0, lw, lh, max_loss, (30, 60, 220))     # red BGR
    cv2.putText(canvas, "Train Loss", (lx0 + lw - 130, ly0 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 90, 30), 2)
    cv2.putText(canvas, "Val Loss", (lx0 + lw - 130, ly0 + 44), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (30, 60, 220), 2)

    # Right panel: Val AP50
    rx0, ry0, rw, rh = 650, 50, 490, 370
    cv2.rectangle(canvas, (rx0, ry0), (rx0 + rw, ry0 + rh), (210, 210, 210), 1)
    cv2.putText(canvas, "Validation AP50 (0.0 - 1.0)", (rx0, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2, cv2.LINE_AA)
    for g in range(5):
        gy = ry0 + int(rh * g / 4)
        cv2.line(canvas, (rx0, gy), (rx0 + rw, gy), (238, 238, 238), 1)
        cv2.putText(canvas, f"{1.0 - g/4:.2f}", (rx0 - 45, gy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (80, 80, 80), 1, cv2.LINE_AA)

    plot_series(val_ap50, rx0, ry0, rw, rh, 1.0, (30, 160, 40))
    best_idx = int(np.argmax(val_ap50))
    best_ep = epochs[best_idx]
    best_ap = val_ap50[best_idx]
    bx = rx0 + int((best_ep - 1) / max(max_ep - 1, 1) * rw)
    by = ry0 + rh - int(min(best_ap, 1.0) * rh)
    cv2.circle(canvas, (bx, by), 5, (0, 0, 220), -1)
    cv2.putText(canvas, f"Best ep {best_ep}: {best_ap:.4f}", (rx0 + 10, ry0 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 120, 0), 2)

    cv2.putText(canvas, f"Epoch (1..{max_ep})", (lx0 + lw // 2 - 40, H - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (60, 60, 60), 1)
    cv2.putText(canvas, f"Epoch (1..{max_ep})", (rx0 + rw // 2 - 40, H - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (60, 60, 60), 1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)


@torch.inference_mode()
def run_inference_on_loader(
    model: SignCNN,
    loader: DataLoader,
    criterion: SignDetectionLoss | None,
    device: torch.device,
    input_w: int,
    input_h: int,
    conf_thresh: float = 0.01,
    nms_iou: float = 0.45,
) -> tuple[float, list[dict], list[dict]]:
    model.eval()
    total_loss = 0.0
    num_batches = 0
    predictions: list[dict] = []
    ground_truths: list[dict] = []

    for imgs, targets in loader:
        imgs = imgs.to(device, non_blocking=True)
        outputs = model(imgs)
        if criterion is not None:
            ld = criterion(outputs, targets)
            total_loss += float(ld["loss"].item())
            num_batches += 1

        decoded = decode_predictions(
            outputs,
            stride=model.stride,
            input_w=input_w,
            input_h=input_h,
            conf_thresh=conf_thresh,
            nms_iou=nms_iou,
            max_det=50,
        )

        for dec, tgt in zip(decoded, targets):
            meta = tgt["meta"]
            p_boxes_in = dec["boxes"].detach().cpu().numpy()
            p_boxes_orig = boxes_input_to_orig(p_boxes_in, meta)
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

    mean_loss = total_loss / max(num_batches, 1)
    return mean_loss, predictions, ground_truths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("experiments/sign_stop_v1"))
    parser.add_argument("--ckpt-out", type=Path, default=Path("checkpoints/sign_stop_v1_384x216_best.pt"))
    parser.add_argument("--input-w", type=int, default=384)
    parser.add_argument("--input-h", type=int, default=216)
    parser.add_argument("--base-channels", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--nms-iou", type=float, default=0.45)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for training on Windows PC. Refusing silent CPU fallback.")

    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    set_seed(args.seed)
    torch.backends.cudnn.benchmark = True

    class_names = ("stop",)
    train_ds = SignCocoDataset(
        args.data_root / "train",
        input_w=args.input_w,
        input_h=args.input_h,
        class_names=class_names,
        augment=True,
        cache_in_ram=True,
        seed=args.seed,
    )
    val_ds = SignCocoDataset(
        args.data_root / "val",
        input_w=args.input_w,
        input_h=args.input_h,
        class_names=class_names,
        augment=False,
        cache_in_ram=True,
        seed=args.seed,
    )

    batch_size = args.batch_size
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

    # Verify model & sample tensor devices explicitly
    param_device = str(next(model.parameters()).device)
    sample_x = torch.zeros((1, 3, args.input_h, args.input_w), device=device)
    tensor_device = str(sample_x.device)
    print(f"[ENV] torch={torch.__version__} | gpu={gpu_name} | param_device={param_device} | tensor_device={tensor_device}")
    print(f"[MODEL] SignCNN(num_classes={len(class_names)}, base_channels={args.base_channels}, stride={model.stride}) | params={model.count_parameters():,}")
    print(f"[DATA] train={len(train_ds)} | val={len(val_ds)} | input={args.input_w}x{args.input_h} | batch={batch_size}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.ckpt_out.parent.mkdir(parents=True, exist_ok=True)

    history: list[dict] = []
    best_val_ap50 = -1.0
    best_val_ap50_95 = -1.0
    best_epoch = 0
    best_state: dict | None = None
    epochs_no_improve = 0
    t_start = time.time()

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

        improved = (val_ap50 > best_val_ap50 + 1e-5) or (
            abs(val_ap50 - best_val_ap50) <= 1e-5 and val_ap50_95 > best_val_ap50_95 + 1e-5
        )
        mark = ""
        if improved:
            best_val_ap50 = val_ap50
            best_val_ap50_95 = val_ap50_95
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
            mark = " *BEST*"
        else:
            epochs_no_improve += 1

        if epoch == 1 or epoch % 5 == 0 or improved or epochs_no_improve >= args.patience:
            print(
                f"Epoch {epoch:02d}/{args.epochs} | tr_loss={tr_loss:.4f} (obj={tr_obj:.3f} box={tr_box:.3f}) "
                f"| val_loss={val_loss:.4f} | val_AP50={val_ap50:.4f} | val_AP50:95={val_ap50_95:.4f} | {ep_sec:.1f}s{mark}"
            )

        if epochs_no_improve >= args.patience and epoch >= 20:
            print(f"[EARLY STOP] No val AP50 improvement for {args.patience} epochs (best_epoch={best_epoch}).")
            break

    total_sec = time.time() - t_start
    assert best_state is not None, "Training produced no valid checkpoint!"

    # Load best weights & determine confidence threshold strictly on VALIDATION PR curve
    model.load_state_dict(best_state)
    _, val_preds, val_gts = run_inference_on_loader(
        model, val_loader, None, device, args.input_w, args.input_h, conf_thresh=0.01, nms_iou=args.nms_iou
    )
    val_coco = compute_coco_ap(val_preds, val_gts, class_id=0)
    pr_choice = select_best_threshold_from_pr(val_coco["pr50"])
    conf_thresh = pr_choice["threshold"]
    val_at_thr = evaluate_at_threshold(val_preds, val_gts, conf_thresh=conf_thresh, iou_thresh=0.50, class_id=0)

    print(
        f"[VAL THRESHOLD] best_epoch={best_epoch} | val_AP50={val_coco['AP50']:.4f} | val_AP50:95={val_coco['AP50_95']:.4f} "
        f"| chosen_conf_thresh={conf_thresh:.4f} | val P={val_at_thr['precision']:.4f} R={val_at_thr['recall']:.4f} F1={val_at_thr['f1']:.4f} "
        f"| pos_hit={val_at_thr['pos_frames_detected']}/{val_at_thr['pos_frames_total']} neg_fp={val_at_thr['neg_frames_false_alarm']}/{val_at_thr['neg_frames_total']}"
    )

    checkpoint = {
        "model_state_dict": best_state,
        "arch": "SignCNN",
        "num_classes": len(class_names),
        "class_names": list(class_names),
        "base_channels": args.base_channels,
        "stride": model.stride,
        "input_w": args.input_w,
        "input_h": args.input_h,
        "preprocess": {
            "type": "letterbox",
            "pad_value": 114,
            "crop_top_frac": 0.0,
            "color": "RGB",
            "scale_0_1": True,
        },
        "conf_thresh": float(conf_thresh),
        "nms_iou": float(args.nms_iou),
        "best_epoch": int(best_epoch),
        "best_val_ap50": float(val_coco["AP50"]),
        "best_val_ap50_95": float(val_coco["AP50_95"]),
        "val_metrics_at_thresh": {k: v for k, v in val_at_thr.items() if k != "per_image"},
        "train_config": {
            "data_root": str(args.data_root),
            "batch_size": batch_size,
            "epochs_max": args.epochs,
            "epochs_ran": len(history),
            "patience": args.patience,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "seed": args.seed,
            "gpu_name": gpu_name,
            "param_device": param_device,
            "tensor_device": tensor_device,
            "torch_version": torch.__version__,
            "params": model.count_parameters(),
            "train_seconds": round(total_sec, 2),
        },
    }
    torch.save(checkpoint, args.ckpt_out)
    print(f"[SAVED] Checkpoint -> {args.ckpt_out}")

    (args.out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (args.out_dir / "train_config.json").write_text(
        json.dumps(
            {k: v for k, v in checkpoint.items() if k != "model_state_dict"},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (args.out_dir / "val_pr50.json").write_text(json.dumps(val_coco["pr50"], indent=2), encoding="utf-8")
    draw_training_curves(history, args.out_dir / "training_curves.png")


if __name__ == "__main__":
    main()
