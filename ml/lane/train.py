"""Train and evaluate the from-scratch LaneCNN baseline model."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ml.lane.dataset import LaneTargetDataset
from ml.lane.model import LaneCNN


def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def norm_to_orig_px(
    x_norm: float,
    y_norm: float,
    orig_w: int,
    orig_h: int,
    crop_top_frac: float,
) -> Tuple[float, float]:
    """Convert normalized model coordinates back to original image pixel space."""
    crop_top_px = int(round(orig_h * crop_top_frac))
    x_px = float(np.clip(x_norm, 0.0, 1.0)) * orig_w
    y_px = float(np.clip(y_norm, 0.0, 1.0)) * (orig_h - crop_top_px) + crop_top_px
    return x_px, y_px


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    coord_criterion: nn.Module,
    validity_criterion: nn.Module | None,
    validity_loss_weight: float,
    predict_validity: bool,
    device: torch.device,
    crop_top_frac: float,
    optimizer: torch.optim.Optimizer | None = None,
) -> Tuple[float, Dict[str, float], List[dict]]:
    """Run one train or eval epoch and return average loss, pixel/validity metrics, and predictions."""
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    total_samples = 0
    x_errs: List[float] = []
    y_errs: List[float] = []
    euclids: List[float] = []
    val_tp = val_tn = val_fp = val_fn = 0
    predictions: List[dict] = []

    with torch.set_grad_enabled(is_train):
        for images, targets, meta in loader:
            images = images.to(device)
            targets = targets.to(device)
            coord_targets = targets[:, :2]
            valid_mask = targets[:, 2] > 0.5

            preds = model(images)
            if bool(valid_mask.any()):
                per_sample_coord = coord_criterion(preds[valid_mask, :2], coord_targets[valid_mask]).mean(dim=1)
                coord_loss = per_sample_coord.mean()
            else:
                coord_loss = preds.sum() * 0.0

            if predict_validity and validity_criterion is not None:
                val_loss = validity_criterion(preds[:, 2], targets[:, 2])
                loss = coord_loss + validity_loss_weight * val_loss
            else:
                loss = coord_loss

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            batch_size = images.size(0)
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size

            preds_np = preds.detach().cpu().numpy()
            valid_np = valid_mask.detach().cpu().numpy()
            for i in range(batch_size):
                orig_w = int(meta["orig_w"][i])
                orig_h = int(meta["orig_h"][i])
                gt_x = float(meta["orig_x"][i])
                gt_y = float(meta["orig_y"][i])
                is_ok = bool(valid_np[i])
                pr_x, pr_y = norm_to_orig_px(
                    float(preds_np[i, 0]),
                    float(preds_np[i, 1]),
                    orig_w,
                    orig_h,
                    crop_top_frac,
                )

                val_score = None
                if predict_validity:
                    val_score = float(1.0 / (1.0 + np.exp(-float(preds_np[i, 2]))))
                    pred_valid = val_score >= 0.5
                    if is_ok and pred_valid:
                        val_tp += 1
                    elif is_ok and not pred_valid:
                        val_fn += 1
                    elif not is_ok and pred_valid:
                        val_fp += 1
                    else:
                        val_tn += 1

                dist = None
                if is_ok:
                    dx = abs(pr_x - gt_x)
                    dy = abs(pr_y - gt_y)
                    dist = float(np.hypot(dx, dy))
                    x_errs.append(dx)
                    y_errs.append(dy)
                    euclids.append(dist)

                predictions.append(
                    {
                        "image_path": meta["image_path"][i],
                        "session_id": meta["session_id"][i],
                        "status": meta["status"][i],
                        "gt_x": round(gt_x, 1) if is_ok else None,
                        "gt_y": round(gt_y, 1) if is_ok else None,
                        "pred_x": round(pr_x, 1),
                        "pred_y": round(pr_y, 1),
                        "euclid_px": round(dist, 2) if dist is not None else None,
                        "validity_score": round(val_score, 4) if val_score is not None else None,
                    }
                )

    avg_loss = total_loss / max(1, total_samples)
    if euclids:
        arr_e = np.array(euclids, dtype=np.float32)
        metrics: Dict[str, float] = {
            "x_mae_px": round(float(np.mean(x_errs)), 2),
            "y_mae_px": round(float(np.mean(y_errs)), 2),
            "euclid_mean_px": round(float(np.mean(arr_e)), 2),
            "euclid_median_px": round(float(np.median(arr_e)), 2),
            "euclid_p90_px": round(float(np.percentile(arr_e, 90)), 2),
            "euclid_rmse_px": round(float(np.sqrt(np.mean(arr_e**2))), 2),
        }
    else:
        metrics = {
            "x_mae_px": 0.0,
            "y_mae_px": 0.0,
            "euclid_mean_px": 0.0,
            "euclid_median_px": 0.0,
            "euclid_p90_px": 0.0,
            "euclid_rmse_px": 0.0,
        }

    if predict_validity:
        total_v = val_tp + val_tn + val_fp + val_fn
        metrics["validity_acc"] = round((val_tp + val_tn) / max(1, total_v), 4)
        metrics["validity_tpr"] = round(val_tp / max(1, val_tp + val_fn), 4)
        metrics["validity_tnr"] = round(val_tn / max(1, val_tn + val_fp), 4)

    return avg_loss, metrics, predictions


def save_loss_curve(history: List[dict], out_path: Path) -> None:
    """Render a clean train/val loss curve PNG using OpenCV (no matplotlib needed)."""
    w, h = 900, 520
    pad_l, pad_r, pad_t, pad_b = 75, 30, 50, 60
    canvas = np.full((h, w, 3), 255, dtype=np.uint8)

    train_losses = [ep["train_loss"] for ep in history]
    val_losses = [ep["val_loss"] for ep in history]
    max_loss = max(max(train_losses), max(val_losses), 1e-6)
    min_loss = 0.0

    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b
    cv2.rectangle(canvas, (pad_l, pad_t), (pad_l + plot_w, pad_t + plot_h), (180, 180, 180), 1)

    for k in range(5):
        frac = k / 4.0
        yy = int(pad_t + plot_h * (1.0 - frac))
        val = min_loss + (max_loss - min_loss) * frac
        cv2.line(canvas, (pad_l, yy), (pad_l + plot_w, yy), (235, 235, 235), 1)
        cv2.putText(canvas, f"{val:.4f}", (8, yy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 60, 60), 1)

    def to_pts(vals: List[float]) -> np.ndarray:
        n = max(1, len(vals) - 1)
        pts = []
        for idx, v in enumerate(vals):
            px = int(pad_l + (idx / n) * plot_w)
            py = int(pad_t + plot_h * (1.0 - (v - min_loss) / (max_loss - min_loss)))
            pts.append((px, py))
        return np.array(pts, dtype=np.int32)

    if len(history) >= 2:
        cv2.polylines(canvas, [to_pts(train_losses)], False, (200, 90, 20), 2)  # Blue-ish
        cv2.polylines(canvas, [to_pts(val_losses)], False, (20, 40, 220), 2)    # Red-ish

    cv2.putText(canvas, "LaneCNN Train vs Val Loss (SmoothL1)", (pad_l, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2)
    cv2.putText(canvas, "Train Loss", (w - 200, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 90, 20), 2)
    cv2.putText(canvas, "Val Loss", (w - 100, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 40, 220), 2)
    cv2.putText(canvas, f"Epoch (1..{len(history)})", (pad_l + plot_w // 2 - 50, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (50, 50, 50), 1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)


def save_test_overlays(predictions: List[dict], out_dir: Path, max_images: int = 16) -> None:
    """Save visual overlays (green = ground truth, red = prediction) on test frames."""
    out_dir.mkdir(parents=True, exist_ok=True)
    step = max(1, len(predictions) // max_images)
    selected = predictions[::step][:max_images]

    for idx, p in enumerate(selected):
        img = cv2.imread(p["image_path"])
        if img is None:
            continue
        px, py = int(round(p["pred_x"])), int(round(p["pred_y"]))
        if p.get("status", "ok") == "ok" and p.get("gt_x") is not None:
            gx, gy = int(round(p["gt_x"])), int(round(p["gt_y"]))
            cv2.line(img, (gx, gy), (px, py), (0, 255, 255), 2)
            cv2.circle(img, (gx, gy), 11, (0, 255, 0), 3)
            cv2.circle(img, (px, py), 11, (0, 0, 255), 3)
            label = f"GT(green) vs Pred(red) | Err: {p['euclid_px']:.1f} px | {p['session_id']}"
        else:
            cv2.circle(img, (px, py), 11, (160, 160, 160), 2)
            val_txt = f"{p['validity_score']:.2f}" if p.get("validity_score") is not None else "N/A"
            label = f"GT: NO_TARGET | ValScore: {val_txt} | {p['session_id']}"
        cv2.rectangle(img, (0, 0), (img.shape[1], 38), (20, 20, 20), -1)
        cv2.putText(img, label, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        cv2.imwrite(str(out_dir / f"test_{idx:02d}_{Path(p['image_path']).name}"), img)


def main() -> None:
    parser = argparse.ArgumentParser(description="Sifirdan LaneCNN egitimi ve testi.")
    parser.add_argument("--splits-dir", type=Path, default=Path("data/lane/splits"))
    parser.add_argument("--exp-dir", type=Path, default=Path("experiments/lane_baseline"))
    parser.add_argument("--ckpt-path", type=Path, default=Path("checkpoints/lane_baseline_best.pt"))
    parser.add_argument("--img-width", type=int, default=160)
    parser.add_argument("--img-height", type=int, default=90)
    parser.add_argument("--crop-top-frac", type=float, default=0.15)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--predict-validity", action="store_true", help="3. cikis olarak hedef gecerlilik skoru egit.")
    parser.add_argument("--validity-loss-weight", type=float, default=0.25, help="BCEWithLogitsLoss agirligi.")
    parser.add_argument("--aug-profile", choices=["none", "basic", "heavy"], default="basic", help="Egitim veri artirma profili.")
    parser.add_argument("--init-ckpt", type=Path, default=None, help="Opsiyonel baslangic checkpoint yolu (fine-tuning/devam egitimi).")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_label = f"{device} ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else str(device)
    print(f"Kullanilan cihaz: {device_label}")
    if device.type != "cuda":
        print("[UYARI] CUDA bulunamadi; egitim CPU uzerinde calisacak.")

    train_ds = LaneTargetDataset(
        args.splits_dir / "train.csv", args.img_width, args.img_height, args.crop_top_frac, augment=True, aug_profile=args.aug_profile
    )
    val_ds = LaneTargetDataset(
        args.splits_dir / "val.csv", args.img_width, args.img_height, args.crop_top_frac, augment=False, aug_profile="none"
    )
    test_ds = LaneTargetDataset(
        args.splits_dir / "test.csv", args.img_width, args.img_height, args.crop_top_frac, augment=False, aug_profile="none"
    )

    pin_mem = device.type == "cuda"
    current_batch_size = args.batch_size
    train_loader = DataLoader(train_ds, batch_size=current_batch_size, shuffle=True, pin_memory=pin_mem)
    val_loader = DataLoader(val_ds, batch_size=current_batch_size, shuffle=False, pin_memory=pin_mem)
    test_loader = DataLoader(test_ds, batch_size=current_batch_size, shuffle=False, pin_memory=pin_mem)

    model = LaneCNN(dropout=0.2, predict_validity=args.predict_validity).to(device)
    if args.init_ckpt is not None:
        init_ckpt = torch.load(args.init_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(init_ckpt["model_state"])
        print(f"Baslangic agirliklari yuklendi: {args.init_ckpt}")
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"LaneCNN parametre sayisi: {param_count:,} | predict_validity={args.predict_validity} | batch_size={current_batch_size}")

    coord_criterion = nn.SmoothL1Loss(beta=0.05, reduction="none")
    validity_criterion = nn.BCEWithLogitsLoss() if args.predict_validity else None
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=6)

    best_val_loss = float("inf")
    best_epoch = -1
    history: List[dict] = []
    args.ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    args.exp_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        try:
            tr_loss, tr_m, _ = run_epoch(
                model, train_loader, coord_criterion, validity_criterion, args.validity_loss_weight, args.predict_validity, device, args.crop_top_frac, optimizer
            )
            va_loss, va_m, _ = run_epoch(
                model, val_loader, coord_criterion, validity_criterion, args.validity_loss_weight, args.predict_validity, device, args.crop_top_frac, None
            )
        except torch.cuda.OutOfMemoryError:
            if current_batch_size <= 16:
                raise
            torch.cuda.empty_cache()
            current_batch_size = 16
            print(f"[UYARI] GPU bellegi yetmedi, batch_size={current_batch_size} olarak dusuruluyor.")
            train_loader = DataLoader(train_ds, batch_size=current_batch_size, shuffle=True, pin_memory=pin_mem)
            val_loader = DataLoader(val_ds, batch_size=current_batch_size, shuffle=False, pin_memory=pin_mem)
            test_loader = DataLoader(test_ds, batch_size=current_batch_size, shuffle=False, pin_memory=pin_mem)
            tr_loss, tr_m, _ = run_epoch(
                model, train_loader, coord_criterion, validity_criterion, args.validity_loss_weight, args.predict_validity, device, args.crop_top_frac, optimizer
            )
            va_loss, va_m, _ = run_epoch(
                model, val_loader, coord_criterion, validity_criterion, args.validity_loss_weight, args.predict_validity, device, args.crop_top_frac, None
            )
        scheduler.step(va_loss)

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(tr_loss, 6),
                "val_loss": round(va_loss, 6),
                "train_euclid_px": tr_m["euclid_mean_px"],
                "val_euclid_px": va_m["euclid_mean_px"],
            }
        )

        if va_loss < best_val_loss:
            best_val_loss = va_loss
            best_epoch = epoch
            safe_args = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
            torch.save({"model_state": model.state_dict(), "args": safe_args}, args.ckpt_path)

        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(
                f"Epoch {epoch:02d}/{args.epochs} | "
                f"Train Loss: {tr_loss:.5f} ({tr_m['euclid_mean_px']:.1f}px) | "
                f"Val Loss: {va_loss:.5f} ({va_m['euclid_mean_px']:.1f}px)"
            )

    ckpt = torch.load(args.ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    test_loss, test_metrics, test_preds = run_epoch(
        model, test_loader, coord_criterion, validity_criterion, args.validity_loss_weight, args.predict_validity, device, args.crop_top_frac, None
    )

    summary = {
        "device": str(device),
        "param_count": param_count,
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 6),
        "test_loss": round(test_loss, 6),
        "test_metrics": test_metrics,
        "config": {
            "img_width": args.img_width,
            "img_height": args.img_height,
            "crop_top_frac": args.crop_top_frac,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "seed": args.seed,
            "aug_profile": args.aug_profile,
            "init_ckpt": str(args.init_ckpt) if args.init_ckpt is not None else None,
            "loss": "SmoothL1Loss(beta=0.05)",
            "optimizer": "AdamW(weight_decay=1e-4)",
        },
        "samples": {"train": len(train_ds), "val": len(val_ds), "test": len(test_ds)},
    }

    (args.exp_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (args.exp_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (args.exp_dir / "test_predictions.json").write_text(json.dumps(test_preds, indent=2), encoding="utf-8")
    save_loss_curve(history, args.exp_dir / "loss_curve.png")
    save_test_overlays(test_preds, args.exp_dir / "test_overlays")

    print("\n=== TEST SONUCLARI (En iyi epoch:", best_epoch, ") ===")
    print(json.dumps(summary["test_metrics"], indent=2))
    print(f"Ciktilar kaydedildi: {args.exp_dir}")


if __name__ == "__main__":
    main()
