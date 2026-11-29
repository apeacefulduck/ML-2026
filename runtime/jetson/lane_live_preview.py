"""Live camera inference and steering-decision preview for LaneCNN on Jetson.

Runs LaneCNN in real time on the USB camera without sending motor commands,
displaying the predicted (x, y) target point, lateral error, steering decision,
and FPS/latency.
"""

from __future__ import annotations

import argparse
import csv
import pathlib
import time
from datetime import datetime
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import torch

from ml.lane.model import LaneCNN


def preprocess_frame(
    bgr: np.ndarray,
    img_width: int,
    img_height: int,
    crop_top_frac: float,
) -> Tuple[torch.Tensor, int, int, int]:
    """Crop top background, resize to model input, and return CHW float tensor."""
    orig_h, orig_w = bgr.shape[:2]
    crop_top_px = int(round(orig_h * crop_top_frac))
    cropped = bgr[crop_top_px:, :] if crop_top_px > 0 else bgr
    rgb = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (img_width, img_height), interpolation=cv2.INTER_AREA)
    tensor = torch.from_numpy(resized).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    return tensor, orig_w, orig_h, crop_top_px


def decide_steering(x_norm: float, deadband: float = 0.06) -> Tuple[str, float, Tuple[int, int, int]]:
    """Convert normalized x coordinate to a simple steering label and color."""
    error = x_norm - 0.5
    if error < -deadband:
        return "SOL", error, (0, 200, 255)
    if error > deadband:
        return "SAG", error, (0, 165, 255)
    return "DUZ", error, (0, 255, 0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Jetson canli LaneCNN tahmin onizlemesi (motorsuz).")
    parser.add_argument(
        "--ckpt",
        type=Path,
        default=Path("checkpoints/lane_exp3_revised_224x128_best.pt"),
        help="Egitilmis model checkpoint dosyasi (.pt).",
    )
    parser.add_argument("--camera", type=int, default=0, help="Kamera indeksi.")
    parser.add_argument("--deadband", type=float, default=0.06, help="Duz gitme toleransi (0..0.5).")
    parser.add_argument("--no-v4l2", action="store_true", help="Windows veya varsayilan backend ile ac.")
    parser.add_argument("--cpu", action="store_true", help="CUDA yerine CPU kullan.")
    parser.add_argument("--save-every", type=int, default=5, help="Her N karede 1 onizleme fotografi kaydet (0=kaydetme).")
    parser.add_argument("--no-log", action="store_true", help="CSV ve goruntu kaydini kapat.")
    args = parser.parse_args()

    if not args.ckpt.exists():
        raise FileNotFoundError(f"Checkpoint bulunamadi: {args.ckpt}")

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    if pathlib.os.name != "nt":
        pathlib.WindowsPath = pathlib.PosixPath  # type: ignore[misc]
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    ckpt_args = ckpt.get("args", {})
    img_width = int(ckpt_args.get("img_width", 224))
    img_height = int(ckpt_args.get("img_height", 128))
    crop_top_frac = float(ckpt_args.get("crop_top_frac", 0.15))

    model = LaneCNN(dropout=0.2).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    if device.type == "cuda":
        try:
            with torch.no_grad():
                _ = model(torch.zeros((1, 3, img_height, img_width), device=device))
        except RuntimeError as exc:
            print(f"CUDA uyarisi ({exc}); CPU moduna geciliyor.")
            device = torch.device("cpu")
            model = model.to(device)

    print(f"Model yuklendi ({device}) | Giris: {img_width}x{img_height} | Kirpma: {crop_top_frac}")

    backend = cv2.CAP_ANY if args.no_v4l2 else cv2.CAP_V4L2
    cap = cv2.VideoCapture(args.camera, backend)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)

    if not cap.isOpened():
        raise SystemExit("Kamera acilamadi.")

    print("Canli tahmin basladi. Cikmak icin Q veya ESC.")
    prev_t = time.perf_counter()
    start_t = prev_t
    frame_idx = 0
    saved_frames = 0
    infer_times: List[float] = []
    fps_list: List[float] = []
    dir_counts = {"SOL": 0, "DUZ": 0, "SAG": 0}

    log_dir: Path | None = None
    frames_dir: Path | None = None
    csv_file = None
    csv_writer = None

    if not args.no_log:
        stamp = datetime.now().strftime("jetson_preview_%Y%m%d_%H%M%S")
        log_dir = Path("logs") / stamp
        frames_dir = log_dir / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        csv_file = (log_dir / "telemetry.csv").open("w", newline="", encoding="utf-8")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(
            ["frame_idx", "elapsed_s", "x_norm", "y_norm", "pred_x", "pred_y", "error", "direction", "infer_ms", "fps"]
        )
        print(f"Log kaydi aktif: {log_dir}")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Kameradan kare alinamadi.")
                break

            t0 = time.perf_counter()
            tensor, orig_w, orig_h, crop_top_px = preprocess_frame(
                frame, img_width, img_height, crop_top_frac
            )
            with torch.no_grad():
                pred = model(tensor.to(device))[0].detach().cpu().numpy()
            infer_ms = (time.perf_counter() - t0) * 1000.0

            x_norm = float(np.clip(pred[0], 0.0, 1.0))
            y_norm = float(np.clip(pred[1], 0.0, 1.0))
            px = int(round(x_norm * orig_w))
            py = int(round(y_norm * (orig_h - crop_top_px) + crop_top_px))

            direction, error, color = decide_steering(x_norm, args.deadband)

            now = time.perf_counter()
            fps = 1.0 / max(1e-6, now - prev_t)
            prev_t = now
            elapsed_s = now - start_t
            frame_idx += 1
            infer_times.append(infer_ms)
            fps_list.append(fps)
            dir_counts[direction] += 1

            canvas = frame.copy()
            cv2.line(canvas, (orig_w // 2, crop_top_px), (orig_w // 2, orig_h), (100, 100, 100), 1)
            cv2.line(canvas, (orig_w // 2, orig_h), (px, py), (0, 255, 255), 3)
            cv2.circle(canvas, (px, py), 14, (0, 0, 255), 3)
            cv2.circle(canvas, (px, py), 4, (0, 0, 255), -1)

            cv2.rectangle(canvas, (0, 0), (orig_w, 52), (20, 20, 20), -1)
            info = (
                f"YON: {direction} | Hata: {error:+.3f} | "
                f"Hedef: ({px},{py}) | {infer_ms:.1f} ms | FPS: {fps:.1f}"
            )
            cv2.putText(canvas, info, (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

            if csv_writer is not None:
                csv_writer.writerow(
                    [
                        frame_idx,
                        round(elapsed_s, 3),
                        round(x_norm, 4),
                        round(y_norm, 4),
                        px,
                        py,
                        round(error, 4),
                        direction,
                        round(infer_ms, 2),
                        round(fps, 2),
                    ]
                )
            if frames_dir is not None and args.save_every > 0 and (frame_idx % args.save_every == 1):
                small = cv2.resize(canvas, (640, 360), interpolation=cv2.INTER_AREA)
                cv2.imwrite(str(frames_dir / f"frame_{frame_idx:06d}.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, 85])
                saved_frames += 1

            cv2.imshow("LaneCNN Canli Onizleme (Motorsuz)", canvas)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if csv_file is not None:
            csv_file.close()
        if infer_times:
            print("\n--- JETSON CANLI TEST OZETI ---")
            print(f"Toplam kare: {frame_idx} | Kaydedilen gorsel: {saved_frames}")
            print(f"Ortalama inference: {np.mean(infer_times):.2f} ms | Ortalama FPS: {np.mean(fps_list):.2f}")
            print(f"Yon dagilimi: {dir_counts}")
            if log_dir is not None:
                print(f"Log klasoru: {log_dir}")


if __name__ == "__main__":
    main()
