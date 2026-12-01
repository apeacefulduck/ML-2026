"""Autonomous lane-following controller on Jetson communicating with ESP32-S3.

Reads camera frames, runs LaneCNN to predict target (x, y), computes smooth
differential PWM commands (or W/A/D/X), and sends them over USB serial to ESP32.
"""

from __future__ import annotations

import argparse
import csv
import pathlib
import time
from datetime import datetime
from pathlib import Path
from typing import Tuple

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


def compute_differential_pwm(
    x_smooth: float,
    d_error: float,
    base_pwm: int,
    kp: float,
    kd: float,
    deadband: float,
    turn_boost: int = 70,
    min_inner_pwm: int = 0,
) -> Tuple[int, int, str, float]:
    """Convert smoothed x target and derivative into left/right PWM values (PD control)."""
    raw_error = x_smooth - 0.5
    if abs(raw_error) <= deadband:
        return base_pwm, base_pwm, "DUZ", raw_error

    # PD control: error drives turn, derivative damps fast swings back toward center
    eff_error = raw_error + kd * d_error
    if abs(eff_error) <= deadband:
        return base_pwm, base_pwm, "DUZ", raw_error

    turn = min(1.0, (abs(eff_error) - deadband) * kp)
    inner_pwm = int(round(base_pwm * (1.0 - turn) + min_inner_pwm * turn))
    outer_pwm = min(255, int(round(base_pwm + turn * turn_boost)))

    if eff_error < 0:
        return inner_pwm, outer_pwm, "SOL", raw_error
    return outer_pwm, inner_pwm, "SAG", raw_error


def load_lane_model(ckpt_path: Path, force_cpu: bool) -> Tuple[LaneCNN, torch.device, int, int, float]:
    """Load LaneCNN checkpoint with Linux/WindowsPath compatibility and CUDA fallback."""
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint bulunamadi: {ckpt_path}")

    device = torch.device("cpu" if force_cpu or not torch.cuda.is_available() else "cuda")
    if pathlib.os.name != "nt":
        pathlib.WindowsPath = pathlib.PosixPath  # type: ignore[misc]

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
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

    return model, device, img_width, img_height, crop_top_frac


def main() -> None:
    parser = argparse.ArgumentParser(description="Jetson + ESP32-S3 otonom şerit takibi kontrolcusu.")
    parser.add_argument("--ckpt", type=Path, default=Path("checkpoints/lane_exp6_manual_224x128_best.pt"))
    parser.add_argument("--port", type=str, default="/dev/ttyACM0", help="ESP32 seri portu.")
    parser.add_argument("--baud", type=int, default=115200, help="Seri hiz.")
    parser.add_argument("--camera", type=int, default=0, help="Kamera indeksi.")
    parser.add_argument("--base-pwm", type=int, default=70, help="Temel ileri PWM (0-255).")
    parser.add_argument("--kp", type=float, default=3.5, help="Viraj donus kazanci (P).")
    parser.add_argument("--kd", type=float, default=1.2, help="Salinim sonumleme kazanci (D).")
    parser.add_argument("--ema-alpha", type=float, default=0.45, help="EMA yumusatma katsayisi (0..1, kucuk=daha yumusak).")
    parser.add_argument("--deadband", type=float, default=0.04, help="Duz gitme toleransi.")
    parser.add_argument("--turn-boost", type=int, default=70, help="Virajda dis teker ek PWM gucu (70 + 70 = 140).")
    parser.add_argument("--min-inner-pwm", type=int, default=0, help="Tam donuste ic teker PWM (kartonu kaydirmamak icin 0).")
    parser.add_argument("--mode", choices=["pwm", "wasd"], default="pwm", help="Komut protokolu.")
    parser.add_argument("--dry-run", action="store_true", help="Seri port acmadan sadece test et.")
    parser.add_argument("--no-gui", action="store_true", help="Pencere acmadan calis.")
    parser.add_argument("--no-v4l2", action="store_true", help="V4L2 yerine varsayilan kamera backend.")
    parser.add_argument("--cpu", action="store_true", help="CUDA yerine CPU kullan.")
    args = parser.parse_args()

    model, device, img_width, img_height, crop_top_frac = load_lane_model(args.ckpt, args.cpu)
    print(f"Model yuklendi ({device}) | Giris: {img_width}x{img_height} | Mod: {args.mode}")

    ser = None
    if not args.dry_run:
        import serial  # pyserial

        ser = serial.Serial(args.port, args.baud, timeout=0.05)
        time.sleep(2.0)
        ser.reset_input_buffer()
        print(f"ESP32 baglandi: {args.port} @ {args.baud}")
    else:
        print("DRY-RUN modu aktif (ESP32'ye komut gonderilmeyecek).")

    backend = cv2.CAP_ANY if args.no_v4l2 else cv2.CAP_V4L2
    cap = cv2.VideoCapture(args.camera, backend)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)
    if not cap.isOpened():
        if ser is not None:
            ser.close()
        raise SystemExit("Kamera acilamadi.")

    stamp = datetime.now().strftime("jetson_auto_%Y%m%d_%H%M%S")
    log_dir = Path("logs") / stamp
    log_dir.mkdir(parents=True, exist_ok=True)
    csv_file = (log_dir / "telemetry.csv").open("w", newline="", encoding="utf-8")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(["frame_idx", "elapsed_s", "x_norm", "y_norm", "error", "direction", "cmd", "infer_ms", "fps"])

    paused = False
    frame_idx = 0
    x_smooth: float | None = None
    prev_x_smooth: float | None = None
    start_t = time.perf_counter()
    prev_t = start_t
    last_send_t = 0.0
    send_interval = 0.05  # 20 Hz max serial rate

    print("Otonom surus hazir. SPACE: Duraklat/Devam | Q/ESC/CTRL+C: Dur ve Cik.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Kamera karesi alinamadi, durduruluyor.")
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
            if x_smooth is None:
                x_smooth = x_norm
                prev_x_smooth = x_norm
            else:
                prev_x_smooth = x_smooth
                x_smooth = args.ema_alpha * x_norm + (1.0 - args.ema_alpha) * x_smooth
            d_error = x_smooth - float(prev_x_smooth)

            sol_pwm, sag_pwm, direction, error = compute_differential_pwm(
                x_smooth, d_error, args.base_pwm, args.kp, args.kd, args.deadband, args.turn_boost, args.min_inner_pwm
            )

            if paused:
                cmd_str = "X"
            elif args.mode == "pwm":
                cmd_str = f"M,{sol_pwm},{sag_pwm}"
            else:
                cmd_str = {"DUZ": "W", "SOL": "A", "SAG": "D"}[direction]

            now = time.perf_counter()
            if ser is not None and (now - last_send_t >= send_interval):
                ser.write((cmd_str + "\n").encode("ascii"))
                last_send_t = now
                while ser.in_waiting > 0:
                    line = ser.readline().decode("utf-8", errors="ignore").strip()
                    if line:
                        print(f"[ESP32] {line}")

            fps = 1.0 / max(1e-6, now - prev_t)
            prev_t = now
            frame_idx += 1
            csv_writer.writerow(
                [frame_idx, round(now - start_t, 3), round(x_norm, 4), round(y_norm, 4), round(error, 4), direction, cmd_str, round(infer_ms, 2), round(fps, 2)]
            )

            if not args.no_gui:
                px = int(round(x_norm * orig_w))
                py = int(round(y_norm * (orig_h - crop_top_px) + crop_top_px))
                canvas = frame.copy()
                cv2.line(canvas, (orig_w // 2, crop_top_px), (orig_w // 2, orig_h), (100, 100, 100), 1)
                cv2.line(canvas, (orig_w // 2, orig_h), (px, py), (0, 255, 255), 3)
                cv2.circle(canvas, (px, py), 14, (0, 0, 255), 3)
                cv2.rectangle(canvas, (0, 0), (orig_w, 52), (20, 20, 20), -1)
                status = "DURAKLATILDI" if paused else direction
                color = (0, 165, 255) if paused else (0, 255, 0)
                cv2.putText(
                    canvas,
                    f"{status} | CMD: {cmd_str} | Err: {error:+.3f} | {infer_ms:.1f}ms ({fps:.1f} FPS)",
                    (14, 34),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    color,
                    2,
                )
                cv2.imshow("Otonom Serit Takibi (Jetson -> ESP32)", canvas)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                if key == ord(" "):
                    paused = not paused
                    if ser is not None and paused:
                        ser.write(b"X\n")

    except KeyboardInterrupt:
        print("\nKullanici tarafindan durduruldu.")
    finally:
        if ser is not None:
            ser.write(b"X\n")
            time.sleep(0.1)
            ser.close()
        cap.release()
        if not args.no_gui:
            cv2.destroyAllWindows()
        csv_file.close()
        print(f"Guvenli durus gonderildi (X). Log kaydedildi: {log_dir}")


if __name__ == "__main__":
    main()
