"""Manual ESP32-S3 driving from Jetson keyboard with simultaneous camera recording.

Controls:
    Hold W / S / A / D : Accelerate smoothly (Forward / Backward / Left / Right)
    Release W/A/S/D    : Stop motors immediately
    R                  : Toggle recording ON / OFF
    1 / 2 / 3          : Set max PWM cap (95 / 115 / 135)
    Q or ESC           : Stop motors, save recording, and exit
"""

from __future__ import annotations

import argparse
import csv
import re
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Set, Tuple

import cv2
import serial

try:
    from pynput import keyboard as pynput_keyboard
except ImportError:
    pynput_keyboard = None


def ask_session_name(cli_name: str | None, image_root: Path, video_root: Path) -> str:
    """Prompt for a session name at startup, sanitize it, and prevent overwrites."""
    raw = cli_name if cli_name is not None else input(
        "Oturum adi girin (orn: gercek_viraj_cikis_1) [bos birakirsan otomatik]: "
    )
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", raw.strip()).strip("_")
    if not cleaned:
        return datetime.now().strftime("session_%Y%m%d_%H%M%S_%f")
    if (image_root / cleaned).exists() or (video_root / f"{cleaned}.avi").exists():
        return f"{cleaned}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    return cleaned


def compute_motor_pwms(cmd: str, pwm: int) -> Tuple[int, int, str]:
    """Map active command and ramped PWM to (left_pwm, right_pwm, serial_msg)."""
    if cmd == "W" and pwm > 0:
        return pwm, pwm, f"M,{pwm},{pwm}"
    if cmd == "S" and pwm > 0:
        return -pwm, -pwm, f"M,{-pwm},{-pwm}"
    if cmd == "A" and pwm > 0:
        inner = int(round(pwm * 0.15))
        return inner, pwm, f"M,{inner},{pwm}"
    if cmd == "D" and pwm > 0:
        inner = int(round(pwm * 0.15))
        return pwm, inner, f"M,{pwm},{inner}"
    return 0, 0, "X"


def draw_hud(
    preview,
    width: int,
    recording: bool,
    saved_count: int,
    active_cmd: str,
    current_pwm: int,
    max_pwm: int,
    left_pwm: int,
    right_pwm: int,
    last_esp_msg: str,
) -> None:
    """Draw live recording status, controls, and live PWM bar on the preview frame."""
    cv2.rectangle(preview, (0, 0), (width, 82), (20, 20, 20), -1)
    rec_text = "REC ON" if recording else "REC PAUSED"
    rec_color = (0, 0, 255) if recording else (180, 180, 180)
    status_line = (
        f"{rec_text} ({saved_count}) | YON: {active_cmd} | "
        f"PWM: {current_pwm}/{max_pwm} (L:{left_pwm} R:{right_pwm})"
    )
    if last_esp_msg:
        status_line += f" | {last_esp_msg[:30]}"
    cv2.putText(preview, status_line, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.68, rec_color, 2)
    cv2.putText(
        preview,
        "Basili Tut W/A/S/D: Yavasca Hizlan (Birakinca Dur) | R: Kayit | 1/2/3: Max PWM (95/115/135) | Q/ESC: Cikis",
        (12, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (200, 230, 255),
        1,
    )

    bar_x, bar_y, bar_w, bar_h = 12, 60, min(420, width - 24), 14
    cv2.rectangle(preview, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (70, 70, 70), -1)
    fill_ratio = min(1.0, max(0.0, current_pwm / max(1, max_pwm)))
    fill_w = int(round(bar_w * fill_ratio))
    if fill_w > 0:
        bar_color = (0, 220, 120) if fill_ratio < 0.7 else (0, 180, 255)
        cv2.rectangle(preview, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), bar_color, -1)
    cv2.rectangle(preview, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (180, 180, 180), 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Jetson uzerinden basili-tut manuel ESP32 surus + veri kaydi.")
    parser.add_argument("--port", type=str, default="/dev/ttyACM0", help="ESP32 seri portu.")
    parser.add_argument("--baud", type=int, default=115200, help="Seri hiz.")
    parser.add_argument("--camera", type=int, default=0, help="Kamera indeksi.")
    parser.add_argument("--sample-fps", type=float, default=4.0, help="Saniyede kaydedilecek kare sayisi.")
    parser.add_argument("--min-pwm", type=int, default=50, help="Ilk basista baslangic PWM (0-255).")
    parser.add_argument("--max-pwm", type=int, default=115, help="Basili tutunca cikilacak maksimum PWM (0-255).")
    parser.add_argument("--ramp-rate", type=float, default=55.0, help="Saniyedeki PWM artis hizi.")
    parser.add_argument("--name", type=str, default=None, help="Oturum adi (opsiyonel).")
    parser.add_argument("--no-esp", action="store_true", help="ESP32 olmadan sadece kayit al.")
    parser.add_argument("--no-v4l2", action="store_true", help="V4L2 yerine varsayilan backend.")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent.parent / "data" / "lane"
    images_root = root / "raw"
    video_dir = root / "raw_videos"
    metadata_dir = root / "metadata"

    session = ask_session_name(args.name, images_root, video_dir)
    image_dir = images_root / session
    for folder in (image_dir, video_dir, metadata_dir):
        folder.mkdir(parents=True, exist_ok=True)

    ser = None
    if not args.no_esp:
        try:
            ser = serial.Serial(args.port, args.baud, timeout=0.05)
            time.sleep(2.0)
            ser.reset_input_buffer()
            print(f"ESP32 baglandi: {args.port} @ {args.baud}")
        except serial.SerialException as exc:
            print(f"ESP32 baglanamadi ({exc}) -> ESP'siz SADECE KAYIT modunda devam ediliyor.")
    else:
        print("ESP'siz SADECE KAYIT modu aktif.")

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

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    video_path = video_dir / f"{session}.avi"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (width, height))

    key_lock = threading.Lock()
    pressed_move_keys: Set[str] = set()
    latest_move_key: str | None = None
    toggle_rec_flag = False
    quit_flag = False
    new_max_pwm: int | None = None

    listener = None
    if pynput_keyboard is not None:
        def on_press(key) -> None:
            nonlocal latest_move_key, toggle_rec_flag, quit_flag, new_max_pwm
            ch = getattr(key, "char", None)
            if ch is None:
                if key == pynput_keyboard.Key.esc:
                    with key_lock:
                        quit_flag = True
                return
            up = ch.upper()
            with key_lock:
                if up in ("W", "A", "S", "D"):
                    pressed_move_keys.add(up)
                    latest_move_key = up
                elif up == "R":
                    toggle_rec_flag = True
                elif up == "Q":
                    quit_flag = True
                elif ch == "1":
                    new_max_pwm = 95
                elif ch == "2":
                    new_max_pwm = 115
                elif ch == "3":
                    new_max_pwm = 135

        def on_release(key) -> None:
            nonlocal latest_move_key
            ch = getattr(key, "char", None)
            if ch is None:
                return
            up = ch.upper()
            if up in ("W", "A", "S", "D"):
                with key_lock:
                    pressed_move_keys.discard(up)
                    if latest_move_key == up:
                        latest_move_key = next(iter(pressed_move_keys), None)

        listener = pynput_keyboard.Listener(on_press=on_press, on_release=on_release)
        listener.start()
        print("Klavye modu: ANLIK BASILI-TUT (pynput aktif — tus birakildigi an durur).")
    else:
        print("UYARI: 'pynput' kurulu degil! Zaman-asimi modu aktif (en iyi deneyim icin: pip install pynput).")

    max_pwm = args.max_pwm
    min_pwm = min(args.min_pwm, max_pwm)
    current_pwm = 0.0
    prev_cmd = "STOP"
    recording = True
    saved_count = 0
    video_frames = 0
    interval = 1.0 / args.sample_fps
    start_t = time.monotonic()
    prev_t = start_t
    next_save = 0.0
    last_send = 0.0
    last_esp_msg = ""
    fallback_cmd = "STOP"
    fallback_last_hit = 0.0

    print(f"Oturum: {session} | Kayit ACIK | Basili Tut W/A/S/D: Sur (Max {max_pwm} PWM) | Birak: Dur | Q/ESC: Cik")

    try:
        with (metadata_dir / f"{session}.csv").open("w", newline="", encoding="utf-8") as csv_f:
            meta = csv.writer(csv_f)
            meta.writerow(["image", "session", "cmd", "left_pwm", "right_pwm", "video_frame", "timestamp_s"])

            while True:
                ret, frame = cap.read()
                if not ret:
                    print("Kamera karesi alinamadi.")
                    break

                now = time.monotonic()
                dt = max(0.0, now - prev_t)
                prev_t = now
                elapsed = now - start_t

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break

                if listener is not None:
                    with key_lock:
                        if quit_flag:
                            break
                        if toggle_rec_flag:
                            recording = not recording
                            next_save = elapsed
                            toggle_rec_flag = False
                        if new_max_pwm is not None:
                            max_pwm = new_max_pwm
                            min_pwm = min(args.min_pwm, max_pwm)
                            new_max_pwm = None
                        active_cmd = latest_move_key if latest_move_key in pressed_move_keys else "STOP"
                else:
                    if key in (ord("w"), ord("W")):
                        fallback_cmd = "W"
                        fallback_last_hit = now
                    elif key in (ord("s"), ord("S")):
                        fallback_cmd = "S"
                        fallback_last_hit = now
                    elif key in (ord("a"), ord("A")):
                        fallback_cmd = "A"
                        fallback_last_hit = now
                    elif key in (ord("d"), ord("D")):
                        fallback_cmd = "D"
                        fallback_last_hit = now
                    elif key in (ord("r"), ord("R")):
                        recording = not recording
                        next_save = elapsed
                    elif key == ord("1"):
                        max_pwm = 95
                        min_pwm = min(args.min_pwm, max_pwm)
                    elif key == ord("2"):
                        max_pwm = 115
                        min_pwm = min(args.min_pwm, max_pwm)
                    elif key == ord("3"):
                        max_pwm = 135
                        min_pwm = min(args.min_pwm, max_pwm)
                    if now - fallback_last_hit > 0.35:
                        fallback_cmd = "STOP"
                    active_cmd = fallback_cmd

                if active_cmd == "STOP":
                    current_pwm = 0.0
                else:
                    if prev_cmd == "STOP" or current_pwm < min_pwm:
                        current_pwm = float(min_pwm)
                    else:
                        current_pwm = min(float(max_pwm), current_pwm + args.ramp_rate * dt)

                pwm_int = int(round(current_pwm))
                left_pwm, right_pwm, serial_msg = compute_motor_pwms(active_cmd, pwm_int)

                if ser is not None:
                    just_stopped = active_cmd == "STOP" and prev_cmd != "STOP"
                    if just_stopped or (now - last_send >= 0.05):
                        ser.write((serial_msg + "\n").encode("ascii"))
                        last_send = now
                        while ser.in_waiting > 0:
                            line = ser.readline().decode("utf-8", errors="ignore").strip()
                            if line:
                                last_esp_msg = line

                prev_cmd = active_cmd

                if recording:
                    writer.write(frame)
                    video_frames += 1
                    if elapsed >= next_save:
                        fname = f"frame_{saved_count + 1:06d}.jpg"
                        cv2.imwrite(str(image_dir / fname), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                        saved_count += 1
                        meta.writerow([fname, session, active_cmd, left_pwm, right_pwm, video_frames, round(elapsed, 3)])
                        next_save = elapsed + interval

                preview = frame.copy()
                draw_hud(
                    preview,
                    width,
                    recording,
                    saved_count,
                    active_cmd,
                    pwm_int,
                    max_pwm,
                    left_pwm,
                    right_pwm,
                    last_esp_msg,
                )
                cv2.imshow("Manuel Surus + Veri Kaydi", preview)
    except KeyboardInterrupt:
        pass
    finally:
        if listener is not None:
            listener.stop()
        if ser is not None:
            ser.write(b"X\n")
            time.sleep(0.1)
            ser.close()
        cap.release()
        writer.release()
        cv2.destroyAllWindows()
        print(f"Bitti -> Oturum: {session} | Kaydedilen fotograf: {saved_count} | Klasor: {image_dir}")


if __name__ == "__main__":
    main()
