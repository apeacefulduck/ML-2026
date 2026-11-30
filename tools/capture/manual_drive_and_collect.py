"""Manual ESP32-S3 driving from Jetson keyboard with simultaneous camera recording.

Controls in preview window:
    W / S / A / D : Latch Forward / Backward / Left / Right
    X or SPACE    : Stop motors immediately
    R             : Toggle recording ON / OFF
    1 / 2 / 3     : Set base speed (75 / 95 / 120 PWM)
    Q or ESC      : Stop motors, save recording, and exit
"""

from __future__ import annotations

import argparse
import csv
import re
import time
from datetime import datetime
from pathlib import Path

import cv2
import serial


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


def cmd_to_pwm(cmd: str, base_pwm: int) -> str:
    """Map W/A/S/D/X to smooth differential M,sol,sag or X command."""
    if cmd == "W":
        return f"M,{base_pwm},{base_pwm}"
    if cmd == "S":
        return f"M,{-base_pwm},{-base_pwm}"
    if cmd == "A":
        return f"M,{int(round(base_pwm * 0.2))},{min(255, base_pwm + 45)}"
    if cmd == "D":
        return f"M,{min(255, base_pwm + 45)},{int(round(base_pwm * 0.2))}"
    return "X"


def main() -> None:
    parser = argparse.ArgumentParser(description="Jetson uzerinden manuel ESP32 surus + veri kaydi.")
    parser.add_argument("--port", type=str, default="/dev/ttyACM0", help="ESP32 seri portu.")
    parser.add_argument("--baud", type=int, default=115200, help="Seri hiz.")
    parser.add_argument("--camera", type=int, default=0, help="Kamera indeksi.")
    parser.add_argument("--sample-fps", type=float, default=4.0, help="Saniyede kaydedilecek kare sayisi.")
    parser.add_argument("--pwm", type=int, default=95, help="Baslangic surus PWM (0-255).")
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

    active_cmd = "X"
    base_pwm = args.pwm
    recording = True
    saved_count = 0
    video_frames = 0
    interval = 1.0 / args.sample_fps
    start_t = time.monotonic()
    next_save = 0.0
    last_send = 0.0
    last_esp_msg = ""

    print(f"Oturum: {session} | Kayit ACIK (R ile ac/kapat) | W/A/S/D: Sur | X/SPACE: Dur | Q/ESC: Cik")

    try:
        with (metadata_dir / f"{session}.csv").open("w", newline="", encoding="utf-8") as csv_f:
            meta = csv.writer(csv_f)
            meta.writerow(["image", "session", "cmd", "pwm", "video_frame", "timestamp_s"])

            while True:
                ret, frame = cap.read()
                if not ret:
                    print("Kamera karesi alinamadi.")
                    break

                elapsed = time.monotonic() - start_t
                if recording:
                    writer.write(frame)
                    video_frames += 1
                    if elapsed >= next_save:
                        fname = f"frame_{saved_count + 1:06d}.jpg"
                        cv2.imwrite(str(image_dir / fname), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                        saved_count += 1
                        meta.writerow([fname, session, active_cmd, base_pwm, video_frames, round(elapsed, 3)])
                        next_save = elapsed + interval

                now = time.monotonic()
                if ser is not None and (now - last_send >= 0.08):
                    msg = cmd_to_pwm(active_cmd, base_pwm)
                    ser.write((msg + "\n").encode("ascii"))
                    last_send = now
                    while ser.in_waiting > 0:
                        line = ser.readline().decode("utf-8", errors="ignore").strip()
                        if line:
                            last_esp_msg = line

                preview = frame.copy()
                cv2.rectangle(preview, (0, 0), (width, 64), (20, 20, 20), -1)
                rec_text = "REC ON" if recording else "REC PAUSED"
                rec_color = (0, 0, 255) if recording else (180, 180, 180)
                cv2.putText(
                    preview,
                    f"{rec_text} ({saved_count}) | YON: {active_cmd} | PWM: {base_pwm} | {last_esp_msg[:45]}",
                    (12, 26),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.68,
                    rec_color,
                    2,
                )
                cv2.putText(
                    preview,
                    "W/A/S/D: Sur | X/SPACE: Dur | R: Kayit Ac/Kapat | 1/2/3: Hiz (75/95/120) | Q/ESC: Cikis",
                    (12, 52),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (200, 230, 255),
                    1,
                )
                cv2.imshow("Manuel Surus + Veri Kaydi", preview)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                if key in (ord("x"), ord("X"), ord(" ")):
                    active_cmd = "X"
                    if ser is not None:
                        ser.write(b"X\n")
                elif key in (ord("w"), ord("W")):
                    active_cmd = "W"
                elif key in (ord("s"), ord("S")):
                    active_cmd = "S"
                elif key in (ord("a"), ord("A")):
                    active_cmd = "A"
                elif key in (ord("d"), ord("D")):
                    active_cmd = "D"
                elif key in (ord("r"), ord("R")):
                    recording = not recording
                    next_save = elapsed
                elif key == ord("1"):
                    base_pwm = 75
                elif key == ord("2"):
                    base_pwm = 95
                elif key == ord("3"):
                    base_pwm = 120
    except KeyboardInterrupt:
        pass
    finally:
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
