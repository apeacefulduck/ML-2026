"""Jetson/PC camera-only GUI data collector for hand-pushed lane recording.

Requires no ESP32 or motor power. Provides the same desktop Start/Stop/Exit
button panel style as runtime/jetson/lane_autonomous.py, saves clean raw
images (without overlays), raw video, CSV timestamps, and session.json metadata.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

WINDOW_NAME = "Serit Veri Toplama (Yalniz Kamera)"
PANEL_HEIGHT = 132


def ask_session_name(cli_name: Optional[str], image_root: Path, video_root: Path) -> str:
    """Prompt for a session name at startup, sanitize it, and prevent overwrites."""
    raw = (
        cli_name
        if cli_name is not None
        else input("Oturum adi girin (orn: v2_aydinlik_01) [bos birakirsan otomatik tarih-saat]: ")
    )
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", raw.strip()).strip("_")

    if not cleaned:
        return datetime.now().strftime("session_%Y%m%d_%H%M%S_%f")

    if (image_root / cleaned).exists() or (video_root / f"{cleaned}.avi").exists():
        suffix = datetime.now().strftime("%Y%m%d_%H%M%S")
        unique_name = f"{cleaned}_{suffix}"
        print(f"'{cleaned}' zaten var, uzerine yazmamak icin '{unique_name}' kullaniliyor.")
        return unique_name

    return cleaned


@dataclass
class CaptureUIState:
    """Tracks interactive Start/Stop/Guide/Exit UI state for camera-only capture."""

    paused: bool = True
    camera_ready: bool = False
    show_guide: bool = True
    quit_requested: bool = False
    buttons: Dict[str, Tuple[int, int, int, int]] = field(default_factory=dict)


def compute_button_rects(orig_w: int, orig_h: int) -> Dict[str, Tuple[int, int, int, int]]:
    """Return (x1, y1, x2, y2) hitboxes for START, STOP, GUIDE, and EXIT buttons."""
    y1 = orig_h + 18
    y2 = orig_h + PANEL_HEIGHT - 44
    return {
        "start": (16, y1, 176, y2),
        "stop": (190, y1, 350, y2),
        "guide": (364, y1, 560, y2),
        "exit": (orig_w - 170, y1, orig_w - 16, y2),
    }


def handle_ui_mouse(event: int, x: int, y: int, _flags: int, state: CaptureUIState) -> None:
    """Handle mouse clicks on Start, Stop, Guide, and Exit buttons."""
    if event != cv2.EVENT_LBUTTONDOWN or not state.buttons:
        return
    for name, (x1, y1, x2, y2) in state.buttons.items():
        if x1 <= x <= x2 and y1 <= y <= y2:
            if name == "start" and state.camera_ready:
                state.paused = False
            elif name == "stop":
                state.paused = True
            elif name == "guide":
                state.show_guide = not state.show_guide
            elif name == "exit":
                state.paused = True
                state.quit_requested = True
            return


def _draw_button(
    canvas: np.ndarray,
    rect: Tuple[int, int, int, int],
    label: str,
    fill_bgr: Tuple[int, int, int],
    border_bgr: Tuple[int, int, int],
    text_bgr: Tuple[int, int, int] = (255, 255, 255),
) -> None:
    x1, y1, x2, y2 = rect
    cv2.rectangle(canvas, (x1, y1), (x2, y2), fill_bgr, -1)
    cv2.rectangle(canvas, (x1, y1), (x2, y2), border_bgr, 2)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.72, 2)
    tx = x1 + (x2 - x1 - tw) // 2
    ty = y1 + (y2 - y1 + th) // 2
    cv2.putText(canvas, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.72, text_bgr, 2)


def render_capture_dashboard(
    frame: np.ndarray,
    state: CaptureUIState,
    session: str,
    track_version: str,
    lighting: str,
    direction: str,
    saved_count: int,
    video_frames: int,
    elapsed_rec_s: float,
    loop_fps: float,
) -> np.ndarray:
    """Render live camera preview with optional 60% guide line and clickable footer."""
    orig_h, orig_w = frame.shape[:2]
    state.buttons = compute_button_rects(orig_w, orig_h)

    canvas = np.zeros((orig_h + PANEL_HEIGHT, orig_w, 3), dtype=np.uint8)
    canvas[:orig_h, :] = frame

    if state.show_guide:
        cv2.line(canvas, (orig_w // 2, 0), (orig_w // 2, orig_h), (90, 90, 90), 1)
        y60 = int(orig_h * 0.6)
        cv2.line(canvas, (0, y60), (orig_w, y60), (0, 210, 210), 2)
        cv2.putText(canvas, "y=60% hedef cizgisi (yalniz onizleme)", (12, y60 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 210, 210), 1)

    cv2.rectangle(canvas, (0, 0), (orig_w, 68), (18, 18, 22), -1)
    if state.paused:
        badge = "DURDURULDU (KAYIT BEKLEMEDE)"
        badge_color = (0, 140, 255)
    else:
        badge = "KAYITTA (TEMIZ HAM VERI)"
        badge_color = (0, 230, 118)

    cv2.putText(
        canvas,
        f"{badge} | Oturum: {session} | Pist: {track_version}",
        (12, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        badge_color,
        2,
    )
    cv2.putText(
        canvas,
        f"Kare: {saved_count} | Video: {video_frames} | Kayit Suresi: {elapsed_rec_s:.1f}s | FPS: {loop_fps:.1f} | Isik: {lighting} | Yon: {direction}",
        (12, 54),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (225, 225, 225),
        1,
    )

    cv2.rectangle(canvas, (0, orig_h), (orig_w, orig_h + PANEL_HEIGHT), (28, 30, 34), -1)
    cv2.line(canvas, (0, orig_h), (orig_w, orig_h), (75, 80, 90), 2)

    start_fill = (38, 125, 58) if (state.camera_ready and state.paused) else (28, 70, 38)
    start_border = (80, 235, 120) if (state.camera_ready and state.paused) else (60, 140, 80)
    stop_fill = (42, 42, 175) if not state.paused else (35, 35, 105)
    stop_border = (90, 90, 255) if not state.paused else (70, 70, 180)
    guide_label = "REHBER: ACIK" if state.show_guide else "REHBER: KAPALI"

    _draw_button(canvas, state.buttons["start"], "START", start_fill, start_border)
    _draw_button(canvas, state.buttons["stop"], "STOP", stop_fill, stop_border)
    _draw_button(canvas, state.buttons["guide"], guide_label, (95, 80, 30), (220, 190, 70))
    _draw_button(canvas, state.buttons["exit"], "CIKIS", (55, 58, 66), (130, 135, 145))

    info_x = 580
    cv2.putText(
        canvas,
        "Motor gucu / ESP32 gerekmez (elle surukleme modu)",
        (info_x, orig_h + 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (140, 235, 170),
        2,
    )
    cv2.putText(
        canvas,
        f"Kaydedilen JPG: {saved_count} | Kamera Hazir: {'EVET' if state.camera_ready else 'HAYIR'}",
        (info_x, orig_h + 66),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (220, 225, 230),
        1,
    )
    cv2.putText(
        canvas,
        "Kisayollar: [SPACE] Start/Stop | [G] Rehber Cizgi | [Q/ESC] Cikis",
        (16, orig_h + PANEL_HEIGHT - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (165, 172, 182),
        1,
    )
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description="Yalniz kamera ile masaustu arayuzlu serit veri toplama araci.")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--sample-fps", type=float, default=3.0)
    parser.add_argument("--name", type=str, default=None, help="Oturum adi (opsiyonel)")
    parser.add_argument("--track-version", type=str, default="track_v2", help="Pist surumu (orn: track_v2)")
    parser.add_argument("--raw-dir", type=Path, default=None)
    parser.add_argument("--video-dir", type=Path, default=None)
    parser.add_argument("--metadata-dir", type=Path, default=None)
    parser.add_argument("--lighting", type=str, default="belirtilmedi", help="Isik kosulu (orn: aydinlik, dusuk_isik)")
    parser.add_argument("--direction", type=str, default="belirtilmedi", help="Surus yonu/senaryo (orn: duz, karisik)")
    parser.add_argument("--camera-mount", type=str, default="arac_ustu_sabit", help="Kamera montaj bilgisi")
    parser.add_argument("--source", type=str, default="jetson_usb_cam_elle_surukleme", help="Kayit kaynagi")
    parser.add_argument("--no-v4l2", action="store_true", help="V4L2 yerine varsayilan kamera backend kullan")
    args = parser.parse_args()

    if args.sample_fps <= 0:
        parser.error("Gecersiz --sample-fps.")

    root = Path(__file__).resolve().parent.parent.parent
    lane_root = root / "data" / "lane" / args.track_version
    images_root = args.raw_dir if args.raw_dir is not None else lane_root / "raw"
    video_dir = args.video_dir if args.video_dir is not None else lane_root / "raw_videos"
    metadata_dir = args.metadata_dir if args.metadata_dir is not None else lane_root / "metadata"

    session = ask_session_name(args.name, images_root, video_dir)
    image_dir = images_root / session
    for folder in (image_dir, video_dir, metadata_dir):
        folder.mkdir(parents=True, exist_ok=True)

    backend = cv2.CAP_ANY if args.no_v4l2 else cv2.CAP_V4L2
    cap = cv2.VideoCapture(args.camera, backend)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)
    if not cap.isOpened():
        cap.release()
        raise SystemExit("Kamera acilamadi.")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not 0 < fps <= 240:
        fps = 30.0

    video_path = video_dir / f"{session}.avi"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height))
    if not writer.isOpened():
        cap.release()
        writer.release()
        raise SystemExit("Video kaydi baslatilamadi.")

    ui_state = CaptureUIState(paused=True, camera_ready=True)
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW_NAME, handle_ui_mouse, ui_state)

    frame_count = 0
    saved_count = 0
    interval = 1.0 / args.sample_fps
    next_save = 0.0
    active_rec_s = 0.0
    prev_mono = time.perf_counter()

    print(f"Hazir: {session} ({width}x{height}). START veya SPACE ile kaydi baslatip durdurabilirsiniz.")

    try:
        with open(metadata_dir / f"{session}.csv", "w", newline="", encoding="utf-8") as csv_file:
            meta_writer = csv.writer(csv_file)
            meta_writer.writerow(["image", "session", "video_frame", "timestamp_seconds"])

            while True:
                ret, frame = cap.read()
                if not ret:
                    print("Kameradan goruntu alinamadi.")
                    break

                now_mono = time.perf_counter()
                dt = max(0.0, now_mono - prev_mono)
                loop_fps = 1.0 / max(1e-6, dt)
                prev_mono = now_mono

                if not ui_state.paused:
                    active_rec_s += dt
                    writer.write(frame)
                    frame_count += 1
                    if active_rec_s >= next_save:
                        filename = f"frame_{saved_count + 1:06d}.jpg"
                        if not cv2.imwrite(str(image_dir / filename), frame, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                            raise RuntimeError("Goruntu kaydedilemedi.")
                        saved_count += 1
                        meta_writer.writerow([filename, session, frame_count, round(active_rec_s, 3)])
                        next_save = active_rec_s + interval

                canvas = render_capture_dashboard(
                    frame=frame,
                    state=ui_state,
                    session=session,
                    track_version=args.track_version,
                    lighting=args.lighting,
                    direction=args.direction,
                    saved_count=saved_count,
                    video_frames=frame_count,
                    elapsed_rec_s=active_rec_s,
                    loop_fps=loop_fps,
                )
                cv2.imshow(WINDOW_NAME, canvas)
                key = cv2.waitKey(1) & 0xFF
                if ui_state.quit_requested or key in (ord("q"), ord("Q"), 27):
                    break
                if key == ord(" ") and ui_state.camera_ready:
                    ui_state.paused = not ui_state.paused
                elif key in (ord("g"), ord("G")):
                    ui_state.show_guide = not ui_state.show_guide
    except KeyboardInterrupt:
        print("\nKayit durduruldu.")
    finally:
        cap.release()
        writer.release()
        cv2.destroyAllWindows()

        session_meta = {
            "track_version": args.track_version,
            "session_id": session,
            "created_at": datetime.now().isoformat(),
            "lighting": args.lighting,
            "direction": args.direction,
            "camera_resolution": f"{width}x{height}",
            "camera_mount": args.camera_mount,
            "source": args.source,
            "requested_fps": fps,
            "sample_fps": args.sample_fps,
            "active_recording_duration_s": round(active_rec_s, 2),
            "total_video_frames": frame_count,
            "saved_images": saved_count,
            "video_path": str(video_path),
            "images_dir": str(image_dir),
        }
        meta_json_path = metadata_dir / f"{session}.json"
        meta_json_path.write_text(json.dumps(session_meta, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Kayit tamamlandi -> {saved_count} kare | Video: {video_path} | Metadata: {meta_json_path}")


if __name__ == "__main__":
    main()
