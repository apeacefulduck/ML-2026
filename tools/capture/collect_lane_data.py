import argparse
import csv
import re
import time
from datetime import datetime
from pathlib import Path

import cv2


def ask_session_name(cli_name: str | None, image_root: Path, video_root: Path) -> str:
    """Prompt for a session name at startup, sanitize it, and prevent overwrites."""
    raw = cli_name if cli_name is not None else input(
        "Oturum adi girin (orn: sol_viraj_1) [bos birakirsan otomatik tarih-saat]: "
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--sample-fps", type=float, default=3)
    parser.add_argument("--duration", type=float, default=0)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--name", type=str, default=None, help="Oturum adi (opsiyonel)")
    args = parser.parse_args()

    if args.sample_fps <= 0 or args.duration < 0:
        parser.error("Gecersiz FPS veya sure.")

    # Projenin ana klasoru
    root = Path(__file__).resolve().parent.parent

    images_root = root / "data/images"
    video_dir = root / "data/raw_videos"
    metadata_dir = root / "data/metadata"

    session = ask_session_name(args.name, images_root, video_dir)
    image_dir = images_root / session

    for folder in [image_dir, video_dir, metadata_dir]:
        folder.mkdir(parents=True, exist_ok=True)

    # Kamerayi baslat
    cap = cv2.VideoCapture(args.camera, cv2.CAP_V4L2)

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

    # Video kayit ayarlari
    video_path = video_dir / f"{session}.avi"

    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        fps,
        (width, height),
    )

    if not writer.isOpened():
        cap.release()
        writer.release()
        raise SystemExit("Video kaydi baslatilamadi.")

    print("Oturum:", session)
    print("Cozunurluk:", width, "x", height)
    print("Kamera FPS ayari:", fps)
    print("Kaydedilecek kare/saniye:", args.sample_fps)
    print("Kayit basladi. Cikmak icin CTRL+C veya Q.")

    frame_count = 0
    saved_count = 0

    start = time.monotonic()
    next_save = 0.0
    interval = 1.0 / args.sample_fps

    try:
        with open(metadata_dir / f"{session}.csv", "w", newline="") as csv_file:
            metadata = csv.writer(csv_file)
            metadata.writerow(["image", "session", "video_frame", "timestamp_seconds"])

            while True:
                ret, frame = cap.read()

                if not ret:
                    print("Kameradan goruntu alinamadi.")
                    break

                elapsed = time.monotonic() - start

                # Tum kareleri videoya yaz
                writer.write(frame)
                frame_count += 1

                # Belirlenen araliklarda fotograf kaydet
                if elapsed >= next_save:
                    filename = f"frame_{saved_count + 1:06d}.jpg"
                    success = cv2.imwrite(
                        str(image_dir / filename),
                        frame,
                        [cv2.IMWRITE_JPEG_QUALITY, 95],
                    )
                    if not success:
                        raise RuntimeError("Goruntu kaydedilemedi.")

                    saved_count += 1
                    metadata.writerow([filename, session, frame_count, round(elapsed, 3)])
                    next_save = elapsed + interval

                    print(f"Kaydedildi: {filename} | Sure: {elapsed:.2f}s")

                # Istege bagli canli goruntu
                if args.preview:
                    preview = frame.copy()
                    cv2.putText(
                        preview,
                        f"REC ({session}) | Images: {saved_count}",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.9,
                        (0, 0, 255),
                        2,
                    )
                    cv2.imshow("Data Collection", preview)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

                if args.duration > 0 and elapsed >= args.duration:
                    break

    except KeyboardInterrupt:
        print("\nKayit durduruldu.")

    finally:
        cap.release()
        writer.release()

        if args.preview:
            cv2.destroyAllWindows()

        total_time = time.monotonic() - start

        print("\n--- KAYIT OZETI ---")
        print("Oturum:", session)
        print("Toplam sure:", round(total_time, 2), "s")
        print("Video kare sayisi:", frame_count)
        print("Kaydedilen fotograf:", saved_count)
        print("Ortalama isleme FPS:", round(frame_count / max(total_time, 0.001), 2))
        print("Video:", video_path)
        print("Fotograflar:", image_dir)


if __name__ == "__main__":
    main()
