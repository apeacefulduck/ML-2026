"""Interactive target-point (x, y) labeling tool for lane-tracking pilot data.

Saves annotations to CSV with columns:
    image_path,session_id,x,y,width,height,status
where status is 'ok' (valid target), 'no_target' (road/lane not visible), or 'skip' (corrupt/unusable).
"""

from __future__ import annotations

import argparse
import csv
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

CSV_FIELDS = ["image_path", "session_id", "x", "y", "width", "height", "status"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


@dataclass(frozen=True)
class SampleItem:
    """Represents a single raw image sample."""

    rel_path: str
    abs_path: Path
    session_id: str


@dataclass
class Annotation:
    """Represents a single labeled or skipped image record."""

    image_path: str
    session_id: str
    x: int
    y: int
    width: int
    height: int
    status: str  # "ok", "no_target", or "skip"


def discover_images(raw_dir: Path, project_root: Path) -> List[SampleItem]:
    """Scan session subdirectories under raw_dir and return sorted image items."""
    items: List[SampleItem] = []
    if not raw_dir.exists():
        return items

    for session_dir in sorted(p for p in raw_dir.iterdir() if p.is_dir()):
        for img_path in sorted(session_dir.iterdir()):
            if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTS:
                rel_path = img_path.relative_to(project_root).as_posix()
                items.append(
                    SampleItem(
                        rel_path=rel_path,
                        abs_path=img_path,
                        session_id=session_dir.name,
                    )
                )
    return items


def load_annotations(csv_path: Path) -> Dict[str, Annotation]:
    """Load existing annotations keyed by image_path."""
    records: Dict[str, Annotation] = {}
    if not csv_path.exists():
        return records

    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            records[row["image_path"]] = Annotation(
                image_path=row["image_path"],
                session_id=row["session_id"],
                x=int(row["x"]),
                y=int(row["y"]),
                width=int(row["width"]),
                height=int(row["height"]),
                status=row["status"],
            )
    return records


def save_annotations(csv_path: Path, records: Dict[str, Annotation], order: List[SampleItem]) -> None:
    """Persist annotations to CSV in deterministic sample order (OneDrive-safe retry)."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = csv_path.with_suffix(".csv.tmp")
    with tmp_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for item in order:
            ann = records.get(item.rel_path)
            if ann is not None:
                writer.writerow(
                    {
                        "image_path": ann.image_path,
                        "session_id": ann.session_id,
                        "x": ann.x,
                        "y": ann.y,
                        "width": ann.width,
                        "height": ann.height,
                        "status": ann.status,
                    }
                )
    for attempt in range(10):
        try:
            tmp_path.replace(csv_path)
            return
        except PermissionError:
            time.sleep(0.05 * (attempt + 1))
    # Fallback if OneDrive holds a persistent lock on replace
    csv_path.write_text(tmp_path.read_text(encoding="utf-8"), encoding="utf-8")
    tmp_path.unlink(missing_ok=True)


def draw_overlay(
    image: np.ndarray,
    item: SampleItem,
    index: int,
    total: int,
    labeled_count: int,
    existing: Optional[Annotation],
    hover_xy: Optional[Tuple[int, int]],
    show_grid: bool,
) -> np.ndarray:
    """Render guide lines, existing annotation, hover crosshair, and status bar."""
    canvas = image.copy()
    h, w = canvas.shape[:2]

    if show_grid:
        cv2.line(canvas, (w // 2, 0), (w // 2, h), (90, 90, 90), 1)
        for frac in (0.5, 0.6, 0.7):
            y_line = int(h * frac)
            is_primary = frac == 0.6
            line_color = (0, 210, 210) if is_primary else (90, 90, 90)
            cv2.line(canvas, (0, y_line), (w, y_line), line_color, 2 if is_primary else 1)
            label = f"y={int(frac * 100)}% (onerilen bant)" if is_primary else f"y={int(frac * 100)}%"
            cv2.putText(
                canvas,
                label,
                (10, y_line - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                line_color if is_primary else (150, 150, 150),
                1,
            )

    if existing is not None:
        if existing.status == "ok":
            cv2.circle(canvas, (existing.x, existing.y), 9, (0, 255, 0), 2)
            cv2.circle(canvas, (existing.x, existing.y), 3, (0, 255, 0), -1)
        elif existing.status == "no_target":
            cv2.putText(
                canvas,
                "HEDEF YOK (NO_TARGET)",
                (w // 2 - 200, h // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.1,
                (0, 80, 255),
                3,
            )
        elif existing.status == "skip":
            cv2.putText(
                canvas,
                "KULLANIM DISI (SKIP)",
                (w // 2 - 190, h // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.1,
                (0, 140, 255),
                3,
            )

    if hover_xy is not None:
        hx, hy = hover_xy
        cv2.line(canvas, (hx, 0), (hx, h), (0, 220, 220), 1)
        cv2.line(canvas, (0, hy), (w, hy), (0, 220, 220), 1)

    cv2.rectangle(canvas, (0, 0), (w, 64), (20, 20, 20), -1)
    header = f"[{index + 1}/{total}] Tamamlanan: {labeled_count}/{total} | {item.session_id} / {item.abs_path.name}"
    controls = "Sol Tik: Hedef (x,y) | K: Yol/Hedef Yok | S: Bozuk/Skip | Z: Onceki | D: Sonraki | N: Etiketsize Git | G: Rehber | Q: Cikis"
    cv2.putText(canvas, header, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)
    cv2.putText(canvas, controls, (12, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (180, 220, 255), 1)

    badge_text = f"OTURUM: {item.session_id}"
    (tw, th), _ = cv2.getTextSize(badge_text, cv2.FONT_HERSHEY_SIMPLEX, 0.85, 2)
    cv2.rectangle(canvas, (12, 74), (12 + tw + 24, 74 + th + 20), (15, 15, 15), -1)
    cv2.rectangle(canvas, (12, 74), (12 + tw + 24, 74 + th + 20), (0, 215, 255), 2)
    cv2.putText(canvas, badge_text, (24, 74 + th + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 235, 255), 2)
    return canvas


def next_unlabeled_index(samples: List[SampleItem], records: Dict[str, Annotation], start: int) -> int:
    """Return the first index >= start (wrapping around once) not yet in records, or len(samples)."""
    nxt = next((i for i in range(start, len(samples)) if samples[i].rel_path not in records), None)
    if nxt is not None:
        return nxt
    return next((i for i in range(0, min(start, len(samples))) if samples[i].rel_path not in records), len(samples))


def parse_frame_filters(specs: List[str]) -> set[Tuple[str, str]]:
    """Parse 'session_id:start-end' or 'session_id:frame_num' specs into (session_id, filename) pairs."""
    targets: set[Tuple[str, str]] = set()
    for spec in specs:
        if ":" not in spec:
            raise ValueError(f"Gecersiz --frames formati '{spec}' (beklenen: session_id:baslangic-bitis).")
        sess, part = spec.split(":", 1)
        m = re.fullmatch(r"(\d+)-(\d+)", part.strip())
        if m:
            lo, hi = int(m.group(1)), int(m.group(2))
            for num in range(min(lo, hi), max(lo, hi) + 1):
                targets.add((sess, f"frame_{num:06d}.jpg"))
        elif part.strip().isdigit():
            targets.add((sess, f"frame_{int(part.strip()):06d}.jpg"))
        else:
            targets.add((sess, part.strip()))
    return targets


def run_labeler(
    raw_dir: Path,
    csv_path: Path,
    review_all: bool,
    session_filters: Optional[List[str]],
    frame_filters: Optional[List[str]] = None,
) -> None:
    """Run the interactive OpenCV labeling loop."""
    project_root = Path.cwd().resolve()
    raw_dir = raw_dir.resolve()
    csv_path = csv_path.resolve()
    all_samples = discover_images(raw_dir, project_root)
    if not all_samples:
        print(f"Goruntu bulunamadi: {raw_dir}")
        return

    if frame_filters:
        wanted = parse_frame_filters(frame_filters)
        samples = [s for s in all_samples if (s.session_id, s.abs_path.name) in wanted]
        if not samples:
            print(f"Belirtilen kareler bulunamadi: {frame_filters}")
            return
        review_all = True
    elif session_filters:
        allowed = set(session_filters)
        samples = [s for s in all_samples if s.session_id in allowed]
        if not samples:
            print(f"Belirtilen oturum(lar) bulunamadi: {session_filters}")
            return
    else:
        samples = all_samples

    records = load_annotations(csv_path)

    if review_all:
        idx = 0
    else:
        idx = next_unlabeled_index(samples, records, 0)
        if idx == len(samples):
            print(f"Tum {len(samples)} goruntu zaten etiketlenmis. Tekrar gozden gecirmek icin --review kullanin.")
            return

    window_name = "Serit Takibi Hedef Nokta Etiketleyici"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1280, 720)

    state: Dict[str, object] = {
        "hover": None,
        "clicked": None,
        "show_grid": True,
    }

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event == cv2.EVENT_MOUSEMOVE:
            state["hover"] = (x, y)
        elif event == cv2.EVENT_LBUTTONDOWN:
            state["clicked"] = (x, y)

    cv2.setMouseCallback(window_name, on_mouse)

    while 0 <= idx < len(samples):
        item = samples[idx]
        image = cv2.imread(str(item.abs_path))
        if image is None:
            print(f"Okunamadi, atlaniyor: {item.abs_path}")
            idx += 1
            continue

        h, w = image.shape[:2]
        state["clicked"] = None

        while True:
            display = draw_overlay(
                image=image,
                item=item,
                index=idx,
                total=len(samples),
                labeled_count=len(records),
                existing=records.get(item.rel_path),
                hover_xy=state["hover"],  # type: ignore[arg-type]
                show_grid=bool(state["show_grid"]),
            )
            cv2.imshow(window_name, display)
            key = cv2.waitKey(20) & 0xFF

            if state["clicked"] is not None:
                cx, cy = state["clicked"]  # type: ignore[misc]
                was_existing = item.rel_path in records
                records[item.rel_path] = Annotation(
                    image_path=item.rel_path,
                    session_id=item.session_id,
                    x=int(cx),
                    y=int(cy),
                    width=w,
                    height=h,
                    status="ok",
                )
                save_annotations(csv_path, records, all_samples)
                idx = idx + 1 if (review_all or was_existing) else next_unlabeled_index(samples, records, idx + 1)
                break

            if key in (ord("q"), ord("Q"), 27):  # Q or ESC
                cv2.destroyAllWindows()
                print(f"Kaydedildi ve cikildi. Toplam kayit: {len(records)}/{len(samples)} -> {csv_path}")
                return
            if key in (ord("k"), ord("K")):
                was_existing = item.rel_path in records
                records[item.rel_path] = Annotation(
                    image_path=item.rel_path,
                    session_id=item.session_id,
                    x=-1,
                    y=-1,
                    width=w,
                    height=h,
                    status="no_target",
                )
                save_annotations(csv_path, records, all_samples)
                idx = idx + 1 if (review_all or was_existing) else next_unlabeled_index(samples, records, idx + 1)
                break
            if key in (ord("s"), ord("S")):
                was_existing = item.rel_path in records
                records[item.rel_path] = Annotation(
                    image_path=item.rel_path,
                    session_id=item.session_id,
                    x=-1,
                    y=-1,
                    width=w,
                    height=h,
                    status="skip",
                )
                save_annotations(csv_path, records, all_samples)
                idx = idx + 1 if (review_all or was_existing) else next_unlabeled_index(samples, records, idx + 1)
                break
            if key in (ord("z"), ord("Z"), 8):  # Z or Backspace
                idx = max(0, idx - 1)
                break
            if key in (ord("d"), ord("D")):
                idx = min(len(samples) - 1, idx + 1)
                break
            if key in (ord("n"), ord("N")):
                idx = min(len(samples) - 1, next_unlabeled_index(samples, records, 0))
                break
            if key in (ord("g"), ord("G")):
                state["show_grid"] = not bool(state["show_grid"])

    cv2.destroyAllWindows()
    print(f"Etiketleme tamamlandi! Toplam kayit: {len(records)}/{len(samples)} -> {csv_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Serit takibi (x, y) hedef nokta etiketleme araci.")
    parser.add_argument("--track-version", type=str, default=None, help="Pist surumu (orn: track_v2).")
    parser.add_argument("--raw-dir", type=Path, default=None, help="Ham goruntu klasoru.")
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=None,
        help="Cikti CSV dosyasi.",
    )
    parser.add_argument("--review", action="store_true", help="Tum goruntuleri bastan gozden gecir.")
    parser.add_argument("--session", nargs="+", default=None, help="Yalniz belirtilen oturum(lar)i ac.")
    parser.add_argument(
        "--frames",
        nargs="+",
        default=None,
        help="Yalniz belirtilen kare araligini ac (orn: v2_aydinlik_elle_01:325-340).",
    )
    args = parser.parse_args()

    if args.raw_dir is None:
        args.raw_dir = Path("data/lane") / args.track_version / "raw" if args.track_version else Path("data/lane/raw")
    if args.output_csv is None:
        args.output_csv = (
            Path("data/lane") / args.track_version / "annotations" / "etiketler.csv"
            if args.track_version
            else Path("data/lane/annotations/etiketler.csv")
        )

    run_labeler(args.raw_dir, args.output_csv, args.review, args.session, args.frames)


if __name__ == "__main__":
    main()
