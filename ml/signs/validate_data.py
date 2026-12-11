"""Validate STOP_v1 COCO dataset integrity, SHA256, session separation, and bbox bounds."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_edge_clipped(bbox: list[float], w: int, h: int, margin: float = 3.0) -> tuple[bool, list[str]]:
    x, y, bw, bh = bbox
    edges = []
    if x <= margin:
        edges.append("left")
    if y <= margin:
        edges.append("top")
    if x + bw >= w - margin:
        edges.append("right")
    if y + bh >= h - margin:
        edges.append("bottom")
    return (len(edges) > 0, edges)


def validate_dataset(dataset_root: Path, out_json: Path | None = None, preview_dir: Path | None = None) -> dict:
    manifest_path = dataset_root / "manifest.csv"
    if not manifest_path.exists():
        raise FileNotFoundError(f"manifest.csv not found: {manifest_path}")

    manifest_rows = []
    with manifest_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            manifest_rows.append(row)

    manifest_by_key: dict[tuple[str, str], dict] = {}
    for row in manifest_rows:
        key = (row["split"], row["file"].replace("\\", "/"))
        manifest_by_key[key] = row

    errors: list[str] = []
    split_sessions: dict[str, set[str]] = {}
    split_stats: dict[str, dict] = {}

    for split in ("train", "val", "test"):
        split_dir = dataset_root / split
        ann_path = split_dir / "coco_annotations.json"
        if not ann_path.exists():
            errors.append(f"Missing {ann_path}")
            continue

        coco = json.loads(ann_path.read_text(encoding="utf-8"))
        cats = coco.get("categories", [])
        if len(cats) != 1 or cats[0].get("id") != 1 or cats[0].get("name") != "stop":
            errors.append(f"{split}: unexpected categories {cats}")

        anns_by_img: dict[int, list[dict]] = defaultdict(list)
        for ann in coco.get("annotations", []):
            anns_by_img[int(ann["image_id"])].append(ann)

        sessions = set()
        session_counts = Counter()
        pos_imgs = 0
        neg_imgs = 0
        sha_ok = 0
        sha_mismatch = 0
        dim_ok = 0
        dim_mismatch = 0
        bbox_ok = 0
        bbox_bad = 0
        edge_clipped_count = 0
        widths, heights, areas, ratios = [], [], [], []
        edge_clipped_examples = []

        for img in coco.get("images", []):
            img_id = int(img["id"])
            rel_file = img["file_name"].replace("\\", "/")
            img_path = split_dir / rel_file
            sess = img.get("session_id") or rel_file.split("/")[1]
            sessions.add(sess)
            session_counts[sess] += 1

            if not img_path.exists():
                errors.append(f"{split}: missing image {img_path}")
                continue

            # SHA256 verification against manifest.csv
            mrow = manifest_by_key.get((split, rel_file))
            if mrow is None:
                errors.append(f"{split}: missing manifest entry for {rel_file}")
                sha_mismatch += 1
            else:
                actual_sha = sha256_file(img_path)
                if actual_sha == mrow["sha256"]:
                    sha_ok += 1
                else:
                    sha_mismatch += 1
                    errors.append(f"{split}: sha256 mismatch for {rel_file}")

            # Verify actual image dimensions
            im = cv2.imread(str(img_path))
            if im is None:
                errors.append(f"{split}: unreadable image {img_path}")
                dim_mismatch += 1
                continue
            ih, iw = im.shape[:2]
            if iw == int(img["width"]) and ih == int(img["height"]):
                dim_ok += 1
            else:
                dim_mismatch += 1
                errors.append(f"{split}: dim mismatch {rel_file}: actual {iw}x{ih} vs json {img['width']}x{img['height']}")

            anns = anns_by_img.get(img_id, [])
            if len(anns) == 0:
                neg_imgs += 1
            else:
                pos_imgs += 1
                for ann in anns:
                    if int(ann["category_id"]) != 1:
                        errors.append(f"{split}: bad category_id {ann['category_id']} in img {img_id}")
                    x, y, bw, bh = [float(v) for v in ann["bbox"]]
                    if x < -1e-3 or y < -1e-3 or bw <= 0 or bh <= 0 or x + bw > iw + 1e-2 or y + bh > ih + 1e-2:
                        bbox_bad += 1
                        errors.append(f"{split}: out-of-bounds bbox {ann['bbox']} in {rel_file} ({iw}x{ih})")
                    else:
                        bbox_ok += 1
                    widths.append(bw)
                    heights.append(bh)
                    areas.append(bw * bh)
                    ratios.append(bw / max(bh, 1e-6))
                    clipped, edges = is_edge_clipped([x, y, bw, bh], iw, ih, margin=3.0)
                    if clipped:
                        edge_clipped_count += 1
                        edge_clipped_examples.append(
                            {
                                "image_id": img_id,
                                "file": rel_file,
                                "bbox": [round(x, 2), round(y, 2), round(bw, 2), round(bh, 2)],
                                "edges": edges,
                            }
                        )

        split_sessions[split] = sessions
        split_stats[split] = {
            "total_images": len(coco.get("images", [])),
            "positive_images": pos_imgs,
            "negative_images": neg_imgs,
            "total_boxes": sum(len(v) for v in anns_by_img.values()),
            "sha256_ok": sha_ok,
            "sha256_mismatch": sha_mismatch,
            "dim_ok": dim_ok,
            "dim_mismatch": dim_mismatch,
            "bbox_ok": bbox_ok,
            "bbox_bad": bbox_bad,
            "edge_clipped_boxes_margin3px": edge_clipped_count,
            "sessions": dict(sorted(session_counts.items())),
            "bbox_width_px": {
                "min": round(float(np.min(widths)), 2),
                "median": round(float(np.median(widths)), 2),
                "max": round(float(np.max(widths)), 2),
            } if widths else {},
            "bbox_height_px": {
                "min": round(float(np.min(heights)), 2),
                "median": round(float(np.median(heights)), 2),
                "max": round(float(np.max(heights)), 2),
            } if heights else {},
            "bbox_aspect_w_over_h": {
                "min": round(float(np.min(ratios)), 3),
                "median": round(float(np.median(ratios)), 3),
                "max": round(float(np.max(ratios)), 3),
            } if ratios else {},
            "edge_clipped_examples": edge_clipped_examples[:15],
        }

    # Check session overlap across splits
    overlaps = {
        "train_val": sorted(split_sessions["train"] & split_sessions["val"]),
        "train_test": sorted(split_sessions["train"] & split_sessions["test"]),
        "val_test": sorted(split_sessions["val"] & split_sessions["test"]),
    }
    for pair, ov in overlaps.items():
        if ov:
            errors.append(f"Session overlap in {pair}: {ov}")

    report = {
        "dataset_root": str(dataset_root),
        "manifest_rows": len(manifest_rows),
        "session_overlaps": overlaps,
        "splits": split_stats,
        "error_count": len(errors),
        "errors": errors[:50],
    }

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Save visual montage of sample train/val/test images with GT boxes
    if preview_dir is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)
        for split in ("train", "val", "test"):
            split_dir = dataset_root / split
            coco = json.loads((split_dir / "coco_annotations.json").read_text(encoding="utf-8"))
            anns_by_img = defaultdict(list)
            for ann in coco["annotations"]:
                anns_by_img[int(ann["image_id"])].append(ann)

            # Pick 4 positives (2 normal, 2 edge-clipped if available) + 2 negatives
            pos_normal, pos_clip, negs = [], [], []
            for img in coco["images"]:
                anns = anns_by_img.get(int(img["id"]), [])
                if not anns:
                    negs.append((img, anns))
                else:
                    clipped, _ = is_edge_clipped(anns[0]["bbox"], img["width"], img["height"])
                    if clipped:
                        pos_clip.append((img, anns))
                    else:
                        pos_normal.append((img, anns))

            chosen = pos_normal[:2] + pos_clip[:2] + negs[:2]
            tiles = []
            tw, th = 384, 216
            for img, anns in chosen:
                im = cv2.imread(str(split_dir / img["file_name"]))
                im = cv2.resize(im, (tw, th), interpolation=cv2.INTER_AREA)
                sx, sy = tw / img["width"], th / img["height"]
                for ann in anns:
                    x, y, bw, bh = ann["bbox"]
                    x1, y1 = int(round(x * sx)), int(round(y * sy))
                    x2, y2 = int(round((x + bw) * sx)), int(round((y + bh) * sy))
                    cv2.rectangle(im, (x1, y1), (x2, y2), (0, 255, 0), 2)
                tag = f"{split} | {'STOP' if anns else 'NEG'} | {Path(img['file_name']).name}"
                cv2.rectangle(im, (0, 0), (tw, 20), (0, 0, 0), -1)
                cv2.putText(im, tag, (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
                tiles.append(im)
            if len(tiles) == 6:
                row1 = np.hstack(tiles[:3])
                row2 = np.hstack(tiles[3:6])
                grid = np.vstack([row1, row2])
                cv2.imwrite(str(preview_dir / f"gt_preview_{split}.jpg"), grid)

    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--preview-dir", type=Path, default=None)
    args = parser.parse_args()
    rep = validate_dataset(args.data_root, args.out_json, args.preview_dir)
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    if rep["error_count"] > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
