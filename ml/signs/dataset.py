"""COCO dataset loader for SignCNN preserving negative images and applying safe train-only augmentations."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from ml.signs.preprocess import boxes_orig_to_input, letterbox_resize


def apply_train_augmentations(img_bgr: np.ndarray, rng: random.Random) -> np.ndarray:
    """Mild lighting, contrast, and motion blur augmentations. NEVER horizontal flip (no text mirroring)."""
    out = img_bgr

    # 1. Mild brightness & contrast jitter (p=0.7)
    if rng.random() < 0.7:
        alpha = rng.uniform(0.82, 1.18)  # contrast
        beta = rng.uniform(-20.0, 20.0)  # brightness
        out = cv2.convertScaleAbs(out, alpha=alpha, beta=beta)

    # 2. Mild HSV saturation/value jitter (p=0.5)
    if rng.random() < 0.5:
        hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * rng.uniform(0.85, 1.15), 0, 255)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] * rng.uniform(0.88, 1.12), 0, 255)
        out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    # 3. Mild motion blur (p=0.25)
    if rng.random() < 0.25:
        ksize = rng.choice([3, 5])
        kernel = np.zeros((ksize, ksize), dtype=np.float32)
        if rng.random() < 0.5:
            kernel[ksize // 2, :] = 1.0 / ksize  # horizontal motion blur
        else:
            kernel[:, ksize // 2] = 1.0 / ksize  # vertical motion blur
        out = cv2.filter2D(out, -1, kernel)

    return out


class SignCocoDataset(Dataset):
    """Loads COCO annotations for a split directory, preserving box-free negative frames."""

    def __init__(
        self,
        split_dir: Path,
        input_w: int = 384,
        input_h: int = 216,
        class_names: tuple[str, ...] = ("stop",),
        augment: bool = False,
        cache_in_ram: bool = True,
        seed: int = 42,
    ) -> None:
        self.split_dir = Path(split_dir)
        self.input_w = int(input_w)
        self.input_h = int(input_h)
        self.class_names = tuple(class_names)
        self.augment = bool(augment)
        self.cache_in_ram = bool(cache_in_ram)
        self.rng = random.Random(seed)

        ann_path = self.split_dir / "coco_annotations.json"
        if not ann_path.exists():
            raise FileNotFoundError(f"COCO annotations not found: {ann_path}")

        coco = json.loads(ann_path.read_text(encoding="utf-8"))
        cat_id_to_cls: dict[int, int] = {}
        name_to_idx = {name: idx for idx, name in enumerate(self.class_names)}
        for cat in coco.get("categories", []):
            cname = str(cat["name"]).strip().lower()
            if cname in name_to_idx:
                cat_id_to_cls[int(cat["id"])] = name_to_idx[cname]

        anns_by_img: dict[int, list[dict]] = defaultdict(list)
        for ann in coco.get("annotations", []):
            cid = int(ann["category_id"])
            if cid in cat_id_to_cls:
                anns_by_img[int(ann["image_id"])].append(ann)

        self.samples: list[dict] = []
        for img in coco.get("images", []):
            img_id = int(img["id"])
            rel_file = str(img["file_name"]).replace("\\", "/")
            img_path = self.split_dir / rel_file
            if not img_path.exists():
                raise FileNotFoundError(f"Missing dataset image: {img_path}")

            boxes_orig = []
            labels = []
            for ann in anns_by_img.get(img_id, []):
                x, y, bw, bh = [float(v) for v in ann["bbox"]]
                if bw <= 0 or bh <= 0:
                    continue
                boxes_orig.append([x, y, x + bw, y + bh])
                labels.append(cat_id_to_cls[int(ann["category_id"])])

            self.samples.append(
                {
                    "image_id": img_id,
                    "file_name": rel_file,
                    "img_path": img_path,
                    "orig_w": int(img["width"]),
                    "orig_h": int(img["height"]),
                    "session_id": str(img.get("session_id", "")),
                    "boxes_orig": np.array(boxes_orig, dtype=np.float32).reshape(-1, 4),
                    "labels": np.array(labels, dtype=np.int64),
                }
            )

        self._cache: dict[int, tuple[np.ndarray, dict]] = {}
        if self.cache_in_ram:
            for idx, s in enumerate(self.samples):
                im = cv2.imread(str(s["img_path"]))
                if im is None:
                    raise RuntimeError(f"Failed to read image: {s['img_path']}")
                resized, meta = letterbox_resize(im, target_w=self.input_w, target_h=self.input_h)
                self._cache[idx] = (resized, meta)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, dict]:
        s = self.samples[idx]
        if idx in self._cache:
            resized_bgr, meta = self._cache[idx]
            img_bgr = resized_bgr.copy() if self.augment else resized_bgr
        else:
            im = cv2.imread(str(s["img_path"]))
            if im is None:
                raise RuntimeError(f"Failed to read image: {s['img_path']}")
            img_bgr, meta = letterbox_resize(im, target_w=self.input_w, target_h=self.input_h)

        if self.augment:
            img_bgr = apply_train_augmentations(img_bgr, self.rng)

        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_tensor = torch.from_numpy(rgb).permute(2, 0, 1).contiguous().float().div_(255.0)

        boxes_in = boxes_orig_to_input(s["boxes_orig"], meta)
        target = {
            "boxes": torch.from_numpy(boxes_in),
            "boxes_orig": torch.from_numpy(s["boxes_orig"].copy()),
            "labels": torch.from_numpy(s["labels"].copy()),
            "image_id": s["image_id"],
            "file_name": s["file_name"],
            "session_id": s["session_id"],
            "meta": meta,
        }
        return img_tensor, target


def collate_sign_batch(batch: list[tuple[torch.Tensor, dict]]) -> tuple[torch.Tensor, list[dict]]:
    images = torch.stack([item[0] for item in batch], dim=0)
    targets = [item[1] for item in batch]
    return images, targets


class SignYoloDataset(Dataset):
    """Loads YOLO-format detection splits (data.yaml), preserving empty label files as valid negatives."""

    def __init__(
        self,
        data_root: Path,
        split_rel: str,
        input_w: int = 512,
        input_h: int = 288,
        class_names: tuple[str, ...] = ("crosswalk",),
        augment: bool = False,
        allow_hflip: bool = False,
        cache_in_ram: bool = True,
        seed: int = 42,
    ) -> None:
        self.data_root = Path(data_root)
        self.img_dir = (self.data_root / split_rel).resolve()
        # Standard YOLO layout: images/<split> <-> labels/<split>
        parts = Path(split_rel).parts
        if parts and parts[0].lower() == "images":
            lbl_rel = Path("labels", *parts[1:])
        else:
            lbl_rel = Path("labels") / split_rel
        self.lbl_dir = (self.data_root / lbl_rel).resolve()

        if not self.img_dir.exists():
            raise FileNotFoundError(f"YOLO image directory not found: {self.img_dir}")
        if not self.lbl_dir.exists():
            raise FileNotFoundError(f"YOLO label directory not found: {self.lbl_dir}")

        self.input_w = int(input_w)
        self.input_h = int(input_h)
        self.class_names = tuple(class_names)
        self.augment = bool(augment)
        self.allow_hflip = bool(allow_hflip)
        self.cache_in_ram = bool(cache_in_ram)
        self.rng = random.Random(seed)

        img_exts = {".jpg", ".jpeg", ".png", ".bmp"}
        img_paths = sorted([p for p in self.img_dir.iterdir() if p.is_file() and p.suffix.lower() in img_exts])
        if not img_paths:
            raise RuntimeError(f"No images found in {self.img_dir}")

        self.samples: list[dict] = []
        self._cache: dict[int, tuple[np.ndarray, dict]] = {}

        for idx, img_path in enumerate(img_paths):
            im = cv2.imread(str(img_path))
            if im is None:
                raise RuntimeError(f"Failed to read image: {img_path}")
            orig_h, orig_w = im.shape[:2]

            lbl_path = self.lbl_dir / f"{img_path.stem}.txt"
            boxes_orig = []
            labels = []
            if lbl_path.exists():
                for raw_line in lbl_path.read_text(encoding="utf-8").splitlines():
                    line = raw_line.strip()
                    if not line:
                        continue
                    toks = line.split()
                    if len(toks) < 5:
                        continue
                    cid = int(toks[0])
                    if cid < 0 or cid >= len(self.class_names):
                        continue
                    cx, cy, bw, bh = [float(v) for v in toks[1:5]]
                    if bw <= 0.0 or bh <= 0.0:
                        continue
                    x1 = max(0.0, (cx - 0.5 * bw) * orig_w)
                    y1 = max(0.0, (cy - 0.5 * bh) * orig_h)
                    x2 = min(float(orig_w), (cx + 0.5 * bw) * orig_w)
                    y2 = min(float(orig_h), (cy + 0.5 * bh) * orig_h)
                    if x2 - x1 <= 1.0 or y2 - y1 <= 1.0:
                        continue
                    boxes_orig.append([x1, y1, x2, y2])
                    labels.append(cid)

            self.samples.append(
                {
                    "image_id": idx + 1,
                    "file_name": img_path.name,
                    "img_path": img_path,
                    "orig_w": int(orig_w),
                    "orig_h": int(orig_h),
                    "session_id": "",
                    "boxes_orig": np.array(boxes_orig, dtype=np.float32).reshape(-1, 4),
                    "labels": np.array(labels, dtype=np.int64),
                }
            )
            if self.cache_in_ram:
                resized, meta = letterbox_resize(im, target_w=self.input_w, target_h=self.input_h)
                self._cache[idx] = (resized, meta)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, dict]:
        s = self.samples[idx]
        if idx in self._cache:
            resized_bgr, meta = self._cache[idx]
            img_bgr = resized_bgr.copy() if self.augment else resized_bgr
        else:
            im = cv2.imread(str(s["img_path"]))
            if im is None:
                raise RuntimeError(f"Failed to read image: {s['img_path']}")
            img_bgr, meta = letterbox_resize(im, target_w=self.input_w, target_h=self.input_h)

        boxes_orig = s["boxes_orig"].copy()
        if self.augment:
            if self.allow_hflip and self.rng.random() < 0.5:
                img_bgr = cv2.flip(img_bgr, 1)
                if boxes_orig.shape[0] > 0:
                    w_orig = float(s["orig_w"])
                    x1_new = w_orig - boxes_orig[:, 2]
                    x2_new = w_orig - boxes_orig[:, 0]
                    boxes_orig[:, 0] = np.clip(x1_new, 0.0, w_orig)
                    boxes_orig[:, 2] = np.clip(x2_new, 0.0, w_orig)
            img_bgr = apply_train_augmentations(img_bgr, self.rng)

        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_tensor = torch.from_numpy(rgb).permute(2, 0, 1).contiguous().float().div_(255.0)

        boxes_in = boxes_orig_to_input(boxes_orig, meta)
        target = {
            "boxes": torch.from_numpy(boxes_in),
            "boxes_orig": torch.from_numpy(boxes_orig),
            "labels": torch.from_numpy(s["labels"].copy()),
            "image_id": s["image_id"],
            "file_name": s["file_name"],
            "session_id": s["session_id"],
            "meta": meta,
        }
        return img_tensor, target
