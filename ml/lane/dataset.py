"""PyTorch Dataset for lane-tracking target-point (x, y) regression."""

from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


class LaneTargetDataset(Dataset):
    """Loads lane images and normalized (x, y) target coordinates from a split CSV."""

    def __init__(
        self,
        csv_path: Path,
        img_width: int = 160,
        img_height: int = 90,
        crop_top_frac: float = 0.15,
        augment: bool = False,
        aug_profile: str = "basic",
    ) -> None:
        self.img_width = img_width
        self.img_height = img_height
        self.crop_top_frac = crop_top_frac
        self.augment = augment
        if aug_profile not in ("none", "basic", "heavy"):
            raise ValueError(f"Gecersiz aug_profile: {aug_profile}")
        self.aug_profile = aug_profile

        with csv_path.open("r", newline="", encoding="utf-8") as f:
            self.rows: List[Dict[str, str]] = list(csv.DictReader(f))

        self._samples: List[Tuple[np.ndarray, float, float, float, Dict[str, object]]] = []
        for row in self.rows:
            status = row.get("status", "ok")
            if status == "skip":
                raise ValueError(f"'skip' durumu egitim setinde bulunamaz: {row['image_path']}")
            if status not in ("ok", "no_target"):
                raise ValueError(f"Gecersiz etiket durumu '{status}': {row['image_path']}")

            bgr = cv2.imread(row["image_path"])
            if bgr is None:
                raise FileNotFoundError(f"Goruntu okunamadi: {row['image_path']}")

            orig_h, orig_w = bgr.shape[:2]
            crop_top_px = int(round(orig_h * self.crop_top_frac))
            if crop_top_px > 0:
                bgr = bgr[crop_top_px:, :]

            if status == "ok":
                x_px = float(row["x"])
                y_px = float(row["y"])
                x_norm = float(np.clip(x_px / float(orig_w), 0.0, 1.0))
                y_norm = float(np.clip((y_px - crop_top_px) / float(orig_h - crop_top_px), 0.0, 1.0))
                is_valid = 1.0
            else:
                x_px = -1.0
                y_px = -1.0
                x_norm = 0.5
                y_norm = 0.5
                is_valid = 0.0

            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, (self.img_width, self.img_height), interpolation=cv2.INTER_AREA)
            meta: Dict[str, object] = {
                "image_path": row["image_path"],
                "session_id": row["session_id"],
                "status": status,
                "orig_x": x_px,
                "orig_y": y_px,
                "orig_w": orig_w,
                "orig_h": orig_h,
            }
            self._samples.append((resized, x_norm, y_norm, is_valid, meta))

    def __len__(self) -> int:
        return len(self._samples)

    def _apply_augmentations(
        self, img: np.ndarray, x_norm: float, y_norm: float
    ) -> Tuple[np.ndarray, float, float]:
        """Apply train-only augmentations according to aug_profile ('none', 'basic', 'heavy')."""
        if self.aug_profile == "none":
            return img, x_norm, y_norm

        h, w = img.shape[:2]

        if random.random() < 0.5:
            img = cv2.flip(img, 1)
            x_norm = 1.0 - x_norm

        if self.aug_profile == "heavy" and random.random() < 0.65:
            angle = random.uniform(-8.0, 8.0)
            tx = random.uniform(-0.12, 0.12) * w
            ty = random.uniform(-0.04, 0.04) * h
            mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, 1.0)
            mat[0, 2] += tx
            mat[1, 2] += ty
            img = cv2.warpAffine(
                img,
                mat,
                (w, h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
            px = x_norm * w
            py = y_norm * h
            new_x = mat[0, 0] * px + mat[0, 1] * py + mat[0, 2]
            new_y = mat[1, 0] * px + mat[1, 1] * py + mat[1, 2]
            x_norm = float(np.clip(new_x / w, 0.0, 1.0))
            y_norm = float(np.clip(new_y / h, 0.0, 1.0))

        if random.random() < 0.7:
            alpha = random.uniform(0.75, 1.25) if self.aug_profile == "heavy" else random.uniform(0.85, 1.15)
            beta = random.uniform(-35.0, 35.0) if self.aug_profile == "heavy" else random.uniform(-20.0, 20.0)
            img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        if self.aug_profile == "heavy" and random.random() < 0.35:
            x1 = random.randint(0, w - 1)
            x2 = random.randint(0, w - 1)
            poly = np.array([[x1, 0], [x2, h], [w, h], [w, 0]], dtype=np.int32)
            if random.random() < 0.5:
                poly = np.array([[0, 0], [0, h], [x2, h], [x1, 0]], dtype=np.int32)
            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(mask, [poly], 1)
            shadow_factor = random.uniform(0.55, 0.80)
            img_f = img.astype(np.float32)
            img_f[mask == 1] *= shadow_factor
            img = np.clip(img_f, 0, 255).astype(np.uint8)

        if self.aug_profile == "heavy" and random.random() < 0.30:
            cw = random.randint(max(4, int(w * 0.10)), max(6, int(w * 0.22)))
            ch = random.randint(max(4, int(h * 0.10)), max(6, int(h * 0.25)))
            cx = random.randint(0, max(0, w - cw))
            cy = random.randint(0, max(0, h - ch))
            fill_val = int(np.mean(img))
            img[cy : cy + ch, cx : cx + cw] = fill_val

        if random.random() < 0.2:
            img = cv2.GaussianBlur(img, (3, 3), 0)

        return img, x_norm, y_norm

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, object]]:
        img, x_norm, y_norm, is_valid, meta = self._samples[idx]
        if self.augment:
            img, aug_x, aug_y = self._apply_augmentations(img.copy(), x_norm, y_norm)
            if is_valid > 0.5:
                x_norm, y_norm = aug_x, aug_y

        tensor = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        target = torch.tensor([x_norm, y_norm, is_valid], dtype=torch.float32)
        return tensor, target, meta
