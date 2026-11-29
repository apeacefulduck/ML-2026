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
    ) -> None:
        self.img_width = img_width
        self.img_height = img_height
        self.crop_top_frac = crop_top_frac
        self.augment = augment

        with csv_path.open("r", newline="", encoding="utf-8") as f:
            self.rows: List[Dict[str, str]] = list(csv.DictReader(f))

        self._samples: List[Tuple[np.ndarray, float, float, Dict[str, object]]] = []
        for row in self.rows:
            bgr = cv2.imread(row["image_path"])
            if bgr is None:
                raise FileNotFoundError(f"Goruntu okunamadi: {row['image_path']}")

            orig_h, orig_w = bgr.shape[:2]
            crop_top_px = int(round(orig_h * self.crop_top_frac))
            if crop_top_px > 0:
                bgr = bgr[crop_top_px:, :]

            x_px = float(row["x"])
            y_px = float(row["y"])
            x_norm = float(np.clip(x_px / float(orig_w), 0.0, 1.0))
            y_norm = float(np.clip((y_px - crop_top_px) / float(orig_h - crop_top_px), 0.0, 1.0))

            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, (self.img_width, self.img_height), interpolation=cv2.INTER_AREA)
            meta: Dict[str, object] = {
                "image_path": row["image_path"],
                "session_id": row["session_id"],
                "orig_x": x_px,
                "orig_y": y_px,
                "orig_w": orig_w,
                "orig_h": orig_h,
            }
            self._samples.append((resized, x_norm, y_norm, meta))

    def __len__(self) -> int:
        return len(self._samples)

    def _apply_augmentations(self, img: np.ndarray, x_norm: float) -> Tuple[np.ndarray, float]:
        """Apply train-only photometric and horizontal-flip augmentations."""
        if random.random() < 0.5:
            img = cv2.flip(img, 1)
            x_norm = 1.0 - x_norm

        if random.random() < 0.7:
            alpha = random.uniform(0.85, 1.15)  # contrast
            beta = random.uniform(-25.0, 25.0)  # brightness
            img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        if random.random() < 0.2:
            img = cv2.GaussianBlur(img, (3, 3), 0)

        return img, x_norm

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, object]]:
        img, x_norm, y_norm, meta = self._samples[idx]
        if self.augment:
            img, x_norm = self._apply_augmentations(img.copy(), x_norm)

        tensor = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        target = torch.tensor([x_norm, y_norm], dtype=torch.float32)
        return tensor, target, meta
