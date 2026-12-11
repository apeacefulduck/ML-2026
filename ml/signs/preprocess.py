"""Preprocessing and exact coordinate transforms for SignCNN (no top-crop)."""

from __future__ import annotations

import cv2
import numpy as np
import torch


def letterbox_resize(
    img_bgr: np.ndarray,
    target_w: int = 384,
    target_h: int = 216,
    pad_value: int = 114,
) -> tuple[np.ndarray, dict]:
    """Resize preserving aspect ratio and pad to (target_h, target_w).

    For 1280x720 -> 384x216 (exact 16:9), scale=0.3 and pad_x=pad_y=0.
    """
    orig_h, orig_w = img_bgr.shape[:2]
    scale = min(target_w / orig_w, target_h / orig_h)
    new_w = int(round(orig_w * scale))
    new_h = int(round(orig_h * scale))

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(img_bgr, (new_w, new_h), interpolation=interp)

    pad_w = target_w - new_w
    pad_h = target_h - new_h
    pad_x = pad_w // 2
    pad_y = pad_h // 2

    if pad_w > 0 or pad_h > 0:
        canvas = np.full((target_h, target_w, 3), pad_value, dtype=np.uint8)
        canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized
        out_img = canvas
    else:
        out_img = resized

    meta = {
        "orig_w": int(orig_w),
        "orig_h": int(orig_h),
        "target_w": int(target_w),
        "target_h": int(target_h),
        "scale": float(scale),
        "pad_x": int(pad_x),
        "pad_y": int(pad_y),
    }
    return out_img, meta


def boxes_orig_to_input(boxes_xyxy: np.ndarray, meta: dict) -> np.ndarray:
    """Transform [N, 4] xyxy boxes from original image coords to padded input coords."""
    if boxes_xyxy.size == 0:
        return np.zeros((0, 4), dtype=np.float32)
    out = boxes_xyxy.astype(np.float32).copy()
    scale = meta["scale"]
    out[:, [0, 2]] = out[:, [0, 2]] * scale + meta["pad_x"]
    out[:, [1, 3]] = out[:, [1, 3]] * scale + meta["pad_y"]
    out[:, [0, 2]] = np.clip(out[:, [0, 2]], 0.0, float(meta["target_w"]))
    out[:, [1, 3]] = np.clip(out[:, [1, 3]], 0.0, float(meta["target_h"]))
    return out


def boxes_input_to_orig(boxes_xyxy: np.ndarray, meta: dict) -> np.ndarray:
    """Inverse transform [N, 4] xyxy boxes from padded input coords back to original image coords."""
    if boxes_xyxy.size == 0:
        return np.zeros((0, 4), dtype=np.float32)
    out = boxes_xyxy.astype(np.float32).copy()
    scale = meta["scale"]
    out[:, [0, 2]] = (out[:, [0, 2]] - meta["pad_x"]) / scale
    out[:, [1, 3]] = (out[:, [1, 3]] - meta["pad_y"]) / scale
    out[:, [0, 2]] = np.clip(out[:, [0, 2]], 0.0, float(meta["orig_w"]))
    out[:, [1, 3]] = np.clip(out[:, [1, 3]], 0.0, float(meta["orig_h"]))
    return out


def preprocess_bgr_to_tensor(
    img_bgr: np.ndarray,
    target_w: int = 384,
    target_h: int = 216,
) -> tuple[torch.Tensor, dict]:
    """Convert raw BGR frame to float32 RGB CHW tensor in [0, 1] + letterbox meta."""
    resized_bgr, meta = letterbox_resize(img_bgr, target_w=target_w, target_h=target_h)
    rgb = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).contiguous().float().div_(255.0)
    return tensor, meta
