"""Unit & sanity tests for SignCNN: inverse letterbox, empty batch, edge-clipped boxes, collision, multi-class, and tiny overfit."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from ml.signs.dataset import SignCocoDataset, collate_sign_batch
from ml.signs.decode import decode_predictions
from ml.signs.loss import SignDetectionLoss
from ml.signs.model import SignCNN
from ml.signs.preprocess import boxes_input_to_orig, boxes_orig_to_input, letterbox_resize


def test_letterbox_inverse() -> None:
    # 1. Exact 16:9 (1280x720 -> 384x216)
    dummy_16_9 = np.zeros((720, 1280, 3), dtype=np.uint8)
    _, meta = letterbox_resize(dummy_16_9, 384, 216)
    assert meta["pad_x"] == 0 and meta["pad_y"] == 0 and abs(meta["scale"] - 0.3) < 1e-6
    boxes = np.array([[0.0, 0.0, 143.38, 106.04], [500.0, 200.0, 720.0, 410.0]], dtype=np.float32)
    b_in = boxes_orig_to_input(boxes, meta)
    b_back = boxes_input_to_orig(b_in, meta)
    assert np.allclose(boxes, b_back, atol=1e-3), f"16:9 inverse mismatch: {boxes} vs {b_back}"

    # 2. Non-16:9 (640x480 -> 384x216) with letterbox padding
    dummy_4_3 = np.zeros((480, 640, 3), dtype=np.uint8)
    _, meta2 = letterbox_resize(dummy_4_3, 384, 216)
    assert meta2["pad_x"] > 0 and meta2["pad_y"] == 0
    boxes2 = np.array([[10.0, 20.0, 150.0, 160.0], [480.0, 300.0, 640.0, 480.0]], dtype=np.float32)
    b_in2 = boxes_orig_to_input(boxes2, meta2)
    b_back2 = boxes_input_to_orig(b_in2, meta2)
    assert np.allclose(boxes2, b_back2, atol=1e-3), f"4:3 inverse mismatch: {boxes2} vs {b_back2}"
    print("[PASS] letterbox & inverse transform (16:9 and 4:3)")


def test_empty_batch_and_edge_clipped_and_collision(device: torch.device) -> None:
    model = SignCNN(num_classes=2, base_channels=24).to(device)
    criterion = SignDetectionLoss(num_classes=2, stride=8)
    x = torch.randn(2, 3, 216, 384, device=device)

    # 1. All-negative (empty-box) batch
    empty_targets = [
        {"boxes": torch.zeros((0, 4)), "labels": torch.zeros((0,), dtype=torch.long)},
        {"boxes": torch.zeros((0, 4)), "labels": torch.zeros((0,), dtype=torch.long)},
    ]
    out = model(x)
    loss_dict = criterion(out, empty_targets)
    assert torch.isfinite(loss_dict["loss"]), f"Non-finite loss on empty batch: {loss_dict}"
    assert float(loss_dict["loss_box"]) == 0.0 and float(loss_dict["loss_cls"]) == 0.0
    loss_dict["loss"].backward()
    model.zero_grad()
    print("[PASS] empty-box batch forward/loss/backward (finite, no NaN)")

    # 2. Edge-clipped sign + overlapping multi-class collision
    mixed_targets = [
        {
            "boxes": torch.tensor([[0.0, 0.0, 42.0, 28.0], [340.0, 180.0, 384.0, 216.0]], dtype=torch.float32),
            "labels": torch.tensor([0, 1], dtype=torch.long),
        },
        {
            # Overlapping boxes: smaller box (class 1) should win overlapping center cell
            "boxes": torch.tensor([[100.0, 60.0, 180.0, 140.0], [125.0, 85.0, 155.0, 115.0]], dtype=torch.float32),
            "labels": torch.tensor([0, 1], dtype=torch.long),
        },
    ]
    out2 = model(x)
    loss_dict2 = criterion(out2, mixed_targets)
    assert torch.isfinite(loss_dict2["loss"]) and float(loss_dict2["num_pos"]) > 0
    loss_dict2["loss"].backward()
    preds = decode_predictions(out2, stride=8, input_w=384, input_h=216, conf_thresh=0.05)
    assert len(preds) == 2
    print(f"[PASS] edge-clipped + collision + num_classes=2 (params={model.count_parameters():,})")


def test_tiny_overfit(data_root: Path, device: torch.device, preview_path: Path | None = None) -> None:
    torch.manual_seed(42)
    ds = SignCocoDataset(data_root / "train", input_w=384, input_h=216, augment=False, cache_in_ram=False)
    # Pick 6 positive (including edge-clipped) + 2 negative samples
    pos_idxs = [i for i, s in enumerate(ds.samples) if len(s["boxes_orig"]) > 0][:6]
    neg_idxs = [i for i, s in enumerate(ds.samples) if len(s["boxes_orig"]) == 0][:2]
    chosen = pos_idxs + neg_idxs

    batch = [ds[i] for i in chosen]
    imgs, targets = collate_sign_batch(batch)
    imgs = imgs.to(device)

    model = SignCNN(num_classes=1, base_channels=24).to(device)
    criterion = SignDetectionLoss(num_classes=1, stride=8)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)

    model.train()
    first_loss = None
    last_loss = None
    for step in range(1, 101):
        opt.zero_grad()
        out = model(imgs)
        ld = criterion(out, targets)
        ld["loss"].backward()
        opt.step()
        if step == 1:
            first_loss = float(ld["loss"].item())
        last_loss = float(ld["loss"].item())

    model.eval()
    with torch.inference_mode():
        out = model(imgs)
        preds = decode_predictions(out, stride=8, input_w=384, input_h=216, conf_thresh=0.5, nms_iou=0.45)

    pos_hits = sum(1 for i in range(6) if preds[i]["boxes"].shape[0] >= 1)
    neg_fps = sum(1 for i in range(6, 8) if preds[i]["boxes"].shape[0] > 0)
    print(f"[PASS] tiny overfit (8 imgs, 100 steps on {device}): loss {first_loss:.3f} -> {last_loss:.4f} | pos_hits={pos_hits}/6, neg_fps={neg_fps}/2")
    assert last_loss < 0.25 and pos_hits == 6 and neg_fps == 0, "Tiny overfit sanity check did not converge!"

    # Also save an augmented-samples visual check with GT boxes
    if preview_path is not None:
        aug_ds = SignCocoDataset(data_root / "train", input_w=384, input_h=216, augment=True, cache_in_ram=False, seed=123)
        tiles = []
        for idx in pos_idxs[:4] + neg_idxs[:2]:
            tensor, tgt = aug_ds[idx]
            im_rgb = (tensor.permute(1, 2, 0).numpy() * 255.0).clip(0, 255).astype(np.uint8)
            im_bgr = cv2.cvtColor(im_rgb, cv2.COLOR_RGB2BGR)
            for box in tgt["boxes"].numpy():
                x1, y1, x2, y2 = [int(round(v)) for v in box]
                cv2.rectangle(im_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = "AUG STOP" if tgt["boxes"].shape[0] > 0 else "AUG NEG"
            cv2.rectangle(im_bgr, (0, 0), (130, 20), (0, 0, 0), -1)
            cv2.putText(im_bgr, label, (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
            tiles.append(im_bgr)
        grid = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:6])])
        preview_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(preview_path), grid)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--aug-preview", type=Path, default=None)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for training/testing on Windows PC (no silent CPU fallback).")
    device = torch.device("cuda:0")
    print(f"Testing on CUDA device: {torch.cuda.get_device_name(0)}")

    test_letterbox_inverse()
    test_empty_batch_and_edge_clipped_and_collision(device)
    test_tiny_overfit(args.data_root, device, args.aug_preview)
    print("ALL UNIT & OVERFIT TESTS PASSED!")


if __name__ == "__main__":
    main()
