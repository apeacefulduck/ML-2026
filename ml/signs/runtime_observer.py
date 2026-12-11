"""Non-blocking CUDA STOP sign observer for Jetson live integration (strictly visual observation only)."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

from ml.signs.decode import decode_predictions
from ml.signs.model import SignCNN
from ml.signs.preprocess import boxes_input_to_orig, preprocess_bgr_to_tensor


@dataclass
class StopDetection:
    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    label: str
    class_id: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "x1": round(self.x1, 1),
            "y1": round(self.y1, 1),
            "x2": round(self.x2, 1),
            "y2": round(self.y2, 1),
            "score": round(self.score, 4),
            "label": self.label,
            "class_id": self.class_id,
        }


@dataclass
class StopObservation:
    frame_id: int = -1
    captured_mono: float = 0.0
    completed_mono: float = 0.0
    detections: list[StopDetection] = field(default_factory=list)
    gpu_ms: float = 0.0
    total_ms: float = 0.0
    infer_fps: float = 0.0


class StopSignObserver:
    """Asynchronous single-slot (latest-frame) CUDA STOP sign observer.

    Guarantees:
      - Strictly runs on CUDA (cuda:0) in FP32 with eval() + inference_mode(); no silent CPU fallback.
      - Latest-frame overwrite slot (size=1): never blocks the lane control loop, never builds an unbounded queue.
      - Tags every result with (frame_id, captured_mono) so stale boxes are never drawn on mismatched frames.
      - On any runtime error, disables observation cleanly and records the error without affecting lane control.
    """

    def __init__(
        self,
        ckpt_path: Path,
        enabled: bool = True,
        display_thresh: Optional[float] = None,
        nms_iou: Optional[float] = None,
        min_interval_s: float = 0.0,
        max_age_ms: float = 350.0,
        max_frame_lag: int = 12,
        device_str: str = "cuda:0",
        *,
        observer_name: str = "STOP",
        default_class_names: tuple[str, ...] = ("stop",),
        default_input_w: int = 384,
        default_input_h: int = 216,
        default_conf_thresh: float = 0.5,
        default_nms_iou: float = 0.45,
        mode_note: str = "STOP gözlem modunda, sürüşe müdahale yok",
        worker_name: str = "stop-sign-observer",
    ) -> None:
        self.ckpt_path = Path(ckpt_path)
        self.observer_name = str(observer_name)
        self.mode_note = str(mode_note)
        self.min_interval_s = max(0.0, float(min_interval_s))
        self.max_age_ms = float(max_age_ms)
        self.max_frame_lag = int(max_frame_lag)

        self._lock = threading.Lock()
        self._event = threading.Event()
        self._stop_flag = False
        self._enabled = bool(enabled)
        self._error: Optional[str] = None

        self._latest_slot: Optional[tuple[int, float, np.ndarray]] = None
        self._submitted_frames = 0
        self._processed_frames = 0
        self._dropped_frames = 0
        self._last_obs = StopObservation()
        self._last_infer_done_mono = 0.0

        self.device_str = device_str
        self.param_device = "unloaded"
        self.input_device = "unloaded"
        self.dtype_str = "fp32"
        self.class_names: tuple[str, ...] = tuple(default_class_names)
        self.input_w = int(default_input_w)
        self.input_h = int(default_input_h)
        self.model_conf_thresh = float(default_conf_thresh)
        self.nms_iou = float(default_nms_iou)
        self.display_thresh = float(display_thresh if display_thresh is not None else self.model_conf_thresh)

        self.model: Optional[SignCNN] = None
        self._device: Optional[torch.device] = None

        try:
            self._load_model(display_thresh=display_thresh, nms_iou=nms_iou)
        except Exception as exc:
            self._error = str(exc)
            self._enabled = False

        self._worker = threading.Thread(target=self._run_loop, name=worker_name, daemon=True)
        self._worker.start()

    def _load_model(self, display_thresh: Optional[float], nms_iou: Optional[float]) -> None:
        if not self.ckpt_path.exists():
            raise FileNotFoundError(f"{self.observer_name} checkpoint bulunamadi: {self.ckpt_path}")
        if not torch.cuda.is_available():
            raise RuntimeError(f"CUDA kullanılamıyor; {self.observer_name} modeli sessizce CPU'ya düşürülemez.")

        device = torch.device(self.device_str)
        if device.type != "cuda":
            raise RuntimeError(f"{self.observer_name} modeli yalnızca CUDA üzerinde çalışabilir (istenen: {device}).")

        ckpt = torch.load(self.ckpt_path, map_location="cpu", weights_only=False)
        self.input_w = int(ckpt["input_w"])
        self.input_h = int(ckpt["input_h"])
        self.class_names = tuple(ckpt.get("class_names", list(self.class_names)))
        self.model_conf_thresh = float(ckpt.get("conf_thresh", self.model_conf_thresh))
        self.nms_iou = float(nms_iou if nms_iou is not None else ckpt.get("nms_iou", self.nms_iou))
        self.display_thresh = float(display_thresh if display_thresh is not None else self.model_conf_thresh)

        model = SignCNN(
            num_classes=int(ckpt.get("num_classes", len(self.class_names))),
            base_channels=int(ckpt.get("base_channels", 24)),
        )
        model.load_state_dict(ckpt["model_state_dict"])
        model = model.to(device=device, dtype=torch.float32)
        model.eval()

        # Verify parameter device & warm up on CUDA
        param_dev = next(model.parameters()).device
        if param_dev.type != "cuda":
            raise RuntimeError(f"SignCNN parametreleri CUDA'da değil: {param_dev}")
        with torch.inference_mode():
            dummy = torch.zeros((1, 3, self.input_h, self.input_w), dtype=torch.float32, device=device)
            _ = model(dummy)
            torch.cuda.synchronize(device)

        self.model = model
        self._device = device
        self.param_device = str(param_dev)
        self.input_device = str(dummy.device)
        self.dtype_str = "fp32"

    def set_enabled(self, enabled: bool) -> bool:
        with self._lock:
            if enabled and self.model is None:
                self._enabled = False
                return False
            if enabled and self._error is not None:
                # Allow manual re-enable only if model is loaded
                self._error = None
            self._enabled = bool(enabled)
            if not self._enabled:
                self._latest_slot = None
            return self._enabled

    def set_display_thresh(self, thresh: float) -> float:
        val = float(max(0.05, min(0.99, thresh)))
        with self._lock:
            self.display_thresh = round(val, 3)
            return self.display_thresh

    def submit(self, frame_id: int, captured_mono: float, frame_bgr: np.ndarray) -> None:
        """Non-blocking latest-frame submit. Never blocks lane control."""
        with self._lock:
            if not self._enabled or self.model is None or self._error is not None:
                return
            if self._latest_slot is not None:
                self._dropped_frames += 1
            self._latest_slot = (int(frame_id), float(captured_mono), frame_bgr.copy())
            self._submitted_frames += 1
        self._event.set()

    def _run_loop(self) -> None:
        while not self._stop_flag:
            triggered = self._event.wait(timeout=0.1)
            if self._stop_flag:
                break
            if not triggered:
                continue
            self._event.clear()

            with self._lock:
                if not self._enabled or self.model is None or self._error is not None:
                    self._latest_slot = None
                    continue
                item = self._latest_slot
                self._latest_slot = None
                if item is None:
                    continue
                if self.min_interval_s > 0.0 and (time.monotonic() - self._last_infer_done_mono) < self.min_interval_s:
                    self._dropped_frames += 1
                    continue

            frame_id, captured_mono, frame_bgr = item
            try:
                t_all0 = time.perf_counter()
                tensor, meta = preprocess_bgr_to_tensor(frame_bgr, target_w=self.input_w, target_h=self.input_h)
                assert self._device is not None and self.model is not None
                inp = tensor.unsqueeze(0).to(device=self._device, dtype=torch.float32, non_blocking=True)
                if inp.device.type != "cuda":
                    raise RuntimeError(f"STOP giriş tensörü CUDA'da değil: {inp.device}")

                ev_start = torch.cuda.Event(enable_timing=True)
                ev_end = torch.cuda.Event(enable_timing=True)
                with torch.inference_mode():
                    ev_start.record()
                    outputs = self.model(inp)
                    ev_end.record()
                    torch.cuda.synchronize(self._device)
                    gpu_ms = float(ev_start.elapsed_time(ev_end))
                    # Decode with low internal threshold (0.05) so UI display_thresh can filter dynamically
                    decoded = decode_predictions(
                        outputs,
                        stride=self.model.stride,
                        input_w=self.input_w,
                        input_h=self.input_h,
                        conf_thresh=0.05,
                        nms_iou=self.nms_iou,
                        max_det=20,
                    )[0]

                boxes_in = decoded["boxes"].detach().cpu().numpy()
                scores = decoded["scores"].detach().cpu().numpy()
                labels = decoded["labels"].detach().cpu().numpy()
                boxes_orig = boxes_input_to_orig(boxes_in, meta)

                dets: list[StopDetection] = []
                for box, sc, cid in zip(boxes_orig, scores, labels):
                    cname = self.class_names[int(cid)] if int(cid) < len(self.class_names) else str(cid)
                    dets.append(
                        StopDetection(
                            x1=float(box[0]),
                            y1=float(box[1]),
                            x2=float(box[2]),
                            y2=float(box[3]),
                            score=float(sc),
                            label=cname,
                            class_id=int(cid),
                        )
                    )

                done_mono = time.monotonic()
                total_ms = (time.perf_counter() - t_all0) * 1000.0
                dt = done_mono - self._last_infer_done_mono if self._last_infer_done_mono > 0 else 0.0
                fps = (1.0 / dt) if dt > 1e-4 else (1000.0 / max(total_ms, 1e-3))
                self._last_infer_done_mono = done_mono

                with self._lock:
                    self._processed_frames += 1
                    self.input_device = str(inp.device)
                    self._last_obs = StopObservation(
                        frame_id=frame_id,
                        captured_mono=captured_mono,
                        completed_mono=done_mono,
                        detections=dets,
                        gpu_ms=gpu_ms,
                        total_ms=total_ms,
                        infer_fps=fps,
                    )
            except Exception as exc:
                with self._lock:
                    self._error = f"{type(exc).__name__}: {exc}"
                    self._enabled = False
                    self._latest_slot = None

    def get_snapshot(self, current_frame_id: int, now_mono: float) -> dict[str, Any]:
        """Return UI/overlay-ready observation state with strict staleness filtering."""
        with self._lock:
            enabled = self._enabled
            err = self._error
            disp_thr = self.display_thresh
            model_thr = self.model_conf_thresh
            obs = self._last_obs
            param_dev = self.param_device
            input_dev = self.input_device
            processed = self._processed_frames
            dropped = self._dropped_frames

        if err is not None:
            status = "error"
            visible_dets: list[dict[str, Any]] = []
            age_ms = None
            frame_lag = None
            stale = True
        elif not enabled:
            status = "disabled"
            visible_dets = []
            age_ms = None
            frame_lag = None
            stale = True
        elif obs.frame_id < 0:
            status = "no_detection"
            visible_dets = []
            age_ms = None
            frame_lag = None
            stale = False
        else:
            age_ms = round(max(0.0, (now_mono - obs.captured_mono) * 1000.0), 1)
            frame_lag = int(max(0, current_frame_id - obs.frame_id))
            stale = (age_ms > self.max_age_ms) or (frame_lag > self.max_frame_lag)
            if stale:
                visible_dets = []
                status = "no_detection"
            else:
                visible_dets = [d.to_dict() for d in obs.detections if d.score >= disp_thr]
                status = "detected" if visible_dets else "no_detection"

        max_score = max((d["score"] for d in visible_dets), default=0.0)
        return {
            "enabled": enabled,
            "status": status,  # "detected" | "no_detection" | "disabled" | "error"
            "error": err,
            "mode_note": self.mode_note,
            "detections": visible_dets,
            "count": len(visible_dets),
            "max_score": round(float(max_score), 4),
            "display_thresh": disp_thr,
            "model_thresh": model_thr,
            "age_ms": age_ms,
            "frame_lag": frame_lag,
            "stale": stale,
            "pred_frame_id": obs.frame_id,
            "gpu_ms": round(obs.gpu_ms, 2),
            "total_ms": round(obs.total_ms, 2),
            "fps": round(obs.infer_fps, 1),
            "device": param_dev,
            "input_device": input_dev,
            "dtype": self.dtype_str,
            "processed_frames": processed,
            "dropped_frames": dropped,
            "ckpt": self.ckpt_path.name,
        }

    def close(self) -> None:
        self._stop_flag = True
        self._event.set()
        self._worker.join(timeout=2.0)


class CrosswalkObserver(StopSignObserver):
    """Asynchronous single-slot (latest-frame) CUDA crosswalk observer (strictly visual observation only)."""

    def __init__(
        self,
        ckpt_path: Path,
        enabled: bool = True,
        display_thresh: Optional[float] = None,
        nms_iou: Optional[float] = None,
        min_interval_s: float = 0.0,
        max_age_ms: float = 350.0,
        max_frame_lag: int = 12,
        device_str: str = "cuda:0",
    ) -> None:
        super().__init__(
            ckpt_path=ckpt_path,
            enabled=enabled,
            display_thresh=display_thresh,
            nms_iou=nms_iou,
            min_interval_s=min_interval_s,
            max_age_ms=max_age_ms,
            max_frame_lag=max_frame_lag,
            device_str=device_str,
            observer_name="crosswalk",
            default_class_names=("crosswalk",),
            default_input_w=512,
            default_input_h=288,
            default_conf_thresh=0.20,
            default_nms_iou=0.20,
            mode_note="Yaya geçidi gözlem modunda, sürüşe müdahale yok",
            worker_name="crosswalk-observer",
        )
