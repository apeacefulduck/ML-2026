"""Autonomous lane-following controller on Jetson communicating with ESP32-S3.

Reads camera frames, runs LaneCNN to predict target (x, y) and optional
validity score, computes smooth differential PWM commands (M,<sol>,<sag> / X),
renders an interactive Start/Stop desktop panel, and records annotated video
plus synchronized telemetry.csv and session.json in a background thread.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import pathlib
import queue
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

from ml.lane.model import LaneCNN
from runtime.jetson.trt_engine import TRTEngine

WINDOW_NAME = "Otonom Serit Takibi (Jetson -> ESP32)"
PANEL_HEIGHT = 132


def file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def get_git_revision() -> str:
    """Return short git commit hash if available, else 'unknown'."""
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True)
        return out.strip() or "unknown"
    except Exception:
        return "unknown"


def preprocess_frame_numpy(
    bgr: np.ndarray,
    img_width: int,
    img_height: int,
    crop_top_frac: float,
) -> Tuple[np.ndarray, int, int, int]:
    """Crop top background, resize to model input, and return NCHW float32 numpy array."""
    orig_h, orig_w = bgr.shape[:2]
    crop_top_px = int(round(orig_h * crop_top_frac))
    cropped = bgr[crop_top_px:, :] if crop_top_px > 0 else bgr
    rgb = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (img_width, img_height), interpolation=cv2.INTER_AREA)
    chw = np.transpose(resized, (2, 0, 1)).astype(np.float32) / 255.0
    nchw = np.ascontiguousarray(chw[np.newaxis, ...])
    return nchw, orig_w, orig_h, crop_top_px


def preprocess_frame(
    bgr: np.ndarray,
    img_width: int,
    img_height: int,
    crop_top_frac: float,
) -> Tuple[torch.Tensor, int, int, int]:
    """Crop top background, resize to model input, and return CHW float tensor."""
    nchw, orig_w, orig_h, crop_top_px = preprocess_frame_numpy(bgr, img_width, img_height, crop_top_frac)
    return torch.from_numpy(nchw), orig_w, orig_h, crop_top_px


def compute_differential_pwm(
    x_smooth: float,
    d_error: float,
    base_pwm: int,
    kp: float,
    kd: float,
    deadband: float,
    turn_boost: int = 70,
    min_inner_pwm: int = 0,
    turn_pwm_cap: int = 210,
) -> Tuple[int, int, str, float]:
    """Convert smoothed x target and derivative into left/right PWM values (PD control)."""
    raw_error = x_smooth - 0.5
    if abs(raw_error) <= deadband:
        return base_pwm, base_pwm, "DUZ", raw_error

    eff_error = raw_error + kd * d_error
    if abs(eff_error) <= deadband:
        return base_pwm, base_pwm, "DUZ", raw_error

    turn = min(1.0, (abs(eff_error) - deadband) * kp)
    inner_pwm = int(round(base_pwm * (1.0 - turn) + min_inner_pwm * turn))
    if -55 <= inner_pwm <= -1:
        inner_pwm = -65 if (turn > 0.5 and min_inner_pwm <= -65) else 0
    outer_cap = min(255, max(0, int(turn_pwm_cap)))
    outer_pwm = min(outer_cap, int(round(base_pwm + turn * turn_boost)))

    if eff_error < 0:
        return inner_pwm, outer_pwm, "SOL", raw_error
    return outer_pwm, inner_pwm, "SAG", raw_error


@dataclass
class ControlStepResult:
    """Output of a single control-loop step, separating calculated vs. planned/sent commands."""

    target_valid: bool
    validity_score: Optional[float]
    paused: bool
    stop_reason: Optional[str]
    direction: str
    error: float
    calc_cmd: str
    calc_sol: int
    calc_sag: int
    planned_cmd: str
    planned_sol: int
    planned_sag: int
    immediate_stop: bool
    x_smooth: Optional[float]
    stall_boost_outer: int = 0
    stall_boost_inner: int = 0


@dataclass
class LaneControlTracker:
    """Stateful EMA + PD lane controller with safe invalid-target gating, HEDEF_KAYBI lock, and anti-stall ramp."""

    x_smooth: Optional[float] = None
    prev_x_smooth: Optional[float] = None
    invalid_streak: int = 0
    x_history: deque = field(default_factory=deque)
    stall_active: bool = False
    stall_steps: int = 0
    stall_anchor_x: Optional[float] = None
    last_ramp_mono: Optional[float] = None
    prev_turn_dir: Optional[str] = None

    def _reset_stall(self) -> None:
        """Immediately clear accumulated anti-stall boost and coordinate history."""
        self.x_history.clear()
        self.stall_active = False
        self.stall_steps = 0
        self.stall_anchor_x = None
        self.last_ramp_mono = None
        self.prev_turn_dir = None

    def _apply_anti_stall_ramp(
        self,
        *,
        paused: bool,
        target_valid: bool,
        direction: str,
        mode: str,
        x_raw: float,
        calc_sol: int,
        calc_sag: int,
        turn_pwm_cap: int,
        now_mono: float,
    ) -> Tuple[int, int, int, int]:
        """Detect turn stalls (x_raw static ~1.0s) and ramp PWM every 0.2s, resetting on movement."""
        if paused or not target_valid or direction not in ("SOL", "SAG") or mode != "pwm":
            self._reset_stall()
            return calc_sol, calc_sag, 0, 0

        if self.prev_turn_dir is not None and direction != self.prev_turn_dir:
            self._reset_stall()
        self.prev_turn_dir = direction

        self.x_history.append((now_mono, x_raw))
        while self.x_history and (now_mono - self.x_history[0][0]) > 1.0:
            self.x_history.popleft()

        if not self.stall_active:
            if len(self.x_history) >= 5 and (now_mono - self.x_history[0][0]) >= 0.9:
                xs = [x for _, x in self.x_history]
                if (max(xs) - min(xs)) < 0.015:
                    self.stall_active = True
                    self.stall_anchor_x = x_raw
                    self.stall_steps = 1
                    self.last_ramp_mono = now_mono
        else:
            if self.stall_anchor_x is not None and abs(x_raw - self.stall_anchor_x) > 0.02:
                self._reset_stall()
                self.prev_turn_dir = direction
                self.x_history.append((now_mono, x_raw))
                return calc_sol, calc_sag, 0, 0
            if self.last_ramp_mono is not None and (now_mono - self.last_ramp_mono) >= 0.2:
                self.stall_steps += 1
                self.last_ramp_mono = now_mono

        if self.stall_steps <= 0:
            return calc_sol, calc_sag, 0, 0

        outer_add = min(60, self.stall_steps * 6)
        inner_sub = self.stall_steps * 5
        stall_outer_cap = min(205, max(0, int(turn_pwm_cap)))

        inner, outer = (calc_sol, calc_sag) if direction == "SOL" else (calc_sag, calc_sol)
        new_outer = min(max(outer, stall_outer_cap), outer + outer_add)
        # Avoid motor deadzone (-55..-1) when ramping inner wheel from >= 0.
        new_inner = max(-100, -60 - inner_sub) if inner >= 0 else max(-100, min(-65, inner - inner_sub))

        boost_outer = new_outer - outer
        boost_inner = new_inner - inner
        if direction == "SOL":
            return new_inner, new_outer, boost_outer, boost_inner
        return new_outer, new_inner, boost_outer, boost_inner

    def step(
        self,
        *,
        paused: bool,
        prev_paused: bool,
        x_raw: float,
        validity_logit: Optional[float],
        has_validity_head: bool,
        validity_threshold: float,
        loss_patience: int,
        base_pwm: int,
        kp: float,
        kd: float,
        ema_alpha: float,
        deadband: float,
        turn_boost: int,
        min_inner_pwm: int,
        mode: str,
        turn_pwm_cap: int = 210,
        now_mono: Optional[float] = None,
    ) -> ControlStepResult:
        """Advance control state by one frame without leaking invalid targets into EMA/PD."""
        if now_mono is None:
            now_mono = time.perf_counter()

        just_resumed = (not paused) and prev_paused
        if just_resumed:
            self.x_smooth = None
            self.prev_x_smooth = None
            self.invalid_streak = 0
            self._reset_stall()

        validity_score: Optional[float] = None
        target_valid = True
        stop_reason: Optional[str] = None

        if has_validity_head and validity_logit is not None:
            validity_score = float(1.0 / (1.0 + math.exp(-float(validity_logit))))
            target_valid = validity_score >= validity_threshold

        if paused:
            self.invalid_streak = 0
        elif not target_valid:
            self.invalid_streak += 1
            if self.invalid_streak >= max(1, loss_patience):
                paused = True
                stop_reason = "HEDEF_KAYBI"
        else:
            self.invalid_streak = 0

        stall_boost_outer = 0
        stall_boost_inner = 0
        if target_valid:
            if self.x_smooth is None:
                self.x_smooth = x_raw
                self.prev_x_smooth = x_raw
            else:
                self.prev_x_smooth = self.x_smooth
                self.x_smooth = ema_alpha * x_raw + (1.0 - ema_alpha) * self.x_smooth
            d_error = self.x_smooth - float(self.prev_x_smooth)
            calc_sol, calc_sag, direction, error = compute_differential_pwm(
                self.x_smooth,
                d_error,
                base_pwm,
                kp,
                kd,
                deadband,
                turn_boost,
                min_inner_pwm,
                turn_pwm_cap=turn_pwm_cap,
            )
            calc_sol, calc_sag, stall_boost_outer, stall_boost_inner = self._apply_anti_stall_ramp(
                paused=paused,
                target_valid=target_valid,
                direction=direction,
                mode=mode,
                x_raw=x_raw,
                calc_sol=calc_sol,
                calc_sag=calc_sag,
                turn_pwm_cap=turn_pwm_cap,
                now_mono=now_mono,
            )
            calc_cmd = (
                f"M,{calc_sol},{calc_sag}"
                if mode == "pwm"
                else {"DUZ": "W", "SOL": "A", "SAG": "D"}[direction]
            )
        else:
            self._reset_stall()
            calc_sol, calc_sag, direction, error = 0, 0, "GECERSIZ", 0.0
            calc_cmd = "NONE"

        if paused or not target_valid:
            planned_cmd = "X"
            planned_sol, planned_sag = 0, 0
        else:
            planned_cmd = calc_cmd
            planned_sol, planned_sag = calc_sol, calc_sag

        just_stopped = paused and not prev_paused
        immediate_stop = just_stopped or (not paused and not target_valid)

        return ControlStepResult(
            target_valid=target_valid,
            validity_score=validity_score,
            paused=paused,
            stop_reason=stop_reason,
            direction=direction,
            error=error,
            calc_cmd=calc_cmd,
            calc_sol=calc_sol,
            calc_sag=calc_sag,
            planned_cmd=planned_cmd,
            planned_sol=planned_sol,
            planned_sag=planned_sag,
            immediate_stop=immediate_stop,
            x_smooth=self.x_smooth,
            stall_boost_outer=stall_boost_outer,
            stall_boost_inner=stall_boost_inner,
        )


def load_lane_model(ckpt_path: Path, force_cpu: bool) -> Tuple[LaneCNN, torch.device, int, int, float, bool]:
    """Load LaneCNN checkpoint, detecting 2-output vs 3-output (validity) architecture."""
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint bulunamadi: {ckpt_path}")

    device = torch.device("cpu" if force_cpu or not torch.cuda.is_available() else "cuda")
    if pathlib.os.name != "nt":
        pathlib.WindowsPath = pathlib.PosixPath  # type: ignore[misc]

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    ckpt_args = ckpt.get("args", {})
    img_width = int(ckpt_args.get("img_width", 224))
    img_height = int(ckpt_args.get("img_height", 128))
    crop_top_frac = float(ckpt_args.get("crop_top_frac", 0.15))

    state_dict = ckpt["model_state"]
    head_weight = state_dict.get("regressor.4.weight")
    has_validity_head = bool(ckpt_args.get("predict_validity", False)) or (
        head_weight is not None and head_weight.shape[0] == 3
    )

    model = LaneCNN(dropout=0.2, predict_validity=has_validity_head).to(device)
    model.load_state_dict(state_dict)
    model.eval()

    if device.type == "cuda":
        try:
            with torch.no_grad():
                _ = model(torch.zeros((1, 3, img_height, img_width), device=device))
        except RuntimeError as exc:
            print(f"CUDA uyarisi ({exc}); CPU moduna geciliyor.")
            device = torch.device("cpu")
            model = model.to(device)

    return model, device, img_width, img_height, crop_top_frac, has_validity_head


def _load_trt_metadata(
    engine_path: Path,
    ckpt_path: Path,
    trt_engine: TRTEngine,
) -> Tuple[int, int, float, bool]:
    """Resolve model dimensions and validity flag from .engine.json, .pt checkpoint, or engine IO."""
    meta_path = Path(f"{engine_path}.json")
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return (
            int(meta.get("img_width", trt_engine.primary_input_shape[3])),
            int(meta.get("img_height", trt_engine.primary_input_shape[2])),
            float(meta.get("crop_top_frac", 0.15)),
            bool(meta.get("has_validity_head", trt_engine.primary_output_shape[-1] == 3)),
        )
    if ckpt_path.exists() and ckpt_path.suffix == ".pt":
        if pathlib.os.name != "nt":
            pathlib.WindowsPath = pathlib.PosixPath  # type: ignore[misc]
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        ckpt_args = ckpt.get("args", {})
        state_dict = ckpt["model_state"]
        head_weight = state_dict.get("regressor.4.weight")
        has_validity = bool(ckpt_args.get("predict_validity", False)) or (
            head_weight is not None and head_weight.shape[0] == 3
        )
        return (
            int(ckpt_args.get("img_width", trt_engine.primary_input_shape[3])),
            int(ckpt_args.get("img_height", trt_engine.primary_input_shape[2])),
            float(ckpt_args.get("crop_top_frac", 0.15)),
            has_validity,
        )
    in_shape = trt_engine.primary_input_shape
    out_shape = trt_engine.primary_output_shape
    return int(in_shape[3]), int(in_shape[2]), 0.15, (int(out_shape[-1]) == 3)


def load_lane_runner(
    ckpt_path: Path,
    force_cpu: bool,
    engine_path: Optional[Path] = None,
    backend: str = "auto",
) -> Tuple[Optional[LaneCNN], Optional[TRTEngine], Optional[torch.device], str, int, int, float, bool, Optional[Path]]:
    """Load either TensorRT engine or PyTorch LaneCNN according to backend and available files."""
    if force_cpu or backend == "torch":
        model, device, w, h, crop, has_val = load_lane_model(ckpt_path, force_cpu=force_cpu)
        return model, None, device, str(device), w, h, crop, has_val, None

    resolved_engine: Optional[Path] = None
    if engine_path is not None:
        resolved_engine = engine_path
    elif ckpt_path.suffix == ".engine":
        resolved_engine = ckpt_path
    elif ckpt_path.with_suffix(".engine").exists():
        resolved_engine = ckpt_path.with_suffix(".engine")

    if resolved_engine is not None and resolved_engine.exists():
        trt_engine = TRTEngine(resolved_engine)
        w, h, crop, has_val = _load_trt_metadata(resolved_engine, ckpt_path, trt_engine)
        return None, trt_engine, None, "tensorrt-fp16", w, h, crop, has_val, resolved_engine

    if backend == "trt":
        expected = resolved_engine or ckpt_path.with_suffix(".engine")
        raise FileNotFoundError(
            f"TensorRT engine bulunamadi: {expected}. "
            f"Olusturmak icin: python -m tools.export_trt --ckpt {ckpt_path}"
        )

    model, device, w, h, crop, has_val = load_lane_model(ckpt_path, force_cpu=force_cpu)
    return model, None, device, str(device), w, h, crop, has_val, None


class BoundedVideoRecorder:
    """Asynchronous, non-blocking video recorder with real-time duration pacing."""

    def __init__(
        self,
        out_dir: Path,
        stem: str,
        frame_size: Tuple[int, int],
        target_fps: float = 25.0,
        preferred_codec: Optional[str] = None,
        queue_size: int = 30,
    ) -> None:
        self.out_dir = out_dir
        self.stem = stem
        self.frame_size = frame_size
        self.target_fps = max(1.0, float(target_fps))
        self.queue: queue.Queue[Optional[Tuple[np.ndarray, int, float]]] = queue.Queue(maxsize=queue_size)
        self.queue_max = queue_size

        self.video_path: Optional[Path] = None
        self.codec_used: Optional[str] = None
        self.error: Optional[str] = None
        self.written_frames: int = 0
        self.dropped_frames: int = 0
        self.last_source_frame_id: int = 0
        self._start_mono: Optional[float] = None
        self._last_write_mono: Optional[float] = None
        self._writer: Optional[cv2.VideoWriter] = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()

        candidates: List[Tuple[str, str]] = []
        if preferred_codec:
            ext = ".avi" if preferred_codec.upper() in ("MJPG", "XVID") else ".mp4"
            candidates.append((preferred_codec, ext))
        candidates.extend([("mp4v", ".mp4"), ("MJPG", ".avi"), ("XVID", ".avi")])

        for codec, ext in candidates:
            candidate_path = out_dir / f"{stem}{ext}"
            fourcc = cv2.VideoWriter_fourcc(*codec)
            writer = cv2.VideoWriter(str(candidate_path), fourcc, self.target_fps, frame_size)
            if writer.isOpened():
                self._writer = writer
                self.video_path = candidate_path
                self.codec_used = codec
                break
            writer.release()

        if self._writer is None:
            self.error = f"VideoWriter acilamadi (denenen codec'ler: {[c for c, _ in candidates]})"
            self._thread: Optional[threading.Thread] = None
        else:
            self._thread = threading.Thread(target=self._worker, daemon=True)
            self._thread.start()

    @property
    def is_active(self) -> bool:
        return self._writer is not None and self.error is None

    def enqueue(self, frame_bgr: np.ndarray, source_frame_id: int, t_mono: float) -> int:
        """Queue a frame without blocking the control loop; returns current written count."""
        if not self.is_active:
            return self.written_frames
        try:
            self.queue.put_nowait((frame_bgr.copy(), source_frame_id, t_mono))
        except queue.Full:
            with self._lock:
                self.dropped_frames += 1
        return self.written_frames

    def _worker(self) -> None:
        assert self._writer is not None
        try:
            while not self._stop_event.is_set() or not self.queue.empty():
                try:
                    item = self.queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                if item is None:
                    break
                frame_bgr, src_id, t_mono = item
                if self._start_mono is None:
                    self._start_mono = t_mono
                self._last_write_mono = t_mono

                target_idx = int(round((t_mono - self._start_mono) * self.target_fps))
                repeat_count = max(1, min(10, target_idx - self.written_frames + 1))
                for _ in range(repeat_count):
                    self._writer.write(frame_bgr)
                    with self._lock:
                        self.written_frames += 1
                        self.last_source_frame_id = src_id
        except Exception as exc:
            with self._lock:
                self.error = f"Kayit yazma hatasi: {exc}"

    def stats(self) -> Dict[str, object]:
        with self._lock:
            elapsed = 0.0
            if self._start_mono is not None and self._last_write_mono is not None:
                elapsed = max(0.0, self._last_write_mono - self._start_mono)
            actual_fps = (self.written_frames / elapsed) if elapsed > 0.1 else 0.0
            return {
                "video_path": str(self.video_path) if self.video_path else None,
                "codec": self.codec_used,
                "target_fps": self.target_fps,
                "written_frames": self.written_frames,
                "dropped_frames": self.dropped_frames,
                "queue_len": self.queue.qsize(),
                "queue_max": self.queue_max,
                "actual_rec_fps": round(actual_fps, 2),
                "duration_s": round(self.written_frames / self.target_fps, 3),
                "error": self.error,
            }

    def close(self) -> Dict[str, object]:
        self._stop_event.set()
        if self._thread is not None:
            try:
                self.queue.put_nowait(None)
            except queue.Full:
                pass
            self._thread.join(timeout=5.0)
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        return self.stats()


@dataclass
class ControlUIState:
    """Tracks interactive Start/Stop/Marker/Exit UI state and safety readiness."""

    paused: bool = True
    camera_ready: bool = False
    model_ready: bool = False
    stop_reason: str = "BASLANGIC_BEKLEME"
    quit_requested: bool = False
    manual_mark_pending: bool = False
    manual_marks: List[Dict[str, object]] = field(default_factory=list)
    buttons: Dict[str, Tuple[int, int, int, int]] = field(default_factory=dict)

    @property
    def can_start(self) -> bool:
        return self.camera_ready and self.model_ready


def compute_button_rects(orig_w: int, orig_h: int) -> Dict[str, Tuple[int, int, int, int]]:
    """Return (x1, y1, x2, y2) hitboxes for START, STOP, MARKER, and EXIT buttons."""
    y1 = orig_h + 18
    y2 = orig_h + PANEL_HEIGHT - 44
    return {
        "start": (16, y1, 176, y2),
        "stop": (190, y1, 350, y2),
        "mark": (364, y1, 560, y2),
        "exit": (orig_w - 170, y1, orig_w - 16, y2),
    }


def handle_ui_mouse(event: int, x: int, y: int, _flags: int, state: ControlUIState) -> None:
    """Handle mouse clicks on Start, Stop, Manual Mark, and Exit buttons."""
    if event != cv2.EVENT_LBUTTONDOWN or not state.buttons:
        return
    for name, (x1, y1, x2, y2) in state.buttons.items():
        if x1 <= x <= x2 and y1 <= y <= y2:
            if name == "start":
                if state.can_start:
                    state.paused = False
                    state.stop_reason = "YOK"
            elif name == "stop":
                state.paused = True
                state.stop_reason = "KULLANICI_STOP"
            elif name == "mark":
                state.manual_mark_pending = True
            elif name == "exit":
                state.paused = True
                state.stop_reason = "CIKIS"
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


def render_control_dashboard(
    frame: np.ndarray,
    state: ControlUIState,
    frame_id: int,
    elapsed_s: float,
    x_raw: float,
    y_raw: float,
    x_smooth: Optional[float],
    crop_top_px: int,
    has_validity_head: bool,
    validity_score: Optional[float],
    target_valid: bool,
    direction: str,
    calc_cmd: str,
    calc_sol: int,
    calc_sag: int,
    cmd_sent_display: str,
    error: float,
    infer_ms: float,
    loop_fps: float,
    rec_stats: Optional[Dict[str, object]],
    stall_boost_outer: int = 0,
) -> np.ndarray:
    """Render annotated camera frame (raw vs smoothed target, validity, telemetry) + clickable footer."""
    orig_h, orig_w = frame.shape[:2]
    state.buttons = compute_button_rects(orig_w, orig_h)

    raw_px = int(round(x_raw * orig_w))
    raw_py = int(round(y_raw * (orig_h - crop_top_px) + crop_top_px))

    canvas = np.zeros((orig_h + PANEL_HEIGHT, orig_w, 3), dtype=np.uint8)
    canvas[:orig_h, :] = frame

    # Center reference line
    cv2.line(canvas, (orig_w // 2, crop_top_px), (orig_w // 2, orig_h), (110, 110, 110), 1)

    if (not has_validity_head or target_valid) and x_smooth is not None:
        smooth_px = int(round(x_smooth * orig_w))
        cv2.line(canvas, (orig_w // 2, orig_h), (smooth_px, raw_py), (0, 255, 255), 3)
        cv2.circle(canvas, (smooth_px, raw_py), 13, (0, 255, 255), 3)
        cv2.circle(canvas, (raw_px, raw_py), 7, (0, 0, 255), -1)
        cv2.putText(canvas, "Ham(Kirmizi) | Yumusatilmis(Sari)", (14, orig_h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (220, 220, 220), 1)
    else:
        cv2.circle(canvas, (raw_px, raw_py), 12, (130, 130, 130), 2)
        cv2.putText(canvas, "GECERSIZ HEDEF (YOL GORUNMUYOR)", (orig_w // 2 - 220, orig_h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 60, 255), 3)

    # Top telemetry bar (2 lines)
    cv2.rectangle(canvas, (0, 0), (orig_w, 72), (18, 18, 22), -1)
    boost_txt = f" [BOOST +{stall_boost_outer}]" if stall_boost_outer > 0 else ""
    status_badge = f"DURDURULDU ({state.stop_reason})" if state.paused else f"CALISIYOR | {direction}{boost_txt}"
    status_color = (0, 140, 255) if state.paused else (0, 230, 118)

    if has_validity_head and validity_score is not None:
        val_txt = f"Gecerlilik: {validity_score:.2f} ({'GECERLI' if target_valid else 'GECERSIZ'} - ham skor)"
    else:
        val_txt = "Gecerlilik: YOK (2-cikisli model)"

    cv2.putText(
        canvas,
        f"{status_badge} | Hesap: {calc_cmd} (L={calc_sol} R={calc_sag}) | Gonderilen: {cmd_sent_display} (olculen hiz degil)",
        (12, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        status_color,
        2,
    )
    rec_txt = "Kayit: KAPALI"
    rec_color = (180, 180, 180)
    if rec_stats is not None:
        if rec_stats.get("error"):
            rec_txt = f"KAYIT HATASI: {rec_stats['error']}"
            rec_color = (0, 60, 255)
        else:
            rec_txt = (
                f"Kayit: {rec_stats['actual_rec_fps']:.1f} FPS | "
                f"Drop: {rec_stats['dropped_frames']} | Q: {rec_stats['queue_len']}/{rec_stats['queue_max']}"
            )
            rec_color = (120, 235, 160)

    cv2.putText(
        canvas,
        f"#{frame_id} | t={elapsed_s:.1f}s | Err={error:+.3f} | Infer={infer_ms:.1f}ms | Loop={loop_fps:.1f} FPS | {val_txt}",
        (12, 54),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (225, 225, 225),
        1,
    )
    if rec_stats is not None and rec_stats.get("error"):
        cv2.rectangle(canvas, (0, 72), (orig_w, 102), (0, 0, 140), -1)
        cv2.putText(canvas, rec_txt, (12, 94), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)

    # Bottom clickable control panel
    cv2.rectangle(canvas, (0, orig_h), (orig_w, orig_h + PANEL_HEIGHT), (28, 30, 34), -1)
    cv2.line(canvas, (0, orig_h), (orig_w, orig_h), (75, 80, 90), 2)

    if state.can_start:
        start_fill = (38, 125, 58) if state.paused else (28, 70, 38)
        start_border = (80, 235, 120) if state.paused else (60, 140, 80)
    else:
        start_fill = (55, 55, 55)
        start_border = (110, 110, 110)

    stop_fill = (42, 42, 175) if not state.paused else (35, 35, 105)
    stop_border = (90, 90, 255) if not state.paused else (70, 70, 180)

    _draw_button(canvas, state.buttons["start"], "START", start_fill, start_border)
    _draw_button(canvas, state.buttons["stop"], "STOP", stop_fill, stop_border)
    _draw_button(canvas, state.buttons["mark"], "MUDAHALE (M)", (125, 85, 25), (255, 190, 60))
    _draw_button(canvas, state.buttons["exit"], "CIKIS", (55, 58, 66), (130, 135, 145))

    info_x = 580
    cv2.putText(canvas, rec_txt, (info_x, orig_h + 36), cv2.FONT_HERSHEY_SIMPLEX, 0.56, rec_color, 2)
    cv2.putText(
        canvas,
        f"Mudahale Isareti: {len(state.manual_marks)} | Kamera+Model Hazir: {'EVET' if state.can_start else 'HAYIR'}",
        (info_x, orig_h + 66),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (220, 225, 230),
        1,
    )
    cv2.putText(
        canvas,
        "Kisayollar: [SPACE] Start/Stop | [M] Mudahale Isaretle (surusu baslatmaz) | [Q/ESC] Cikis",
        (16, orig_h + PANEL_HEIGHT - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (165, 172, 182),
        1,
    )
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description="Jetson + ESP32-S3 otonom serit takibi ve analiz kaydi.")
    parser.add_argument("--ckpt", type=Path, default=Path("checkpoints/lane_exp6_manual_224x128_best.pt"))
    parser.add_argument("--port", type=str, default="/dev/ttyACM0", help="ESP32 seri portu.")
    parser.add_argument("--baud", type=int, default=115200, help="Seri hiz.")
    parser.add_argument("--camera", type=int, default=0, help="Kamera indeksi.")
    parser.add_argument("--base-pwm", type=int, default=75, help="Temel ileri PWM komutu (0-255).")
    parser.add_argument("--kp", type=float, default=3.5, help="Viraj donus kazanci (P).")
    parser.add_argument("--kd", type=float, default=1.2, help="Salinim sonumleme kazanci (D).")
    parser.add_argument("--ema-alpha", type=float, default=0.65, help="EMA yumusatma katsayisi.")
    parser.add_argument("--deadband", type=float, default=0.04, help="Duz gitme toleransi.")
    parser.add_argument("--turn-boost", type=int, default=65, help="Virajda dis teker ek PWM komutu.")
    parser.add_argument("--turn-pwm-cap", type=int, default=210, help="Virajda dis teker maksimum PWM tavani (0-255).")
    parser.add_argument("--min-inner-pwm", type=int, default=0, help="Tam donuste ic teker PWM komutu.")
    parser.add_argument("--validity-threshold", type=float, default=0.5, help="3-cikisli modelde gecerlilik esigi.")
    parser.add_argument("--loss-patience", type=int, default=5, help="Hedef kaybi durusu icin ardisik gecersiz kare.")
    parser.add_argument("--mode", choices=["pwm", "wasd"], default="pwm", help="Komut protokolu.")
    parser.add_argument("--dry-run", action="store_true", help="Seri port acmadan test et.")
    parser.add_argument("--no-gui", action="store_true", help="Pencere acmadan calis.")
    parser.add_argument("--start-running", action="store_true", help="Baslangicta beklemeden surusu baslat (--no-gui ile).")
    parser.add_argument("--no-record", action="store_true", help="Video kaydini kapat (performans karsilastirmasi icin).")
    parser.add_argument("--record-raw", action="store_true", help="Temiz kamera goruntusunu de ayri kaydet (varsayilan kapali).")
    parser.add_argument("--rec-fps", type=float, default=25.0, help="Kayit video hedef FPS (25-30).")
    parser.add_argument("--rec-codec", type=str, default=None, help="Tercih edilen FourCC codec (orn. mp4v, MJPG).")
    parser.add_argument("--no-v4l2", action="store_true", help="V4L2 yerine varsayilan kamera backend.")
    parser.add_argument("--cpu", action="store_true", help="CUDA yerine CPU kullan.")
    parser.add_argument("--engine", type=Path, default=None, help="TensorRT .engine dosya yolu (opsiyonel).")
    parser.add_argument(
        "--backend",
        choices=["auto", "trt", "torch"],
        default="auto",
        help="Cikarim motoru: auto (varsa .engine), trt, veya torch.",
    )
    parser.add_argument("--track-version", type=str, default="track_v1", help="Pist surumu metadata etiketi (orn. track_v2).")
    args = parser.parse_args()

    ui_state = ControlUIState(paused=False if (args.no_gui and args.start_running) else True)

    model, trt_engine, device, backend_label, img_width, img_height, crop_top_frac, has_validity_head, active_engine = (
        load_lane_runner(args.ckpt, args.cpu, engine_path=args.engine, backend=args.backend)
    )
    ui_state.model_ready = True
    model_artifact = active_engine if (active_engine is not None and not args.ckpt.exists()) else args.ckpt
    ckpt_sha256 = file_sha256(model_artifact)
    print(f"Model yuklendi ({backend_label}) | Giris: {img_width}x{img_height} | Gecerlilik cikisi: {has_validity_head}")

    ser = None
    if not args.dry_run:
        import serial  # pyserial

        ser = serial.Serial(args.port, args.baud, timeout=0.05)
        time.sleep(2.0)
        ser.reset_input_buffer()
        print(f"ESP32 baglandi: {args.port} @ {args.baud}")
    else:
        print("DRY-RUN modu aktif (ESP32'ye komut gonderilmeyecek).")

    backend = cv2.CAP_ANY if args.no_v4l2 else cv2.CAP_V4L2
    cap = cv2.VideoCapture(args.camera, backend)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)
    if not cap.isOpened():
        if ser is not None:
            ser.close()
        raise SystemExit("Kamera acilamadi.")

    ret0, first_frame = cap.read()
    if not ret0:
        if ser is not None:
            ser.close()
        cap.release()
        raise SystemExit("Kameradan ilk kare okunamadi.")
    cam_h, cam_w = first_frame.shape[:2]
    ui_state.camera_ready = True

    stamp = datetime.now().strftime("jetson_auto_%Y%m%d_%H%M%S")
    log_dir = Path("logs") / stamp
    log_dir.mkdir(parents=True, exist_ok=True)
    csv_file = (log_dir / "telemetry.csv").open("w", newline="", encoding="utf-8")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(
        [
            "frame_id",
            "monotonic_s",
            "elapsed_s",
            "x_raw",
            "y_raw",
            "x_smooth",
            "validity_score",
            "target_valid",
            "driving_state",
            "stop_reason",
            "direction",
            "calc_cmd",
            "calc_sol_pwm",
            "calc_sag_pwm",
            "planned_cmd",
            "cmd_sent",
            "sent_sol_pwm",
            "sent_sag_pwm",
            "infer_ms",
            "loop_fps",
            "rec_fps",
            "rec_dropped",
            "rec_frame_idx",
            "manual_mark",
        ]
    )

    overlay_recorder: Optional[BoundedVideoRecorder] = None
    raw_recorder: Optional[BoundedVideoRecorder] = None
    if not args.no_record:
        overlay_recorder = BoundedVideoRecorder(
            out_dir=log_dir,
            stem="overlay",
            frame_size=(cam_w, cam_h + PANEL_HEIGHT),
            target_fps=args.rec_fps,
            preferred_codec=args.rec_codec,
        )
        if overlay_recorder.error:
            print(f"[UYARI] {overlay_recorder.error}")
        if args.record_raw:
            raw_recorder = BoundedVideoRecorder(
                out_dir=log_dir,
                stem="raw",
                frame_size=(cam_w, cam_h),
                target_fps=args.rec_fps,
                preferred_codec=args.rec_codec,
            )
            if raw_recorder.error:
                print(f"[UYARI] Ham kayit hatasi: {raw_recorder.error}")

    if not args.no_gui:
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(WINDOW_NAME, handle_ui_mouse, ui_state)
        cv2.createTrackbar("Turn Cap", WINDOW_NAME, max(0, min(255, args.turn_pwm_cap)), 255, lambda _v: None)

    prev_paused = ui_state.paused
    frame_id = 0
    tracker = LaneControlTracker()
    start_mono = time.perf_counter()
    prev_mono = start_mono
    last_send_mono = 0.0
    send_interval = 0.05  # 20 Hz max serial rate

    print("Otonom surus hazir. START/STOP veya SPACE: Baslat/Durdur | M: Mudahale Isaretle | Q/ESC: Cikis.")

    try:
        frame = first_frame
        while True:
            if frame_id > 0:
                ret, frame = cap.read()
                if not ret:
                    ui_state.paused = True
                    ui_state.stop_reason = "KAMERA_HATASI"
                    print("Kamera karesi alinamadi, durduruluyor.")
                    break

            t0 = time.perf_counter()
            if trt_engine is not None:
                inp, _, _, crop_top_px = preprocess_frame_numpy(frame, img_width, img_height, crop_top_frac)
                pred = trt_engine.infer(inp)[0]
            else:
                tensor, _, _, crop_top_px = preprocess_frame(frame, img_width, img_height, crop_top_frac)
                with torch.no_grad():
                    pred = model(tensor.to(device))[0].detach().cpu().numpy()
            infer_ms = (time.perf_counter() - t0) * 1000.0

            x_raw = float(np.clip(pred[0], 0.0, 1.0))
            y_raw = float(np.clip(pred[1], 0.0, 1.0))
            validity_logit = float(pred[2]) if has_validity_head else None

            active_turn_cap = (
                cv2.getTrackbarPos("Turn Cap", WINDOW_NAME) if not args.no_gui else args.turn_pwm_cap
            )
            step_now = time.perf_counter()
            step_res = tracker.step(
                paused=ui_state.paused,
                prev_paused=prev_paused,
                x_raw=x_raw,
                validity_logit=validity_logit,
                has_validity_head=has_validity_head,
                validity_threshold=args.validity_threshold,
                loss_patience=args.loss_patience,
                base_pwm=args.base_pwm,
                kp=args.kp,
                kd=args.kd,
                ema_alpha=args.ema_alpha,
                deadband=args.deadband,
                turn_boost=args.turn_boost,
                min_inner_pwm=args.min_inner_pwm,
                mode=args.mode,
                turn_pwm_cap=active_turn_cap,
                now_mono=step_now,
            )
            ui_state.paused = step_res.paused
            if step_res.stop_reason is not None:
                ui_state.stop_reason = step_res.stop_reason

            validity_score = step_res.validity_score
            target_valid = step_res.target_valid
            x_smooth = step_res.x_smooth
            calc_sol, calc_sag = step_res.calc_sol, step_res.calc_sag
            direction, error = step_res.direction, step_res.error
            calc_cmd = step_res.calc_cmd
            planned_cmd = step_res.planned_cmd
            planned_sol, planned_sag = step_res.planned_sol, step_res.planned_sag

            now_mono = time.perf_counter()
            prev_paused = ui_state.paused
            immediate_stop = step_res.immediate_stop
            tx_sent = False
            if ser is not None and (immediate_stop or (now_mono - last_send_mono >= send_interval)):
                ser.write((planned_cmd + "\n").encode("ascii"))
                last_send_mono = now_mono
                tx_sent = True
                while ser.in_waiting > 0:
                    line = ser.readline().decode("utf-8", errors="ignore").strip()
                    if line:
                        print(f"[ESP32] {line}")

            cmd_sent = planned_cmd if tx_sent else ""
            sent_sol = planned_sol if tx_sent else ""
            sent_sag = planned_sag if tx_sent else ""
            cmd_sent_display = planned_cmd if tx_sent else (f"DRY({planned_cmd})" if ser is None else "BEKLEME")

            loop_fps = 1.0 / max(1e-6, now_mono - prev_mono)
            prev_mono = now_mono
            elapsed_s = now_mono - start_mono
            frame_id += 1

            manual_mark = 1 if ui_state.manual_mark_pending else 0
            if manual_mark:
                ui_state.manual_marks.append(
                    {"frame_id": frame_id, "monotonic_s": round(now_mono, 6), "elapsed_s": round(elapsed_s, 3)}
                )
                ui_state.manual_mark_pending = False

            rec_stats = overlay_recorder.stats() if overlay_recorder is not None else None
            need_canvas = (not args.no_gui) or (overlay_recorder is not None and overlay_recorder.is_active)
            canvas: Optional[np.ndarray] = None
            if need_canvas:
                canvas = render_control_dashboard(
                    frame=frame,
                    state=ui_state,
                    frame_id=frame_id,
                    elapsed_s=elapsed_s,
                    x_raw=x_raw,
                    y_raw=y_raw,
                    x_smooth=x_smooth,
                    crop_top_px=crop_top_px,
                    has_validity_head=has_validity_head,
                    validity_score=validity_score,
                    target_valid=target_valid,
                    direction=direction,
                    calc_cmd=calc_cmd,
                    calc_sol=calc_sol,
                    calc_sag=calc_sag,
                    cmd_sent_display=cmd_sent_display,
                    error=error,
                    infer_ms=infer_ms,
                    loop_fps=loop_fps,
                    rec_stats=rec_stats,
                    stall_boost_outer=step_res.stall_boost_outer,
                )

            rec_frame_idx = 0
            if overlay_recorder is not None and canvas is not None:
                rec_frame_idx = overlay_recorder.enqueue(canvas, frame_id, now_mono)
            if raw_recorder is not None:
                raw_recorder.enqueue(frame, frame_id, now_mono)

            csv_writer.writerow(
                [
                    frame_id,
                    round(now_mono, 6),
                    round(elapsed_s, 3),
                    round(x_raw, 4),
                    round(y_raw, 4),
                    round(x_smooth, 4) if x_smooth is not None else "",
                    round(validity_score, 4) if validity_score is not None else "",
                    int(target_valid) if has_validity_head else "",
                    "PAUSED" if ui_state.paused else "RUNNING",
                    ui_state.stop_reason,
                    direction,
                    calc_cmd,
                    calc_sol,
                    calc_sag,
                    planned_cmd,
                    cmd_sent,
                    sent_sol,
                    sent_sag,
                    round(infer_ms, 2),
                    round(loop_fps, 2),
                    rec_stats["actual_rec_fps"] if rec_stats else 0.0,
                    rec_stats["dropped_frames"] if rec_stats else 0,
                    rec_frame_idx,
                    manual_mark,
                ]
            )

            if not args.no_gui and canvas is not None:
                cv2.imshow(WINDOW_NAME, canvas)
                key = cv2.waitKey(1) & 0xFF
                if ui_state.quit_requested or key in (ord("q"), ord("Q"), 27):
                    ui_state.paused = True
                    ui_state.stop_reason = "CIKIS"
                    break
                if key == ord(" ") and ui_state.can_start:
                    ui_state.paused = not ui_state.paused
                    ui_state.stop_reason = "KULLANICI_STOP" if ui_state.paused else "YOK"
                    if ser is not None and ui_state.paused:
                        ser.write(b"X\n")
                elif key in (ord("m"), ord("M")):
                    ui_state.manual_mark_pending = True

    except KeyboardInterrupt:
        ui_state.paused = True
        ui_state.stop_reason = "CTRL_C"
        print("\nKullanici tarafindan durduruldu.")
    finally:
        if trt_engine is not None:
            trt_engine.close()
        if ser is not None:
            ser.write(b"X\n")
            time.sleep(0.1)
            ser.close()
        cap.release()
        if not args.no_gui:
            cv2.destroyAllWindows()
        csv_file.close()

        overlay_final = overlay_recorder.close() if overlay_recorder is not None else None
        raw_final = raw_recorder.close() if raw_recorder is not None else None
        session_meta = {
            "session_id": stamp,
            "track_version": args.track_version,
            "created_at": datetime.now().isoformat(),
            "software_git_rev": get_git_revision(),
            "backend": backend_label,
            "engine_path": str(active_engine) if active_engine is not None else None,
            "checkpoint": {
                "path": str(args.ckpt),
                "sha256": ckpt_sha256,
                "has_validity_head": has_validity_head,
                "img_width": img_width,
                "img_height": img_height,
                "crop_top_frac": crop_top_frac,
            },
            "control_params": {
                "base_pwm": args.base_pwm,
                "kp": args.kp,
                "kd": args.kd,
                "ema_alpha": args.ema_alpha,
                "deadband": args.deadband,
                "turn_boost": args.turn_boost,
                "turn_pwm_cap": active_turn_cap if "active_turn_cap" in locals() else args.turn_pwm_cap,
                "min_inner_pwm": args.min_inner_pwm,
                "validity_threshold": args.validity_threshold if has_validity_head else None,
                "loss_patience": args.loss_patience if has_validity_head else None,
                "mode": args.mode,
                "dry_run": args.dry_run,
            },
            "camera_settings": {
                "camera_index": args.camera,
                "width": cam_w,
                "height": cam_h,
                "requested_fps": 30,
                "backend": "CAP_ANY" if args.no_v4l2 else "CAP_V4L2",
            },
            "recording": {
                "enabled": not args.no_record,
                "record_raw": args.record_raw,
                "overlay": overlay_final,
                "raw": raw_final,
            },
            "manual_marks": ui_state.manual_marks,
            "total_frames": frame_id,
            "measured_camera_to_motor_latency": "not_measured",
        }
        (log_dir / "session.json").write_text(json.dumps(session_meta, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Guvenli durus gonderildi (X). Kayit paketi: {log_dir}")


if __name__ == "__main__":
    main()
