"""Autonomous lane-following controller on Jetson communicating with ESP32-S3.

Reads camera frames, runs LaneCNN to predict target (x, y) and optional
validity score, computes smooth differential PWM commands (M,<sol>,<sag> / X),
renders an interactive Start/Stop desktop panel, and records annotated video
plus synchronized telemetry.csv and session.json in a background thread.
"""

from __future__ import annotations

import argparse
import os
import signal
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
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

from ml.lane.model import LaneCNN
from ml.signs.crosswalk_action import CrosswalkActionController
from ml.signs.runtime_observer import CrosswalkObserver, StopSignObserver
from ml.signs.stop_action import StopActionController
from start_boost import StartBoost

WINDOW_NAME = "Otonom Serit Takibi (Jetson -> ESP32)"
PANEL_HEIGHT = 54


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


def preprocess_frame(
    bgr: np.ndarray,
    img_width: int,
    img_height: int,
    crop_top_frac: float,
) -> Tuple[torch.Tensor, int, int, int]:
    """Crop top background, resize to model input, and return CHW float tensor."""
    orig_h, orig_w = bgr.shape[:2]
    crop_top_px = int(round(orig_h * crop_top_frac))
    cropped = bgr[crop_top_px:, :] if crop_top_px > 0 else bgr
    rgb = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (img_width, img_height), interpolation=cv2.INTER_AREA)
    tensor = torch.from_numpy(resized).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    return tensor, orig_w, orig_h, crop_top_px


def compute_corner_speed_scale(
    turn: float,
    corner_slowdown: float = 0.0,
    min_corner_scale: float = 0.60,
) -> float:
    """Return speed scale in [min_corner_scale, 1.0] for Slow In, Fast Out cornering."""
    min_scale = max(0.1, min(1.0, float(min_corner_scale)))
    slowdown = max(0.0, float(corner_slowdown))
    return max(min_scale, 1.0 - slowdown * turn) if slowdown > 0.0 else 1.0


def compute_differential_pwm(
    x_smooth: float,
    d_error: float,
    base_pwm: int,
    kp: float,
    kd: float,
    deadband: float,
    turn_boost: int = 75,
    min_inner_pwm: int = 0,
    corner_slowdown: float = 0.0,
    min_corner_scale: float = 0.60,
    min_outer_pwm: int = 60,
) -> Tuple[int, int, str, float]:
    """Convert smoothed x target and derivative into left/right PWM values (PD control)."""
    raw_error = x_smooth - 0.5
    if abs(raw_error) <= deadband:
        return base_pwm, base_pwm, "DUZ", raw_error

    eff_error = raw_error + kd * d_error
    if abs(eff_error) <= deadband:
        return base_pwm, base_pwm, "DUZ", raw_error

    turn = min(1.0, (abs(eff_error) - deadband) * kp)
    speed_scale = compute_corner_speed_scale(turn, corner_slowdown, min_corner_scale)

    eff_base_pwm = base_pwm * speed_scale
    eff_boost = turn_boost * speed_scale
    inner_pwm = int(round(eff_base_pwm * (1.0 - turn) + min_inner_pwm * turn))
    if -55 <= inner_pwm <= -1:
        inner_pwm = -65 if (turn > 0.5 and min_inner_pwm <= -65) else 0
    outer_floor = max(0, min(255, int(min_outer_pwm)))
    outer_pwm = min(255, max(outer_floor, int(round(eff_base_pwm + turn * eff_boost))))

    if eff_error < 0:
        return inner_pwm, outer_pwm, "SOL", raw_error
    return outer_pwm, inner_pwm, "SAG", raw_error


class LeftTurnHold:
    """Keep the first full left command for one second on this test profile."""

    def __init__(self, outer_pwm):
        self.full_command = f"M,0,{outer_pwm}"
        self.until = 0.0
        self.was_full = False

    def command(self, now, command, right_turn):
        if command == "X" or right_turn:
            self.until = 0.0
            self.was_full = False
        if now < self.until:
            return self.full_command
        return command

    def sent(self, now, requested, actual):
        full = requested == actual == self.full_command
        if full and not self.was_full and now >= self.until:
            self.until = now + 1.0
        # A held command cannot re-arm the timer.
        self.was_full = actual == self.full_command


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
    speed_scale: float = 1.0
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
        corner_slowdown: float = 0.0,
        min_corner_scale: float = 0.60,
        min_outer_pwm: int = 60,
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

        speed_scale = 1.0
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
                corner_slowdown,
                min_corner_scale,
                min_outer_pwm,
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
            if direction in ("SOL", "SAG"):
                eff_error = (self.x_smooth - 0.5) + kd * d_error
                turn = min(1.0, max(0.0, (abs(eff_error) - deadband) * kp))
                speed_scale = compute_corner_speed_scale(turn, corner_slowdown, min_corner_scale)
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
            speed_scale=speed_scale,
            stall_boost_outer=stall_boost_outer,
            stall_boost_inner=stall_boost_inner,
        )


class _TRTModelAdapter:
    """Wraps TRTEngine so existing model(tensor) call sites run on Jetson GPU via TensorRT FP16."""

    def __init__(self, engine_path: Path) -> None:
        from runtime.jetson.trt_engine import TRTEngine

        self.engine = TRTEngine(engine_path)
        self.backend_name = "tensorrt-fp16"

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        arr = tensor.detach().cpu().numpy()
        out = self.engine.infer(arr)
        return torch.from_numpy(np.asarray(out, dtype=np.float32))

    def close(self) -> None:
        self.engine.close()


def load_lane_model(
    ckpt_path: Path,
    force_cpu: bool,
    use_trt: bool = False,
) -> Tuple[Any, torch.device, int, int, float, bool]:
    """Load LaneCNN on PyTorch CUDA FP32 by default (no silent CPU fallback)."""
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint bulunamadi: {ckpt_path}")

    engine_path = ckpt_path.with_suffix(".engine")
    if use_trt and not force_cpu and engine_path.exists():
        try:
            meta_path = Path(str(engine_path) + ".json")
            if meta_path.exists():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                img_width = int(meta.get("img_width", 224))
                img_height = int(meta.get("img_height", 128))
                crop_top_frac = float(meta.get("crop_top_frac", 0.15))
                has_validity_head = bool(meta.get("has_validity_head", False))
            else:
                ckpt_tmp = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                ca = ckpt_tmp.get("args", {})
                img_width = int(ca.get("img_width", 224))
                img_height = int(ca.get("img_height", 128))
                crop_top_frac = float(ca.get("crop_top_frac", 0.15))
                hw = ckpt_tmp["model_state"].get("regressor.4.weight")
                has_validity_head = bool(ca.get("predict_validity", False)) or (
                    hw is not None and hw.shape[0] == 3
                )
            adapter = _TRTModelAdapter(engine_path)
            print(f"TensorRT FP16 GPU aktif: {engine_path}")
            return adapter, torch.device("cpu"), img_width, img_height, crop_top_frac, has_validity_head
        except Exception as exc:
            print(f"TensorRT yukleme uyarisi ({exc}); PyTorch CUDA'ya geciliyor.")

    if force_cpu:
        device = torch.device("cpu")
    else:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA kullanilamiyor; serit modeli sessizce CPU'ya dusurulemez (--cpu ile acikca secilmedikce).")
        device = torch.device("cuda:0")

    if pathlib.os.name != "nt":
        pathlib.WindowsPath = pathlib.PosixPath  # type: ignore[misc]

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ckpt_args = ckpt.get("args", {})
    img_width = int(ckpt_args.get("img_width", 224))
    img_height = int(ckpt_args.get("img_height", 128))
    crop_top_frac = float(ckpt_args.get("crop_top_frac", 0.15))

    state_dict = ckpt["model_state"]
    head_weight = state_dict.get("regressor.4.weight")
    has_validity_head = bool(ckpt_args.get("predict_validity", False)) or (
        head_weight is not None and head_weight.shape[0] == 3
    )

    model = LaneCNN(dropout=0.2, predict_validity=has_validity_head).to(device=device, dtype=torch.float32)
    model.load_state_dict(state_dict)
    model.eval()

    param_dev = next(model.parameters()).device
    if device.type == "cuda":
        if param_dev.type != "cuda":
            raise RuntimeError(f"LaneCNN parametreleri CUDA'da degil: {param_dev}")
        with torch.inference_mode():
            dummy = torch.zeros((1, 3, img_height, img_width), dtype=torch.float32, device=device)
            _ = model(dummy)
            torch.cuda.synchronize(device)
        print(f"LaneCNN CUDA dogrulandi: param={param_dev} | input={dummy.device} | dtype=fp32")

    return model, device, img_width, img_height, crop_top_frac, has_validity_head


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
    stop_obs: Optional[Dict[str, Any]] = None,
    crosswalk_obs: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    """Render unobstructed camera frame (target vector + sign boxes only) + compact bottom telemetry strip."""
    orig_h, orig_w = frame.shape[:2]
    state.buttons = compute_button_rects(orig_w, orig_h)

    raw_px = int(round(x_raw * orig_w))
    raw_py = int(round(y_raw * (orig_h - crop_top_px) + crop_top_px))

    canvas = np.zeros((orig_h + PANEL_HEIGHT, orig_w, 3), dtype=np.uint8)
    canvas[:orig_h, :] = frame

    # Subtle center reference line (non-intrusive)
    cv2.line(canvas, (orig_w // 2, crop_top_px), (orig_w // 2, orig_h), (95, 100, 110), 1, cv2.LINE_AA)

    if (not has_validity_head or target_valid) and x_smooth is not None:
        smooth_px = int(round(x_smooth * orig_w))
        cv2.line(canvas, (orig_w // 2, orig_h), (smooth_px, raw_py), (0, 210, 255), 2, cv2.LINE_AA)
        cv2.circle(canvas, (smooth_px, raw_py), 10, (0, 210, 255), 2, cv2.LINE_AA)
        cv2.circle(canvas, (raw_px, raw_py), 4, (40, 60, 235), -1, cv2.LINE_AA)
    else:
        cv2.circle(canvas, (raw_px, raw_py), 10, (130, 130, 130), 2, cv2.LINE_AA)
        warn_lbl = "HEDEF YOK"
        (wtw, wth), _ = cv2.getTextSize(warn_lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.72, 2)
        wx = (orig_w - wtw) // 2
        wy = orig_h // 2
        cv2.rectangle(canvas, (wx - 12, wy - wth - 10), (wx + wtw + 12, wy + 10), (20, 20, 120), -1)
        cv2.putText(canvas, warn_lbl, (wx, wy), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)

    # STOP sign bounding boxes only (zero top bars covering camera view)
    stop_summary = "STOP: KAPALI"
    stop_col = (145, 152, 165)
    if stop_obs is not None:
        st = stop_obs.get("status", "disabled")
        dets = stop_obs.get("detections", []) if st == "detected" else []
        for det in dets:
            bx1 = int(round(max(0.0, min(float(orig_w - 1), float(det["x1"])))))
            by1 = int(round(max(0.0, min(float(orig_h - 1), float(det["y1"])))))
            bx2 = int(round(max(0.0, min(float(orig_w - 1), float(det["x2"])))))
            by2 = int(round(max(0.0, min(float(orig_h - 1), float(det["y2"])))))
            sc = float(det.get("score", 0.0))
            lbl = f"STOP {sc:.2f}"
            cv2.rectangle(canvas, (bx1, by1), (bx2, by2), (45, 55, 235), 2)
            (ltw, lth), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.54, 2)
            ly = max(lth + 8, by1)
            cv2.rectangle(canvas, (bx1, ly - lth - 6), (bx1 + ltw + 8, ly), (45, 55, 235), -1)
            cv2.putText(canvas, lbl, (bx1 + 4, ly - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 255, 255), 1, cv2.LINE_AA)

        act_cfg = stop_obs.get("action_config") or {}
        act_dec = stop_obs.get("action_decision") or {}
        act_state = act_dec.get("state", "ARMED")
        if act_cfg.get("enabled", False):
            if act_state == "DELAYING":
                act_tag = f"GEC:{float(act_dec.get('delay_remaining_s', 0.0)):.1f}s"
            else:
                act_tag = f"DURMA:{act_state}"
        else:
            act_tag = "GOZLEM"
        if st == "detected":
            stop_summary = f"STOP[{act_tag}]: TESPIT {stop_obs.get('max_score', 0.0):.2f}"
            stop_col = (40, 185, 255) if act_state == "DELAYING" else (80, 100, 255)
        elif st == "no_detection":
            stop_summary = f"STOP[{act_tag}]: YOK ({stop_obs.get('gpu_ms', 0.0):.1f}ms)"
            stop_col = (40, 185, 255) if act_state == "DELAYING" else (155, 200, 165)
        elif st == "error":
            stop_summary = f"STOP: HATA"
            stop_col = (60, 160, 255)

    # Crosswalk bounding boxes only (zero top bars covering camera view)
    cw_summary = "YAYA: KAPALI"
    cw_col = (145, 152, 165)
    if crosswalk_obs is not None:
        cw_st = crosswalk_obs.get("status", "disabled")
        cw_stale = bool(crosswalk_obs.get("stale", True))
        cw_dets = crosswalk_obs.get("detections", []) if (cw_st == "detected" and not cw_stale) else []
        for det in cw_dets:
            bx1 = int(round(max(0.0, min(float(orig_w - 1), float(det["x1"])))))
            by1 = int(round(max(0.0, min(float(orig_h - 1), float(det["y1"])))))
            bx2 = int(round(max(0.0, min(float(orig_w - 1), float(det["x2"])))))
            by2 = int(round(max(0.0, min(float(orig_h - 1), float(det["y2"])))))
            sc = float(det.get("score", 0.0))
            lbl = f"YAYA {sc:.2f}"
            cv2.rectangle(canvas, (bx1, by1), (bx2, by2), (245, 195, 40), 2)
            (ltw, lth), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.54, 2)
            ly = max(lth + 8, by1)
            cv2.rectangle(canvas, (bx1, ly - lth - 6), (bx1 + ltw + 8, ly), (245, 195, 40), -1)
            cv2.putText(canvas, lbl, (bx1 + 4, ly - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (15, 15, 15), 1, cv2.LINE_AA)

        cw_act_cfg = crosswalk_obs.get("action_config") or {}
        cw_act_dec = crosswalk_obs.get("action_decision") or {}
        cw_act_st = cw_act_dec.get("state", "ARMED")
        if cw_act_cfg.get("enabled", False):
            if cw_act_st == "DELAYING":
                cw_tag = f"GEC:{float(cw_act_dec.get('delay_remaining_s', 0.0)):.1f}s"
            elif cw_act_st == "HOLDING":
                cw_tag = f"BEK:{float(cw_act_dec.get('hold_remaining_s', 0.0)):.1f}s"
            elif cw_act_st == "COOLDOWN":
                cw_tag = f"CD:{float(cw_act_dec.get('cooldown_remaining_s', 0.0)):.1f}s"
            elif cw_act_st == "STOPPED_LATCH":
                cw_tag = "DUR"
            elif cw_act_st == "OFF":
                cw_tag = "KAPALI"
            else:
                cw_tag = "ACIK"
        else:
            cw_tag = "KAPALI"
        if cw_st == "detected" and not cw_stale:
            cw_summary = f"YAYA[{cw_tag}]: TESPIT {crosswalk_obs.get('max_score', 0.0):.2f}"
            cw_col = (245, 210, 80)
        elif cw_st == "no_detection":
            cw_summary = f"YAYA[{cw_tag}]: YOK ({crosswalk_obs.get('gpu_ms', 0.0):.1f}ms)"
            cw_col = (245, 210, 80) if cw_act_st in ("DELAYING", "HOLDING", "STOPPED_LATCH") else (155, 200, 165)
        elif cw_st == "error":
            cw_summary = "YAYA: HATA"
            cw_col = (60, 160, 255)

    # Compact telemetry footer strictly BELOW the camera frame (0% camera obstruction)
    cv2.rectangle(canvas, (0, orig_h), (orig_w, orig_h + PANEL_HEIGHT), (18, 20, 24), -1)
    cv2.line(canvas, (0, orig_h), (orig_w, orig_h), (48, 54, 64), 1)

    boost_txt = f" +{stall_boost_outer}" if stall_boost_outer > 0 else ""
    status_badge = f"DURDU ({state.stop_reason})" if state.paused else f"OTONOM | {direction}{boost_txt}"
    status_color = (70, 165, 245) if state.paused else (85, 210, 120)

    row1_y = orig_h + 21
    row2_y = orig_h + 43

    row1_left = (
        f"{status_badge}   PWM: L={calc_sol} R={calc_sag} ({cmd_sent_display})   "
        f"Err: {error:+.3f}   Infer: {infer_ms:.1f}ms   {loop_fps:.1f} FPS"
    )
    cv2.putText(canvas, row1_left, (14, row1_y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, status_color, 1, cv2.LINE_AA)

    if rec_stats is not None:
        if rec_stats.get("error"):
            rec_txt = f"KAYIT HATA"
            rec_color = (60, 75, 245)
        else:
            rec_txt = f"REC {rec_stats['actual_rec_fps']:.0f}fps (drop:{rec_stats['dropped_frames']})"
            rec_color = (75, 85, 250)
    else:
        rec_txt = "KAYIT: BEKLEMEDE"
        rec_color = (125, 132, 145)
    (rtw, _), _ = cv2.getTextSize(rec_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
    if rec_stats is not None and not rec_stats.get("error"):
        cv2.circle(canvas, (orig_w - rtw - 24, row1_y - 5), 5, (55, 65, 245), -1, cv2.LINE_AA)
    cv2.putText(canvas, rec_txt, (orig_w - rtw - 14, row1_y), cv2.FONT_HERSHEY_SIMPLEX, 0.46, rec_color, 1, cv2.LINE_AA)

    val_txt = (
        f"Val: {validity_score:.2f}"
        if (has_validity_head and validity_score is not None)
        else "Val: -"
    )
    cv2.putText(canvas, stop_summary, (14, row2_y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, stop_col, 1, cv2.LINE_AA)
    (stw, _), _ = cv2.getTextSize(stop_summary, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    cw_x = 14 + stw + 26
    cv2.putText(canvas, cw_summary, (cw_x, row2_y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, cw_col, 1, cv2.LINE_AA)
    (ctw, _), _ = cv2.getTextSize(cw_summary, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    cv2.putText(canvas, val_txt, (cw_x + ctw + 26, row2_y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 186, 198), 1, cv2.LINE_AA)

    meta_right = f"#{frame_id}   t={elapsed_s:.1f}s"
    (mtw, _), _ = cv2.getTextSize(meta_right, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
    cv2.putText(canvas, meta_right, (orig_w - mtw - 14, row2_y), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (140, 148, 160), 1, cv2.LINE_AA)
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description="Jetson + ESP32-S3 otonom serit takibi ve analiz kaydi.")
    parser.add_argument("--ckpt", type=Path, default=Path("checkpoints/lane_kitkatv3_224x128_best.pt"))
    parser.add_argument("--port", type=str, default="/dev/ttyACM0", help="ESP32 seri portu.")
    parser.add_argument("--baud", type=int, default=115200, help="Seri hiz.")
    parser.add_argument("--camera", type=int, default=0, help="Kamera indeksi.")
    parser.add_argument("--base-pwm", type=int, default=60, help="Temel ileri PWM komutu (0-255).")
    parser.add_argument("--kp", type=float, default=4.5, help="Viraj donus kazanci (P).")
    parser.add_argument("--kd", type=float, default=1.2, help="Salinim sonumleme kazanci (D).")
    parser.add_argument("--ema-alpha", type=float, default=0.45, help="EMA yumusatma katsayisi.")
    parser.add_argument("--deadband", type=float, default=0.04, help="Duz gitme toleransi.")
    parser.add_argument("--turn-pwm-cap", type=int, choices=range(1, 256), metavar="PWM", default=200, help="Dönüş komutunda dış teker PWM sınırı.")
    parser.add_argument("--turn-boost", type=int, default=75, help="Virajda dis teker ek PWM komutu.")
    parser.add_argument("--min-inner-pwm", type=int, default=0, help="Tam donuste ic teker PWM komutu.")
    parser.add_argument("--corner-slowdown", type=float, default=0.28, help="Viraj yavaslatma katsayisi (0.0-1.0).")
    parser.add_argument("--min-corner-scale", type=float, default=0.60, help="Virajda en dusuk hiz carpani (0.1-1.0).")
    parser.add_argument("--min-outer-pwm", type=int, default=60, help="Virajda dis teker alt PWM siniri (0-255).")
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
    parser.add_argument("--use-trt", action="store_true", help="Serit modeli icin varsa TensorRT FP16 motorunu kullan (varsayilan PyTorch CUDA FP32).")
    parser.add_argument("--stop-ckpt", type=Path, default=Path("checkpoints/sign_stop_v2_512x288_best.pt"), help="STOP gozlem modeli checkpoint yolu.")
    parser.add_argument("--no-stop", action="store_true", help="Baslangicta STOP gozlem modelini kapali baslat.")
    parser.add_argument("--stop-thresh", type=float, default=None, help="STOP goruntuleme/tetikleme esigi (varsayilan checkpoint esigi).")
    parser.add_argument("--stop-min-interval", type=float, default=0.0, help="STOP cikarimi arasi minimum sure (sn).")
    parser.add_argument("--stop-action-off", action="store_true", help="STOP tabelasi goruldugunde otomatik durmayi kapat (yalnizca gozlem).")
    parser.add_argument("--stop-confirm-frames", type=int, default=1, help="STOP durmasi icin ardisik tespit karesi (1=gorur gormez dur).")
    parser.add_argument("--stop-hold-sec", type=float, default=0.0, help="STOP durma suresi (0=tam dur ve START bekle, >0=sureli durup devam et).")
    parser.add_argument("--stop-cooldown-sec", type=float, default=4.0, help="Yeniden baslatma sonrasi ayni STOP tabelasini yoksayma suresi (sn).")
    parser.add_argument("--stop-delay-sec", type=float, default=1.0, help="STOP tespitinden durmaya gecmeden onceki gecikme suresi (sn).")
    parser.add_argument("--stop-min-score", type=float, default=0.70, help="STOP durma tetiklemesi icin minimum guven skoru (0.0-1.0).")
    parser.add_argument("--crosswalk-ckpt", type=Path, default=Path("checkpoints/sign_crosswalk_v2_512x288_best.pt"), help="Yaya gecidi gozlem modeli checkpoint yolu.")
    parser.add_argument("--no-crosswalk", action="store_true", help="Baslangicta yaya gecidi gozlem modelini kapali baslat.")
    parser.add_argument("--crosswalk-thresh", type=float, default=None, help="Yaya gecidi goruntuleme esigi (varsayilan checkpoint esigi: 0.20).")
    parser.add_argument("--crosswalk-nms-iou", type=float, default=None, help="Yaya gecidi NMS IoU esigi (varsayilan checkpoint esigi: 0.20).")
    parser.add_argument("--crosswalk-min-interval", type=float, default=0.0, help="Yaya gecidi cikarimi arasi minimum sure (sn).")
    parser.add_argument("--crosswalk-action-off", action="store_true", help="Yaya gecidi goruldugunde otomatik durmayi kapat (yalnizca gozlem).")
    parser.add_argument("--crosswalk-confirm-frames", type=int, default=1, help="Yaya gecidi durmasi icin ardisik tespit karesi.")
    parser.add_argument("--crosswalk-delay-sec", type=float, default=2.0, help="Yaya gecidi tespitinden durmaya gecmeden onceki gecikme suresi (sn).")
    parser.add_argument("--crosswalk-min-score", type=float, default=0.0, help="Yaya gecidi durma tetiklemesi icin minimum guven skoru (0.0-1.0).")
    parser.add_argument("--crosswalk-hold-sec", type=float, default=0.0, help="Yaya gecidi durma suresi (0=tam dur ve START bekle, >0=sureli durup devam et).")
    parser.add_argument("--crosswalk-cooldown-sec", type=float, default=4.0, help="Yeniden baslatma sonrasi ayni yaya gecidini yoksayma suresi (sn).")
    parser.add_argument("--track-version", type=str, default="track_v1", help="Pist surumu metadata etiketi (orn. track_v2).")
    parser.add_argument("--web-token", default=os.environ.get("RC_WEB_TOKEN"))
    parser.add_argument("--web-port", type=int, default=8080)
    args = parser.parse_args()
    if not args.web_token or len(args.web_token) < 24:
        parser.error("RC_WEB_TOKEN en az 24 karakter olmalidir")
    if args.start_running or not args.no_gui:
        parser.error("Web modu --no-gui gerektirir ve --start-running desteklemez")

    ui_state = ControlUIState(paused=False if (args.no_gui and args.start_running) else True)

    active_ckpt = args.ckpt
    model, device, img_width, img_height, crop_top_frac, has_validity_head = load_lane_model(
        active_ckpt, args.cpu, use_trt=args.use_trt
    )
    lane_device_str = (
        getattr(model, "backend_name", str(device))
        if not isinstance(model, torch.nn.Module)
        else f"{next(model.parameters()).device} (fp32)"
    )
    ui_state.model_ready = True
    ckpt_sha256 = file_sha256(active_ckpt)
    print(f"Serit modeli yuklendi ({lane_device_str}) | Giris: {img_width}x{img_height} | Gecerlilik cikisi: {has_validity_head}")

    stop_observer = StopSignObserver(
        ckpt_path=args.stop_ckpt,
        enabled=(not args.no_stop) and (not args.cpu),
        display_thresh=args.stop_thresh,
        min_interval_s=args.stop_min_interval,
        device_str="cuda:0",
    )
    stop_action = StopActionController(
        enabled=(not args.stop_action_off) and (stop_observer.model is not None),
        confirm_frames=args.stop_confirm_frames,
        hold_sec=args.stop_hold_sec,
        cooldown_sec=args.stop_cooldown_sec,
        delay_sec=args.stop_delay_sec,
        min_score=args.stop_min_score,
    )
    if stop_observer.model is not None:
        print(
            f"STOP modeli yuklendi ({stop_observer.param_device}, input={stop_observer.input_device}, {stop_observer.dtype_str}) "
            f"| Giris: {stop_observer.input_w}x{stop_observer.input_h} | Esik: {stop_observer.display_thresh:.3f} "
            f"| Otomatik durma: {'ACIK' if stop_action.enabled else 'KAPALI'} "
            f"(confirm={stop_action.confirm_frames}, delay={stop_action.delay_sec}s, min_score={stop_action.min_score:.2f}, hold={stop_action.hold_sec}s, cooldown={stop_action.cooldown_sec}s)"
        )
    else:
        print(f"[UYARI] STOP modeli aktif degil: {stop_observer.get_snapshot(0, time.monotonic()).get('error')}")

    crosswalk_observer = CrosswalkObserver(
        ckpt_path=args.crosswalk_ckpt,
        enabled=(not args.no_crosswalk) and (not args.cpu),
        display_thresh=args.crosswalk_thresh,
        nms_iou=args.crosswalk_nms_iou,
        min_interval_s=args.crosswalk_min_interval,
        device_str="cuda:0",
    )
    crosswalk_action = CrosswalkActionController(
        enabled=(not args.crosswalk_action_off) and (crosswalk_observer.model is not None),
        confirm_frames=args.crosswalk_confirm_frames,
        hold_sec=args.crosswalk_hold_sec,
        cooldown_sec=args.crosswalk_cooldown_sec,
        delay_sec=args.crosswalk_delay_sec,
        min_score=args.crosswalk_min_score,
    )
    if crosswalk_observer.model is not None:
        print(
            f"Yaya gecidi modeli yuklendi ({crosswalk_observer.param_device}, input={crosswalk_observer.input_device}, {crosswalk_observer.dtype_str}) "
            f"| Giris: {crosswalk_observer.input_w}x{crosswalk_observer.input_h} | Esik: {crosswalk_observer.display_thresh:.3f} "
            f"| NMS IoU: {crosswalk_observer.nms_iou:.2f} | Otomatik durma: {'ACIK' if crosswalk_action.enabled else 'KAPALI'} "
            f"(confirm={crosswalk_action.confirm_frames}, delay={crosswalk_action.delay_sec}s, min_score={crosswalk_action.min_score:.2f}, hold={crosswalk_action.hold_sec}s, cooldown={crosswalk_action.cooldown_sec}s)"
        )
    else:
        print(f"[UYARI] Yaya gecidi modeli aktif degil: {crosswalk_observer.get_snapshot(0, time.monotonic()).get('error')}")

    ser = None
    if not args.dry_run:
        import serial  # pyserial

        serial_port = args.port
        if not Path(serial_port).exists() and Path("/dev/ttyACM0").exists():
            print(f"[UYARI] Seri port bulunamadi ({serial_port}), /dev/ttyACM0 deneniyor.")
            serial_port = "/dev/ttyACM0"
        ser = serial.Serial(serial_port, args.baud, timeout=0.05)
        ser.write(b"X\n")
        time.sleep(2.0)
        ser.reset_input_buffer()
        ser.write(b"X\n")
        print(f"ESP32 baglandi: {serial_port} @ {args.baud}")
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
    completed_overlay_runs: List[Dict[str, object]] = []
    completed_raw_runs: List[Dict[str, object]] = []
    auto_rec_run_idx = 0

    if not args.no_gui:
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(WINDOW_NAME, handle_ui_mouse, ui_state)

    from web_control import Control, DEFAULT_AUTO_CONFIG, serve
    initial_auto_config = dict(DEFAULT_AUTO_CONFIG)
    initial_auto_config["ckpt"] = str(active_ckpt)
    web_control = Control(
        ser,
        args.web_token,
        auto_config=initial_auto_config,
        ckpt_dir=Path("checkpoints"),
        stop_observer=stop_observer,
        stop_action=stop_action,
        crosswalk_observer=crosswalk_observer,
        crosswalk_action=crosswalk_action,
    )
    server = serve(web_control, "0.0.0.0", args.web_port)
    prev_paused = ui_state.paused
    was_stopped = True
    frame_id = 0
    tracker = LaneControlTracker()
    startup_boost = StartBoost(duration_ms=250, start_pwm=105, base_pwm=args.base_pwm, max_pwm=args.turn_pwm_cap)
    full_turn_pwm = min(args.turn_pwm_cap, args.base_pwm + args.turn_boost)
    left_hold = LeftTurnHold(full_turn_pwm) if (
        args.mode == "pwm" and (args.base_pwm, args.turn_boost) in ((60, 75), (60, 90), (55, 95), (50, 100), (40, 110), (47, 103))
        and args.min_inner_pwm == 0 and args.kp == 4.5
    ) else None
    hold_epoch = web_control.epoch
    start_mono = time.perf_counter()
    prev_mono = start_mono
    last_send_mono = 0.0
    send_interval = 0.05  # 20 Hz max serial rate

    print("Otonom surus hazir. START/STOP veya SPACE: Baslat/Durdur | M: Mudahale Isaretle | Q/ESC: Cikis.")

    def on_sigterm(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, on_sigterm)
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

            frame_captured_at = time.monotonic()
            pending_ckpt = web_control.consume_pending_ckpt()
            if pending_ckpt is not None:
                try:
                    new_ckpt_path = Path(pending_ckpt)
                    if hasattr(model, "close"):
                        model.close()
                    model, device, img_width, img_height, crop_top_frac, has_validity_head = load_lane_model(
                        new_ckpt_path, args.cpu, use_trt=args.use_trt
                    )
                    lane_device_str = (
                        getattr(model, "backend_name", str(device))
                        if not isinstance(model, torch.nn.Module)
                        else f"{next(model.parameters()).device} (fp32)"
                    )
                    active_ckpt = new_ckpt_path
                    ckpt_sha256 = file_sha256(active_ckpt)
                    tracker.x_smooth = None
                    tracker.prev_x_smooth = None
                    tracker.invalid_streak = 0
                    tracker._reset_stall()
                    web_control.finish_ckpt_load(str(active_ckpt), None)
                    print(f"Checkpoint degistirildi: {active_ckpt}")
                except Exception as exc:
                    ui_state.paused = True
                    ui_state.stop_reason = "MODEL_YUKLEME_HATASI"
                    web_control.stop("MODEL_YUKLEME_HATASI")
                    web_control.finish_ckpt_load(str(active_ckpt), str(exc))
                    print(f"[HATA] Checkpoint yuklenemedi ({pending_ckpt}): {exc}")

            web_control.sync(ui_state)
            cfg = web_control.get_auto_config()
            eff_base_pwm = int(cfg["base_pwm"])
            eff_turn_boost = int(cfg["turn_boost"])
            eff_turn_pwm_cap = int(cfg["turn_pwm_cap"])
            eff_kp = float(cfg["kp"])
            eff_kd = float(cfg["kd"])
            eff_ema_alpha = float(cfg["ema_alpha"])
            eff_deadband = float(cfg["deadband"])
            eff_corner_slowdown = float(cfg["corner_slowdown"])
            eff_min_corner_scale = float(cfg["min_corner_scale"])
            eff_min_outer_pwm = int(cfg["min_outer_pwm"])
            eff_min_inner_pwm = int(cfg["min_inner_pwm"])
            eff_boost_pwm = int(cfg["start_boost_pwm"])
            eff_boost_ms = int(cfg["start_boost_ms"])
            eff_relaunch_boost = bool(cfg["relaunch_boost"])
            startup_boost.base_pwm = eff_base_pwm
            startup_boost.start_pwm = eff_boost_pwm
            startup_boost.duration_ms = eff_boost_ms
            startup_boost.max_pwm = min(255, max(eff_turn_pwm_cap, eff_boost_pwm))

            # Submit raw frame to non-blocking STOP & Crosswalk visual observers (never blocks lane control)
            stop_observer.submit(frame_id + 1, frame_captured_at, frame)
            crosswalk_observer.submit(frame_id + 1, frame_captured_at, frame)

            t0 = time.perf_counter()
            tensor, _, _, crop_top_px = preprocess_frame(frame, img_width, img_height, crop_top_frac)
            lane_gpu_ms = 0.0
            with torch.inference_mode():
                inp = tensor.to(device=device, dtype=torch.float32, non_blocking=(device.type == "cuda"))
                if device.type == "cuda" and isinstance(model, torch.nn.Module):
                    ev_s = torch.cuda.Event(enable_timing=True)
                    ev_e = torch.cuda.Event(enable_timing=True)
                    ev_s.record()
                    out_t = model(inp)
                    ev_e.record()
                    torch.cuda.synchronize(device)
                    lane_gpu_ms = float(ev_s.elapsed_time(ev_e))
                    pred = out_t[0].detach().cpu().numpy()
                else:
                    pred = model(inp)[0].detach().cpu().numpy()
            infer_ms = (time.perf_counter() - t0) * 1000.0

            x_raw = float(np.clip(pred[0], 0.0, 1.0))
            y_raw = float(np.clip(pred[1], 0.0, 1.0))
            validity_logit = float(pred[2]) if has_validity_head else None

            step_res = tracker.step(
                paused=ui_state.paused,
                prev_paused=prev_paused,
                x_raw=x_raw,
                validity_logit=validity_logit,
                has_validity_head=has_validity_head,
                validity_threshold=args.validity_threshold,
                loss_patience=args.loss_patience,
                base_pwm=eff_base_pwm,
                kp=eff_kp,
                kd=eff_kd,
                ema_alpha=eff_ema_alpha,
                deadband=eff_deadband,
                turn_boost=eff_turn_boost,
                min_inner_pwm=eff_min_inner_pwm,
                mode=args.mode,
                corner_slowdown=eff_corner_slowdown,
                min_corner_scale=eff_min_corner_scale,
                min_outer_pwm=eff_min_outer_pwm,
                turn_pwm_cap=eff_turn_pwm_cap,
                now_mono=time.perf_counter(),
            )
            ui_state.paused = step_res.paused
            if step_res.paused and web_control.running:
                web_control.stop(step_res.stop_reason or "GUVENLIK_DURUSU")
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
            just_resumed = prev_paused and not ui_state.paused
            stop_obs_snap = stop_observer.get_snapshot(frame_id + 1, time.monotonic())
            stop_dec = stop_action.step(
                paused=ui_state.paused,
                just_resumed=just_resumed,
                stop_obs=stop_obs_snap,
                now_mono=now_mono,
            )
            stop_obs_snap["action_config"] = stop_action.get_config()
            stop_obs_snap["action_decision"] = stop_dec.to_dict()
            if stop_action.enabled:
                delay_txt = f"{stop_action.delay_sec:.1f} sn gecikmeli X" if stop_action.delay_sec > 0.0 else "görür görmez X"
                stop_obs_snap["mode_note"] = f"STOP'ta otomatik durma AKTİF ({delay_txt}, min_skor={stop_action.min_score:.2f})"
            else:
                stop_obs_snap["mode_note"] = "STOP gözlem modunda, sürüşe müdahale yok"

            crosswalk_obs_snap = crosswalk_observer.get_snapshot(frame_id + 1, time.monotonic())
            cw_dec = crosswalk_action.step(
                paused=ui_state.paused,
                just_resumed=just_resumed,
                crosswalk_obs=crosswalk_obs_snap,
                now_mono=now_mono,
            )
            crosswalk_obs_snap["action_config"] = crosswalk_action.get_config()
            crosswalk_obs_snap["action_decision"] = cw_dec.to_dict()
            crosswalk_obs_snap["mode_note"] = (
                f"Yaya geçidinde otomatik durma AKTİF (gecikme={crosswalk_action.delay_sec:.1f}s)"
                if crosswalk_action.enabled
                else "Yalnızca gözlem (sürüşe müdahale yok)"
            )

            is_moving_cmd = (not ui_state.paused) and target_valid and args.mode == "pwm" and (planned_sol != 0 or planned_sag != 0)
            trigger_boost = just_resumed or (eff_relaunch_boost and was_stopped and is_moving_cmd)
            planned_sol, planned_sag, boost_active = startup_boost.apply(
                now_mono, trigger_boost,
                ui_state.paused, target_valid, args.mode, planned_sol, planned_sag)
            if boost_active:
                planned_cmd = f"M,{planned_sol},{planned_sag}"
            if args.mode == "pwm" and direction in ("SOL", "SAG") and planned_cmd.startswith("M,"):
                peak = max(planned_sol, planned_sag)
                if peak > eff_turn_pwm_cap:
                    scale = eff_turn_pwm_cap / peak
                    planned_sol = round(planned_sol * scale)
                    planned_sag = round(planned_sag * scale)
                    planned_cmd = f"M,{planned_sol},{planned_sag}"
            requested_cmd = planned_cmd
            if left_hold is not None:
                if web_control.epoch != hold_epoch:
                    left_hold = LeftTurnHold(full_turn_pwm)
                    hold_epoch = web_control.epoch
                planned_cmd = left_hold.command(now_mono, requested_cmd, direction == "SAG")
                if planned_cmd != requested_cmd:
                    planned_sol, planned_sag = 0, full_turn_pwm

            immediate_stop = step_res.immediate_stop
            if stop_dec.should_stop:
                startup_boost.cancel()
                planned_cmd = "X"
                planned_sol, planned_sag = 0, 0
                immediate_stop = True
                if stop_dec.latch_pause:
                    ui_state.paused = True
                    ui_state.stop_reason = stop_dec.stop_reason or "STOP_TABELASI"
                    if web_control.running:
                        web_control.stop(ui_state.stop_reason)
                    print(
                        f"[STOP] STOP tabelasi algilandi (skor={stop_dec.trigger_score:.2f}) -> ANINDA DURUS (X)"
                    )
            elif cw_dec.should_stop:
                startup_boost.cancel()
                planned_cmd = "X"
                planned_sol, planned_sag = 0, 0
                immediate_stop = True
                if cw_dec.latch_pause:
                    ui_state.paused = True
                    ui_state.stop_reason = cw_dec.stop_reason or "YAYA_GECIDI"
                    if web_control.running:
                        web_control.stop(ui_state.stop_reason)
                    print(
                        f"[YAYA] Yaya gecidi algilandi (skor={cw_dec.trigger_score:.2f}) -> DURUS (X)"
                    )
            was_stopped = ui_state.paused or (not target_valid) or (planned_cmd == "X") or (planned_sol == 0 and planned_sag == 0)
            prev_paused = ui_state.paused
            tx_sent = False
            if ser is not None and (immediate_stop or (now_mono - last_send_mono >= send_interval)):
                actual_cmd = web_control.send(planned_cmd)
                if left_hold is not None:
                    left_hold.sent(now_mono, requested_cmd, actual_cmd)
                last_send_mono = now_mono
                tx_sent = True
                while ser.in_waiting > 0:
                    line = ser.readline().decode("utf-8", errors="ignore").strip()
                    if line:
                        print(f"[ESP32] {line}")

            cmd_sent = actual_cmd if tx_sent else ""
            if tx_sent and actual_cmd.startswith("M,"):
                _, sent_sol, sent_sag = actual_cmd.split(",")
            elif tx_sent and actual_cmd == "X":
                sent_sol, sent_sag = 0, 0
            else:
                sent_sol, sent_sag = "", ""
            cmd_sent_display = actual_cmd if tx_sent else (f"DRY({planned_cmd})" if ser is None else "BEKLEME")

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

            should_record_auto = (
                (not args.no_record)
                and (not ui_state.paused)
                and (web_control.mode == "auto")
                and (not getattr(web_control, "stop_neg_active", False))
                and (not getattr(web_control, "cw_neg_active", False))
            )
            if should_record_auto and overlay_recorder is None:
                auto_rec_run_idx += 1
                run_tag = datetime.now().strftime("%H%M%S")
                overlay_recorder = BoundedVideoRecorder(
                    out_dir=log_dir,
                    stem=f"overlay_run{auto_rec_run_idx:02d}_{run_tag}",
                    frame_size=(cam_w, cam_h + PANEL_HEIGHT),
                    target_fps=args.rec_fps,
                    preferred_codec=args.rec_codec,
                )
                if overlay_recorder.error:
                    print(f"[UYARI] {overlay_recorder.error}")
                else:
                    print(f"Otonom surus video kaydi basladi: {overlay_recorder.video_path}")
                if args.record_raw:
                    raw_recorder = BoundedVideoRecorder(
                        out_dir=log_dir,
                        stem=f"raw_run{auto_rec_run_idx:02d}_{run_tag}",
                        frame_size=(cam_w, cam_h),
                        target_fps=args.rec_fps,
                        preferred_codec=args.rec_codec,
                    )
                    if raw_recorder.error:
                        print(f"[UYARI] Ham kayit hatasi: {raw_recorder.error}")
            elif not should_record_auto and (overlay_recorder is not None or raw_recorder is not None):
                if overlay_recorder is not None:
                    closed_ov = overlay_recorder.close()
                    completed_overlay_runs.append(closed_ov)
                    print(
                        f"Otonom surus video kaydi tamamlandi: {closed_ov.get('video_path')} "
                        f"({closed_ov.get('duration_s', 0.0)}s)"
                    )
                    overlay_recorder = None
                if raw_recorder is not None:
                    completed_raw_runs.append(raw_recorder.close())
                    raw_recorder = None

            rec_stats = overlay_recorder.stats() if overlay_recorder is not None else None
            need_canvas = (not args.no_gui) or (overlay_recorder is not None and overlay_recorder.is_active) or (web_control.mode == "auto" and frame_id % 3 == 0)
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
                    stop_obs=stop_obs_snap,
                    crosswalk_obs=crosswalk_obs_snap,
                )

            rec_frame_idx = 0
            web_control.update_frame(frame, {
                    "checkpoint": active_ckpt.name,
                    "lane_device": lane_device_str,
                    "lane_gpu_ms": round(lane_gpu_ms, 2),
                    "direction": direction, "x_raw": round(x_raw, 3),
                    "x_smooth": round(x_smooth, 3) if x_smooth is not None else None,
                    "target_valid": target_valid if has_validity_head else None,
                    "computed": calc_cmd, "sent": cmd_sent,
                    "sent_pwm": planned_cmd if not ui_state.paused else "X",
                    "speed_scale": round(step_res.speed_scale, 3),
                    "infer_ms": round(infer_ms, 1), "fps": round(loop_fps, 1),
                    "auto_recording": bool(overlay_recorder is not None and overlay_recorder.is_active),
                    "stop_obs": stop_obs_snap,
                    "crosswalk_obs": crosswalk_obs_snap,
                }, canvas if web_control.mode == "auto" else None, frame_id % 3 == 0, frame_captured_at)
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
        stop_observer.close()
        crosswalk_observer.close()
        web_control.ready = False
        web_control.record_stop()
        if web_control.dataset is not None:
            web_control.dataset.thread.join(timeout=30)
        if ser is not None:
            web_control.stop("CIKIS")
            time.sleep(0.1)
            ser.close()
        server.shutdown()
        cap.release()
        if not args.no_gui:
            cv2.destroyAllWindows()
        csv_file.close()

        if overlay_recorder is not None:
            completed_overlay_runs.append(overlay_recorder.close())
            overlay_recorder = None
        if raw_recorder is not None:
            completed_raw_runs.append(raw_recorder.close())
            raw_recorder = None
        overlay_final = completed_overlay_runs[-1] if completed_overlay_runs else None
        raw_final = completed_raw_runs[-1] if completed_raw_runs else None
        final_cfg = web_control.get_auto_config()
        session_meta = {
            "session_id": stamp,
            "track_version": args.track_version,
            "created_at": datetime.now().isoformat(),
            "software_git_rev": get_git_revision(),
            "checkpoint": {
                "path": str(active_ckpt),
                "sha256": ckpt_sha256,
                "has_validity_head": has_validity_head,
                "img_width": img_width,
                "img_height": img_height,
                "crop_top_frac": crop_top_frac,
            },
            "control_params": {
                "base_pwm": final_cfg["base_pwm"],
                "kp": final_cfg["kp"],
                "kd": final_cfg["kd"],
                "ema_alpha": final_cfg["ema_alpha"],
                "deadband": final_cfg["deadband"],
                "turn_boost": final_cfg["turn_boost"],
                "turn_pwm_cap": final_cfg["turn_pwm_cap"],
                "min_inner_pwm": final_cfg["min_inner_pwm"],
                "corner_slowdown": final_cfg["corner_slowdown"],
                "min_corner_scale": final_cfg["min_corner_scale"],
                "min_outer_pwm": final_cfg["min_outer_pwm"],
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
                "mode": "on_auto_drive_only",
                "record_raw": args.record_raw,
                "overlay": overlay_final,
                "overlay_runs": completed_overlay_runs,
                "raw": raw_final,
                "raw_runs": completed_raw_runs,
            },
            "manual_marks": ui_state.manual_marks,
            "total_frames": frame_id,
            "measured_camera_to_motor_latency": "not_measured",
        }
        (log_dir / "session.json").write_text(json.dumps(session_meta, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Guvenli durus gonderildi (X). Kayit paketi: {log_dir}")


if __name__ == "__main__":
    main()
