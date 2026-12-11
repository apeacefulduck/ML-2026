"""Software-in-the-Loop (SIL) Autonomous RC Car Simulator with Sliders & Sequential Benchmark.

Connects the real Jetson LaneCNN + EMA/PD controller (runtime/jetson/lane_autonomous.py)
and ESP32-S3 motor/VL53L0X safety logic (test.jetson.ino) to a compact sharp-curve
track_v2 perspective camera and differential-drive wheel physics model.
"""

from __future__ import annotations

import argparse
import math
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, List, Optional, Tuple

import cv2
import numpy as np
import torch

# Ensure repo root is importable when running as a script
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from runtime.jetson.lane_autonomous import (  # noqa: E402
    LaneControlTracker,
    load_lane_model,
    preprocess_frame,
)
from tools.sim.track_and_camera import ObstacleBox, TrackWorld  # noqa: E402
from tools.sim.vehicle_physics import (  # noqa: E402
    DifferentialVehicle,
    ESP32Emulator,
    VehicleConfig,
)

WINDOW_NAME = "Otonom RC Arac SIL Simulatoru (track_v2)"


@dataclass
class SliderWidget:
    """Mouse-draggable horizontal slider rendered in the OpenCV telemetry panel."""

    name: str
    label: str
    min_val: float
    max_val: float
    value: float
    x: int
    y: int
    w: int
    h: int = 18
    is_int: bool = False

    def set_from_x(self, px: int) -> None:
        ratio = max(0.0, min(1.0, (px - self.x) / float(max(1, self.w))))
        val = self.min_val + ratio * (self.max_val - self.min_val)
        self.value = float(round(val)) if self.is_int else float(val)

    def hit_test(self, px: int, py: int) -> bool:
        return (self.x - 8 <= px <= self.x + self.w + 8) and (self.y - 8 <= py <= self.y + self.h + 8)

    def draw(self, img: np.ndarray) -> None:
        ratio = max(0.0, min(1.0, (self.value - self.min_val) / max(1e-6, self.max_val - self.min_val)))
        knob_x = int(round(self.x + ratio * self.w))
        val_txt = f"{int(round(self.value))}" if self.is_int else f"{self.value:.2f}"
        cv2.putText(img, f"{self.label}: {val_txt}", (self.x, self.y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (215, 222, 232), 1)
        cy = self.y + self.h // 2
        cv2.line(img, (self.x, cy), (self.x + self.w, cy), (65, 70, 82), 6, cv2.LINE_AA)
        cv2.line(img, (self.x, cy), (knob_x, cy), (70, 200, 245), 6, cv2.LINE_AA)
        cv2.circle(img, (knob_x, cy), 8, (235, 245, 255), -1, cv2.LINE_AA)
        cv2.circle(img, (knob_x, cy), 8, (40, 140, 200), 2, cv2.LINE_AA)


@dataclass
class ButtonWidget:
    """Clickable button in the telemetry panel."""

    name: str
    label: str
    x: int
    y: int
    w: int
    h: int
    color: Tuple[int, int, int] = (58, 66, 80)

    def hit_test(self, px: int, py: int) -> bool:
        return (self.x <= px <= self.x + self.w) and (self.y <= py <= self.y + self.h)

    def draw(self, img: np.ndarray, active: bool = False) -> None:
        fill = (65, 175, 115) if active else self.color
        cv2.rectangle(img, (self.x, self.y), (self.x + self.w, self.y + self.h), fill, -1)
        cv2.rectangle(img, (self.x, self.y), (self.x + self.w, self.y + self.h), (140, 150, 165), 1)
        cv2.putText(img, self.label, (self.x + 10, self.y + 21), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 245, 250), 1)


@dataclass
class TrialResult:
    """Completed sequential benchmark trial summary and path."""

    trail: List[Tuple[float, float]]
    off_track: bool
    mean_dev_m: float
    max_dev_m: float


class SequentialBenchmarkRunner:
    """Runs N benchmark trials sequentially in a background thread (lightweight on CPU/GPU)."""

    def __init__(
        self,
        *,
        world: TrackWorld,
        model: torch.nn.Module,
        device: torch.device,
        img_w: int,
        img_h: int,
        crop_top_frac: float,
        has_validity_head: bool,
        args: argparse.Namespace,
        sliders: List[SliderWidget],
        total_trials: int = 50,
        steps_per_trial: int = 200,
    ) -> None:
        self.world = world
        self.model = model
        self.device = device
        self.img_w = img_w
        self.img_h = img_h
        self.crop_top_frac = crop_top_frac
        self.has_validity_head = has_validity_head
        self.args = args
        self.sliders = sliders
        self.total_trials = total_trials
        self.steps_per_trial = steps_per_trial

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self.completed: List[TrialResult] = []
        self.active_trail: List[Tuple[float, float]] = []
        self.active_pose: Optional[Tuple[float, float, float]] = None
        self.active_off_track: bool = False
        self.active_cam_vis: Optional[np.ndarray] = None
        self.current_trial: int = 0
        self.done: bool = False
        self.last_error: float = 0.0

    def start(self) -> None:
        self.stop()
        with self._lock:
            self.completed = []
            self.active_trail = []
            self.active_pose = None
            self.active_off_track = False
            self.active_cam_vis = None
            self.current_trial = 0
            self.done = False
            self.last_error = 0.0
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None

    def snapshot(self) -> Tuple[List[TrialResult], List[Tuple[float, float]], Optional[Tuple[float, float, float]], bool, Optional[np.ndarray], int, bool, float]:
        with self._lock:
            return (
                list(self.completed),
                list(self.active_trail),
                self.active_pose,
                self.active_off_track,
                None if self.active_cam_vis is None else self.active_cam_vis.copy(),
                self.current_trial,
                self.done,
                self.last_error,
            )

    def _run_loop(self) -> None:
        rng = np.random.default_rng(123)
        sx, sy, stheta = self.world.start_pose()
        dt_s = 1.0 / 30.0

        for idx in range(self.total_trials):
            if self._stop_event.is_set():
                return

            lat_off = float(rng.uniform(-0.11, 0.11))
            hdg_off = float(rng.uniform(-0.18, 0.18))
            x_jitter = float(rng.uniform(-0.25, 0.25))
            trim = float(rng.uniform(0.94, 1.06))

            veh = DifferentialVehicle(VehicleConfig(right_motor_trim=trim))
            veh.reset(sx + x_jitter, sy + lat_off, stheta + hdg_off)
            esp = ESP32Emulator()
            tracker = LaneControlTracker()
            paused = False
            prev_paused = False
            off_track = False
            max_dev = 0.0
            sum_dev = 0.0
            steps = 0

            with self._lock:
                self.current_trial = idx + 1

            for step_i in range(self.steps_per_trial):
                if self._stop_event.is_set():
                    return

                base_pwm = int(round(self.sliders[0].value))
                kp = float(self.sliders[1].value)
                kd = float(self.sliders[2].value)

                cam_bgr = self.world.render_camera_frame(veh.state.x_m, veh.state.y_m, veh.state.theta_rad)
                tensor, orig_w, orig_h, crop_top_px = preprocess_frame(
                    cam_bgr, self.img_w, self.img_h, self.crop_top_frac
                )
                with torch.no_grad():
                    out = self.model(tensor.to(self.device))[0].detach().cpu().numpy()

                x_raw = float(np.clip(out[0], 0.0, 1.0))
                y_raw = float(np.clip(out[1], 0.0, 1.0))
                v_logit = float(out[2]) if self.has_validity_head and len(out) >= 3 else None

                res = tracker.step(
                    paused=paused,
                    prev_paused=prev_paused,
                    x_raw=x_raw,
                    validity_logit=v_logit,
                    has_validity_head=self.has_validity_head,
                    validity_threshold=self.args.validity_threshold,
                    loss_patience=self.args.loss_patience,
                    base_pwm=base_pwm,
                    kp=kp,
                    kd=kd,
                    ema_alpha=self.args.ema_alpha,
                    deadband=self.args.deadband,
                    turn_boost=self.args.turn_boost,
                    min_inner_pwm=self.args.min_inner_pwm,
                    mode="pwm",
                )
                prev_paused = res.paused
                paused = res.paused
                esp.receive_command(res.planned_cmd)
                sol, sag = esp.step(dt_s, 200.0)
                veh.step(dt_s, sol, sag)

                off_m, _ = self.world.distance_to_centerline(veh.state.x_m, veh.state.y_m)
                steps += 1
                sum_dev += off_m
                max_dev = max(max_dev, off_m)
                if off_m > 0.32:
                    off_track = True

                # Update live preview every 3 steps to keep lock contention minimal
                if step_i % 3 == 0 or step_i == self.steps_per_trial - 1 or off_track or paused:
                    cam_vis = cam_bgr.copy()
                    raw_px = (int(round(x_raw * orig_w)), int(round(crop_top_px + y_raw * (orig_h - crop_top_px))))
                    cv2.circle(cam_vis, raw_px, 9, (40, 165, 255), 2)
                    if res.x_smooth is not None:
                        sm_px = (int(round(res.x_smooth * orig_w)), raw_px[1])
                        cv2.line(cam_vis, (orig_w // 2, sm_px[1]), sm_px, (60, 235, 255), 3)
                        cv2.circle(cam_vis, sm_px, 12, (60, 235, 100), -1)

                    with self._lock:
                        self.active_trail = list(veh.state.trail)
                        self.active_pose = (veh.state.x_m, veh.state.y_m, veh.state.theta_rad)
                        self.active_off_track = off_track
                        self.active_cam_vis = cam_vis
                        self.last_error = res.error

                if off_track or paused:
                    break

            with self._lock:
                self.completed.append(
                    TrialResult(
                        trail=list(veh.state.trail),
                        off_track=off_track,
                        mean_dev_m=sum_dev / max(1, steps),
                        max_dev_m=max_dev,
                    )
                )

        with self._lock:
            self.done = True
            self.active_trail = []
            self.active_pose = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Otonom RC Arac SIL Simulatoru")
    parser.add_argument(
        "--ckpt",
        type=Path,
        default=REPO_ROOT / "checkpoints" / "lane_kitkatv3_224x128_best.pt",
        help="LaneCNN checkpoint yolu",
    )
    parser.add_argument("--cpu", action="store_true", help="CUDA yerine CPU zorla")
    parser.add_argument("--base-pwm", type=int, default=65, help="Temel duz surus PWM")
    parser.add_argument("--kp", type=float, default=2.4, help="Oransal donus kazanci")
    parser.add_argument("--kd", type=float, default=0.4, help="Turev sonumleme kazanci")
    parser.add_argument("--ema-alpha", type=float, default=0.30, help="EMA yumusatma katsayisi")
    parser.add_argument("--deadband", type=float, default=0.09, help="Duz gitme olu bandi")
    parser.add_argument("--turn-boost", type=int, default=35, help="Dis teker viraj artisi")
    parser.add_argument("--min-inner-pwm", type=int, default=15, help="Ic teker minimum PWM")
    parser.add_argument("--validity-threshold", type=float, default=0.5, help="Gecerlilik esigi")
    parser.add_argument("--loss-patience", type=int, default=5, help="HEDEF_KAYBI esik kare")
    parser.add_argument("--right-trim", type=float, default=1.0, help="Sag motor carpani (ornegin 0.96 drift testi)")
    parser.add_argument("--benchmark", type=int, default=0, help="Baslangicta N aracli sirali benchmark modunu ac")
    parser.add_argument("--benchmark-n", type=int, default=50, help="Benchmark modundaki toplam deney sayisi")
    parser.add_argument("--auto-start", action="store_true", help="Baslangicta otonom surusu aktif baslat")
    parser.add_argument("--headless-steps", type=int, default=0, help="Goruntusuz N adim test kosusu")
    return parser.parse_args()


def _draw_topdown_single(
    world: TrackWorld,
    vehicle: DifferentialVehicle,
    esp: ESP32Emulator,
    obstacles: List[ObstacleBox],
    panel_w: int = 720,
    panel_h: int = 820,
) -> np.ndarray:
    """Render top-down track_v2 map, 4 animated wheels, trail, and ToF ray."""
    canvas = np.full((panel_h, panel_w, 3), (24, 26, 30), dtype=np.uint8)

    pad = 24
    avail_w = panel_w - 2 * pad
    avail_h = panel_h - 68
    scale = min(avail_w / world.map_w, avail_h / world.map_h)
    disp_w = int(round(world.map_w * scale))
    disp_h = int(round(world.map_h * scale))
    off_x = (panel_w - disp_w) // 2
    off_y = 48 + (avail_h - disp_h) // 2

    resized_map = cv2.resize(world.base_map_bgr, (disp_w, disp_h), interpolation=cv2.INTER_AREA)
    canvas[off_y : off_y + disp_h, off_x : off_x + disp_w] = resized_map

    def w2p(xm: float, ym: float) -> Tuple[int, int]:
        mx, my = world.world_to_map_px(xm, ym)
        return int(round(off_x + mx * scale)), int(round(off_y + my * scale))

    if len(vehicle.state.trail) > 1:
        trail_pts = np.array([w2p(px, py) for px, py in vehicle.state.trail], dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(canvas, [trail_pts], isClosed=False, color=(255, 210, 40), thickness=2, lineType=cv2.LINE_AA)

    for obs in obstacles:
        ox, oy = w2p(obs.x_m, obs.y_m)
        r_px = max(6, int(round(obs.radius_m * world.track.pixels_per_meter * scale)))
        cv2.circle(canvas, (ox, oy), r_px, (40, 60, 220), -1, cv2.LINE_AA)
        cv2.circle(canvas, (ox, oy), r_px, (180, 200, 255), 2, cv2.LINE_AA)

    st = vehicle.state
    cos_t, sin_t = math.cos(st.theta_rad), math.sin(st.theta_rad)
    ray_start = w2p(st.x_m + 0.11 * cos_t, st.y_m + 0.11 * sin_t)
    ray_len_m = min(1.2, esp.state.mesafe_cm / 100.0)
    ray_end = w2p(st.x_m + (0.11 + ray_len_m) * cos_t, st.y_m + (0.11 + ray_len_m) * sin_t)
    ray_color = (50, 50, 255) if esp.state.engel_durusu else (70, 190, 255)
    cv2.line(canvas, ray_start, ray_end, ray_color, 2, cv2.LINE_AA)

    hl = vehicle.cfg.chassis_len_m * 0.5
    hw = vehicle.cfg.chassis_width_m * 0.5
    local_corners = [(hl, hw), (hl, -hw), (-hl, -hw), (-hl, hw)]
    world_corners = [
        w2p(st.x_m + lx * cos_t - ly * sin_t, st.y_m + lx * sin_t + ly * cos_t)
        for lx, ly in local_corners
    ]
    cv2.fillPoly(canvas, [np.array(world_corners, dtype=np.int32)], (50, 125, 220), cv2.LINE_AA)
    cv2.polylines(canvas, [np.array(world_corners, dtype=np.int32)], True, (220, 240, 255), 2, cv2.LINE_AA)

    wheel_offsets = [
        (+0.075, +0.092, st.left_wheel_angle_rad, st.left_wheel_rpm),
        (-0.075, +0.092, st.left_wheel_angle_rad, st.left_wheel_rpm),
        (+0.075, -0.092, st.right_wheel_angle_rad, st.right_wheel_rpm),
        (-0.075, -0.092, st.right_wheel_angle_rad, st.right_wheel_rpm),
    ]
    for wx_l, wy_l, angle_rad, rpm in wheel_offsets:
        wc_x = st.x_m + wx_l * cos_t - wy_l * sin_t
        wc_y = st.y_m + wx_l * sin_t + wy_l * cos_t
        whl_l, whl_w = 0.036, 0.016
        w_corners = [
            w2p(wc_x + lx * cos_t - ly * sin_t, wc_y + lx * sin_t + ly * cos_t)
            for lx, ly in [(whl_l, whl_w), (whl_l, -whl_w), (-whl_l, -whl_w), (-whl_l, whl_w)]
        ]
        w_color = (70, 220, 110) if abs(rpm) > 5 else (110, 110, 120)
        cv2.fillPoly(canvas, [np.array(w_corners, dtype=np.int32)], (30, 32, 36), cv2.LINE_AA)
        cv2.polylines(canvas, [np.array(w_corners, dtype=np.int32)], True, w_color, 2, cv2.LINE_AA)

        phase = math.sin(angle_rad) * 0.024
        sp_x = wc_x + phase * cos_t
        sp_y = wc_y + phase * sin_t
        p1 = w2p(sp_x - whl_w * 0.8 * sin_t, sp_y + whl_w * 0.8 * cos_t)
        p2 = w2p(sp_x + whl_w * 0.8 * sin_t, sp_y - whl_w * 0.8 * cos_t)
        cv2.line(canvas, p1, p2, (255, 255, 255), 2, cv2.LINE_AA)

    nose = w2p(st.x_m + 0.13 * cos_t, st.y_m + 0.13 * sin_t)
    center = w2p(st.x_m, st.y_m)
    cv2.line(canvas, center, nose, (255, 255, 255), 2, cv2.LINE_AA)

    cv2.putText(canvas, "KUSBAKISI KISA PARKUR & TEKERLEK FIZIGI", (18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (230, 235, 240), 2)
    return canvas


def _draw_topdown_benchmark(
    world: TrackWorld,
    completed: List[TrialResult],
    active_trail: List[Tuple[float, float]],
    active_pose: Optional[Tuple[float, float, float]],
    active_off: bool,
    current_trial: int,
    total_trials: int,
    panel_w: int = 720,
    panel_h: int = 820,
) -> np.ndarray:
    """Render all completed sequential benchmark trails plus the currently active trial."""
    canvas = np.full((panel_h, panel_w, 3), (24, 26, 30), dtype=np.uint8)

    pad = 24
    avail_w = panel_w - 2 * pad
    avail_h = panel_h - 68
    scale = min(avail_w / world.map_w, avail_h / world.map_h)
    disp_w = int(round(world.map_w * scale))
    disp_h = int(round(world.map_h * scale))
    off_x = (panel_w - disp_w) // 2
    off_y = 48 + (avail_h - disp_h) // 2

    resized_map = cv2.resize(world.base_map_bgr, (disp_w, disp_h), interpolation=cv2.INTER_AREA)
    canvas[off_y : off_y + disp_h, off_x : off_x + disp_w] = resized_map

    def w2p(xm: float, ym: float) -> Tuple[int, int]:
        mx, my = world.world_to_map_px(xm, ym)
        return int(round(off_x + mx * scale)), int(round(off_y + my * scale))

    for tr in completed:
        if len(tr.trail) > 1:
            t_pts = np.array([w2p(px, py) for px, py in tr.trail], dtype=np.int32).reshape((-1, 1, 2))
            t_col = (50, 80, 240) if tr.off_track else (70, 225, 130)
            cv2.polylines(canvas, [t_pts], isClosed=False, color=t_col, thickness=1, lineType=cv2.LINE_AA)

    if len(active_trail) > 1:
        a_pts = np.array([w2p(px, py) for px, py in active_trail], dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(canvas, [a_pts], isClosed=False, color=(60, 230, 255), thickness=2, lineType=cv2.LINE_AA)

    if active_pose is not None:
        ax, ay, ath = active_pose
        cx, cy = w2p(ax, ay)
        cv2.circle(canvas, (cx, cy), 6, (60, 70, 255) if active_off else (60, 230, 255), -1, cv2.LINE_AA)
        nx, ny = w2p(ax + 0.10 * math.cos(ath), ay + 0.10 * math.sin(ath))
        cv2.line(canvas, (cx, cy), (nx, ny), (255, 255, 255), 2, cv2.LINE_AA)

    ok_count = sum(1 for tr in completed if not tr.off_track)
    cv2.putText(
        canvas,
        f"SIRALI BENCHMARK: {current_trial}/{total_trials} | BASARILI: {ok_count}/{len(completed)}",
        (18, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (120, 235, 180),
        2,
    )
    return canvas


def _draw_telemetry_panel(
    *,
    benchmark_mode: bool,
    completed: List[TrialResult],
    current_trial: int,
    total_trials: int,
    bench_done: bool,
    esp: ESP32Emulator,
    vehicle: DifferentialVehicle,
    direction: str,
    paused: bool,
    manual_mode: bool,
    stop_reason: Optional[str],
    fps: float,
    err_history: Deque[float],
    sliders: List[SliderWidget],
    buttons: List[ButtonWidget],
    panel_w: int = 720,
    panel_h: int = 415,
) -> np.ndarray:
    """Render telemetry, interactive sliders, buttons, and steering error waveform."""
    panel = np.full((panel_h, panel_w, 3), (28, 31, 36), dtype=np.uint8)
    cv2.line(panel, (0, 0), (panel_w, 0), (60, 65, 74), 2)

    if benchmark_mode:
        ok_count = sum(1 for tr in completed if not tr.off_track)
        fail_count = len(completed) - ok_count
        mean_dev = float(np.mean([tr.mean_dev_m for tr in completed])) if completed else 0.0
        max_dev = max((tr.max_dev_m for tr in completed), default=0.0)
        status_txt = f"BENCHMARK {'TAMAM' if bench_done else 'CALISIYOR'}: {len(completed)}/{total_trials}"
        status_col = (70, 215, 145) if bench_done else (70, 195, 235)
        cv2.rectangle(panel, (18, 12), (380, 46), status_col, -1)
        cv2.putText(panel, status_txt, (26, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (15, 18, 22), 2)
        cv2.putText(panel, f"Basarili: {ok_count} | Yoldan Cikan: {fail_count}", (398, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (220, 225, 235), 1)
        cv2.putText(
            panel,
            f"Deney #{current_trial}/{total_trials}  |  Ort. Sapma: {mean_dev:.3f} m  |  Max Sapma: {max_dev:.3f} m",
            (20, 74),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (180, 230, 250),
            1,
        )
        cv2.putText(
            panel,
            "Yesil = pistte kalan | Kirmizi = pistten cikan | Mavi = aktif deney",
            (20, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (175, 185, 195),
            1,
        )
    else:
        if esp.state.engel_durusu:
            status_txt, status_col = "ACIL DURUS (VL53L0X)", (55, 65, 245)
        elif manual_mode:
            status_txt, status_col = "MANUEL SURUS", (235, 175, 50)
        elif paused:
            status_txt, status_col = f"DURAKLATILDI ({stop_reason or 'HAZIR'})", (90, 145, 240)
        else:
            status_txt, status_col = f"OTONOM ({direction})", (70, 210, 110)

        cv2.rectangle(panel, (18, 12), (350, 46), status_col, -1)
        cv2.putText(panel, status_txt, (26, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (15, 18, 22), 2)
        cv2.putText(panel, f"FPS: {fps:4.1f}  |  V: {vehicle.state.v_mps:4.2f} m/s", (375, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 225, 230), 1)

        sol_pwm = esp.state.aktif_sol_pwm
        sag_pwm = esp.state.aktif_sag_pwm
        cv2.putText(panel, f"SOL PWM: {sol_pwm:4d}", (20, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (220, 225, 230), 1)
        cv2.rectangle(panel, (150, 61), (360, 79), (48, 52, 60), -1)
        cv2.rectangle(panel, (150, 61), (150 + int(210 * min(255, abs(sol_pwm)) / 255.0), 79), (80, 210, 120), -1)

        cv2.putText(panel, f"SAG PWM: {sag_pwm:4d}", (20, 102), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (220, 225, 230), 1)
        cv2.rectangle(panel, (150, 87), (360, 105), (48, 52, 60), -1)
        cv2.rectangle(panel, (150, 87), (150 + int(210 * min(255, abs(sag_pwm)) / 255.0), 105), (240, 185, 65), -1)

        cv2.putText(
            panel,
            f"Teker RPM -> Sol: {vehicle.state.left_wheel_rpm:5.1f} | Sag: {vehicle.state.right_wheel_rpm:5.1f} | ToF: {esp.state.mesafe_cm:5.1f} cm",
            (20, 128),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.47,
            (165, 220, 250),
            1,
        )

    for sl in sliders:
        sl.draw(panel)

    for btn in buttons:
        is_active = (btn.name == "bench" and benchmark_mode) or (btn.name == "start" and not paused and not benchmark_mode)
        btn.draw(panel, active=is_active)

    gx, gy, gw, gh = 20, 275, 680, 92
    cv2.rectangle(panel, (gx, gy), (gx + gw, gy + gh), (20, 22, 26), -1)
    cv2.rectangle(panel, (gx, gy), (gx + gw, gy + gh), (60, 65, 75), 1)
    cv2.line(panel, (gx, gy + gh // 2), (gx + gw, gy + gh // 2), (75, 80, 90), 1)
    cv2.putText(panel, "Direksiyon Hatasi (x_smooth - 0.5)", (gx + 8, gy + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (170, 175, 185), 1)

    if len(err_history) > 1:
        pts = []
        for i, val in enumerate(err_history):
            px = gx + int(i * gw / max(1, (err_history.maxlen or 160) - 1))
            py = gy + gh // 2 - int(max(-0.45, min(0.45, val)) * (gh * 0.9))
            pts.append((px, py))
        cv2.polylines(panel, [np.array(pts, dtype=np.int32)], False, (70, 225, 255), 2, cv2.LINE_AA)

    cv2.putText(
        panel,
        "[SPACE] Baslat/Durdur | [B] Sirali Benchmark | [W/A/S/D] Manuel | [O] Engel | [R] Sifirla | [Q] Cikis",
        (16, 392),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (175, 182, 192),
        1,
    )
    return panel


def run_simulator(args: argparse.Namespace) -> None:
    model, device, img_w, img_h, crop_top_frac, has_validity_head = load_lane_model(args.ckpt, args.cpu)
    world = TrackWorld()
    esp = ESP32Emulator()
    vehicle = DifferentialVehicle(VehicleConfig(right_motor_trim=args.right_trim))
    tracker = LaneControlTracker()

    sx, sy, stheta = world.start_pose()
    vehicle.reset(sx, sy, stheta)

    benchmark_mode = args.benchmark > 0
    bench_n = args.benchmark if args.benchmark > 0 else args.benchmark_n

    obstacles: List[ObstacleBox] = []
    paused = not args.auto_start
    prev_paused = paused
    err_history: Deque[float] = deque(maxlen=160)
    dt_s = 1.0 / 30.0
    manual_cmd: Optional[str] = None
    manual_until: float = 0.0

    sliders = [
        SliderWidget("speed", "Hiz (base_pwm)", 40.0, 160.0, float(args.base_pwm), x=385, y=155, w=305, is_int=True),
        SliderWidget("kp", "Kp (Donus)", 1.0, 8.0, float(args.kp), x=385, y=200, w=142, is_int=False),
        SliderWidget("kd", "Kd (Sonum)", 0.0, 4.0, float(args.kd), x=548, y=200, w=142, is_int=False),
    ]
    buttons = [
        ButtonWidget("start", "BASLAT/DUR", x=20, y=155, w=110, h=30),
        ButtonWidget("bench", f"BENCH {bench_n}x", x=138, y=155, w=110, h=30),
        ButtonWidget("obs", "ENGEL", x=256, y=155, w=95, h=30),
        ButtonWidget("reset", "SIFIRLA", x=20, y=195, w=110, h=30),
    ]

    bench_runner = SequentialBenchmarkRunner(
        world=world,
        model=model,
        device=device,
        img_w=img_w,
        img_h=img_h,
        crop_top_frac=crop_top_frac,
        has_validity_head=has_validity_head,
        args=args,
        sliders=sliders,
        total_trials=bench_n,
        steps_per_trial=200,
    )

    # Headless verification mode
    if args.headless_steps > 0:
        if benchmark_mode:
            bench_runner.steps_per_trial = args.headless_steps
            bench_runner.start()
            while True:
                completed, _, _, _, _, _, done, _ = bench_runner.snapshot()
                if done:
                    break
                time.sleep(0.05)
            bench_runner.stop()
            ok_count = sum(1 for tr in completed if not tr.off_track)
            mean_all = float(np.mean([tr.mean_dev_m for tr in completed])) if completed else 0.0
            print(f"Sirali benchmark tamamlandi: {len(completed)}/{bench_n} deney x {args.headless_steps} adim | pistte={ok_count}/{len(completed)} | ort_sapma={mean_all:.3f} m")
            return

        paused = False
        prev_paused = False
        valid_count = 0
        offsets: List[float] = []
        for _ in range(args.headless_steps):
            cam_bgr = world.render_camera_frame(vehicle.state.x_m, vehicle.state.y_m, vehicle.state.theta_rad, obstacles)
            tensor, _, _, _ = preprocess_frame(cam_bgr, img_w, img_h, crop_top_frac)
            with torch.no_grad():
                out = model(tensor.to(device))[0].detach().cpu().numpy()
            x_raw = float(np.clip(out[0], 0.0, 1.0))
            v_logit = float(out[2]) if has_validity_head and len(out) >= 3 else None
            res = tracker.step(
                paused=paused,
                prev_paused=prev_paused,
                x_raw=x_raw,
                validity_logit=v_logit,
                has_validity_head=has_validity_head,
                validity_threshold=args.validity_threshold,
                loss_patience=args.loss_patience,
                base_pwm=int(round(sliders[0].value)),
                kp=float(sliders[1].value),
                kd=float(sliders[2].value),
                ema_alpha=args.ema_alpha,
                deadband=args.deadband,
                turn_boost=args.turn_boost,
                min_inner_pwm=args.min_inner_pwm,
                mode="pwm",
            )
            prev_paused = res.paused
            paused = res.paused
            if res.target_valid:
                valid_count += 1
            esp.receive_command(res.planned_cmd)
            tof_cm = world.raycast_tof_cm(vehicle.state.x_m, vehicle.state.y_m, vehicle.state.theta_rad, obstacles)
            sol_pwm, sag_pwm = esp.step(dt_s, tof_cm)
            vehicle.step(dt_s, sol_pwm, sag_pwm)
            off_m, _ = world.distance_to_centerline(vehicle.state.x_m, vehicle.state.y_m)
            offsets.append(off_m)
        print(
            f"Headless test tamamlandi: {args.headless_steps} adim | gecerli={valid_count}/{args.headless_steps} | "
            f"ort_merkez_sapma={np.mean(offsets):.3f} m | max_sapma={np.max(offsets):.3f} m | son_konum=({vehicle.state.x_m:.2f}, {vehicle.state.y_m:.2f})"
        )
        return

    if benchmark_mode:
        bench_runner.start()

    ui_state = {"dragging": None, "action": None}

    def on_mouse(event: int, mx: int, my: int, flags: int, _userdata: object) -> None:
        px, py = mx - 720, my - 405
        if event == cv2.EVENT_LBUTTONDOWN:
            if px >= 0 and py >= 0:
                for sl in sliders:
                    if sl.hit_test(px, py):
                        ui_state["dragging"] = sl
                        sl.set_from_x(px)
                        return
                for btn in buttons:
                    if btn.hit_test(px, py):
                        ui_state["action"] = btn.name
                        return
        elif event == cv2.EVENT_MOUSEMOVE and ui_state["dragging"] is not None:
            ui_state["dragging"].set_from_x(px)
        elif event == cv2.EVENT_LBUTTONUP:
            ui_state["dragging"] = None

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW_NAME, on_mouse)
    last_t = time.perf_counter()
    fps = 30.0

    try:
        while True:
            t0 = time.perf_counter()
            base_pwm = int(round(sliders[0].value))
            kp = float(sliders[1].value)
            kd = float(sliders[2].value)

            act = ui_state["action"]
            ui_state["action"] = None
            if act == "start":
                paused = not paused
            elif act == "bench":
                benchmark_mode = not benchmark_mode
                err_history.clear()
                if benchmark_mode:
                    bench_runner.start()
                else:
                    bench_runner.stop()
            elif act == "obs":
                if obstacles:
                    obstacles.clear()
                else:
                    c_t, s_t = math.cos(vehicle.state.theta_rad), math.sin(vehicle.state.theta_rad)
                    obstacles.append(ObstacleBox(vehicle.state.x_m + 0.65 * c_t, vehicle.state.y_m + 0.65 * s_t))
            elif act == "reset":
                if benchmark_mode:
                    bench_runner.start()
                else:
                    vehicle.reset(sx, sy, stheta)
                    esp.reset()
                    tracker = LaneControlTracker()
                    obstacles.clear()
                    paused = True
                    prev_paused = True

            manual_active = False
            direction = "DUZ"
            stop_reason = None
            completed: List[TrialResult] = []
            current_trial = 0
            bench_done = False

            if benchmark_mode:
                completed, active_trail, active_pose, active_off, active_cam, current_trial, bench_done, b_err = bench_runner.snapshot()
                err_history.append(b_err)
                cam_vis = active_cam if active_cam is not None else np.zeros((720, 1280, 3), dtype=np.uint8)
                left_panel = _draw_topdown_benchmark(
                    world, completed, active_trail, active_pose, active_off, current_trial, bench_n, 720, 820
                )
                cam_title = f"SIRALI DENEY #{current_trial}/{bench_n} | {args.ckpt.name}"
            else:
                cam_bgr = world.render_camera_frame(vehicle.state.x_m, vehicle.state.y_m, vehicle.state.theta_rad, obstacles)
                tensor, orig_w, orig_h, crop_top_px = preprocess_frame(cam_bgr, img_w, img_h, crop_top_frac)
                with torch.no_grad():
                    out = model(tensor.to(device))[0].detach().cpu().numpy()

                x_raw = float(np.clip(out[0], 0.0, 1.0))
                y_raw = float(np.clip(out[1], 0.0, 1.0))
                v_logit = float(out[2]) if has_validity_head and len(out) >= 3 else None

                manual_active = manual_cmd is not None and t0 < manual_until
                if manual_active and manual_cmd is not None:
                    esp.receive_command(manual_cmd)
                    direction = "MANUEL"
                    err_history.append(0.0)
                    x_smooth_disp = None
                else:
                    manual_cmd = None
                    res = tracker.step(
                        paused=paused,
                        prev_paused=prev_paused,
                        x_raw=x_raw,
                        validity_logit=v_logit,
                        has_validity_head=has_validity_head,
                        validity_threshold=args.validity_threshold,
                        loss_patience=args.loss_patience,
                        base_pwm=base_pwm,
                        kp=kp,
                        kd=kd,
                        ema_alpha=args.ema_alpha,
                        deadband=args.deadband,
                        turn_boost=args.turn_boost,
                        min_inner_pwm=args.min_inner_pwm,
                        mode="pwm",
                    )
                    prev_paused = res.paused
                    paused = res.paused
                    direction = res.direction
                    stop_reason = res.stop_reason
                    x_smooth_disp = res.x_smooth
                    err_history.append(res.error)
                    esp.receive_command(res.planned_cmd)

                tof_cm = world.raycast_tof_cm(vehicle.state.x_m, vehicle.state.y_m, vehicle.state.theta_rad, obstacles)
                sol_pwm, sag_pwm = esp.step(dt_s, tof_cm)
                vehicle.step(dt_s, sol_pwm, sag_pwm)

                cam_vis = cam_bgr.copy()
                cv2.line(cam_vis, (orig_w // 2, crop_top_px), (orig_w // 2, orig_h), (90, 95, 105), 2)
                cv2.line(cam_vis, (0, crop_top_px), (orig_w, crop_top_px), (70, 70, 180), 1)
                raw_px = (int(round(x_raw * orig_w)), int(round(crop_top_px + y_raw * (orig_h - crop_top_px))))
                cv2.circle(cam_vis, raw_px, 9, (40, 165, 255), 2)
                if x_smooth_disp is not None:
                    sm_px = (int(round(x_smooth_disp * orig_w)), raw_px[1])
                    cv2.line(cam_vis, (orig_w // 2, sm_px[1]), sm_px, (60, 235, 255), 3)
                    cv2.circle(cam_vis, sm_px, 12, (60, 235, 100), -1)

                left_panel = _draw_topdown_single(world, vehicle, esp, obstacles, 720, 820)
                cam_title = f"SANAL KAMERA (1280x720) | {args.ckpt.name}"

            cam_scaled = cv2.resize(cam_vis, (720, 405), interpolation=cv2.INTER_AREA)
            cv2.putText(cam_scaled, cam_title, (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (230, 240, 250), 2)

            right_bot = _draw_telemetry_panel(
                benchmark_mode=benchmark_mode,
                completed=completed,
                current_trial=current_trial,
                total_trials=bench_n,
                bench_done=bench_done,
                esp=esp,
                vehicle=vehicle,
                direction=direction,
                paused=paused,
                manual_mode=manual_active,
                stop_reason=stop_reason,
                fps=fps,
                err_history=err_history,
                sliders=sliders,
                buttons=buttons,
                panel_w=720,
                panel_h=415,
            )
            right_panel = np.vstack([cam_scaled, right_bot])
            dashboard = np.hstack([left_panel, right_panel])

            cv2.imshow(WINDOW_NAME, dashboard)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):
                break
            elif key == ord(" "):
                paused = not paused
            elif key == ord("b"):
                benchmark_mode = not benchmark_mode
                err_history.clear()
                if benchmark_mode:
                    bench_runner.start()
                else:
                    bench_runner.stop()
            elif key == ord("r"):
                if benchmark_mode:
                    bench_runner.start()
                else:
                    vehicle.reset(sx, sy, stheta)
                    esp.reset()
                    tracker = LaneControlTracker()
                    obstacles.clear()
                    paused = True
                    prev_paused = True
            elif key == ord("o"):
                if obstacles:
                    obstacles.clear()
                else:
                    c_t, s_t = math.cos(vehicle.state.theta_rad), math.sin(vehicle.state.theta_rad)
                    obstacles.append(ObstacleBox(vehicle.state.x_m + 0.65 * c_t, vehicle.state.y_m + 0.65 * s_t))
            elif key in (ord("+"), ord("=")):
                sliders[0].value = min(sliders[0].max_val, sliders[0].value + 5.0)
            elif key in (ord("-"), ord("_")):
                sliders[0].value = max(sliders[0].min_val, sliders[0].value - 5.0)
            elif key == ord("w"):
                manual_cmd, manual_until = "W", time.perf_counter() + 0.22
            elif key == ord("a"):
                manual_cmd, manual_until = "A", time.perf_counter() + 0.22
            elif key == ord("d"):
                manual_cmd, manual_until = "D", time.perf_counter() + 0.22
            elif key == ord("s"):
                manual_cmd, manual_until = "S", time.perf_counter() + 0.22

            now = time.perf_counter()
            inst_fps = 1.0 / max(1e-4, now - last_t)
            fps = 0.85 * fps + 0.15 * inst_fps
            last_t = now
    finally:
        bench_runner.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run_simulator(parse_args())
