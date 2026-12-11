"""ESP32-S3 motor/safety firmware emulator and differential-drive wheel physics."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class ESP32Config:
    """Constants mirroring test.jetson.ino firmware behavior."""

    normal_pwm: int = 75
    kalkis_pwm: int = 75
    kalkis_sure_s: float = 0.065
    durma_mesafesi_cm: float = 20.0
    komut_timeout_s: float = 0.500
    olcum_araligi_s: float = 0.100


@dataclass
class VehicleConfig:
    """Physical chassis and DC motor parameters for the 4-wheel differential RC car."""

    wheel_radius_m: float = 0.0325
    wheel_track_m: float = 0.165
    chassis_len_m: float = 0.22
    chassis_width_m: float = 0.175
    max_speed_mps: float = 0.90
    pwm_deadzone: int = 30
    motor_tau_s: float = 0.075
    right_motor_trim: float = 1.0  # e.g. 0.96 to simulate slight hardware drift


@dataclass
class ESP32State:
    """Observable internal state of the emulated ESP32-S3."""

    aktif_komut: str = "X"
    istenen_sol_pwm: int = 0
    istenen_sag_pwm: int = 0
    aktif_sol_pwm: int = 0
    aktif_sag_pwm: int = 0
    mesafe_cm: float = 200.0
    engel_durusu: bool = False
    timeout_durusu: bool = False
    kalkis_bitis_s: float = 0.0


class ESP32Emulator:
    """Emulates test.jetson.ino serial command parsing, kick-start, timeout, and VL53L0X safety."""

    def __init__(self, cfg: Optional[ESP32Config] = None) -> None:
        self.cfg = cfg or ESP32Config()
        self.state = ESP32State()
        self._sim_time_s: float = 0.0
        self._last_cmd_time_s: float = 0.0
        self._last_tof_time_s: float = -1.0

    def reset(self) -> None:
        self.state = ESP32State()
        self._sim_time_s = 0.0
        self._last_cmd_time_s = 0.0
        self._last_tof_time_s = -1.0

    def receive_command(self, cmd: str) -> None:
        """Parse Jetson/manual command (X, W, A, D, S, or M,<sol>,<sag>)."""
        cmd = cmd.strip().upper()
        if not cmd:
            return
        self._last_cmd_time_s = self._sim_time_s

        if cmd == "X":
            self._stop_motors()
            return

        if cmd.startswith("M,"):
            parts = cmd.split(",")
            if len(parts) == 3:
                try:
                    sol = max(-255, min(255, int(parts[1])))
                    sag = max(-255, min(255, int(parts[2])))
                except ValueError:
                    return
                self._apply_target_pwm("M", sol, sag)
            return

        h = self.cfg.normal_pwm
        if cmd == "W":
            self._apply_target_pwm("W", h, h)
        elif cmd == "A":
            self._apply_target_pwm("A", 0, h)
        elif cmd == "D":
            self._apply_target_pwm("D", h, 0)
        elif cmd == "S":
            self._apply_target_pwm("S", -h, -h)

    def _stop_motors(self) -> None:
        self.state.aktif_komut = "X"
        self.state.istenen_sol_pwm = 0
        self.state.istenen_sag_pwm = 0
        self.state.aktif_sol_pwm = 0
        self.state.aktif_sag_pwm = 0

    def _apply_target_pwm(self, mode: str, sol: int, sag: int) -> None:
        if self.state.engel_durusu and (sol > 0 or sag > 0):
            self._stop_motors()
            return

        was_stopped = self.state.aktif_sol_pwm == 0 and self.state.aktif_sag_pwm == 0
        self.state.aktif_komut = mode
        self.state.istenen_sol_pwm = sol
        self.state.istenen_sag_pwm = sag

        if was_stopped and (sol != 0 or sag != 0):
            # Mirror KALKIS_HIZ boost for KALKIS_SURE_MS
            self.state.kalkis_bitis_s = self._sim_time_s + self.cfg.kalkis_sure_s
            self.state.aktif_sol_pwm = int(math.copysign(max(abs(sol), self.cfg.kalkis_pwm), sol)) if sol != 0 else 0
            self.state.aktif_sag_pwm = int(math.copysign(max(abs(sag), self.cfg.kalkis_pwm), sag)) if sag != 0 else 0
        else:
            self.state.aktif_sol_pwm = sol
            self.state.aktif_sag_pwm = sag

    def step(self, dt_s: float, true_tof_cm: float) -> Tuple[int, int]:
        """Advance ESP32 watchdog, kick-start timer, and VL53L0X safety gate."""
        self._sim_time_s += dt_s

        # Update ToF reading at OLCUM_ARALIGI (~10 Hz)
        if self._last_tof_time_s < 0.0 or (self._sim_time_s - self._last_tof_time_s) >= self.cfg.olcum_araligi_s:
            self._last_tof_time_s = self._sim_time_s
            self.state.mesafe_cm = true_tof_cm
            self.state.engel_durusu = true_tof_cm <= self.cfg.durma_mesafesi_cm

        # Rule-based local obstacle emergency stop (cannot be overridden by Jetson)
        if self.state.engel_durusu and (self.state.aktif_sol_pwm > 0 or self.state.aktif_sag_pwm > 0):
            self._stop_motors()

        # Jetson serial watchdog timeout
        if (self._sim_time_s - self._last_cmd_time_s) > self.cfg.komut_timeout_s:
            if self.state.aktif_sol_pwm != 0 or self.state.aktif_sag_pwm != 0:
                self._stop_motors()
            self.state.timeout_durusu = True
        else:
            self.state.timeout_durusu = False

        # Relax kick-start boost back to requested PWM
        if self._sim_time_s >= self.state.kalkis_bitis_s:
            self.state.aktif_sol_pwm = self.state.istenen_sol_pwm
            self.state.aktif_sag_pwm = self.state.istenen_sag_pwm

        return self.state.aktif_sol_pwm, self.state.aktif_sag_pwm


@dataclass
class VehicleState:
    """Full kinematic & wheel-rotation state of the simulated RC car."""

    x_m: float = 0.0
    y_m: float = 0.0
    theta_rad: float = 0.0
    v_mps: float = 0.0
    omega_rad_s: float = 0.0
    v_left_mps: float = 0.0
    v_right_mps: float = 0.0
    left_wheel_rad_s: float = 0.0
    right_wheel_rad_s: float = 0.0
    left_wheel_rpm: float = 0.0
    right_wheel_rpm: float = 0.0
    left_wheel_angle_rad: float = 0.0
    right_wheel_angle_rad: float = 0.0
    trail: List[Tuple[float, float]] = field(default_factory=list)


class DifferentialVehicle:
    """Simulates DC motor deadzone, inertia lag, wheel rotation, and 2D pose integration."""

    def __init__(self, cfg: Optional[VehicleConfig] = None) -> None:
        self.cfg = cfg or VehicleConfig()
        self.state = VehicleState()
        self._trail_accum_m: float = 0.0

    def reset(self, x_m: float, y_m: float, theta_rad: float) -> None:
        self.state = VehicleState(x_m=x_m, y_m=y_m, theta_rad=theta_rad, trail=[(x_m, y_m)])
        self._trail_accum_m = 0.0

    def _pwm_to_target_speed(self, pwm: int, trim: float = 1.0) -> float:
        apwm = abs(pwm)
        if apwm < self.cfg.pwm_deadzone:
            return 0.0
        eff = (apwm - self.cfg.pwm_deadzone) / float(255 - self.cfg.pwm_deadzone)
        speed = eff * self.cfg.max_speed_mps * trim
        return speed if pwm >= 0 else -speed

    def step(self, dt_s: float, sol_pwm: int, sag_pwm: int) -> VehicleState:
        """Integrate left/right wheel speeds and vehicle pose over dt_s."""
        target_vl = self._pwm_to_target_speed(sol_pwm, trim=1.0)
        target_vr = self._pwm_to_target_speed(sag_pwm, trim=self.cfg.right_motor_trim)

        alpha = min(1.0, dt_s / max(1e-4, self.cfg.motor_tau_s))
        vl = self.state.v_left_mps + alpha * (target_vl - self.state.v_left_mps)
        vr = self.state.v_right_mps + alpha * (target_vr - self.state.v_right_mps)

        v = 0.5 * (vl + vr)
        omega = (vr - vl) / self.cfg.wheel_track_m

        # Midpoint (RK2) integration for smooth circular arcs
        theta_mid = self.state.theta_rad + 0.5 * omega * dt_s
        x_new = self.state.x_m + v * math.cos(theta_mid) * dt_s
        y_new = self.state.y_m + v * math.sin(theta_mid) * dt_s
        theta_new = (self.state.theta_rad + omega * dt_s + math.pi) % (2.0 * math.pi) - math.pi

        wl = vl / self.cfg.wheel_radius_m
        wr = vr / self.cfg.wheel_radius_m

        self.state.x_m = x_new
        self.state.y_m = y_new
        self.state.theta_rad = theta_new
        self.state.v_mps = v
        self.state.omega_rad_s = omega
        self.state.v_left_mps = vl
        self.state.v_right_mps = vr
        self.state.left_wheel_rad_s = wl
        self.state.right_wheel_rad_s = wr
        self.state.left_wheel_rpm = wl * 60.0 / (2.0 * math.pi)
        self.state.right_wheel_rpm = wr * 60.0 / (2.0 * math.pi)
        self.state.left_wheel_angle_rad = (self.state.left_wheel_angle_rad + wl * dt_s) % (2.0 * math.pi)
        self.state.right_wheel_angle_rad = (self.state.right_wheel_angle_rad + wr * dt_s) % (2.0 * math.pi)

        self._trail_accum_m += abs(v) * dt_s
        if self._trail_accum_m >= 0.04:
            self._trail_accum_m = 0.0
            self.state.trail.append((x_new, y_new))
            if len(self.state.trail) > 600:
                self.state.trail.pop(0)

        return self.state


# Keep Optional import clean for type checkers
from typing import Optional  # noqa: E402
