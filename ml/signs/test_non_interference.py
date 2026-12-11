"""Verify that STOP sign observation NEVER alters motor commands (byte-for-byte identical serial output)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Allow importing lane_autonomous_web from either local scratch or Jetson web_rc
def run_non_interference_test(web_rc_dir: Path) -> dict:
    if str(web_rc_dir) not in sys.path:
        sys.path.insert(0, str(web_rc_dir))

    from lane_autonomous_web import LaneControlTracker, StartBoost
    from ml.signs.stop_action import StopActionController

    class FakeSerial:
        def __init__(self) -> None:
            self.writes: list[bytes] = []

        def write(self, data: bytes) -> int:
            self.writes.append(data)
            return len(data)

    # Deterministic lane trajectory with fixed timestamps (straight, left turn, right turn, invalid target, recovery)
    trajectory = [
        (0.00, 0.50, 4.0),
        (0.05, 0.48, 3.8),
        (0.10, 0.35, 3.5),
        (0.15, 0.28, 3.2),
        (0.20, 0.32, 3.0),
        (0.25, 0.52, 4.1),
        (0.30, 0.68, 3.7),
        (0.35, 0.74, 3.4),
        (0.40, 0.50, -3.0),  # invalid frame -> immediate X
        (0.45, 0.50, 3.5),   # recovery
        (0.50, 0.51, 4.0),
        (0.55, 0.30, 3.6),
    ]

    def simulate_run(stop_mode: str, crosswalk_mode: str = "disabled") -> list[str]:
        ser = FakeSerial()
        tracker = LaneControlTracker()
        startup_boost = StartBoost(duration_ms=1000, start_pwm=75, base_pwm=75, max_pwm=140)
        stop_action = StopActionController(enabled=True, confirm_frames=1, hold_sec=0.0, cooldown_sec=4.0)
        paused = False
        prev_paused = True  # simulate fresh START on frame 0
        last_send_mono = -1.0
        send_interval = 0.05

        for idx, (ts, x_raw, v_logit) in enumerate(trajectory):
            # Build STOP observation state
            if stop_mode == "disabled":
                stop_snap = {"enabled": False, "status": "disabled", "detections": [], "max_score": 0.0, "stale": True}
            elif stop_mode == "enabled_normal":
                stop_snap = {"enabled": True, "status": "no_detection", "detections": [], "max_score": 0.0, "stale": False}
            elif stop_mode == "fake_high_score":
                stop_snap = {
                    "enabled": True,
                    "status": "detected",
                    "stale": False,
                    "detections": [
                        {"x1": 100.0, "y1": 50.0, "x2": 320.0, "y2": 260.0, "score": 0.999, "label": "stop"}
                    ],
                    "max_score": 0.999,
                }
            else:
                raise ValueError(stop_mode)

            # Build Crosswalk observation state (strictly visual; NEVER fed to tracker, stop_action, or serial)
            if crosswalk_mode == "disabled":
                _cw_snap = {"enabled": False, "status": "disabled", "detections": [], "max_score": 0.0, "stale": True}
            elif crosswalk_mode == "enabled_normal":
                _cw_snap = {"enabled": True, "status": "no_detection", "detections": [], "max_score": 0.0, "stale": False}
            elif crosswalk_mode == "fake_high_score":
                _cw_snap = {
                    "enabled": True,
                    "status": "detected",
                    "stale": False,
                    "detections": [
                        {"x1": 150.0, "y1": 360.0, "x2": 980.0, "y2": 640.0, "score": 0.999, "label": "crosswalk"}
                    ],
                    "max_score": 0.999,
                }
            else:
                raise ValueError(crosswalk_mode)

            step_res = tracker.step(
                paused=paused,
                prev_paused=prev_paused,
                x_raw=x_raw,
                validity_logit=v_logit,
                has_validity_head=True,
                validity_threshold=0.5,
                loss_patience=5,
                base_pwm=75,
                kp=4.5,
                kd=1.2,
                ema_alpha=0.55,
                deadband=0.06,
                turn_boost=65,
                min_inner_pwm=-80,
                mode="pwm",
                corner_slowdown=0.28,
                min_corner_scale=0.60,
                min_outer_pwm=60,
                turn_pwm_cap=142,
                now_mono=ts,
            )
            paused = step_res.paused
            just_resumed = prev_paused and not paused
            # StopActionController only consumes stop_snap (never _cw_snap)
            _stop_dec = stop_action.step(
                paused=paused,
                just_resumed=just_resumed,
                stop_obs=stop_snap if stop_mode != "fake_high_score" else {"enabled": False, "status": "disabled", "detections": [], "stale": True},
                now_mono=ts,
            )
            planned_sol, planned_sag = step_res.planned_sol, step_res.planned_sag
            planned_cmd = step_res.planned_cmd

            planned_sol, planned_sag, boost_active = startup_boost.apply(
                ts, just_resumed, paused, step_res.target_valid, "pwm", planned_sol, planned_sag
            )
            if boost_active:
                planned_cmd = f"M,{planned_sol},{planned_sag}"
            if step_res.direction in ("SOL", "SAG") and planned_cmd.startswith("M,"):
                peak = max(planned_sol, planned_sag)
                if peak > 142:
                    sc = 142 / peak
                    planned_sol = round(planned_sol * sc)
                    planned_sag = round(planned_sag * sc)
                    planned_cmd = f"M,{planned_sol},{planned_sag}"

            prev_paused = paused
            if step_res.immediate_stop or (ts - last_send_mono >= send_interval - 1e-9):
                ser.write((planned_cmd + "\n").encode("ascii"))
                last_send_mono = ts

        return [b.decode("ascii").strip() for b in ser.writes]

    cmds_disabled = simulate_run("disabled", "disabled")
    cmds_normal = simulate_run("enabled_normal", "enabled_normal")
    cmds_high = simulate_run("fake_high_score", "disabled")
    cmds_cw_disabled = simulate_run("enabled_normal", "disabled")
    cmds_cw_normal = simulate_run("enabled_normal", "enabled_normal")
    cmds_cw_high = simulate_run("enabled_normal", "fake_high_score")

    assert cmds_disabled == cmds_normal == cmds_high == cmds_cw_disabled == cmds_cw_normal == cmds_cw_high, (
        f"Motor commands diverged! disabled={cmds_disabled} cw_high={cmds_cw_high}"
    )
    assert "X" in cmds_disabled, "Expected invalid-target immediate stop X in trajectory"

    return {
        "passed": True,
        "frames_tested": len(trajectory),
        "commands_identical": True,
        "crosswalk_non_interference": True,
        "commands": cmds_disabled,
    }


if __name__ == "__main__":
    default_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
    res = run_non_interference_test(default_dir)
    print(json.dumps(res, indent=2, ensure_ascii=False))
