"""Unit tests for StopActionController (immediate latch stop, cooldown on resume, timed hold, stale/disabled safety)."""

from __future__ import annotations

import json

from ml.signs.stop_action import StopActionController


def _obs(status: str, fid: int, score: float = 0.92, stale: bool = False, enabled: bool = True) -> dict:
    return {
        "enabled": enabled,
        "status": status,
        "stale": stale,
        "pred_frame_id": fid,
        "count": 1 if status == "detected" else 0,
        "max_score": score if status == "detected" else 0.0,
    }


def run_tests() -> dict:
    # 1. Immediate stop-on-STOP (confirm_frames=1, hold_sec=0 -> latched pause)
    ctrl = StopActionController(enabled=True, confirm_frames=1, hold_sec=0.0, cooldown_sec=4.0)
    d0 = ctrl.step(paused=False, just_resumed=False, stop_obs=_obs("no_detection", 1), now_mono=1.0)
    assert not d0.should_stop and d0.state == "ARMED"

    # Stale detection must NOT trigger stop
    d_stale = ctrl.step(paused=False, just_resumed=False, stop_obs=_obs("detected", 2, stale=True), now_mono=1.1)
    assert not d_stale.should_stop

    # Fresh detection triggers immediate latched stop
    d_hit = ctrl.step(paused=False, just_resumed=False, stop_obs=_obs("detected", 3, score=0.94), now_mono=1.2)
    assert d_hit.should_stop and d_hit.latch_pause and d_hit.stop_reason == "STOP_TABELASI"
    assert d_hit.state == "STOPPED_LATCH"

    # While paused, stays STOPPED_LATCH
    d_paused = ctrl.step(paused=True, just_resumed=False, stop_obs=_obs("detected", 4), now_mono=2.0)
    assert not d_paused.should_stop and d_paused.state == "STOPPED_LATCH"

    # When user presses START again, cooldown prevents instant re-trigger while driving past the sign
    d_res = ctrl.step(paused=False, just_resumed=True, stop_obs=_obs("detected", 5), now_mono=3.0)
    assert not d_res.should_stop and d_res.state == "COOLDOWN" and d_res.cooldown_remaining_s > 3.5

    # After cooldown expires (t=7.5), a new STOP sign triggers again
    d_hit2 = ctrl.step(paused=False, just_resumed=False, stop_obs=_obs("detected", 6), now_mono=7.5)
    assert d_hit2.should_stop and d_hit2.latch_pause and d_hit2.stop_reason == "STOP_TABELASI"

    # 2. Timed hold mode (hold_sec=3.0, cooldown_sec=4.0)
    ctrl2 = StopActionController(enabled=True, confirm_frames=1, hold_sec=3.0, cooldown_sec=4.0)
    h1 = ctrl2.step(paused=False, just_resumed=False, stop_obs=_obs("detected", 10), now_mono=10.0)
    assert h1.should_stop and not h1.latch_pause and h1.state == "HOLDING" and abs(h1.hold_remaining_s - 3.0) < 1e-6
    h2 = ctrl2.step(paused=False, just_resumed=False, stop_obs=_obs("no_detection", 11), now_mono=12.0)
    assert h2.should_stop and h2.state == "HOLDING" and abs(h2.hold_remaining_s - 1.0) < 1e-6
    h3 = ctrl2.step(paused=False, just_resumed=False, stop_obs=_obs("detected", 12), now_mono=13.1)
    assert not h3.should_stop and h3.state == "COOLDOWN"

    # 3. Disabled mode never stops
    ctrl3 = StopActionController(enabled=False, confirm_frames=1, hold_sec=0.0, cooldown_sec=4.0)
    d_off = ctrl3.step(paused=False, just_resumed=False, stop_obs=_obs("detected", 20), now_mono=1.0)
    assert not d_off.should_stop and d_off.state == "OFF"

    return {"passed": True, "tests": ["immediate_latch_stop", "stale_ignored", "resume_cooldown", "timed_hold", "disabled_no_stop"]}


if __name__ == "__main__":
    print(json.dumps(run_tests(), indent=2))
