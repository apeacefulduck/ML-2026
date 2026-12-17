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

    # 4. Delay countdown persists after sign disappears or becomes stale, then triggers latch stop
    ctrl4 = StopActionController(enabled=True, confirm_frames=1, hold_sec=0.0, cooldown_sec=4.0, delay_sec=1.0)
    dl0 = ctrl4.step(paused=False, just_resumed=False, stop_obs=_obs("detected", 30, score=0.91), now_mono=10.0)
    assert not dl0.should_stop and dl0.state == "DELAYING" and abs(dl0.delay_remaining_s - 1.0) < 1e-6
    assert dl0.to_dict()["delay_remaining_s"] == 1.0
    dl1 = ctrl4.step(paused=False, just_resumed=False, stop_obs=_obs("no_detection", 31), now_mono=10.4)
    assert not dl1.should_stop and dl1.state == "DELAYING" and abs(dl1.delay_remaining_s - 0.6) < 1e-6
    dl2 = ctrl4.step(paused=False, just_resumed=False, stop_obs=_obs("no_detection", 32, stale=True), now_mono=10.9)
    assert not dl2.should_stop and dl2.state == "DELAYING" and abs(dl2.delay_remaining_s - 0.1) < 1e-6
    dl3 = ctrl4.step(paused=False, just_resumed=False, stop_obs=None, now_mono=11.0)
    assert dl3.should_stop and dl3.latch_pause and dl3.state == "STOPPED_LATCH" and dl3.stop_reason == "STOP_TABELASI"

    # 5. Delay countdown transitions to timed hold when hold_sec > 0
    ctrl5 = StopActionController(enabled=True, confirm_frames=1, hold_sec=2.5, cooldown_sec=4.0, delay_sec=1.0)
    dh0 = ctrl5.step(paused=False, just_resumed=False, stop_obs=_obs("detected", 40), now_mono=20.0)
    assert dh0.state == "DELAYING" and not dh0.should_stop
    dh1 = ctrl5.step(paused=False, just_resumed=False, stop_obs=_obs("no_detection", 41), now_mono=21.05)
    assert dh1.should_stop and not dh1.latch_pause and dh1.state == "HOLDING" and abs(dh1.hold_remaining_s - 2.5) < 1e-6

    # 6. Delay countdown cancelled on pause and on just_resumed
    ctrl6 = StopActionController(enabled=True, confirm_frames=1, hold_sec=0.0, cooldown_sec=4.0, delay_sec=1.0)
    dp0 = ctrl6.step(paused=False, just_resumed=False, stop_obs=_obs("detected", 50), now_mono=30.0)
    assert dp0.state == "DELAYING"
    dp1 = ctrl6.step(paused=True, just_resumed=False, stop_obs=_obs("no_detection", 51), now_mono=30.3)
    assert dp1.state == "ARMED" and not dp1.should_stop
    dp2 = ctrl6.step(paused=False, just_resumed=True, stop_obs=_obs("no_detection", 52), now_mono=32.0)
    assert dp2.state == "ARMED" and not dp2.should_stop

    ctrl6b = StopActionController(enabled=True, confirm_frames=1, hold_sec=0.0, cooldown_sec=4.0, delay_sec=1.0)
    dr0 = ctrl6b.step(paused=False, just_resumed=False, stop_obs=_obs("detected", 55), now_mono=40.0)
    assert dr0.state == "DELAYING"
    dr1 = ctrl6b.step(paused=False, just_resumed=True, stop_obs=_obs("no_detection", 56), now_mono=40.2)
    assert dr1.state == "ARMED" and not dr1.should_stop

    # 7. min_score filtering and streak reset on low score
    ctrl7 = StopActionController(enabled=True, confirm_frames=2, hold_sec=0.0, min_score=0.70)
    assert ctrl7.get_config()["min_score"] == 0.7
    assert ctrl7.get_config()["delay_sec"] == 0.0
    ms0 = ctrl7.step(paused=False, just_resumed=False, stop_obs=_obs("detected", 60, score=0.80), now_mono=50.0)
    assert ms0.state == "ARMED" and ms0.streak == 1
    ms1 = ctrl7.step(paused=False, just_resumed=False, stop_obs=_obs("detected", 61, score=0.69), now_mono=50.1)
    assert ms1.state == "ARMED" and ms1.streak == 0 and not ms1.should_stop
    ms2 = ctrl7.step(paused=False, just_resumed=False, stop_obs=_obs("detected", 62, score=0.70), now_mono=50.2)
    assert ms2.state == "ARMED" and ms2.streak == 1
    ms3 = ctrl7.step(paused=False, just_resumed=False, stop_obs=_obs("detected", 63, score=0.75), now_mono=50.3)
    assert ms3.should_stop and ms3.state == "STOPPED_LATCH"

    # 8. confirm_frames=20 via configure (clamped 1..60)
    ctrl8 = StopActionController(enabled=True, confirm_frames=1, hold_sec=0.0)
    cfg = ctrl8.configure(confirm_frames=20, delay_sec=1.5, min_score=0.75)
    assert cfg["confirm_frames"] == 20 and cfg["delay_sec"] == 1.5 and cfg["min_score"] == 0.75
    for i in range(19):
        dc = ctrl8.step(paused=False, just_resumed=False, stop_obs=_obs("detected", 100 + i, score=0.90), now_mono=60.0 + i * 0.05)
        assert dc.state == "ARMED" and dc.streak == i + 1 and not dc.should_stop
    dc_same = ctrl8.step(paused=False, just_resumed=False, stop_obs=_obs("detected", 118, score=0.90), now_mono=60.96)
    assert dc_same.state == "ARMED" and dc_same.streak == 19
    dc20 = ctrl8.step(paused=False, just_resumed=False, stop_obs=_obs("detected", 119, score=0.90), now_mono=61.0)
    assert dc20.state == "DELAYING" and dc20.streak == 20 and abs(dc20.delay_remaining_s - 1.5) < 1e-6

    return {
        "passed": True,
        "tests": [
            "immediate_latch_stop",
            "stale_ignored",
            "resume_cooldown",
            "timed_hold",
            "disabled_no_stop",
            "delay_persists_to_latch",
            "delay_to_timed_hold",
            "delay_cancelled_on_pause_resume",
            "min_score_filter",
            "confirm_frames_20",
        ],
    }


if __name__ == "__main__":
    print(json.dumps(run_tests(), indent=2))
