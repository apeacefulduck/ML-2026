"""Unit tests for CrosswalkActionController (delayed stop, latch/cooldown, timed hold, pause cancel, min_score, stale/disabled)."""

from __future__ import annotations

import json

from ml.signs.crosswalk_action import CrosswalkActionController, CrosswalkActionDecision
from ml.signs.stop_action import StopActionController, StopActionDecision


def _obs(status: str, fid: int, score: float = 0.85, stale: bool = False, enabled: bool = True) -> dict:
    return {
        "enabled": enabled,
        "status": status,
        "stale": stale,
        "pred_frame_id": fid,
        "count": 1 if status == "detected" else 0,
        "max_score": score if status == "detected" else 0.0,
    }


def run_tests() -> dict:
    # 0. Subclass and alias contract + default 2.0s delay config
    assert CrosswalkActionDecision is StopActionDecision
    ctrl = CrosswalkActionController()
    assert isinstance(ctrl, StopActionController)
    assert ctrl.get_config() == {
        "enabled": True,
        "confirm_frames": 1,
        "hold_sec": 0.0,
        "cooldown_sec": 4.0,
        "delay_sec": 2.0,
        "min_score": 0.0,
    }

    # 1. Default 2.0s delay persists after crosswalk disappears, then triggers latched stop
    d_idle = ctrl.step(paused=False, just_resumed=False, crosswalk_obs=_obs("no_detection", 1), now_mono=1.0)
    assert not d_idle.should_stop and d_idle.state == "ARMED" and d_idle.streak == 0

    d0 = ctrl.step(paused=False, just_resumed=False, crosswalk_obs=_obs("detected", 2, score=0.88), now_mono=10.0)
    assert not d0.should_stop and d0.state == "DELAYING" and abs(d0.delay_remaining_s - 2.0) < 1e-6
    assert d0.to_dict()["trigger_score"] == 0.88

    d1 = ctrl.step(paused=False, just_resumed=False, crosswalk_obs=_obs("no_detection", 3), now_mono=11.0)
    assert not d1.should_stop and d1.state == "DELAYING" and abs(d1.delay_remaining_s - 1.0) < 1e-6

    d2 = ctrl.step(paused=False, just_resumed=False, crosswalk_obs=_obs("no_detection", 4, stale=True), now_mono=11.8)
    assert not d2.should_stop and d2.state == "DELAYING" and abs(d2.delay_remaining_s - 0.2) < 1e-6

    d_stop = ctrl.step(paused=False, just_resumed=False, crosswalk_obs=None, now_mono=12.0)
    assert d_stop.should_stop and d_stop.latch_pause
    assert d_stop.state == "STOPPED_LATCH" and d_stop.stop_reason == "YAYA_GECIDI"

    # 2. Stays STOPPED_LATCH while paused, enters cooldown on resume, re-arms after cooldown
    d_paused = ctrl.step(paused=True, just_resumed=False, crosswalk_obs=_obs("detected", 5), now_mono=12.5)
    assert not d_paused.should_stop and d_paused.state == "STOPPED_LATCH"

    d_res = ctrl.step(paused=False, just_resumed=True, crosswalk_obs=_obs("detected", 6), now_mono=13.0)
    assert not d_res.should_stop and d_res.state == "COOLDOWN" and abs(d_res.cooldown_remaining_s - 4.0) < 1e-6

    d_after_cd = ctrl.step(paused=False, just_resumed=False, crosswalk_obs=_obs("detected", 7), now_mono=17.5)
    assert not d_after_cd.should_stop and d_after_cd.state == "DELAYING"

    # 3. Timed hold_sec mode uses YAYA_GECIDI_BEKLEME and transitions to cooldown
    ctrl_hold = CrosswalkActionController(hold_sec=3.0, cooldown_sec=4.0, delay_sec=2.0)
    h_del = ctrl_hold.step(paused=False, just_resumed=False, crosswalk_obs=_obs("detected", 10), now_mono=20.0)
    assert h_del.state == "DELAYING" and not h_del.should_stop

    h0 = ctrl_hold.step(paused=False, just_resumed=False, crosswalk_obs=_obs("no_detection", 11), now_mono=22.0)
    assert h0.should_stop and not h0.latch_pause and h0.state == "HOLDING"
    assert h0.stop_reason == "YAYA_GECIDI_BEKLEME" and abs(h0.hold_remaining_s - 3.0) < 1e-6

    h1 = ctrl_hold.step(paused=False, just_resumed=False, crosswalk_obs=_obs("no_detection", 12), now_mono=23.5)
    assert h1.should_stop and not h1.latch_pause and h1.state == "HOLDING"
    assert h1.stop_reason == "YAYA_GECIDI_BEKLEME" and abs(h1.hold_remaining_s - 1.5) < 1e-6

    h2 = ctrl_hold.step(paused=False, just_resumed=False, crosswalk_obs=_obs("detected", 13), now_mono=25.1)
    assert not h2.should_stop and h2.state == "COOLDOWN"

    # 4. Delay cancellation on pause
    ctrl_pause = CrosswalkActionController(delay_sec=2.0)
    p0 = ctrl_pause.step(paused=False, just_resumed=False, crosswalk_obs=_obs("detected", 20), now_mono=30.0)
    assert p0.state == "DELAYING"
    p1 = ctrl_pause.step(paused=True, just_resumed=False, crosswalk_obs=_obs("no_detection", 21), now_mono=30.8)
    assert p1.state == "ARMED" and not p1.should_stop
    p2 = ctrl_pause.step(paused=False, just_resumed=True, crosswalk_obs=_obs("no_detection", 22), now_mono=33.0)
    assert p2.state == "ARMED" and not p2.should_stop

    # 5. min_score filtering and streak deduplication/reset
    ctrl_ms = CrosswalkActionController(confirm_frames=2, min_score=0.50, delay_sec=2.0)
    m0 = ctrl_ms.step(paused=False, just_resumed=False, crosswalk_obs=_obs("detected", 30, score=0.49), now_mono=40.0)
    assert m0.state == "ARMED" and m0.streak == 0 and not m0.should_stop
    m1 = ctrl_ms.step(paused=False, just_resumed=False, crosswalk_obs=_obs("detected", 31, score=0.60), now_mono=40.1)
    assert m1.state == "ARMED" and m1.streak == 1
    m1_dup = ctrl_ms.step(paused=False, just_resumed=False, crosswalk_obs=_obs("detected", 31, score=0.60), now_mono=40.15)
    assert m1_dup.state == "ARMED" and m1_dup.streak == 1
    m_low = ctrl_ms.step(paused=False, just_resumed=False, crosswalk_obs=_obs("detected", 32, score=0.40), now_mono=40.2)
    assert m_low.state == "ARMED" and m_low.streak == 0
    m2 = ctrl_ms.step(paused=False, just_resumed=False, crosswalk_obs=_obs("detected", 33, score=0.50), now_mono=40.3)
    assert m2.state == "ARMED" and m2.streak == 1
    m3 = ctrl_ms.step(paused=False, just_resumed=False, crosswalk_obs=_obs("detected", 34, score=0.75), now_mono=40.4)
    assert m3.state == "DELAYING" and m3.streak == 2 and not m3.should_stop

    # 6. Disabled and stale/disabled-observer safety
    ctrl_safe = CrosswalkActionController()
    s_stale = ctrl_safe.step(paused=False, just_resumed=False, crosswalk_obs=_obs("detected", 40, stale=True), now_mono=50.0)
    assert s_stale.state == "ARMED" and not s_stale.should_stop
    s_obs_off = ctrl_safe.step(paused=False, just_resumed=False, crosswalk_obs=_obs("detected", 41, enabled=False), now_mono=50.1)
    assert s_obs_off.state == "ARMED" and not s_obs_off.should_stop

    cfg = ctrl_safe.configure(enabled=False, confirm_frames=3, delay_sec=1.5, min_score=0.3, hold_sec=2.0, cooldown_sec=5.0)
    assert cfg == {
        "enabled": False,
        "confirm_frames": 3,
        "hold_sec": 2.0,
        "cooldown_sec": 5.0,
        "delay_sec": 1.5,
        "min_score": 0.3,
    }
    s_off = ctrl_safe.step(paused=False, just_resumed=False, crosswalk_obs=_obs("detected", 42), now_mono=50.2)
    assert s_off.state == "OFF" and not s_off.should_stop

    return {
        "passed": True,
        "tests": [
            "defaults_and_subclass",
            "default_delay_persists_to_latch",
            "resume_cooldown",
            "timed_hold",
            "delay_cancelled_on_pause",
            "min_score_and_confirm_frames",
            "disabled_and_stale_safety",
        ],
    }


if __name__ == "__main__":
    print(json.dumps(run_tests(), indent=2))
