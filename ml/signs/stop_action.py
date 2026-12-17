"""Deterministic STOP-sign braking/stopping controller for autonomous lane following."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional


@dataclass
class StopActionDecision:
    should_stop: bool
    latch_pause: bool
    stop_reason: Optional[str]
    state: str  # "OFF" | "ARMED" | "DELAYING" | "STOPPED_LATCH" | "HOLDING" | "COOLDOWN"
    streak: int
    hold_remaining_s: float = 0.0
    cooldown_remaining_s: float = 0.0
    delay_remaining_s: float = 0.0
    trigger_score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "should_stop": self.should_stop,
            "latch_pause": self.latch_pause,
            "stop_reason": self.stop_reason,
            "state": self.state,
            "streak": self.streak,
            "hold_remaining_s": round(self.hold_remaining_s, 2),
            "cooldown_remaining_s": round(self.cooldown_remaining_s, 2),
            "delay_remaining_s": round(self.delay_remaining_s, 2),
            "trigger_score": round(self.trigger_score, 4),
        }


class StopActionController:
    """Converts fresh STOP sign observations into immediate, safe braking decisions.

    Modes:
      - hold_sec == 0.0 (default): Latched full stop (`paused=True`, `stop_reason="STOP_TABELASI"`).
        When the user manually presses START again, `cooldown_sec` prevents instant re-triggering
        while the car drives past the same STOP sign.
      - hold_sec > 0.0: Holds `X` for `hold_sec` seconds, then automatically resumes lane following
        with `cooldown_sec` seconds of cooldown.
    """

    def __init__(
        self,
        enabled: bool = True,
        confirm_frames: int = 1,
        hold_sec: float = 0.0,
        cooldown_sec: float = 4.0,
        delay_sec: float = 0.0,
        min_score: float = 0.0,
        latch_reason: str = "STOP_TABELASI",
        hold_reason: str = "STOP_TABELASI_BEKLEME",
    ) -> None:
        self.enabled = bool(enabled)
        self.confirm_frames = max(1, int(confirm_frames))
        self.hold_sec = max(0.0, float(hold_sec))
        self.cooldown_sec = max(0.0, float(cooldown_sec))
        self.delay_sec = max(0.0, float(delay_sec))
        self.min_score = max(0.0, min(1.0, float(min_score)))
        self.latch_reason = str(latch_reason)
        self.hold_reason = str(hold_reason)

        self._streak = 0
        self._last_counted_pred_frame_id = -1
        self._delay_until = 0.0
        self._hold_until = 0.0
        self._cooldown_until = 0.0
        self._latched_by_stop = False
        self._last_trigger_score = 0.0

    def reset(self) -> None:
        self._streak = 0
        self._last_counted_pred_frame_id = -1
        self._delay_until = 0.0
        self._hold_until = 0.0
        self._cooldown_until = 0.0
        self._latched_by_stop = False
        self._last_trigger_score = 0.0

    def configure(
        self,
        *,
        enabled: Optional[bool] = None,
        confirm_frames: Optional[int] = None,
        hold_sec: Optional[float] = None,
        cooldown_sec: Optional[float] = None,
        delay_sec: Optional[float] = None,
        min_score: Optional[float] = None,
    ) -> dict[str, Any]:
        if enabled is not None:
            self.enabled = bool(enabled)
            if not self.enabled:
                self.reset()
        if confirm_frames is not None:
            self.confirm_frames = max(1, min(60, int(confirm_frames)))
        if hold_sec is not None:
            self.hold_sec = max(0.0, min(30.0, float(hold_sec)))
        if cooldown_sec is not None:
            self.cooldown_sec = max(0.0, min(30.0, float(cooldown_sec)))
        if delay_sec is not None:
            self.delay_sec = max(0.0, min(10.0, float(delay_sec)))
        if min_score is not None:
            self.min_score = max(0.0, min(1.0, float(min_score)))
        return self.get_config()

    def get_config(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "confirm_frames": self.confirm_frames,
            "hold_sec": round(self.hold_sec, 2),
            "cooldown_sec": round(self.cooldown_sec, 2),
            "delay_sec": round(self.delay_sec, 2),
            "min_score": round(self.min_score, 2),
        }

    def _enter_stop(self, now_mono: float) -> StopActionDecision:
        if self.hold_sec > 0.0:
            self._hold_until = now_mono + self.hold_sec
            return StopActionDecision(
                should_stop=True,
                latch_pause=False,
                stop_reason=self.hold_reason,
                state="HOLDING",
                streak=self._streak,
                hold_remaining_s=self.hold_sec,
                trigger_score=self._last_trigger_score,
            )
        self._latched_by_stop = True
        return StopActionDecision(
            should_stop=True,
            latch_pause=True,
            stop_reason=self.latch_reason,
            state="STOPPED_LATCH",
            streak=self._streak,
            trigger_score=self._last_trigger_score,
        )

    def step(
        self,
        *,
        paused: bool,
        just_resumed: bool,
        stop_obs: Optional[dict[str, Any]],
        now_mono: float,
    ) -> StopActionDecision:
        if not self.enabled:
            self._streak = 0
            self._delay_until = 0.0
            return StopActionDecision(False, False, None, "OFF", 0)

        if just_resumed:
            # If resuming after a latched STOP sign stop, apply cooldown so car can drive past the sign
            if self._latched_by_stop and self.cooldown_sec > 0.0:
                self._cooldown_until = now_mono + self.cooldown_sec
            self._latched_by_stop = False
            self._delay_until = 0.0
            self._hold_until = 0.0
            self._streak = 0

        if paused:
            self._streak = 0
            self._delay_until = 0.0
            state = "STOPPED_LATCH" if self._latched_by_stop else "ARMED"
            return StopActionDecision(False, False, None, state, 0, trigger_score=self._last_trigger_score)

        # Active delay countdown (continues even if STOP sign leaves frame or becomes stale)
        if self._delay_until > 0.0:
            rem = self._delay_until - now_mono
            if rem > 0.0:
                return StopActionDecision(
                    should_stop=False,
                    latch_pause=False,
                    stop_reason=None,
                    state="DELAYING",
                    streak=self._streak,
                    delay_remaining_s=rem,
                    trigger_score=self._last_trigger_score,
                )
            self._delay_until = 0.0
            return self._enter_stop(now_mono)

        # Active timed hold (hold_sec > 0 mode)
        if self._hold_until > 0.0:
            rem = self._hold_until - now_mono
            if rem > 0.0:
                return StopActionDecision(
                    should_stop=True,
                    latch_pause=False,
                    stop_reason=self.hold_reason,
                    state="HOLDING",
                    streak=self._streak,
                    hold_remaining_s=rem,
                    trigger_score=self._last_trigger_score,
                )
            self._hold_until = 0.0
            self._streak = 0
            if self.cooldown_sec > 0.0:
                self._cooldown_until = now_mono + self.cooldown_sec

        # Cooldown window after resuming
        if self._cooldown_until > now_mono:
            rem_cd = self._cooldown_until - now_mono
            self._streak = 0
            return StopActionDecision(
                should_stop=False,
                latch_pause=False,
                stop_reason=None,
                state="COOLDOWN",
                streak=0,
                cooldown_remaining_s=rem_cd,
            )

        # Evaluate fresh observation only
        if not stop_obs or not stop_obs.get("enabled") or stop_obs.get("stale"):
            self._streak = 0
            return StopActionDecision(False, False, None, "ARMED", 0)

        status = stop_obs.get("status")
        pred_fid = int(stop_obs.get("pred_frame_id", -1))
        max_score = float(stop_obs.get("max_score", 0.0))
        if status == "detected" and int(stop_obs.get("count", 0)) > 0 and max_score >= self.min_score:
            # Count each new STOP inference frame once (avoid double-counting same frame at higher control FPS)
            if pred_fid != self._last_counted_pred_frame_id:
                self._streak += 1
                self._last_counted_pred_frame_id = pred_fid
            self._last_trigger_score = max_score

            if self._streak >= self.confirm_frames:
                if self.delay_sec > 0.0:
                    self._delay_until = now_mono + self.delay_sec
                    return StopActionDecision(
                        should_stop=False,
                        latch_pause=False,
                        stop_reason=None,
                        state="DELAYING",
                        streak=self._streak,
                        delay_remaining_s=self.delay_sec,
                        trigger_score=self._last_trigger_score,
                    )
                return self._enter_stop(now_mono)
        else:
            if pred_fid != self._last_counted_pred_frame_id:
                self._streak = 0
                self._last_counted_pred_frame_id = pred_fid

        return StopActionDecision(False, False, None, "ARMED", self._streak)
