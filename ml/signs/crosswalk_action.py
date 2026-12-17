"""Deterministic crosswalk delayed-stop controller for autonomous lane following."""

from __future__ import annotations

from typing import Any, Optional

from ml.signs.stop_action import StopActionController, StopActionDecision

CrosswalkActionDecision = StopActionDecision


class CrosswalkActionController(StopActionController):
    """Converts fresh crosswalk observations into delayed full-stop decisions.

    Shares the StopActionController state machine (OFF, ARMED, DELAYING,
    STOPPED_LATCH, HOLDING, COOLDOWN) with crosswalk-specific defaults
    (delay_sec=2.0, latch_reason="YAYA_GECIDI", hold_reason="YAYA_GECIDI_BEKLEME").
    """

    def __init__(
        self,
        enabled: bool = True,
        confirm_frames: int = 1,
        hold_sec: float = 0.0,
        cooldown_sec: float = 4.0,
        delay_sec: float = 2.0,
        min_score: float = 0.0,
        latch_reason: str = "YAYA_GECIDI",
        hold_reason: str = "YAYA_GECIDI_BEKLEME",
    ) -> None:
        super().__init__(
            enabled=enabled,
            confirm_frames=confirm_frames,
            hold_sec=hold_sec,
            cooldown_sec=cooldown_sec,
            delay_sec=delay_sec,
            min_score=min_score,
            latch_reason=latch_reason,
            hold_reason=hold_reason,
        )

    def step(
        self,
        *,
        paused: bool,
        just_resumed: bool,
        crosswalk_obs: Optional[dict[str, Any]],
        now_mono: float,
    ) -> CrosswalkActionDecision:
        return super().step(
            paused=paused,
            just_resumed=just_resumed,
            stop_obs=crosswalk_obs,
            now_mono=now_mono,
        )
