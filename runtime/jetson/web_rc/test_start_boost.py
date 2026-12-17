import sys
import unittest
from pathlib import Path

WEB_RC_DIR = str(Path(__file__).resolve().parent)
if WEB_RC_DIR not in sys.path:
    sys.path.insert(0, WEB_RC_DIR)

from start_boost import DEFAULT_START_BOOST, LEGACY_START_BOOST, StartBoost


class TestStartBoost(unittest.TestCase):
    def test_defaults_and_legacy_presets(self):
        self.assertEqual(
            DEFAULT_START_BOOST,
            {"start_boost_pwm": 105, "start_boost_ms": 250, "relaunch_boost": True},
        )
        self.assertEqual(
            LEGACY_START_BOOST,
            {"start_boost_pwm": 75, "start_boost_ms": 1000, "relaunch_boost": False},
        )

    def test_straight_boost_for_250ms_then_drops_back(self):
        sb = StartBoost()
        self.assertEqual(sb.apply(1.000, True, False, True, "pwm", 62, 62), (105, 105, True))
        self.assertEqual(sb.apply(1.100, False, False, True, "pwm", 62, 62), (105, 105, True))
        self.assertEqual(sb.apply(1.249, False, False, True, "pwm", 62, 62), (105, 105, True))
        self.assertEqual(sb.apply(1.250, False, False, True, "pwm", 62, 62), (62, 62, False))
        self.assertEqual(sb.apply(1.500, False, False, True, "pwm", 62, 62), (62, 62, False))

    def test_turn_not_overboosted_and_proportional_scaling(self):
        sb = StartBoost(duration_ms=250, start_pwm=105, base_pwm=62, max_pwm=210)
        # peak = 106 >= 105 -> unchanged
        self.assertEqual(sb.apply(2.000, True, False, True, "pwm", -80, 106), (-80, 106, False))
        # peak = 80 < 105 -> scaled proportionally by 105/80 -> (-79, 105)
        self.assertEqual(sb.apply(2.050, False, False, True, "pwm", -60, 80), (-79, 105, True))
        # stationary inner wheel stays 0
        self.assertEqual(sb.apply(2.100, False, False, True, "pwm", 0, 62), (0, 105, True))
        # max_pwm clamp respected
        sb_low_cap = StartBoost(duration_ms=250, start_pwm=105, base_pwm=62, max_pwm=90)
        self.assertEqual(sb_low_cap.apply(3.000, True, False, True, "pwm", 62, 62), (90, 90, True))

    def test_relaunch_after_cancel_or_zero_command(self):
        sb = StartBoost(duration_ms=250, start_pwm=105, base_pwm=62, max_pwm=210)
        self.assertEqual(sb.apply(1.000, True, False, True, "pwm", 62, 62), (105, 105, True))
        sb.cancel()
        self.assertEqual(sb.apply(1.050, False, False, True, "pwm", 62, 62), (62, 62, False))
        self.assertEqual(sb.apply(1.100, True, False, True, "pwm", 62, 62), (105, 105, True))

        # 0,0 cancels pending boost; next move with just_started=True retriggers
        self.assertEqual(sb.apply(1.150, False, False, True, "pwm", 0, 0), (0, 0, False))
        self.assertEqual(sb.apply(1.200, False, False, True, "pwm", 62, 62), (62, 62, False))
        self.assertEqual(sb.apply(1.250, True, False, True, "pwm", 62, 62), (105, 105, True))

    def test_zero_duration_or_zero_pwm_disables_boost(self):
        sb_zero_ms = StartBoost(duration_ms=0, start_pwm=105, base_pwm=62, max_pwm=210)
        self.assertEqual(sb_zero_ms.apply(1.0, True, False, True, "pwm", 62, 62), (62, 62, False))

        sb_zero_pwm = StartBoost(duration_ms=250, start_pwm=0, base_pwm=62, max_pwm=210)
        self.assertEqual(sb_zero_pwm.apply(1.0, True, False, True, "pwm", 62, 62), (62, 62, False))

    def test_legacy_preset_behavior_and_dynamic_duration(self):
        sb = StartBoost(
            duration_ms=LEGACY_START_BOOST["start_boost_ms"],
            start_pwm=LEGACY_START_BOOST["start_boost_pwm"],
            base_pwm=62,
            max_pwm=210,
        )
        self.assertAlmostEqual(sb.duration, 1.0)
        self.assertEqual(sb.apply(10.0, True, False, True, "pwm", 62, 62), (75, 75, True))
        self.assertEqual(sb.apply(10.9, False, False, True, "pwm", 62, 62), (75, 75, True))
        self.assertEqual(sb.apply(11.0, False, False, True, "pwm", 62, 62), (62, 62, False))

        # Dynamic duration_ms update
        sb.duration_ms = 200
        self.assertAlmostEqual(sb.duration, 0.2)
        self.assertEqual(sb.apply(12.0, True, False, True, "pwm", 62, 62), (75, 75, True))
        self.assertEqual(sb.apply(12.2, False, False, True, "pwm", 62, 62), (62, 62, False))


if __name__ == "__main__":
    unittest.main()
