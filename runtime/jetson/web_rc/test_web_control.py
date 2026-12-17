import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, urlopen

if '/home/apeacefulduck/ML-2026' not in sys.path:
    sys.path.insert(0, '/home/apeacefulduck/ML-2026')
from lane_autonomous_web import LaneControlTracker, compute_differential_pwm
from web_control import Control, LEGACY_BOOST_CONFIG, serve


class FakeSerial:
    def __init__(self): self.sent = []
    def write(self, b): self.sent.append(b)


class TestControl(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ckpt_dir = Path(self.tmp.name)
        (self.ckpt_dir / 'lane_kitkatv3_224x128_best.pt').write_bytes(b'pt1')
        (self.ckpt_dir / 'lane_exp6_manual_224x128_best.pt').write_bytes(b'pt2')
        (self.ckpt_dir / 'wakeword_kitkat.pt').write_bytes(b'ww')
        self.ser = FakeSerial()
        self.c = Control(self.ser, 'a' * 32, ckpt_dir=self.ckpt_dir)
        self.state = SimpleNamespace(paused=True, stop_reason='', can_start=True)

    def tearDown(self):
        self.tmp.cleanup()

    def test_initial_and_stop_gate(self):
        self.c.send('M,65,65'); self.assertEqual(self.ser.sent[-1], b'X\n')
        self.c.start(); self.c.sync(self.state); self.c.send('M,65,65')
        self.assertEqual(self.ser.sent[-1], b'M,65,65\n')
        self.c.stop('STOP'); self.c.send('M,65,65')
        self.assertEqual(self.ser.sent[-2:], [b'X\n', b'X\n'])

    def test_timeout_cancels_pending_start(self):
        self.c.start(); self.c.last_heartbeat = time.monotonic() - 3
        t = threading.Thread(target=self.c.watchdog, daemon=True); t.start()
        time.sleep(.25); self.c.ready = False; t.join(1)
        self.c.sync(self.state)
        self.assertTrue(self.state.paused); self.assertEqual(self.ser.sent[-1], b'X\n')

    def test_start_needs_ready(self):
        self.c.ready = False; self.assertFalse(self.c.start())

    def test_auto_config_validation_and_checkpoints(self):
        self.assertEqual(
            self.c.available_checkpoints(),
            ['checkpoints/lane_exp6_manual_224x128_best.pt', 'checkpoints/lane_kitkatv3_224x128_best.pt'],
        )
        cfg = self.c.get_auto_config()
        self.assertEqual(cfg['base_pwm'], 62)
        self.assertEqual(cfg['turn_boost'], 85)
        self.assertEqual(cfg['turn_pwm_cap'], 210)
        self.assertEqual(cfg['kp'], 8.5)
        self.assertEqual(cfg['kd'], 1.2)
        self.assertEqual(cfg['ema_alpha'], 0.4)
        self.assertEqual(cfg['deadband'], 0.09)
        self.assertEqual(cfg['corner_slowdown'], 0.0)
        self.assertEqual(cfg['min_corner_scale'], 0.6)
        self.assertEqual(cfg['min_outer_pwm'], 106)
        self.assertEqual(cfg['min_inner_pwm'], -80)
        self.assertEqual(cfg['start_boost_pwm'], 105)
        self.assertEqual(cfg['start_boost_ms'], 250)
        self.assertIs(cfg['relaunch_boost'], True)
        self.assertEqual(cfg['ckpt'], 'checkpoints/lane_kitkatv3_224x128_best.pt')
        self.assertEqual(
            LEGACY_BOOST_CONFIG,
            {'start_boost_pwm': 75, 'start_boost_ms': 1000, 'relaunch_boost': False},
        )

        updated = self.c.set_auto_config({
            'base_pwm': 75,
            'turn_boost': 65,
            'turn_pwm_cap': 210,
            'kp': 5.0,
            'kd': 1.4,
            'ema_alpha': 0.55,
            'deadband': 0.03,
            'corner_slowdown': 0.25,
            'min_corner_scale': 0.65,
            'min_outer_pwm': 58,
            'min_inner_pwm': 10,
            'start_boost_pwm': 75,
            'start_boost_ms': 1000,
            'relaunch_boost': False,
            'ckpt': 'checkpoints/lane_exp6_manual_224x128_best.pt',
        })
        self.assertEqual(updated['base_pwm'], 75)
        self.assertEqual(updated['min_inner_pwm'], 10)
        self.assertEqual(updated['start_boost_pwm'], 75)
        self.assertEqual(updated['start_boost_ms'], 1000)
        self.assertIs(updated['relaunch_boost'], False)
        self.assertEqual(self.c.consume_pending_ckpt(), 'checkpoints/lane_exp6_manual_224x128_best.pt')
        self.assertIsNone(self.c.consume_pending_ckpt())
        self.c.finish_ckpt_load('checkpoints/lane_exp6_manual_224x128_best.pt', None)
        self.assertFalse(self.c.ckpt_loading)
        self.assertIsNone(self.c.ckpt_error)

        for bad in (
            {'base_pwm': 300},
            {'base_pwm': True},
            {'turn_boost': -1},
            {'turn_pwm_cap': 0},
            {'turn_pwm_cap': 256},
            {'kp': -0.5},
            {'ema_alpha': 0.0},
            {'ema_alpha': 1.5},
            {'deadband': 0.8},
            {'corner_slowdown': 1.2},
            {'min_corner_scale': 0.05},
            {'min_outer_pwm': 256},
            {'min_inner_pwm': -121},
            {'start_boost_pwm': -1},
            {'start_boost_pwm': 256},
            {'start_boost_pwm': True},
            {'start_boost_ms': -1},
            {'start_boost_ms': 2001},
            {'start_boost_ms': False},
            {'relaunch_boost': 1},
            {'relaunch_boost': 0},
            {'relaunch_boost': 'true'},
            {'relaunch_boost': None},
            {'ckpt': '../secret.pt'},
            {'ckpt': 'checkpoints/nonexistent.pt'},
        ):
            with self.assertRaises(ValueError):
                self.c.set_auto_config(bad)

    def test_pwm_and_tracker_live_params(self):
        l_s, r_s, d_s, _ = compute_differential_pwm(0.5, 0.0, 60, 4.5, 1.2, 0.04, 75, 0, 0.28, 0.60, 60)
        self.assertEqual((l_s, r_s, d_s), (60, 60, 'DUZ'))

        l_t, r_t, d_t, _ = compute_differential_pwm(0.1, 0.0, 60, 4.5, 1.2, 0.04, 75, 10, 0.28, 0.60, 60)
        self.assertEqual(d_t, 'SOL')
        self.assertEqual((l_t, r_t), (10, 97))

        # Negative inner PWM (reverse inner wheel on sharp turn)
        l_rev, r_rev, d_rev, _ = compute_differential_pwm(0.1, 0.0, 60, 4.5, 1.2, 0.04, 75, -120, 0.28, 0.60, 60)
        self.assertEqual((l_rev, r_rev, d_rev), (-120, 97, 'SOL'))

        # Negative deadzone guard (-55..-1): turn <= 0.5 -> 0, turn > 0.5 -> -65
        l_dz_low, _, _, _ = compute_differential_pwm(0.5 - 0.04 - 0.40 / 4.5, 0.0, 60, 4.5, 1.2, 0.04, 75, -120, 0.0, 0.60, 60)
        self.assertEqual(l_dz_low, 0)
        l_dz_high, _, _, _ = compute_differential_pwm(0.5 - 0.04 - 0.55 / 4.5, 0.0, 60, 4.5, 1.2, 0.04, 75, -80, 0.0, 0.60, 60)
        self.assertEqual(l_dz_high, -65)

        # Outer clamp check
        l_c, r_c, _, _ = compute_differential_pwm(0.1, 0.0, 40, 4.5, 1.2, 0.04, 30, 0, 0.80, 0.30, 60)
        self.assertEqual((l_c, r_c), (0, 60))

        tracker = LaneControlTracker()
        step = tracker.step(
            paused=False, prev_paused=False, x_raw=0.1, validity_logit=None,
            has_validity_head=False, validity_threshold=0.5, loss_patience=5,
            base_pwm=60, kp=4.5, kd=1.2, ema_alpha=0.45, deadband=0.04,
            turn_boost=75, min_inner_pwm=0, mode='pwm',
            corner_slowdown=0.28, min_corner_scale=0.60, min_outer_pwm=60,
        )
        self.assertEqual((step.calc_sol, step.calc_sag), (0, 97))

    def test_auto_config_http_endpoint_stopped_and_running(self):
        token = 'b' * 32
        ctrl = Control(FakeSerial(), token, ckpt_dir=self.ckpt_dir)
        srv = serve(ctrl, '127.0.0.1', 0)
        port = srv.server_address[1]
        base = f'http://127.0.0.1:{port}'
        try:
            with urlopen(f'{base}/') as resp:
                html = resp.read().decode('utf-8')
            for marker in (
                'base_pwm', 'turn_boost', 'turn_pwm_cap', 'kp', 'kd', 'ema_alpha', 'deadband',
                'corner_slowdown', 'min_corner_scale', 'min_outer_pwm', 'min_inner_pwm',
                'start_boost_pwm', 'start_boost_ms', 'relaunch_boost', 'Eski Boost (75 / 1000ms)',
                'cfg-ckpt', 'Anlık PWM:', 'Otonom sürüşü başlat', 'Durdur (STOP)',
            ):
                self.assertIn(marker, html)

            def post(path, body, tok=token):
                req = Request(
                    f'{base}{path}',
                    data=json.dumps(body).encode('utf-8'),
                    headers={'X-RC-Token': tok, 'Content-Type': 'application/json'},
                    method='POST',
                )
                with urlopen(req) as resp:
                    return resp.status, json.loads(resp.read().decode('utf-8'))

            # While stopped
            code, data = post('/auto-config', {'base_pwm': 72, 'ema_alpha': 0.55, 'min_inner_pwm': -120})
            self.assertEqual(code, 200)
            self.assertEqual(data['auto_config']['base_pwm'], 72)
            self.assertEqual(data['auto_config']['ema_alpha'], 0.55)
            self.assertEqual(data['auto_config']['min_inner_pwm'], -120)

            # While running
            ctrl.running = True
            code, data = post('/auto-config', {'turn_boost': 80, 'ckpt': 'checkpoints/lane_exp6_manual_224x128_best.pt'})
            self.assertEqual(code, 200)
            self.assertEqual(data['auto_config']['turn_boost'], 80)
            self.assertTrue(data['ckpt_loading'])

            with self.assertRaises(HTTPError) as bad_ctx:
                post('/auto-config', {'base_pwm': 999})
            self.assertEqual(bad_ctx.exception.code, 409)
        finally:
            ctrl.ready = False
            srv.shutdown()
            srv.server_close()

    def test_crosswalk_obs_config_endpoint(self):
        class FakeCrosswalkObserver:
            def __init__(self):
                self.enabled = True
                self.display_thresh = 0.20

            def set_enabled(self, v):
                self.enabled = bool(v)
                return self.enabled

            def set_display_thresh(self, v):
                self.display_thresh = round(float(v), 3)
                return self.display_thresh

            def get_snapshot(self, frame_id, now_mono):
                return {
                    'enabled': self.enabled,
                    'status': 'no_detection' if self.enabled else 'disabled',
                    'display_thresh': self.display_thresh,
                    'stale': not self.enabled,
                    'detections': [],
                }

        fake_cw = FakeCrosswalkObserver()
        ctrl = Control(FakeSerial(), 'secret', crosswalk_observer=fake_cw)
        srv = serve(ctrl, '127.0.0.1', 0)
        port = srv.server_address[1]
        try:
            def post(path, body):
                req = Request(
                    f'http://127.0.0.1:{port}{path}',
                    data=json.dumps(body).encode('utf-8'),
                    headers={'X-RC-Token': 'secret', 'Content-Type': 'application/json'},
                    method='POST',
                )
                with urlopen(req) as resp:
                    return resp.status, json.loads(resp.read().decode('utf-8'))

            code, data = post('/crosswalk-obs-config', {'enabled': False, 'display_thresh': 0.35})
            self.assertEqual(code, 200)
            self.assertFalse(data['crosswalk_obs']['enabled'])
            self.assertAlmostEqual(data['crosswalk_obs']['display_thresh'], 0.35)

            code, data = post('/crosswalk-obs-config', {'enabled': True, 'display_thresh': 0.20})
            self.assertEqual(code, 200)
            self.assertTrue(data['crosswalk_obs']['enabled'])
            self.assertAlmostEqual(data['crosswalk_obs']['display_thresh'], 0.20)

            with self.assertRaises(HTTPError) as bad_ctx:
                post('/crosswalk-obs-config', {'display_thresh': 1.5})
            self.assertEqual(bad_ctx.exception.code, 409)
        finally:
            ctrl.ready = False
            srv.shutdown()
            srv.server_close()


if __name__ == '__main__': unittest.main()
