from datetime import datetime, timezone
import hmac
import json
import math
import secrets
import re
from pathlib import Path
from dataset import Dataset
import threading
from collections import OrderedDict
from live_dataset import LiveDataset
from stop_dataset import StopDatasetStore, STOP_DATASET_ROOT
from crosswalk_dataset import CrosswalkDatasetStore, CROSSWALK_DATASET_ROOT
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit, parse_qs


DEFAULT_AUTO_CONFIG = {
    'base_pwm': 62,
    'turn_boost': 85,
    'turn_pwm_cap': 210,
    'kp': 8.5,
    'kd': 1.2,
    'ema_alpha': 0.4,
    'deadband': 0.09,
    'corner_slowdown': 0.0,
    'min_corner_scale': 0.6,
    'min_outer_pwm': 106,
    'min_inner_pwm': -80,
    'start_boost_pwm': 105,
    'start_boost_ms': 250,
    'relaunch_boost': True,
    'ckpt': 'checkpoints/lane_kitkatv3_224x128_best.pt',
}

LEGACY_BOOST_CONFIG = {
    'start_boost_pwm': 75,
    'start_boost_ms': 1000,
    'relaunch_boost': False,
}

AUTO_CONFIG_RULES = {
    'base_pwm': (int, 0, 255),
    'turn_boost': (int, 0, 255),
    'turn_pwm_cap': (int, 1, 255),
    'kp': (float, 0.0, 20.0),
    'kd': (float, 0.0, 20.0),
    'ema_alpha': (float, 0.01, 1.0),
    'deadband': (float, 0.0, 0.5),
    'corner_slowdown': (float, 0.0, 1.0),
    'min_corner_scale': (float, 0.1, 1.0),
    'min_outer_pwm': (int, 0, 255),
    'min_inner_pwm': (int, -120, 255),
    'start_boost_pwm': (int, 0, 255),
    'start_boost_ms': (int, 0, 2000),
    'relaunch_boost': (bool,),
}


class Control:
    def __init__(self, serial_port, token, auto_config=None, ckpt_dir=None, stop_root=None, stop_observer=None, stop_action=None, crosswalk_root=None, crosswalk_observer=None, crosswalk_action=None):
        self.serial = serial_port
        self.token = token
        self.stop_observer = stop_observer
        self.stop_action = stop_action
        self.crosswalk_observer = crosswalk_observer
        self.crosswalk_action = crosswalk_action
        self.lock = threading.RLock()
        self.running = False
        self.start_requested = False
        self.last_heartbeat = 0.0
        self.reason = 'BASLANGIC_BEKLEME'
        self.ready = True
        self.mode = "auto"
        self.move = "X"
        self.move_at = 0.0
        self.move_seq = -1
        self.epoch = 0
        self.frame = None
        self.details = {}
        self.dataset = None
        self.live = None
        self.live_frames = OrderedDict()
        self.live_next_frame = 0
        self.live_generation = 0
        self.live_settle_until = 0.0
        self.live_busy = False
        self.live_command = "X"
        self.live_last_seq = -1
        self.live_settle_ms = 300
        self.dataset_root = Path("/home/apeacefulduck/ML-2026/data/web_datasets")
        self.stop_store = StopDatasetStore(root=Path(stop_root) if stop_root is not None else STOP_DATASET_ROOT)
        self.stop_session_id = None
        self.stop_auto_enabled = False
        self.stop_auto_interval = 1.0
        self.stop_auto_last_at = 0.0
        self.stop_error = None
        self.stop_latest_raw = None
        self.stop_frozen_frames = OrderedDict()
        self.stop_next_freeze_id = 0
        self.manual_base_pwm = 100
        self.manual_turn_pwm = 150
        self.stop_neg_active = False
        self.stop_neg_session_id = None
        self.stop_neg_target = 400
        self.stop_neg_saved = 0
        self.stop_neg_interval = 1.0
        self.stop_neg_last_at = 0.0
        self.stop_neg_started_at = 0.0
        self.stop_neg_message = ""
        self.stop_neg_error = None
        self.crosswalk_store = CrosswalkDatasetStore(root=Path(crosswalk_root) if crosswalk_root is not None else CROSSWALK_DATASET_ROOT)
        self.cw_session_id = None
        self.cw_auto_enabled = False
        self.cw_auto_interval = 1.0
        self.cw_auto_last_at = 0.0
        self.cw_error = None
        self.cw_latest_raw = None
        self.cw_frozen_frames = OrderedDict()
        self.cw_next_freeze_id = 0
        self.cw_manual_armed = False
        self.cw_neg_active = False
        self.cw_neg_session_id = None
        self.cw_neg_target = 400
        self.cw_neg_saved = 0
        self.cw_neg_interval = 1.0
        self.cw_neg_last_at = 0.0
        self.cw_neg_started_at = 0.0
        self.cw_neg_message = ""
        self.cw_neg_error = None
        self.ckpt_dir = Path(ckpt_dir) if ckpt_dir is not None else Path("/home/apeacefulduck/ML-2026/checkpoints")
        self.auto_config = dict(DEFAULT_AUTO_CONFIG)
        if auto_config:
            self._apply_auto_config_dict(auto_config, validate_ckpt=False)
        self.pending_ckpt = None
        self.ckpt_loading = False
        self.ckpt_error = None

    def _validate_ckpt(self, value, validate_exists=True):
        if not isinstance(value, str) or not value.strip():
            raise ValueError('ckpt')
        rel = Path(value.strip())
        if rel.is_absolute() or '..' in rel.parts or rel.suffix != '.pt':
            raise ValueError('ckpt')
        if len(rel.parts) == 1:
            rel = Path('checkpoints') / rel
        if len(rel.parts) != 2 or rel.parts[0] != 'checkpoints':
            raise ValueError('ckpt')
        if validate_exists:
            candidate = self.ckpt_dir / rel.name
            if not candidate.is_file():
                raise ValueError('ckpt')
        return f'checkpoints/{rel.name}'

    def _apply_auto_config_dict(self, payload, validate_ckpt=True):
        if not isinstance(payload, dict):
            raise ValueError('auto_config')
        updates = {}
        for key, rule in AUTO_CONFIG_RULES.items():
            if key not in payload:
                continue
            val = payload[key]
            kind = rule[0]
            if kind is bool:
                if not isinstance(val, bool):
                    raise ValueError(key)
                updates[key] = val
                continue
            _, lo, hi = rule
            if isinstance(val, bool):
                raise ValueError(key)
            if kind is int:
                if not isinstance(val, int) or not (lo <= val <= hi):
                    raise ValueError(key)
                updates[key] = val
            else:
                if not isinstance(val, (int, float)):
                    raise ValueError(key)
                fval = float(val)
                if not math.isfinite(fval) or not (lo <= fval <= hi):
                    raise ValueError(key)
                updates[key] = round(fval, 4)
        ckpt_changed = None
        if 'ckpt' in payload:
            norm_ckpt = self._validate_ckpt(payload['ckpt'], validate_exists=validate_ckpt)
            if norm_ckpt != self.auto_config.get('ckpt'):
                ckpt_changed = norm_ckpt
            updates['ckpt'] = norm_ckpt
        self.auto_config.update(updates)
        return ckpt_changed

    def available_checkpoints(self):
        items = []
        if self.ckpt_dir.is_dir():
            for p in sorted(self.ckpt_dir.glob('lane_*.pt')):
                items.append(f'checkpoints/{p.name}')
        with self.lock:
            cur = self.auto_config.get('ckpt')
        if cur and cur not in items:
            items.insert(0, cur)
        return items

    def get_auto_config(self):
        with self.lock:
            return dict(self.auto_config)

    def set_auto_config(self, payload):
        with self.lock:
            if not self.ready:
                raise ValueError('not ready')
            ckpt_changed = self._apply_auto_config_dict(payload, validate_ckpt=True)
            if ckpt_changed is not None:
                self.pending_ckpt = ckpt_changed
                self.ckpt_loading = True
                self.ckpt_error = None
            return dict(self.auto_config)

    def consume_pending_ckpt(self):
        with self.lock:
            ckpt = self.pending_ckpt
            self.pending_ckpt = None
            return ckpt

    def finish_ckpt_load(self, ckpt_path, error=None):
        with self.lock:
            self.ckpt_loading = False
            self.ckpt_error = error
            if error is None and ckpt_path:
                self.auto_config['ckpt'] = ckpt_path

    def set_stop_obs_config(self, payload):
        if self.stop_observer is None:
            raise ValueError('STOP gözlem modülü yüklü değil')
        if not isinstance(payload, dict):
            raise ValueError('payload')
        if 'enabled' in payload:
            if not isinstance(payload['enabled'], bool):
                raise ValueError('enabled boolean olmalıdır')
            self.stop_observer.set_enabled(payload['enabled'])
        if 'display_thresh' in payload:
            val = payload['display_thresh']
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ValueError('display_thresh sayı olmalıdır')
            fval = float(val)
            if not math.isfinite(fval) or not (0.05 <= fval <= 0.99):
                raise ValueError('display_thresh 0.05 ile 0.99 arasında olmalıdır')
            self.stop_observer.set_display_thresh(fval)
        if self.stop_action is not None:
            action_kwargs = {}
            if 'action_enabled' in payload:
                if not isinstance(payload['action_enabled'], bool):
                    raise ValueError('action_enabled boolean olmalıdır')
                action_kwargs['enabled'] = payload['action_enabled']
            if 'hold_sec' in payload:
                hv = payload['hold_sec']
                if isinstance(hv, bool) or not isinstance(hv, (int, float)) or not math.isfinite(float(hv)) or not (0.0 <= float(hv) <= 30.0):
                    raise ValueError('hold_sec 0 ile 30 arasında olmalıdır')
                action_kwargs['hold_sec'] = float(hv)
            if 'confirm_frames' in payload:
                cv = payload['confirm_frames']
                if isinstance(cv, bool) or not isinstance(cv, int) or not (1 <= cv <= 60):
                    raise ValueError('confirm_frames 1 ile 60 arasında tam sayı olmalıdır')
                action_kwargs['confirm_frames'] = cv
            if 'cooldown_sec' in payload:
                cdv = payload['cooldown_sec']
                if isinstance(cdv, bool) or not isinstance(cdv, (int, float)) or not math.isfinite(float(cdv)) or not (0.0 <= float(cdv) <= 30.0):
                    raise ValueError('cooldown_sec 0 ile 30 arasında olmalıdır')
                action_kwargs['cooldown_sec'] = float(cdv)
            if 'delay_sec' in payload:
                dv = payload['delay_sec']
                if isinstance(dv, bool) or not isinstance(dv, (int, float)) or not math.isfinite(float(dv)) or not (0.0 <= float(dv) <= 10.0):
                    raise ValueError('delay_sec 0 ile 10 arasında olmalıdır')
                action_kwargs['delay_sec'] = float(dv)
            if 'min_score' in payload:
                msv = payload['min_score']
                if isinstance(msv, bool) or not isinstance(msv, (int, float)) or not math.isfinite(float(msv)) or not (0.0 <= float(msv) <= 1.0):
                    raise ValueError('min_score 0 ile 1 arasında olmalıdır')
                action_kwargs['min_score'] = float(msv)
            if action_kwargs:
                self.stop_action.configure(**action_kwargs)
        snap = self.stop_observer.get_snapshot(0, time.monotonic())
        if self.stop_action is not None:
            snap['action_config'] = self.stop_action.get_config()
            if self.stop_action.enabled:
                delay_txt = f"{self.stop_action.delay_sec:.1f} sn gecikmeli X" if self.stop_action.delay_sec > 0.0 else "görür görmez X"
                snap['mode_note'] = f"STOP'ta otomatik durma AKTİF ({delay_txt}, min_skor={self.stop_action.min_score:.2f})"
            else:
                snap['mode_note'] = "STOP gözlem modunda, sürüşe müdahale yok"
        return snap

    def set_crosswalk_obs_config(self, payload):
        if self.crosswalk_observer is None:
            raise ValueError('Yaya geçidi gözlem modülü yüklü değil')
        if not isinstance(payload, dict):
            raise ValueError('payload')
        if 'enabled' in payload:
            if not isinstance(payload['enabled'], bool):
                raise ValueError('enabled boolean olmalıdır')
            self.crosswalk_observer.set_enabled(payload['enabled'])
        if 'display_thresh' in payload:
            val = payload['display_thresh']
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ValueError('display_thresh sayı olmalıdır')
            fval = float(val)
            if not math.isfinite(fval) or not (0.05 <= fval <= 0.99):
                raise ValueError('display_thresh 0.05 ile 0.99 arasında olmalıdır')
            self.crosswalk_observer.set_display_thresh(fval)
        if self.crosswalk_action is not None:
            action_kwargs = {}
            if 'action_enabled' in payload:
                if not isinstance(payload['action_enabled'], bool):
                    raise ValueError('action_enabled boolean olmalıdır')
                action_kwargs['enabled'] = payload['action_enabled']
            if 'hold_sec' in payload:
                hv = payload['hold_sec']
                if isinstance(hv, bool) or not isinstance(hv, (int, float)) or not math.isfinite(float(hv)) or not (0.0 <= float(hv) <= 30.0):
                    raise ValueError('hold_sec 0 ile 30 arasında olmalıdır')
                action_kwargs['hold_sec'] = float(hv)
            if 'confirm_frames' in payload:
                cv = payload['confirm_frames']
                if isinstance(cv, bool) or not isinstance(cv, int) or not (1 <= cv <= 60):
                    raise ValueError('confirm_frames 1 ile 60 arasında tam sayı olmalıdır')
                action_kwargs['confirm_frames'] = cv
            if 'cooldown_sec' in payload:
                cdv = payload['cooldown_sec']
                if isinstance(cdv, bool) or not isinstance(cdv, (int, float)) or not math.isfinite(float(cdv)) or not (0.0 <= float(cdv) <= 30.0):
                    raise ValueError('cooldown_sec 0 ile 30 arasında olmalıdır')
                action_kwargs['cooldown_sec'] = float(cdv)
            if 'delay_sec' in payload:
                dv = payload['delay_sec']
                if isinstance(dv, bool) or not isinstance(dv, (int, float)) or not math.isfinite(float(dv)) or not (0.0 <= float(dv) <= 10.0):
                    raise ValueError('delay_sec 0 ile 10 arasında olmalıdır')
                action_kwargs['delay_sec'] = float(dv)
            if 'min_score' in payload:
                msv = payload['min_score']
                if isinstance(msv, bool) or not isinstance(msv, (int, float)) or not math.isfinite(float(msv)) or not (0.0 <= float(msv) <= 1.0):
                    raise ValueError('min_score 0 ile 1 arasında olmalıdır')
                action_kwargs['min_score'] = float(msv)
            if action_kwargs:
                self.crosswalk_action.configure(**action_kwargs)
        snap = self.crosswalk_observer.get_snapshot(0, time.monotonic())
        if self.crosswalk_action is not None:
            snap['action_config'] = self.crosswalk_action.get_config()
            snap['mode_note'] = (
                f"Yaya geçidinde otomatik durma AKTİF (gecikme={self.crosswalk_action.delay_sec:.1f}s)"
                if self.crosswalk_action.enabled
                else "Yalnızca gözlem (sürüşe müdahale yok)"
            )
        return snap

    def stop(self, reason):
        with self.lock:
            was_neg = self.stop_neg_active
            was_cw_neg = self.cw_neg_active
            self.running = False
            self.stop_neg_active = False
            self.cw_neg_active = False
            if was_neg:
                self.mode = 'stop'
                if reason not in ('HEDEF_TAMAMLANDI', 'KAYIT_HATASI'):
                    self.stop_neg_message = f'Otonom kayıt durduruldu ({reason})'
            if was_cw_neg:
                self.mode = 'crosswalk'
                self.cw_manual_armed = True
                if reason not in ('HEDEF_TAMAMLANDI', 'KAYIT_HATASI'):
                    self.cw_neg_message = f'Otonom kayıt durduruldu ({reason})'
            self.live_generation += 1
            self.live_busy = False
            self.live_command = "X"
            self.live_frames.clear()
            self.live_settle_until = time.monotonic() + self.live_settle_ms / 1000
            self.epoch += 1
            self.move = "X"
            self.start_requested = False
            self.reason = reason
            if self.serial is not None:
                self.serial.write(b'X\n')

    def start(self):
        with self.lock:
            if not self.ready or self.mode != "auto":
                return False
            self.start_requested = True
            self.last_heartbeat = time.monotonic()
            return True

    def sync(self, state):
        with self.lock:
            if self.start_requested:
                self.start_requested = False
                if state.can_start:
                    state.paused = False
                    state.stop_reason = 'YOK'
                    self.running = True
            if not self.running:
                state.paused = True
                state.stop_reason = self.reason

    def send(self, command):
        with self.lock:
            if self.serial is not None:
                actual = (command if self.running and self.mode == "auto" else self.manual_command())
                self.serial.write((actual + "\n").encode("ascii"))
                return actual

    def manual_command(self):
        if self.mode == "live":
            return self.live_command if self.live_busy else "X"
        if self.mode not in ("dataset", "stop", "crosswalk") or time.monotonic() - self.move_at > .35:
            return "X"
        if self.mode == "crosswalk" and not self.cw_manual_armed:
            return "X"
        if self.mode in ("stop", "crosswalk"):
            base = self.manual_base_pwm
            turn = self.manual_turn_pwm
            return {"W": f"M,{base},{base}", "S": f"M,{-base},{-base}", "A": f"M,0,{turn}", "D": f"M,{turn},0"}.get(self.move, "X")
        pwm = 65
        return {"W":f"M,{pwm},{pwm}","S":f"M,{-pwm},{-pwm}","A":f"M,10,{pwm}","D":f"M,{pwm},10"}.get(self.move, "X")

    def set_manual_pwm(self, base_pwm, turn_pwm):
        if isinstance(base_pwm, bool) or not isinstance(base_pwm, int) or not (0 <= base_pwm <= 255):
            raise ValueError("base_pwm 0-255 arası tam sayı olmalıdır")
        if isinstance(turn_pwm, bool) or not isinstance(turn_pwm, int) or not (0 <= turn_pwm <= 255):
            raise ValueError("turn_pwm 0-255 arası tam sayı olmalıdır")
        with self.lock:
            self.manual_base_pwm = base_pwm
            self.manual_turn_pwm = turn_pwm
            return {"base_pwm": self.manual_base_pwm, "turn_pwm": self.manual_turn_pwm}

    def set_mode(self, mode):
        if mode not in ("auto", "dataset", "live", "stop", "crosswalk"):
            raise ValueError("mode")
        with self.lock:
            self.stop("MOD_DEGISTI")
            self.stop_auto_enabled = False
            self.cw_auto_enabled = False
            self.cw_manual_armed = (mode == "crosswalk")
            if mode != "stop":
                self.stop_latest_raw = None
                self.stop_frozen_frames.clear()
            if mode != "crosswalk":
                self.cw_latest_raw = None
                self.cw_frozen_frames.clear()
            if self.dataset and self.dataset.active:
                self.dataset.finish()
            if self.live and self.live.active:
                self.live.finish()
            self.mode = mode

    def set_move(self, move, seq=None, epoch=None):
        with self.lock:
            if self.mode not in ("dataset", "stop", "crosswalk") or move not in ("W", "A", "S", "D", "X"):
                raise ValueError("move")
            if self.mode == "crosswalk" and move != "X" and not self.cw_manual_armed:
                raise ValueError("Manuel sürüş başlatılmadı")
            if seq is not None:
                if epoch != self.epoch: return
                if not isinstance(seq, int) or seq <= self.move_seq: return
                self.move_seq = seq
            self.move = move
            self.move_at = time.monotonic()
            if move == "X" and self.serial is not None:
                self.serial.write(b"X\n")

    def record_start(self, name):
        with self.lock:
            if self.mode != "dataset" or (self.dataset and self.dataset.active):
                raise ValueError("record")
            self.dataset = Dataset(self.dataset_root, name)

    def record_stop(self):
        with self.lock:
            self.stop("KAYIT_BITTI")
            if self.dataset and self.dataset.active:
                self.dataset.finish()

    def live_start(self, name):
        with self.lock:
            if self.mode != 'live' or (self.live and self.live.active): raise ValueError('session')
            self.stop('OTURUM_BASLADI')
            self.live = LiveDataset(self.dataset_root, name)

    def live_finish(self):
        with self.lock:
            self.stop('OTURUM_BITTI')
            if not self.live or not self.live.active: raise ValueError('session')
            self.live.finish()

    def jog(self, direction, duration, pwm, turn_pwm, settle_ms, seq, epoch):
        values = (duration, pwm, turn_pwm, settle_ms, seq, epoch)
        if any(not isinstance(v, int) or isinstance(v, bool) for v in values): raise ValueError('parameters')
        if direction not in ('forward','back','left','right','test_left_zero','test_left_reverse') or not 20 <= duration <= 1000 or not 0 <= pwm <= 255 or not 0 <= turn_pwm <= 255 or not 0 <= settle_ms <= 5000: raise ValueError('parameters')
        with self.lock:
            if not self.ready or self.mode != 'live' or self.live_busy or epoch != self.epoch or seq <= self.live_last_seq or time.monotonic()-self.last_heartbeat > 2 or self.serial is None: raise ValueError('busy')
            self.live_last_seq = seq
            self.live_settle_ms = settle_ms
            self.live_busy = True
            self.live_generation += 1
            generation = self.live_generation
            self.live_frames.clear()
            commands = {'forward':(pwm,pwm), 'back':(-pwm,-pwm), 'left':(0,turn_pwm), 'right':(turn_pwm,0)}
            if direction in ('test_left_zero', 'test_left_reverse'):
                duration = 1000
                left = -20 if direction == 'test_left_reverse' else 0
                right = 150
            else:
                left, right = commands[direction]
            self.live_command = f'M,{left},{right}'
            try: self.serial.write((self.live_command + '\n').encode('ascii'))
            except Exception:
                self.live_busy = False; raise
            threading.Thread(target=self._jog_timer, args=(generation, duration), daemon=True).start()

    def _jog_timer(self, generation, duration):
        time.sleep(duration / 1000)
        with self.lock:
            if generation != self.live_generation: return
            try:
                if self.serial is not None: self.serial.write(b'X\n')
            except Exception:
                self.ready = False
                self.reason = 'SERI_DURDURMA_HATASI'
            finally:
                self.live_busy = False
                self.live_command = "X"
                self.live_generation += 1
                self.live_frames.clear()
                self.live_settle_until = time.monotonic() + self.live_settle_ms / 1000

    def live_label(self, frame_id, status, x=None, y=None):
        with self.lock:
            if self.mode != 'live' or not self.live or not self.live.active or self.live_busy or time.monotonic() < self.live_settle_until: raise ValueError('not ready')
            item = self.live_frames.get(frame_id)
            if item is None or item[3] != self.live_generation: raise ValueError('stale frame')
            jpg, width, height, _ = item
            return self.live.add(jpg, width, height, status, x, y)

    def live_undo(self):
        with self.lock:
            if self.mode != 'live' or not self.live or not self.live.active or self.live_busy: raise ValueError('session')
            return self.live.undo()

    def _encode_raw_jpeg(self, frame_bgr):
        import cv2
        h, w = frame_bgr.shape[:2]
        ok, raw_jpg = cv2.imencode('.jpg', frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok:
            raise RuntimeError('Görüntü JPEG olarak kodlanamadı')
        return raw_jpg.tobytes(), w, h

    def stop_create_session(self, name, is_test=False):
        session = self.stop_store.create_session(name, is_test=bool(is_test))
        with self.lock:
            self.stop_session_id = session['session_id']
            self.stop_auto_enabled = False
            self.stop_error = None
        return session

    def stop_bulk_status(self, session_id, frame_ids, status, clear_boxes=False):
        try:
            res = self.stop_store.bulk_update_status(
                session_id, frame_ids, status=status, clear_boxes=bool(clear_boxes)
            )
            with self.lock:
                self.stop_error = None
            return res
        except Exception as exc:
            with self.lock:
                self.stop_error = str(exc)
            raise

    def stop_neg_start(self, name, data_type='negative', target_count=400, interval_s=1.0, is_test=False):
        if data_type != 'negative':
            raise ValueError('Yalnızca "negative" (STOP tabelası yok) veri türü desteklenmektedir')
        if isinstance(target_count, bool) or not isinstance(target_count, int) or not (1 <= target_count <= 5000):
            raise ValueError('Hedef kare sayısı 1 ile 5000 arasında tam sayı olmalıdır')
        if isinstance(interval_s, bool) or not isinstance(interval_s, (int, float)):
            raise ValueError('Kayıt aralığı geçersiz')
        interval = float(interval_s)
        if not math.isfinite(interval) or not (0.2 <= interval <= 60.0):
            raise ValueError('Kayıt aralığı 0.2 ile 60.0 saniye arasında olmalıdır')
        with self.lock:
            if not self.ready:
                raise ValueError('Sistem hazır değil')
            if self.stop_neg_active:
                raise ValueError('Otonom negatif toplama zaten çalışıyor')
        session = self.stop_store.create_session(name, is_test=bool(is_test))
        with self.lock:
            if self.dataset and self.dataset.active:
                self.dataset.finish()
            if self.live and self.live.active:
                self.live.finish()
            self.stop_auto_enabled = False
            self.stop_frozen_frames.clear()
            self.stop_session_id = session['session_id']
            self.mode = 'auto'
            self.stop_neg_active = True
            self.stop_neg_session_id = session['session_id']
            self.stop_neg_target = target_count
            self.stop_neg_saved = 0
            self.stop_neg_interval = round(interval, 2)
            self.stop_neg_last_at = 0.0
            self.stop_neg_started_at = time.monotonic()
            self.stop_neg_message = 'Otonom sürüş ve negatif kayıt çalışıyor'
            self.stop_neg_error = None
            self.stop_error = None
            self.start_requested = True
            self.last_heartbeat = time.monotonic()
        return session

    def stop_neg_stop(self):
        self.stop('KULLANICI_STOP')
        return self.stop_heartbeat_info()

    def stop_list_sessions(self):
        return self.stop_store.list_sessions()

    def stop_get_session(self, session_id, select=False):
        data = self.stop_store.get_session(session_id)
        if select:
            with self.lock:
                if self.stop_session_id != session_id:
                    self.stop_auto_enabled = False
                self.stop_session_id = session_id
                self.stop_error = None
        return data

    def stop_capture_now(self):
        with self.lock:
            if self.mode != 'stop':
                raise ValueError('Önce STOP Veri Toplama moduna geçin')
            if not self.stop_session_id:
                raise ValueError('Önce bir STOP oturumu oluşturun veya seçin')
            if self.stop_latest_raw is None:
                raise ValueError('Kamera karesi henüz hazır değil')
            frame_copy = self.stop_latest_raw[0].copy()
            session_id = self.stop_session_id
        jpg_bytes, w, h = self._encode_raw_jpeg(frame_copy)
        try:
            row = self.stop_store.add_frame(session_id, jpg_bytes, w, h, status='unlabeled')
            with self.lock:
                self.stop_error = None
            return row
        except Exception as exc:
            with self.lock:
                self.stop_error = str(exc)
            raise

    def stop_set_auto_capture(self, enabled, interval_s=1.0):
        if isinstance(enabled, bool) is False:
            raise ValueError('enabled')
        if isinstance(interval_s, bool) or not isinstance(interval_s, (int, float)):
            raise ValueError('interval_s')
        interval = float(interval_s)
        if not math.isfinite(interval) or not (0.2 <= interval <= 60.0):
            raise ValueError('Kayıt aralığı 0.2 ile 60.0 saniye arasında olmalıdır')
        with self.lock:
            if enabled and self.mode != 'stop':
                raise ValueError('Önce STOP Veri Toplama moduna geçin')
            if enabled and not self.stop_session_id:
                raise ValueError('Önce bir STOP oturumu oluşturun veya seçin')
            self.stop_auto_interval = round(interval, 2)
            self.stop_auto_enabled = bool(enabled)
            self.stop_auto_last_at = 0.0
            self.stop_error = None
            return {'enabled': self.stop_auto_enabled, 'interval_s': self.stop_auto_interval}

    def stop_freeze_frame(self):
        with self.lock:
            if self.mode != 'stop':
                raise ValueError('Önce STOP Veri Toplama moduna geçin')
            if not self.stop_session_id:
                raise ValueError('Önce bir STOP oturumu oluşturun veya seçin')
            if self.stop_latest_raw is None:
                raise ValueError('Kamera karesi henüz hazır değil')
            frame_copy = self.stop_latest_raw[0].copy()
        jpg_bytes, w, h = self._encode_raw_jpeg(frame_copy)
        captured_at = datetime.now(timezone.utc).isoformat()
        with self.lock:
            self.stop_next_freeze_id += 1
            fid = self.stop_next_freeze_id
            self.stop_frozen_frames[fid] = (jpg_bytes, w, h, captured_at)
            while len(self.stop_frozen_frames) > 4:
                self.stop_frozen_frames.popitem(last=False)
        return fid, jpg_bytes, w, h

    def stop_freeze_save(self, freeze_id, status, boxes=None):
        if isinstance(freeze_id, bool) or not isinstance(freeze_id, int):
            raise ValueError('freeze_id')
        with self.lock:
            if not self.stop_session_id:
                raise ValueError('Aktif STOP oturumu yok')
            item = self.stop_frozen_frames.pop(freeze_id, None)
            if item is None:
                raise ValueError('Dondurulan kare bulunamadı veya süresi doldu')
            session_id = self.stop_session_id
        jpg_bytes, w, h, captured_at = item
        try:
            row = self.stop_store.add_frame(
                session_id, jpg_bytes, w, h, status=status, boxes=boxes, captured_at=captured_at
            )
            with self.lock:
                self.stop_error = None
            return row
        except Exception as exc:
            with self.lock:
                self.stop_error = str(exc)
            raise

    def stop_freeze_discard(self, freeze_id):
        if isinstance(freeze_id, bool) or not isinstance(freeze_id, int):
            return
        with self.lock:
            self.stop_frozen_frames.pop(freeze_id, None)

    def stop_annotate(self, session_id, frame_id, status, boxes=None, clear_boxes=False):
        try:
            row = self.stop_store.update_annotation(
                session_id, frame_id, status=status, boxes=boxes, clear_boxes=bool(clear_boxes)
            )
            with self.lock:
                self.stop_error = None
            return row
        except Exception as exc:
            with self.lock:
                self.stop_error = str(exc)
            raise

    def stop_heartbeat_info(self):
        with self.lock:
            sid = self.stop_session_id
            auto_en = self.stop_auto_enabled
            auto_int = self.stop_auto_interval
            err = self.stop_error
            has_frame = self.stop_latest_raw is not None
            neg_active = self.stop_neg_active
            neg_sid = self.stop_neg_session_id
            neg_target = self.stop_neg_target
            neg_saved = self.stop_neg_saved
            neg_interval = self.stop_neg_interval
            neg_started = self.stop_neg_started_at
            neg_msg = self.stop_neg_message
            neg_err = self.stop_neg_error
        counts = {'total': 0, 'stop': 0, 'negative': 0, 'skip': 0, 'unlabeled': 0}
        if sid:
            try:
                counts = self.stop_store.get_session(sid)['counts']
            except Exception:
                pass
        elapsed = round(max(0.0, time.monotonic() - neg_started), 1) if (neg_active and neg_started > 0) else 0.0
        return {
            'stop_session_id': sid,
            'stop_auto_enabled': auto_en,
            'stop_auto_interval': auto_int,
            'stop_error': err,
            'stop_has_frame': has_frame,
            'stop_counts': counts,
            'stop_base_pwm': self.manual_base_pwm,
            'stop_turn_pwm': self.manual_turn_pwm,
            'stop_neg_active': neg_active,
            'stop_neg_session_id': neg_sid,
            'stop_neg_target': neg_target,
            'stop_neg_saved': neg_saved,
            'stop_neg_interval': neg_interval,
            'stop_neg_elapsed_s': elapsed,
            'stop_neg_message': neg_msg,
            'stop_neg_error': neg_err,
        }

    def cw_set_manual_armed(self, armed):
        if not isinstance(armed, bool):
            raise ValueError('armed boolean olmalıdır')
        with self.lock:
            if armed:
                if not self.ready:
                    raise ValueError('Sistem hazır değil')
                if self.mode != 'crosswalk':
                    raise ValueError('Önce Yaya Geçidi Veri Toplama moduna geçin')
                self.cw_manual_armed = True
                self.last_heartbeat = time.monotonic()
                self.cw_error = None
            else:
                self.cw_manual_armed = False
                self.move = 'X'
                self.move_at = time.monotonic()
                if self.serial is not None:
                    self.serial.write(b'X\n')
            return {'cw_manual_armed': self.cw_manual_armed}

    def cw_create_session(self, name, split='train'):
        session = self.crosswalk_store.create_session(name, split=split)
        with self.lock:
            self.cw_session_id = session['session_id']
            self.cw_auto_enabled = False
            self.cw_error = None
        return session

    def cw_list_sessions(self):
        return self.crosswalk_store.list_sessions()

    def cw_get_session(self, session_id, select=False):
        data = self.crosswalk_store.get_session(session_id)
        if select:
            with self.lock:
                if self.cw_session_id != session_id:
                    self.cw_auto_enabled = False
                self.cw_session_id = session_id
                self.cw_error = None
        return data

    def cw_capture_now(self):
        with self.lock:
            if self.mode != 'crosswalk':
                raise ValueError('Önce Yaya Geçidi Veri Toplama moduna geçin')
            if not self.cw_session_id:
                raise ValueError('Önce bir yaya geçidi oturumu oluşturun veya seçin')
            if self.cw_latest_raw is None:
                raise ValueError('Kamera karesi henüz hazır değil')
            frame_copy = self.cw_latest_raw[0].copy()
            session_id = self.cw_session_id
        jpg_bytes, w, h = self._encode_raw_jpeg(frame_copy)
        try:
            row = self.crosswalk_store.add_frame(session_id, jpg_bytes, w, h, status='unlabeled')
            with self.lock:
                self.cw_error = None
            return row
        except Exception as exc:
            with self.lock:
                self.cw_error = str(exc)
            raise

    def cw_set_auto_capture(self, enabled, interval_s=1.0):
        if isinstance(enabled, bool) is False:
            raise ValueError('enabled')
        if isinstance(interval_s, bool) or not isinstance(interval_s, (int, float)):
            raise ValueError('interval_s')
        interval = float(interval_s)
        if not math.isfinite(interval) or not (0.2 <= interval <= 60.0):
            raise ValueError('Kayıt aralığı 0.2 ile 60.0 saniye arasında olmalıdır')
        with self.lock:
            if enabled and self.mode != 'crosswalk':
                raise ValueError('Önce Yaya Geçidi Veri Toplama moduna geçin')
            if enabled and not self.cw_session_id:
                raise ValueError('Önce bir yaya geçidi oturumu oluşturun veya seçin')
            self.cw_auto_interval = round(interval, 2)
            self.cw_auto_enabled = bool(enabled)
            self.cw_auto_last_at = 0.0
            self.cw_error = None
            return {'enabled': self.cw_auto_enabled, 'interval_s': self.cw_auto_interval}

    def cw_freeze_frame(self):
        with self.lock:
            if self.mode != 'crosswalk':
                raise ValueError('Önce Yaya Geçidi Veri Toplama moduna geçin')
            if not self.cw_session_id:
                raise ValueError('Önce bir yaya geçidi oturumu oluşturun veya seçin')
            if self.cw_latest_raw is None:
                raise ValueError('Kamera karesi henüz hazır değil')
            frame_copy = self.cw_latest_raw[0].copy()
            if self.move != 'X':
                self.move = 'X'
                self.move_at = time.monotonic()
                if self.serial is not None:
                    self.serial.write(b'X\n')
        jpg_bytes, w, h = self._encode_raw_jpeg(frame_copy)
        captured_at = datetime.now(timezone.utc).isoformat()
        with self.lock:
            self.cw_next_freeze_id += 1
            fid = self.cw_next_freeze_id
            self.cw_frozen_frames[fid] = (jpg_bytes, w, h, captured_at)
            while len(self.cw_frozen_frames) > 4:
                self.cw_frozen_frames.popitem(last=False)
        return fid, jpg_bytes, w, h

    def cw_freeze_save(self, freeze_id, status, boxes=None):
        if isinstance(freeze_id, bool) or not isinstance(freeze_id, int):
            raise ValueError('freeze_id')
        with self.lock:
            if not self.cw_session_id:
                raise ValueError('Aktif yaya geçidi oturumu yok')
            item = self.cw_frozen_frames.pop(freeze_id, None)
            if item is None:
                raise ValueError('Dondurulan kare bulunamadı veya süresi doldu')
            session_id = self.cw_session_id
        jpg_bytes, w, h, captured_at = item
        try:
            row = self.crosswalk_store.add_frame(
                session_id, jpg_bytes, w, h, status=status, boxes=boxes, captured_at=captured_at
            )
            with self.lock:
                self.cw_error = None
            return row
        except Exception as exc:
            with self.lock:
                self.cw_error = str(exc)
            raise

    def cw_freeze_discard(self, freeze_id):
        if isinstance(freeze_id, bool) or not isinstance(freeze_id, int):
            return
        with self.lock:
            self.cw_frozen_frames.pop(freeze_id, None)

    def cw_annotate(self, session_id, frame_id, status, boxes=None, clear_boxes=False):
        try:
            row = self.crosswalk_store.update_annotation(
                session_id, frame_id, status=status, boxes=boxes, clear_boxes=bool(clear_boxes)
            )
            with self.lock:
                self.cw_error = None
            return row
        except Exception as exc:
            with self.lock:
                self.cw_error = str(exc)
            raise

    def cw_bulk_status(self, session_id, frame_ids, status, clear_boxes=False):
        try:
            res = self.crosswalk_store.bulk_update_status(
                session_id, frame_ids, status=status, clear_boxes=bool(clear_boxes)
            )
            with self.lock:
                self.cw_error = None
            return res
        except Exception as exc:
            with self.lock:
                self.cw_error = str(exc)
            raise

    def cw_neg_start(self, name, split='train', target_count=400, interval_s=1.0):
        if split not in ('train', 'validation', 'test'):
            raise ValueError('Veri bölümü train, validation veya test olmalıdır')
        if isinstance(target_count, bool) or not isinstance(target_count, int) or not (1 <= target_count <= 5000):
            raise ValueError('Hedef kare sayısı 1 ile 5000 arasında tam sayı olmalıdır')
        if isinstance(interval_s, bool) or not isinstance(interval_s, (int, float)):
            raise ValueError('Kayıt aralığı geçersiz')
        interval = float(interval_s)
        if not math.isfinite(interval) or not (0.2 <= interval <= 60.0):
            raise ValueError('Kayıt aralığı 0.2 ile 60.0 saniye arasında olmalıdır')
        with self.lock:
            if not self.ready:
                raise ValueError('Sistem hazır değil')
            if self.cw_neg_active or self.stop_neg_active:
                raise ValueError('Otonom negatif toplama zaten çalışıyor')
        session = self.crosswalk_store.create_session(name, split=split)
        with self.lock:
            if self.dataset and self.dataset.active:
                self.dataset.finish()
            if self.live and self.live.active:
                self.live.finish()
            self.stop_auto_enabled = False
            self.cw_auto_enabled = False
            self.cw_manual_armed = False
            self.cw_frozen_frames.clear()
            self.cw_session_id = session['session_id']
            self.mode = 'auto'
            self.cw_neg_active = True
            self.cw_neg_session_id = session['session_id']
            self.cw_neg_target = target_count
            self.cw_neg_saved = 0
            self.cw_neg_interval = round(interval, 2)
            self.cw_neg_last_at = 0.0
            self.cw_neg_started_at = time.monotonic()
            self.cw_neg_message = 'Otonom sürüş ve yaya geçidi negatif kaydı çalışıyor'
            self.cw_neg_error = None
            self.cw_error = None
            self.start_requested = True
            self.last_heartbeat = time.monotonic()
        return session

    def cw_neg_stop(self):
        self.stop('KULLANICI_STOP')
        return self.cw_heartbeat_info()

    def cw_heartbeat_info(self):
        with self.lock:
            sid = self.cw_session_id
            auto_en = self.cw_auto_enabled
            auto_int = self.cw_auto_interval
            err = self.cw_error
            has_frame = self.cw_latest_raw is not None
            armed = self.cw_manual_armed
            base_pwm = self.manual_base_pwm
            turn_pwm = self.manual_turn_pwm
            neg_active = self.cw_neg_active
            neg_sid = self.cw_neg_session_id
            neg_target = self.cw_neg_target
            neg_saved = self.cw_neg_saved
            neg_interval = self.cw_neg_interval
            neg_started = self.cw_neg_started_at
            neg_msg = self.cw_neg_message
            neg_err = self.cw_neg_error
        counts = {'total': 0, 'crosswalk': 0, 'stop': 0, 'negative': 0, 'skip': 0, 'unlabeled': 0}
        split = 'train'
        if sid:
            try:
                sess = self.crosswalk_store.get_session(sid)
                counts = sess['counts']
                split = sess.get('split', 'train')
            except Exception:
                pass
        elapsed = round(max(0.0, time.monotonic() - neg_started), 1) if (neg_active and neg_started > 0) else 0.0
        return {
            'cw_session_id': sid,
            'cw_session_split': split,
            'cw_auto_enabled': auto_en,
            'cw_auto_interval': auto_int,
            'cw_error': err,
            'cw_has_frame': has_frame,
            'cw_manual_armed': armed,
            'cw_counts': counts,
            'cw_base_pwm': base_pwm,
            'cw_turn_pwm': turn_pwm,
            'cw_neg_active': neg_active,
            'cw_neg_session_id': neg_sid,
            'cw_neg_target': neg_target,
            'cw_neg_saved': neg_saved,
            'cw_neg_interval': neg_interval,
            'cw_neg_elapsed_s': elapsed,
            'cw_neg_message': neg_msg,
            'cw_neg_error': neg_err,
        }

    def update_frame(self, frame, details, display=None, preview=True, captured_at=None):
        import cv2
        now_mono = captured_at if captured_at is not None else time.monotonic()
        auto_save_args = None
        cw_auto_save_args = None
        neg_save_args = None
        cw_neg_save_args = None
        with self.lock:
            dataset = self.dataset
            cmd = self.manual_command()
            self.details = details
            is_stop_mode = (self.mode == "stop")
            if is_stop_mode:
                raw_copy = frame.copy()
                h_raw, w_raw = raw_copy.shape[:2]
                self.stop_latest_raw = (raw_copy, w_raw, h_raw)
                if (
                    self.stop_auto_enabled
                    and self.stop_session_id
                    and (self.stop_auto_last_at <= 0.0 or now_mono - self.stop_auto_last_at >= self.stop_auto_interval)
                ):
                    self.stop_auto_last_at = now_mono
                    auto_save_args = (self.stop_session_id, raw_copy, w_raw, h_raw)
            if self.mode == "crosswalk":
                cw_raw = frame.copy()
                h_cw, w_cw = cw_raw.shape[:2]
                self.cw_latest_raw = (cw_raw, w_cw, h_cw)
                if (
                    self.cw_auto_enabled
                    and self.cw_session_id
                    and (self.cw_auto_last_at <= 0.0 or now_mono - self.cw_auto_last_at >= self.cw_auto_interval)
                ):
                    self.cw_auto_last_at = now_mono
                    cw_auto_save_args = (self.cw_session_id, cw_raw, w_cw, h_cw)
            if self.stop_neg_active:
                if not self.running and not self.start_requested:
                    self.stop_neg_active = False
                    self.mode = 'stop'
                    self.stop_neg_message = f'Otonom sürüş durduğu için kayıt durduruldu ({self.reason})'
                elif self.running and self.stop_neg_session_id:
                    if self.stop_neg_last_at <= 0.0 or now_mono - self.stop_neg_last_at >= self.stop_neg_interval:
                        raw_neg = frame.copy()
                        h_neg, w_neg = raw_neg.shape[:2]
                        neg_save_args = (self.stop_neg_session_id, raw_neg, w_neg, h_neg)
            if self.cw_neg_active:
                if not self.running and not self.start_requested:
                    self.cw_neg_active = False
                    self.mode = 'crosswalk'
                    self.cw_manual_armed = True
                    self.cw_neg_message = f'Otonom sürüş durduğu için kayıt durduruldu ({self.reason})'
                elif self.running and self.cw_neg_session_id:
                    if self.cw_neg_last_at <= 0.0 or now_mono - self.cw_neg_last_at >= self.cw_neg_interval:
                        raw_cw_neg = frame.copy()
                        h_cwn, w_cwn = raw_cw_neg.shape[:2]
                        cw_neg_save_args = (self.cw_neg_session_id, raw_cw_neg, w_cwn, h_cwn)
        if auto_save_args is not None:
            sid, raw_bgr, w_raw, h_raw = auto_save_args
            try:
                jpg_bytes, _, _ = self._encode_raw_jpeg(raw_bgr)
                self.stop_store.add_frame(sid, jpg_bytes, w_raw, h_raw, status="unlabeled")
                with self.lock:
                    self.stop_error = None
            except Exception as exc:
                with self.lock:
                    self.stop_error = str(exc)
                    self.stop_auto_enabled = False
        if cw_auto_save_args is not None:
            csid, craw_bgr, cw_w, cw_h = cw_auto_save_args
            try:
                jpg_bytes, _, _ = self._encode_raw_jpeg(craw_bgr)
                self.crosswalk_store.add_frame(csid, jpg_bytes, cw_w, cw_h, status="unlabeled")
                with self.lock:
                    self.cw_error = None
            except Exception as exc:
                with self.lock:
                    self.cw_error = str(exc)
                    self.cw_auto_enabled = False
        if neg_save_args is not None:
            nsid, nraw, nw, nh = neg_save_args
            try:
                jpg_bytes, _, _ = self._encode_raw_jpeg(nraw)
                self.stop_store.add_frame(nsid, jpg_bytes, nw, nh, status="negative")
                reached_target = False
                with self.lock:
                    if self.stop_neg_active and self.stop_neg_session_id == nsid:
                        self.stop_neg_saved += 1
                        self.stop_neg_last_at = now_mono
                        self.stop_neg_error = None
                        if self.stop_neg_saved >= self.stop_neg_target:
                            reached_target = True
                if reached_target:
                    self.stop("HEDEF_TAMAMLANDI")
                    with self.lock:
                        self.stop_neg_message = f"Hedef tamamlandı ({self.stop_neg_saved} / {self.stop_neg_target}), sürüş durduruldu."
            except Exception as exc:
                with self.lock:
                    self.stop_neg_error = str(exc)
                    self.stop_neg_message = f"Kayıt hatası nedeniyle durduruldu: {exc}"
                self.stop("KAYIT_HATASI")
        if cw_neg_save_args is not None:
            cnsid, cnraw, cnw, cnh = cw_neg_save_args
            try:
                jpg_bytes, _, _ = self._encode_raw_jpeg(cnraw)
                self.crosswalk_store.add_frame(cnsid, jpg_bytes, cnw, cnh, status="negative")
                reached_target = False
                with self.lock:
                    if self.cw_neg_active and self.cw_neg_session_id == cnsid:
                        self.cw_neg_saved += 1
                        self.cw_neg_last_at = now_mono
                        self.cw_neg_error = None
                        if self.cw_neg_saved >= self.cw_neg_target:
                            reached_target = True
                if reached_target:
                    self.stop("HEDEF_TAMAMLANDI")
                    with self.lock:
                        self.cw_neg_message = f"Hedef tamamlandı ({self.cw_neg_saved} / {self.cw_neg_target}), sürüş durduruldu."
            except Exception as exc:
                with self.lock:
                    self.cw_neg_error = str(exc)
                    self.cw_neg_message = f"Kayıt hatası nedeniyle durduruldu: {exc}"
                self.stop("KAYIT_HATASI")
        if dataset and dataset.active and self.mode == "dataset":
            dataset.add(frame, cmd)
        if not preview: return
        captured_at = now_mono
        with self.lock:
            live_generation = self.live_generation
            allow_live = self.mode == 'live' and not self.live_busy and captured_at >= self.live_settle_until
        if allow_live:
            h, w = frame.shape[:2]
            ok, raw_jpg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if ok:
                with self.lock:
                    if self.mode == 'live' and not self.live_busy and live_generation == self.live_generation and time.monotonic() >= self.live_settle_until:
                        self.live_next_frame += 1
                        self.live_frames[self.live_next_frame] = (raw_jpg.tobytes(), w, h, live_generation)
                        while len(self.live_frames) > 12: self.live_frames.popitem(last=False)
        image = display if display is not None else frame
        height, width = image.shape[:2]
        small = cv2.resize(image, (640, max(1, int(height * 640 / width))))
        ok, jpg = cv2.imencode('.jpg', small, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if ok:
            with self.lock: self.frame = jpg.tobytes()

    def heartbeat(self):
        with self.lock:
            self.last_heartbeat = time.monotonic()

    def watchdog(self):
        while self.ready:
            time.sleep(0.1)
            with self.lock:
                if self.move != "X" and time.monotonic() - self.move_at > .35:
                    try: self.set_move("X")
                    except Exception: self.ready = False
                if (self.running or self.start_requested or self.live_busy) and time.monotonic() - self.last_heartbeat > 2:
                    try:
                        self.stop('TARAYICI_BAGLANTISI_KESILDI')
                    except Exception:
                        self.running = False
                        self.ready = False


def serve(control, host, port):
    class Handler(BaseHTTPRequestHandler):
        def authorized(self):
            supplied = self.headers.get('X-RC-Token', '')
            return hmac.compare_digest(supplied, control.token)

        def reply(self, code, content, kind='application/json'):
            data = content.encode('utf-8')
            self.send_response(code)
            self.send_header('Content-Type', kind + '; charset=utf-8')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if urlsplit(self.path).path != '/':
                self.reply(404, '{}'); return
            self.reply(200, PAGE, 'text/html')

        def do_POST(self):
            if not self.authorized():
                self.reply(403, '{"error":"Yetkisiz"}'); return
            path = urlsplit(self.path).path
            try:
                if path == '/start':
                    ok = control.start()
                    self.reply(200 if ok else 409, json.dumps({'ok': ok})); return
                if path == '/stop':
                    control.stop('KULLANICI_STOP')
                elif path == '/heartbeat':
                    control.heartbeat()
                elif path in ('/mode', '/move', '/record-start', '/live-start', '/jog', '/live-label', '/auto-config', '/stop-obs-config', '/crosswalk-obs-config'):
                    length = int(self.headers.get('Content-Length', '0'))
                    if length > 4096: raise ValueError('body')
                    payload = json.loads(self.rfile.read(length) or b'{}')
                    if path == '/mode': control.set_mode(payload.get('mode'))
                    if path == '/move':
                        if control.mode in ('stop', 'crosswalk') and ('base_pwm' in payload or 'turn_pwm' in payload):
                            control.set_manual_pwm(
                                payload.get('base_pwm', control.manual_base_pwm),
                                payload.get('turn_pwm', control.manual_turn_pwm),
                            )
                        control.set_move(payload.get('move'), payload.get('seq'), payload.get('epoch'))
                    if path == '/record-start': control.record_start(str(payload.get('name', '')))
                    if path == '/live-start': control.live_start(payload.get('name', ''))
                    if path == '/jog': control.jog(payload.get('direction'), payload.get('duration'), payload.get('pwm'), payload.get('turn_pwm'), payload.get('settle_ms'), payload.get('seq'), payload.get('epoch'))
                    if path == '/auto-config': control.set_auto_config(payload)
                    if path == '/stop-obs-config':
                        snap = control.set_stop_obs_config(payload)
                        self.reply(200, json.dumps({'stop_obs': snap})); return
                    if path == '/crosswalk-obs-config':
                        snap = control.set_crosswalk_obs_config(payload)
                        self.reply(200, json.dumps({'crosswalk_obs': snap})); return
                    if path == '/live-label':
                        row = control.live_label(payload.get('frame_id'), payload.get('status'), payload.get('x'), payload.get('y'))
                        self.reply(200, json.dumps(row)); return
                elif path == '/live-finish':
                    control.live_finish()
                elif path == '/live-undo':
                    control.live_undo()
                elif path == '/live-frame':
                    with control.lock:
                        item = next(reversed(control.live_frames.items()), None) if control.mode == 'live' else None
                    if not item: self.reply(503, '{}'); return
                    fid, (frame, width, height, _) = item
                    self.send_response(200); self.send_header('Content-Type','image/jpeg'); self.send_header('Cache-Control','no-store'); self.send_header('X-Frame-Id',str(fid)); self.send_header('X-Frame-Width',str(width)); self.send_header('X-Frame-Height',str(height)); self.send_header('Content-Length',str(len(frame))); self.end_headers(); self.wfile.write(frame); return
                elif path == '/record-stop':
                    control.record_stop()
                elif path in (
                    '/stop-sessions', '/stop-session-create', '/stop-session-get',
                    '/stop-capture', '/stop-auto-capture', '/stop-freeze',
                    '/stop-freeze-save', '/stop-freeze-discard', '/stop-annotate',
                    '/stop-frame-image', '/stop-export-coco', '/stop-export-zip', '/stop-manual-pwm',
                    '/stop-auto-neg-start', '/stop-auto-neg-stop', '/stop-bulk-status',
                ):
                    length = int(self.headers.get('Content-Length', '0'))
                    if length > 65536: raise ValueError('body')
                    payload = json.loads(self.rfile.read(length) or b'{}') if length > 0 else {}
                    if path == '/stop-sessions':
                        self.reply(200, json.dumps({'sessions': control.stop_list_sessions()})); return
                    if path == '/stop-session-create':
                        session = control.stop_create_session(payload.get('name', ''), is_test=bool(payload.get('is_test', False)))
                        self.reply(200, json.dumps({'session': session})); return
                    if path == '/stop-bulk-status':
                        res = control.stop_bulk_status(
                            payload.get('session_id', ''),
                            payload.get('frame_ids', []),
                            payload.get('status', ''),
                            clear_boxes=bool(payload.get('clear_boxes', False)),
                        )
                        self.reply(200, json.dumps(res)); return
                    if path == '/stop-auto-neg-start':
                        session = control.stop_neg_start(
                            payload.get('name', ''),
                            data_type=payload.get('data_type', 'negative'),
                            target_count=payload.get('target_count', 400),
                            interval_s=payload.get('interval_s', 1.0),
                            is_test=bool(payload.get('is_test', False)),
                        )
                        self.reply(200, json.dumps({'session': session})); return
                    if path == '/stop-auto-neg-stop':
                        info = control.stop_neg_stop()
                        self.reply(200, json.dumps(info)); return
                    if path == '/stop-session-get':
                        session = control.stop_get_session(payload.get('session_id', ''), select=bool(payload.get('select', False)))
                        self.reply(200, json.dumps({'session': session})); return
                    if path == '/stop-capture':
                        frame_rec = control.stop_capture_now()
                        self.reply(200, json.dumps({'frame': frame_rec})); return
                    if path == '/stop-auto-capture':
                        res = control.stop_set_auto_capture(payload.get('enabled', False), payload.get('interval_s', 1.0))
                        self.reply(200, json.dumps(res)); return
                    if path == '/stop-freeze':
                        fid, jpg_bytes, width, height = control.stop_freeze_frame()
                        self.send_response(200)
                        self.send_header('Content-Type', 'image/jpeg')
                        self.send_header('Cache-Control', 'no-store')
                        self.send_header('X-Freeze-Id', str(fid))
                        self.send_header('X-Frame-Width', str(width))
                        self.send_header('X-Frame-Height', str(height))
                        self.send_header('Content-Length', str(len(jpg_bytes)))
                        self.end_headers()
                        self.wfile.write(jpg_bytes)
                        return
                    if path == '/stop-freeze-save':
                        frame_rec = control.stop_freeze_save(payload.get('freeze_id'), payload.get('status'), payload.get('boxes'))
                        self.reply(200, json.dumps({'frame': frame_rec})); return
                    if path == '/stop-freeze-discard':
                        control.stop_freeze_discard(payload.get('freeze_id'))
                        self.reply(200, json.dumps({'ok': True})); return
                    if path == '/stop-annotate':
                        frame_rec = control.stop_annotate(
                            payload.get('session_id', ''),
                            payload.get('frame_id', ''),
                            payload.get('status', ''),
                            payload.get('boxes'),
                            clear_boxes=bool(payload.get('clear_boxes', False)),
                        )
                        self.reply(200, json.dumps({'frame': frame_rec})); return
                    if path == '/stop-frame-image':
                        img_path = control.stop_store.get_frame_image_path(payload.get('session_id', ''), payload.get('frame_id', ''))
                        data = img_path.read_bytes()
                        self.send_response(200)
                        self.send_header('Content-Type', 'image/jpeg')
                        self.send_header('Cache-Control', 'no-store')
                        self.send_header('Content-Length', str(len(data)))
                        self.end_headers()
                        self.wfile.write(data)
                        return
                    if path == '/stop-export-coco':
                        sid = payload.get('session_id')
                        coco, _ = control.stop_store.build_coco_export([sid] if sid else None, exclude_test_sessions=(sid is None))
                        self.reply(200, json.dumps(coco, ensure_ascii=False, indent=2)); return
                    if path == '/stop-manual-pwm':
                        res = control.set_manual_pwm(payload.get('base_pwm'), payload.get('turn_pwm'))
                        self.reply(200, json.dumps(res)); return
                    if path == '/stop-export-zip':
                        sid = payload.get('session_id')
                        zip_bytes = control.stop_store.build_session_zip_bytes(sid) if sid else control.stop_store.build_all_coco_zip_bytes()
                        self.send_response(200)
                        self.send_header('Content-Type', 'application/zip')
                        self.send_header('Cache-Control', 'no-store')
                        self.send_header('Content-Length', str(len(zip_bytes)))
                        self.end_headers()
                        self.wfile.write(zip_bytes)
                        return
                elif path in (
                    '/cw-manual-arm', '/cw-manual-pwm',
                    '/cw-sessions', '/cw-session-create', '/cw-session-get',
                    '/cw-capture', '/cw-auto-capture', '/cw-freeze',
                    '/cw-freeze-save', '/cw-freeze-discard', '/cw-annotate',
                    '/cw-bulk-status', '/cw-frame-image', '/cw-export-coco', '/cw-export-zip',
                    '/cw-auto-neg-start', '/cw-auto-neg-stop',
                ):
                    length = int(self.headers.get('Content-Length', '0'))
                    if length > 65536: raise ValueError('body')
                    payload = json.loads(self.rfile.read(length) or b'{}') if length > 0 else {}
                    if path == '/cw-auto-neg-start':
                        session = control.cw_neg_start(
                            payload.get('name', ''),
                            split=payload.get('split', 'train'),
                            target_count=payload.get('target_count', 400),
                            interval_s=payload.get('interval_s', 1.0),
                        )
                        self.reply(200, json.dumps({'session': session})); return
                    if path == '/cw-auto-neg-stop':
                        info = control.cw_neg_stop()
                        self.reply(200, json.dumps(info)); return
                    if path == '/cw-manual-arm':
                        res = control.cw_set_manual_armed(payload.get('armed'))
                        self.reply(200, json.dumps(res)); return
                    if path == '/cw-manual-pwm':
                        res = control.set_manual_pwm(payload.get('base_pwm'), payload.get('turn_pwm'))
                        self.reply(200, json.dumps(res)); return
                    if path == '/cw-sessions':
                        self.reply(200, json.dumps({'sessions': control.cw_list_sessions()})); return
                    if path == '/cw-session-create':
                        session = control.cw_create_session(payload.get('name', ''), split=payload.get('split', 'train'))
                        self.reply(200, json.dumps({'session': session})); return
                    if path == '/cw-session-get':
                        session = control.cw_get_session(payload.get('session_id', ''), select=bool(payload.get('select', False)))
                        self.reply(200, json.dumps({'session': session})); return
                    if path == '/cw-capture':
                        frame_rec = control.cw_capture_now()
                        self.reply(200, json.dumps({'frame': frame_rec})); return
                    if path == '/cw-auto-capture':
                        res = control.cw_set_auto_capture(payload.get('enabled', False), payload.get('interval_s', 1.0))
                        self.reply(200, json.dumps(res)); return
                    if path == '/cw-freeze':
                        fid, jpg_bytes, width, height = control.cw_freeze_frame()
                        self.send_response(200)
                        self.send_header('Content-Type', 'image/jpeg')
                        self.send_header('Cache-Control', 'no-store')
                        self.send_header('X-Freeze-Id', str(fid))
                        self.send_header('X-Frame-Width', str(width))
                        self.send_header('X-Frame-Height', str(height))
                        self.send_header('Content-Length', str(len(jpg_bytes)))
                        self.end_headers()
                        self.wfile.write(jpg_bytes)
                        return
                    if path == '/cw-freeze-save':
                        frame_rec = control.cw_freeze_save(payload.get('freeze_id'), payload.get('status'), payload.get('boxes'))
                        self.reply(200, json.dumps({'frame': frame_rec})); return
                    if path == '/cw-freeze-discard':
                        control.cw_freeze_discard(payload.get('freeze_id'))
                        self.reply(200, json.dumps({'ok': True})); return
                    if path == '/cw-annotate':
                        frame_rec = control.cw_annotate(
                            payload.get('session_id', ''),
                            payload.get('frame_id', ''),
                            payload.get('status', ''),
                            payload.get('boxes'),
                            clear_boxes=bool(payload.get('clear_boxes', False)),
                        )
                        self.reply(200, json.dumps({'frame': frame_rec})); return
                    if path == '/cw-bulk-status':
                        res = control.cw_bulk_status(
                            payload.get('session_id', ''),
                            payload.get('frame_ids', []),
                            payload.get('status', ''),
                            clear_boxes=bool(payload.get('clear_boxes', False)),
                        )
                        self.reply(200, json.dumps(res)); return
                    if path == '/cw-frame-image':
                        img_path = control.crosswalk_store.get_frame_image_path(payload.get('session_id', ''), payload.get('frame_id', ''))
                        data = img_path.read_bytes()
                        self.send_response(200)
                        self.send_header('Content-Type', 'image/jpeg')
                        self.send_header('Cache-Control', 'no-store')
                        self.send_header('Content-Length', str(len(data)))
                        self.end_headers()
                        self.wfile.write(data)
                        return
                    if path == '/cw-export-coco':
                        sid = payload.get('session_id')
                        sp = payload.get('split') or None
                        coco, _ = control.crosswalk_store.build_coco_export([sid] if sid else None, split_filter=sp if not sid else None)
                        self.reply(200, json.dumps(coco, ensure_ascii=False, indent=2)); return
                    if path == '/cw-export-zip':
                        sid = payload.get('session_id')
                        sp = payload.get('split') or None
                        zip_bytes = control.crosswalk_store.build_session_zip_bytes(sid) if sid else control.crosswalk_store.build_all_coco_zip_bytes(split_filter=sp)
                        self.send_response(200)
                        self.send_header('Content-Type', 'application/zip')
                        self.send_header('Cache-Control', 'no-store')
                        self.send_header('Content-Length', str(len(zip_bytes)))
                        self.end_headers()
                        self.wfile.write(zip_bytes)
                        return
                elif path == '/frame':
                    with control.lock: frame = control.frame
                    if not frame: self.reply(503, '{}'); return
                    self.send_response(200); self.send_header('Content-Type','image/jpeg'); self.send_header('Cache-Control','no-store'); self.send_header('Content-Length',str(len(frame))); self.end_headers(); self.wfile.write(frame); return
                elif path == '/archives':
                    files = sorted(p.name for p in control.dataset_root.glob('*.zip')) if control.dataset_root.exists() else []
                    self.reply(200, json.dumps({'files':files})); return
                elif path.startswith('/archive/'):
                    name = path.removeprefix('/archive/')
                    if not re.fullmatch(r'\d{8}_\d{6}_\d{6}\.zip',name): self.reply(404,'{}'); return
                    file = control.dataset_root / name
                    if not file.is_file(): self.reply(404,'{}'); return
                    self.send_response(200); self.send_header('Content-Type','application/zip'); self.send_header('Content-Length',str(file.stat().st_size)); self.end_headers()
                    with file.open('rb') as f:
                        while True:
                            chunk = f.read(1048576)
                            if not chunk: break
                            self.wfile.write(chunk)
                    return
                else:
                    self.reply(404, '{}'); return
                checkpoints = control.available_checkpoints()
                stop_info = control.stop_heartbeat_info()
                cw_info = control.cw_heartbeat_info()
                with control.lock:
                    body = {'running': control.running, 'pending': control.start_requested, 'reason': control.reason, 'ready': control.ready, 'mode':control.mode, 'epoch':control.epoch, 'details':control.details, 'auto_config':dict(control.auto_config), 'checkpoints':checkpoints, 'ckpt_loading':control.ckpt_loading, 'ckpt_error':control.ckpt_error, 'recording':bool(control.dataset and control.dataset.active), 'frames':control.dataset.count if control.dataset else 0, 'record_error':control.dataset.error if control.dataset else None, 'live_active':bool(control.live and control.live.active), 'live_busy':control.live_busy, 'live_settling':time.monotonic()<control.live_settle_until, 'live_total':len(control.live.rows) if control.live else 0, 'live_ok':sum(r['status']=='ok' for r in control.live.rows) if control.live else 0, 'live_no_target':sum(r['status']=='no_target' for r in control.live.rows) if control.live else 0, **stop_info, **cw_info}
                self.reply(200, json.dumps(body))
            except FileNotFoundError as exc:
                self.reply(404, json.dumps({'error': str(exc)}))
            except (ValueError, TypeError, json.JSONDecodeError) as exc:
                self.reply(409, json.dumps({'error': str(exc) or 'Geçersiz işlem'}))
            except OSError as exc:
                self.reply(500, json.dumps({'error': f'Dosya hatası: {exc}'}))
            except Exception:
                try: control.stop('ISLEM_HATASI')
                except Exception: pass
                control.running = False
                control.ready = False
                self.reply(503, '{"error":"İşlem hatası; sistem durduruldu"}')

        def log_message(self, fmt, *args):
            pass

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    threading.Thread(target=control.watchdog, daemon=True).start()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


PAGE = r'''<!doctype html><html lang="tr"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>RC Kontrol</title><style>body{font:16px system-ui;background:#101b29;color:#eef4ff;max-width:1000px;margin:auto;padding:20px}button,input{font:inherit;padding:12px;border:0;border-radius:8px;margin:4px}button{cursor:pointer;background:#a9dbe8}.stop{background:#ff8585}#screen{width:100%;max-width:800px;background:#202e40;display:block}pre{white-space:pre-wrap;background:#203047;padding:12px;border-radius:8px}.row{display:flex;flex-wrap:wrap;gap:8px}</style><h1>RC Araç Kontrolü</h1><p id="status">Bağlanıyor...</p><img id="screen" alt="Canlı kamera görüntüsü"><pre id="details">Karar bilgisi bekleniyor</pre><div class="row"><button onclick="act('/mode',{mode:'auto'})">Otonom mod</button><button onclick="act('/start')">Otonom Başlat</button><button class="stop" onclick="stopAll()">DURDUR</button><button onclick="act('/mode',{mode:'dataset'})">Veri toplama modu</button></div><h2>Veri toplama</h2><p>Motorlu sürüş: W/A/S/D tuşlarını basılı tut. Tuşu bırakınca durur. Elle taşıyarak kayıt için yön tuşlarını kullanma.</p><input id="name" placeholder="Oturum adı"><button onclick="act('/record-start',{name:document.querySelector('#name').value})">Kaydı başlat</button><button onclick="act('/record-stop')">Kaydı bitir</button><p id="record"></p><p>Bağlantı kaybında motor komutu kesilir. Aktarım durumu ayrı izlenir.</p><script>
const fragment=location.hash.slice(1); const saved=fragment||sessionStorage.getItem('rc-token')||localStorage.getItem('rc-token')||''; if(saved)localStorage.setItem('rc-token',saved);history.replaceState(null,'',location.pathname);const token=saved;let mode='auto', epoch=0, held=null, seq=Date.now()*1000, picture=null;
async function call(path,body){const r=await fetch(path,{method:'POST',headers:{'X-RC-Token':token,'Content-Type':'application/json'},body:JSON.stringify(body||{}),cache:'no-store'});if(!r.ok)throw Error('İşlem başarısız ('+r.status+')');return r.json()}
async function act(path,body){if(path==='/mode'||path==='/record-stop')held=null;try{await call(path,body);await heartbeat()}catch(e){document.querySelector('#status').textContent=e.message}}
async function move(v){try{await call('/move',{move:v,seq:++seq,epoch})}catch(e){document.querySelector('#status').textContent='Bağlantı hatası'}}
function stopAll(){held=null;if(mode==='dataset')move('X');act('/stop')}
async function heartbeat(){try{let s=await call('/heartbeat');mode=s.mode;epoch=s.epoch;document.querySelector('#status').textContent=(s.mode==='auto'?'Otonom':'Veri toplama')+' | '+(s.running?'ÇALIŞIYOR':s.pending?'Başlatılıyor':'DURDURULDU: '+s.reason);document.querySelector('#details').textContent=JSON.stringify(s.details,null,2);document.querySelector('#record').textContent=(s.recording?'Kayıt açık':'Kayıt kapalı')+' | Fotoğraf: '+s.frames+(s.record_error?' | Hata: '+s.record_error:'')}catch(e){document.querySelector('#status').textContent='Bağlantı yok veya anahtar hatalı'}}
async function frame(){try{let r=await fetch('/frame',{method:'POST',headers:{'X-RC-Token':token},cache:'no-store'});if(r.ok){let url=URL.createObjectURL(await r.blob());document.querySelector('#screen').src=url;if(picture)URL.revokeObjectURL(picture);picture=url}}catch(e){}setTimeout(frame,150)}
window.addEventListener('keydown',e=>{let k=e.key.toUpperCase();if(mode==='dataset'&&['W','A','S','D'].includes(k)&&!['INPUT','TEXTAREA'].includes(e.target.tagName)){e.preventDefault();if(held!==k){held=k;move(k)}}});window.addEventListener('keyup',e=>{if(e.key.toUpperCase()===held){held=null;move('X')}});window.addEventListener('blur',()=>{held=null;move('X')});document.addEventListener('visibilitychange',()=>{if(document.hidden){held=null;move('X')}});setInterval(()=>{if(held&&mode==='dataset')move(held)},100);setInterval(heartbeat,500);heartbeat();frame();</script></html>'''

# The HTML is separate so the control logic remains readable.
PAGE = (Path(__file__).parent / "live_page.html").read_text(encoding="utf-8")
