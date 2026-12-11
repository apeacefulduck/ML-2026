import io
import json
import tempfile
import time
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import cv2
import numpy as np

from stop_dataset import StopDatasetStore
from web_control import Control, serve


class FakeSerial:
    def __init__(self):
        self.sent = []

    def write(self, b):
        self.sent.append(b)


def make_test_frame(w=1280, h=720, color=(40, 40, 200)):
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :] = color
    cv2.rectangle(img, (100, 80), (260, 240), (0, 0, 255), -1)
    return img


def http_post(base_url, path, token, payload=None):
    data = json.dumps(payload or {}).encode("utf-8") if payload is not None else b"{}"
    req = Request(
        base_url + path,
        data=data,
        method="POST",
        headers={"X-RC-Token": token, "Content-Type": "application/json"},
    )
    with urlopen(req, timeout=5) as resp:
        return resp.status, dict(resp.headers), resp.read()


class TestStopDatasetStore(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "stop_sign"
        self.store = StopDatasetStore(root=self.root, project_root=Path(self.tmp.name))
        frame = make_test_frame(1280, 720)
        ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        self.assertTrue(ok)
        self.jpg = jpg.tobytes()

    def tearDown(self):
        self.tmp.cleanup()

    def test_same_name_sessions_do_not_overwrite(self):
        s1 = self.store.create_session("pist_deneme")
        time.sleep(0.002)
        s2 = self.store.create_session("pist_deneme")
        self.assertNotEqual(s1["session_id"], s2["session_id"])
        self.store.add_frame(s1["session_id"], self.jpg, 1280, 720, status="negative")
        self.store.add_frame(s2["session_id"], self.jpg, 1280, 720, status="skip")
        sessions = self.store.list_sessions()
        self.assertEqual(len(sessions), 2)
        d1 = self.store.get_session(s1["session_id"])
        d2 = self.store.get_session(s2["session_id"])
        self.assertEqual(d1["counts"]["negative"], 1)
        self.assertEqual(d2["counts"]["skip"], 1)

    def test_multi_box_save_reopen_and_clamp(self):
        s = self.store.create_session("kutu_test")
        sid = s["session_id"]
        f1 = self.store.add_frame(sid, self.jpg, 1280, 720, status="unlabeled")
        boxes = [
            {"class": "stop", "x": 100.5, "y": 80.25, "w": 159.5, "h": 160.0},
            {"class": "stop", "x": -10, "y": 500, "w": 120, "h": 300},  # clamped to image bounds
        ]
        updated = self.store.update_annotation(sid, f1["frame_id"], status="stop", boxes=boxes)
        self.assertEqual(updated["status"], "stop")
        self.assertEqual(len(updated["boxes"]), 2)
        self.assertEqual(updated["boxes"][1]["x"], 0.0)
        self.assertEqual(updated["boxes"][1]["w"], 110.0)
        self.assertEqual(updated["boxes"][1]["h"], 220.0)

        reopened = self.store.get_session(sid)
        self.assertEqual(reopened["frames"][0]["boxes"], updated["boxes"])

        # Zero-area / invalid boxes rejected
        with self.assertRaises(ValueError):
            self.store.update_annotation(sid, f1["frame_id"], status="stop", boxes=[{"class": "stop", "x": 10, "y": 10, "w": 0, "h": 50}])
        with self.assertRaises(ValueError):
            self.store.update_annotation(sid, f1["frame_id"], status="stop", boxes=[])

    def test_negative_skip_separation_and_box_loss_guard(self):
        s = self.store.create_session("durum_test")
        sid = s["session_id"]
        f1 = self.store.add_frame(
            sid, self.jpg, 1280, 720, status="stop",
            boxes=[{"class": "stop", "x": 100, "y": 80, "w": 120, "h": 120}],
        )
        # Cannot set negative without clear_boxes=True when boxes exist
        with self.assertRaises(ValueError):
            self.store.update_annotation(sid, f1["frame_id"], status="negative", boxes=[])
        # Cannot pass boxes with negative/skip
        with self.assertRaises(ValueError):
            self.store.update_annotation(
                sid, f1["frame_id"], status="negative",
                boxes=[{"class": "stop", "x": 10, "y": 10, "w": 50, "h": 50}], clear_boxes=True,
            )
        # Explicit confirmation clears boxes
        neg = self.store.update_annotation(sid, f1["frame_id"], status="negative", boxes=[], clear_boxes=True)
        self.assertEqual(neg["status"], "negative")
        self.assertEqual(neg["boxes"], [])

    def test_coco_and_zip_export_filtering(self):
        s = self.store.create_session("coco_test")
        sid = s["session_id"]
        self.store.add_frame(sid, self.jpg, 1280, 720, status="stop", boxes=[{"class": "stop", "x": 100, "y": 80, "w": 160, "h": 160}])
        self.store.add_frame(sid, self.jpg, 1280, 720, status="negative")
        self.store.add_frame(sid, self.jpg, 1280, 720, status="skip")
        self.store.add_frame(sid, self.jpg, 1280, 720, status="unlabeled")

        coco, img_files = self.store.build_coco_export([sid])
        self.assertEqual(coco["categories"], [{"id": 1, "name": "stop", "supercategory": "traffic_sign"}])
        self.assertEqual(len(coco["images"]), 2)
        self.assertEqual(len(img_files), 2)
        statuses = {im["status"] for im in coco["images"]}
        self.assertEqual(statuses, {"stop", "negative"})
        self.assertTrue(all(im["session_id"] == sid for im in coco["images"]))
        self.assertEqual(len(coco["annotations"]), 1)
        self.assertEqual(coco["annotations"][0]["bbox"], [100.0, 80.0, 160.0, 160.0])

        zbytes = self.store.build_session_zip_bytes(sid)
        with zipfile.ZipFile(io.BytesIO(zbytes), "r") as zf:
            names = zf.namelist()
            self.assertIn("annotations.json", names)
            self.assertIn("coco_annotations.json", names)
            self.assertEqual(sum(1 for n in names if n.startswith(f"images/{sid}/")), 4)


class TestStopWebIntegration(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.token = "t" * 32
        self.ser = FakeSerial()
        self.ctrl = Control(self.ser, self.token, stop_root=Path(self.tmp.name) / "stop_sign")
        self.srv = serve(self.ctrl, "127.0.0.1", 0)
        self.port = self.srv.server_address[1]
        self.base = f"http://127.0.0.1:{self.port}"

    def tearDown(self):
        self.ctrl.ready = False
        self.srv.shutdown()
        self.srv.server_close()
        self.tmp.cleanup()

    def test_auth_required_and_stop_safety_preserved(self):
        req = Request(self.base + "/stop-sessions", data=b"{}", method="POST")
        with self.assertRaises(HTTPError) as ctx:
            urlopen(req, timeout=5)
        self.assertEqual(ctx.exception.code, 403)

        # Entering stop mode stops motors and sends X
        status, _, body = http_post(self.base, "/mode", self.token, {"mode": "stop"})
        self.assertEqual(status, 200)
        hb = json.loads(body)
        self.assertEqual(hb["mode"], "stop")
        self.assertFalse(hb["running"])
        self.assertEqual(self.ser.sent[-1], b"X\n")

        # Auto start is blocked while in stop mode
        with self.assertRaises(HTTPError) as ctx2:
            http_post(self.base, "/start", self.token, {})
        self.assertEqual(ctx2.exception.code, 409)

    def test_raw_capture_auto_capture_and_freeze_label(self):
        http_post(self.base, "/mode", self.token, {"mode": "stop"})
        _, _, sbody = http_post(self.base, "/stop-session-create", self.token, {"name": "canli_test"})
        sid = json.loads(sbody)["session"]["session_id"]

        # Feed raw frame with distinct solid color (no overlay text/lines)
        raw_frame = make_test_frame(640, 480, color=(10, 20, 30))
        overlay_frame = raw_frame.copy()
        cv2.putText(overlay_frame, "OVERLAY", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        self.ctrl.update_frame(raw_frame, {"fps": 30}, display=overlay_frame, preview=True, captured_at=100.0)

        # Manual capture saves raw frame
        st, _, cbody = http_post(self.base, "/stop-capture", self.token, {})
        self.assertEqual(st, 200)
        f_rec = json.loads(cbody)["frame"]
        self.assertEqual((f_rec["width"], f_rec["height"]), (640, 480))
        img_path = self.ctrl.stop_store.get_frame_image_path(sid, f_rec["frame_id"])
        loaded = cv2.imread(str(img_path))
        self.assertEqual(loaded.shape[:2], (480, 640))

        # Auto-capture every 1.0s
        http_post(self.base, "/stop-auto-capture", self.token, {"enabled": True, "interval_s": 1.0})
        self.ctrl.update_frame(raw_frame, {"fps": 30}, preview=False, captured_at=101.0)
        self.ctrl.update_frame(raw_frame, {"fps": 30}, preview=False, captured_at=101.4)  # too soon
        self.ctrl.update_frame(raw_frame, {"fps": 30}, preview=False, captured_at=102.1)  # triggers 2nd
        http_post(self.base, "/stop-auto-capture", self.token, {"enabled": False, "interval_s": 1.0})
        sess = self.ctrl.stop_store.get_session(sid)
        self.assertEqual(sess["counts"]["total"], 3)

        # Freeze & label exact frame
        st_f, hdrs, fbytes = http_post(self.base, "/stop-freeze", self.token, {})
        self.assertEqual(st_f, 200)
        fid = int(hdrs["X-Freeze-Id"])
        self.assertEqual(int(hdrs["X-Frame-Width"]), 640)
        self.assertEqual(int(hdrs["X-Frame-Height"]), 480)
        self.assertTrue(len(fbytes) > 100)

        # Emergency stop still works while frozen
        http_post(self.base, "/stop", self.token, {})
        self.assertEqual(self.ser.sent[-1], b"X\n")

        # Save frozen frame with bounding box
        st_fs, _, fs_body = http_post(
            self.base, "/stop-freeze-save", self.token,
            {"freeze_id": fid, "status": "stop", "boxes": [{"class": "stop", "x": 100, "y": 80, "w": 160, "h": 160}]},
        )
        self.assertEqual(st_fs, 200)
        self.assertEqual(json.loads(fs_body)["frame"]["status"], "stop")

        # COCO export returns 1 stop image
        _, _, coco_raw = http_post(self.base, "/stop-export-coco", self.token, {"session_id": sid})
        coco = json.loads(coco_raw)
        self.assertEqual(len(coco["images"]), 1)
        self.assertEqual(len(coco["annotations"]), 1)

    def test_stop_mode_manual_drive_and_adjustable_pwm(self):
        _, _, mbody = http_post(self.base, "/mode", self.token, {"mode": "stop"})
        hb = json.loads(mbody)
        epoch = hb["epoch"]
        self.assertEqual(hb["stop_base_pwm"], 100)
        self.assertEqual(hb["stop_turn_pwm"], 150)

        # Default PWMs: base=100, turn=150
        http_post(self.base, "/move", self.token, {"move": "W", "seq": 1, "epoch": epoch})
        self.assertEqual(self.ctrl.send("X"), "M,100,100")
        http_post(self.base, "/move", self.token, {"move": "S", "seq": 2, "epoch": epoch})
        self.assertEqual(self.ctrl.send("X"), "M,-100,-100")
        http_post(self.base, "/move", self.token, {"move": "A", "seq": 3, "epoch": epoch})
        self.assertEqual(self.ctrl.send("X"), "M,0,150")
        http_post(self.base, "/move", self.token, {"move": "D", "seq": 4, "epoch": epoch})
        self.assertEqual(self.ctrl.send("X"), "M,150,0")
        http_post(self.base, "/move", self.token, {"move": "X", "seq": 5, "epoch": epoch})
        self.assertEqual(self.ctrl.send("X"), "X")

        # Adjust PWMs via /stop-manual-pwm and /move
        http_post(self.base, "/stop-manual-pwm", self.token, {"base_pwm": 120, "turn_pwm": 175})
        http_post(self.base, "/move", self.token, {"move": "W", "seq": 6, "epoch": epoch, "base_pwm": 130, "turn_pwm": 180})
        self.assertEqual(self.ctrl.send("X"), "M,130,130")
        http_post(self.base, "/move", self.token, {"move": "A", "seq": 7, "epoch": epoch})
        self.assertEqual(self.ctrl.send("X"), "M,0,180")

        # Invalid PWM rejected
        with self.assertRaises(HTTPError) as ctx:
            http_post(self.base, "/stop-manual-pwm", self.token, {"base_pwm": 300, "turn_pwm": 150})
        self.assertEqual(ctx.exception.code, 409)

    def test_autonomous_negative_capture_target_stop_and_error_handling(self):
        # Create an existing positive session to ensure it stays completely untouched
        pos_sess = self.ctrl.stop_store.create_session("mevcut_pozitif")
        raw = make_test_frame(640, 480, color=(20, 30, 40))
        ok, jpg = cv2.imencode(".jpg", raw)
        self.assertTrue(ok)
        self.ctrl.stop_store.add_frame(
            pos_sess["session_id"], jpg.tobytes(), 640, 480, status="stop",
            boxes=[{"class": "stop", "x": 100, "y": 80, "w": 160, "h": 160}],
        )

        # Unsupported data_type rejected
        with self.assertRaises(HTTPError) as ctx:
            http_post(self.base, "/stop-auto-neg-start", self.token, {"name": "bad", "data_type": "yaya"})
        self.assertEqual(ctx.exception.code, 409)

        # Start autonomous negative capture: target=3, interval=1.0s
        st, _, body = http_post(
            self.base, "/stop-auto-neg-start", self.token,
            {"name": "otonom_neg", "data_type": "negative", "target_count": 3, "interval_s": 1.0, "is_test": False},
        )
        self.assertEqual(st, 200)
        neg_sid = json.loads(body)["session"]["session_id"]
        self.assertNotEqual(neg_sid, pos_sess["session_id"])

        # Sync autonomous state (simulating lane_autonomous_web loop)
        state = SimpleNamespace(paused=True, stop_reason="", can_start=True)
        self.ctrl.sync(state)
        self.assertFalse(state.paused)
        self.assertEqual(self.ctrl.mode, "auto")
        self.assertEqual(self.ctrl.send("M,75,75"), "M,75,75")

        # Frame with overlay display: saved image must be RAW (no overlay text)
        overlay = raw.copy()
        cv2.putText(overlay, "HUD_LINE", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        self.ctrl.update_frame(raw, {"fps": 30}, display=overlay, preview=True, captured_at=10.0)
        self.ctrl.update_frame(raw, {"fps": 30}, display=overlay, preview=False, captured_at=10.4)  # too soon
        self.ctrl.update_frame(raw, {"fps": 30}, display=overlay, preview=False, captured_at=11.1)  # 2nd saved
        self.assertEqual(self.ctrl.stop_neg_saved, 2)
        self.assertTrue(self.ctrl.stop_neg_active)
        self.assertTrue(self.ctrl.running)

        # 3rd frame reaches target -> stops capture AND stops car with X
        self.ctrl.update_frame(raw, {"fps": 30}, display=overlay, preview=False, captured_at=12.2)
        self.assertEqual(self.ctrl.stop_neg_saved, 3)
        self.assertFalse(self.ctrl.stop_neg_active)
        self.assertFalse(self.ctrl.running)
        self.assertEqual(self.ser.sent[-1], b"X\n")
        self.assertEqual(self.ctrl.send("M,75,75"), "X")

        # Verify all 3 frames are saved as negative
        sess_data = self.ctrl.stop_store.get_session(neg_sid)
        self.assertEqual(sess_data["counts"]["negative"], 3)

        # Failed save must NOT increment counter and must stop driving with X
        http_post(
            self.base, "/stop-auto-neg-start", self.token,
            {"name": "hata_test", "data_type": "negative", "target_count": 5, "interval_s": 0.5},
        )
        self.ctrl.sync(state)
        self.assertTrue(self.ctrl.running)
        with patch.object(self.ctrl.stop_store, "add_frame", side_effect=OSError("Disk dolu")):
            self.ctrl.update_frame(raw, {"fps": 30}, preview=False, captured_at=20.0)
        self.assertEqual(self.ctrl.stop_neg_saved, 0)
        self.assertFalse(self.ctrl.stop_neg_active)
        self.assertFalse(self.ctrl.running)
        self.assertEqual(self.ser.sent[-1], b"X\n")
        self.assertIn("Disk dolu", self.ctrl.stop_neg_error)

        # Bulk curation: mark 2 of 3 negative frames as skip, keep 1 negative
        fids = [f["frame_id"] for f in sess_data["frames"][:2]]
        st_b, _, b_body = http_post(
            self.base, "/stop-bulk-status", self.token,
            {"session_id": neg_sid, "frame_ids": fids, "status": "skip"},
        )
        self.assertEqual(st_b, 200)
        self.assertEqual(json.loads(b_body)["counts"]["skip"], 2)
        self.assertEqual(json.loads(b_body)["counts"]["negative"], 1)

        # Create a separate test session; verify it is excluded from combined training export
        _, _, tb = http_post(
            self.base, "/stop-session-create", self.token,
            {"name": "ayri_test_oturumu", "is_test": True},
        )
        test_sid = json.loads(tb)["session"]["session_id"]
        self.ctrl.stop_store.add_frame(test_sid, jpg.tobytes(), 640, 480, status="negative")

        _, _, train_coco_raw = http_post(self.base, "/stop-export-coco", self.token, {})
        train_coco = json.loads(train_coco_raw)
        exported_sids = {im["session_id"] for im in train_coco["images"]}
        self.assertIn(pos_sess["session_id"], exported_sids)
        self.assertIn(neg_sid, exported_sids)
        self.assertNotIn(test_sid, exported_sids)
        self.assertEqual(len(train_coco["images"]), 2)  # 1 pos + 1 kept negative

        # Existing positive session stayed completely intact
        pos_after = self.ctrl.stop_store.get_session(pos_sess["session_id"])
        self.assertEqual(pos_after["counts"]["stop"], 1)
        self.assertEqual(len(pos_after["frames"][0]["boxes"]), 1)


if __name__ == "__main__":
    unittest.main()
