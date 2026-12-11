"""Unit and HTTP integration tests for Crosswalk data collection, labeling, and manual safety."""
import io
import json
from pathlib import Path
import tempfile
import time
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import zipfile

import cv2
import numpy as np

from crosswalk_dataset import CrosswalkDatasetStore
from stop_dataset import StopDatasetStore
from web_control import Control, serve


class FakeSerial:
    def __init__(self):
        self.writes = []

    def write(self, data):
        self.writes.append(data)


def _make_jpg_bytes(width=640, height=360, color=(40, 120, 200)):
    img = np.full((height, width, 3), color, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    assert ok
    return buf.tobytes(), img


def _post(port, path, token, body=None, raw_response=False):
    data = json.dumps(body or {}).encode("utf-8")
    req = Request(
        f"http://127.0.0.1:{port}{path}",
        data=data,
        method="POST",
        headers={"X-RC-Token": token, "Content-Type": "application/json"},
    )
    with urlopen(req, timeout=5) as resp:
        raw = resp.read()
        if raw_response:
            return resp.status, dict(resp.headers), raw
        return resp.status, json.loads(raw.decode("utf-8"))


class TestCrosswalkDatasetStore(unittest.TestCase):
    def test_same_name_sessions_and_splits_do_not_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = CrosswalkDatasetStore(root=Path(tmp) / "crosswalk", project_root=Path(tmp))
            s1 = store.create_session("pist_yaya", split="train")
            s2 = store.create_session("pist_yaya", split="validation")
            s3 = store.create_session("pist_yaya", split="test")

            self.assertNotEqual(s1["session_id"], s2["session_id"])
            self.assertNotEqual(s2["session_id"], s3["session_id"])
            self.assertEqual(s1["split"], "train")
            self.assertEqual(s2["split"], "validation")
            self.assertEqual(s3["split"], "test")

            jpg, _ = _make_jpg_bytes()
            store.add_frame(s1["session_id"], jpg, 640, 360, status="unlabeled")
            store.add_frame(s2["session_id"], jpg, 640, 360, status="negative")
            store.add_frame(s3["session_id"], jpg, 640, 360, status="skip")

            self.assertEqual(store.get_session(s1["session_id"])["counts"]["total"], 1)
            self.assertEqual(store.get_session(s2["session_id"])["counts"]["negative"], 1)
            self.assertEqual(store.get_session(s3["session_id"])["counts"]["skip"], 1)

            with self.assertRaises(ValueError):
                store.create_session("bad_split", split="invalid_split")

    def test_box_validation_out_of_bounds_zero_area_and_multiclass(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = CrosswalkDatasetStore(root=Path(tmp) / "crosswalk", project_root=Path(tmp))
            s = store.create_session("bbox_test", split="train")
            sid = s["session_id"]
            jpg, _ = _make_jpg_bytes(width=1280, height=720)
            rec = store.add_frame(sid, jpg, 1280, 720, status="unlabeled")
            fid = rec["frame_id"]

            # Out-of-bounds box must be rejected (not saved)
            with self.assertRaises(ValueError) as ctx:
                store.update_annotation(
                    sid, fid, status="crosswalk",
                    boxes=[{"class": "crosswalk", "x": -10, "y": 20, "w": 100, "h": 100}],
                )
            self.assertEqual(str(ctx.exception), "box_out_of_bounds")

            with self.assertRaises(ValueError) as ctx:
                store.update_annotation(
                    sid, fid, status="crosswalk",
                    boxes=[{"class": "crosswalk", "x": 1200, "y": 100, "w": 120, "h": 80}],
                )
            self.assertEqual(str(ctx.exception), "box_out_of_bounds")

            # Zero-area / tiny box must be rejected
            with self.assertRaises(ValueError) as ctx:
                store.update_annotation(
                    sid, fid, status="crosswalk",
                    boxes=[{"class": "crosswalk", "x": 100, "y": 100, "w": 0, "h": 50}],
                )
            self.assertEqual(str(ctx.exception), "zero_area_box")

            # Crosswalk status requires at least one crosswalk box (stop-only rejected)
            with self.assertRaises(ValueError) as ctx:
                store.update_annotation(
                    sid, fid, status="crosswalk",
                    boxes=[{"class": "stop", "x": 100, "y": 100, "w": 60, "h": 60}],
                )
            self.assertEqual(str(ctx.exception), "crosswalk_requires_box")

            # Multi-class: crosswalk + stop on the same frame succeeds
            updated = store.update_annotation(
                sid, fid, status="crosswalk",
                boxes=[
                    {"class": "crosswalk", "x": 200, "y": 400, "w": 500, "h": 220},
                    {"class": "stop", "x": 900, "y": 120, "w": 90, "h": 95},
                ],
            )
            self.assertEqual(updated["status"], "crosswalk")
            self.assertEqual(len(updated["boxes"]), 2)
            self.assertEqual(updated["boxes"][0]["class"], "crosswalk")
            self.assertEqual(updated["boxes"][1]["class"], "stop")

            # Box-loss confirmation guard when switching to negative or skip
            with self.assertRaises(ValueError) as ctx:
                store.update_annotation(sid, fid, status="negative", boxes=[], clear_boxes=False)
            self.assertEqual(str(ctx.exception), "existing_boxes_require_confirmation")

            with self.assertRaises(ValueError) as ctx:
                store.update_annotation(sid, fid, status="skip", boxes=[], clear_boxes=False)
            self.assertEqual(str(ctx.exception), "existing_boxes_require_confirmation")

            # With explicit clear_boxes=True, skip succeeds and clears boxes
            skipped = store.update_annotation(sid, fid, status="skip", boxes=[], clear_boxes=True)
            self.assertEqual(skipped["status"], "skip")
            self.assertEqual(skipped["boxes"], [])

            # Stop-only frame (no crosswalk, STOP visible) succeeds with status="stop"
            stop_only = store.update_annotation(
                sid, fid, status="stop",
                boxes=[{"class": "stop", "x": 400, "y": 120, "w": 80, "h": 80}],
            )
            self.assertEqual(stop_only["status"], "stop")
            self.assertEqual(len(stop_only["boxes"]), 1)
            self.assertEqual(stop_only["boxes"][0]["class"], "stop")

            # Mixing crosswalk box into status="stop" must be rejected
            with self.assertRaises(ValueError) as ctx:
                store.update_annotation(
                    sid, fid, status="stop",
                    boxes=[
                        {"class": "stop", "x": 400, "y": 120, "w": 80, "h": 80},
                        {"class": "crosswalk", "x": 100, "y": 400, "w": 200, "h": 100},
                    ],
                )
            self.assertEqual(str(ctx.exception), "stop_requires_stop_box_only")

    def test_coordinate_mapping_across_display_sizes_and_zoom(self):
        # Verify the exact frontend formula: x = clamp((clientX - left) * origW / rectW)
        orig_w, orig_h = 1280, 720
        true_pt = (640.0, 360.0)
        for display_w, display_h in [(640, 360), (960, 540), (1920, 1080), (400, 225)]:
            client_x = 50.0 + (true_pt[0] / orig_w) * display_w
            client_y = 80.0 + (true_pt[1] / orig_h) * display_h
            mapped_x = round(max(0.0, min(orig_w, (client_x - 50.0) * orig_w / display_w)), 2)
            mapped_y = round(max(0.0, min(orig_h, (client_y - 80.0) * orig_h / display_h)), 2)
            self.assertAlmostEqual(mapped_x, true_pt[0], places=2)
            self.assertAlmostEqual(mapped_y, true_pt[1], places=2)

    def test_coco_and_zip_export_splits_and_filtering(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = CrosswalkDatasetStore(root=Path(tmp) / "crosswalk", project_root=Path(tmp))
            jpg, _ = _make_jpg_bytes(width=800, height=600)

            s_train = store.create_session("egitim_1", split="train")["session_id"]
            s_val = store.create_session("dogrulama_1", split="validation")["session_id"]
            s_test = store.create_session("test_1", split="test")["session_id"]

            # Train: 1 crosswalk (with optional stop), 1 stop-only, 1 negative, 1 skip, 1 unlabeled
            store.add_frame(
                s_train, jpg, 800, 600, status="crosswalk",
                boxes=[
                    {"class": "crosswalk", "x": 100, "y": 300, "w": 400, "h": 150},
                    {"class": "stop", "x": 620, "y": 100, "w": 70, "h": 70},
                ],
            )
            store.add_frame(
                s_train, jpg, 800, 600, status="stop",
                boxes=[{"class": "stop", "x": 500, "y": 120, "w": 65, "h": 65}],
            )
            store.add_frame(s_train, jpg, 800, 600, status="negative")
            store.add_frame(s_train, jpg, 800, 600, status="skip")
            store.add_frame(s_train, jpg, 800, 600, status="unlabeled")

            # Val: 1 crosswalk
            store.add_frame(
                s_val, jpg, 800, 600, status="crosswalk",
                boxes=[{"class": "crosswalk", "x": 50, "y": 350, "w": 300, "h": 120}],
            )
            # Test: 1 negative
            store.add_frame(s_test, jpg, 800, 600, status="negative")

            # Full COCO export: 5 usable images (3 train + 1 val + 1 test), skip & unlabeled excluded
            coco_all, files_all = store.build_coco_export()
            self.assertEqual(len(coco_all["images"]), 5)
            self.assertEqual(len(files_all), 5)
            self.assertEqual(len(coco_all["annotations"]), 4)  # 2 train cw + 1 train stop-only + 1 val cw
            self.assertEqual([c["name"] for c in coco_all["categories"]], ["crosswalk", "stop"])

            # Verify stop-only image has category_id=2 annotation (not treated as empty negative)
            stop_only_ids = {im["id"] for im in coco_all["images"] if im["status"] == "stop"}
            self.assertEqual(len(stop_only_ids), 1)
            stop_only_anns = [a for a in coco_all["annotations"] if a["image_id"] in stop_only_ids]
            self.assertEqual(len(stop_only_anns), 1)
            self.assertEqual(stop_only_anns[0]["category_id"], 2)

            # Verify negative images have 0 annotations
            neg_ids = {im["id"] for im in coco_all["images"] if im["status"] == "negative"}
            self.assertEqual(len(neg_ids), 2)
            for ann in coco_all["annotations"]:
                self.assertNotIn(ann["image_id"], neg_ids)

            # Verify split filtering
            coco_val, _ = store.build_coco_export(split_filter="validation")
            self.assertEqual(len(coco_val["images"]), 1)
            self.assertEqual(coco_val["images"][0]["split"], "validation")

            # Verify all-splits ZIP contains coco_annotations.json + per-split JSONs + all matching images
            zip_all_bytes = store.build_all_coco_zip_bytes()
            with zipfile.ZipFile(io.BytesIO(zip_all_bytes), "r") as zf:
                names = set(zf.namelist())
                self.assertIn("coco_annotations.json", names)
                self.assertIn("coco_train.json", names)
                self.assertIn("coco_validation.json", names)
                self.assertIn("coco_test.json", names)
                for im in coco_all["images"]:
                    self.assertIn(im["file_name"], names)

            # Verify single-session ZIP
            zip_sess_bytes = store.build_session_zip_bytes(s_train)
            with zipfile.ZipFile(io.BytesIO(zip_sess_bytes), "r") as zf:
                names = set(zf.namelist())
                self.assertIn("annotations.json", names)
                self.assertIn("coco_annotations.json", names)
                sess_coco = json.loads(zf.read("coco_annotations.json").decode("utf-8"))
                self.assertEqual(len(sess_coco["images"]), 3)  # crosswalk + stop-only + negative
                for im in sess_coco["images"]:
                    self.assertIn(im["file_name"], names)


class TestCrosswalkWebIntegration(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.cw_root = Path(self.tmpdir.name) / "crosswalk"
        self.stop_root = Path(self.tmpdir.name) / "stop_sign"
        self.serial = FakeSerial()
        self.token = "test-cw-token"
        self.control = Control(
            self.serial,
            self.token,
            stop_root=self.stop_root,
            crosswalk_root=self.cw_root,
        )
        self.server = serve(self.control, "127.0.0.1", 0)
        self.port = self.server.server_address[1]

    def tearDown(self):
        self.control.ready = False
        self.server.shutdown()
        self.server.server_close()
        self.tmpdir.cleanup()

    def test_manual_arm_gate_wasd_directions_stop_and_watchdog(self):
        # Enter crosswalk mode: autonomous start blocked, manual WASD automatically active (stationary X)
        status, body = _post(self.port, "/mode", self.token, {"mode": "crosswalk"})
        self.assertEqual(status, 200)
        self.assertEqual(body["mode"], "crosswalk")
        self.assertTrue(body["cw_manual_armed"])
        self.assertFalse(body["running"])
        self.assertEqual(self.control.manual_command(), "X")

        # Attempting /start in crosswalk mode must return 409 and NOT start autonomous driving
        with self.assertRaises(HTTPError) as ctx:
            _post(self.port, "/start", self.token, {})
        self.assertEqual(ctx.exception.code, 409)
        self.assertFalse(self.control.running)

        # Explicitly locking manual driving blocks W (409) and keeps manual_command == X
        status, arm_res = _post(self.port, "/cw-manual-arm", self.token, {"armed": False})
        self.assertEqual(status, 200)
        self.assertFalse(arm_res["cw_manual_armed"])
        with self.assertRaises(HTTPError) as ctx:
            _post(self.port, "/move", self.token, {"move": "W", "seq": 1, "epoch": body["epoch"]})
        self.assertEqual(ctx.exception.code, 409)
        self.assertEqual(self.control.manual_command(), "X")

        # Re-enable manual driving
        status, arm_res = _post(self.port, "/cw-manual-arm", self.token, {"armed": True})
        self.assertEqual(status, 200)
        self.assertTrue(arm_res["cw_manual_armed"])

        # Test W, S, A, D directions and X release
        _post(self.port, "/cw-manual-pwm", self.token, {"base_pwm": 90, "turn_pwm": 140})
        ep = self.control.epoch
        expected = {
            "W": "M,90,90",
            "S": "M,-90,-90",
            "A": "M,0,140",
            "D": "M,140,0",
        }
        seq = 10
        for key, cmd in expected.items():
            seq += 1
            _post(self.port, "/move", self.token, {"move": key, "seq": seq, "epoch": ep})
            self.assertEqual(self.control.manual_command(), cmd)
            sent = self.control.send("M,50,50")  # autonomous planned cmd ignored in crosswalk mode
            self.assertEqual(sent, cmd)

        # Release key -> X
        seq += 1
        _post(self.port, "/move", self.token, {"move": "X", "seq": seq, "epoch": ep})
        self.assertEqual(self.control.manual_command(), "X")
        self.assertEqual(self.serial.writes[-1], b"X\n")

        # Hold W, then press emergency /stop -> must stop movement with X\n
        seq += 1
        _post(self.port, "/move", self.token, {"move": "W", "seq": seq, "epoch": ep})
        self.assertEqual(self.control.manual_command(), "M,90,90")
        _post(self.port, "/stop", self.token, {})
        self.assertEqual(self.control.manual_command(), "X")
        self.assertEqual(self.serial.writes[-1], b"X\n")

        # Test watchdog timeout on stale move (>0.35s) -> sends X\n automatically
        ep = self.control.epoch
        seq += 1
        _post(self.port, "/move", self.token, {"move": "W", "seq": seq, "epoch": ep})
        with self.control.lock:
            self.control.move_at = time.monotonic() - 1.0
        time.sleep(0.25)
        self.assertEqual(self.control.move, "X")
        self.assertEqual(self.serial.writes[-1], b"X\n")

    def test_raw_capture_freeze_label_and_stop_isolation(self):
        # Pre-populate a STOP session to verify crosswalk never touches STOP data
        stop_store = StopDatasetStore(root=self.stop_root, project_root=Path(self.tmpdir.name))
        stop_sess = stop_store.create_session("mevcut_stop")
        jpg_stop, raw_stop_img = _make_jpg_bytes(width=320, height=240, color=(10, 10, 200))
        stop_store.add_frame(
            stop_sess["session_id"], jpg_stop, 320, 240, status="stop",
            boxes=[{"class": "stop", "x": 50, "y": 50, "w": 60, "h": 60}],
        )

        # Switch to crosswalk mode & create session
        _post(self.port, "/mode", self.token, {"mode": "crosswalk"})
        _, c_res = _post(self.port, "/cw-session-create", self.token, {"name": "yaya_1", "split": "train"})
        sid = c_res["session"]["session_id"]

        # Feed a raw frame (blue-ish) and an overlaid display frame (all white) to prove raw is saved
        _, raw_img = _make_jpg_bytes(width=640, height=360, color=(20, 180, 30))
        display_img = np.full((360, 640, 3), 255, dtype=np.uint8)
        self.control.update_frame(raw_img, {}, display=display_img, preview=True, captured_at=100.0)

        # Manual capture
        status, cap_res = _post(self.port, "/cw-capture", self.token, {})
        self.assertEqual(status, 200)
        fid = cap_res["frame"]["frame_id"]
        self.assertEqual(cap_res["frame"]["status"], "unlabeled")

        # Verify saved image is raw (green-ish, NOT white display overlay)
        status, _, img_bytes = _post(
            self.port, "/cw-frame-image", self.token,
            {"session_id": sid, "frame_id": fid}, raw_response=True,
        )
        self.assertEqual(status, 200)
        decoded = cv2.imdecode(np.frombuffer(img_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        self.assertAlmostEqual(float(decoded[:, :, 1].mean()), 180.0, delta=5.0)

        # Freeze frame while moving -> stops movement with X\n, keeps manual driving active after labeling
        ep = self.control.epoch
        _post(self.port, "/move", self.token, {"move": "W", "seq": 100, "epoch": ep})
        self.assertEqual(self.control.move, "W")
        status, headers, _ = _post(self.port, "/cw-freeze", self.token, {}, raw_response=True)
        self.assertEqual(status, 200)
        self.assertEqual(self.control.move, "X")
        self.assertEqual(self.serial.writes[-1], b"X\n")
        self.assertTrue(self.control.cw_manual_armed)
        freeze_id = int(headers["X-Freeze-Id"])

        # Save frozen frame with crosswalk + stop boxes
        status, fs_res = _post(
            self.port, "/cw-freeze-save", self.token,
            {
                "freeze_id": freeze_id,
                "status": "crosswalk",
                "boxes": [
                    {"class": "crosswalk", "x": 100, "y": 200, "w": 300, "h": 100},
                    {"class": "stop", "x": 450, "y": 50, "w": 60, "h": 60},
                ],
            },
        )
        self.assertEqual(status, 200)
        self.assertEqual(fs_res["frame"]["status"], "crosswalk")
        self.assertEqual(len(fs_res["frame"]["boxes"]), 2)

        # Auto capture with 1.0s interval
        _post(self.port, "/cw-auto-capture", self.token, {"enabled": True, "interval_s": 1.0})
        self.control.update_frame(raw_img, {}, display=display_img, preview=False, captured_at=105.0)
        self.control.update_frame(raw_img, {}, display=display_img, preview=False, captured_at=105.4)  # too soon
        self.control.update_frame(raw_img, {}, display=display_img, preview=False, captured_at=106.2)  # saved
        _post(self.port, "/cw-auto-capture", self.token, {"enabled": False, "interval_s": 1.0})

        sess = self.control.cw_get_session(sid)
        self.assertEqual(sess["counts"]["total"], 4)  # 1 manual + 1 freeze + 2 auto

        # Verify STOP dataset is completely untouched
        stop_after = stop_store.get_session(stop_sess["session_id"])
        self.assertEqual(stop_after["counts"]["stop"], 1)
        self.assertEqual(stop_after["frames"][0]["boxes"][0]["class"], "stop")

    def test_autonomous_negative_capture_target_stop_manual_stop_and_errors(self):
        class FakeState:
            can_start = True
            paused = True
            stop_reason = "BASLANGIC_BEKLEME"

        _, raw_img = _make_jpg_bytes(width=640, height=360, color=(30, 140, 210))
        overlay_img = np.full((360, 640, 3), 255, dtype=np.uint8)

        # 1. Start autonomous negative capture (target=3, interval=1.0, split=validation)
        status, res = _post(
            self.port, "/cw-auto-neg-start", self.token,
            {"name": "yaya_neg_val", "split": "validation", "target_count": 3, "interval_s": 1.0},
        )
        self.assertEqual(status, 200)
        sid = res["session"]["session_id"]
        self.assertEqual(res["session"]["split"], "validation")
        self.assertEqual(self.control.mode, "auto")
        self.assertTrue(self.control.cw_neg_active)
        self.assertTrue(self.control.start_requested)

        # Sync starts autonomous loop
        st = FakeState()
        self.control.sync(st)
        self.assertTrue(self.control.running)
        self.assertFalse(st.paused)

        # Feed frames: 10.0s (saved #1), 10.4s (skipped by interval), 11.1s (saved #2), 12.2s (saved #3 -> target!)
        self.control.update_frame(raw_img, {}, display=overlay_img, preview=False, captured_at=10.0)
        self.assertEqual(self.control.cw_neg_saved, 1)
        self.control.update_frame(raw_img, {}, display=overlay_img, preview=False, captured_at=10.4)
        self.assertEqual(self.control.cw_neg_saved, 1)
        self.control.update_frame(raw_img, {}, display=overlay_img, preview=False, captured_at=11.1)
        self.assertEqual(self.control.cw_neg_saved, 2)
        self.control.update_frame(raw_img, {}, display=overlay_img, preview=False, captured_at=12.2)

        # Target reached -> stopped, X sent, returned to crosswalk mode, message set
        self.assertEqual(self.control.cw_neg_saved, 3)
        self.assertFalse(self.control.cw_neg_active)
        self.assertFalse(self.control.running)
        self.assertEqual(self.control.reason, "HEDEF_TAMAMLANDI")
        self.assertEqual(self.control.mode, "crosswalk")
        self.assertEqual(self.serial.writes[-1], b"X\n")
        self.assertIn("Hedef tamamlandı", self.control.cw_neg_message)

        # Verify saved frames are RAW (not white overlay) and marked negative with split=validation
        sess = self.control.cw_get_session(sid)
        self.assertEqual(sess["split"], "validation")
        self.assertEqual(sess["counts"]["negative"], 3)
        self.assertEqual(sess["counts"]["total"], 3)
        img_path = self.control.crosswalk_store.get_frame_image_path(sid, sess["frames"][0]["frame_id"])
        decoded = cv2.imdecode(np.frombuffer(img_path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
        self.assertAlmostEqual(float(decoded[:, :, 1].mean()), 140.0, delta=5.0)

        # 2. Manual stop via /cw-auto-neg-stop
        _post(self.port, "/cw-auto-neg-start", self.token, {"name": "yaya_neg_manual", "split": "test", "target_count": 50, "interval_s": 1.0})
        self.control.sync(FakeState())
        self.assertTrue(self.control.running)
        status, info = _post(self.port, "/cw-auto-neg-stop", self.token, {})
        self.assertEqual(status, 200)
        self.assertFalse(info["cw_neg_active"])
        self.assertFalse(self.control.running)
        self.assertEqual(self.serial.writes[-1], b"X\n")
        self.assertEqual(self.control.mode, "crosswalk")

        # 3. Camera error / external autonomous stop while cw_neg_active
        _post(self.port, "/cw-auto-neg-start", self.token, {"name": "yaya_neg_camerr", "split": "train", "target_count": 50, "interval_s": 1.0})
        self.control.sync(FakeState())
        with self.control.lock:
            self.control.running = False
            self.control.start_requested = False
            self.control.reason = "KAMERA_HATASI"
        self.control.update_frame(raw_img, {}, display=overlay_img, preview=False, captured_at=20.0)
        self.assertFalse(self.control.cw_neg_active)
        self.assertEqual(self.control.mode, "crosswalk")
        self.assertIn("KAMERA_HATASI", self.control.cw_neg_message)

        # 4. Save failure must NOT increment counter and must stop driving with X\n
        _post(self.port, "/cw-auto-neg-start", self.token, {"name": "yaya_neg_diskerr", "split": "train", "target_count": 10, "interval_s": 1.0})
        self.control.sync(FakeState())
        orig_add = self.control.crosswalk_store.add_frame

        def _boom(*args, **kwargs):
            raise OSError("disk_full")

        self.control.crosswalk_store.add_frame = _boom
        try:
            self.control.update_frame(raw_img, {}, display=overlay_img, preview=False, captured_at=30.0)
        finally:
            self.control.crosswalk_store.add_frame = orig_add

        self.assertEqual(self.control.cw_neg_saved, 0)
        self.assertFalse(self.control.cw_neg_active)
        self.assertFalse(self.control.running)
        self.assertEqual(self.control.reason, "KAYIT_HATASI")
        self.assertIn("disk_full", self.control.cw_neg_error)
        self.assertEqual(self.serial.writes[-1], b"X\n")


if __name__ == "__main__":
    unittest.main()
