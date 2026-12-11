"""Crosswalk image collection, multi-class bounding box annotation, and COCO/ZIP export storage."""
from datetime import datetime, timezone
import io
import json
import math
import os
from pathlib import Path
import re
import threading
import uuid
import zipfile


CROSSWALK_DATASET_ROOT = Path("/home/apeacefulduck/ML-2026/data/crosswalk")
PROJECT_ROOT = Path("/home/apeacefulduck/ML-2026")
VALID_STATUSES = ("unlabeled", "crosswalk", "stop", "negative", "skip")
VALID_SPLITS = ("train", "validation", "test")
VALID_CLASSES = ("crosswalk", "stop")
CLASS_TO_CAT_ID = {"crosswalk": 1, "stop": 2}
CATEGORIES = [
    {"id": 1, "name": "crosswalk", "supercategory": "road_marking"},
    {"id": 2, "name": "stop", "supercategory": "traffic_sign"},
]
MIN_BOX_SIZE_PX = 2.0
BOUND_EPS = 1e-4

SESSION_ID_RE = re.compile(r"^[0-9]{8}_[0-9]{6}_[0-9]{6}_[0-9a-f]{8}$")
FRAME_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,80}$")


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _validate_boxes(boxes, width: int, height: int):
    if boxes is None:
        return []
    if not isinstance(boxes, list):
        raise ValueError("boxes_must_be_list")
    validated = []
    w_lim = float(width)
    h_lim = float(height)
    for box in boxes:
        if not isinstance(box, dict):
            raise ValueError("invalid_box")
        cls_name = box.get("class", "crosswalk")
        if cls_name not in VALID_CLASSES:
            raise ValueError("invalid_class")
        try:
            raw_x = box["x"]
            raw_y = box["y"]
            raw_w = box["w"]
            raw_h = box["h"]
        except KeyError as exc:
            raise ValueError("invalid_box") from exc
        for val in (raw_x, raw_y, raw_w, raw_h):
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                raise ValueError("invalid_box")
        fx, fy, fw, fh = float(raw_x), float(raw_y), float(raw_w), float(raw_h)
        if fw <= 0.0 or fh <= 0.0:
            raise ValueError("zero_area_box")
        if fx < -BOUND_EPS or fy < -BOUND_EPS or (fx + fw) > w_lim + BOUND_EPS or (fy + fh) > h_lim + BOUND_EPS:
            raise ValueError("box_out_of_bounds")
        x1 = max(0.0, min(w_lim, fx))
        y1 = max(0.0, min(h_lim, fy))
        x2 = max(0.0, min(w_lim, fx + fw))
        y2 = max(0.0, min(h_lim, fy + fh))
        cw = round(x2 - x1, 2)
        ch = round(y2 - y1, 2)
        if cw < MIN_BOX_SIZE_PX or ch < MIN_BOX_SIZE_PX:
            raise ValueError("zero_area_box")
        validated.append({
            "class": cls_name,
            "x": round(x1, 2),
            "y": round(y1, 2),
            "w": cw,
            "h": ch,
        })
    return validated


def _compute_counts(frames):
    counts = {"total": len(frames), "crosswalk": 0, "stop": 0, "negative": 0, "skip": 0, "unlabeled": 0}
    for frame in frames:
        st = frame.get("status", "unlabeled")
        if st in counts:
            counts[st] += 1
    return counts


class CrosswalkDatasetStore:
    """Thread-safe manager for crosswalk capture sessions, multi-class boxes, and COCO/ZIP export."""

    def __init__(self, root: Path = CROSSWALK_DATASET_ROOT, project_root: Path = PROJECT_ROOT):
        self.root = Path(root)
        self.project_root = Path(project_root)
        self.sessions_dir = self.root / "sessions"
        self.lock = threading.RLock()

    def _session_dir(self, session_id: str) -> Path:
        if not isinstance(session_id, str) or not SESSION_ID_RE.fullmatch(session_id):
            raise ValueError("invalid_session_id")
        return self.sessions_dir / session_id

    def _load_session_unlocked(self, session_id: str):
        sdir = self._session_dir(session_id)
        meta_path = sdir / "annotations.json"
        if not meta_path.is_file():
            raise FileNotFoundError("session_not_found")
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        if data.get("split") not in VALID_SPLITS:
            data["split"] = "train"
        return sdir, meta_path, data

    def _save_session_unlocked(self, meta_path: Path, data: dict) -> None:
        data["updated_at"] = datetime.now(timezone.utc).isoformat()
        _atomic_write_text(meta_path, json.dumps(data, ensure_ascii=False, indent=2))

    def create_session(self, name: str, split: str = "train") -> dict:
        if split not in VALID_SPLITS:
            raise ValueError("invalid_split")
        clean_name = str(name or "").strip()[:80] or "yaya_gecidi_oturum"
        now_utc = datetime.now(timezone.utc).isoformat()
        session_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f") + "_" + uuid.uuid4().hex[:8]
        with self.lock:
            sdir = self.sessions_dir / session_id
            raw_dir = sdir / "raw"
            raw_dir.mkdir(parents=True, exist_ok=False)
            data = {
                "session_id": session_id,
                "name": clean_name,
                "split": split,
                "created_at": now_utc,
                "updated_at": now_utc,
                "frames": [],
            }
            _atomic_write_text(sdir / "annotations.json", json.dumps(data, ensure_ascii=False, indent=2))
            return {
                "session_id": session_id,
                "name": clean_name,
                "split": split,
                "created_at": now_utc,
                "updated_at": now_utc,
                "counts": _compute_counts([]),
            }

    def list_sessions(self) -> list:
        with self.lock:
            if not self.sessions_dir.is_dir():
                return []
            items = []
            for p in sorted(self.sessions_dir.iterdir(), reverse=True):
                if not p.is_dir() or not SESSION_ID_RE.fullmatch(p.name):
                    continue
                meta_path = p / "annotations.json"
                if not meta_path.is_file():
                    continue
                try:
                    data = json.loads(meta_path.read_text(encoding="utf-8"))
                except Exception:
                    continue
                split = data.get("split", "train")
                if split not in VALID_SPLITS:
                    split = "train"
                items.append({
                    "session_id": data.get("session_id", p.name),
                    "name": data.get("name", p.name),
                    "split": split,
                    "created_at": data.get("created_at"),
                    "updated_at": data.get("updated_at"),
                    "counts": _compute_counts(data.get("frames", [])),
                })
            return items

    def get_session(self, session_id: str) -> dict:
        with self.lock:
            _, _, data = self._load_session_unlocked(session_id)
            out = dict(data)
            out["counts"] = _compute_counts(data.get("frames", []))
            return out

    def add_frame(
        self,
        session_id: str,
        jpg_bytes: bytes,
        width: int,
        height: int,
        status: str = "unlabeled",
        boxes=None,
        captured_at: str = None,
    ) -> dict:
        if not jpg_bytes:
            raise ValueError("empty_image")
        if isinstance(width, bool) or isinstance(height, bool) or int(width) <= 0 or int(height) <= 0:
            raise ValueError("invalid_dimensions")
        w_int, h_int = int(width), int(height)
        if status not in VALID_STATUSES:
            raise ValueError("invalid_status")
        validated_boxes = _validate_boxes(boxes, w_int, h_int)
        if status == "crosswalk":
            if not any(b["class"] == "crosswalk" for b in validated_boxes):
                raise ValueError("crosswalk_requires_box")
        elif status == "stop":
            if not any(b["class"] == "stop" for b in validated_boxes) or any(b["class"] == "crosswalk" for b in validated_boxes):
                raise ValueError("stop_requires_stop_box_only")
        elif len(validated_boxes) > 0:
            raise ValueError("boxes_not_allowed_for_status")

        with self.lock:
            sdir, meta_path, data = self._load_session_unlocked(session_id)
            raw_dir = sdir / "raw"
            raw_dir.mkdir(parents=True, exist_ok=True)
            seq_num = len(data["frames"]) + 1
            frame_id = f"cw_{seq_num:05d}_{uuid.uuid4().hex[:8]}"
            filename = f"{frame_id}.jpg"
            img_path = raw_dir / filename
            with img_path.open("xb") as f:
                f.write(jpg_bytes)
                f.flush()
                os.fsync(f.fileno())
            try:
                rel_path = img_path.relative_to(self.project_root).as_posix()
            except ValueError:
                rel_path = img_path.relative_to(sdir).as_posix()

            now_utc = captured_at or datetime.now(timezone.utc).isoformat()
            record = {
                "frame_id": frame_id,
                "filename": filename,
                "image_relpath": rel_path,
                "session_id": session_id,
                "split": data.get("split", "train"),
                "captured_at": now_utc,
                "width": w_int,
                "height": h_int,
                "status": status,
                "boxes": validated_boxes,
            }
            data["frames"].append(record)
            try:
                self._save_session_unlocked(meta_path, data)
            except Exception:
                data["frames"].pop()
                img_path.unlink(missing_ok=True)
                raise
            return dict(record)

    def update_annotation(
        self,
        session_id: str,
        frame_id: str,
        status: str,
        boxes=None,
        clear_boxes: bool = False,
    ) -> dict:
        if not isinstance(frame_id, str) or not FRAME_ID_RE.fullmatch(frame_id):
            raise ValueError("invalid_frame_id")
        if status not in VALID_STATUSES:
            raise ValueError("invalid_status")

        with self.lock:
            _, meta_path, data = self._load_session_unlocked(session_id)
            target = None
            for frame in data["frames"]:
                if frame.get("frame_id") == frame_id:
                    target = frame
                    break
            if target is None:
                raise FileNotFoundError("frame_not_found")

            w_int = int(target["width"])
            h_int = int(target["height"])
            validated_boxes = _validate_boxes(boxes, w_int, h_int)

            if status == "crosswalk":
                if not any(b["class"] == "crosswalk" for b in validated_boxes):
                    raise ValueError("crosswalk_requires_box")
            elif status == "stop":
                if not any(b["class"] == "stop" for b in validated_boxes) or any(b["class"] == "crosswalk" for b in validated_boxes):
                    raise ValueError("stop_requires_stop_box_only")
            else:
                if len(validated_boxes) > 0:
                    raise ValueError("boxes_not_allowed_for_status")
                if len(target.get("boxes", [])) > 0 and not clear_boxes:
                    raise ValueError("existing_boxes_require_confirmation")

            target["status"] = status
            target["boxes"] = validated_boxes
            target["annotated_at"] = datetime.now(timezone.utc).isoformat()
            self._save_session_unlocked(meta_path, data)
            return dict(target)

    def bulk_update_status(
        self,
        session_id: str,
        frame_ids: list,
        status: str,
        clear_boxes: bool = False,
    ) -> dict:
        if status not in ("negative", "skip", "unlabeled"):
            raise ValueError("invalid_bulk_status")
        if not isinstance(frame_ids, list) or not frame_ids:
            raise ValueError("empty_frame_ids")
        id_set = set()
        for fid in frame_ids:
            if not isinstance(fid, str) or not FRAME_ID_RE.fullmatch(fid):
                raise ValueError("invalid_frame_id")
            id_set.add(fid)

        with self.lock:
            _, meta_path, data = self._load_session_unlocked(session_id)
            matched = [f for f in data["frames"] if f.get("frame_id") in id_set]
            if not matched:
                raise FileNotFoundError("frame_not_found")
            if not clear_boxes and any(len(f.get("boxes", [])) > 0 for f in matched):
                raise ValueError("existing_boxes_require_confirmation")
            now_utc = datetime.now(timezone.utc).isoformat()
            for f in matched:
                f["status"] = status
                f["boxes"] = []
                f["annotated_at"] = now_utc
            self._save_session_unlocked(meta_path, data)
            return {"updated": len(matched), "counts": _compute_counts(data["frames"])}

    def get_frame_image_path(self, session_id: str, frame_id: str) -> Path:
        if not isinstance(frame_id, str) or not FRAME_ID_RE.fullmatch(frame_id):
            raise ValueError("invalid_frame_id")
        with self.lock:
            sdir, _, data = self._load_session_unlocked(session_id)
            for frame in data["frames"]:
                if frame.get("frame_id") == frame_id:
                    img_path = (sdir / "raw" / Path(frame["filename"]).name).resolve()
                    if not img_path.is_file():
                        raise FileNotFoundError("image_not_found")
                    return img_path
            raise FileNotFoundError("frame_not_found")

    def build_coco_export(self, session_ids=None, split_filter=None):
        """Build COCO-compatible dict including ONLY `crosswalk` and `negative` frames."""
        if split_filter is not None and split_filter not in VALID_SPLITS:
            raise ValueError("invalid_split")
        with self.lock:
            if session_ids is None:
                sids = [
                    s["session_id"]
                    for s in self.list_sessions()
                    if split_filter is None or s.get("split") == split_filter
                ]
                sids.reverse()  # chronological order
            else:
                sids = list(session_ids)

            images = []
            annotations = []
            image_files = []
            img_id = 1
            ann_id = 1
            split_counts = {sp: 0 for sp in VALID_SPLITS}

            for sid in sids:
                sdir, _, data = self._load_session_unlocked(sid)
                sname = data.get("name", sid)
                split = data.get("split", "train")
                if split_filter is not None and split != split_filter:
                    continue
                for frame in data.get("frames", []):
                    st = frame.get("status", "unlabeled")
                    if st not in ("crosswalk", "stop", "negative"):
                        continue
                    fname = Path(frame["filename"]).name
                    disk_path = (sdir / "raw" / fname).resolve()
                    arc_name = f"images/{split}/{sid}/{fname}"
                    images.append({
                        "id": img_id,
                        "file_name": arc_name,
                        "width": int(frame["width"]),
                        "height": int(frame["height"]),
                        "session_id": sid,
                        "session_name": sname,
                        "split": split,
                        "status": st,
                        "captured_at": frame.get("captured_at"),
                    })
                    image_files.append((arc_name, disk_path))
                    split_counts[split] = split_counts.get(split, 0) + 1
                    if st in ("crosswalk", "stop"):
                        for box in frame.get("boxes", []):
                            cls_name = box.get("class", "crosswalk")
                            cat_id = CLASS_TO_CAT_ID.get(cls_name, 1)
                            bw = float(box["w"])
                            bh = float(box["h"])
                            annotations.append({
                                "id": ann_id,
                                "image_id": img_id,
                                "category_id": cat_id,
                                "bbox": [float(box["x"]), float(box["y"]), bw, bh],
                                "area": round(bw * bh, 2),
                                "iscrowd": 0,
                                "session_id": sid,
                                "split": split,
                            })
                            ann_id += 1
                    img_id += 1

            coco = {
                "info": {
                    "description": "Otonom RC Arac Yaya Gecidi Veri Kumesi",
                    "version": "1.0",
                    "split_filter": split_filter or "all",
                    "split_image_counts": split_counts,
                    "date_created": datetime.now(timezone.utc).isoformat(),
                },
                "categories": [dict(c) for c in CATEGORIES],
                "images": images,
                "annotations": annotations,
            }
            return coco, image_files

    def build_session_zip_bytes(self, session_id: str) -> bytes:
        with self.lock:
            sdir, _, data = self._load_session_unlocked(session_id)
            split = data.get("split", "train")
            coco, _ = self.build_coco_export(session_ids=[session_id])
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
                zf.writestr("annotations.json", json.dumps(data, ensure_ascii=False, indent=2))
                zf.writestr("coco_annotations.json", json.dumps(coco, ensure_ascii=False, indent=2))
                for frame in data.get("frames", []):
                    fname = Path(frame["filename"]).name
                    disk_path = (sdir / "raw" / fname).resolve()
                    if disk_path.is_file():
                        zf.write(disk_path, f"images/{split}/{session_id}/{fname}")
            return buf.getvalue()

    def build_all_coco_zip_bytes(self, split_filter=None) -> bytes:
        if split_filter is not None and split_filter not in VALID_SPLITS:
            raise ValueError("invalid_split")
        with self.lock:
            coco, image_files = self.build_coco_export(session_ids=None, split_filter=split_filter)
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
                zf.writestr("coco_annotations.json", json.dumps(coco, ensure_ascii=False, indent=2))
                if split_filter is None:
                    for sp in VALID_SPLITS:
                        sp_coco, _ = self.build_coco_export(session_ids=None, split_filter=sp)
                        zf.writestr(f"coco_{sp}.json", json.dumps(sp_coco, ensure_ascii=False, indent=2))
                for arc_name, disk_path in image_files:
                    if disk_path.is_file():
                        zf.write(disk_path, arc_name)
            return buf.getvalue()
