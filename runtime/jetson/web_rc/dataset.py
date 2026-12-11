"""Bounded, asynchronous raw dataset writer and completed-session archives."""
import csv
import json
import queue
import threading
import time
import zipfile
from datetime import datetime
from pathlib import Path

import cv2

class Dataset:
    def __init__(self, root, name, sample_fps=3):
        self.root = Path(root)
        self.session = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        self.folder = self.root / self.session
        self.folder.mkdir(parents=True)
        self.name = name[:80]
        self.queue = queue.Queue(maxsize=20)
        self.error = None
        self.count = 0
        self.dropped = 0
        self.next_sample = 0.0
        self.started = time.monotonic()
        self.active = True
        self.thread = threading.Thread(target=self._write, daemon=True)
        self.thread.start()

    def add(self, frame, command):
        now = time.monotonic()
        if not self.active:
            return
        sample = now >= self.next_sample
        if sample: self.next_sample = now + 1/3
        try:
            self.queue.put_nowait((frame.copy(), command, now-self.started, sample))
        except queue.Full:
            self.dropped += 1

    def finish(self):
        self.active = False
        self.queue.put(None)

    def _write(self):
        try:
            images = self.folder / 'raw' / self.session
            images.mkdir(parents=True)
            writer = None
            video_frames = 0
            with (self.folder / 'metadata.csv').open('w', newline='', encoding='utf-8') as f:
                out = csv.writer(f)
                out.writerow(['image', 'session', 'cmd', 'video_frame', 'timestamp_s'])
                while True:
                    item = self.queue.get()
                    if item is None:
                        break
                    frame, command, elapsed, sample = item
                    if writer is None:
                        h, w = frame.shape[:2]
                        writer = cv2.VideoWriter(str(self.folder / 'raw_video.avi'), cv2.VideoWriter_fourcc(*'MJPG'), 30.0, (w,h))
                        if not writer.isOpened(): raise RuntimeError('Video kaydı açılamadı')
                    writer.write(frame)
                    video_frames += 1
                    if not sample: continue
                    filename = f'frame_{self.count+1:06d}.jpg'
                    if not cv2.imwrite(str(images / filename), frame, [cv2.IMWRITE_JPEG_QUALITY,95]):
                        raise RuntimeError('Görüntü kaydedilemedi')
                    self.count += 1
                    out.writerow([filename, self.session, command, video_frames, round(elapsed,3)])
            if writer is not None: writer.release()
            (self.folder / 'session.json').write_text(json.dumps({'session_id':self.session,'name':self.name,'sample_fps':3,'saved_images':self.count,'video_frames':video_frames,'dropped_frames':self.dropped,'source':'web_manual_or_hand'}, ensure_ascii=False, indent=2), encoding='utf-8')
            temp = self.root / (self.session + '.zip.part')
            final = self.root / (self.session + '.zip')
            with zipfile.ZipFile(temp, 'w', compression=zipfile.ZIP_STORED) as z:
                for path in self.folder.rglob('*'):
                    if path.is_file(): z.write(path, Path(self.session) / path.relative_to(self.folder))
            temp.replace(final)
        except Exception as e:
            self.error = str(e)
            self.active = False
