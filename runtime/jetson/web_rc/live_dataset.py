"""Live session storage. Completed archives are published atomically for transfer."""
import csv
import json
import os
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path

FIELDS = ['image_path', 'session_id', 'x', 'y', 'width', 'height', 'status']

class LiveDataset:
    def __init__(self, root, name):
        self.root = Path(root)
        self.session = datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '_' + uuid.uuid4().hex[:8]
        self.folder = self.root / self.session
        self.images = self.folder / 'raw' / self.session
        self.images.mkdir(parents=True, exist_ok=False)
        self.name = str(name)[:80]
        self.started = datetime.now(timezone.utc).isoformat()
        self.rows = []
        self.active = True
        self._write_meta()

    def _atomic(self, path, data):
        tmp = path.with_name(path.name + '.tmp')
        with tmp.open('w', encoding='utf-8', newline='') as f:
            f.write(data); f.flush(); os.fsync(f.fileno())
        os.replace(tmp, path)

    def _write_meta(self):
        import io
        f = io.StringIO(newline='')
        w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader(); w.writerows(self.rows)
        self._atomic(self.folder / 'etiketler.csv', f.getvalue())
        self._atomic(self.folder / 'session.json', json.dumps({'session_id': self.session, 'name': self.name, 'started_at': self.started, 'active': self.active, 'total': len(self.rows), 'ok': sum(r['status']=='ok' for r in self.rows), 'no_target': sum(r['status']=='no_target' for r in self.rows)}, ensure_ascii=False, indent=2))

    def add(self, jpg, width, height, status, x=None, y=None):
        if not self.active or status not in ('ok','no_target'): raise ValueError('session')
        if status == 'ok':
            if not isinstance(x, int) or isinstance(x, bool) or not isinstance(y, int) or isinstance(y, bool) or not (0 <= x < width and 0 <= y < height): raise ValueError('coordinates')
        else: x = y = -1
        filename = uuid.uuid4().hex + '.jpg'
        path = self.images / filename
        with path.open('xb') as f:
            f.write(jpg); f.flush(); os.fsync(f.fileno())
        # Project-relative path, usable by the existing splitter from ~/ML-2026.
        try: image_path = path.relative_to(Path('/home/apeacefulduck/ML-2026')).as_posix()
        except ValueError: image_path = str(path)
        row = dict(image_path=image_path, session_id=self.session, x=x, y=y, width=width, height=height, status=status)
        self.rows.append(row)
        try: self._write_meta()
        except Exception:
            self.rows.pop(); path.unlink(missing_ok=True); raise
        return row

    def undo(self):
        if not self.active or not self.rows: raise ValueError('empty')
        row = self.rows.pop()
        try: self._write_meta()
        except Exception: self.rows.append(row); raise
        (self.images / Path(row['image_path']).name).unlink(missing_ok=True)
        return row

    def finish(self):
        if not self.active: raise ValueError('session')
        self.active = False
        self._write_meta()
        tmp = self.root / (self.session + '.zip.part')
        final = self.root / (self.session + '.zip')
        with zipfile.ZipFile(tmp, 'w', compression=zipfile.ZIP_STORED) as z:
            for p in self.folder.rglob('*'):
                if p.is_file() and not p.name.endswith('.tmp'): z.write(p, Path(self.session) / p.relative_to(self.folder))
        os.replace(tmp, final)
