"""Copy completed dataset archives to a mounted Windows share."""
import hashlib
import os
import shutil
import time
from pathlib import Path

SOURCE = Path('/home/apeacefulduck/ML-2026/data/web_datasets')
DEST = Path(os.environ.get('RC_SHARE_MOUNT', '/mnt/rc-veriseti'))

def digest(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''): h.update(block)
    return h.hexdigest()

def copy_one(src, dest):
    final = dest / src.name
    if final.exists():
        if final.stat().st_size == src.stat().st_size and digest(final) == digest(src): return 'exists'
        raise RuntimeError(f'Hedefte farklı dosya var: {final.name}')
    tmp = dest / (src.name + '.part')
    with src.open('rb') as inp, tmp.open('wb') as out:
        shutil.copyfileobj(inp, out, 1024 * 1024)
        out.flush()
        os.fsync(out.fileno())
    if digest(src) != digest(tmp): raise RuntimeError('Aktarım doğrulaması başarısız')
    os.replace(tmp, final)
    return 'copied'

def main():
    verified = {}
    while True:
        try:
            with os.scandir(DEST):  # Enter the directory to trigger systemd automount.
                pass
        except OSError:
            time.sleep(30)
            continue
        if os.path.ismount(DEST):
            for src in sorted(SOURCE.glob('*.zip')):
                try:
                    target = DEST / src.name
                    source_stat = src.stat()
                    signature = (source_stat.st_size, source_stat.st_mtime_ns)
                    target_stat = target.stat() if target.exists() else None
                    if target_stat and verified.get(src.name) == (signature, target_stat.st_size, target_stat.st_mtime_ns):
                        continue
                    result = copy_one(src, DEST)
                    target_stat = target.stat()
                    verified[src.name] = (signature, target_stat.st_size, target_stat.st_mtime_ns)
                    print(src.name, result, flush=True)
                except (OSError, RuntimeError) as exc: print(f'Aktarım bekliyor: {exc}', flush=True)
        time.sleep(30)

if __name__ == '__main__': main()
