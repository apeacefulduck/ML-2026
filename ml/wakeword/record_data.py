import argparse
import struct
import subprocess
import time
import wave
from pathlib import Path
from model import SR, CLIP_SEC, NUM_SAMPLES, MIC_SOURCE

def record_clip(out_path: Path):
    cmd = [
        "parecord", "-d", MIC_SOURCE,
        "--rate", str(SR), "--channels", "1", "--format=s16le", "--raw"
    ]
    n_bytes = NUM_SAMPLES * 2
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    buf = bytearray()
    while len(buf) < n_bytes:
        chunk = proc.stdout.read(n_bytes - len(buf))
        if not chunk:
            break
        buf.extend(chunk)
    proc.terminate()
    proc.wait()

    samples = struct.unpack(f"<{len(buf)//2}h", buf[: (len(buf)//2)*2])
    peak = max(abs(min(samples)), abs(max(samples))) if samples else 0

    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(buf[:n_bytes])
    return peak

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--label", choices=["kitkat", "other"], required=True)
    p.add_argument("--count", type=int, default=20)
    args = p.parse_args()

    out_dir = Path.home() / "ML-2026" / "data" / "wakeword" / args.label
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = len(list(out_dir.glob("*.wav")))

    print(f"'{args.label}' icin {args.count} adet {CLIP_SEC}s kayit alinacak.")
    for i in range(args.count):
        if args.label == "kitkat":
            input(f"[{i+1}/{args.count}] Enter'a bas ve hemen 'kitkat' de...")
        else:
            input(f"[{i+1}/{args.count}] Enter'a bas (sessizlik, gurultu veya baska kelimeler)...")
        fname = out_dir / f"{args.label}_{existing + i:04d}.wav"
        print("  Dinleniyor...", flush=True)
        peak = record_clip(fname)
        print(f"  Kaydedildi: {fname.name} (peak={peak})")
        time.sleep(0.1)

if __name__ == "__main__":
    main()
