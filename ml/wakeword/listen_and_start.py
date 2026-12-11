import subprocess
import sys
from pathlib import Path
import numpy as np
import torch
from model import SR, NUM_SAMPLES, MIC_SOURCE, WakeWordCNN

STEP_SAMPLES = int(SR * 0.25)  # 0.25s kaydirma
THRESHOLD = 0.80
CONSECUTIVE_HITS = 2
RMS_MIN = 0.008  # Sessizlikte bosuna model calistirma

def main():
    root = Path.home() / "ML-2026"
    ckpt = root / "checkpoints" / "wakeword_kitkat.pt"
    target_script = root / "runtime" / "jetson" / "lane_autonomous.py"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = WakeWordCNN().to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()

    cmd = [
        "parecord", "-d", MIC_SOURCE,
        "--rate", str(SR), "--channels", "1", "--format=s16le", "--raw"
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    ring = np.zeros(NUM_SAMPLES, dtype=np.float32)
    hits = 0

    print("Dinleniyor... ('kitkat' dediginde otonom surus baslayacak)")
    try:
        chunk_bytes = STEP_SAMPLES * 2
        while True:
            raw = proc.stdout.read(chunk_bytes)
            if len(raw) < chunk_bytes:
                break
            chunk = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            ring = np.concatenate([ring[STEP_SAMPLES:], chunk])

            rms = float(np.sqrt(np.mean(ring ** 2)))
            if rms < RMS_MIN:
                hits = 0
                continue

            with torch.no_grad():
                x = torch.from_numpy(ring).unsqueeze(0).to(device)
                prob = torch.sigmoid(model(x)).item()

            if prob >= THRESHOLD:
                hits += 1
                print(f"  [Eslesme {hits}/{CONSECUTIVE_HITS}] guven={prob:.2f}")
                if hits >= CONSECUTIVE_HITS:
                    print("\n>>> KITKAT ALGILANDI! Otonom surus baslatiliyor... <<<")
                    break
            else:
                hits = 0
    finally:
        proc.terminate()
        proc.wait()

    # Mikrofonu kapattiktan sonra otonom surusu baslat
    subprocess.run([sys.executable, str(target_script)], cwd=str(root))

if __name__ == "__main__":
    main()
