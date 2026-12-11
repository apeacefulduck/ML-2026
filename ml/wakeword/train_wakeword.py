import random
import wave
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from model import NUM_SAMPLES, WakeWordCNN

class WakeDataset(Dataset):
    def __init__(self, items, augment=False):
        self.items = items  # list of (tensor_wav, label)
        self.augment = augment

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        wav, label = self.items[idx]
        w = wav.clone()
        if self.augment:
            # Zaman kaydirma
            shift = random.randint(-2400, 2400)
            w = torch.roll(w, shifts=shift)
            # Ses seviyesi olcekleme
            gain = random.uniform(0.6, 1.4)
            w = torch.clamp(w * gain, -1.0, 1.0)
            # Hafif arka plan gurultusu
            if random.random() < 0.7:
                w = torch.clamp(w + torch.randn_like(w) * random.uniform(0.001, 0.015), -1.0, 1.0)
        return w, torch.tensor(label, dtype=torch.float32)

def load_wav(path: Path):
    with wave.open(str(path), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if len(arr) < NUM_SAMPLES:
        arr = np.pad(arr, (0, NUM_SAMPLES - len(arr)))
    else:
        arr = arr[:NUM_SAMPLES]
    return torch.from_numpy(arr)

def main():
    base = Path.home() / "ML-2026" / "data" / "wakeword"
    pos = [(load_wav(p), 1.0) for p in sorted((base / "kitkat").glob("*.wav"))]
    neg = [(load_wav(p), 0.0) for p in sorted((base / "other").glob("*.wav"))]
    print(f"Yuklenen veri -> kitkat: {len(pos)}, other: {len(neg)}")
    assert len(pos) >= 5 and len(neg) >= 5, "En az 5'er kayit gerekli!"

    all_data = pos + neg
    random.seed(42)
    random.shuffle(all_data)
    split = max(2, int(0.8 * len(all_data)))
    train_ds = WakeDataset(all_data[:split], augment=True)
    val_ds = WakeDataset(all_data[split:], augment=False)

    train_dl = DataLoader(train_ds, batch_size=8, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=8)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = WakeWordCNN().to(device)
    pos_weight = torch.tensor([len(neg) / max(1, len(pos))], device=device)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    best_acc = 0.0
    ckpt_path = Path.home() / "ML-2026" / "checkpoints" / "wakeword_kitkat.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, 36):
        model.train()
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = crit(model(x, training_aug=True), y)
            loss.backward()
            opt.step()

        model.eval()
        correct = total = 0
        with torch.no_grad():
            for x, y in val_dl:
                x, y = x.to(device), y.to(device)
                preds = (torch.sigmoid(model(x)) > 0.5).float()
                correct += (preds == y).sum().item()
                total += len(y)
        acc = correct / max(1, total)
        if acc >= best_acc:
            best_acc = acc
            torch.save(model.state_dict(), ckpt_path)
        if epoch % 5 == 0 or epoch == 35:
            print(f"Epoch {epoch:02d} | Val Acc: {acc*100:.1f}% (Best: {best_acc*100:.1f}%)")

    print(f"Model kaydedildi: {ckpt_path}")

if __name__ == "__main__":
    main()
