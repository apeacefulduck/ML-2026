import math
import torch
import torch.nn as nn

SR = 16000
CLIP_SEC = 1.5
NUM_SAMPLES = int(SR * CLIP_SEC)  # 24000
MIC_SOURCE = "alsa_input.usb-Sonix_Technology_Co.__Ltd._A4tech_FHD_1080P_PC_Camera_SN0001-02.mono-fallback"


def _hz_to_mel(hz):
    return 2595.0 * math.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel):
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def build_mel_filterbank(sr=SR, n_fft=512, n_mels=64, fmin=80.0, fmax=7600.0):
    n_freqs = n_fft // 2 + 1
    freqs = torch.linspace(0.0, sr / 2.0, n_freqs)
    mel_pts = torch.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2)
    hz_pts = torch.tensor([_mel_to_hz(m.item()) for m in mel_pts])

    fb = torch.zeros(n_freqs, n_mels)
    for i in range(n_mels):
        left, center, right = hz_pts[i], hz_pts[i + 1], hz_pts[i + 2]
        up = (freqs - left) / (center - left + 1e-8)
        down = (right - freqs) / (right - center + 1e-8)
        fb[:, i] = torch.clamp(torch.minimum(up, down), min=0.0)
    return fb


class WakeWordCNN(nn.Module):
    def __init__(self, n_mels=64, n_fft=512, hop_length=256):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.register_buffer("window", torch.hann_window(n_fft))
        self.register_buffer("mel_fb", build_mel_filterbank(SR, n_fft, n_mels))

        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
        )

    def wav_to_logmel(self, x):
        # x: (B, NUM_SAMPLES) float32 in [-1, 1]
        stft = torch.stft(
            x, n_fft=self.n_fft, hop_length=self.hop_length,
            win_length=self.n_fft, window=self.window, return_complex=True
        )
        power = stft.abs().pow(2)  # (B, n_freqs, T)
        mel = torch.matmul(power.transpose(1, 2), self.mel_fb).transpose(1, 2)  # (B, n_mels, T)
        return torch.log(mel + 1e-6)

    def forward(self, x, training_aug=False):
        spec = self.wav_to_logmel(x)  # (B, 64, T)
        if training_aug and self.training:
            # SpecAugment: hafif zaman ve frekans maskeleme
            B, F, T = spec.shape
            for b in range(B):
                if torch.rand(1).item() < 0.5:
                    f0 = torch.randint(0, F - 8, (1,)).item()
                    spec[b, f0:f0 + 6, :] = spec[b].mean()
                if torch.rand(1).item() < 0.5:
                    t0 = torch.randint(0, T - 10, (1,)).item()
                    spec[b, :, t0:t0 + 8] = spec[b].mean()
        return self.net(spec.unsqueeze(1)).squeeze(-1)
