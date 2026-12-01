"""From-scratch CNN architecture for lane target-point (x, y) regression."""

from __future__ import annotations

import torch
import torch.nn as nn


class LaneCNN(nn.Module):
    """Lightweight from-scratch CNN predicting normalized (x, y) and optional validity logit."""

    def __init__(self, dropout: float = 0.2, predict_validity: bool = False) -> None:
        super().__init__()
        self.predict_validity = predict_validity
        out_dim = 3 if predict_validity else 2
        self.features = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=3, padding=1),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(24, 36, kernel_size=3, padding=1),
            nn.BatchNorm2d(36),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(36, 48, kernel_size=3, padding=1),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(48, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((3, 5)),
        )
        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 3 * 5, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.regressor(x)
