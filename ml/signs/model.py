"""From-scratch single-scale anchor-free SignCNN (stride=8) for traffic sign detection."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


def _conv_bn_relu(
    in_ch: int,
    out_ch: int,
    stride: int = 1,
    dilation: int = 1,
) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(
            in_ch,
            out_ch,
            kernel_size=3,
            stride=stride,
            padding=dilation,
            dilation=dilation,
            bias=False,
        ),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class SignCNN(nn.Module):
    """Lightweight from-scratch anchor-free detector on a single stride-8 grid.

    For 384x216 RGB input -> 48x27 grid cells (each cell covers 8x8 input pixels).
    Outputs:
      - obj: [B, 1, H/8, W/8]           objectness logit
      - box: [B, 4, H/8, W/8]           raw (l, t, r, b) distances in stride units
      - cls: [B, num_classes, H/8, W/8] per-class logits (scalable to stop + crosswalk)
    """

    def __init__(self, num_classes: int = 1, base_channels: int = 24) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.base_channels = int(base_channels)
        self.stride = 8

        c1 = base_channels          # 24
        c2 = base_channels * 2      # 48
        c3 = base_channels * 4      # 96
        c4 = base_channels * 5      # 120

        self.backbone = nn.Sequential(
            # Stage 1: stride 2 (384x216 -> 192x108)
            _conv_bn_relu(3, c1, stride=2),
            _conv_bn_relu(c1, c1, stride=1),
            # Stage 2: stride 4 (192x108 -> 96x54)
            _conv_bn_relu(c1, c2, stride=2),
            _conv_bn_relu(c2, c2, stride=1),
            # Stage 3: stride 8 (96x54 -> 48x27)
            _conv_bn_relu(c2, c3, stride=2),
            _conv_bn_relu(c3, c3, stride=1),
            # Context block at stride 8 (dilation=2 expands receptive field for full sign)
            _conv_bn_relu(c3, c4, stride=1),
            _conv_bn_relu(c4, c4, stride=1, dilation=2),
            _conv_bn_relu(c4, c4, stride=1),
        )

        self.obj_head = nn.Conv2d(c4, 1, kernel_size=1)
        self.box_head = nn.Conv2d(c4, 4, kernel_size=1)
        self.cls_head = nn.Conv2d(c4, self.num_classes, kernel_size=1)

        self._init_heads()

    def _init_heads(self) -> None:
        # Prior probability pi=0.01 for objectness prevents early negative-dominated loss spike
        prior_prob = 0.01
        bias_val = -math.log((1.0 - prior_prob) / prior_prob)
        nn.init.constant_(self.obj_head.bias, bias_val)
        nn.init.normal_(self.obj_head.weight, mean=0.0, std=0.01)
        nn.init.normal_(self.box_head.weight, mean=0.0, std=0.01)
        nn.init.constant_(self.box_head.bias, 1.5)
        nn.init.normal_(self.cls_head.weight, mean=0.0, std=0.01)
        nn.init.constant_(self.cls_head.bias, 0.0)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        feat = self.backbone(x)
        return {
            "obj": self.obj_head(feat),
            "box": self.box_head(feat),
            "cls": self.cls_head(feat),
        }

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
