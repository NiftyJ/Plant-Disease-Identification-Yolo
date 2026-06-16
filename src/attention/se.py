"""Squeeze-and-Excitation attention (Hu et al. 2018, CVPR).

Global-average-pool the spatial dimensions to a per-channel descriptor,
pass through a 2-layer bottleneck MLP, sigmoid, and rescale every spatial
position of each channel. Pure channel attention: discards spatial info.
"""
import torch.nn as nn


class SEAttention(nn.Module):
    def __init__(self, c1, reduction=16):
        super().__init__()
        self.c1 = c1
        hidden = max(1, c1 // reduction)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(c1, hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, c1, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _, _ = x.shape
        if c != self.c1:
            raise RuntimeError(
                f"SEAttention configured for c1={self.c1} but got {c} input "
                f"channels. Check the c1 arg in your model YAML against the "
                f"actual upstream channel count at the insertion point."
            )
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)
