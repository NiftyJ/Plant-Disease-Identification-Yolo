"""Convolutional Block Attention Module (Woo et al. 2018, ECCV).

Two sequential sub-modules:
  - channel attention: parallel avg+max pool over (H,W), shared 2-layer MLP,
    sum, sigmoid -> per-channel weight
  - spatial attention: collapse channel via avg+max, concat to (B,2,H,W),
    7x7 conv, sigmoid -> per-position weight
"""
import torch
import torch.nn as nn


class _ChannelAttention(nn.Module):
    def __init__(self, c1, reduction=16):
        super().__init__()
        hidden = max(1, c1 // reduction)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(c1, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, c1, 1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg = self.mlp(self.avg_pool(x))
        mx = self.mlp(self.max_pool(x))
        return self.sigmoid(avg + mx)


class _SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg = torch.mean(x, dim=1, keepdim=True)
        mx, _ = torch.max(x, dim=1, keepdim=True)
        y = torch.cat([avg, mx], dim=1)
        return self.sigmoid(self.conv(y))


class CBAM(nn.Module):
    def __init__(self, c1, reduction=16, kernel_size=7):
        super().__init__()
        self.c1 = c1
        self.ca = _ChannelAttention(c1, reduction)
        self.sa = _SpatialAttention(kernel_size)

    def forward(self, x):
        if x.size(1) != self.c1:
            raise RuntimeError(
                f"CBAM configured for c1={self.c1} but got "
                f"{x.size(1)} input channels."
            )
        x = x * self.ca(x)
        x = x * self.sa(x)
        return x
