"""Efficient Channel Attention (Wang et al. 2020, CVPR).

Removes SE's bottleneck MLP. After global average pooling, applies a
single 1D convolution of adaptive kernel size k across the channel
dimension, then sigmoids the result. k is chosen as a function of the
channel count: k = |log2(C)/gamma + b/gamma|, rounded to the nearest odd
integer.
"""
import math
import torch.nn as nn


class ECAAttention(nn.Module):
    def __init__(self, c1, gamma=2, b=1):
        super().__init__()
        self.c1 = c1
        t = int(abs((math.log(c1, 2) + b) / gamma))
        k = t if t % 2 else t + 1            # nearest odd
        k = max(3, k)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k,
                              padding=(k - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        if x.size(1) != self.c1:
            raise RuntimeError(
                f"ECAAttention configured for c1={self.c1} but got "
                f"{x.size(1)} input channels."
            )
        # x: (B, C, H, W)
        y = self.avg_pool(x)                             # (B, C, 1, 1)
        y = y.squeeze(-1).transpose(-1, -2)              # (B, 1, C)
        y = self.conv(y)                                 # (B, 1, C)
        y = y.transpose(-1, -2).unsqueeze(-1)            # (B, C, 1, 1)
        y = self.sigmoid(y)
        return x * y.expand_as(x)
