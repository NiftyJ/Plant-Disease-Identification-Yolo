"""Coordinate Attention (Hou et al. 2021, CVPR).

Direction-aware attention: factorizes 2D pooling into a height-pool and a
width-pool, runs them through a shared 1x1 conv, splits back, projects
each direction with a separate 1x1 conv + sigmoid, and multiplies into
the input along the H and W axes respectively.

Faithful to the reference implementation at github.com/houqb/CoordAttention.
"""
import torch
import torch.nn as nn


class _HSigmoid(nn.Module):
    def __init__(self, inplace=True):
        super().__init__()
        self.relu = nn.ReLU6(inplace=inplace)

    def forward(self, x):
        return self.relu(x + 3.0) / 6.0


class _HSwish(nn.Module):
    def __init__(self, inplace=True):
        super().__init__()
        self.sigmoid = _HSigmoid(inplace=inplace)

    def forward(self, x):
        return x * self.sigmoid(x)


class CoordAtt(nn.Module):
    def __init__(self, c1, c2=None, reduction=32):
        super().__init__()
        if c2 is None:
            c2 = c1
        self.c1 = c1
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        mip = max(8, c1 // reduction)
        self.conv1 = nn.Conv2d(c1, mip, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = _HSwish()
        self.conv_h = nn.Conv2d(mip, c2, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mip, c2, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        identity = x
        n, c, h, w = x.shape
        if c != self.c1:
            raise RuntimeError(
                f"CoordAtt configured for c1={self.c1} but got {c} input "
                f"channels."
            )

        x_h = self.pool_h(x)                     # (n, c, h, 1)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)  # (n, c, w, 1)

        y = torch.cat([x_h, x_w], dim=2)         # (n, c, h+w, 1)
        y = self.conv1(y)
        y = self.bn1(y)
        y = self.act(y)

        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)

        a_h = self.conv_h(x_h).sigmoid()         # (n, c2, h, 1)
        a_w = self.conv_w(x_w).sigmoid()         # (n, c2, 1, w)

        return identity * a_w * a_h
