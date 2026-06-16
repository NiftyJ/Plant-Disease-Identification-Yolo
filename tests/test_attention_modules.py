"""Shape/dtype sanity checks for the four attention modules.

Run: pytest tests/ -q
or:  python tests/test_attention_modules.py
"""
import sys
from pathlib import Path

# Allow `python tests/test_attention_modules.py` from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from src.attention import SEAttention, ECAAttention, CBAM, CoordAtt


def _check(module, c=64, h=20, w=20):
    x = torch.randn(2, c, h, w)
    y = module(x)
    assert y.shape == x.shape, f"{module.__class__.__name__}: {y.shape} != {x.shape}"
    assert y.dtype == x.dtype
    return True


def test_se():
    assert _check(SEAttention(64, reduction=16))


def test_eca():
    assert _check(ECAAttention(64))


def test_cbam():
    assert _check(CBAM(64, reduction=16, kernel_size=7))


def test_ca():
    assert _check(CoordAtt(64, c2=64, reduction=32))


def test_ca_non_square():
    x = torch.randn(1, 128, 13, 17)
    y = CoordAtt(128, c2=128, reduction=32)(x)
    assert y.shape == x.shape


def test_large_channel_eca_kernel_is_odd():
    """ECA's adaptive kernel must be odd to satisfy 'same' padding."""
    for c in (16, 32, 64, 128, 256, 512, 1024):
        m = ECAAttention(c)
        k = m.conv.kernel_size[0]
        assert k % 2 == 1, f"c={c} produced even kernel {k}"


if __name__ == "__main__":
    for name in [
        "test_se", "test_eca", "test_cbam",
        "test_ca", "test_ca_non_square",
        "test_large_channel_eca_kernel_is_odd",
    ]:
        globals()[name]()
        print(f"{name} OK")
    print("\nAll attention-module sanity checks passed.")
