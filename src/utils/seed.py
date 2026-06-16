"""Deterministic seeding helper.

Notes:
- PyTorch is not fully deterministic on CUDA even with these flags; cuDNN
  convolution kernels can still introduce small non-determinism. Three
  seeds give us a sample of that noise rather than eliminating it.
- Ultralytics' own trainer also sets seeds based on its `seed` arg; we mirror
  that here for the data-prep / eval paths that don't go through the trainer.
"""
from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
