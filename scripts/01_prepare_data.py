"""Entry point: prepare all four datasets.

Run AFTER you have manually downloaded the source datasets into data/*/ per
configs/datasets/*.yaml. See the README for links and expected layout.
"""
import sys
from pathlib import Path

# allow `python scripts/01_prepare_data.py` from the repo root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.prepare import prepare_all  # noqa: E402

if __name__ == "__main__":
    prepare_all()
