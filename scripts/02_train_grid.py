"""Entry point: train all 60 cells of the 5 x 4 x 3 grid.

Resumable: writes state to outputs/train_state.json and skips cells whose
best.pt already exists. Safe to Ctrl-C and restart.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.train.run_grid import run_grid  # noqa: E402

if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--retry-failed", action="store_true")
    args = p.parse_args()

    if args.retry_failed:
        # passthrough — run_grid CLI handles it via its own parser; we re-use
        # by simply clearing failed-state via the module-level helper
        from src.train.run_grid import _load_state, _save_state
        st = _load_state()
        st["failed"] = {}
        _save_state(st)

    run_grid(epochs=args.epochs)
