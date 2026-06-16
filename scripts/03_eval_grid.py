"""Entry point: run all 240 cells of the cross-dataset evaluation grid.

Resumable: writes state to outputs/eval_state.json and skips cells whose
per-cell JSON already exists in outputs/eval/.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.eval.transfer_grid import run_eval_grid  # noqa: E402

if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--retry-failed", action="store_true")
    args = p.parse_args()

    if args.retry_failed:
        from src.eval.transfer_grid import _load_state, _save_state
        st = _load_state()
        st["failed"] = {}
        _save_state(st)

    run_eval_grid()
