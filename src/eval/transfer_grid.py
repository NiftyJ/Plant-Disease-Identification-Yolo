"""Drive the 5 x 4 x 4 x 3 = 240-cell evaluation grid.

State is persisted to outputs/eval_state.json; each completed cell also
writes a per-cell JSON under outputs/eval/ for downstream analysis.
"""
from __future__ import annotations

import json
import time
import traceback

from src.eval.eval_one import eval_cell, write_result_json
from src.train.run_grid import is_dataset_ready
from src.utils.paths import (
    EVAL_DIR,
    OUTPUTS_DIR,
    EvalCell,
    all_eval_cells,
    variant_best_weights,
    TrainCell,
)

STATE_PATH = OUTPUTS_DIR / "eval_state.json"


def _load_state() -> dict:
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text())
    return {"completed": [], "failed": {}}


def _save_state(state: dict) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=2, sort_keys=True))


def result_json_path(cell: EvalCell):
    return EVAL_DIR / f"{cell.name}.json"


def cell_is_done(cell: EvalCell) -> bool:
    return result_json_path(cell).exists()


def run_eval_grid(only_missing: bool = True) -> dict:
    state = _load_state()
    completed = set(state["completed"])
    failed: dict = state["failed"]

    cells = list(all_eval_cells())
    print(f"Eval grid: {len(cells)} cells total")

    readiness: dict[str, tuple[bool, str]] = {}
    skipped_pairs: set[tuple[str, str]] = set()

    for cell in cells:
        key = cell.name
        if only_missing and cell_is_done(cell):
            if key not in completed:
                completed.add(key)
                state["completed"] = sorted(completed)
                _save_state(state)
            continue

        # Need a trained source checkpoint AND a populated target dataset.
        weights = variant_best_weights(TrainCell(cell.variant, cell.source, cell.seed))
        if not weights.exists():
            pair = (cell.source, "no-checkpoint")
            if pair not in skipped_pairs:
                print(f"  [skip] no checkpoint for ({cell.variant}, {cell.source}) — train first")
                skipped_pairs.add(pair)
            continue
        if cell.target not in readiness:
            readiness[cell.target] = is_dataset_ready(cell.target)
        ready, reason = readiness[cell.target]
        if not ready:
            pair = ("target-missing", cell.target)
            if pair not in skipped_pairs:
                print(f"  [skip-target] {cell.target}: {reason}")
                skipped_pairs.add(pair)
            continue

        print(f"  [eval] {key}")
        t0 = time.time()
        try:
            res = eval_cell(cell)
            write_result_json(res)
            completed.add(key)
            failed.pop(key, None)
            state["completed"] = sorted(completed)
            state["failed"] = failed
            _save_state(state)
            print(
                f"  [done] {key} mAP50_95={res.mAP50_95:.4f} "
                f"({time.time() - t0:.0f}s)"
            )
        except Exception as exc:                                # noqa: BLE001
            failed[key] = {
                "error": repr(exc),
                "traceback": traceback.format_exc(),
                "ts": time.time(),
            }
            state["failed"] = failed
            _save_state(state)
            print(f"  [fail] {key}: {exc}")

    return state


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--retry-failed", action="store_true")
    args = p.parse_args()

    if args.retry_failed:
        st = _load_state()
        st["failed"] = {}
        _save_state(st)

    run_eval_grid()
