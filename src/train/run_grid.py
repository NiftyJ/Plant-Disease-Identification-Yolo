"""Drive the full 5 x 4 x 3 = 60-cell training grid.

State is persisted to outputs/train_state.json after each cell, so the grid
is safely resumable. A cell is considered done if its best.pt exists.

Datasets that haven't been prepared yet (no train images on disk, or the
dataset YAML still has an empty class list) are skipped with a single
message per dataset — not failed cell-by-cell.
"""
from __future__ import annotations

import json
import time
import traceback
from pathlib import Path

import yaml

from src.train.train_one import train_cell
from src.utils.paths import (
    DATA_DIR,
    DATASETS_DIR,
    OUTPUTS_DIR,
    TrainCell,
    all_train_cells,
    variant_best_weights,
)

STATE_PATH = OUTPUTS_DIR / "train_state.json"


def _load_state() -> dict:
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text())
    return {"completed": [], "failed": {}}


def _save_state(state: dict) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=2, sort_keys=True))


def cell_is_done(cell: TrainCell) -> bool:
    return variant_best_weights(cell).exists()


def is_dataset_ready(dataset: str) -> tuple[bool, str]:
    """Return (ready, reason). Ready means we can attempt training on it."""
    img_dir = DATA_DIR / dataset / "images" / "train"
    if not img_dir.exists():
        return False, f"no train images at {img_dir}"
    if not any(p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}):
        return False, f"train image dir {img_dir} is empty"
    yaml_path = DATASETS_DIR / f"{dataset}.yaml"
    if not yaml_path.exists():
        return False, f"missing dataset YAML {yaml_path}"
    try:
        cfg = yaml.safe_load(yaml_path.read_text()) or {}
    except yaml.YAMLError as exc:
        return False, f"bad YAML {yaml_path}: {exc}"
    names = cfg.get("names") or []
    if not names:
        return False, (
            f"{yaml_path} has no class names yet — run "
            f"`python scripts/01_prepare_data.py --dataset {dataset}` first."
        )
    return True, "ok"


def run_grid(epochs: int | None = None, only_missing: bool = True) -> dict:
    state = _load_state()
    completed = set(state["completed"])
    failed: dict = state["failed"]

    # Cache per-dataset readiness so we only emit one message per dataset.
    readiness: dict[str, tuple[bool, str]] = {}
    skipped_datasets: set[str] = set()

    cells = list(all_train_cells())
    print(f"Training grid: {len(cells)} cells total")

    for cell in cells:
        key = cell.name
        if only_missing and cell_is_done(cell):
            if key not in completed:
                completed.add(key)
                state["completed"] = sorted(completed)
                _save_state(state)
            print(f"  [skip] {key} (best.pt already exists)")
            continue

        if cell.dataset not in readiness:
            readiness[cell.dataset] = is_dataset_ready(cell.dataset)
        ready, reason = readiness[cell.dataset]
        if not ready:
            if cell.dataset not in skipped_datasets:
                print(f"  [skip-dataset] {cell.dataset}: {reason}")
                skipped_datasets.add(cell.dataset)
            continue

        print(f"  [run]  {key}")
        t0 = time.time()
        try:
            overrides = {"epochs": epochs} if epochs is not None else {}
            train_cell(cell, **overrides)
            completed.add(key)
            failed.pop(key, None)
            state["completed"] = sorted(completed)
            state["failed"] = failed
            _save_state(state)
            print(f"  [done] {key} in {time.time() - t0:.0f}s")
        except Exception as exc:                                  # noqa: BLE001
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
    p.add_argument("--epochs", type=int, default=None,
                   help="Override max epochs (default uses TRAIN_DEFAULTS).")
    p.add_argument("--retry-failed", action="store_true",
                   help="Retry cells previously logged as failed.")
    args = p.parse_args()

    if args.retry_failed:
        st = _load_state()
        st["failed"] = {}
        _save_state(st)

    run_grid(epochs=args.epochs)
