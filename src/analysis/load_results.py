"""Load all per-cell evaluation JSONs into a tidy DataFrame.

Columns:
  variant, source, target, seed, mAP50_95, mAP50, precision, recall, in_distribution
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.utils.paths import EVAL_DIR


def load_all_results(eval_dir: Path = EVAL_DIR) -> pd.DataFrame:
    rows = []
    for p in sorted(eval_dir.glob("*.json")):
        try:
            rows.append(json.loads(p.read_text()))
        except json.JSONDecodeError:
            print(f"skipping malformed JSON: {p}")
    if not rows:
        raise RuntimeError(
            f"No eval result JSONs found under {eval_dir}. "
            f"Run scripts/03_eval_grid.py first."
        )
    df = pd.DataFrame(rows)
    # explicit dtypes
    df["seed"] = df["seed"].astype(int)
    for col in ("mAP50_95", "mAP50", "precision", "recall"):
        df[col] = df[col].astype(float)
    df["in_distribution"] = df["in_distribution"].astype(bool)
    return df
