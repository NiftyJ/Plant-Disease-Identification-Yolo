"""Per-(source, target) Wilcoxon signed-rank test vs the YOLOv8 baseline.

For each attention variant V and each of the 16 (source, target) cells, we
have three paired mAP@50:95 values (one per seed) for V and for baseline.
Wilcoxon signed-rank on those 3 paired differences tests whether V differs
from baseline at that cell.

Multiple-comparison correction (Benjamini-Hochberg) is applied across the
16 cells of each variant, giving FDR-controlled q-values.

Caveat: n=3 paired samples is the smallest case where Wilcoxon can produce
a useful p-value at all. The expected practical power is low; the rank-
correlation analysis at the aggregate level is more statistically robust
(see analysis/spearman.py). This is acknowledged as limitation L4 in the
elaborate.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

from src.utils.paths import DATASETS, VARIANTS

BASELINE = "baseline"


def _per_seed_map(df: pd.DataFrame, variant: str, source: str, target: str) -> np.ndarray:
    """Return the array of mAP50_95 values across seeds for one cell."""
    sub = df[
        (df["variant"] == variant)
        & (df["source"] == source)
        & (df["target"] == target)
    ].sort_values("seed")
    return sub["mAP50_95"].to_numpy(dtype=float)


def wilcoxon_table(df: pd.DataFrame) -> pd.DataFrame:
    """Long-form table: one row per (variant != baseline, source, target).

    Columns: variant, source, target, delta_mean, p_value, q_value_BH,
             significant_BH_at_0p05
    """
    rows = []
    for variant in VARIANTS:
        if variant == BASELINE:
            continue
        for source in DATASETS:
            for target in DATASETS:
                v_vals = _per_seed_map(df, variant, source, target)
                b_vals = _per_seed_map(df, BASELINE, source, target)
                if len(v_vals) != len(b_vals) or len(v_vals) == 0:
                    rows.append({
                        "variant": variant, "source": source, "target": target,
                        "delta_mean": np.nan, "p_value": np.nan,
                    })
                    continue
                diff = v_vals - b_vals
                if np.allclose(diff, 0):
                    p = 1.0
                else:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        try:
                            stat = wilcoxon(v_vals, b_vals, zero_method="wilcox")
                            p = float(stat.pvalue)
                        except ValueError:
                            p = np.nan
                rows.append({
                    "variant": variant,
                    "source": source,
                    "target": target,
                    "delta_mean": float(np.mean(diff)),
                    "p_value": p,
                })

    table = pd.DataFrame(rows)

    # BH correction is applied PER VARIANT across that variant's 16 cells
    table["q_value_BH"] = np.nan
    for variant in table["variant"].unique():
        mask = table["variant"] == variant
        p = table.loc[mask, "p_value"].to_numpy()
        finite = ~np.isnan(p)
        if finite.sum() == 0:
            continue
        _, q, _, _ = multipletests(p[finite], method="fdr_bh")
        q_full = np.full_like(p, np.nan, dtype=float)
        q_full[finite] = q
        table.loc[mask, "q_value_BH"] = q_full

    table["significant_BH_at_0p05"] = table["q_value_BH"] < 0.05
    return table
