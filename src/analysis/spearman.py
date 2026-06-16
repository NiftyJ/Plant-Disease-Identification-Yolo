"""Spearman rank correlation: does in-distribution ranking predict
cross-dataset ranking? (RQ4)

Procedure (per target dataset):
  1. For each variant, take its mean mAP50_95 across all (source, target=t)
     cells where source != t. That's the "cross-dataset score on t".
  2. For each variant, take its mean mAP50_95 on its own in-distribution
     cell (source = target = t). That's the "in-distribution score on t".
  3. Rank variants by each score, compute Spearman rho between the two
     rankings.

A high positive rho (close to +1) means the standard single-dataset
evaluation protocol is informative of deployment ranking. A low or
negative rho is the headline finding the elaborate is fishing for.

We also compute an aggregate rho averaged over the 4 target datasets.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.utils.paths import DATASETS, VARIANTS


def per_target_rankings(df: pd.DataFrame) -> pd.DataFrame:
    """Long-form table: target, variant, in_dist_score, cross_dataset_score."""
    rows = []
    for target in DATASETS:
        for variant in VARIANTS:
            in_dist = df[
                (df["variant"] == variant)
                & (df["source"] == target)
                & (df["target"] == target)
            ]["mAP50_95"].mean()
            cross = df[
                (df["variant"] == variant)
                & (df["target"] == target)
                & (df["source"] != target)
            ]["mAP50_95"].mean()
            rows.append({
                "target": target,
                "variant": variant,
                "in_distribution_mAP": float(in_dist) if pd.notna(in_dist) else np.nan,
                "cross_dataset_mAP": float(cross) if pd.notna(cross) else np.nan,
            })
    return pd.DataFrame(rows)


def spearman_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per target dataset: rho, p-value."""
    rankings = per_target_rankings(df)
    out_rows = []
    for target in DATASETS:
        sub = rankings[rankings["target"] == target]
        if sub["in_distribution_mAP"].isna().any() or sub["cross_dataset_mAP"].isna().any():
            out_rows.append({
                "target": target, "spearman_rho": np.nan, "p_value": np.nan,
            })
            continue
        rho, p = spearmanr(sub["in_distribution_mAP"], sub["cross_dataset_mAP"])
        out_rows.append({
            "target": target,
            "spearman_rho": float(rho),
            "p_value": float(p),
        })
    table = pd.DataFrame(out_rows)
    # aggregate row
    finite = table["spearman_rho"].dropna()
    if not finite.empty:
        table.loc[len(table)] = {
            "target": "AVERAGE",
            "spearman_rho": float(finite.mean()),
            "p_value": np.nan,
        }
    return table
