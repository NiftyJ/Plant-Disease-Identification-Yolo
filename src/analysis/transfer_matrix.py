"""Build the per-variant 4 x 4 cross-dataset transfer matrices.

Each cell of a transfer matrix is the mean (across 3 seeds) mAP@50:95 of
models trained on `source` and evaluated on `target`. The diagonal cells
are the in-distribution mAP; off-diagonal cells are cross-dataset mAP.

The per-variant generalization gap is reported alongside as:
  gap = mean(diagonal) - mean(off-diagonal)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.utils.paths import DATASETS, VARIANTS


@dataclass
class VariantMatrix:
    variant: str
    means: pd.DataFrame              # 4 x 4, indexed by source, columns target
    stds: pd.DataFrame               # 4 x 4 seed-std
    in_dist_mean: float
    off_diag_mean: float
    gap: float


def build_variant_matrix(df: pd.DataFrame, variant: str) -> VariantMatrix:
    sub = df[df["variant"] == variant]
    means = (
        sub.groupby(["source", "target"])["mAP50_95"].mean()
        .unstack("target")
        .reindex(index=list(DATASETS), columns=list(DATASETS))
    )
    stds = (
        sub.groupby(["source", "target"])["mAP50_95"].std(ddof=1)
        .unstack("target")
        .reindex(index=list(DATASETS), columns=list(DATASETS))
    )

    diag = np.array([means.loc[d, d] for d in DATASETS], dtype=float)
    off_mask = ~np.eye(len(DATASETS), dtype=bool)
    off = means.values[off_mask].astype(float)

    return VariantMatrix(
        variant=variant,
        means=means,
        stds=stds,
        in_dist_mean=float(np.nanmean(diag)),
        off_diag_mean=float(np.nanmean(off)),
        gap=float(np.nanmean(diag) - np.nanmean(off)),
    )


def build_all_matrices(df: pd.DataFrame) -> dict[str, VariantMatrix]:
    return {v: build_variant_matrix(df, v) for v in VARIANTS}


def gap_table(matrices: dict[str, VariantMatrix]) -> pd.DataFrame:
    """One-row-per-variant summary table of the generalization gap."""
    return pd.DataFrame(
        [
            {
                "variant": v,
                "in_distribution_mAP": m.in_dist_mean,
                "cross_dataset_mAP": m.off_diag_mean,
                "gap": m.gap,
            }
            for v, m in matrices.items()
        ]
    )
