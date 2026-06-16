"""Top-level report generator.

Reads outputs/eval/*.json (produced by scripts/03_eval_grid.py) and writes:

  outputs/report/transfer_matrix__<variant>__mean.csv     (4 x 4)
  outputs/report/transfer_matrix__<variant>__std.csv      (4 x 4)
  outputs/report/gap_table.csv                            (variant -> gap)
  outputs/report/wilcoxon_table.csv                       (per-cell stats)
  outputs/report/spearman_table.csv                       (per-target rho)
  outputs/report/summary.md                               (human-readable)

This is the artifact that answers RQ1–RQ4.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.analysis.load_results import load_all_results
from src.analysis.spearman import spearman_table
from src.analysis.transfer_matrix import build_all_matrices, gap_table
from src.analysis.wilcoxon import wilcoxon_table
from src.utils.paths import REPORT_DIR


def generate_report(out_dir: Path = REPORT_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_all_results()
    matrices = build_all_matrices(df)
    gaps = gap_table(matrices)
    wilc = wilcoxon_table(df)
    spr = spearman_table(df)

    # per-variant matrices
    for variant, m in matrices.items():
        m.means.to_csv(out_dir / f"transfer_matrix__{variant}__mean.csv")
        m.stds.to_csv(out_dir / f"transfer_matrix__{variant}__std.csv")

    gaps.to_csv(out_dir / "gap_table.csv", index=False)
    wilc.to_csv(out_dir / "wilcoxon_table.csv", index=False)
    spr.to_csv(out_dir / "spearman_table.csv", index=False)

    summary_md = _build_summary_md(gaps, wilc, spr)
    summary_path = out_dir / "summary.md"
    summary_path.write_text(summary_md, encoding="utf-8")

    print(f"\nReport written to {out_dir}")
    return summary_path


def _fmt_table(df: pd.DataFrame, float_fmt: str = "{:.4f}") -> str:
    return df.to_markdown(index=False, floatfmt=".4f")


def _build_summary_md(
    gaps: pd.DataFrame,
    wilc: pd.DataFrame,
    spr: pd.DataFrame,
) -> str:
    parts = []
    parts.append("# Cross-Dataset Transfer — Results Summary\n")

    parts.append("## RQ1 / RQ2: Generalization gap per variant\n")
    parts.append(
        "`gap = mean(in-distribution mAP) - mean(cross-dataset mAP)`. "
        "Smaller gap = better cross-dataset generalization.\n"
    )
    parts.append(_fmt_table(gaps) + "\n")

    parts.append("## RQ3: Per-cell Wilcoxon (vs YOLOv8 baseline), BH-corrected\n")
    parts.append(
        "`delta_mean` is the mean mAP@50:95 difference (variant - baseline) "
        "across 3 seeds. `q_value_BH` is the BH-adjusted p-value across the "
        "16 cells of each variant's transfer matrix.\n"
    )
    sig = wilc[wilc["significant_BH_at_0p05"]].copy()
    if sig.empty:
        parts.append("\n_No cells reach BH-significance at q < 0.05._ "
                     "(Expected given n=3 seeds — see limitation L4.)\n")
    else:
        parts.append("\nCells with BH-significant differences:\n")
        parts.append(_fmt_table(sig) + "\n")
    parts.append("\nFull table: `wilcoxon_table.csv`.\n")

    parts.append("## RQ4: Spearman rank correlation (in-distribution vs cross-dataset)\n")
    parts.append(
        "Per target dataset: rank variants by in-distribution mAP, rank by "
        "cross-dataset mAP, compute Spearman rho. The AVERAGE row is the "
        "mean rho across all 4 target datasets.\n"
    )
    parts.append(_fmt_table(spr) + "\n")

    parts.append(
        "\nInterpretation: rho near +1 means the standard single-dataset "
        "evaluation protocol predicts deployment ranking. Low or negative "
        "rho is the finding the elaborate is fishing for — that the "
        "attention-into-YOLO plant-disease literature's single-dataset "
        "evaluations may not reflect deployment behavior.\n"
    )

    return "\n".join(parts)


if __name__ == "__main__":
    generate_report()
