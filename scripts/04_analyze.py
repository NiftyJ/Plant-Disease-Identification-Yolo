"""Entry point: produce the report tables from outputs/eval/*.json.

Writes outputs/report/{transfer_matrix__*, gap_table, wilcoxon_table,
spearman_table, summary.md}.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.analysis.report import generate_report  # noqa: E402

if __name__ == "__main__":
    generate_report()
