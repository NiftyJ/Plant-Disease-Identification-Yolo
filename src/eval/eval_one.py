"""Evaluate one (variant, source-trained checkpoint, target dataset, seed) cell.

Uses the NATIVE dataset YAML when source == target (in-distribution diagonal
of the transfer grid) and the HARMONIZED YAML when source != target (off-
diagonal). This matches Section 4.2.2 of the elaborate: in-distribution
keeps the full per-dataset vocabulary; cross-dataset uses the shared space.

Returns a dict containing the metrics we'll aggregate downstream:
  - mAP50_95   : mean AP @ IoU 0.5:0.95 (this is the headline number)
  - mAP50      : mean AP @ IoU 0.5
  - precision, recall
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

# Register custom attention classes before importing YOLO (needed because
# checkpoints carry the architecture and re-instantiate it on load).
import src.utils.ultralytics_integration  # noqa: F401

from ultralytics import YOLO  # noqa: E402

from src.utils.paths import (  # noqa: E402
    DATASETS_DIR,
    EVAL_DIR,
    EvalCell,
    TrainCell,
    variant_best_weights,
)


@dataclass
class EvalResult:
    variant: str
    source: str
    target: str
    seed: int
    mAP50_95: float
    mAP50: float
    precision: float
    recall: float
    in_distribution: bool          # True iff source == target

    def to_dict(self) -> dict:
        return asdict(self)


def _dataset_yaml_for_eval(source: str, target: str) -> Path:
    """In-distribution -> native YAML; cross-dataset -> harmonized YAML."""
    if source == target:
        return DATASETS_DIR / f"{target}.yaml"
    return DATASETS_DIR / f"{target}_harmonized.yaml"


def eval_cell(cell: EvalCell) -> EvalResult:
    weights_path = variant_best_weights(
        TrainCell(cell.variant, cell.source, cell.seed)
    )
    if not weights_path.exists():
        raise FileNotFoundError(
            f"Source-trained checkpoint missing: {weights_path}\n"
            f"Train the cell first via scripts/02_train_grid.py."
        )

    data_yaml = _dataset_yaml_for_eval(cell.source, cell.target)
    if not data_yaml.exists():
        raise FileNotFoundError(
            f"Eval dataset YAML missing: {data_yaml}\n"
            f"For cross-dataset cells run scripts/01_prepare_data.py to "
            f"generate harmonized mirrors."
        )

    model = YOLO(str(weights_path))
    # split='test' so we hit the held-out test split, not the val split
    # Ultralytics may train on
    metrics = model.val(
        data=str(data_yaml),
        split="test",
        save_json=False,
        plots=False,
        verbose=False,
        project=str(EVAL_DIR),
        name=cell.name,
        exist_ok=True,
    )

    return EvalResult(
        variant=cell.variant,
        source=cell.source,
        target=cell.target,
        seed=cell.seed,
        mAP50_95=float(metrics.box.map),
        mAP50=float(metrics.box.map50),
        precision=float(metrics.box.mp),
        recall=float(metrics.box.mr),
        in_distribution=(cell.source == cell.target),
    )


def write_result_json(result: EvalResult) -> Path:
    out = EVAL_DIR / f"{result.variant}__{result.source}__to__{result.target}__seed{result.seed}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result.to_dict(), indent=2))
    return out


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--variant", required=True)
    p.add_argument("--source", required=True)
    p.add_argument("--target", required=True)
    p.add_argument("--seed", type=int, required=True)
    args = p.parse_args()

    res = eval_cell(EvalCell(args.variant, args.source, args.target, args.seed))
    path = write_result_json(res)
    print(f"wrote {path}")
    print(json.dumps(res.to_dict(), indent=2))
