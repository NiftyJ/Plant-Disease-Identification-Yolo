"""Central place for repo paths and the experimental matrix.

Keeping the matrix in one module means train/eval/analysis scripts agree
on what cells exist without each one constructing the list independently.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator, NamedTuple

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs"
DATASETS_DIR = CONFIGS / "datasets"
MODELS_DIR = CONFIGS / "models"
HARMONIZATION = CONFIGS / "harmonization" / "class_mapping.yaml"

DATA_DIR = ROOT / "data"
OUTPUTS_DIR = ROOT / "outputs"
RUNS_DIR = OUTPUTS_DIR / "runs"
EVAL_DIR = OUTPUTS_DIR / "eval"
REPORT_DIR = OUTPUTS_DIR / "report"

# Experimental factors.
VARIANTS = ("baseline", "se", "eca", "cbam", "ca")
DATASETS = ("plantdoc", "diamos", "fieldplant", "plantseg")
SEEDS = (1, 2, 3)


class TrainCell(NamedTuple):
    variant: str
    dataset: str         # source dataset
    seed: int

    @property
    def name(self) -> str:
        return f"{self.variant}__{self.dataset}__seed{self.seed}"


class EvalCell(NamedTuple):
    variant: str
    source: str          # dataset the model was trained on
    target: str          # dataset being evaluated against
    seed: int

    @property
    def name(self) -> str:
        return f"{self.variant}__{self.source}__to__{self.target}__seed{self.seed}"


def all_train_cells() -> Iterator[TrainCell]:
    for v in VARIANTS:
        for d in DATASETS:
            for s in SEEDS:
                yield TrainCell(v, d, s)


def all_eval_cells() -> Iterator[EvalCell]:
    for v in VARIANTS:
        for src in DATASETS:
            for tgt in DATASETS:
                for s in SEEDS:
                    yield EvalCell(v, src, tgt, s)


def variant_model_yaml(variant: str) -> Path:
    """Path to the model YAML for a given variant."""
    return MODELS_DIR / f"yolov8s_{variant}.yaml"


def variant_run_dir(cell: TrainCell) -> Path:
    return RUNS_DIR / cell.name


def variant_best_weights(cell: TrainCell) -> Path:
    return variant_run_dir(cell) / "weights" / "best.pt"
