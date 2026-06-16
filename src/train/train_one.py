"""Train a single (variant, source_dataset, seed) cell."""
from __future__ import annotations

from pathlib import Path

# Importing the integration module side-effectfully registers the custom
# attention classes into ultralytics.nn.tasks globals. MUST come before
# the Ultralytics import below for the YAML parser to resolve names like
# SEAttention / CBAM / CoordAtt.
import src.utils.ultralytics_integration  # noqa: F401

from ultralytics import YOLO  # noqa: E402

from src.utils.paths import (  # noqa: E402
    DATASETS_DIR,
    RUNS_DIR,
    TrainCell,
    variant_model_yaml,
    variant_run_dir,
)


# COCO-pretrained YOLOv8s weights — Ultralytics will download on first use.
PRETRAINED = "yolov8s.pt"

# Training recipe (Section 4.6 of the elaborate). Held identical across
# variants and source datasets.
TRAIN_DEFAULTS: dict = dict(
    epochs=200,
    imgsz=640,
    patience=50,
    optimizer="AdamW",
    pretrained=PRETRAINED,
    cos_lr=False,                 # Ultralytics default schedule
    mosaic=1.0,                   # default augmentation values
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4,
    project=str(RUNS_DIR),
    exist_ok=True,
    verbose=False,
    plots=False,
)


def _dataset_yaml_for_training(source: str) -> Path:
    """Use the NATIVE dataset YAML for training (in-distribution vocabulary).

    Also migrates legacy `root:` keys (from earlier versions of this repo)
    to the Ultralytics-canonical `path:` key, so old YAMLs don't silently
    fail with "missing path 'configs/datasets/images/val'" errors.
    """
    import yaml as _yaml
    p = DATASETS_DIR / f"{source}.yaml"
    if p.exists():
        cfg = _yaml.safe_load(p.read_text()) or {}
        if "root" in cfg and "path" not in cfg:
            cfg["path"] = cfg.pop("root")
            p.write_text(_yaml.safe_dump(cfg, sort_keys=False))
    return p


def train_cell(cell: TrainCell, **overrides) -> Path:
    """Train one cell. Returns path to best.pt."""
    model_yaml = variant_model_yaml(cell.variant)
    if not model_yaml.exists():
        raise FileNotFoundError(f"Missing model YAML: {model_yaml}")

    data_yaml = _dataset_yaml_for_training(cell.dataset)
    if not data_yaml.exists():
        raise FileNotFoundError(f"Missing dataset YAML: {data_yaml}")

    # Construct a fresh model from YAML and load the pretrained weights into
    # whatever the new architecture shares with the COCO model. Ultralytics
    # `model.load()` skips mismatched shapes (the head, mostly) silently.
    model = YOLO(str(model_yaml))
    model.load(PRETRAINED)

    run_dir = variant_run_dir(cell)
    run_dir.parent.mkdir(parents=True, exist_ok=True)

    args = dict(TRAIN_DEFAULTS)
    args.update(overrides)
    args.update(
        data=str(data_yaml),
        name=cell.name,
        seed=cell.seed,
    )

    model.train(**args)

    weights = run_dir / "weights" / "best.pt"
    if not weights.exists():
        raise RuntimeError(f"Training finished but no best.pt at {weights}")
    return weights


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--variant", required=True, choices=["baseline", "se", "eca", "cbam", "ca"])
    p.add_argument("--source", required=True, choices=["plantdoc", "diamos", "fieldplant", "plantseg"])
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--epochs", type=int, default=None)
    args = p.parse_args()

    overrides = {}
    if args.epochs is not None:
        overrides["epochs"] = args.epochs

    out = train_cell(TrainCell(args.variant, args.source, args.seed), **overrides)
    print(f"best weights: {out}")
