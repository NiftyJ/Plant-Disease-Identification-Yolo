"""Smoke test: every model YAML in configs/models/ must instantiate.

This is the cheapest way to catch a typo in a YAML index reference or a
missing module-name registration. We do NOT run any forward pass against
real data — just the YAML -> nn.Module construction.

Skipped if Ultralytics isn't installed (CI lite environment).
"""
import sys
from pathlib import Path

# Allow `python tests/test_model_yamls_load.py` from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from src.utils.paths import MODELS_DIR, VARIANTS

ultralytics = pytest.importorskip("ultralytics")
import src.utils.ultralytics_integration  # noqa: F401  (registers custom modules)
from ultralytics import YOLO


@pytest.mark.parametrize("variant", VARIANTS)
def test_yaml_instantiates(variant: str):
    yaml_path = MODELS_DIR / f"yolov8s_{variant}.yaml"
    assert yaml_path.exists(), yaml_path
    model = YOLO(str(yaml_path))
    # Confirm a model object was actually built and has at least one parameter
    assert any(True for _ in model.model.parameters())


if __name__ == "__main__":
    for v in VARIANTS:
        test_yaml_instantiates(v)
        print(f"{v}: instantiated OK")
