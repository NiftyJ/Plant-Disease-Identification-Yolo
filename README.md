# Plant Disease YOLO + Attention — Cross-Dataset Generalization

Implementation of the experimental pipeline from Daniel Boateng's thesis-subject
elaborate: a controlled study of whether SE / ECA / CBAM / Coordinate Attention
modules grafted onto YOLOv8 improve **cross-dataset** generalization on plant
disease detection, or whether the gains they show in the literature only exist
in-distribution.

## What this repo does (and doesn't)

Implements:

- **Step 1** — dataset prep, PlantSeg mask → bbox conversion, class
  harmonization, YOLO-format split generation
- **Step 2** — 4 attention modules + 5 Ultralytics model YAMLs (baseline,
  +SE, +ECA, +CBAM, +CA) with a single fixed insertion point
- **Step 3** — full 5 × 4 × 3 training grid (60 runs)
- **Step 4** — 5 × 4 × 4 × 3 cross-dataset transfer evaluation (240 evals)
- **Step 5** — generalization-gap analysis, per-cell Wilcoxon signed-rank +
  Benjamini–Hochberg correction, Spearman rank correlation

Does **not** implement (out of scope per the original brief):

- ONNX export, latency benchmarking, deployment-cost analysis
- Grad-CAM visualization

## Repo layout

```
configs/
  datasets/        per-dataset YAMLs (paths, class list)
  models/          5 Ultralytics model YAMLs (baseline + 4 attention variants)
  harmonization/   class-mapping table from per-dataset vocabularies → shared space
src/
  attention/       SE, ECA, CBAM, CoordAtt nn.Module implementations
  data/            download stubs, PlantSeg seg→bbox, harmonize, split
  train/           single-run trainer + grid driver (resumable)
  eval/            single-eval + 4×4 transfer-grid driver
  analysis/        generalization gap, Wilcoxon, Spearman, report generator
  utils/           seeding, Ultralytics module registration
scripts/           top-level entry points (01..04)
```

## Quick start

```bash
pip install -r requirements.txt

# 1. Acquire datasets manually (links in configs/datasets/*.yaml), then:
python scripts/01_prepare_data.py

# 2. Run the full training grid (warning: 60 runs, hours-to-days on one GPU)
python scripts/02_train_grid.py

# 3. Run the cross-dataset evaluation grid
python scripts/03_eval_grid.py

# 4. Compute statistics and produce the report tables
python scripts/04_analyze.py
```

Each of the grid scripts is **resumable** — they write per-cell state to
`outputs/run_state.json` and skip already-completed cells. You can interrupt
and restart freely.

## Implementation notes

- **Base detector:** YOLOv8s. YOLOv11+ ships C2PSA built-in attention which
  would confound the study.
- **Insertion point:** immediately after the final C2f block, before SPPF.
  See `configs/models/*.yaml` — every variant differs from the baseline by
  exactly one inserted line.
- **Module registration:** custom attention classes are injected into
  `ultralytics.nn.tasks` globals at import time via
  `src/utils/ultralytics_integration.py`. No patching of the Ultralytics
  package itself.
- **Channel count is hardcoded** in each attention YAML. Ultralytics'
  `parse_model` does not auto-prepend `c1` (input channels) to unknown
  module classes, so each attention layer takes the post-scale channel
  count explicitly. For scale `s` at our insertion point this is
  `1024 * 0.50 = 512`. The attention modules assert the runtime channel
  count matches their configured `c1` — a mismatch fails immediately on
  first forward.
- **Determinism:** 3 fixed seeds (1, 2, 3). PyTorch deterministic mode
  enabled (training non-determinism from cuDNN remains — see notes in
  `src/utils/seed.py`).
- **Class harmonization:** see `configs/harmonization/class_mapping.yaml`.
  Unmappable classes are dropped from cross-dataset eval only; in-distribution
  evals use the full per-dataset vocabulary.

## License

MIT for the code in this repo. The four source datasets are CC-BY-4.0 —
attribute the original authors when redistributing.
