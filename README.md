# Self-Repairing Learning System

Research code for **adaptive, self-repairing knowledge distillation for object
detection**, with an initial focus on single-class person detection from UAV
imagery.

## Current focus

The repository implements a real **YOLO11x → YOLO11n** knowledge-distillation
pipeline (frozen teacher, trainable student) on the P-DESTRE person-detection
dataset, plus a fair student baseline and per-loss ablations. See
[docs/KD_PIPELINE.md](docs/KD_PIPELINE.md) for the full implementation guide,
loss mathematics, verified Ultralytics APIs, and Kaggle run instructions.

## Layout

```
src/
  data/         dataset processing (VisDrone person extraction, smoke subsets)
  evaluation/   localization metrics, TIDE-style single-class diagnostics
  distillation/ NumPy LD reference (superseded by src/kd/losses.py)
  models/       framework-agnostic detector contracts + deterministic mock
  kd/           REAL YOLO11 KD pipeline (adapters, losses, trainer, eval, CLI)
configs/
  kd/           baseline, KD, ablation, and local-smoke run configs
tests/          unit + real-model integration/trainer tests
docs/           KD pipeline documentation
```

## Quick start

```bash
pip install ultralytics torch torchvision pyyaml pillow

# Unit tests (real-model tests skip if the teacher checkpoint is absent)
python -m unittest discover -s tests -p "test_*.py"

# Verify the real teacher/student/loss/backward path
python -m src.kd.cli integration --config configs/kd/local_smoke.json

# Train baseline and KD (Kaggle paths; see docs/KD_PIPELINE.md §7)
python -m src.kd.cli train --config configs/kd/student_baseline.json
python -m src.kd.cli train --config configs/kd/student_kd.json
```

## Research documents

- [CORE_DESIGN.md](CORE_DESIGN.md) — system design principles and the self-repair loop
- [ROADMAP.md](ROADMAP.md) — 12-checkpoint development plan and status
- [DATASET_AND_EVALUATION_REQUIREMENTS.md](DATASET_AND_EVALUATION_REQUIREMENTS.md) — dataset/eval specification
- [RELATED_WORK.md](RELATED_WORK.md) — literature review
- [PROBLEM_STATEMENT.md](PROBLEM_STATEMENT.md) — problem definition

## Status and honesty

The KD pipeline's components are implemented and unit-tested, and the real
forward/backward/step path is verified on CPU with the real YOLO11x checkpoint
and YOLO11n weights. **No accuracy claim is made**: whether distillation improves
over the baseline is to be measured by the Kaggle experiments described in the
pipeline guide. Unverified-on-this-machine items are listed explicitly in
[docs/KD_PIPELINE.md §1 and §9](docs/KD_PIPELINE.md).
