"""Real YOLO11x -> YOLO11n knowledge-distillation package.

This package provides the concrete, Ultralytics-backed implementation of the
knowledge-distillation pipeline: frozen-teacher / trainable-student adapters,
differentiable detection / localization / feature distillation losses, a
resumable training engine, a teacher-output cache, and an evaluation harness.

The modules are intentionally split by responsibility so that each piece can be
unit-tested in isolation:

- :mod:`src.kd.config`            -- typed configuration + validation
- :mod:`src.kd.adapters`          -- real Ultralytics Teacher/Student wrappers
- :mod:`src.kd.losses`            -- differentiable KD losses (detection/localization)
- :mod:`src.kd.feature_alignment` -- feature projection + feature KD loss
- :mod:`src.kd.data`              -- Ultralytics dataset/dataloader construction
- :mod:`src.kd.teacher_cache`     -- optional precomputed teacher targets
- :mod:`src.kd.trainer`           -- training engine, checkpoints, resume
- :mod:`src.kd.evaluate`          -- validation / test evaluation and comparison
- :mod:`src.kd.integration_check` -- real forward/backward integration test
"""

from __future__ import annotations

from src.kd.config import KDConfig, load_config

__all__ = [
    "KDConfig",
    "load_config",
]
