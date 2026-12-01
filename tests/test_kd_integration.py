"""Real-model integration test: teacher -> student -> KD losses -> backward -> step.

This is the decisive test that the pipeline works with **real** YOLO11x and
YOLO11n, not mocks.  It is skipped only when the teacher checkpoint or a student
init is genuinely unavailable; it does not require a full training run or a GPU.

Environment variables:
    KD_TEACHER_WEIGHTS  path to a YOLO11x .pt
    KD_STUDENT_INIT     path/name of a YOLO11n .pt
"""

from __future__ import annotations

import os
import unittest
from pathlib import Path

import torch

from src.kd.config import (
    DatasetConfig,
    DistillationConfig,
    EvaluationConfig,
    KDConfig,
    StudentConfig,
    TeacherConfig,
    TrainingConfig,
)
from src.kd.integration_check import run_integration_check

from tests.kd_fixtures import build_tiny_dataset

TEACHER_WEIGHTS = Path(
    os.environ.get("KD_TEACHER_WEIGHTS", "outputs/yolo11x_pdestre_finetune/best.pt")
)
STUDENT_INIT = os.environ.get("KD_STUDENT_INIT", "yolo11n.pt")


def _student_available() -> bool:
    return Path(STUDENT_INIT).is_file() or not STUDENT_INIT.endswith((".pt", ".pth"))


@unittest.skipUnless(TEACHER_WEIGHTS.is_file(), f"teacher weights missing: {TEACHER_WEIGHTS}")
@unittest.skipUnless(_student_available(), "student init unavailable")
class TestRealIntegration(unittest.TestCase):
    """One real forward/backward/step through the whole KD stack."""

    @classmethod
    def setUpClass(cls):
        cls.dataset = build_tiny_dataset(num_images=3)
        cls.cfg = KDConfig(
            dataset=DatasetConfig(yaml_path=cls.dataset.yaml_path, num_classes=1),
            teacher=TeacherConfig(weights=TEACHER_WEIGHTS, device="cpu"),
            student=StudentConfig(init=STUDENT_INIT, device="cpu"),
            distillation=DistillationConfig(lambda_det=1.0, lambda_loc=1.0, lambda_feat=0.5),
            training=TrainingConfig(
                epochs=1, batch_size=2, imgsz=320, workers=0, device="cpu", amp=False,
                project=cls.dataset.root / "runs", name="integ",
            ),
            evaluation=EvaluationConfig(batch_size=2, workers=0),
        )
        cls.cfg.validate(check_files=True)

    @classmethod
    def tearDownClass(cls):
        cls.dataset.cleanup()

    def test_real_forward_backward_step(self):
        report = run_integration_check(self.cfg, batch_size=2, imgsz=320)
        self.assertTrue(report["passed"], msg=str(report["checks"]))
        # Explicit guarantees.
        self.assertTrue(report["checks"]["teacher_out_has_no_grad"])
        self.assertTrue(report["checks"]["student_out_has_grad"])
        self.assertTrue(report["checks"]["teacher_receives_no_grad"])
        self.assertTrue(report["checks"]["student_param_changed"])
        self.assertTrue(report["checks"]["teacher_param_unchanged"])
        self.assertTrue(report["losses_finite"])
        # Loss components must be present and finite.
        for key in ("detection", "kd_detection", "kd_localization", "kd_feature", "total"):
            self.assertIn(key, report["losses"])
            self.assertTrue(torch.isfinite(torch.tensor(report["losses"][key])))
        # Localization coverage must be reported (0 is allowed on OOD data but visible).
        self.assertIn("localization_active_anchors", report)


if __name__ == "__main__":
    unittest.main()
