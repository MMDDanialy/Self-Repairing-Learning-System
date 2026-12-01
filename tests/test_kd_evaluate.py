"""Tests for the evaluation helpers: checkpoint loading and latency reporting.

These tests are lightweight (a real YOLO11n init, CPU) and pin the two behaviours
the audit flagged:

* ``_load_model_for_eval`` must return the authoritative (EMA) model from a
  current-format checkpoint, and must still handle legacy v1 checkpoints.
* ``benchmark_latency`` must never let a CPU measurement masquerade as GPU
  latency: a device fallback is reported explicitly.
"""

from __future__ import annotations

import os
import unittest
from pathlib import Path

import torch

from src.kd.config import (
    DatasetConfig,
    EvaluationConfig,
    KDConfig,
    StudentConfig,
    TeacherConfig,
    TrainingConfig,
)

STUDENT_INIT = os.environ.get("KD_STUDENT_INIT", "yolo11n.pt")


def _student_available() -> bool:
    return Path(STUDENT_INIT).is_file() or not STUDENT_INIT.endswith((".pt", ".pth"))


@unittest.skipUnless(_student_available(), "student init unavailable")
class TestEvaluateCheckpointLoading(unittest.TestCase):
    """Checkpoint-format handling of :func:`_load_model_for_eval`."""

    @classmethod
    def setUpClass(cls):
        from src.kd.adapters import StudentAdapter

        cls.student = StudentAdapter.from_init(STUDENT_INIT, nc=1, imgsz=320, device="cpu")

    def test_current_format_loads_model_key(self):
        import tempfile

        from src.kd.adapters import StudentAdapter
        from src.kd.evaluate import _load_model_for_eval

        raw = StudentAdapter.from_init(STUDENT_INIT, nc=1, imgsz=320, device="cpu")
        # A distinct "EMA" whose weights differ from the raw student.
        ema = StudentAdapter.from_init(STUDENT_INIT, nc=1, imgsz=320, device="cpu")
        with torch.no_grad():
            for p in ema.model.parameters():
                p.add_(0.01)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ckpt.pt"
            torch.save({
                "student": raw.state_dict(),
                "model": ema.model,
                "student_names": {0: "Person"},
            }, path)
            loaded = _load_model_for_eval(path)
            ls = loaded.state_dict()
            es = ema.model.state_dict()
            first = next(iter(es))
            self.assertTrue(torch.equal(ls[first], es[first]))
            self.assertFalse(torch.equal(ls[first], raw.state_dict()[first]))
            self.assertEqual(loaded.names, {0: "Person"})

    def test_legacy_v1_format_loads_student_model(self):
        import tempfile

        from src.kd.adapters import StudentAdapter
        from src.kd.evaluate import _load_model_for_eval

        raw = StudentAdapter.from_init(STUDENT_INIT, nc=1, imgsz=320, device="cpu")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "legacy.pt"
            torch.save({
                "student": raw.state_dict(),
                "student_model": StudentAdapter.from_init(STUDENT_INIT, nc=1, imgsz=320, device="cpu").model,
                "student_names": {0: "Person"},
            }, path)
            loaded = _load_model_for_eval(path)
            self.assertTrue(torch.equal(loaded.state_dict()[next(iter(raw.state_dict()))],
                                        raw.state_dict()[next(iter(raw.state_dict()))]))


@unittest.skipUnless(_student_available(), "student init unavailable")
class TestLatencyDeviceReporting(unittest.TestCase):
    """Latency must disclose a device fallback instead of silently reporting it."""

    def _cfg(self):
        return KDConfig(
            dataset=DatasetConfig(yaml_path=Path("unused.yaml"), num_classes=1),
            teacher=TeacherConfig(weights=Path("unused.pt"), device="cpu"),
            student=StudentConfig(init=Path(STUDENT_INIT), device="cpu"),
            training=TrainingConfig(imgsz=320, device="cuda:0"),
            evaluation=EvaluationConfig(latency_warmup=0, latency_iters=2),
        )

    def test_cpu_fallback_is_reported(self):
        from src.kd.evaluate import benchmark_latency

        if torch.cuda.is_available():
            self.skipTest("CUDA present; fallback path not exercised")
        out = benchmark_latency(STUDENT_INIT, self._cfg(), batch=1)
        self.assertEqual(out["requested_device"], "cuda:0")
        self.assertEqual(out["measured_device"], "cpu")
        self.assertEqual(out["device_fallback"], 1.0)
        self.assertIn("latency_mean_ms", out)

    def test_no_fallback_when_cpu_requested(self):
        from src.kd.evaluate import benchmark_latency

        if torch.cuda.is_available():
            self.skipTest("CUDA present; cuda:0 request is not a fallback here")
        out = benchmark_latency(STUDENT_INIT, self._cfg(), batch=1)
        # The cfg requests cuda:0; on a CPU-only machine this is a fallback.
        self.assertIn("device_fallback", out)
        self.assertEqual(out["measured_device"], "cpu")
        cfg_cpu = KDConfig(
            dataset=DatasetConfig(yaml_path=Path("unused.yaml"), num_classes=1),
            teacher=TeacherConfig(weights=Path("unused.pt"), device="cpu"),
            student=StudentConfig(init=Path(STUDENT_INIT), device="cpu"),
            training=TrainingConfig(imgsz=320, device="cpu"),
            evaluation=EvaluationConfig(latency_warmup=0, latency_iters=2),
        )
        out_cpu = benchmark_latency(STUDENT_INIT, cfg_cpu, batch=1)
        self.assertEqual(out_cpu["device_fallback"], 0.0)
        self.assertEqual(out_cpu["measured_device"], "cpu")


if __name__ == "__main__":
    unittest.main()
