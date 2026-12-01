"""Tests for the training engine: optimizer behaviour, checkpoints, resume.

Uses real YOLO11n + YOLO11x on a 3-image tiny dataset for one capped epoch, so
it is fast on CPU.  Skipped when the teacher checkpoint or student init is not
available.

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
from src.kd.trainer import KDTrainer, set_seed

from tests.kd_fixtures import build_tiny_dataset

TEACHER_WEIGHTS = Path(
    os.environ.get("KD_TEACHER_WEIGHTS", "outputs/yolo11x_pdestre_finetune/best.pt")
)
STUDENT_INIT = os.environ.get("KD_STUDENT_INIT", "yolo11n.pt")


def _student_available() -> bool:
    return Path(STUDENT_INIT).is_file() or not STUDENT_INIT.endswith((".pt", ".pth"))


def _make_cfg(dataset_yaml: Path, project: Path, epochs: int, kd: bool = True) -> KDConfig:
    """Build a small CPU training config for tests."""
    dist = (
        DistillationConfig(lambda_det=1.0, lambda_loc=1.0, lambda_feat=0.5)
        if kd else DistillationConfig()
    )
    cfg = KDConfig(
        dataset=DatasetConfig(yaml_path=dataset_yaml, num_classes=1),
        teacher=TeacherConfig(weights=TEACHER_WEIGHTS, device="cpu"),
        student=StudentConfig(init=STUDENT_INIT, device="cpu"),
        distillation=dist,
        training=TrainingConfig(
            epochs=epochs, batch_size=2, imgsz=320, workers=0, device="cpu",
            amp=False, ema=True, seed=0, project=project, name="t",
            log_interval=0, max_train_batches=1, max_val_batches=1, save_period=0,
        ),
        evaluation=EvaluationConfig(batch_size=2, workers=0),
    )
    cfg.validate(check_files=True)
    return cfg


@unittest.skipUnless(TEACHER_WEIGHTS.is_file(), f"teacher weights missing: {TEACHER_WEIGHTS}")
@unittest.skipUnless(_student_available(), "student init unavailable")
class TestTrainer(unittest.TestCase):
    """Optimizer and checkpoint/resume behaviour of :class:`KDTrainer`."""

    @classmethod
    def setUpClass(cls):
        cls.dataset = build_tiny_dataset(num_images=3)
        cls.project = cls.dataset.root / "runs"

    @classmethod
    def tearDownClass(cls):
        cls.dataset.cleanup()

    def test_optimizer_updates_student_not_teacher(self):
        set_seed(0)
        trainer = KDTrainer(_make_cfg(self.dataset.yaml_path, self.project, epochs=1))
        s_name, s_param = next(
            (n, p) for n, p in trainer.student.model.named_parameters() if p.requires_grad
        )
        t_name, t_param = next(iter(trainer.teacher.model.named_parameters()))
        s_before = s_param.detach().clone()
        t_before = t_param.detach().clone()
        trainer.train_epoch(0)
        self.assertFalse(torch.equal(s_before, s_param.detach()), "student param did not update")
        self.assertTrue(torch.equal(t_before, t_param.detach()), "teacher param changed")
        trainer.teacher.verify_frozen()

    def test_checkpoint_contains_required_state(self):
        trainer = KDTrainer(_make_cfg(self.dataset.yaml_path, self.project, epochs=1))
        trainer.train_epoch(0)
        path = trainer.save_checkpoint(0, fitness=0.1, is_best=True)
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        for key in ("student", "model", "optimizer", "scheduler", "scaler", "config", "rng",
                    "epoch", "best_fitness", "feature_distiller", "ema_updates"):
            self.assertIn(key, ckpt)
        self.assertIsNotNone(ckpt["feature_distiller"])  # feature KD enabled -> saved
        # Only one full module copy is stored (the authoritative EMA), not two.
        self.assertNotIn("student_model", ckpt)
        self.assertNotIn("ema", ckpt)  # EMA weights live in 'model', not a duplicate dict

    def test_saved_model_is_the_ema_snapshot(self):
        """The authoritative checkpoint model must equal the EMA weights."""
        trainer = KDTrainer(_make_cfg(self.dataset.yaml_path, self.project, epochs=1))
        trainer.train_epoch(0)
        path = trainer.save_checkpoint(0, fitness=0.1, is_best=True)
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        self.assertIsNotNone(trainer.ema)
        stored = ckpt["model"].state_dict()
        ema = trainer.ema.ema.state_dict()
        raw = ckpt["student"]
        self.assertEqual(set(stored), set(ema))
        for k in ema:
            self.assertTrue(torch.equal(stored[k], ema[k].cpu()), f"model != EMA at {k}")
        # And the stored model is NOT the raw student (EMA has diverged after a step).
        first = next(iter(raw))
        self.assertFalse(torch.equal(raw[first].cpu(), ema[first].cpu()))

    def test_resume_restores_state(self):
        trainer = KDTrainer(_make_cfg(self.dataset.yaml_path, self.project, epochs=2))
        trainer.train_epoch(0)
        trainer.state.best_fitness = 0.42
        ema_updates_before = trainer.ema.updates
        path = trainer.save_checkpoint(0, fitness=0.42, is_best=False)

        resumed = KDTrainer(_make_cfg(self.dataset.yaml_path, self.project, epochs=3), resume_from=path)
        self.assertEqual(resumed.state.start_epoch, 1)
        self.assertAlmostEqual(resumed.state.best_fitness, 0.42)
        self.assertGreater(resumed.state.global_step, 0)
        # Optimizer state must be non-empty after resume.
        self.assertGreater(len(resumed.optimizer.state_dict()["state"]), 0)
        # EMA update counter and weights must be restored from the single 'model' snapshot.
        self.assertEqual(resumed.ema.updates, ema_updates_before)
        for k, v in trainer.ema.ema.state_dict().items():
            self.assertTrue(torch.equal(v.cpu(), resumed.ema.ema.state_dict()[k].cpu()),
                            f"EMA weight not restored at {k}")

    def test_evaluate_loads_the_saved_ema(self):
        """evaluate_checkpoint must load the same (EMA) model that was saved."""
        from src.kd.evaluate import _load_model_for_eval

        trainer = KDTrainer(_make_cfg(self.dataset.yaml_path, self.project, epochs=1))
        trainer.train_epoch(0)
        path = trainer.save_checkpoint(0, fitness=0.1, is_best=True)
        loaded = _load_model_for_eval(path)
        loaded_sd = loaded.state_dict()
        ema_sd = trainer.ema.ema.state_dict()
        for k in ema_sd:
            self.assertTrue(torch.equal(loaded_sd[k].cpu(), ema_sd[k].cpu()),
                            f"evaluated model differs from EMA at {k}")
        self.assertEqual(loaded.names, {0: "Person"})

    def test_baseline_has_no_kd_terms(self):
        set_seed(0)
        trainer = KDTrainer(_make_cfg(self.dataset.yaml_path, self.project, epochs=1, kd=False))
        self.assertIsNone(trainer.feature_distiller)
        metrics = trainer.train_epoch(0)
        self.assertEqual(metrics["kd_total"], 0.0)


if __name__ == "__main__":
    unittest.main()
