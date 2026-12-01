"""Tests for the real Ultralytics teacher/student adapters.

The tests that need real model weights are skipped when the files are absent,
so the suite still runs on a machine without the YOLO11x teacher.  When the
weights *are* present they assert the hard guarantees: the teacher is frozen,
never receives gradients, and the student does.

Environment variables:
    KD_TEACHER_WEIGHTS  path to a YOLO11x .pt (default: the repo's P-DESTRE best.pt)
    KD_STUDENT_INIT     path to a YOLO11n .pt (default: yolo11n.pt, auto-download)
"""

from __future__ import annotations

import os
import unittest
from pathlib import Path

import torch

from src.kd.adapters import (
    CompatibilityError,
    StudentAdapter,
    TeacherAdapter,
    check_compatibility,
    describe_models,
    resolve_device,
    student_forward_train,
    teacher_forward,
)

TEACHER_WEIGHTS = Path(
    os.environ.get("KD_TEACHER_WEIGHTS", "outputs/yolo11x_pdestre_finetune/best.pt")
)
STUDENT_INIT = os.environ.get("KD_STUDENT_INIT", "yolo11n.pt")


def _have_student() -> bool:
    """True if a student init is available (local file or downloadable name)."""
    return Path(STUDENT_INIT).is_file() or not STUDENT_INIT.endswith((".pt", ".pth"))


class TestDeviceResolution(unittest.TestCase):
    """Device resolution never silently upgrades/downgrades unexpectedly."""

    def test_cpu_resolves(self):
        self.assertEqual(resolve_device("cpu").type, "cpu")

    def test_cuda_without_gpu_falls_back(self):
        dev = resolve_device("cuda:0")
        if torch.cuda.is_available():
            self.assertEqual(dev.type, "cuda")
        else:
            self.assertEqual(dev.type, "cpu")


class TestHeadInfo(unittest.TestCase):
    """check_compatibility on a non-YOLO module fails loudly."""

    def test_non_detect_head_raises(self):
        model = torch.nn.Sequential(torch.nn.Linear(4, 4))
        with self.assertRaises(CompatibilityError):
            check_compatibility(model)


@unittest.skipUnless(_have_student(), "student init unavailable")
class TestStudentAdapter(unittest.TestCase):
    """Student adapter builds at nc=1 and produces grad-carrying outputs."""

    @classmethod
    def setUpClass(cls):
        cls.student = StudentAdapter.from_init(STUDENT_INIT, nc=1, imgsz=320, device="cpu")

    def test_head_info(self):
        info = self.student.head_info
        self.assertEqual(info.nc, 1)
        self.assertEqual(info.reg_max, 16)
        self.assertEqual(info.nl, 3)
        self.assertEqual(info.strides, (8.0, 16.0, 32.0))

    def test_forward_has_grad(self):
        x = torch.zeros(1, 3, 320, 320)
        out = student_forward_train(self.student, x)
        self.assertEqual(out["scores"].shape[1], 1)
        self.assertTrue(out["scores"].requires_grad)
        self.assertEqual(len(out["feats"]), 3)

    def test_param_counts(self):
        total, trainable = self.student.param_counts()
        self.assertGreater(total, 0)
        # Ultralytics freezes the DFL projection constant (model.<head>.dfl.conv.weight,
        # a fixed arange prior of size reg_max). Every other param must be trainable.
        frozen = [(n, p) for n, p in self.student.model.named_parameters() if not p.requires_grad]
        self.assertEqual(len(frozen), 1)
        self.assertIn("dfl.conv.weight", frozen[0][0])
        self.assertEqual(trainable, total - sum(p.numel() for _, p in frozen))


@unittest.skipUnless(TEACHER_WEIGHTS.is_file(), f"teacher weights missing: {TEACHER_WEIGHTS}")
@unittest.skipUnless(_have_student(), "student init unavailable")
class TestTeacherStudentPair(unittest.TestCase):
    """The real teacher/student pair: frozen teacher, grads only in student."""

    @classmethod
    def setUpClass(cls):
        cls.teacher = TeacherAdapter.from_checkpoint(TEACHER_WEIGHTS, imgsz=320, device="cpu")
        cls.student = StudentAdapter.from_init(STUDENT_INIT, nc=1, imgsz=320, device="cpu")

    def test_teacher_is_frozen(self):
        self.assertTrue(all(not p.requires_grad for p in self.teacher.model.parameters()))
        self.teacher.verify_frozen()

    def test_teacher_forward_no_grad(self):
        x = torch.zeros(1, 3, 320, 320)
        out = teacher_forward(self.teacher, x)
        self.assertFalse(out["scores"].requires_grad)
        self.assertFalse(out["boxes"].requires_grad)

    def test_teacher_forward_returns_normal_tensors(self):
        """Every teacher output (incl. feats) must be a normal, non-inference tensor."""
        x = torch.zeros(1, 3, 320, 320)
        out = teacher_forward(self.teacher, x)
        self.assertFalse(torch.is_inference(out["boxes"]), "boxes is still an inference tensor")
        self.assertFalse(torch.is_inference(out["scores"]), "scores is still an inference tensor")
        self.assertGreater(len(out["feats"]), 0)
        for i, feat in enumerate(out["feats"]):
            self.assertFalse(torch.is_inference(feat), f"feats[{i}] is still an inference tensor")

    def test_teacher_outputs_usable_in_grad_ops(self):
        """Normal (non-inference) teacher tensors must survive autograd-tracked ops."""
        x = torch.zeros(1, 3, 320, 320)
        out = teacher_forward(self.teacher, x)
        s = torch.zeros_like(out["scores"], requires_grad=True)
        # A no-detach subtract + backward would raise on inference tensors in some
        # torch versions; the clone makes this an ordinary graph op.
        loss = (s - out["scores"]).pow(2).mean() + out["feats"][0].float().mean() * 0.0
        loss.backward()
        self.assertIsNotNone(s.grad)

    def test_teacher_forward_does_not_alias_model_outputs(self):
        """Clones must be independent storage, not views of the model's tensors."""
        x = torch.zeros(1, 3, 320, 320)
        out = teacher_forward(self.teacher, x)
        before = out["scores"].clone()
        out["scores"].add_(1.0)  # mutate the returned tensor
        out2 = teacher_forward(self.teacher, x)
        # A fresh forward is unaffected by the previous mutation.
        self.assertTrue(torch.allclose(out2["scores"], before, atol=1e-6))

    def test_shapes_and_compatibility(self):
        compat = describe_models(self.teacher, self.student)
        self.assertTrue(compat["nc_match"])
        self.assertTrue(compat["strides_match"])
        self.assertTrue(compat["anchors_match"])

    def test_teacher_never_accumulates_grad_after_backward(self):
        x = torch.zeros(1, 3, 320, 320)
        t_out = teacher_forward(self.teacher, x)
        s_out = student_forward_train(self.student, x)
        # A loss touching both teacher and student outputs; teacher must stay clean.
        loss = (s_out["scores"] - t_out["scores"]).pow(2).mean()
        loss.backward()
        self.teacher.verify_frozen()
        self.assertTrue(any(p.grad is not None for p in self.student.model.parameters() if p.requires_grad))
        # Reset student grads for other tests.
        self.student.model.zero_grad(set_to_none=True)


if __name__ == "__main__":
    unittest.main()
