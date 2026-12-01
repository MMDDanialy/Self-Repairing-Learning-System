"""Tests for the real (PyTorch) KD losses: detection, localization, feature.

These tests assert the mathematical properties that matter for training:
finite values, non-negativity in exact arithmetic, correct zero at identical
distributions, gradient flow into the student tensor, confidence-aware masking,
and numerical stability under extreme logits.  No NumPy is used inside the
losses; these tests use ``torch`` only.
"""

from __future__ import annotations

import unittest

import torch

from src.kd.feature_alignment import FeatureDistiller, feature_kd_loss
from src.kd.losses import (
    _foreground_weights,
    detection_kd_loss,
    dfl_expectation,
    dfl_to_ltrb,
    localization_kd_loss,
)


class TestDetectionKD(unittest.TestCase):
    """Detection (foreground/classification) distillation loss."""

    def test_single_class_identical_is_zero(self):
        z = torch.randn(2, 1, 100)
        loss = detection_kd_loss(z.clone(), z.clone(), temperature=2.0)
        self.assertEqual(float(loss), 0.0)

    def test_single_class_divergence_positive_and_finite(self):
        t = torch.zeros(2, 1, 100)
        s = torch.full((2, 1, 100), 8.0, requires_grad=True)
        loss = detection_kd_loss(s, t, temperature=1.0)
        self.assertGreater(float(loss), 0.0)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(s.grad)
        self.assertGreater(float(s.grad.abs().sum()), 0.0)

    def test_multi_class_identical_is_zero(self):
        z = torch.randn(2, 5, 100)
        loss = detection_kd_loss(z.clone(), z.clone(), temperature=2.0)
        self.assertEqual(float(loss), 0.0)

    def test_multi_class_nonnegative(self):
        torch.manual_seed(0)
        for _ in range(5):
            t = torch.randn(2, 5, 50)
            s = torch.randn(2, 5, 50)
            loss = float(detection_kd_loss(s, t, temperature=2.0))
            # KL is >= 0 in exact arithmetic; allow tiny fp slack.
            self.assertGreaterEqual(loss, -1e-6)

    def test_multi_class_is_independent_sigmoid_not_softmax(self):
        """Multi-class KD must be a per-class Bernoulli KL, not a softmax KL.

        Construct a case where the two formulations differ: teacher and student
        share the *same ranking* but different scales, so softmax-KL is near zero
        while the independent-sigmoid KL is clearly positive.
        """
        teacher = torch.full((1, 4, 1), -6.0)   # all classes confident-background
        student = torch.full((1, 4, 1), 6.0)    # all classes confident-foreground
        loss = float(detection_kd_loss(student, teacher, temperature=1.0))
        # Softmax over 4 equal logits is uniform for both -> softmax-KL ~ 0.
        # Independent sigmoid KL between p_t=0.0025 and p_s=0.9975 is large.
        self.assertGreater(loss, 1.0)

    def test_multi_class_bernoulli_matches_manual(self):
        """detection_kd_loss must equal the manual per-class Bernoulli KL sum."""
        torch.manual_seed(1)
        t = torch.randn(2, 3, 7)
        s = torch.randn(2, 3, 7)
        T = 2.0
        loss = float(detection_kd_loss(s, t, temperature=T))
        p_t = torch.sigmoid(t / T)
        p_s = torch.sigmoid(s / T)
        manual = (p_t * (torch.log(p_t) - torch.log(p_s))
                  + (1 - p_t) * (torch.log1p(-p_t) - torch.log1p(-p_s)))
        manual = (T * T) * manual.sum(dim=1).mean()  # sum over classes, mean over (B, A)
        self.assertAlmostEqual(loss, float(manual), places=5)

    def test_single_class_equals_bernoulli_multi_class(self):
        """C=1 must match the general per-class Bernoulli KL on a C=1 tensor."""
        torch.manual_seed(2)
        t = torch.randn(2, 1, 10)
        s = torch.randn(2, 1, 10)
        T = 2.0
        p_t = torch.sigmoid(t / T)
        p_s = torch.sigmoid(s / T)
        manual = (p_t * (torch.log(p_t) - torch.log(p_s))
                  + (1 - p_t) * (torch.log1p(-p_t) - torch.log1p(-p_s)))
        manual = (T * T) * manual.sum(dim=1).mean()
        self.assertAlmostEqual(
            float(detection_kd_loss(s, t, temperature=T)), float(manual), places=5
        )

    def test_shape_mismatch_raises(self):
        with self.assertRaises(ValueError):
            detection_kd_loss(torch.randn(2, 1, 10), torch.randn(2, 1, 11))

    def test_invalid_temperature_raises(self):
        with self.assertRaises(ValueError):
            detection_kd_loss(torch.randn(2, 1, 10), torch.randn(2, 1, 10), temperature=0.0)

    def test_reduction_modes(self):
        t = torch.randn(2, 3, 20)
        s = torch.randn(2, 3, 20)
        mean = detection_kd_loss(s, t, reduction="mean")
        total = detection_kd_loss(s, t, reduction="sum")
        # "sum" sums over (B, A); "mean" averages over (B, A). The per-element KL
        # is summed over classes in both, so sum == mean * (B * A).
        n = s.shape[0] * s.shape[2]
        self.assertAlmostEqual(float(total), float(mean) * n, places=3)

    def test_extreme_logits_finite(self):
        t = torch.full((1, 1, 10), 1e4)
        s = torch.full((1, 1, 10), -1e4)
        loss = detection_kd_loss(s, t, temperature=1.0)
        self.assertTrue(torch.isfinite(loss))


class TestLocalizationKD(unittest.TestCase):
    """DFL-distribution localization distillation."""

    def setUp(self):
        torch.manual_seed(0)
        self.b, self.a, self.k = 2, 100, 16
        self.t_boxes = torch.randn(self.b, 4 * self.k, self.a)
        # Confident teacher on anchors 10..30, background elsewhere.
        self.t_scores = torch.full((self.b, 1, self.a), -6.0)
        self.t_scores[:, 0, 10:30] = 2.5

    def test_identical_is_zero(self):
        loss = localization_kd_loss(
            self.t_boxes.clone(), self.t_boxes, self.t_scores, temperature=1.0, fg_threshold=0.1
        )
        self.assertEqual(float(loss), 0.0)

    def test_divergence_positive_and_grad(self):
        s = torch.randn_like(self.t_boxes).requires_grad_(True)
        loss = localization_kd_loss(s, self.t_boxes, self.t_scores, 1.0, 0.1)
        self.assertGreater(float(loss), 0.0)
        loss.backward()
        self.assertIsNotNone(s.grad)
        self.assertGreater(float(s.grad.abs().sum()), 0.0)

    def test_masking_zero_gradient_on_background_anchors(self):
        s = torch.randn_like(self.t_boxes).requires_grad_(True)
        loss = localization_kd_loss(s, self.t_boxes, self.t_scores, 1.0, fg_threshold=0.1)
        loss.backward()
        grad = s.grad.view(self.b, 4, self.k, self.a)
        # Background anchor 0 has teacher prob ~0.0025 < 0.1 -> no gradient.
        self.assertEqual(float(grad[:, :, :, 0].norm()), 0.0)
        # Confident anchor 15 has gradient.
        self.assertGreater(float(grad[:, :, :, 15].norm()), 0.0)

    def test_all_background_yields_zero_but_keeps_graph(self):
        t_scores = torch.full((1, 1, 50), -10.0)  # everything background
        s = torch.randn(1, 4 * self.k, 50, requires_grad=True)
        t = torch.randn(1, 4 * self.k, 50)
        loss = localization_kd_loss(s, t, t_scores, 1.0, 0.1)
        self.assertEqual(float(loss), 0.0)
        loss.backward()  # must not raise; graph stays valid
        self.assertIsNotNone(s.grad)

    def test_shape_mismatch_raises(self):
        with self.assertRaises(ValueError):
            localization_kd_loss(torch.randn(1, 64, 10), torch.randn(1, 64, 11), torch.randn(1, 1, 10))

    def test_extreme_logits_finite(self):
        s = torch.full((1, 64, 5), 1e4)
        t = torch.full((1, 64, 5), -1e4)
        scores = torch.zeros(1, 1, 5)
        scores[0, 0, 0] = 5.0  # make one anchor confident
        loss = localization_kd_loss(s, t, scores, 1.0, 0.1)
        self.assertTrue(torch.isfinite(loss))

    def test_dfl_helpers(self):
        logits = torch.zeros(1, 4 * 16, 3)
        ltrb = dfl_to_ltrb(logits)
        self.assertEqual(tuple(ltrb.shape), (1, 4, 3))
        # uniform distribution expectation is the mean of 0..K-1 = 7.5
        self.assertAlmostEqual(float(ltrb.mean()), 7.5, places=4)
        self.assertAlmostEqual(float(dfl_expectation(logits[0, :16, 0])), 7.5, places=4)

    def test_fp16_all_background_finite_loss_and_grad(self):
        """fp16 zero-weight fallback must not overflow to nan (AMP safety)."""
        b, k, a = 32, 16, 8400
        # Large-magnitude fp16 logits: a raw .sum() over B*4*K*A would overflow.
        s = torch.full((b, 4 * k, a), 40.0, dtype=torch.float16).requires_grad_(True)
        t = torch.randn(b, 4 * k, a, dtype=torch.float16)
        scores = torch.full((b, 1, a), -10.0, dtype=torch.float16)  # all background
        loss = localization_kd_loss(s, t, scores, 1.0, 0.1)
        self.assertEqual(float(loss), 0.0)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(s.grad)
        self.assertTrue(torch.isfinite(s.grad).all())

    def test_fp16_all_background_grad_connected_to_student(self):
        """The zero fallback must still be part of the student's graph."""
        s = torch.zeros(2, 4 * 16, 100, dtype=torch.float16, requires_grad=True)
        t = torch.zeros(2, 4 * 16, 100, dtype=torch.float16)
        scores = torch.full((2, 1, 100), -10.0, dtype=torch.float16)
        loss = localization_kd_loss(s, t, scores, 1.0, 0.1)
        self.assertTrue(loss.requires_grad)
        loss.backward()
        self.assertIsNotNone(s.grad)


class TestForegroundWeights(unittest.TestCase):
    """Confidence-aware foreground weighting for single- and multi-class heads."""

    def test_single_class_background_is_masked(self):
        t = torch.full((1, 1, 100), -8.0)  # sigmoid ~ 0.0003
        w = _foreground_weights(t, threshold=0.10)
        self.assertEqual(float(w.max()), 0.0)
        self.assertEqual(float((w > 0).float().mean()), 0.0)

    def test_single_class_foreground_is_kept(self):
        t = torch.full((1, 1, 100), 5.0)
        w = _foreground_weights(t, threshold=0.10)
        self.assertGreater(float(w.max()), 0.99)

    def test_multi_class_background_is_masked(self):
        """All-negative per-class logits are background; softmax would wrongly keep them."""
        t = torch.full((1, 5, 100), -8.0)  # independent sigmoids ~ 0.0003 each
        w = _foreground_weights(t, threshold=0.10)
        self.assertEqual(float(w.max()), 0.0)
        self.assertEqual(float((w > 0).float().mean()), 0.0)

    def test_multi_class_one_confident_class_is_kept(self):
        t = torch.full((1, 5, 100), -8.0)
        t[0, 2, :] = 5.0  # class 2 confident on every anchor
        w = _foreground_weights(t, threshold=0.10)
        self.assertGreater(float(w.max()), 0.99)
        self.assertEqual(float((w > 0).float().mean()), 1.0)


class TestFeatureKD(unittest.TestCase):
    """Feature distillation with projection and differing channels."""

    def test_different_channels_and_gradients(self):
        torch.manual_seed(0)
        s_feats = [torch.randn(2, c, 8, 8) for c in (64, 128, 256)]
        t_feats = [torch.randn(2, c, 8, 8) for c in (384, 768, 768)]
        distiller = FeatureDistiller([384, 768, 768], [64, 128, 256], levels=(0, 1, 2))
        loss, metrics = distiller(s_feats, t_feats)
        self.assertTrue(torch.isfinite(loss))
        self.assertIn("feat_level_0", metrics)
        loss.backward()
        proj_params = distiller.projector_parameters()
        self.assertGreater(len(proj_params), 0)
        self.assertTrue(all(p.grad is not None for p in proj_params))

    def test_spatial_mismatch_resampled(self):
        s = [torch.randn(2, 64, 20, 20)]
        t = [torch.randn(2, 384, 10, 10)]
        distiller = FeatureDistiller([384], [64], levels=(0,))
        loss, _ = distiller(s, t)
        self.assertTrue(torch.isfinite(loss))

    def test_identical_projected_features_minimised(self):
        feat = torch.randn(1, 64, 4, 4)
        teacher = torch.randn(1, 64, 4, 4)
        loss = feature_kd_loss(teacher.clone(), teacher)
        self.assertAlmostEqual(float(loss), 0.0, places=6)

    def test_shape_mismatch_raises(self):
        with self.assertRaises(ValueError):
            feature_kd_loss(torch.randn(1, 4, 4, 4), torch.randn(1, 5, 4, 4))

    def test_level_out_of_range_raises(self):
        with self.assertRaises(ValueError):
            FeatureDistiller([64], [32], levels=(2,))


if __name__ == "__main__":
    unittest.main()
