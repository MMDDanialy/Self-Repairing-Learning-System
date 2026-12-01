"""Differentiable detection and localization distillation losses (pure PyTorch).

The repository's previous ``src/distillation/ld_loss.py`` was NumPy-only, so it
could never back-propagate into a YOLO student.  This module re-implements the
losses with genuine ``torch`` operations and no ``.detach()`` on the student
path, so gradients flow to every student parameter.

Notation
--------
``B`` batch, ``A`` anchors (all pyramid levels concatenated in ``Detect`` order),
``K`` = ``reg_max`` DFL bins per box edge, ``C`` classes.

Detection KD -- foreground / classification knowledge
-----------------------------------------------------
YOLO's classification head emits, per anchor, ``C`` **independent** class
logits trained with binary cross-entropy (a multi-label sigmoid head), *not* a
single categorical distribution.  We therefore distil the per-class Bernoulli
probabilities ``p_c = sigmoid(z_c)`` with a temperature-scaled binary KL, summed
over classes and averaged over anchors::

      p_t = sigmoid(z_t / T),  p_s = sigmoid(z_s / T)
      L_cls = T^2 * mean_a sum_c [ p_t*log(p_t/p_s) + (1-p_t)*log((1-p_t)/(1-p_s)) ]

This is exactly ``KL(Bernoulli(p_t) || Bernoulli(p_s))`` per class, so it is
non-negative in exact arithmetic and zero iff the distributions match.  It also
handles ``C == 1`` uniformly (a softmax over one logit is identically 1 and
carries no signal, which is why the categorical form was wrong).  The ``T^2``
factor keeps the gradient magnitude comparable to the un-scaled loss.

Localization KD -- DFL box distributions
----------------------------------------
``Detect`` predicts, per anchor and per edge ``e in {l,t,r,b}``, a ``K``-way
logit vector over discrete offset bins.  The DFL expectation recovers the
continuous offset.  Distilling the **distribution** transfers localization
knowledge that the decoded box cannot (the teacher's uncertainty over bins).
Following LD (CVPR 2022) with a DFL parameterisation::

      L_loc = T^2 * sum_e KL( softmax(z_t^e / T) || softmax(z_s^e / T) )

computed per anchor, then **confidence-weighted** and averaged::

      w_a = sigmoid(z_t^cls_a)                # teacher foreground confidence
      m_a = 1[w_a >= tau]                     # confidence-aware mask
      L_loc = sum_a m_a * w_a * L_loc_a / (sum_a m_a * w_a + eps)

Why confidence-aware masking: anchors far from any object carry only
"background" DFL noise; distilling their near-uniform distributions wastes
capacity and injects label noise.  Weighting by the teacher's own foreground
probability is the standard, evidence-based choice.
"""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn.functional as F

__all__ = [
    "distillation_scale",
    "detection_kd_loss",
    "localization_kd_loss",
    "dfl_expectation",
    "dfl_to_ltrb",
]

_EPS = 1e-9


def distillation_scale(lambda_weight: float, epoch_scale: float) -> float:
    """Return the effective weight ``lambda * epoch_scale`` for one loss.

    ``epoch_scale`` is produced by :meth:`DistillationConfig.weight_for_epoch`
    (0 during warm-up, ramping to 1).
    """
    return float(lambda_weight) * float(epoch_scale)


def _bernoulli_kl(
    student_logits: torch.Tensor, teacher_logits: torch.Tensor, temperature: float
) -> torch.Tensor:
    """Per-element ``KL(Bernoulli(sigmoid(z_t/T)) || Bernoulli(sigmoid(z_s/T)))``.

    YOLO detection heads emit independent per-class logits trained with BCE, so
    the correct distillation is a binary KL per class rather than a categorical
    KL.  Uses ``logsigmoid`` for numerical stability.
    """
    z_t = teacher_logits.detach() / temperature
    z_s = student_logits / temperature
    p_t = torch.sigmoid(z_t)
    log_p_t = F.logsigmoid(z_t)
    log_1mp_t = F.logsigmoid(-z_t)
    log_p_s = F.logsigmoid(z_s)
    log_1mp_s = F.logsigmoid(-z_s)
    return p_t * (log_p_t - log_p_s) + (1.0 - p_t) * (log_1mp_t - log_1mp_s)


def detection_kd_loss(
    student_scores: torch.Tensor,
    teacher_scores: torch.Tensor,
    temperature: float = 2.0,
    reduction: Literal["mean", "sum"] = "mean",
) -> torch.Tensor:
    """Detection KD on classification logits (see module docstring).

    Args:
        student_scores: ``(B, C, A)`` student class logits (grad-carrying).
        teacher_scores: ``(B, C, A)`` teacher class logits (no grad required).
        temperature: Softening temperature ``T > 0``.
        reduction: ``"mean"`` averages over batch and anchors; ``"sum"`` sums
            over them (matching the batch-summed Ultralytics detection loss).

    Returns:
        Scalar loss tensor.  Identically 0 only when the distributions match.

    Raises:
        ValueError: On shape mismatch, non-positive temperature, or bad reduction.
    """
    if student_scores.shape != teacher_scores.shape:
        raise ValueError(
            f"detection_kd_loss shape mismatch: student {tuple(student_scores.shape)} "
            f"vs teacher {tuple(teacher_scores.shape)}"
        )
    if temperature <= 0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if reduction not in ("mean", "sum"):
        raise ValueError(f"reduction must be 'mean' or 'sum', got {reduction!r}")
    if student_scores.numel() == 0:
        return student_scores.sum() * 0.0

    t = float(temperature)
    # Independent Bernoulli KL per (batch, class, anchor), summed over classes.
    kl = _bernoulli_kl(student_scores, teacher_scores, t).sum(dim=1)  # (B, A)

    scaled = (t * t) * kl
    return scaled.sum() if reduction == "sum" else scaled.mean()


def _foreground_weights(
    teacher_scores: torch.Tensor, threshold: float
) -> torch.Tensor:
    """Return per-anchor confidence weights ``(B, A)`` with masking applied.

    YOLO detection heads emit **independent per-class logits trained with BCE**
    (multi-label), not a categorical softmax.  The correct foreground proxy is
    therefore ``max_c sigmoid(z_c)`` for any number of classes; a softmax over
    the class axis would always sum to 1 and mark every anchor (including pure
    background) as foreground.  The single-class case is the same expression
    specialised to ``C == 1``.
    """
    fg = torch.sigmoid(teacher_scores.detach()).amax(dim=1)  # (B, A)
    mask = (fg >= float(threshold)).to(fg.dtype)
    return fg * mask


def localization_kd_loss(
    student_boxes: torch.Tensor,
    teacher_boxes: torch.Tensor,
    teacher_scores: torch.Tensor,
    temperature: float = 1.0,
    fg_threshold: float = 0.10,
    reduction: Literal["weighted_mean", "sum"] = "weighted_mean",
) -> torch.Tensor:
    """Confidence-weighted DFL-distribution localization KD.

    Args:
        student_boxes: ``(B, 4*K, A)`` raw DFL logits (grad-carrying).
        teacher_boxes: ``(B, 4*K, A)`` raw DFL logits from the teacher.
        teacher_scores: ``(B, C, A)`` teacher class logits, used for weighting.
        temperature: Softening temperature ``T > 0``.
        fg_threshold: Minimum teacher foreground probability to include an anchor.
        reduction: ``"weighted_mean"`` normalises by the summed weight (scale-free);
            ``"sum"`` sums the weighted per-anchor KL (matches the batch-summed
            detection loss when combined with the per-batch anchor count).

    Returns:
        Scalar loss tensor.

    Raises:
        ValueError: On shape mismatch or invalid parameters.
    """
    if student_boxes.shape != teacher_boxes.shape:
        raise ValueError(
            f"localization_kd_loss shape mismatch: student {tuple(student_boxes.shape)} "
            f"vs teacher {tuple(teacher_boxes.shape)}"
        )
    if student_boxes.dim() != 3 or student_boxes.shape[1] % 4 != 0:
        raise ValueError(
            f"box tensors must be (B, 4*K, A) with 4*K divisible by 4, got {tuple(student_boxes.shape)}"
        )
    if temperature <= 0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if reduction not in ("weighted_mean", "sum"):
        raise ValueError(f"reduction must be 'weighted_mean' or 'sum', got {reduction!r}")
    if teacher_scores.shape[0] != student_boxes.shape[0] or teacher_scores.shape[-1] != student_boxes.shape[-1]:
        raise ValueError(
            f"teacher_scores {tuple(teacher_scores.shape)} incompatible with boxes "
            f"{tuple(student_boxes.shape)}"
        )

    b, c4, a = student_boxes.shape
    k = c4 // 4
    t = float(temperature)

    # (B, 4, K, A) then softmax over K
    s = student_boxes.view(b, 4, k, a) / t
    t_logits = teacher_boxes.detach().view(b, 4, k, a) / t
    log_p_t = F.log_softmax(t_logits, dim=2)
    log_p_s = F.log_softmax(s, dim=2)
    p_t = log_p_t.exp()
    # KL summed over bins and edges, one value per anchor
    kl_per_anchor = (p_t * (log_p_t - log_p_s)).sum(dim=2).sum(dim=1)  # (B, A)

    weights = _foreground_weights(teacher_scores, fg_threshold)  # (B, A)
    weighted = kl_per_anchor * weights
    if reduction == "sum":
        return (t * t) * weighted.sum()
    weight_sum = weights.sum()
    if weight_sum <= 0:
        # Keep the graph alive but contribute nothing. Compute the zero in fp32:
        # student_boxes may be fp16 under AMP, and a raw .sum() over B*4*K*A
        # elements can overflow fp16 to inf, making inf*0.0 = nan.
        return student_boxes.float().sum() * 0.0
    return (t * t) * (weighted.sum() / (weight_sum + _EPS))


def dfl_expectation(box_logits: torch.Tensor) -> torch.Tensor:
    """Return the DFL expectation ``sum_k k * softmax(logits)_k`` over the last dim.

    Args:
        box_logits: ``(..., K)`` logits over bin offsets.

    Returns:
        Tensor of shape ``(...)`` holding the expected (continuous) offset.
    """
    k = box_logits.shape[-1]
    proj = torch.arange(k, device=box_logits.device, dtype=box_logits.dtype)
    return (box_logits.softmax(dim=-1) * proj).sum(dim=-1)


def dfl_to_ltrb(box_logits: torch.Tensor) -> torch.Tensor:
    """Convert ``(B, 4*K, A)`` DFL logits into per-edge offsets ``(B, 4, A)``."""
    b, c4, a = box_logits.shape
    k = c4 // 4
    # (B, 4, K, A) -> bins (K) are dim 2, so move them last for the expectation.
    logits = box_logits.view(b, 4, k, a).permute(0, 1, 3, 2)  # (B, 4, A, K)
    return dfl_expectation(logits)  # (B, 4, A)
