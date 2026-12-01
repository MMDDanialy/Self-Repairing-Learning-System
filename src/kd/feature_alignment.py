"""Feature distillation with trainable channel/spatial alignment.

YOLO11x and YOLO11n have **different neck channel widths** -- verified at
runtime as 384/768/768 for the teacher and 64/128/256 for the student on the
same input.  Spatial sizes do match (same strides [8, 16, 32]) when teacher and
student receive the same augmented image, but we do not rely on that: the
projector resamples spatially when needed.

Design
------
For each selected pyramid level we build a small trainable projector::

    student_feat (B, C_s, H_s, W_s)
        -> 1x1 Conv(C_s -> C_t) -> GELU -> 1x1 Conv(C_t -> C_t) -> BN
        -> adaptive spatial resize to (H_t, W_t) when sizes differ
        -> feature_kd_loss(projected, teacher_feat)

The projectors are parameters of this module and must be handed to the
optimizer (the trainer does this via :meth:`FeatureDistiller.parameters`).

Loss
----
Normalised feature matching (default)::

    L_feat = mean_{c,h,w} [ (s_hat - t)^2 / (||t||^2 + eps) ]

where ``s_hat`` is the projected student feature and ``||t||^2`` is the
per-sample squared norm of the teacher feature.  Normalising by the teacher
norm makes the loss scale-free across levels with very different magnitudes,
so a single ``lambda_feat`` is meaningful for all three pyramid levels.

Why not every layer: distilling all backbone stages triples the projector cost
and transfers low-level texture that the student re-learns easily from data.
We distil the three **neck outputs feeding the detection head** (the
``Detect.f`` layers), which carry the representations the head actually uses.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F
from torch import nn

__all__ = ["FeatureProjector", "FeatureDistiller", "feature_kd_loss"]


class FeatureProjector(nn.Module):
    """Align a student feature map to a teacher feature map's shape and channels."""

    def __init__(self, student_channels: int, teacher_channels: int) -> None:
        """Build the 1x1-conv projection stack.

        Args:
            student_channels: Channel count of the student feature map.
            teacher_channels: Channel count of the teacher feature map.
        """
        super().__init__()
        self.student_channels = int(student_channels)
        self.teacher_channels = int(teacher_channels)
        self.proj = nn.Sequential(
            nn.Conv2d(self.student_channels, self.teacher_channels, kernel_size=1, bias=False),
            nn.GELU(),
            nn.Conv2d(self.teacher_channels, self.teacher_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(self.teacher_channels),
        )

    def forward(self, student_feat: torch.Tensor, teacher_size: tuple[int, int]) -> torch.Tensor:
        """Project and (if necessary) spatially resize ``student_feat``."""
        out = self.proj(student_feat)
        if tuple(out.shape[-2:]) != tuple(teacher_size):
            out = F.interpolate(out, size=teacher_size, mode="bilinear", align_corners=False)
        return out


def feature_kd_loss(
    student_feat: torch.Tensor,
    teacher_feat: torch.Tensor,
    normalize: bool = True,
) -> torch.Tensor:
    """Normalised MSE between projected student and teacher feature maps.

    Args:
        student_feat: ``(B, C, H, W)`` projected student feature (grad-carrying).
        teacher_feat: ``(B, C, H, W)`` teacher feature (detached internally).
        normalize: When True divide by the teacher's per-sample squared norm.

    Returns:
        Scalar loss tensor.

    Raises:
        ValueError: On shape mismatch.
    """
    if student_feat.shape != teacher_feat.shape:
        raise ValueError(
            f"feature_kd_loss shape mismatch: student {tuple(student_feat.shape)} "
            f"vs teacher {tuple(teacher_feat.shape)}"
        )
    teacher = teacher_feat.detach()
    diff = student_feat - teacher
    per_sample_mse = diff.pow(2).mean(dim=(1, 2, 3))  # (B,)
    if normalize:
        denom = teacher.pow(2).mean(dim=(1, 2, 3)).clamp_min(1e-6)  # (B,)
        return (per_sample_mse / denom).mean()
    return per_sample_mse.mean()


class FeatureDistiller(nn.Module):
    """Holds one :class:`FeatureProjector` per selected pyramid level.

    The number of levels, their ordering and the channel sizes are discovered
    from live teacher/student feature maps, so no architecture is hard-coded.
    """

    def __init__(
        self,
        teacher_channels: Sequence[int],
        student_channels: Sequence[int],
        levels: Sequence[int],
        normalize: bool = True,
    ) -> None:
        """Create projectors for ``levels`` (indices into the feature lists).

        Args:
            teacher_channels: Channel count per teacher pyramid level.
            student_channels: Channel count per student pyramid level.
            levels: Which level indices to distil (e.g. ``(0, 1, 2)``).
            normalize: Passed to :func:`feature_kd_loss`.
        """
        super().__init__()
        if len(teacher_channels) != len(student_channels):
            raise ValueError(
                f"teacher has {len(teacher_channels)} feature levels but student has "
                f"{len(student_channels)}"
            )
        self.levels = tuple(int(x) for x in levels)
        for lvl in self.levels:
            if lvl < 0 or lvl >= len(teacher_channels):
                raise ValueError(f"feature level {lvl} out of range for {len(teacher_channels)} levels")
        self.normalize = bool(normalize)
        self.projectors = nn.ModuleList(
            [
                FeatureProjector(student_channels[lvl], teacher_channels[lvl])
                for lvl in self.levels
            ]
        )

    def forward(
        self,
        student_feats: Sequence[torch.Tensor],
        teacher_feats: Sequence[torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute the summed feature KD loss over all selected levels.

        Args:
            student_feats: Student pyramid feature maps (grad-carrying).
            teacher_feats: Teacher pyramid feature maps.

        Returns:
            ``(total_loss, per_level_metrics)`` where metrics are detached floats.
        """
        if len(student_feats) != len(teacher_feats):
            raise ValueError(
                f"student produced {len(student_feats)} feature maps, teacher {len(teacher_feats)}"
            )
        total = student_feats[0].sum() * 0.0  # keeps grad graph & device
        metrics: dict[str, float] = {}
        for proj, lvl in zip(self.projectors, self.levels):
            t_feat = teacher_feats[lvl]
            projected = proj(student_feats[lvl], tuple(t_feat.shape[-2:]))
            level_loss = feature_kd_loss(projected, t_feat, normalize=self.normalize)
            total = total + level_loss
            metrics[f"feat_level_{lvl}"] = float(level_loss.detach())
        metrics["feat_total"] = float(total.detach())
        return total, metrics

    def projector_parameters(self) -> list[nn.Parameter]:
        """Return the trainable projector parameters (for the optimizer)."""
        return [p for p in self.parameters() if p.requires_grad]

    @staticmethod
    def infer_channels(feats: Sequence[torch.Tensor]) -> list[int]:
        """Return the channel count of each feature map."""
        return [int(f.shape[1]) for f in feats]
