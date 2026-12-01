"""Real forward/backward integration check for the KD pipeline.

This is the end-to-end proof that the pieces compose with the *real* models: it
loads YOLO11x and YOLO11n, builds a batch from a handful of real images, runs
teacher + student, computes all three distillation losses, back-propagates, and
asserts that

* the loss is finite,
* student parameters receive gradients and change after one optimizer step,
* teacher parameters never receive gradients and never change.

It is used both as a pytest test (when a teacher checkpoint and images exist)
and as a CLI command (``python -m src.kd.integration_check``).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import torch

from src.kd.adapters import StudentAdapter, TeacherAdapter, student_forward_train, teacher_forward
from src.kd.config import KDConfig
from src.kd.data import build_datasets
from src.kd.feature_alignment import FeatureDistiller
from src.kd.losses import detection_kd_loss, localization_kd_loss

logger = logging.getLogger(__name__)

__all__ = ["run_integration_check"]


def _first_batch(dataset, batch_size: int) -> dict[str, Any]:
    """Pull one collated batch from an Ultralytics dataset."""
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        collate_fn=dataset.collate_fn, num_workers=0,
    )
    return next(iter(loader))


def run_integration_check(
    cfg: KDConfig,
    *,
    batch_size: int = 2,
    imgsz: int | None = None,
) -> dict[str, Any]:
    """Execute one real KD forward/backward step and return a verification report.

    Args:
        cfg: Validated configuration (needs a real teacher checkpoint and a
            dataset with at least ``batch_size`` images).
        batch_size: Images in the check batch.
        imgsz: Override image size (smaller is faster).

    Returns:
        A dict of checks, each with a boolean ``passed`` field.

    Raises:
        RuntimeError: If any check fails.
    """
    imgsz = int(imgsz or min(cfg.training.imgsz, 320))
    device = torch.device(cfg.training.device if torch.cuda.is_available() or cfg.training.device == "cpu" else "cpu")

    teacher = TeacherAdapter.from_checkpoint(cfg.teacher.weights, imgsz=imgsz, device=device)
    student = StudentAdapter.from_init(cfg.student.init, nc=cfg.dataset.num_classes, imgsz=imgsz, device=device)

    train_ds, _ = build_datasets(cfg)
    batch = _first_batch(train_ds, batch_size)
    images = batch["img"].to(device)
    if images.dtype == torch.uint8:
        images = images.float() / 255.0
    # Move label tensors to device for the detection loss.
    for key in ("batch_idx", "cls", "bboxes"):
        if key in batch and isinstance(batch[key], torch.Tensor):
            batch[key] = batch[key].to(device)

    report: dict[str, Any] = {}

    # --- teacher forward (frozen) ---
    t_out = teacher_forward(teacher, images)
    report["teacher_frozen_before"] = not any(p.requires_grad for p in teacher.model.parameters())
    report["teacher_out_requires_grad"] = any(
        v.requires_grad for v in t_out.values() if isinstance(v, torch.Tensor)
    )

    # --- student forward (grad) ---
    s_out = student_forward_train(student, images)
    report["student_out_requires_grad"] = s_out["scores"].requires_grad

    # --- losses ---
    det_loss, det_items = student.detection_loss(s_out, batch)
    l_det = detection_kd_loss(s_out["scores"], t_out["scores"], temperature=2.0)
    l_loc = localization_kd_loss(
        s_out["boxes"], t_out["boxes"], t_out["scores"], temperature=1.0, fg_threshold=0.10
    )
    # Report how many anchors the teacher considered foreground: if this is 0
    # the localization KD is legitimately zero (e.g. out-of-domain teacher), which
    # must be visible rather than silently read as "the loss was exercised".
    from src.kd.losses import _foreground_weights

    fg_weights = _foreground_weights(t_out["scores"], 0.10)
    report["localization_active_anchors"] = int((fg_weights > 0).sum().item())
    report["localization_active_fraction"] = float(
        (fg_weights > 0).float().mean().item()
    )
    t_feats = t_out["feats"]
    s_feats = s_out["feats"]
    distiller = FeatureDistiller(
        FeatureDistiller.infer_channels(t_feats),
        FeatureDistiller.infer_channels(s_feats),
        levels=tuple(range(len(s_feats))),
    ).to(device)
    l_feat, _ = distiller(s_feats, t_feats)

    total = det_loss.sum() + l_det + l_loc + l_feat
    report["losses"] = {
        "detection": float(det_loss.sum().detach()),
        "kd_detection": float(l_det.detach()),
        "kd_localization": float(l_loc.detach()),
        "kd_feature": float(l_feat.detach()),
        "total": float(total.detach()),
    }
    report["losses_finite"] = all(
        torch.isfinite(torch.tensor(v)) for v in report["losses"].values()
    )

    # --- snapshot params, step, compare ---
    s_name, s_param = next((n, p) for n, p in student.model.named_parameters() if p.requires_grad)
    t_name, t_param = next(iter(teacher.model.named_parameters()))
    s_before = s_param.detach().clone()
    t_before = t_param.detach().clone()

    params = [p for p in student.model.parameters() if p.requires_grad] + distiller.projector_parameters()
    opt = torch.optim.SGD(params, lr=0.05, momentum=0.0)
    opt.zero_grad(set_to_none=True)
    total.backward()
    report["student_receives_grad"] = s_param.grad is not None
    report["teacher_receives_grad"] = any(p.grad is not None for p in teacher.model.parameters())
    report["teacher_requires_grad"] = any(p.requires_grad for p in teacher.model.parameters())
    opt.step()

    report["student_param_changed"] = not torch.equal(s_before, s_param.detach())
    report["teacher_param_unchanged"] = torch.equal(t_before, t_param.detach())
    teacher.verify_frozen()
    report["teacher_verified_frozen_after_step"] = True

    checks = {
        "teacher_frozen_before": report["teacher_frozen_before"],
        "teacher_out_has_no_grad": not report["teacher_out_requires_grad"],
        "student_out_has_grad": report["student_out_requires_grad"],
        "losses_finite": report["losses_finite"],
        "student_receives_grad": report["student_receives_grad"],
        "teacher_receives_no_grad": not report["teacher_receives_grad"],
        "student_param_changed": report["student_param_changed"],
        "teacher_param_unchanged": report["teacher_param_unchanged"],
    }
    report["checks"] = checks
    report["passed"] = all(checks.values())
    if report["localization_active_anchors"] == 0:
        report["note_localization"] = (
            "Localization KD contributed 0 because the teacher assigned no anchor a "
            "foreground probability >= 0.10 on this batch (typically an out-of-domain "
            "teacher/image pair). The loss path is verified by unit tests with "
            "synthetic confident logits; on in-domain P-DESTRE data it is non-zero."
        )

    failed = [k for k, ok in checks.items() if not ok]
    if failed:
        raise RuntimeError(f"Integration check failed: {failed}\nReport: {json.dumps(report, indent=2)}")
    return report


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for the real integration check."""
    from src.kd.config import load_config

    parser = argparse.ArgumentParser(description="Run the real KD integration check.")
    parser.add_argument("--config", type=Path, required=True, help="KD config JSON")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--imgsz", type=int, default=None)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    cfg = load_config(args.config)
    report = run_integration_check(cfg, batch_size=args.batch_size, imgsz=args.imgsz)
    print(json.dumps(report, indent=2))
    print("INTEGRATION CHECK PASSED" if report["passed"] else "INTEGRATION CHECK FAILED")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
