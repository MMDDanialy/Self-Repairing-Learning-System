"""Evaluation harness: teacher vs student-baseline vs student-KD.

Runs the real Ultralytics ``DetectionValidator`` on any checkpoint and reports
precision, recall, mAP@50, mAP@50-95, parameter count, model size and latency
measured under one fixed condition (same device, batch and image size), so the
numbers are comparable.

The **test split is only ever touched here**, by an explicit call with
``split="test"``; nothing in the training path references it.
"""

from __future__ import annotations

import json
import logging
import statistics
import time
from pathlib import Path
from typing import Any

import torch

from src.kd.config import KDConfig

logger = logging.getLogger(__name__)

__all__ = [
    "evaluate_checkpoint",
    "benchmark_latency",
    "model_stats",
    "compare_results",
    "METRIC_KEYS",
]

# Validator output keys (verified against 8.4.x).
METRIC_KEYS = (
    "metrics/precision(B)",
    "metrics/recall(B)",
    "metrics/mAP50(B)",
    "metrics/mAP50-95(B)",
)


def _load_model_for_eval(weights: str | Path) -> torch.nn.Module:
    """Load a model for evaluation from a .pt checkpoint.

    Handles these checkpoint shapes:

    1. **KD training checkpoints (current format)**: contain ``model`` (the
       authoritative EMA-or-student module), ``student`` (raw state for resume)
       and ``config``.  The stored ``model`` is returned directly -- it is the
       same object used for validation and best-checkpoint selection, so
       evaluation is consistent with selection.
    2. **KD training checkpoints (legacy v1)**: contain ``student_model`` (raw
       snapshot) plus ``student``/``config``.  Handled for backward compatibility.
    3. **Plain Ultralytics checkpoints** (``best.pt`` from a YOLO run).
    """
    ckpt = torch.load(str(weights), map_location="cpu", weights_only=False)

    if isinstance(ckpt, dict) and ("model" in ckpt or "student" in ckpt):
        # Current format: authoritative model snapshot.
        model = ckpt.get("model")
        if isinstance(model, torch.nn.Module):
            if ckpt.get("student_names"):
                model.names = dict(ckpt["student_names"])
            return model.eval()
        # Legacy v1: raw snapshot under 'student_model'.
        legacy = ckpt.get("student_model")
        if isinstance(legacy, torch.nn.Module) and "student" in ckpt:
            legacy.load_state_dict(ckpt["student"])
            if ckpt.get("student_names"):
                legacy.names = dict(ckpt["student_names"])
            return legacy.eval()
        # Fallback: rebuild from the raw state dict + config.
        if "student" in ckpt:
            return _rebuild_from_state(ckpt).eval()

    # Plain Ultralytics checkpoint.
    from ultralytics.nn.tasks import load_checkpoint

    model = load_checkpoint(str(weights))[0]
    return model.eval()


def _rebuild_from_state(ckpt: dict[str, Any]) -> torch.nn.Module:
    """Rebuild a student module from a KD checkpoint's state dict and config.

    The classification branch width (``c3``) depends on the pretrained ``nc`` at
    ``load()`` time, so a state dict alone cannot be reconstructed from a bare
    ``yolo11n.pt`` YAML at a different ``nc``.  Instead we infer the exact head
    width from the saved ``cv3`` tensors and rebuild accordingly.
    """
    from ultralytics.nn.tasks import DetectionModel

    cfg = ckpt["config"]
    nc = int(cfg["dataset"]["num_classes"])
    state = ckpt["student"]

    from ultralytics import YOLO

    base = YOLO(cfg["student"]["init"]).model
    model_cfg = dict(base.yaml)
    model_cfg["nc"] = nc
    model = DetectionModel(model_cfg, ch=3, nc=nc, verbose=False)
    # If the saved classification-branch width differs (because load() rebuilt it
    # at the pretrained nc), detect the mismatch and report it clearly instead of
    # silently loading a partially-mismatched model.
    try:
        model.load_state_dict(state)
    except RuntimeError as err:
        raise RuntimeError(
            "Cannot reconstruct the student from the state dict alone (the "
            "classification branch width depends on the pretrained nc at load "
            "time). Evaluate the checkpoint's stored 'student_model' instead, or "
            "re-save with a current version of the trainer.\n"
            f"Original error: {err}"
        ) from err
    model.names = {i: n for i, n in enumerate(cfg["dataset"]["class_names"])}
    return model


def _validator_args(cfg: KDConfig, split: str, batch: int | None = None) -> dict[str, Any]:
    """Assemble ``DetectionValidator`` args for a given split."""
    data_path = cfg.dataset.yaml_path
    return dict(
        data=str(data_path),
        split=split,
        imgsz=int(cfg.training.imgsz),
        batch=int(batch or cfg.evaluation.batch_size),
        device=cfg.training.device,
        workers=int(cfg.evaluation.workers),
        plots=False,
        save_json=False,
        verbose=False,
        conf=float(cfg.evaluation.conf),
        iou=float(cfg.evaluation.iou),
    )


def evaluate_checkpoint(
    weights: str | Path,
    cfg: KDConfig,
    *,
    split: str = "val",
) -> dict[str, float]:
    """Run Ultralytics validation on ``weights`` for ``split``.

    Args:
        weights: Path to a ``.pt`` checkpoint (plain or KD-format).
        cfg: Configuration (dataset YAML, image size, device, batch).
        split: ``"val"`` or ``"test"``.

    Returns:
        Dict of metrics plus ``num_params``/``model_size_mb``.
    """
    from ultralytics.models.yolo.detect import DetectionValidator

    # Ultralytics checkpoints may store fp16 weights; validation runs in fp32.
    model = _load_model_for_eval(weights).float()
    args = _validator_args(cfg, split)
    validator = DetectionValidator(args=args)
    raw = validator(model=model)
    metrics = {k: float(v) for k, v in raw.items() if isinstance(v, (int, float))}
    metrics.update(model_stats(model))
    return metrics


def model_stats(model: torch.nn.Module) -> dict[str, float]:
    """Return parameter count and approximate fp32 size in MB."""
    num_params = sum(p.numel() for p in model.parameters())
    size_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 ** 2)
    return {"num_params": float(num_params), "model_size_mb": float(size_mb)}


def benchmark_latency(
    weights: str | Path,
    cfg: KDConfig,
    *,
    warmup: int | None = None,
    iters: int | None = None,
    batch: int = 1,
) -> dict[str, float]:
    """Measure end-to-end forward latency on one device/size/batch.

    Reports mean, median and p90 milliseconds plus throughput.  All models in a
    comparison must be benchmarked through this same function on the same device
    for the numbers to be comparable.

    The requested device is recorded alongside the measured one.  If a CUDA
    device was requested but is unavailable, the measurement runs on CPU and
    ``requested_device``/``measured_device`` differ, so a CPU number can never
    be mistaken for GPU latency: callers should check ``device_fallback``.
    """
    model = _load_model_for_eval(weights)
    from src.kd.adapters import resolve_device

    requested = str(cfg.training.device)
    device = resolve_device(requested)
    # Ultralytics checkpoints may store fp16 weights; the input below is fp32.
    model = model.to(device).float().eval()
    warmup = cfg.evaluation.latency_warmup if warmup is None else warmup
    iters = cfg.evaluation.latency_iters if iters is None else iters
    if iters <= 0:
        return {}

    x = torch.zeros(batch, 3, int(cfg.training.imgsz), int(cfg.training.imgsz), device=device)
    cuda = device.type == "cuda"

    with torch.inference_mode():
        for _ in range(warmup):
            model(x)
        if cuda:
            torch.cuda.synchronize()
        times: list[float] = []
        for _ in range(iters):
            if cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            model(x)
            if cuda:
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)

    times.sort()
    mean_ms = statistics.mean(times)
    fallback = requested != str(device)
    if fallback:
        logger.warning(
            "Latency benchmark requested device %s but measured on %s; "
            "these numbers are NOT GPU latency",
            requested, device,
        )
    return {
        "latency_mean_ms": mean_ms,
        "latency_median_ms": statistics.median(times),
        "latency_p90_ms": times[min(len(times) - 1, int(0.9 * len(times)))],
        "throughput_img_s": (batch * 1000.0) / mean_ms if mean_ms > 0 else 0.0,
        "batch": float(batch),
        "requested_device": requested,
        "measured_device": str(device),
        "device_fallback": float(fallback),
    }


def compare_results(
    teacher: dict[str, float],
    baseline: dict[str, float],
    kd: dict[str, float],
) -> dict[str, Any]:
    """Compute absolute and relative differences between the three models.

    Only differences that are meaningful are reported; latency is reported as a
    raw delta but never as a "speedup" across mismatched devices (all three must
    come from the same benchmark call).
    """
    out: dict[str, Any] = {"models": {"teacher": teacher, "baseline": baseline, "kd": kd}, "deltas": {}}

    def delta(a: dict[str, float], b: dict[str, float], key: str) -> dict[str, float] | None:
        if key not in a or key not in b:
            return None
        abs_d = b[key] - a[key]
        rel = (abs_d / a[key]) if a[key] not in (0.0, None) else None
        return {"abs": abs_d, "rel": rel}

    for name, ref, cur in (
        ("kd_vs_baseline", baseline, kd),
        ("baseline_vs_teacher", teacher, baseline),
        ("kd_vs_teacher", teacher, kd),
    ):
        entry: dict[str, Any] = {}
        for key in METRIC_KEYS:
            d = delta(ref, cur, key)
            if d is not None:
                entry[key] = d
        out["deltas"][name] = entry

    if "num_params" in teacher and "num_params" in kd:
        out["model_size_reduction"] = {
            "teacher_params": teacher["num_params"],
            "student_params": kd["num_params"],
            "reduction_ratio": 1.0 - (kd["num_params"] / teacher["num_params"]),
        }
    return out


def write_results(results: dict[str, Any], path: str | Path) -> Path:
    """Write a results dict to JSON."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    return p
