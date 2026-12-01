"""Real training engine for YOLO11x -> YOLO11n knowledge distillation.

This module owns the training loop, optimiser/scheduler, AMP, EMA, checkpointing
and resume.  It never falls back to a mock path: if the teacher checkpoint, the
dataset or CUDA is unavailable, construction raises with a clear message.

Loss composition (all terms are batch-summed so their magnitudes are directly
comparable to Ultralytics' own detection loss)::

    L_total = L_detection
            + s * B * ( lambda_det  * L_kd_detection
                      + lambda_loc  * L_kd_localization
                      + lambda_feat * L_kd_feature )

where ``B`` is the batch size (Ultralytics' detection loss is already multiplied
by batch size internally, so multiplying the per-anchor-mean KD terms by ``B``
puts every term on the same footing) and ``s`` is the epoch-dependent KD scale
(``DistillationConfig.weight_for_epoch``: 0 during warm-up, then a linear ramp).

Gradients flow **only** into the student parameters and the feature projectors.
The teacher is frozen and every teacher forward runs under ``inference_mode``.
"""

from __future__ import annotations

import json
import logging
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.kd.adapters import (
    StudentAdapter,
    TeacherAdapter,
    describe_models,
    student_forward_train,
    teacher_forward,
)
from src.kd.config import KDConfig
from src.kd.data import build_datasets, num_batches
from src.kd.feature_alignment import FeatureDistiller
from src.kd.losses import detection_kd_loss, localization_kd_loss
from src.kd.teacher_cache import TeacherCache

logger = logging.getLogger(__name__)

__all__ = ["KDTrainer", "TrainState", "set_seed"]


def _label_path_for(image_path: Path) -> Path | None:
    """Map a YOLO image path to its label file, or ``None`` if undeterminable.

    Mirrors Ultralytics' layout convention: an ``images`` directory component is
    swapped for ``labels`` and the image suffix replaced by ``.txt``.  When the
    image does not live under an ``images`` directory, the parent-relative path
    is kept (``<dir>/<stem>.txt``).
    """
    stem = image_path.with_suffix(".txt")
    parts = list(stem.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            return Path(*parts)
    return stem


def _has_valid_label(image_path: Path) -> bool:
    """Return True if the image has a YOLO label file with >= 1 valid box line.

    A line is valid when it has exactly 5 fields, class id is a non-negative
    integer, and the four normalised coordinates are finite floats in [0, 1].
    Empty or all-comment files count as unlabelled.
    """
    label = _label_path_for(image_path)
    if label is None or not label.is_file():
        return False
    try:
        text = label.read_text(encoding="utf-8")
    except OSError:
        return False
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        if len(fields) != 5:
            continue
        try:
            cls = int(float(fields[0]))
            coords = [float(v) for v in fields[1:]]
        except ValueError:
            continue
        if cls < 0 or not all(math.isfinite(c) and 0.0 <= c <= 1.0 for c in coords):
            continue
        return True
    return False


def _select_labelled_images(image_files: list[str], limit: int, yaml_path: Path) -> list[str]:
    """Return up to ``limit`` image paths that have valid non-empty labels.

    Relative entries in ``image_files`` are resolved against the dataset YAML's
    directory, matching how the training YAML is interpreted.
    """
    base = Path(yaml_path).resolve().parent
    selected: list[str] = []
    for entry in image_files:
        candidate = Path(entry)
        resolved = candidate if candidate.is_absolute() else (base / candidate)
        if _has_valid_label(resolved):
            selected.append(entry)
            if len(selected) >= limit:
                break
    return selected


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and Torch RNGs for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _rng_state() -> dict[str, Any]:
    """Capture RNG state for checkpoint resume."""
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: dict[str, Any]) -> None:
    """Restore RNG state captured by :func:`_rng_state`."""
    if not state:
        return
    try:
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["torch"])
        if torch.cuda.is_available() and "cuda" in state:
            torch.cuda.set_rng_state_all(state["cuda"])
    except (KeyError, TypeError, RuntimeError) as err:  # pragma: no cover - defensive
        logger.warning("Could not fully restore RNG state: %s", err)


class TrainState:
    """Mutable training progress shared across epochs and checkpoints."""

    def __init__(self, start_epoch: int = 0, best_fitness: float = -1.0) -> None:
        """Initialise progress counters."""
        self.start_epoch = int(start_epoch)
        self.best_fitness = float(best_fitness)
        self.global_step = 0
        self.history: list[dict[str, Any]] = []


class KDTrainer:
    """End-to-end KD trainer.

    Example:
        >>> cfg = load_config("configs/kd/student_kd.json")
        >>> trainer = KDTrainer(cfg)
        >>> trainer.fit()
    """

    def __init__(self, cfg: KDConfig, *, resume_from: str | Path | None = None) -> None:
        """Build teacher, student, projectors, optimizer and loaders.

        Args:
            cfg: Validated configuration.
            resume_from: Optional checkpoint path to resume from.
        """
        self.cfg = cfg
        cfg.validate(check_files=True)
        set_seed(cfg.training.seed)

        self.device = self._resolve_device(cfg.training.device)
        self.amp_enabled = bool(cfg.training.amp) and self.device.type == "cuda"
        if cfg.training.amp and not self.amp_enabled:
            logger.warning("AMP requested but device is %s; running in fp32", self.device.type)

        self.save_dir = Path(cfg.training.project) / cfg.training.name
        self.save_dir.mkdir(parents=True, exist_ok=True)

        logger.info("Building student from %s at nc=%d", cfg.student.init, cfg.dataset.num_classes)
        self.student = StudentAdapter.from_init(
            cfg.student.init, nc=cfg.dataset.num_classes,
            imgsz=cfg.training.imgsz, device=self.device,
        )

        # Only load the teacher when a KD loss is actually enabled. A baseline run
        # must not pay the ~114MB YOLO11x VRAM cost on a 15GB T4.
        if cfg.distillation.enabled:
            logger.info("Loading frozen teacher from %s", cfg.teacher.weights)
            self.teacher = TeacherAdapter.from_checkpoint(
                cfg.teacher.weights, imgsz=cfg.training.imgsz, device=self.device
            )
            compat = describe_models(self.teacher, self.student)
            logger.info("Model compatibility: %s", json.dumps(compat, default=str))
            if not compat["nc_match"]:
                raise RuntimeError(
                    f"Teacher nc={self.teacher.nc} != student nc={self.student.nc}; "
                    "distillation requires matching class counts"
                )
            if not compat["strides_match"]:
                raise RuntimeError(
                    f"Teacher strides {self.teacher.head_info.strides} != "
                    f"student strides {self.student.head_info.strides}"
                )
            self._compat = compat
        else:
            logger.info("Distillation disabled (all lambda weights are 0); teacher not loaded")
            self.teacher = None
            self._compat = {"distillation": "disabled"}

        # Feature projectors are built from live feature shapes (no hard-coding).
        self.feature_distiller: FeatureDistiller | None = None
        if cfg.distillation.lambda_feat > 0:
            self.feature_distiller = self._build_feature_distiller()

        self.criterion_args = self._make_loss_args()
        self.student.model.args = self.criterion_args

        self.train_loader, self.val_loader = self._build_loaders()
        self.steps_per_epoch = num_batches(len(self.train_loader.dataset), cfg.training.batch_size)
        if cfg.training.max_train_batches > 0:
            self.steps_per_epoch = min(self.steps_per_epoch, cfg.training.max_train_batches)

        self.optimizer = self._build_optimizer()
        self.scheduler = self._build_scheduler()
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp_enabled)
        self.ema = self._build_ema()

        self.state = TrainState()
        self.teacher_cache = TeacherCache()
        self._epoch_scale = 1.0
        if resume_from is not None:
            self.resume(resume_from)

    # ------------------------------------------------------------------ #
    # construction helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _resolve_device(device: str) -> torch.device:
        """Resolve a device string, failing clearly if CUDA was requested but absent."""
        dev = torch.device(device)
        if dev.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                f"CUDA device '{device}' requested but torch.cuda.is_available() is False. "
                "Set training.device='cpu' for a CPU run (much slower)."
            )
        return dev

    def _make_loss_args(self):
        """Build the hyperparameter namespace ``v8DetectionLoss`` reads."""
        from ultralytics.cfg import get_cfg

        ns = get_cfg()
        ns.box = float(self.cfg.training.box_gain)
        ns.cls = float(self.cfg.training.cls_gain)
        ns.dfl = float(self.cfg.training.dfl_gain)
        ns.imgsz = int(self.cfg.training.imgsz)
        return ns

    def _build_feature_distiller(self) -> FeatureDistiller:
        """Probe teacher/student features once to size the projectors."""
        with torch.inference_mode():
            dummy = torch.zeros(1, 3, self.cfg.training.imgsz, self.cfg.training.imgsz, device=self.device)
            t_out = teacher_forward(self.teacher, dummy)
        self.student.model.eval()
        with torch.no_grad():
            s_out = self.student.model(dummy)
        s_raw = s_out[1] if isinstance(s_out, tuple) else s_out
        self.student.model.train()
        teacher_channels = FeatureDistiller.infer_channels(t_out["feats"])
        student_channels = FeatureDistiller.infer_channels(s_raw["feats"])
        levels = self.cfg.distillation.feat_levels
        logger.info(
            "Feature distillation levels %s: teacher channels %s, student channels %s",
            levels, teacher_channels, student_channels,
        )
        return FeatureDistiller(
            teacher_channels, student_channels, levels,
            normalize=self.cfg.distillation.feat_normalize,
        ).to(self.device)

    def _build_loaders(self):
        """Build train/val loaders through the Ultralytics pipeline."""
        from ultralytics.data.build import build_dataloader

        train_ds, val_ds = build_datasets(self.cfg)
        train_loader = build_dataloader(
            train_ds, batch=self.cfg.training.batch_size, workers=self.cfg.training.workers,
            shuffle=True, rank=-1, drop_last=False, pin_memory=True, device=self.device,
        )
        val_loader = build_dataloader(
            val_ds, batch=self.cfg.evaluation.batch_size, workers=self.cfg.evaluation.workers,
            shuffle=False, rank=-1, drop_last=False, pin_memory=True, device=self.device,
        )
        return train_loader, val_loader

    def _trainable_params(self) -> list[torch.nn.Parameter]:
        """Return student params plus (when enabled) projector params."""
        params = [p for p in self.student.model.parameters() if p.requires_grad]
        if self.feature_distiller is not None:
            params += self.feature_distiller.projector_parameters()
        return params

    def _build_optimizer(self) -> torch.optim.Optimizer:
        """Build the optimizer over student + projector parameters only."""
        params = self._trainable_params()
        name = self.cfg.training.optimizer
        if name == "auto":
            name = "AdamW" if self.cfg.training.epochs < 50 else "SGD"
        lr = self.cfg.training.lr0
        if name == "SGD":
            return torch.optim.SGD(
                params, lr=lr, momentum=self.cfg.training.momentum,
                weight_decay=self.cfg.training.weight_decay, nesterov=True,
            )
        if name == "Adam":
            return torch.optim.Adam(
                params, lr=lr, weight_decay=self.cfg.training.weight_decay,
            )
        return torch.optim.AdamW(
            params, lr=lr, weight_decay=self.cfg.training.weight_decay,
        )

    def _build_scheduler(self):
        """Return a per-iteration LR lambda (warm-up + linear/cosine decay)."""
        tr = self.cfg.training
        total_steps = max(1, self.steps_per_epoch * tr.epochs)
        warmup_steps = max(0, int(tr.warmup_epochs * self.steps_per_epoch))
        lrf = tr.lrf

        def lr_lambda(step: int) -> float:
            if warmup_steps > 0 and step < warmup_steps:
                return (step + 1) / warmup_steps
            progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            progress = min(1.0, max(0.0, progress))
            if tr.scheduler == "cosine":
                return lrf + (1.0 - lrf) * 0.5 * (1.0 + math.cos(math.pi * progress))
            if tr.scheduler == "none":
                return 1.0
            return lrf + (1.0 - lrf) * (1.0 - progress)

        return torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)

    def _build_ema(self):
        """Build an EMA over the student (and projectors are not EMA'd)."""
        if not self.cfg.training.ema:
            return None
        from ultralytics.utils.torch_utils import ModelEMA

        ema = ModelEMA(self.student.model, decay=0.9999, tau=2000)
        return ema

    # ------------------------------------------------------------------ #
    # loss computation
    # ------------------------------------------------------------------ #
    def _kd_scale(self, epoch: int) -> float:
        """Epoch-dependent KD weight scale."""
        return self.cfg.distillation.weight_for_epoch(epoch)

    def compute_losses(
        self, batch: dict[str, Any], epoch: int
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Run one forward/backward-eligible step and return ``(total, metrics)``.

        The returned total is differentiable and can be ``.backward()``-ed.
        """
        images = batch["img"].to(self.device, non_blocking=True)
        # Ultralytics dataloaders yield uint8 HWC->CHW images; the stock trainer
        # converts to float [0,1] in preprocess(). Reproduce that here so the
        # student sees exactly the same input distribution as a baseline run.
        if images.dtype == torch.uint8:
            images = images.float() / 255.0
        dcfg = self.cfg.distillation
        scale = self._kd_scale(epoch)

        # ---- teacher (frozen, inference_mode) ----
        need_kd = scale > 0.0 and dcfg.enabled
        teacher_out: dict[str, Any] | None = None
        if need_kd:
            teacher_out = teacher_forward(self.teacher, images)

        # ---- student (gradients) ----
        preds = student_forward_train(self.student, images)

        # ---- detection loss ----
        det_loss, det_items = self.student.detection_loss(preds, batch)
        det_total = det_loss.sum()
        metrics: dict[str, float] = {k: float(v) for k, v in det_items.items()}

        kd_total = torch.zeros((), device=self.device)
        if need_kd and teacher_out is not None:
            batch_size = images.shape[0]
            l_det = torch.zeros((), device=self.device)
            l_loc = torch.zeros((), device=self.device)
            l_feat = torch.zeros((), device=self.device)

            if dcfg.lambda_det > 0:
                l_det = detection_kd_loss(
                    preds["scores"], teacher_out["scores"],
                    temperature=dcfg.det_temperature, reduction="mean",
                )
                metrics["kd_det"] = float(l_det.detach())
            if dcfg.lambda_loc > 0:
                l_loc = localization_kd_loss(
                    preds["boxes"], teacher_out["boxes"], teacher_out["scores"],
                    temperature=dcfg.loc_temperature, fg_threshold=dcfg.loc_fg_threshold,
                    reduction="weighted_mean",
                )
                metrics["kd_loc"] = float(l_loc.detach())
            if dcfg.lambda_feat > 0 and self.feature_distiller is not None:
                l_feat, feat_metrics = self.feature_distiller(preds["feats"], teacher_out["feats"])
                metrics.update(feat_metrics)

            kd_total = (
                dcfg.lambda_det * l_det
                + dcfg.lambda_loc * l_loc
                + dcfg.lambda_feat * l_feat
            ) * batch_size
        else:
            # Emit zero KD metrics so history/CSV columns are consistent across
            # warm-up epochs and steady-state epochs.
            if dcfg.lambda_det > 0:
                metrics.setdefault("kd_det", 0.0)
            if dcfg.lambda_loc > 0:
                metrics.setdefault("kd_loc", 0.0)
            if dcfg.lambda_feat > 0:
                metrics.setdefault("feat_total", 0.0)

        total = det_total + scale * kd_total
        metrics["det_total"] = float(det_total.detach())
        metrics["kd_total"] = float(kd_total.detach())
        metrics["kd_scale"] = float(scale)
        metrics["total"] = float(total.detach())
        return total, metrics

    # ------------------------------------------------------------------ #
    # train / validate
    # ------------------------------------------------------------------ #
    def train_epoch(self, epoch: int) -> dict[str, float]:
        """Run one training epoch and return averaged metrics."""
        self.student.train_mode()
        if self.feature_distiller is not None:
            self.feature_distiller.train()
        if self.teacher is not None:
            self.teacher.model.eval()

        accum: dict[str, list[float]] = {}
        n_batches = 0
        t0 = time.time()
        max_batches = self.cfg.training.max_train_batches

        for step, batch in enumerate(self.train_loader):
            if max_batches > 0 and step >= max_batches:
                break
            self.optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=self.amp_enabled):
                total, metrics = self.compute_losses(batch, epoch)

            if not torch.isfinite(total):
                raise RuntimeError(
                    f"Non-finite loss at epoch {epoch} step {step}: {metrics}"
                )

            self.scaler.scale(total).backward()
            if self.cfg.training.grad_clip_norm > 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self._trainable_params(), self.cfg.training.grad_clip_norm
                )
            # GradScaler silently skips ``optimizer.step()`` when the scaled
            # gradients overflow (inf/NaN): ``update()`` then halves the scale.
            # Advancing the LR scheduler in that case would burn a schedule step
            # for a weight update that never happened, so only step it when the
            # optimizer actually ran.  The scale-before/scale-after comparison is
            # the documented way to detect a skipped step; with AMP disabled the
            # scale is constantly 1.0, so the step is always taken.
            scale_before = self.scaler.get_scale()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            optimizer_stepped = self.scaler.get_scale() >= scale_before
            if optimizer_stepped:
                self.scheduler.step()
            if self.ema is not None:
                self.ema.update(self.student.model)
            self.state.global_step += 1

            for k, v in metrics.items():
                accum.setdefault(k, []).append(v)
            n_batches += 1

            if self.cfg.training.log_interval > 0 and (step + 1) % self.cfg.training.log_interval == 0:
                lr = self.optimizer.param_groups[0]["lr"]
                logger.info(
                    "epoch %d/%d step %d/%d loss=%.4f det=%.4f kd=%.4f lr=%.2e %.1fs",
                    epoch + 1, self.cfg.training.epochs, step + 1, self.steps_per_epoch,
                    metrics["total"], metrics["det_total"], metrics["kd_total"],
                    lr, time.time() - t0,
                )

        if n_batches == 0:
            raise RuntimeError("Training epoch produced zero batches; check the dataset")
        if self.teacher is not None:
            self.teacher.verify_frozen()
        averaged = {k: float(np.mean(v)) for k, v in accum.items()}
        averaged["lr"] = float(self.optimizer.param_groups[0]["lr"])
        averaged["epoch_time_s"] = time.time() - t0
        return averaged

    def validate(self) -> dict[str, float]:
        """Validate the authoritative model (EMA if enabled, else raw) on val.

        This is the **same** model object that :meth:`save_checkpoint` stores as
        ``model``, so the metrics used for best-checkpoint selection are
        produced by exactly the model that is saved and later evaluated.

        When ``training.max_val_batches > 0`` the validator runs on a temporary
        subset list file so smoke runs stay fast; otherwise the full val split is
        used.  The test split is never referenced here.
        """
        from ultralytics.models.yolo.detect import DetectionValidator

        model = self.ema.ema if self.ema is not None else self.student.model
        model = model.to(self.device).float()
        was_training = model.training
        model.eval()
        data_arg = self._val_data_arg()
        args = dict(
            data=str(data_arg), imgsz=int(self.cfg.training.imgsz),
            batch=int(self.cfg.evaluation.batch_size), device=str(self.device),
            workers=int(self.cfg.evaluation.workers), plots=False, save_json=False,
            verbose=False, conf=float(self.cfg.evaluation.conf), iou=float(self.cfg.evaluation.iou),
        )
        validator = DetectionValidator(args=args)
        results = validator(model=model)
        if was_training:
            model.train()
        out = {k: float(v) for k, v in results.items() if isinstance(v, (int, float))}
        return out

    def _val_data_arg(self) -> Path:
        """Return the dataset YAML to validate against.

        With ``training.max_val_batches == 0`` the training YAML is used as-is
        (its ``val`` entry drives the validator).  Otherwise a temporary YAML is
        written whose ``val`` points at a truncated ``.txt`` image list, so a
        smoke run validates only a few hundred images instead of the full split.

        The subset is chosen from images that carry a **valid, non-empty** YOLO
        label file, so a smoke validation actually exercises detections instead
        of silently scoring an empty ground truth.  Raises ``RuntimeError`` when
        no labelled image is available.
        """
        max_batches = int(self.cfg.training.max_val_batches)
        if max_batches <= 0:
            return self.cfg.dataset.yaml_path

        from ultralytics.data.utils import check_det_dataset
        import yaml as _yaml

        data = check_det_dataset(str(self.cfg.dataset.yaml_path), autodownload=False)
        root = Path(data["path"])
        val_entry = data["val"]
        # Resolve the val image list.
        if isinstance(val_entry, (list, tuple)):
            val_entry = val_entry[0]
        val_path = Path(val_entry)
        if not val_path.is_absolute():
            val_path = (root / val_path).resolve()
        if val_path.is_file() and val_path.suffix == ".txt":
            image_files = [ln.strip() for ln in val_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        elif val_path.is_dir():
            image_files = [str(p) for p in sorted(val_path.iterdir()) if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
        else:  # pragma: no cover - defensive
            return self.cfg.dataset.yaml_path

        limit = max_batches * int(self.cfg.evaluation.batch_size)
        labelled = _select_labelled_images(image_files, limit, self.cfg.dataset.yaml_path)
        if not labelled:
            raise RuntimeError(
                f"max_val_batches={max_batches} requests a labelled validation subset, "
                f"but none of the {len(image_files)} candidate image(s) under "
                f"'{val_path}' has a valid non-empty YOLO label file. Smoke "
                "validation would score empty ground truth; add labelled images "
                "or set training.max_val_batches=0 to validate the full split."
            )
        subset = labelled
        subset_txt = self.save_dir / "val_subset.txt"
        subset_txt.write_text("\n".join(subset), encoding="utf-8")

        subset_yaml = self.save_dir / "val_subset.yaml"
        payload = {k: (str(v) if isinstance(v, (Path,)) else v) for k, v in data.items()}
        payload["val"] = str(subset_txt)
        payload["train"] = str(subset_txt)  # validator only reads 'val'
        subset_yaml.write_text(_yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
        return subset_yaml

    # ------------------------------------------------------------------ #
    # checkpointing
    # ------------------------------------------------------------------ #
    def save_checkpoint(self, epoch: int, fitness: float, is_best: bool) -> Path:
        """Save a full resumable checkpoint and (optionally) a best copy.

        Model roles are separated explicitly:

        * ``student`` -- the **raw** student state dict, used for exact resume.
        * ``model``   -- the **authoritative** evaluation/deployment module, i.e.
          the EMA (when enabled) or the raw student otherwise, as a CPU/eval
          ``nn.Module`` snapshot.  Validation, best-checkpoint selection and
          final evaluation all refer to this same object.
        * ``ema_updates`` -- the EMA update counter, so resume restores the
          decay schedule without storing a second full copy of the EMA weights.

        Only one full module copy is stored (``model``); the EMA state is
        recovered from it on resume, so a checkpoint is not duplicated.
        """
        authoritative = self.ema.ema if self.ema is not None else self.student.model
        payload: dict[str, Any] = {
            "epoch": epoch,
            "global_step": self.state.global_step,
            "best_fitness": self.state.best_fitness,
            "fitness": fitness,
            "student": self.student.state_dict(),
            "model": _snapshot_module(authoritative),
            "student_nc": self.student.nc,
            "student_names": {i: n for i, n in enumerate(self.cfg.dataset.class_names)},
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
            "ema_updates": int(self.ema.updates) if self.ema is not None else 0,
            "feature_distiller": (
                self.feature_distiller.state_dict() if self.feature_distiller is not None else None
            ),
            "config": json.loads(json.dumps(_config_dict(self.cfg), default=str)),
            "rng": _rng_state(),
            "compat": self._compat,
            "history": self.state.history,
        }
        last_path = self.save_dir / "last.pt"
        torch.save(payload, last_path)
        if is_best:
            torch.save(payload, self.save_dir / "best.pt")
        if self.cfg.training.save_period > 0 and (epoch + 1) % self.cfg.training.save_period == 0:
            torch.save(payload, self.save_dir / f"epoch_{epoch + 1:04d}.pt")
        return last_path

    def resume(self, checkpoint_path: str | Path) -> None:
        """Restore full training state from a checkpoint.

        Restores raw student weights, projector weights, optimizer, scheduler,
        AMP scaler, EMA (weights + update count), epoch counter, best fitness
        and RNG state.
        """
        path = Path(checkpoint_path)
        if not path.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {path}")
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.student.load_state_dict(ckpt["student"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.scheduler.load_state_dict(ckpt["scheduler"])
        self.scaler.load_state_dict(ckpt["scaler"])
        if self.ema is not None:
            ema_state = self._ema_state_from_checkpoint(ckpt)
            if ema_state is not None:
                self.ema.ema.load_state_dict(ema_state)
                self.ema.updates = int(ckpt.get("ema_updates", 0))
        if self.feature_distiller is not None and ckpt.get("feature_distiller") is not None:
            self.feature_distiller.load_state_dict(ckpt["feature_distiller"])
        self.state.start_epoch = int(ckpt.get("epoch", -1)) + 1
        self.state.best_fitness = float(ckpt.get("best_fitness", -1.0))
        self.state.global_step = int(ckpt.get("global_step", 0))
        self.state.history = list(ckpt.get("history", []))
        _restore_rng_state(ckpt.get("rng", {}))
        logger.info(
            "Resumed from %s at epoch %d (best_fitness=%.4f)",
            path, self.state.start_epoch, self.state.best_fitness,
        )

    @staticmethod
    def _ema_state_from_checkpoint(ckpt: dict[str, Any]) -> dict[str, torch.Tensor] | None:
        """Recover EMA weights from a checkpoint (new or legacy format)."""
        if isinstance(ckpt.get("ema"), dict) and "state" in ckpt["ema"]:
            return ckpt["ema"]["state"]  # legacy format: dedicated EMA state dict
        if isinstance(ckpt.get("model"), torch.nn.Module):
            return ckpt["model"].state_dict()  # current format: EMA stored as `model`
        return None

    # ------------------------------------------------------------------ #
    # top-level fit
    # ------------------------------------------------------------------ #
    def fit(self) -> dict[str, Any]:
        """Run the full training loop and return a summary dict."""
        logger.info(
            "Starting training: epochs=%d start_epoch=%d steps/epoch=%d amp=%s kd_enabled=%s",
            self.cfg.training.epochs, self.state.start_epoch, self.steps_per_epoch,
            self.amp_enabled, self.cfg.distillation.enabled,
        )
        val_interval = int(getattr(self.cfg.training, "val_interval", 1)) or 1
        best = self.state.best_fitness
        for epoch in range(self.state.start_epoch, self.cfg.training.epochs):
            train_metrics = self.train_epoch(epoch)
            record: dict[str, Any] = {"epoch": epoch + 1, **train_metrics}

            fitness = train_metrics.get("fitness", -1.0)
            if (epoch + 1) % val_interval == 0:
                val_metrics = self.validate()
                record.update({f"val_{k}": v for k, v in val_metrics.items()})
                fitness = float(val_metrics.get("fitness", -1.0))
                logger.info(
                    "epoch %d/%d val: P=%.4f R=%.4f mAP50=%.4f mAP50-95=%.4f",
                    epoch + 1, self.cfg.training.epochs,
                    val_metrics.get("metrics/precision(B)", float("nan")),
                    val_metrics.get("metrics/recall(B)", float("nan")),
                    val_metrics.get("metrics/mAP50(B)", float("nan")),
                    val_metrics.get("metrics/mAP50-95(B)", float("nan")),
                )

            is_best = fitness > best
            if is_best:
                best = fitness
                self.state.best_fitness = best
            self.state.history.append(record)
            self.save_checkpoint(epoch, fitness, is_best)
            self._write_history()

        summary = {
            "epochs": self.cfg.training.epochs,
            "best_fitness": self.state.best_fitness,
            "save_dir": str(self.save_dir),
            "history": self.state.history,
        }
        (self.save_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        logger.info("Training complete. Best fitness=%.4f", self.state.best_fitness)
        return summary

    def _write_history(self) -> None:
        """Persist per-epoch metrics as JSON for analysis."""
        path = self.save_dir / "history.json"
        path.write_text(json.dumps(self.state.history, indent=2, default=str), encoding="utf-8")


def _config_dict(cfg: KDConfig) -> dict[str, Any]:
    """Serialise a KDConfig to a JSON-safe dict."""
    from src.kd.config import _config_to_dict

    return _config_to_dict(cfg)


def _snapshot_module(module: torch.nn.Module) -> torch.nn.Module:
    """Return a CPU, eval-mode deep copy of ``module`` for checkpoint storage.

    Copying avoids pickling the live training module (which would couple the
    saved artifact to in-memory training state and device) and guarantees the
    stored model is in a clean, evaluable state.
    """
    import copy

    snapshot = copy.deepcopy(module)
    snapshot = snapshot.to("cpu").eval()
    for param in snapshot.parameters():
        param.requires_grad_(False)
    return snapshot
