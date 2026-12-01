"""Typed, validated configuration for the YOLO11x -> YOLO11n KD pipeline.

The repository previously shipped VisDrone-specific JSON configs and had no
single source of truth for a training run.  This module defines one immutable
dataclass (:class:`KDConfig`) that fully describes a run -- dataset, teacher,
student, distillation weights, optimisation, checkpointing and evaluation --
and a loader that:

* reads a JSON file,
* applies explicit CLI-style overrides,
* resolves every path relative to the config file / working directory,
* and validates everything *before* any model is loaded.

Validation is deliberately strict: an invalid path, a missing key, a
non-positive loss weight, or a class-count mismatch raises a clear
:class:`ConfigError` instead of failing deep inside Ultralytics with an opaque
traceback.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, Mapping

__all__ = [
    "ConfigError",
    "DatasetConfig",
    "TeacherConfig",
    "StudentConfig",
    "DistillationConfig",
    "TrainingConfig",
    "EvaluationConfig",
    "KDConfig",
    "load_config",
    "REQUIRED_DATASET_KEYS",
]

REQUIRED_DATASET_KEYS = ("train", "val", "names")

LossName = Literal["det", "loc", "feat"]


class ConfigError(ValueError):
    """Raised when a configuration file is missing, malformed or inconsistent."""


def _require(mapping: Mapping[str, Any], key: str, context: str) -> Any:
    """Return ``mapping[key]`` or raise a :class:`ConfigError` naming the context."""
    if key not in mapping:
        raise ConfigError(f"Missing required key '{key}' in {context}")
    return mapping[key]


def _as_positive_float(value: Any, name: str, *, allow_zero: bool = False) -> float:
    """Coerce ``value`` to float and require it to be >= 0 (or > 0)."""
    try:
        out = float(value)
    except (TypeError, ValueError) as err:
        raise ConfigError(f"'{name}' must be a number, got {value!r}") from err
    if allow_zero:
        if out < 0.0:
            raise ConfigError(f"'{name}' must be >= 0, got {out}")
    elif out <= 0.0:
        raise ConfigError(f"'{name}' must be > 0, got {out}")
    return out


def _as_positive_int(value: Any, name: str, *, allow_zero: bool = False) -> int:
    """Coerce ``value`` to int and require it to be >= 0 (or > 0)."""
    try:
        out = int(value)
    except (TypeError, ValueError) as err:
        raise ConfigError(f"'{name}' must be an integer, got {value!r}") from err
    if allow_zero:
        if out < 0:
            raise ConfigError(f"'{name}' must be >= 0, got {out}")
    elif out <= 0:
        raise ConfigError(f"'{name}' must be > 0, got {out}")
    return out


@dataclass(frozen=True)
class DatasetConfig:
    """Dataset location and shape.

    ``yaml_path`` points at an Ultralytics dataset YAML (``path``/``train``/
    ``val``/``names``).  ``num_classes`` is validated against the YAML's
    ``names`` mapping when the YAML can be read, catching the classic
    "trained with nc=80 but dataset has 1 class" mismatch early.
    """

    yaml_path: Path
    num_classes: int = 1
    class_names: tuple[str, ...] = ("Person",)

    def __post_init__(self) -> None:
        object.__setattr__(self, "yaml_path", Path(self.yaml_path))
        object.__setattr__(self, "class_names", tuple(self.class_names))
        if self.num_classes <= 0:
            raise ConfigError(f"dataset.num_classes must be > 0, got {self.num_classes}")
        if len(self.class_names) != self.num_classes:
            raise ConfigError(
                f"dataset.class_names has {len(self.class_names)} entries but num_classes={self.num_classes}"
            )

    def validate_files(self) -> None:
        """Verify the dataset YAML exists and is internally consistent."""
        if not self.yaml_path.is_file():
            raise ConfigError(f"dataset.yaml_path does not exist: {self.yaml_path}")
        try:
            import yaml  # local import: keeps config importable without PyYAML
        except ImportError as err:  # pragma: no cover - PyYAML ships with ultralytics
            raise ConfigError("PyYAML is required to validate the dataset YAML") from err

        data = yaml.safe_load(self.yaml_path.read_text(encoding="utf-8")) or {}
        for key in REQUIRED_DATASET_KEYS:
            if key not in data:
                raise ConfigError(f"Dataset YAML {self.yaml_path} is missing required key '{key}'")
        names = data["names"]
        n_yaml_classes = len(names) if isinstance(names, (list, tuple, dict)) else -1
        if n_yaml_classes != self.num_classes:
            raise ConfigError(
                f"Dataset YAML declares {n_yaml_classes} classes but config expects {self.num_classes}"
            )
        # Resolve train/val relative to the YAML 'path' entry when present.
        root = Path(data.get("path", self.yaml_path.parent))
        if not root.is_absolute():
            root = (self.yaml_path.parent / root).resolve()
        for split_key in ("train", "val"):
            entry = data[split_key]
            entries = entry if isinstance(entry, list) else [entry]
            for item in entries:
                candidate = Path(item)
                if not candidate.is_absolute():
                    candidate = (root / candidate).resolve()
                # A split may be a .txt list file or an image directory.
                if not candidate.exists():
                    raise ConfigError(
                        f"Dataset split '{split_key}' path does not exist: {candidate} "
                        f"(from {self.yaml_path})"
                    )


@dataclass(frozen=True)
class TeacherConfig:
    """Frozen teacher specification."""

    weights: Path
    imgsz: int = 640
    device: str = "cuda:0"

    def __post_init__(self) -> None:
        object.__setattr__(self, "weights", Path(self.weights))

    def validate_files(self) -> None:
        """Verify the teacher checkpoint exists and is a regular file."""
        if not self.weights.is_file():
            raise ConfigError(f"teacher.weights does not exist: {self.weights}")
        if self.weights.suffix not in (".pt", ".pth"):
            raise ConfigError(f"teacher.weights must be a .pt/.pth checkpoint, got {self.weights.suffix}")


@dataclass(frozen=True)
class StudentConfig:
    """Trainable student specification."""

    # A pretrained checkpoint (e.g. yolo11n.pt) OR a model YAML. When a .pt is
    # given, its architecture is rebuilt at dataset.num_classes and weights are
    # transferred, so the classification head is re-initialised for the task.
    init: Path
    imgsz: int = 640
    device: str = "cuda:0"

    def __post_init__(self) -> None:
        object.__setattr__(self, "init", Path(self.init))

    def validate_files(self) -> None:
        """Verify the student init artifact exists."""
        if not self.init.is_file():
            raise ConfigError(f"student.init does not exist: {self.init}")
        if self.init.suffix not in (".pt", ".pth", ".yaml", ".yml"):
            raise ConfigError(f"student.init must be .pt/.pth/.yaml/.yml, got {self.init.suffix}")


@dataclass(frozen=True)
class DistillationConfig:
    """Distillation loss weights and per-loss hyper-parameters.

    All three KD weights default to ``0.0`` so a plain detection baseline is the
    *absence* of KD rather than a separate code path.  A run with all weights
    zero is a valid, fully-supported baseline.
    """

    # L_total = L_detection + lambda_det * L_kd_detection
    #                       + lambda_loc * L_kd_localization
    #                       + lambda_feat * L_kd_feature
    lambda_det: float = 0.0
    lambda_loc: float = 0.0
    lambda_feat: float = 0.0

    # Detection KD: foreground/classification knowledge only.
    # The bounding-box *distribution* term lives in the localization loss
    # (lambda_loc) to avoid double-counting the same teacher signal.
    det_temperature: float = 2.0
    # Minimum teacher foreground probability for an anchor to contribute to
    # localization KD (confidence-aware masking).
    loc_fg_threshold: float = 0.10
    # Localization KD: DFL-based LD, disabled by default (use lambda_loc instead).
    loc_temperature: float = 1.0
    # Feature KD.
    feat_levels: tuple[int, ...] = (0, 1, 2)  # 0=smallest stride(8) ... 2=largest(32)
    feat_normalize: bool = True

    # Distillation schedule: linear warm-up (epochs) before KD loss is applied.
    warmup_epochs: int = 0
    # Ramp KD weight linearly over the first N epochs (0 = full weight immediately).
    ramp_epochs: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "feat_levels", tuple(int(x) for x in self.feat_levels))
        for name in ("lambda_det", "lambda_loc", "lambda_feat"):
            _as_positive_float(getattr(self, name), f"distillation.{name}", allow_zero=True)
        for name in ("det_temperature", "loc_temperature"):
            _as_positive_float(getattr(self, name), f"distillation.{name}")
        _as_positive_float(self.loc_fg_threshold, "distillation.loc_fg_threshold", allow_zero=True)
        if self.loc_fg_threshold >= 1.0:
            raise ConfigError("distillation.loc_fg_threshold must be < 1.0")
        if self.warmup_epochs < 0:
            raise ConfigError("distillation.warmup_epochs must be >= 0")
        if self.ramp_epochs < 0:
            raise ConfigError("distillation.ramp_epochs must be >= 0")
        if not self.feat_levels:
            raise ConfigError("distillation.feat_levels must not be empty")
        for lvl in self.feat_levels:
            if lvl not in (0, 1, 2):
                raise ConfigError(f"distillation.feat_levels entries must be in {{0,1,2}}, got {lvl}")

    @property
    def enabled(self) -> bool:
        """True when at least one KD loss has a non-zero weight."""
        return (self.lambda_det > 0) or (self.lambda_loc > 0) or (self.lambda_feat > 0)

    def weight_for_epoch(self, epoch: int) -> float:
        """Return the KD scaling factor (0..1) for a 0-indexed epoch.

        Applies ``warmup_epochs`` (KD fully off) then a linear ``ramp_epochs``
        ramp to full strength.
        """
        if epoch < self.warmup_epochs:
            return 0.0
        if self.ramp_epochs <= 0:
            return 1.0
        progress = (epoch - self.warmup_epochs) / float(self.ramp_epochs)
        return max(0.0, min(1.0, progress))


@dataclass(frozen=True)
class TrainingConfig:
    """Optimisation and training-loop hyper-parameters."""

    epochs: int = 100
    batch_size: int = 16
    imgsz: int = 640
    workers: int = 4
    device: str = "cuda:0"

    optimizer: Literal["SGD", "AdamW", "Adam", "auto"] = "auto"
    lr0: float = 0.01
    lrf: float = 0.01  # final LR = lr0 * lrf
    momentum: float = 0.937
    weight_decay: float = 0.0005
    warmup_epochs: float = 3.0
    scheduler: Literal["linear", "cosine", "none"] = "linear"

    amp: bool = True
    grad_clip_norm: float = 10.0
    ema: bool = True
    seed: int = 0

    # Loss gain overrides handed to Ultralytics' detection criterion.
    box_gain: float = 7.5
    cls_gain: float = 0.5
    dfl_gain: float = 1.5

    # Checkpointing / logging.
    project: Path = Path("outputs/kd")
    name: str = "run"
    save_period: int = 10
    log_interval: int = 50  # batches between progress logs
    # Cap the number of batches per epoch (useful for smoke runs). 0 = all.
    max_train_batches: int = 0
    max_val_batches: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "project", Path(self.project))
        _as_positive_int(self.epochs, "training.epochs")
        _as_positive_int(self.batch_size, "training.batch_size")
        _as_positive_int(self.imgsz, "training.imgsz")
        _as_positive_int(self.workers, "training.workers", allow_zero=True)
        _as_positive_float(self.lr0, "training.lr0")
        _as_positive_float(self.lrf, "training.lrf", allow_zero=True)
        _as_positive_float(self.momentum, "training.momentum")
        _as_positive_float(self.weight_decay, "training.weight_decay", allow_zero=True)
        _as_positive_float(self.grad_clip_norm, "training.grad_clip_norm", allow_zero=True)
        _as_positive_float(self.warmup_epochs, "training.warmup_epochs", allow_zero=True)
        if self.optimizer not in ("SGD", "AdamW", "Adam", "auto"):
            raise ConfigError(f"training.optimizer must be SGD/AdamW/Adam/auto, got {self.optimizer}")
        if self.scheduler not in ("linear", "cosine", "none"):
            raise ConfigError(f"training.scheduler must be linear/cosine/none, got {self.scheduler}")
        if not (0.0 <= self.lrf <= 1.0):
            raise ConfigError(f"training.lrf must be in [0, 1], got {self.lrf}")
        if self.max_train_batches < 0 or self.max_val_batches < 0:
            raise ConfigError("training.max_*_batches must be >= 0")
        if self.save_period < 0:
            raise ConfigError("training.save_period must be >= 0")


@dataclass(frozen=True)
class EvaluationConfig:
    """Evaluation / reporting options."""

    batch_size: int = 16
    workers: int = 4
    conf: float = 0.001
    iou: float = 0.7
    # Latency benchmark iterations (0 disables timing).
    latency_warmup: int = 5
    latency_iters: int = 30

    def __post_init__(self) -> None:
        _as_positive_int(self.batch_size, "evaluation.batch_size")
        _as_positive_int(self.workers, "evaluation.workers", allow_zero=True)
        _as_positive_float(self.conf, "evaluation.conf", allow_zero=True)
        _as_positive_float(self.iou, "evaluation.iou")
        if self.latency_warmup < 0 or self.latency_iters < 0:
            raise ConfigError("evaluation.latency_* must be >= 0")


@dataclass(frozen=True)
class KDConfig:
    """Top-level configuration for one complete KD experiment."""

    dataset: DatasetConfig
    teacher: TeacherConfig
    student: StudentConfig
    distillation: DistillationConfig = field(default_factory=DistillationConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    # Free-form metadata copied into checkpoints / result JSON (e.g. notes).
    metadata: dict[str, Any] = field(default_factory=dict)
    # Directory of the config file, used to resolve relative paths.
    source_dir: Path | None = None

    def validate(self, *, check_files: bool = True) -> None:
        """Validate the whole configuration.

        Args:
            check_files: When True (default) also verify that dataset YAML,
                teacher checkpoint and student init files exist on disk.
                Set False for tests that only exercise numeric validation.
        """
        # Re-run nested validators (dataclass __post_init__ already ran, but this
        # keeps the public method explicit and future-proof).
        DatasetConfig.__post_init__(self.dataset)
        DistillationConfig.__post_init__(self.distillation)
        TrainingConfig.__post_init__(self.training)
        EvaluationConfig.__post_init__(self.evaluation)
        if check_files:
            self.dataset.validate_files()
            self.teacher.validate_files()
            self.student.validate_files()

    def with_overrides(self, **overrides: Any) -> "KDConfig":
        """Return a copy with dotted-path overrides applied (``training.epochs=5``)."""
        if not overrides:
            return self
        raw = _config_to_dict(self)
        for dotted, value in overrides.items():
            if value is None:
                continue
            cursor = raw
            parts = dotted.split(".")
            for part in parts[:-1]:
                if part not in cursor or not isinstance(cursor[part], dict):
                    raise ConfigError(f"Unknown override path: {dotted}")
                cursor = cursor[part]
            if parts[-1] not in cursor:
                raise ConfigError(f"Unknown override path: {dotted}")
            cursor[parts[-1]] = value
        return _dict_to_config(raw, source_dir=self.source_dir)


# --------------------------------------------------------------------------- #
# (de)serialisation helpers
# --------------------------------------------------------------------------- #
def _path_or_none(value: Any) -> Path | None:
    return None if value is None else Path(value)


def _config_to_dict(cfg: KDConfig) -> dict[str, Any]:
    """Convert a :class:`KDConfig` to a JSON-serialisable dict (paths as str)."""
    return {
        "dataset": {
            "yaml_path": str(cfg.dataset.yaml_path),
            "num_classes": cfg.dataset.num_classes,
            "class_names": list(cfg.dataset.class_names),
        },
        "teacher": {
            "weights": str(cfg.teacher.weights),
            "imgsz": cfg.teacher.imgsz,
            "device": cfg.teacher.device,
        },
        "student": {
            "init": str(cfg.student.init),
            "imgsz": cfg.student.imgsz,
            "device": cfg.student.device,
        },
        "distillation": {
            "lambda_det": cfg.distillation.lambda_det,
            "lambda_loc": cfg.distillation.lambda_loc,
            "lambda_feat": cfg.distillation.lambda_feat,
            "det_temperature": cfg.distillation.det_temperature,
            "loc_fg_threshold": cfg.distillation.loc_fg_threshold,
            "loc_temperature": cfg.distillation.loc_temperature,
            "feat_levels": list(cfg.distillation.feat_levels),
            "feat_normalize": cfg.distillation.feat_normalize,
            "warmup_epochs": cfg.distillation.warmup_epochs,
            "ramp_epochs": cfg.distillation.ramp_epochs,
        },
        "training": {
            "epochs": cfg.training.epochs,
            "batch_size": cfg.training.batch_size,
            "imgsz": cfg.training.imgsz,
            "workers": cfg.training.workers,
            "device": cfg.training.device,
            "optimizer": cfg.training.optimizer,
            "lr0": cfg.training.lr0,
            "lrf": cfg.training.lrf,
            "momentum": cfg.training.momentum,
            "weight_decay": cfg.training.weight_decay,
            "warmup_epochs": cfg.training.warmup_epochs,
            "scheduler": cfg.training.scheduler,
            "amp": cfg.training.amp,
            "grad_clip_norm": cfg.training.grad_clip_norm,
            "ema": cfg.training.ema,
            "seed": cfg.training.seed,
            "box_gain": cfg.training.box_gain,
            "cls_gain": cfg.training.cls_gain,
            "dfl_gain": cfg.training.dfl_gain,
            "project": str(cfg.training.project),
            "name": cfg.training.name,
            "save_period": cfg.training.save_period,
            "log_interval": cfg.training.log_interval,
            "max_train_batches": cfg.training.max_train_batches,
            "max_val_batches": cfg.training.max_val_batches,
        },
        "evaluation": {
            "batch_size": cfg.evaluation.batch_size,
            "workers": cfg.evaluation.workers,
            "conf": cfg.evaluation.conf,
            "iou": cfg.evaluation.iou,
            "latency_warmup": cfg.evaluation.latency_warmup,
            "latency_iters": cfg.evaluation.latency_iters,
        },
        "metadata": dict(cfg.metadata),
    }


def _resolve_path(value: str | Path, base: Path) -> Path:
    """Resolve ``value`` for a config file.

    Absolute paths are returned unchanged.  A relative path is tried first
    against the **current working directory** (so ``data/processed/...`` and
    ``outputs/...`` resolve from the repo root regardless of where the config
    lives) and, if that does not exist, against the config file's directory.
    This makes both Kaggle-style absolute paths and repo-relative local paths
    behave predictably.
    """
    path = Path(value)
    if path.is_absolute():
        return path
    cwd_candidate = (Path.cwd() / path).resolve()
    if cwd_candidate.exists():
        return cwd_candidate
    base_candidate = (base / path).resolve()
    if base_candidate.exists():
        return base_candidate
    # Neither exists yet: prefer CWD so the error message names the obvious place.
    return cwd_candidate


def _dict_to_config(raw: Mapping[str, Any], source_dir: Path | None = None) -> KDConfig:
    """Build a :class:`KDConfig` from a raw dict, resolving relative paths."""
    base = Path(source_dir) if source_dir is not None else Path.cwd()

    def section(name: str) -> Mapping[str, Any]:
        return _require(raw, name, "configuration root")

    ds_raw = section("dataset")
    dataset = DatasetConfig(
        yaml_path=_resolve_path(_require(ds_raw, "yaml_path", "dataset"), base),
        num_classes=int(ds_raw.get("num_classes", 1)),
        class_names=tuple(ds_raw.get("class_names", ["Person"])),
    )

    t_raw = section("teacher")
    teacher = TeacherConfig(
        weights=_resolve_path(_require(t_raw, "weights", "teacher"), base),
        imgsz=int(t_raw.get("imgsz", 640)),
        device=str(t_raw.get("device", "cuda:0")),
    )

    s_raw = section("student")
    student = StudentConfig(
        init=_resolve_path(_require(s_raw, "init", "student"), base),
        imgsz=int(s_raw.get("imgsz", 640)),
        device=str(s_raw.get("device", "cuda:0")),
    )

    d_raw = raw.get("distillation", {}) or {}
    distillation = DistillationConfig(
        lambda_det=float(d_raw.get("lambda_det", 0.0)),
        lambda_loc=float(d_raw.get("lambda_loc", 0.0)),
        lambda_feat=float(d_raw.get("lambda_feat", 0.0)),
        det_temperature=float(d_raw.get("det_temperature", 2.0)),
        loc_fg_threshold=float(d_raw.get("loc_fg_threshold", 0.10)),
        loc_temperature=float(d_raw.get("loc_temperature", 1.0)),
        feat_levels=tuple(int(x) for x in d_raw.get("feat_levels", (0, 1, 2))),
        feat_normalize=bool(d_raw.get("feat_normalize", True)),
        warmup_epochs=int(d_raw.get("warmup_epochs", 0)),
        ramp_epochs=int(d_raw.get("ramp_epochs", 0)),
    )

    tr_raw = raw.get("training", {}) or {}
    training = TrainingConfig(
        epochs=int(tr_raw.get("epochs", 100)),
        batch_size=int(tr_raw.get("batch_size", 16)),
        imgsz=int(tr_raw.get("imgsz", 640)),
        workers=int(tr_raw.get("workers", 4)),
        device=str(tr_raw.get("device", "cuda:0")),
        optimizer=tr_raw.get("optimizer", "auto"),
        lr0=float(tr_raw.get("lr0", 0.01)),
        lrf=float(tr_raw.get("lrf", 0.01)),
        momentum=float(tr_raw.get("momentum", 0.937)),
        weight_decay=float(tr_raw.get("weight_decay", 0.0005)),
        warmup_epochs=float(tr_raw.get("warmup_epochs", 3.0)),
        scheduler=tr_raw.get("scheduler", "linear"),
        amp=bool(tr_raw.get("amp", True)),
        grad_clip_norm=float(tr_raw.get("grad_clip_norm", 10.0)),
        ema=bool(tr_raw.get("ema", True)),
        seed=int(tr_raw.get("seed", 0)),
        box_gain=float(tr_raw.get("box_gain", 7.5)),
        cls_gain=float(tr_raw.get("cls_gain", 0.5)),
        dfl_gain=float(tr_raw.get("dfl_gain", 1.5)),
        project=_resolve_path(tr_raw.get("project", "outputs/kd"), base),
        name=str(tr_raw.get("name", "run")),
        save_period=int(tr_raw.get("save_period", 10)),
        log_interval=int(tr_raw.get("log_interval", 50)),
        max_train_batches=int(tr_raw.get("max_train_batches", 0)),
        max_val_batches=int(tr_raw.get("max_val_batches", 0)),
    )

    e_raw = raw.get("evaluation", {}) or {}
    evaluation = EvaluationConfig(
        batch_size=int(e_raw.get("batch_size", 16)),
        workers=int(e_raw.get("workers", 4)),
        conf=float(e_raw.get("conf", 0.001)),
        iou=float(e_raw.get("iou", 0.7)),
        latency_warmup=int(e_raw.get("latency_warmup", 5)),
        latency_iters=int(e_raw.get("latency_iters", 30)),
    )

    return KDConfig(
        dataset=dataset,
        teacher=teacher,
        student=student,
        distillation=distillation,
        training=training,
        evaluation=evaluation,
        metadata=dict(raw.get("metadata", {}) or {}),
        source_dir=base,
    )


def load_config(
    path: str | Path,
    overrides: Mapping[str, Any] | None = None,
    *,
    validate_files: bool = True,
) -> KDConfig:
    """Load, override and validate a JSON configuration file.

    Args:
        path: Path to the JSON config.
        overrides: Optional dotted-path overrides, e.g.
            ``{"training.epochs": 5, "distillation.lambda_det": 1.0}``.
        validate_files: When True (default) verify that referenced dataset,
            teacher and student files exist.

    Returns:
        A validated, immutable :class:`KDConfig`.

    Raises:
        ConfigError: On any missing file, malformed JSON or invalid value.
    """
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise ConfigError(f"Configuration file not found: {cfg_path}")
    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as err:
        raise ConfigError(f"Invalid JSON in {cfg_path}: {err}") from err
    if not isinstance(raw, dict):
        raise ConfigError(f"Configuration root must be a JSON object, got {type(raw).__name__}")

    cfg = _dict_to_config(raw, source_dir=cfg_path.parent)
    if overrides:
        cfg = cfg.with_overrides(**dict(overrides))
    cfg.validate(check_files=validate_files)
    return cfg


def replace_config(cfg: KDConfig, **changes: Any) -> KDConfig:
    """Return ``dataclasses.replace(cfg, **changes)`` (convenience re-export)."""
    return replace(cfg, **changes)
