"""Real Ultralytics YOLO11 Teacher / Student adapters.

Every internal Ultralytics API this module relies on was verified against the
installed version (8.4.x) rather than assumed:

* ``ultralytics.nn.tasks.DetectionModel`` and ``load_checkpoint`` build/load models.
* ``model.model[-1]`` is the ``Detect`` head exposing ``nc``, ``reg_max``,
  ``nl``, ``stride``, ``f`` (input layer indices) and ``i`` (head index).
* In **training mode** a ``DetectionModel`` forward returns a dict
  ``{"boxes": (B, 4*reg_max, A), "scores": (B, nc, A), "feats": list}``.
* In **eval mode** it returns ``(decoded, raw_dict)``.
* ``v8DetectionLoss`` requires ``model.args`` (an object with ``box``/``cls``/
  ``dfl``/``imgsz``); ``get_cfg()`` supplies these.

The adapters isolate those assumptions so a future Ultralytics release that
changes them fails loudly at construction time (see :func:`check_compatibility`)
instead of silently mis-training.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

logger = logging.getLogger(__name__)

__all__ = [
    "CompatibilityError",
    "HeadInfo",
    "check_compatibility",
    "resolve_device",
    "load_teacher",
    "load_student",
    "TeacherAdapter",
    "StudentAdapter",
    "teacher_forward",
    "student_forward_train",
]


class CompatibilityError(RuntimeError):
    """Raised when the installed Ultralytics version does not match expectations."""


@dataclass(frozen=True)
class HeadInfo:
    """Structural description of a YOLO detection head (all verified attributes)."""

    nc: int
    reg_max: int
    nl: int
    strides: tuple[float, ...]
    feat_indices: tuple[int, ...]  # Detect.f: neck layers feeding the head
    head_index: int               # Detect.i: the head's own layer index
    has_one2one: bool             # YOLO26-style dual head
    num_anchors: int = 0          # filled by a dummy forward pass

    @property
    def box_channels(self) -> int:
        """Channels of the raw box-distribution tensor (4 * reg_max)."""
        return 4 * self.reg_max


def resolve_device(device: str | torch.device) -> torch.device:
    """Resolve a device string, falling back to CPU with a warning if unavailable.

    A run that requested CUDA on a machine without it should not silently train
    on CPU (that would make timing and AMP claims meaningless), so the caller
    can compare the resolved device against the requested one.
    """
    if isinstance(device, torch.device):
        dev = device
    else:
        dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        logger.warning("Requested CUDA device %s but CUDA is unavailable; using CPU", device)
        return torch.device("cpu")
    return dev


def _model_layers(model: nn.Module) -> nn.Sequential:
    """Return ``model.model`` (the nn.Sequential of layers) or raise."""
    layers = getattr(model, "model", None)
    if layers is None:
        raise CompatibilityError(f"{type(model).__name__} has no .model attribute")
    return layers


def check_compatibility(model: nn.Module) -> HeadInfo:
    """Inspect a real YOLO model and return its :class:`HeadInfo`.

    Raises:
        CompatibilityError: If the model is not a Ultralytics detection model or
            its head lacks the attributes this package depends on.
    """
    from ultralytics.nn.modules.head import Detect

    layers = _model_layers(model)
    head = layers[-1]
    if not isinstance(head, Detect):
        raise CompatibilityError(
            f"Expected the last layer to be a Detect head, got {type(head).__name__}. "
            "This KD implementation supports the Ultralytics detection task only."
        )
    for attr in ("nc", "reg_max", "nl", "stride", "f", "i"):
        if not hasattr(head, attr):
            raise CompatibilityError(f"Detect head is missing required attribute '{attr}'")
    strides = tuple(float(s) for s in head.stride.tolist())
    if len(strides) != int(head.nl):
        raise CompatibilityError(
            f"Detect head reports nl={head.nl} but stride has {len(strides)} entries"
        )
    return HeadInfo(
        nc=int(head.nc),
        reg_max=int(head.reg_max),
        nl=int(head.nl),
        strides=strides,
        feat_indices=tuple(int(x) for x in head.f),
        head_index=int(head.i),
        has_one2one=getattr(head, "one2one_cv2", None) is not None,
    )


def _infer_anchor_count(model: nn.Module, imgsz: int, device: torch.device, nc: int) -> int:
    """Run one dummy forward to learn the total anchor count ``A``."""
    model.eval()
    with torch.no_grad():
        out = model(torch.zeros(1, 3, imgsz, imgsz, device=device))
    raw = out[1] if isinstance(out, tuple) else out
    if not isinstance(raw, dict) or "scores" not in raw:
        raise CompatibilityError(
            "Dummy forward did not return a raw prediction dict with 'scores'; "
            "the Ultralytics output contract may have changed."
        )
    return int(raw["scores"].shape[-1])


class TeacherAdapter:
    """Frozen YOLO11 teacher.

    Guarantees enforced here (and re-checked by tests):

    * parameters are in ``eval()`` mode and ``requires_grad_(False)``;
    * all forward passes run under ``torch.inference_mode()`` so no autograd
      graph is ever built through the teacher;
    * :meth:`verify_frozen` asserts no parameter accumulated a gradient.
    """

    def __init__(self, model: nn.Module, imgsz: int = 640, device: str | torch.device = "cuda:0"):
        self.device = resolve_device(device)
        self.imgsz = int(imgsz)
        self.model = model.to(self.device)
        self.head_info = check_compatibility(self.model)
        self._freeze()
        self.head_info = HeadInfo(
            **{
                **self.head_info.__dict__,
                "num_anchors": _infer_anchor_count(self.model, self.imgsz, self.device, self.head_info.nc),
            }
        )

    @classmethod
    def from_checkpoint(
        cls, weights: str | Path, imgsz: int = 640, device: str | torch.device = "cuda:0"
    ) -> "TeacherAdapter":
        """Load a teacher from a ``.pt`` checkpoint."""
        from ultralytics.nn.tasks import load_checkpoint

        model = load_checkpoint(str(weights))[0]
        return cls(model, imgsz=imgsz, device=device)

    def _freeze(self) -> None:
        """Set eval mode and disable gradients on every parameter."""
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)

    @property
    def nc(self) -> int:
        """Number of teacher classes."""
        return self.head_info.nc

    @property
    def reg_max(self) -> int:
        """DFL bins per box edge."""
        return self.head_info.reg_max

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return the teacher's raw training-mode prediction dict (no grad).

        The dict contains ``boxes`` ``(B, 4*reg_max, A)``, ``scores``
        ``(B, nc, A)`` and ``feats`` (neck feature list).
        """
        return teacher_forward(self, images)

    def verify_frozen(self) -> None:
        """Raise if any teacher parameter carries a gradient or requires grad."""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                raise CompatibilityError(f"Teacher parameter '{name}' has requires_grad=True")
            if param.grad is not None:
                raise CompatibilityError(f"Teacher parameter '{name}' accumulated a gradient")


class StudentAdapter:
    """Trainable YOLO11 student built at the dataset's class count.

    Construction rules:

    * A ``.pt`` init is loaded, its architecture YAML copied, ``nc`` overridden
      to the dataset class count, a fresh ``DetectionModel`` built, and the
      pretrained weights transferred (``load``), which re-initialises the
      classification head for the new ``nc`` while keeping backbone/neck weights.
    * A ``.yaml`` init builds the model from scratch at ``nc``.
    """

    def __init__(self, model: nn.Module, imgsz: int = 640, device: str | torch.device = "cuda:0"):
        self.device = resolve_device(device)
        self.imgsz = int(imgsz)
        self.model = model.to(self.device)
        self.head_info = check_compatibility(self.model)
        _ensure_loss_args(self.model)
        self.head_info = HeadInfo(
            **{
                **self.head_info.__dict__,
                "num_anchors": _infer_anchor_count(self.model, self.imgsz, self.device, self.head_info.nc),
            }
        )

    @classmethod
    def from_init(
        cls,
        init: str | Path,
        nc: int,
        imgsz: int = 640,
        device: str | torch.device = "cuda:0",
    ) -> "StudentAdapter":
        """Build a student at ``nc`` classes from a pretrained ``.pt`` or a ``.yaml``."""
        init_path = Path(init)
        if init_path.suffix in (".yaml", ".yml"):
            from ultralytics.nn.tasks import DetectionModel

            model = DetectionModel(str(init_path), ch=3, nc=nc, verbose=False)
            return cls(model, imgsz=imgsz, device=device)

        from ultralytics import YOLO
        from ultralytics.nn.tasks import DetectionModel

        pretrained = YOLO(str(init_path)).model
        cfg = dict(pretrained.yaml)
        cfg["nc"] = int(nc)
        student = DetectionModel(cfg, ch=3, nc=int(nc), verbose=False)
        student.load(pretrained, verbose=False)
        return cls(student, imgsz=imgsz, device=device)

    @property
    def nc(self) -> int:
        """Number of student classes."""
        return self.head_info.nc

    @property
    def reg_max(self) -> int:
        """DFL bins per box edge."""
        return self.head_info.reg_max

    def train_mode(self) -> None:
        """Switch the student to training mode."""
        self.model.train()

    def eval_mode(self) -> None:
        """Switch the student to evaluation mode."""
        self.model.eval()

    def forward_train(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        """Forward pass with gradients; returns the raw prediction dict."""
        return student_forward_train(self, images)

    def detection_loss(
        self, preds: dict[str, torch.Tensor], batch: dict[str, Any]
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute the ordinary Ultralytics detection loss for ``preds``/``batch``."""
        return self.model.loss(batch, preds)

    def state_dict(self) -> dict[str, torch.Tensor]:
        """Return the student's state dict."""
        return self.model.state_dict()

    def load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        """Load a student state dict."""
        self.model.load_state_dict(state)

    def param_counts(self) -> tuple[int, int]:
        """Return ``(total_params, trainable_params)``."""
        total = sum(p.numel() for p in self.model.parameters())
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        return total, trainable


def _ensure_loss_args(model: nn.Module) -> None:
    """Give the model the hyperparameter namespace ``v8DetectionLoss`` requires.

    A ``DetectionModel`` loaded from a checkpoint stores ``.args`` as a plain
    dict; a freshly built one has no ``.args`` at all.  Both cases are normalised
    to a ``get_cfg()`` namespace here.
    """
    from ultralytics.cfg import get_cfg

    args = getattr(model, "args", None)
    if args is None or isinstance(args, dict):
        cfg = get_cfg()
        if isinstance(args, dict):
            for key, value in args.items():
                if hasattr(cfg, key):
                    setattr(cfg, key, value)
        model.args = cfg


def teacher_forward(adapter: TeacherAdapter, images: torch.Tensor) -> dict[str, torch.Tensor]:
    """Run the teacher in training-mode forward under ``inference_mode``.

    ``inference_mode`` (stronger than ``no_grad``) guarantees no graph is built
    and no activation is retained for backward, which is exactly what we want
    for a frozen teacher on a memory-constrained GPU.
    """
    adapter.model.eval()
    with torch.inference_mode():
        out = adapter.model(images)
    raw = out[1] if isinstance(out, tuple) else out
    if not isinstance(raw, dict):
        raise CompatibilityError(
            f"Teacher forward returned {type(raw).__name__}, expected a raw prediction dict"
        )
    # Clone every returned tensor (including those inside the ``feats`` list)
    # *outside* inference_mode.  A shallow dict copy would keep inference tensors,
    # which cannot be used in later autograd-tracked ops (e.g. in-place edits or
    # ops requiring a normal tensor); cloning materialises ordinary tensors.
    return {
        key: _clone_tensor_tree(value)
        for key, value in raw.items()
    }


def _clone_tensor_tree(value: Any) -> Any:
    """Clone tensors in ``value`` (recursing through lists/tuples); pass others through."""
    if isinstance(value, torch.Tensor):
        return value.clone()
    if isinstance(value, list):
        return [_clone_tensor_tree(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_clone_tensor_tree(v) for v in value)
    return value


def student_forward_train(adapter: StudentAdapter, images: torch.Tensor) -> dict[str, torch.Tensor]:
    """Run the student forward with gradients, returning its raw dict."""
    adapter.model.train()
    out = adapter.model(images)
    raw = out[1] if isinstance(out, tuple) else out
    if not isinstance(raw, dict):
        raise CompatibilityError(
            f"Student forward returned {type(raw).__name__}, expected a raw prediction dict"
        )
    return raw


def split_levels(
    raw: dict[str, torch.Tensor], head_info: HeadInfo
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
    """Split concatenated head outputs back into per-level tensors.

    ``Detect`` concatenates the three pyramid levels along the anchor axis in
    order; the number of anchors per level is ``feats[i].H * feats[i].W``.
    """
    feats = raw["feats"]
    sizes = [int(f.shape[-2] * f.shape[-1]) for f in feats]
    boxes = torch.split(raw["boxes"], sizes, dim=-1)
    scores = torch.split(raw["scores"], sizes, dim=-1)
    return list(boxes), list(scores), list(feats)


def feature_maps(adapter: TeacherAdapter | StudentAdapter, raw: dict[str, torch.Tensor]) -> list[torch.Tensor]:
    """Return the neck feature maps consumed by the detection head."""
    return list(raw["feats"])


def describe_models(teacher: TeacherAdapter, student: StudentAdapter) -> dict[str, Any]:
    """Return a human-readable compatibility summary for logging."""
    return {
        "teacher": {
            "nc": teacher.nc,
            "reg_max": teacher.reg_max,
            "strides": teacher.head_info.strides,
            "feat_indices": teacher.head_info.feat_indices,
            "num_anchors": teacher.head_info.num_anchors,
            "params": sum(p.numel() for p in teacher.model.parameters()),
        },
        "student": {
            "nc": student.nc,
            "reg_max": student.reg_max,
            "strides": student.head_info.strides,
            "feat_indices": student.head_info.feat_indices,
            "num_anchors": student.head_info.num_anchors,
            "params": sum(p.numel() for p in student.model.parameters()),
        },
        "anchors_match": teacher.head_info.num_anchors == student.head_info.num_anchors,
        "strides_match": teacher.head_info.strides == student.head_info.strides,
        "nc_match": teacher.nc == student.nc,
    }
