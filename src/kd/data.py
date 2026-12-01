"""Dataset and dataloader construction via the real Ultralytics pipeline.

Baseline and KD runs must see **identical preprocessing**, otherwise a
comparison between them is meaningless.  Rather than re-implementing mosaic,
letterbox, HSV and flip augmentation, this module drives the same
``build_yolo_dataset`` / ``build_dataloader`` functions Ultralytics' own trainer
uses, with a ``get_cfg()`` namespace populated from our config.

Verified API surface (8.4.x):

* ``ultralytics.data.utils.check_det_dataset(yaml)`` -> resolved data dict.
* ``ultralytics.data.build.build_yolo_dataset(cfg, img_path, batch, data,
  mode, rect, stride, fraction)`` -> ``YOLODataset``.
* ``ultralytics.data.build.build_dataloader(dataset, batch, workers, shuffle,
  rank, drop_last, pin_memory, device)`` -> ``InfiniteDataLoader``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from torch.utils.data import DataLoader

from src.kd.config import KDConfig

logger = logging.getLogger(__name__)

__all__ = ["Splits", "build_cfg_namespace", "build_datasets", "build_dataloaders", "num_batches"]


@dataclass(frozen=True)
class Splits:
    """Resolved dataset paths and the data dict from the dataset YAML."""

    data: dict[str, Any]
    train_path: str
    val_path: str
    test_path: str | None
    nc: int


def build_cfg_namespace(cfg: KDConfig):
    """Return a ``get_cfg()`` namespace populated from a :class:`KDConfig`.

    This is the object Ultralytics' dataset builders expect: it carries
    ``imgsz``, ``rect``, ``cache``, ``task``, ``fraction``, ``augment`` and the
    augmentation hyper-parameters (mosaic, mixup, degrees, ...).  We deliberately
    start from the library defaults and only override the fields our config
    controls, so augmentation policy matches a stock Ultralytics run.
    """
    from ultralytics.cfg import get_cfg

    ns = get_cfg()
    tr = cfg.training
    ns.imgsz = int(tr.imgsz)
    ns.batch = int(tr.batch_size)
    ns.workers = int(tr.workers)
    ns.device = tr.device
    ns.task = "detect"
    ns.mode = "train"
    ns.rect = False
    ns.cache = False
    ns.single_cls = cfg.dataset.num_classes == 1
    ns.fraction = 1.0
    ns.data = str(cfg.dataset.yaml_path)
    # Loss gains consumed by v8DetectionLoss via model.args.
    ns.box = float(tr.box_gain)
    ns.cls = float(tr.cls_gain)
    ns.dfl = float(tr.dfl_gain)
    return ns


def _resolve_splits(cfg: KDConfig) -> Splits:
    """Read the dataset YAML and resolve train/val/test entry points."""
    from ultralytics.data.utils import check_det_dataset

    data = check_det_dataset(str(cfg.dataset.yaml_path), autodownload=False)
    root = Path(data["path"])
    names = data["names"]
    nc = len(names)
    if nc != cfg.dataset.num_classes:
        raise ValueError(
            f"Dataset YAML resolves to {nc} classes but config expects {cfg.dataset.num_classes}"
        )

    def resolve(entry: Any) -> str:
        if isinstance(entry, (list, tuple)):
            return [resolve(e) for e in entry]  # type: ignore[return-value]
        p = Path(entry)
        return str(p if p.is_absolute() else (root / p).resolve())

    train_path = resolve(data["train"])
    val_path = resolve(data["val"])
    test_entry = data.get("test")
    test_path = resolve(test_entry) if test_entry is not None else None
    return Splits(data=data, train_path=train_path, val_path=val_path, test_path=test_path, nc=nc)


def build_datasets(cfg: KDConfig, *, rect: bool = False) -> tuple[Any, Any]:
    """Build ``(train_dataset, val_dataset)`` using Ultralytics' builders.

    Args:
        cfg: Validated configuration.
        rect: Rectangular training batches (off by default for comparability).

    Returns:
        ``(train_dataset, val_dataset)``.
    """
    from ultralytics.data.build import build_yolo_dataset

    splits = _resolve_splits(cfg)
    ns = build_cfg_namespace(cfg)
    stride = 32
    train_ds = build_yolo_dataset(
        ns, splits.train_path, cfg.training.batch_size, splits.data,
        mode="train", rect=rect, stride=stride,
    )
    val_ds = build_yolo_dataset(
        ns, splits.val_path, cfg.evaluation.batch_size, splits.data,
        mode="val", rect=False, stride=stride,
    )
    logger.info(
        "Datasets built: train=%d images, val=%d images, nc=%d",
        len(train_ds), len(val_ds), splits.nc,
    )
    return train_ds, val_ds


def build_dataloaders(
    cfg: KDConfig,
    *,
    rect: bool = False,
    shuffle: bool = True,
) -> tuple[DataLoader, DataLoader]:
    """Build ``(train_loader, val_loader)``.

    Training uses Ultralytics' ``InfiniteDataLoader``; we iterate it a bounded
    number of batches per epoch (see :func:`num_batches`) so the loop stays
    finite and resumable.  Validation uses a plain shuffled-off loader.
    """
    from ultralytics.data.build import build_dataloader

    train_ds, val_ds = build_datasets(cfg, rect=rect)
    device = cfg.training.device
    train_loader = build_dataloader(
        train_ds,
        batch=cfg.training.batch_size,
        workers=cfg.training.workers,
        shuffle=shuffle,
        rank=-1,
        drop_last=False,
        pin_memory=True,
        device=device,
    )
    val_loader = build_dataloader(
        val_ds,
        batch=cfg.evaluation.batch_size,
        workers=cfg.evaluation.workers,
        shuffle=False,
        rank=-1,
        drop_last=False,
        pin_memory=True,
        device=device,
    )
    return train_loader, val_loader


def num_batches(dataset_len: int, batch_size: int) -> int:
    """Number of batches for one epoch (ceil division), matching Ultralytics."""
    if batch_size <= 0:
        return 0
    return (dataset_len + batch_size - 1) // batch_size
