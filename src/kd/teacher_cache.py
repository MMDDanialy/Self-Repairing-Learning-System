"""Optional precomputed teacher-output cache.

On a single Tesla T4 the frozen YOLO11x teacher is expensive to run every step.
Because the teacher is frozen and the *augmented* image is what the student sees,
a teacher target computed for a given (image, augmentation seed) is reusable.
This module stores teacher head outputs keyed by the exact image tensor hash.

Important correctness caveat (documented, not hidden): with random augmentation
(mosaic, HSV, flips) the same source image produces a different augmented tensor
every epoch, so a cache keyed on the *source* image is only valid for a run with
augmentation disabled (``deterministic`` mode).  The cache therefore stores a
fingerprint of the *augmented tensor* it was built from and refuses a hit when
the tensor differs, so it can never silently return a stale teacher target.

Two operating modes:

* **online** (default): teacher runs every step; no cache.
* **cached**: before training, one deterministic pass (no augmentation) fills the
  cache; training must then also run with augmentation disabled.  This trades
  augmentation diversity for ~2x step throughput on a T4.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any

import torch

logger = logging.getLogger(__name__)

__all__ = ["TeacherCache"]


def _fingerprint(image_tensor: torch.Tensor) -> str:
    """Return a stable content hash of an image batch tensor."""
    arr = image_tensor.detach().to(torch.float32).cpu().contiguous().numpy()
    return hashlib.sha1(arr.tobytes()).hexdigest()


class TeacherCache:
    """In-memory (optionally disk-backed) cache of teacher head outputs.

    Each entry stores ``boxes``, ``scores`` and the neck ``feats`` for one
    batch, keyed by a content hash of the augmented image tensor.
    """

    def __init__(self, cache_dir: str | Path | None = None) -> None:
        """Create a cache, optionally persisting entries to ``cache_dir``."""
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._memory: dict[str, dict[str, Any]] = {}
        self.hits = 0
        self.misses = 0

    def get(self, images: torch.Tensor) -> dict[str, Any] | None:
        """Return cached teacher outputs for ``images`` or None on a miss."""
        key = _fingerprint(images)
        entry = self._memory.get(key)
        if entry is None and self.cache_dir is not None:
            path = self.cache_dir / f"{key}.pt"
            if path.is_file():
                entry = torch.load(path, map_location="cpu", weights_only=False)
                self._memory[key] = entry
        if entry is None:
            self.misses += 1
            return None
        self.hits += 1
        return {k: v.to(images.device) for k, v in entry.items()}

    def put(self, images: torch.Tensor, outputs: dict[str, Any]) -> None:
        """Store teacher outputs for ``images``.

        Only tensor values (``boxes``/``scores`` and the ``feats`` list) are
        stored; the list is folded into a flat dict of indexed tensors.
        """
        key = _fingerprint(images)
        stored: dict[str, Any] = {
            "boxes": outputs["boxes"].detach().to(torch.float32).cpu(),
            "scores": outputs["scores"].detach().to(torch.float32).cpu(),
        }
        for i, feat in enumerate(outputs.get("feats", [])):
            stored[f"feat_{i}"] = feat.detach().to(torch.float32).cpu()
        self._memory[key] = stored
        if self.cache_dir is not None:
            torch.save(stored, self.cache_dir / f"{key}.pt")

    @staticmethod
    def unpack(entry: dict[str, Any], device: torch.device) -> dict[str, Any]:
        """Reconstruct the ``{boxes, scores, feats}`` dict from a cache entry."""
        feats = []
        i = 0
        while f"feat_{i}" in entry:
            feats.append(entry[f"feat_{i}"].to(device))
            i += 1
        return {
            "boxes": entry["boxes"].to(device),
            "scores": entry["scores"].to(device),
            "feats": feats,
        }

    def summary(self) -> dict[str, int]:
        """Return hit/miss counters for logging."""
        return {"hits": self.hits, "misses": self.misses, "size": len(self._memory)}
