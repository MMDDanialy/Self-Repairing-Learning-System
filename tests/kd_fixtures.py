"""Shared pytest/unittest fixtures for KD tests that need a tiny real dataset.

Builds a temporary YOLO-format dataset (``images/`` + ``labels/``) from a
handful of real VisDrone-Person images when they exist locally, or from small
synthetic JPEGs otherwise, so the real-model integration test has something to
read without depending on the 6471-image dataset or the Kaggle filesystem.
"""

from __future__ import annotations

import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

__all__ = ["TinyDataset", "build_tiny_dataset"]


@dataclass
class TinyDataset:
    """Paths and metadata for a generated tiny dataset."""

    root: Path
    yaml_path: Path
    num_images: int
    tempdir: tempfile.TemporaryDirectory

    def cleanup(self) -> None:
        """Remove the temporary directory."""
        self.tempdir.cleanup()


def _write_synthetic_jpeg(path: Path, width: int = 320, height: int = 320) -> None:
    """Write a small solid-colour JPEG using Pillow."""
    from PIL import Image

    Image.new("RGB", (width, height), (64, 96, 128)).save(path, "JPEG")


def build_tiny_dataset(
    num_images: int = 4,
    *,
    source_images_dir: str | Path | None = "data/processed/visdrone_person/images",
    source_labels_dir: str | Path | None = "data/processed/visdrone_person/labels",
) -> TinyDataset:
    """Create a tiny YOLO dataset, copying real images when available.

    Args:
        num_images: Number of images to include.
        source_images_dir: Directory with real images (optional).
        source_labels_dir: Directory with matching YOLO labels (optional).

    Returns:
        A :class:`TinyDataset`; call ``.cleanup()`` when done.
    """
    tmp = tempfile.TemporaryDirectory(prefix="kd_tiny_")
    root = Path(tmp.name)
    images_dir = root / "images"
    labels_dir = root / "labels"
    images_dir.mkdir()
    labels_dir.mkdir()

    src_imgs = Path(source_images_dir) if source_images_dir else None
    src_lbls = Path(source_labels_dir) if source_labels_dir else None
    used = 0
    if src_imgs is not None and src_imgs.is_dir():
        for img in sorted(src_imgs.iterdir()):
            if img.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            dst = images_dir / img.name
            shutil.copy2(img, dst)
            label = None
            if src_lbls is not None:
                candidate = src_lbls / f"{img.stem}.txt"
                if candidate.is_file():
                    label = candidate
            (labels_dir / f"{img.stem}.txt").write_text(
                label.read_text(encoding="utf-8") if label else "", encoding="utf-8"
            )
            used += 1
            if used >= num_images:
                break

    while used < num_images:
        stem = f"synthetic_{used:03d}"
        _write_synthetic_jpeg(images_dir / f"{stem}.jpg")
        (labels_dir / f"{stem}.txt").write_text("0 0.5 0.5 0.2 0.3\n", encoding="utf-8")
        used += 1

    yaml_path = root / "data.yaml"
    yaml_path.write_text(
        f"path: {root.as_posix()}\ntrain: images\nval: images\nnames:\n  0: Person\n",
        encoding="utf-8",
    )
    return TinyDataset(root=root, yaml_path=yaml_path, num_images=used, tempdir=tmp)
