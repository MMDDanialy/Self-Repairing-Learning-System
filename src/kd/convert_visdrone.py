"""Convert the processed VisDrone-Person annotations into YOLO label files.

``src/data/process_visdrone_person.py`` writes VisDrone's 8-field CSV format
(``left,top,width,height,score,class,truncation,occlusion``).  Ultralytics'
detection pipeline needs normalized ``class cx cy w h`` label files next to an
``images/`` directory.  This converter bridges the two without mutating the
original annotations, so the CSV remains the source of truth.

Usage::

    python -m src.kd.convert_visdrone --processed-dir data/processed/visdrone_person
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

__all__ = ["convert_annotations", "write_dataset_yaml"]


def _read_image_size(path: Path) -> tuple[int, int] | None:
    """Return ``(width, height)`` for an image using Pillow (a Ultralytics dep)."""
    try:
        from PIL import Image
    except ImportError:  # pragma: no cover - Pillow ships with ultralytics
        raise RuntimeError("Pillow is required to convert annotations (pip install pillow)")
    try:
        with Image.open(path) as im:
            return im.size
    except OSError:
        return None


def convert_annotations(processed_dir: str | Path) -> dict[str, int]:
    """Write ``labels/<stem>.txt`` YOLO files for every image in ``images/``.

    Args:
        processed_dir: Directory containing ``images/`` and ``annotations/``
            (the output of ``process_visdrone_person.py``).

    Returns:
        Counters: images, labels written, boxes, skipped images, invalid lines.
    """
    root = Path(processed_dir)
    images_dir = root / "images"
    ann_dir = root / "annotations"
    labels_dir = root / "labels"
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")
    if not ann_dir.is_dir():
        raise FileNotFoundError(f"Annotations directory not found: {ann_dir}")
    labels_dir.mkdir(parents=True, exist_ok=True)

    counters = {"images": 0, "labels_written": 0, "boxes": 0, "skipped": 0, "invalid_lines": 0}
    for img_path in sorted(images_dir.iterdir()):
        if img_path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        counters["images"] += 1
        size = _read_image_size(img_path)
        if size is None:
            counters["skipped"] += 1
            continue
        w_img, h_img = size
        ann_path = ann_dir / f"{img_path.stem}.txt"
        lines_out: list[str] = []
        if ann_path.is_file():
            for line in ann_path.read_text(encoding="utf-8", errors="replace").splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) != 8:
                    if line.strip():
                        counters["invalid_lines"] += 1
                    continue
                try:
                    x, y, w, h = (float(parts[i]) for i in range(4))
                    cls = int(parts[5])
                except ValueError:
                    counters["invalid_lines"] += 1
                    continue
                if w <= 0 or h <= 0:
                    counters["invalid_lines"] += 1
                    continue
                cx = (x + w / 2.0) / w_img
                cy = (y + h / 2.0) / h_img
                nw = w / w_img
                nh = h / h_img
                # Clamp to [0, 1] to guard against boxes slightly outside the frame.
                cx, cy = min(max(cx, 0.0), 1.0), min(max(cy, 0.0), 1.0)
                nw, nh = min(max(nw, 0.0), 1.0), min(max(nh, 0.0), 1.0)
                lines_out.append(f"{cls} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
        (labels_dir / f"{img_path.stem}.txt").write_text("\n".join(lines_out), encoding="utf-8")
        counters["labels_written"] += 1
        counters["boxes"] += len(lines_out)

    logger.info("Converted %s", counters)
    return counters


def write_dataset_yaml(
    processed_dir: str | Path, class_names: list[str] | None = None
) -> Path:
    """Write a Ultralytics dataset YAML pointing at ``processed_dir``.

    The same directory is used for train and val here (the split is a research
    concern handled on Kaggle); this YAML exists so a laptop can build datasets.
    """
    root = Path(processed_dir).resolve()
    class_names = class_names or ["Person"]
    names_block = "\n".join(f"  {i}: {n}" for i, n in enumerate(class_names))
    content = (
        f"path: {root.as_posix()}\n"
        "train: images\n"
        "val: images\n"
        f"names:\n{names_block}\n"
    )
    yaml_path = root / "dataset.yaml"
    yaml_path.write_text(content, encoding="utf-8")
    return yaml_path


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Convert VisDrone-Person annotations to YOLO labels.")
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed/visdrone_person"))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    counters = convert_annotations(args.processed_dir)
    yaml_path = write_dataset_yaml(args.processed_dir)
    print(f"Wrote YOLO labels and dataset YAML: {yaml_path}")
    print(counters)
    return 0


if __name__ == "__main__":
    sys.exit(main())
