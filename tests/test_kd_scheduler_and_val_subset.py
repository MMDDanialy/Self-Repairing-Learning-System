"""Regression tests for two KD trainer fixes.

1. The LR scheduler must not advance when ``GradScaler`` skipped the optimizer
   step (gradient overflow under AMP).  Advancing on a skipped step burns
   schedule steps for weight updates that never happened.
2. ``_val_data_arg`` must build the smoke-validation subset from images that
   have valid, non-empty YOLO labels, cap it at the requested image count, and
   fail loudly when no labelled image exists.

These tests are fast and need no model weights: they drive a tiny scripted
module through the real ``train_epoch`` loop, or exercise the label-selection
helpers directly.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

from src.kd.trainer import (
    KDTrainer,
    _has_valid_label,
    _label_path_for,
    _select_labelled_images,
)


class _ScriptedTrainer:
    """Minimal stand-in exposing only what the batch loop of train_epoch uses."""

    def __init__(self, amp_enabled: bool, step_returns: list[bool]):
        self.amp_enabled = amp_enabled
        self.student = SimpleNamespace(train_mode=lambda: None)
        self.feature_distiller = None
        self.teacher = None
        self.optimizer = torch.optim.SGD([torch.nn.Parameter(torch.ones(1))], lr=0.1)
        self.scheduler = mock.Mock()
        self.scaler = mock.Mock()
        # Model a real GradScaler: with AMP enabled the scale is 65536 and
        # update() halves it whenever the step was skipped; with AMP disabled
        # the scale is permanently 1.0 and never changes (gradients are not
        # checked, so the optimizer always runs).
        self._scale = 65536.0 if amp_enabled else 1.0
        self._last_step_skipped = False

        def _step(_opt) -> None:
            self._last_step_skipped = amp_enabled and step_returns.pop(0) is False

        def _update() -> None:
            if self._last_step_skipped:
                self._scale /= 2.0

        self.scaler.step.side_effect = _step
        self.scaler.update.side_effect = _update
        self.scaler.get_scale.side_effect = lambda: self._scale
        self.ema = None
        self.state = SimpleNamespace(global_step=0)
        self.cfg = SimpleNamespace(
            training=SimpleNamespace(
                max_train_batches=0, log_interval=0, epochs=1, grad_clip_norm=0.0
            )
        )
        self.steps_per_epoch = len(step_returns)
        self.train_loader = [{"batch": i} for i in range(len(step_returns))]
        self.compute_losses = lambda batch, epoch: (
            torch.zeros((), requires_grad=True),
            {"total": 0.0, "det_total": 0.0, "kd_total": 0.0},
        )


def _run_batch_loop(amp_enabled: bool, step_returns: list[bool]) -> mock.Mock:
    """Run KDTrainer.train_epoch's body against a scripted trainer; return scheduler mock."""
    stub = _ScriptedTrainer(amp_enabled, list(step_returns))
    # train_epoch only touches the fields stubbed above, so binding the real
    # method to the stub exercises the actual control flow.
    KDTrainer.train_epoch(stub, epoch=0)
    return stub.scheduler


class TestSchedulerAdvancement(unittest.TestCase):
    """Scheduler.step() is conditional on the optimizer actually stepping."""

    def test_scheduler_steps_when_optimizer_steps(self):
        scheduler = _run_batch_loop(amp_enabled=True, step_returns=[True, True, True])
        self.assertEqual(scheduler.step.call_count, 3)

    def test_scheduler_skips_when_scaler_skips_step(self):
        scheduler = _run_batch_loop(amp_enabled=True, step_returns=[True, False, True])
        self.assertEqual(scheduler.step.call_count, 2)

    def test_scheduler_never_advances_when_every_step_is_skipped(self):
        scheduler = _run_batch_loop(amp_enabled=True, step_returns=[False, False])
        scheduler.step.assert_not_called()

    def test_amp_disabled_always_steps_scheduler(self):
        # GradScaler is disabled: get_scale() is 1.0 before and after, so every
        # batch counts as a real optimizer step regardless of scaler.step return.
        scheduler = _run_batch_loop(amp_enabled=False, step_returns=[False, False, False])
        self.assertEqual(scheduler.step.call_count, 3)


def _write_yolo_image_set(root: Path, labels: dict[str, str]) -> list[str]:
    """Create images/ + labels/ under ``root``; return absolute image paths.

    ``labels`` maps image stem -> label file text (empty string = empty file).
    """
    images = root / "images"
    label_dir = root / "labels"
    images.mkdir(parents=True)
    label_dir.mkdir(parents=True)
    paths: list[str] = []
    for stem, text in labels.items():
        img = images / f"{stem}.jpg"
        img.write_bytes(b"\xff\xd8\xff\xd9")  # JPEG SOI/EOI; content is irrelevant
        (label_dir / f"{stem}.txt").write_text(text, encoding="utf-8")
        paths.append(str(img))
    return paths


class TestLabelSelectionHelpers(unittest.TestCase):
    """Unit tests for the label-path mapping and validity predicate."""

    def test_label_path_swaps_images_directory_for_labels(self):
        p = _label_path_for(Path("/data/ds/images/val/a.jpg"))
        self.assertEqual(p, Path("/data/ds/labels/val/a.txt"))

    def test_label_path_without_images_component_keeps_parent(self):
        p = _label_path_for(Path("/data/ds/val/a.png"))
        self.assertEqual(p, Path("/data/ds/val/a.txt"))

    def test_valid_label_accepts_well_formed_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            imgs = _write_yolo_image_set(root, {"a": "0 0.5 0.5 0.2 0.3\n"})
            self.assertTrue(_has_valid_label(Path(imgs[0])))

    def test_empty_label_is_not_valid(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            imgs = _write_yolo_image_set(root, {"a": ""})
            self.assertFalse(_has_valid_label(Path(imgs[0])))

    def test_malformed_and_out_of_range_labels_are_not_valid(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            imgs = _write_yolo_image_set(
                root,
                {
                    "short": "0 0.5 0.5\n",              # too few fields
                    "range": "0 0.5 1.7 0.2 0.3\n",      # coordinate outside [0,1]
                    "cls": "-1 0.5 0.5 0.2 0.3\n",       # negative class id
                    "comment": "# header only\n",
                },
            )
            for img in imgs:
                self.assertFalse(_has_valid_label(Path(img)), img)

    def test_missing_label_file_is_not_valid(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            imgs = _write_yolo_image_set(root, {"a": "0 0.5 0.5 0.2 0.3\n"})
            (root / "labels" / "a.txt").unlink()
            self.assertFalse(_has_valid_label(Path(imgs[0])))


class TestValSubsetSelection(unittest.TestCase):
    """_select_labelled_images picks labelled images and respects the cap."""

    def test_selects_labelled_images_skipping_empty_ones(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            imgs = _write_yolo_image_set(
                root,
                {
                    "empty_1": "",
                    "good_1": "0 0.5 0.5 0.2 0.3\n",
                    "empty_2": "",
                    "good_2": "0 0.4 0.4 0.1 0.1\n",
                },
            )
            picked = _select_labelled_images(imgs, limit=10, yaml_path=root / "data.yaml")
            self.assertEqual(picked, [imgs[1], imgs[3]])

    def test_respects_requested_maximum(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            labels = {f"img_{i}": "0 0.5 0.5 0.2 0.3\n" for i in range(5)}
            imgs = _write_yolo_image_set(root, labels)
            picked = _select_labelled_images(imgs, limit=2, yaml_path=root / "data.yaml")
            self.assertEqual(picked, imgs[:2])

    def test_returns_empty_when_no_image_is_labelled(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            imgs = _write_yolo_image_set(root, {"a": "", "b": ""})
            picked = _select_labelled_images(imgs, limit=5, yaml_path=root / "data.yaml")
            self.assertEqual(picked, [])

    def test_relative_entries_resolve_against_yaml_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_yolo_image_set(root, {"a": "0 0.5 0.5 0.2 0.3\n"})
            # Simulate a .txt list with a path relative to the dataset root.
            picked = _select_labelled_images(
                ["images/a.jpg"], limit=5, yaml_path=root / "data.yaml"
            )
            self.assertEqual(picked, ["images/a.jpg"])


class TestValDataArgFailsClearly(unittest.TestCase):
    """_val_data_arg raises a clear error when no labelled image exists."""

    def _stub(self, yaml_path: Path, save_dir: Path, max_val_batches: int = 1):
        stub = SimpleNamespace(
            cfg=SimpleNamespace(
                training=SimpleNamespace(max_val_batches=max_val_batches),
                evaluation=SimpleNamespace(batch_size=2),
                dataset=SimpleNamespace(yaml_path=yaml_path),
            ),
            save_dir=save_dir,
        )
        return stub

    def test_subset_file_contains_only_labelled_images_and_respects_cap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_yolo_image_set(
                root,
                {
                    "empty_1": "",
                    "good_1": "0 0.5 0.5 0.2 0.3\n",
                    "empty_2": "",
                    "good_2": "0 0.4 0.4 0.1 0.1\n",
                },
            )
            yaml_path = root / "data.yaml"
            yaml_path.write_text(
                f"path: {root.as_posix()}\nval: images\ntrain: images\nnames:\n  0: Person\n",
                encoding="utf-8",
            )
            run_dir = root / "run"
            run_dir.mkdir()
            # batch_size=2, max_val_batches=1 -> cap of 2 images.
            stub = self._stub(yaml_path, run_dir, max_val_batches=1)
            out_yaml = KDTrainer._val_data_arg(stub)

            subset_txt = Path(out_yaml).parent / "val_subset.txt"
            lines = [ln for ln in subset_txt.read_text(encoding="utf-8").splitlines() if ln]
            self.assertEqual(len(lines), 2, lines)
            for line in lines:
                self.assertIn(Path(line).stem, {"good_1", "good_2"}, line)

    def test_raises_when_subset_has_no_labelled_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_yolo_image_set(root, {"a": "", "b": ""})
            yaml_path = root / "data.yaml"
            yaml_path.write_text(
                f"path: {root.as_posix()}\nval: images\ntrain: images\nnames:\n  0: Person\n",
                encoding="utf-8",
            )
            stub = self._stub(yaml_path, root / "run")
            (root / "run").mkdir()
            with self.assertRaises(RuntimeError) as ctx:
                KDTrainer._val_data_arg(stub)
            self.assertIn("no", str(ctx.exception).lower())
            self.assertIn("label", str(ctx.exception).lower())


if __name__ == "__main__":
    unittest.main()
