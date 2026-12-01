"""Tests for configuration loading, override and validation.

These tests use temporary files and never require a GPU or real model weights,
so they run anywhere.  They pin down the behaviours the training pipeline
relies on: strict validation, dotted-path overrides, path resolution, and clear
errors for invalid loss weights or class-count mismatches.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.kd.config import (
    ConfigError,
    DatasetConfig,
    DistillationConfig,
    EvaluationConfig,
    KDConfig,
    StudentConfig,
    TeacherConfig,
    TrainingConfig,
    load_config,
)


def _make_dataset(root: Path, n_classes: int = 1) -> Path:
    """Create a minimal images/ + labels/ dataset and return its YAML path."""
    images = root / "images"
    labels = root / "labels"
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    # A single 1x1 dummy image is enough for file-existence validation.
    (images / "img0.jpg").write_bytes(b"\xff\xd8\xff\xd9")
    (labels / "img0.txt").write_text("0 0.5 0.5 0.1 0.1\n", encoding="utf-8")
    names = "\n".join(f"  {i}: class{i}" for i in range(n_classes))
    yaml_path = root / "data.yaml"
    yaml_path.write_text(
        f"path: {root.as_posix()}\ntrain: images\nval: images\nnames:\n{names}\n",
        encoding="utf-8",
    )
    return yaml_path


class TestConfigValidation(unittest.TestCase):
    """Numeric and structural validation of config sections."""

    def test_distillation_rejects_negative_weight(self):
        with self.assertRaises(ConfigError):
            DistillationConfig(lambda_det=-1.0)

    def test_distillation_rejects_bad_temperature(self):
        with self.assertRaises(ConfigError):
            DistillationConfig(det_temperature=0.0)

    def test_distillation_rejects_bad_feat_level(self):
        with self.assertRaises(ConfigError):
            DistillationConfig(feat_levels=(0, 5))

    def test_distillation_enabled_flag(self):
        self.assertFalse(DistillationConfig().enabled)
        self.assertTrue(DistillationConfig(lambda_det=0.1).enabled)

    def test_weight_for_epoch_warmup_and_ramp(self):
        d = DistillationConfig(warmup_epochs=2, ramp_epochs=4)
        self.assertEqual(d.weight_for_epoch(0), 0.0)
        self.assertEqual(d.weight_for_epoch(1), 0.0)
        self.assertAlmostEqual(d.weight_for_epoch(2), 0.0)
        self.assertAlmostEqual(d.weight_for_epoch(3), 0.25)
        self.assertAlmostEqual(d.weight_for_epoch(4), 0.5)
        self.assertEqual(d.weight_for_epoch(10), 1.0)

    def test_training_rejects_bad_optimizer(self):
        with self.assertRaises(ConfigError):
            TrainingConfig(optimizer="RMSprop")

    def test_training_rejects_bad_lrf(self):
        with self.assertRaises(ConfigError):
            TrainingConfig(lrf=1.5)

    def test_dataset_class_name_count_mismatch(self):
        with self.assertRaises(ConfigError):
            DatasetConfig(yaml_path="x.yaml", num_classes=2, class_names=("Person",))

    def test_paths_are_coerced(self):
        d = DatasetConfig(yaml_path="some/path.yaml")
        self.assertIsInstance(d.yaml_path, Path)
        t = TeacherConfig(weights="w.pt")
        self.assertIsInstance(t.weights, Path)
        s = StudentConfig(init="i.pt")
        self.assertIsInstance(s.init, Path)


class TestLoadConfig(unittest.TestCase):
    """End-to-end config loading from JSON."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.yaml = _make_dataset(self.root)
        self.teacher = self.root / "teacher.pt"
        self.teacher.write_bytes(b"fake")
        self.student = self.root / "yolo11n.pt"
        self.student.write_bytes(b"fake")
        self.payload = {
            "dataset": {"yaml_path": str(self.yaml), "num_classes": 1, "class_names": ["Person"]},
            "teacher": {"weights": str(self.teacher), "device": "cpu"},
            "student": {"init": str(self.student), "device": "cpu"},
            "distillation": {"lambda_det": 1.0, "lambda_loc": 0.5},
            "training": {"epochs": 2, "batch_size": 2, "workers": 0, "device": "cpu"},
        }
        self.cfg_path = self.root / "cfg.json"
        self.cfg_path.write_text(json.dumps(self.payload), encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def test_load_valid(self):
        cfg = load_config(self.cfg_path)
        self.assertIsInstance(cfg, KDConfig)
        self.assertEqual(cfg.distillation.lambda_det, 1.0)
        self.assertTrue(cfg.distillation.enabled)

    def test_missing_file_raises(self):
        with self.assertRaises(ConfigError):
            load_config(self.root / "nope.json")

    def test_missing_teacher_raises(self):
        self.teacher.unlink()
        with self.assertRaises(ConfigError):
            load_config(self.cfg_path)

    def test_missing_dataset_raises(self):
        self.yaml.unlink()
        with self.assertRaises(ConfigError):
            load_config(self.cfg_path)

    def test_class_count_mismatch_against_yaml(self):
        payload = json.loads(self.cfg_path.read_text())
        payload["dataset"]["num_classes"] = 2
        payload["dataset"]["class_names"] = ["Person", "Other"]
        self.cfg_path.write_text(json.dumps(payload))
        with self.assertRaises(ConfigError):
            load_config(self.cfg_path)

    def test_overrides(self):
        cfg = load_config(self.cfg_path, overrides={"training.epochs": 7, "distillation.lambda_loc": 2.0})
        self.assertEqual(cfg.training.epochs, 7)
        self.assertEqual(cfg.distillation.lambda_loc, 2.0)

    def test_unknown_override_raises(self):
        with self.assertRaises(ConfigError):
            load_config(self.cfg_path, overrides={"training.nonexistent": 1})

    def test_validate_files_false_skips_disk(self):
        self.teacher.unlink()
        cfg = load_config(self.cfg_path, validate_files=False)
        self.assertFalse(cfg.teacher.weights.exists())

    def test_bad_json_raises(self):
        self.cfg_path.write_text("{ not json ")
        with self.assertRaises(ConfigError):
            load_config(self.cfg_path)


class TestShippedConfigs(unittest.TestCase):
    """The configs shipped in configs/kd/ must be well-formed."""

    def test_shipped_configs_parse(self):
        cfg_dir = Path("configs/kd")
        if not cfg_dir.is_dir():
            self.skipTest("configs/kd not present")
        for path in cfg_dir.glob("*.json"):
            with self.subTest(config=path.name):
                raw = json.loads(path.read_text(encoding="utf-8"))
                for key in ("dataset", "teacher", "student", "distillation", "training"):
                    self.assertIn(key, raw, f"{path.name} missing '{key}'")
                # Construct sections without touching disk to validate numeric fields.
                DistillationConfig(**raw["distillation"])
                TrainingConfig(**raw["training"])

    def test_primary_configs_identical_except_kd(self):
        """Baseline and KD must differ only in KD activation (and thus teacher load)."""
        base = json.loads(Path("configs/kd/student_baseline.json").read_text(encoding="utf-8"))
        kd = json.loads(Path("configs/kd/student_kd.json").read_text(encoding="utf-8"))
        self.assertEqual(base["dataset"], kd["dataset"])
        self.assertEqual(base["student"], kd["student"])
        self.assertEqual(base["teacher"], kd["teacher"])
        self.assertEqual(base["evaluation"], kd["evaluation"])
        # Training differs only in the run name (and must otherwise match exactly).
        base_tr = {k: v for k, v in base["training"].items() if k != "name"}
        kd_tr = {k: v for k, v in kd["training"].items() if k != "name"}
        self.assertEqual(base_tr, kd_tr)
        self.assertEqual(base["training"]["name"], "student_baseline")
        self.assertEqual(kd["training"]["name"], "student_kd")
        # Baseline is exactly the absence of KD; KD enables at least one term.
        self.assertEqual(
            (base["distillation"]["lambda_det"], base["distillation"]["lambda_loc"],
             base["distillation"]["lambda_feat"]), (0.0, 0.0, 0.0))
        self.assertTrue(any(kd["distillation"][k] > 0 for k in ("lambda_det", "lambda_loc", "lambda_feat")))

    def test_primary_configs_use_save_period_10(self):
        for name in ("student_baseline.json", "student_kd.json"):
            raw = json.loads(Path("configs/kd", name).read_text(encoding="utf-8"))
            self.assertEqual(raw["training"]["save_period"], 10, name)

    def test_no_dead_config_keys_in_shipped_configs(self):
        """Removed/never-consumed keys must not appear in shipped configs."""
        dead = {"test_split", "half", "det_cls_weight", "feat_temperature", "save_json", "patience"}
        cfg_dir = Path("configs/kd")
        if not cfg_dir.is_dir():
            self.skipTest("configs/kd not present")
        for path in cfg_dir.glob("*.json"):
            raw = json.loads(path.read_text(encoding="utf-8"))
            def walk(node):
                found = set()
                if isinstance(node, dict):
                    for k, v in node.items():
                        if k in dead:
                            found.add(k)
                        found |= walk(v)
                elif isinstance(node, list):
                    for v in node:
                        found |= walk(v)
                return found
            self.assertEqual(walk(raw), set(), f"{path.name} still has dead keys")


class TestPublicApi(unittest.TestCase):
    """The package's declared public API must actually be importable."""

    def test_package_exports_are_importable(self):
        import src.kd as kd

        for name in kd.__all__:
            self.assertTrue(hasattr(kd, name), f"src.kd.__all__ lists {name} but it is not importable")

    def test_removed_fields_are_gone(self):
        d = DistillationConfig()
        self.assertFalse(hasattr(d, "det_cls_weight"))
        self.assertFalse(hasattr(d, "feat_temperature"))
        tr = TrainingConfig()
        self.assertFalse(hasattr(tr, "patience"))
        ev = EvaluationConfig()
        self.assertFalse(hasattr(ev, "save_json"))


if __name__ == "__main__":
    unittest.main()
