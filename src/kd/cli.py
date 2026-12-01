"""Command-line entry points for training, evaluation and comparison.

Provides a single ``python -m src.kd.cli`` interface with subcommands:

* ``train``     -- run a baseline or KD training job (optionally resume)
* ``evaluate``  -- evaluate a checkpoint on val or test
* ``compare``   -- evaluate teacher / baseline / KD and write a comparison JSON
* ``integration`` -- run the real forward/backward integration check

Every command validates the config first and fails with a clear message rather
than a partial run.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from src.kd.config import KDConfig, load_config

logger = logging.getLogger(__name__)


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


def _apply_cli_overrides(cfg: KDConfig, args: argparse.Namespace) -> KDConfig:
    """Apply the handful of CLI overrides that are convenient to expose."""
    overrides: dict[str, object] = {}
    if getattr(args, "epochs", None) is not None:
        overrides["training.epochs"] = args.epochs
    if getattr(args, "batch_size", None) is not None:
        overrides["training.batch_size"] = args.batch_size
    if getattr(args, "device", None) is not None:
        overrides["training.device"] = args.device
        overrides["student.device"] = args.device
        overrides["teacher.device"] = args.device
    if getattr(args, "name", None) is not None:
        overrides["training.name"] = args.name
    if getattr(args, "project", None) is not None:
        overrides["training.project"] = args.project
    if getattr(args, "max_train_batches", None) is not None:
        overrides["training.max_train_batches"] = args.max_train_batches
    return cfg.with_overrides(**overrides) if overrides else cfg


def cmd_train(args: argparse.Namespace) -> int:
    """Train (baseline or KD) from a config, optionally resuming."""
    from src.kd.trainer import KDTrainer

    cfg = _apply_cli_overrides(load_config(args.config), args)
    trainer = KDTrainer(cfg, resume_from=args.resume)
    summary = trainer.fit()
    print(json.dumps({"best_fitness": summary["best_fitness"], "save_dir": summary["save_dir"]}, indent=2))
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    """Evaluate a checkpoint on val or test."""
    from src.kd.evaluate import evaluate_checkpoint, write_results

    cfg = load_config(args.config)
    metrics = evaluate_checkpoint(args.weights, cfg, split=args.split)
    print(json.dumps(metrics, indent=2))
    if args.output:
        write_results(metrics, args.output)
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    """Evaluate teacher / baseline / KD and write a comparison report."""
    from src.kd.evaluate import (
        benchmark_latency,
        compare_results,
        evaluate_checkpoint,
        write_results,
    )

    cfg = load_config(args.config)
    split = args.split
    logger.info("Evaluating teacher, baseline and KD on split=%s", split)
    teacher = evaluate_checkpoint(args.teacher, cfg, split=split)
    baseline = evaluate_checkpoint(args.baseline, cfg, split=split)
    kd = evaluate_checkpoint(args.kd, cfg, split=split)

    # Latency must be measured under one condition for all three.
    for name, path, target in (
        ("teacher", args.teacher, teacher),
        ("baseline", args.baseline, baseline),
        ("kd", args.kd, kd),
    ):
        target.update(benchmark_latency(path, cfg, batch=args.latency_batch))

    comparison = compare_results(teacher, baseline, kd)
    comparison["split"] = split
    comparison["latency_batch"] = args.latency_batch
    if args.output:
        write_results(comparison, args.output)
    print(json.dumps(comparison, indent=2))
    return 0


def cmd_integration(args: argparse.Namespace) -> int:
    """Run the real forward/backward integration check."""
    from src.kd.integration_check import run_integration_check

    cfg = load_config(args.config)
    report = run_integration_check(cfg, batch_size=args.batch_size, imgsz=args.imgsz)
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level argument parser."""
    parser = argparse.ArgumentParser(description="YOLO11x -> YOLO11n KD pipeline CLI")
    parser.add_argument("--log-level", default="INFO")
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="Train a baseline or KD run")
    p_train.add_argument("--config", type=Path, required=True)
    p_train.add_argument("--resume", type=Path, default=None, help="Checkpoint to resume from")
    p_train.add_argument("--epochs", type=int, default=None)
    p_train.add_argument("--batch-size", type=int, default=None)
    p_train.add_argument("--device", default=None)
    p_train.add_argument("--name", default=None)
    p_train.add_argument("--project", default=None)
    p_train.add_argument("--max-train-batches", type=int, default=None)
    p_train.set_defaults(func=cmd_train)

    p_eval = sub.add_parser("evaluate", help="Evaluate a checkpoint")
    p_eval.add_argument("--config", type=Path, required=True)
    p_eval.add_argument("--weights", type=Path, required=True)
    p_eval.add_argument("--split", choices=["val", "test"], default="val")
    p_eval.add_argument("--output", type=Path, default=None)
    p_eval.set_defaults(func=cmd_evaluate)

    p_cmp = sub.add_parser("compare", help="Compare teacher / baseline / KD")
    p_cmp.add_argument("--config", type=Path, required=True)
    p_cmp.add_argument("--teacher", type=Path, required=True)
    p_cmp.add_argument("--baseline", type=Path, required=True)
    p_cmp.add_argument("--kd", type=Path, required=True)
    p_cmp.add_argument("--split", choices=["val", "test"], default="val")
    p_cmp.add_argument("--latency-batch", type=int, default=1)
    p_cmp.add_argument("--output", type=Path, default=None)
    p_cmp.set_defaults(func=cmd_compare)

    p_int = sub.add_parser("integration", help="Run the real integration check")
    p_int.add_argument("--config", type=Path, required=True)
    p_int.add_argument("--batch-size", type=int, default=2)
    p_int.add_argument("--imgsz", type=int, default=None)
    p_int.set_defaults(func=cmd_integration)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and dispatch to the selected subcommand."""
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging(args.log_level)
    try:
        return int(args.func(args))
    except Exception as err:  # surface a clear failure, not a silent partial run
        logger.error("Command '%s' failed: %s", args.command, err)
        raise


if __name__ == "__main__":
    sys.exit(main())
