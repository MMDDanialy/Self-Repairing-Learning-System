# KD Pipeline — v2 Change Summary

Remediation applied after the v1 technical audit. All changes were made in the
repository; no dataset or teacher checkpoint was modified, and no training run,
commit, or push was performed.

## Approved decisions (implemented)

1. **EMA is authoritative** for validation, best-checkpoint selection, final
   evaluation, and deployment.
2. **First Kaggle smoke test runs in FP32**; AMP is enabled for real training
   only after CUDA numerical safety is verified.
3. **Primary comparison:** A = KD harness with all KD losses disabled; B = same
   harness with KD enabled. A stock Ultralytics baseline is optional and does not
   replace this comparison.

## What was fixed

| # | Fix | Where | Regression test(s) |
|---|---|---|---|
| 1 | Save EMA as the authoritative `model`; keep raw `student` for resume; store `ema_updates`. `evaluate_checkpoint` loads `model`. Selection, saved model, and metrics now refer to the same EMA. | `src/kd/trainer.py`, `src/kd/evaluate.py` | `test_saved_model_is_the_ema_snapshot`, `test_evaluate_loads_the_saved_ema`, `test_resume_restores_state` |
| 2 | fp16 all-background fallback computed in fp32 (no overflow), still connected to the student graph. | `src/kd/losses.py` | `test_fp16_all_background_finite_loss_and_grad`, `test_fp16_all_background_grad_connected_to_student` |
| 3 | `save_period` 1 → 10; single module copy per checkpoint (72.8 → 62.2 MB); EMA recovered from `model` on resume. | `src/kd/config.py`, `configs/kd/*.json` | `test_primary_configs_use_save_period_10`, `test_checkpoint_contains_required_state` |
| 4 | Multi-class foreground weight uses independent sigmoid `max_c sigmoid(z_c)` (not softmax). | `src/kd/losses.py` | `test_multi_class_background_is_masked`, `test_multi_class_one_confident_class_is_kept`, single-class tests |
| 5 | Fixed broken public API in `src/kd/__init__.py`. | `src/kd/__init__.py` | `test_package_exports_are_importable` |
| 6 | Removed unused `patience`; early stopping documented unsupported. | `src/kd/config.py`, configs | `test_removed_fields_are_gone` |
| 7 | Removed dead fields `det_cls_weight`, `feat_temperature`, `evaluation.save_json`, `teacher.half`, `dataset.test_split`. | `src/kd/config.py`, configs | `test_no_dead_config_keys_in_shipped_configs`, `test_removed_fields_are_gone` |
| 8 | Latency benchmark reports `requested_device`/`measured_device`/`device_fallback` and warns; a CPU number cannot masquerade as GPU latency. | `src/kd/evaluate.py` | `test_cpu_fallback_is_reported`, `test_no_fallback_when_cpu_requested` |
| 9 | (Found in v2) fp16 checkpoints crashed fp32 input in evaluate/benchmark; now `.float()` before running. | `src/kd/evaluate.py` | `test_current_format_loads_model_key`, latency tests |
| 10 | (New) guard that baseline and KD configs differ only in KD activation. | `configs/kd/*.json` | `test_primary_configs_identical_except_kd` |

## Test results (local, CPU, real models)

```
python -m unittest discover -s tests -p "test_*.py"
Ran 134 tests ... OK    (134 passed, 0 failed, 0 skipped)
```

Integration check (`python -m src.kd.cli integration --config configs/kd/local_smoke.json`):
`passed: true`. Note: on this local VisDrone batch the P-DESTRE teacher assigns
zero anchors a foreground probability ≥ 0.10 (`localization_active_anchors: 0`),
so localization KD is legitimately 0 here — the loss path is proven by unit
tests with confident synthetic logits.

## What remains unverified (must be tested on Kaggle)

- CUDA AMP end-to-end (GradScaler, autocast numerics) — no GPU locally.
- T4 memory headroom for YOLO11x teacher + YOLO11n student at bs16/640.
- Real per-epoch training time.
- Any KD-vs-baseline accuracy delta.
- Ultralytics **8.4.212** / PyTorch **2.11.0+cu130** compatibility (verified only
  against 8.4.211 / torch 2.15.0+cpu here).
- The Kaggle filesystem paths (`/kaggle/working/...`).
- ONNX/NCNN export and Raspberry Pi 5 latency.

## Deliberately not changed

- Optimizer recipe (single param group, `auto→AdamW@lr0` for short runs, no
  `nbs`/bias warm-up). Fair for A-vs-B; for short runs prefer `optimizer: SGD`.
- Total-loss scaling (heuristic; λ needs empirical tuning).
- Teacher cache wiring (unused), seed-variance analysis.

These are design choices, not defects; changing them would alter training
dynamics. They are documented as caveats in the technical audit (§4.2b, §2.7).
