# YOLO11x → YOLO11n Knowledge Distillation

This document describes the **implemented** knowledge-distillation pipeline in
`src/kd/`. Everything here runs against real Ultralytics YOLO11 models; there is
no mock training path. Where a behaviour could not be verified on this machine
it is called out explicitly.

- Teacher: **YOLO11x**, frozen, fine-tuned on P-DESTRE.
- Student: **YOLO11n**, trainable, initialised from `yolo11n.pt`.
- Task: single-class person detection (`0: Person`).
- Target environment: Kaggle, NVIDIA Tesla T4, Ultralytics 8.4.x, PyTorch 2.x.

---

## 1. What is implemented, tested, and still unverified

| Capability | Status | Evidence |
|---|---|---|
| Real teacher/student adapters (frozen teacher) | Implemented, tested | `tests/test_kd_adapters.py`, `tests/test_kd_integration.py` |
| Differentiable detection KD (single- & multi-class) | Implemented, tested | `tests/test_kd_losses.py` |
| Differentiable localization KD (DFL, confidence-masked) | Implemented, tested | `tests/test_kd_losses.py` |
| Feature KD with trainable projection | Implemented, tested | `tests/test_kd_losses.py` |
| Combined configurable loss | Implemented, tested | `tests/test_kd_trainer.py` |
| Training engine (AMP, EMA, grad-clip, scheduler) | Implemented, tested on CPU | `tests/test_kd_trainer.py` |
| Checkpoint save / full resume | Implemented, tested | `tests/test_kd_trainer.py` |
| EMA is the authoritative saved/evaluated model | Implemented, tested | `tests/test_kd_trainer.py` |
| Evaluation (P/R/mAP, params, size, latency) | Implemented, tested | `src/kd/evaluate.py` |
| Real end-to-end run on GPU/Kaggle | **Unverified here** | requires Kaggle T4 + P-DESTRE images |
| Actual KD-vs-baseline mAP improvement | **Not measured here** | requires full training runs on Kaggle |

The integration and trainer tests ran here with the **real** YOLO11x checkpoint
(`outputs/yolo11x_pdestre_finetune/best.pt`) and real YOLO11n weights on CPU over
a small image set. They verify gradients flow into the student, never into the
teacher, and that a checkpoint resumes. They do **not** establish any accuracy
claim — that requires the full Kaggle runs described in §7.

---

## 2. Architecture

```
                 ┌─────────────────────────┐
   images ──────▶│  Frozen YOLO11x teacher  │  torch.inference_mode()
   (same batch)  │  (eval, requires_grad=F) │  → boxes (B,64,A), scores (B,1,A), feats
                 └─────────────────────────┘
                 ┌─────────────────────────┐
   images ──────▶│  Trainable YOLO11n       │  forward with grad
                 │  (nc=1)                  │  → boxes, scores, feats
                 └─────────────────────────┘
                          │
     ┌────────────────────┼─────────────────────┐
     ▼                    ▼                     ▼
  L_detection     L_kd_detection        L_kd_localization     L_kd_feature
  (Ultralytics    (foreground/per-class  (DFL distribution,    (projected neck
   v8DetLoss)      Bernoulli KL)          confidence-masked)    features, MSE)
                          │
                          ▼
     L_total = L_det + s·B·(λ_det·L_kd_det + λ_loc·L_kd_loc + λ_feat·L_kd_feat)
```

- `s` = epoch KD scale (0 during warm-up, linear ramp to 1).
- `B` = batch size. Ultralytics' detection loss is batch-summed, so multiplying
  the per-anchor-mean KD terms by `B` keeps every term on a comparable scale.
- The teacher consumes the **same augmented batch** the student does. Because
  YOLO11x and YOLO11n share the same anchor grid (strides 8/16/32) at a given
  input size, head outputs are directly index-aligned; neck channels differ and
  are aligned by trainable projectors.

### Module map

| File | Responsibility |
|---|---|
| `src/kd/config.py` | Typed, validated `KDConfig`; strict pre-flight checks |
| `src/kd/adapters.py` | Real Ultralytics teacher/student wrappers + compatibility checks |
| `src/kd/losses.py` | Detection & localization KD (pure PyTorch) |
| `src/kd/feature_alignment.py` | Trainable projectors + feature KD loss |
| `src/kd/data.py` | Dataset/dataloader construction via Ultralytics |
| `src/kd/trainer.py` | Training loop, optimizer, AMP, EMA, checkpoints, resume |
| `src/kd/evaluate.py` | Validation/test metrics, latency, comparison |
| `src/kd/integration_check.py` | Real forward/backward/step verification |
| `src/kd/teacher_cache.py` | Optional precomputed teacher targets |
| `src/kd/convert_visdrone.py` | VisDrone CSV → YOLO label conversion (local runs) |
| `src/kd/cli.py` | `train` / `evaluate` / `compare` / `integration` commands |

---

## 3. The losses, precisely

Notation: `B` batch, `A` anchors, `K = reg_max = 16` DFL bins per edge, `C`
classes (here `C = 1`).

### Detection KD — foreground / classification

YOLO's class head emits, per anchor, `C` **independent** class logits trained
with binary cross-entropy (a multi-label sigmoid head), not a single
categorical distribution. We therefore distil the per-class Bernoulli
probabilities `p_c = σ(z_c / T)` with a temperature-scaled binary KL, summed over
classes and averaged over anchors (for every `C`, including `C = 1`):

```
L_cls = T² · mean_{a,b} Σ_c [ p_t·log(p_t/p_s) + (1−p_t)·log((1−p_t)/(1−p_s)) ]
p_t = σ(z_t / T),  p_s = σ(z_s / T)
```

This is exactly `KL(Bernoulli(p_t) ‖ Bernoulli(p_s))` per class, hence
non-negative in exact arithmetic and zero iff the distributions match (verified
in `test_single_class_identical_is_zero`, `test_multi_class_identical_is_zero`,
`test_multi_class_is_independent_sigmoid_not_softmax`). A categorical softmax KL
would be wrong here: it assumes a mutually-exclusive class distribution that the
head does not model, and for `C = 1` a softmax over one logit is identically 1
and carries no signal.

### Localization KD — DFL box distributions

Per anchor and edge `e ∈ {l,t,r,b}`, the head predicts a `K`-way logit vector
over discrete offsets. We distil the **distribution** (which encodes the
teacher's uncertainty), not the decoded box:

```
L_loc(a) = T² · Σ_e KL( softmax(z_t^e / T) ‖ softmax(z_s^e / T) )
w(a)     = σ(z_t^cls_a) · 1[ σ(z_t^cls_a) ≥ τ ]
L_loc    = Σ_a w(a)·L_loc(a) / ( Σ_a w(a) + ε )
```

- **Confidence-aware masking** (`τ = loc_fg_threshold`, default 0.10): anchors
  the teacher considers background carry only DFL noise; weighting by teacher
  foreground probability avoids injecting that noise. Verified: background
  anchors receive **exactly zero** gradient (`test_masking_zero_gradient_on_background_anchors`).
- If the teacher is confident on **no** anchor (e.g. out-of-domain image), the
  loss is legitimately 0; the integration check reports
  `localization_active_anchors` so this is visible, never silently mistaken for
  "tested".

### Feature KD — projected neck features

For each selected pyramid level (default: all three neck outputs feeding the
head), a trainable projector maps student channels to teacher channels:

```
student_feat → Conv1×1 → GELU → Conv1×1 → BN → (bilinear resize if needed)
L_feat = mean_b [ ‖proj(s_b) − t_b‖² / (‖t_b‖² + ε) ]
```

- Channels differ by construction (verified: teacher 384/768/768 vs student
  64/128/256), so projectors are mandatory, not optional.
- Normalising by the teacher feature norm makes a single `λ_feat` meaningful
  across levels with very different magnitudes.
- Only the three head-feeding neck levels are distilled: deeper backbone stages
  add projector cost and transfer low-level texture the student learns cheaply
  from data.

### Total

```
L_total = L_det + s · B · ( λ_det·L_kd_det + λ_loc·L_kd_loc + λ_feat·L_kd_feat )
```

All `λ` are configurable; setting all three to 0 gives an exact baseline.

---

## 4. Ultralytics APIs and model outputs used

Verified against the installed Ultralytics 8.4.x:

- `ultralytics.nn.tasks.DetectionModel`, `load_checkpoint(path)[0]`.
- `Detect` head attributes: `.nc`, `.reg_max`, `.nl`, `.stride`, `.f`, `.i`.
  YOLO11x and YOLO11n both report `reg_max=16`, `nl=3`, `strides=[8,16,32]`,
  head index `23`, inputs `[16,19,22]`, and **no** `one2one` branch.
- **Training-mode** forward → `dict{boxes:(B,4·reg_max,A), scores:(B,nc,A), feats:list}`.
- **Eval-mode** forward → `(decoded, raw_dict)`.
- `v8DetectionLoss` needs `model.args` (box/cls/dfl/imgsz); supplied via
  `ultralytics.cfg.get_cfg()`. Returns `(loss[3], items)` scaled by batch size.
- Data: `ultralytics.data.build.build_yolo_dataset`, `build_dataloader`,
  `ultralytics.data.utils.check_det_dataset`.
- Evaluation: `ultralytics.models.yolo.detect.DetectionValidator(model=...)`
  returns a plain dict with `metrics/precision(B)`, `metrics/recall(B)`,
  `metrics/mAP50(B)`, `metrics/mAP50-95(B)`, `fitness`.
- EMA: `ultralytics.utils.torch_utils.ModelEMA` (`.ema` module, `.updates`).

Compatibility is asserted at adapter construction (`check_compatibility`); a
future Ultralytics release that changes these attributes fails loudly.

---

## 5. Setup

```bash
# On Kaggle the packages are preinstalled. Locally:
python -m venv .venv
# Windows:  .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install ultralytics torch torchvision pyyaml pillow
```

`yolo11n.pt` is downloaded automatically on first use.

---

## 6. Tests

```bash
# Whole suite (unit + real-model integration/trainer tests; real-model ones skip
# automatically if the teacher checkpoint is absent)
python -m unittest discover -s tests -p "test_*.py"

# Just the KD suite
python -m unittest tests.test_kd_losses tests.test_kd_config \
                  tests.test_kd_adapters tests.test_kd_integration tests.test_kd_trainer

# The real forward/backward integration check via CLI
python -m src.kd.cli integration --config configs/kd/local_smoke.json
```

Real-model tests use `KD_TEACHER_WEIGHTS` (default
`outputs/yolo11x_pdestre_finetune/best.pt`) and `KD_STUDENT_INIT` (default
`yolo11n.pt`).

---

## 7. Running on Kaggle (Tesla T4)

The configs in `configs/kd/` default to the Kaggle paths:

- dataset: `/kaggle/working/pdestre_split/pdestre.yaml`
- teacher: `/kaggle/working/training/yolo11x_pdestre_finetune/weights/best.pt`

### 7.1 Baseline (Experiment A)

```bash
python -m src.kd.cli train --config configs/kd/student_baseline.json
```

### 7.2 KD (Experiment B)

```bash
python -m src.kd.cli train --config configs/kd/student_kd.json
```

### 7.3 Resume after a session interruption

```bash
python -m src.kd.cli train --config configs/kd/student_kd.json \
    --resume /kaggle/working/kd_runs/student_kd/last.pt
```

### 7.4 Ablations

`configs/kd/ablation_{det_only,loc_only,feat_only,det_loc}.json` isolate each
loss. They share the baseline's data and budget, so differences are attributable
to the enabled KD term.

### 7.5 Validation (development — never the test split)

```bash
python -m src.kd.cli evaluate --config configs/kd/student_kd.json \
    --weights /kaggle/working/kd_runs/student_kd/best.pt --split val
```

### 7.6 Final test evaluation (after all decisions are frozen)

```bash
python -m src.kd.cli compare --config configs/kd/student_kd.json \
    --teacher  /kaggle/working/training/yolo11x_pdestre_finetune/weights/best.pt \
    --baseline /kaggle/working/kd_runs/student_baseline/best.pt \
    --kd       /kaggle/working/kd_runs/student_kd/best.pt \
    --split test --output /kaggle/working/kd_runs/final_comparison.json
```

`compare` evaluates all three on one device/condition, reports absolute and
relative metric deltas, parameter-count reduction, and latency. Latency is only
meaningful because all three are benchmarked in the same call on the same device.

### Recommended first T4 configuration

- `batch_size: 16`, `imgsz: 640`, `amp: true`, `workers: 8`.
- `optimizer: auto` (AdamW for short runs, SGD for long).
- KD weights `λ_det=1.0, λ_loc=1.0, λ_feat=0.5`, `warmup_epochs=3`,
  `ramp_epochs=5` — conservative starting points; tune on **val only**.
- If T4 memory is tight, reduce `batch_size` to 8 before reducing `imgsz`.

---

## 8. Data-leakage rule

The test split is referenced **only** by explicit `--split test` evaluation
calls. Nothing in `trainer.py` reads it: validation always uses the YAML's
`val` entry (optionally a capped subset under `max_val_batches`). Do not run
`--split test` until the baseline and KD configurations are final.

---

## 9. Known limitations

- **KD benefit is not yet measured.** No claim that KD improves mAP is made;
  that requires the §7 runs and the §7.6 comparison.
- **Teacher cache is online-only by default.** `teacher_cache.py` exists but is
  only correct with augmentation disabled (documented in that module); the
  trainer currently runs the teacher online every step.
- **Local dataset differs from P-DESTRE.** Local verification used the VisDrone
  Person data already in the repo (converted via `convert_visdrone.py`). The
  P-DESTRE split exists only on Kaggle.

### Checkpoint format (v2)

`last.pt`/`best.pt` store `student` (raw state, for exact resume) and `model`
(the **authoritative** EMA snapshot used for validation, best-checkpoint
selection, evaluation and deployment) plus `ema_updates`. Only one full module
copy is stored, so a checkpoint is ~62 MB (vs ~73 MB before). With the shipped
`save_period: 10` over 100 epochs this is ~746 MB total (10 periodic + last +
best), not ~7.3 GB. Legacy v1 checkpoints (`student_model` + `ema`) are still
loadable by `evaluate.py`.

### First Kaggle smoke run is FP32

Per the deployment decision, the first Kaggle smoke test runs with `amp: false`;
AMP is enabled for real training only after its numerical safety is verified on
CUDA. The fp16 all-background path in `localization_kd_loss` is covered by
regression tests, but CUDA AMP behaviour itself remains unverified here.
- **CUDA-specific paths (AMP, CUDA sync in latency) are untested here** (no GPU
  on the development machine); they follow documented PyTorch/Ultralytics APIs.
