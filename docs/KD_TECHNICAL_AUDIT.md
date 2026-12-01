# KD Pipeline — Comprehensive Technical Audit (v2)

**Audit date:** 2026-11-28 (v1); remediation applied 2026-11-28 (v2)
**Scope:** `src/kd/` (YOLO11x → YOLO11n distillation), `configs/kd/`, `tests/test_kd_*`, `docs/KD_PIPELINE.md`
**Auditor stance (v1):** read-only. No source, config, weight, or documentation file was modified during the v1 audit.

**v2 change note:** v2 applies the fixes approved after the v1 review. Sections 4–9 below are updated to reflect the new behaviour; a consolidated change summary is in **§11 — Remediation changelog (v1 → v2)**. Claims about GPU/AMP behaviour remain explicitly unverified (no GPU was available).

---

## 0. Environment actually used (evidence)

| Item | Value | How verified |
|---|---|---|
| Python | 3.13.17 (`.venv`) | `./.venv/Scripts/python.exe -c "import sys; print(sys.version)"` |
| torch | **2.15.0+cpu** | `torch.__version__`, `torch.cuda.is_available() == False` |
| ultralytics | **8.4.211** | `ultralytics.__version__` |
| numpy | 2.5.4 | `pip list` |
| GPU | **none** (CPU only) | `torch.cuda.is_available()` |
| Teacher checkpoint | `outputs/yolo11x_pdestre_finetune/best.pt` (109.1 MB, `nc=1`, 56.87 M params, mAP50-95 = 0.4986) | loaded via `load_checkpoint` |
| Student init | `yolo11n.pt` (2.60 M params) | `StudentAdapter.from_init` |
| Local dataset | `data/processed/visdrone_person` — 6471 imgs, 6471 labels, **788 empty labels**, max **888** objects/img | direct count |

**What this environment cannot verify (stated plainly):** anything CUDA-specific (AMP autocast numerics, GradScaler behaviour, real T4 memory), PyTorch 2.11.0+cu130, Ultralytics **8.4.212** (only 8.4.211 is installed), the Kaggle filesystem, and any accuracy claim. Those are marked **[UNVERIFIED — requires Kaggle]** below.

---

## PART 1 — Architecture and execution flow

### 1.1 End-to-end flow (dataset → student checkpoint)

```
load_config(configs/kd/*.json)                     src/kd/config.py:610
  └─ _dict_to_config → path resolution → KDConfig.validate(check_files=True)   config.py:367
KDTrainer.__init__                                  src/kd/trainer.py:110
  ├─ set_seed(cfg.training.seed)                    trainer.py:119, 55
  ├─ StudentAdapter.from_init(init, nc, imgsz)      trainer.py:130 → adapters.py:235
  │     └─ YOLO(init).model → copy yaml → nc override → DetectionModel(cfg,nc)
  │        → student.load(pretrained)  (backbone/neck transferred, cls head re-init)
  ├─ if distillation.enabled: TeacherAdapter.from_checkpoint()  trainer.py:137 → adapters.py:167
  │     └─ load_checkpoint(weights)[0] → .eval() + requires_grad_(False)  adapters.py:177
  │     └─ describe_models() asserts nc_match, strides_match  trainer.py:142-153
  ├─ if lambda_feat>0: _build_feature_distiller()   trainer.py:162, 209
  │     └─ one dummy forward each to read live channel counts → FeatureDistiller
  ├─ self.student.model.args = get_cfg() (box/cls/dfl/imgsz)  trainer.py:165-166, 198
  ├─ build_datasets / build_dataloader (Ultralytics) trainer.py:168, 231
  ├─ optimizer / LambdaLR scheduler / GradScaler / ModelEMA  trainer.py:173-176
  └─ resume(resume_from) if given                    trainer.py:181
KDTrainer.fit()                                      trainer.py:595
  └─ for epoch: train_epoch() → validate() → save_checkpoint() → history.json
train_epoch()                                        trainer.py:388
  ├─ images = batch["img"].to(dev); if uint8: /255.0  trainer.py:316-321
  ├─ teacher_forward(teacher, images)   [inference_mode]  trainer.py:329 → adapters.py:323
  ├─ student_forward_train(student, images)             trainer.py:332 → adapters.py:343
  ├─ student.detection_loss(preds, batch)  (v8DetectionLoss)  trainer.py:335
  ├─ KD terms (det / loc / feat)                        trainer.py:346-361
  ├─ total = det_total + scale * batch_size * (Σ λ·L)   trainer.py:363-378
  ├─ scaler.scale(total).backward(); unscale; clip; step; update; sched.step; ema.update
  └─ teacher.verify_frozen()                            trainer.py:441
validate() → DetectionValidator(model=ema.ema)          trainer.py:448-473
save_checkpoint() → last.pt / best.pt / epoch_NNNN.pt   trainer.py:521-561
```

### 1.2 Teacher / student initialisation

- **Teacher** (`adapters.py:143-207`): `load_checkpoint(path)[0]` → `model.to(device)` → `check_compatibility` (reads `Detect.nc/reg_max/nl/stride/f/i`) → `_freeze()` (`model.eval()` + `requires_grad_(False)` on every parameter). Verified live: `nc=1, reg_max=16, nl=3, strides=(8,16,32), feat_indices=(16,19,22), head_index=23, has_one2one=False`.
- **Student** (`adapters.py:210-301`): a `.pt` init is loaded, its architecture YAML copied, `nc` overridden, a fresh `DetectionModel` built at `nc`, and `student.load(pretrained)` transfers backbone/neck while re-initialising the classification branch (verified: `dfl.conv.weight` is the only frozen param, matching Ultralytics' fixed DFL prior).

### 1.3 Teacher freezing and inference mode

- Teacher parameters: `requires_grad_(False)` and `model.eval()` (`adapters.py:177-181`).
- **Teacher forward runs under `torch.inference_mode()`** (`adapters.py:331`), which is stronger than `no_grad()`. Verified: teacher outputs are inference tensors (`torch.is_inference(...) == True`), and `teacher.verify_frozen()` passes after backward + optimizer step (`tests/test_kd_trainer.py::test_optimizer_updates_student_not_teacher`, `tests/test_kd_integration.py`).
- **Caveat (documentation vs code):** the comment at `adapters.py:338-340` says the tensors are "Clone[d] into normal (non-inference) tensors", but the code is `return {k: v for k, v in raw.items()}` — it builds a **new dict of the same inference tensors**, not clones. I verified this does **not** break training: `localization_kd_loss` and `detection_kd_loss` both call `.detach()` on teacher tensors, and `feature_kd_loss` calls `teacher_feat.detach()` (`feature_alignment.py:100`). A no-detach subtraction also worked in a probe, so no runtime failure. It is a stale comment, not a bug.

### 1.4 Student gradient flow

Gradients flow only through `student_forward_train` (`adapters.py:343-352`, `model.train()` then `model(images)`); the student and the feature projectors are the only parameters handed to the optimizer (`trainer.py:246-251`). Verified live: one SGD step changes a student parameter and leaves the teacher byte-identical.

### 1.5 Feature extraction and alignment

- Feature maps are the neck outputs consumed by the head: `raw["feats"]` (`adapters.py:370-372`), one tensor per pyramid level.
- Teacher and student **channels differ by construction** — verified live: teacher `[384, 768, 768]`, student `[64, 128, 256]` — while spatial sizes match `[(40,40),(20,20),(10,10)]` at 320 px (strides 8/16/32).
- `FeatureProjector` (`feature_alignment.py:49-74`) maps student→teacher channels with `Conv1×1 → GELU → Conv1×1 → BN`, then bilinear-resizes only if spatial sizes differ. So alignment is real and required, not optional.

### 1.6 YOLO11 head-output handling and Ultralytics compatibility

- Training-mode `DetectionModel.forward` returns a **dict** `{"boxes": (B, 4·reg_max, A), "scores": (B, nc, A), "feats": list}`; eval-mode returns `(decoded, dict)`. Both adapters normalise this with `out[1] if isinstance(out, tuple) else out` (`adapters.py:333, 347`). Verified live for both modes.
- `v8DetectionLoss` requires `model.args`; `_ensure_loss_args` (`adapters.py:304-320`) and `_make_loss_args` (`trainer.py:198-207`) supply a `get_cfg()` namespace with `box/cls/dfl/imgsz`. Verified: `student.detection_loss` runs and returns `(loss[3], items)`.
- `check_compatibility` fails loudly at construction if the `Detect` contract changes, so a future Ultralytics break is caught early, not mid-training.

### 1.7 Mermaid architecture diagram

```mermaid
flowchart TD
    CFG["configs/kd/*.json<br/>KDConfig.validate"] --> TR["KDTrainer"]
    TR --> STU["StudentAdapter.from_init<br/>YOLO11n @ nc=1 (trainable)"]
    TR --> TEA["TeacherAdapter.from_checkpoint<br/>YOLO11x (eval, requires_grad=False)"]
    TR --> DATA["Ultralytics build_yolo_dataset<br/>build_dataloader (same aug for both)"]
    TR --> FD["FeatureDistiller<br/>Conv1x1-GELU-Conv1x1-BN per level"]

    DATA -->|augmented batch| IMG["images (uint8 -> /255)"]
    IMG --> TEA
    IMG --> STU

    TEA -->|inference_mode| TOUT["teacher: boxes(B,64,A)<br/>scores(B,1,A), feats"]
    STU -->|grad| SOUT["student: boxes(B,64,A)<br/>scores(B,1,A), feats"]

    SOUT --> DET["L_detection (v8DetectionLoss)"]
    SOUT --> KDET["L_kd_det: Bernoulli KL<br/>(single-class)"]
    TOUT --> KDET
    SOUT --> KLOC["L_kd_loc: confidence-masked<br/>DFL-distribution KL"]
    TOUT --> KLOC
    SOUT --> FEAT["L_feat: projected normalised MSE"]
    TOUT --> FEAT
    FD --> FEAT

    DET --> TOT["L = L_det + s·B·(λ_det·L_kd_det + λ_loc·L_kd_loc + λ_feat·L_feat)"]
    KDET --> TOT
    KLOC --> TOT
    FEAT --> TOT

    TOT -->|backward| OPT["SGD/AdamW (student + projectors)"]
    OPT --> EMA["ModelEMA(student)"]
    EMA --> VAL["DetectionValidator on val"]
    VAL --> CKPT["last.pt / best.pt"]
```

---

## PART 2 — Loss functions: mathematical and numerical audit

Notation: `B` batch, `A` anchors (all levels concatenated in `Detect` order), `K = reg_max = 16`, `C` classes (`C = 1` here).

### 2.1 Detection KD — `detection_kd_loss` (`losses.py:90-144`)

| Aspect | Finding |
|---|---|
| Inputs | `student_scores (B,C,A)` grad-carrying; `teacher_scores (B,C,A)` detached inside |
| Multi-class `C>1` | `L = T² · mean_{b,a} Σ_c p_t·(log p_t − log p_s)`, `p=softmax(z/T)` (`losses.py:126-131`) |
| Single-class `C==1` | `L = T² · mean_{b,a} [ p_t·log(p_t/p_s) + (1−p_t)·log((1−p_t)/(1−p_s)) ]`, `p=σ(z/T)` (`losses.py:132-141`) |
| Reduction | `mean` over `(B,A)` or `sum` over `(B,A)`; `T²` factor applied in both |
| Numerical stability | Uses `log_softmax` / `logsigmoid`; verified finite at `±1e4` logits (`test_extreme_logits_finite`) |
| Gradient flow | Into `student_scores` only; teacher `.detach()`; verified non-zero grad |
| Edge cases | `numel()==0` → returns `student.sum()*0` (keeps graph); shape/temperature/reduction validated |
| Non-negativity | Exactly KL in exact arithmetic; verified ≥ 0 and exactly 0 at identical inputs |

**Design note (MEDIUM):** for a single-class YOLO head the "scores" are logits trained by **BCE against TAL IoU-scaled soft targets**, so `σ(z)` is a soft objectness score, not a calibrated probability. Distilling it as a Bernoulli probability is a defensible but non-standard choice; the docstring calls it "foreground probability", which overstates the calibration. Not a bug for nc=1, but the report of a "probability" is loose.

**Multi-class formulation is also not YOLO-correct (see 2.4):** YOLO multi-class heads are independent sigmoids, not a softmax categorical. The categorical-KL branch is dormant for nc=1.

### 2.2 Localization KD — `localization_kd_loss` (`losses.py:160-226`)

| Aspect | Finding |
|---|---|
| Inputs | `student_boxes (B,4K,A)`, `teacher_boxes (B,4K,A)`, `teacher_scores (B,C,A)` |
| Per-anchor | Reshape to `(B,4,K,A)`, `KL` over the `K` bins per edge, summed over 4 edges → `kl_per_anchor (B,A)` (`losses.py:209-216`) |
| Weighting | `w = fg · 1[fg ≥ τ]`, `L = T² · Σ_a w·kl / (Σ_a w + ε)` (`losses.py:218-226`) |
| Reduction | `weighted_mean` (scale-free) or `sum` |
| Numerical stability | `log_softmax`; finite at `±1e4`; verified |
| Masking | Verified: background anchors get **exactly zero** gradient; a single confident anchor localises all gradient to that anchor (`test_masking_zero_gradient_on_background_anchors`, and my probe: 1 anchor w/ grad in sample 0, 0 in sample 1) |
| All-background edge case | Returns `(student_boxes.sum())*0.0` to keep the graph — **see the AMP hazard in 2.6** |
| Teacher foreground metric | `integration_check.py:105-110` reports `localization_active_anchors`, so a zero contribution is visible, not silent |

**Correctness:** the DFL-distribution KL is the right object to distil (it transfers the teacher's bin uncertainty, which the decoded box cannot). Weighting by teacher foreground probability is standard. The `T²` scaling is applied even though the default `loc_temperature = 1.0` makes it a no-op; harmless.

### 2.3 Feature KD — `feature_kd_loss` + `FeatureDistiller` (`feature_alignment.py:77-176`)

| Aspect | Finding |
|---|---|
| Loss | `L = mean_b [ ‖proj(s_b) − t_b‖² / (‖t_b‖² + ε) ]` (normalised MSE) |
| Shapes | `(B,C,H,W)` each; mismatch raises |
| Alignment | Projector maps student channels → teacher channels, resizes spatially if needed |
| Gradient | Into projected student features and projector params; teacher `.detach()`; verified all projector params get grad |
| Reduction | Mean over `(B,C,H,W)` then mean over batch |
| Edge case | `test_spatial_mismatch_resampled`, `test_identical_projected_features_minimised` pass |

**Design note:** normalising by the teacher's per-sample squared norm makes a single `λ_feat` meaningful across levels. However, because teacher and student features are *not* normalised to unit scale before the MSE, a large teacher-norm feature still dominates; the normalisation only rescales, it does not standardise. Acceptable, but worth knowing when tuning.

### 2.4 Confidence-aware masking — `_foreground_weights` (`losses.py:147-162`) — **FIXED in v2**

```python
fg = torch.sigmoid(teacher_scores.detach()).amax(dim=1)  # (B, A)
mask = (fg >= threshold).to(fg.dtype)
return fg * mask
```

**v1 finding (now fixed):** the multi-class branch used `softmax(dim=1).amax(dim=1)`. YOLO's multi-class head is **per-class sigmoid (BCE)**, not softmax; a softmax over the class axis always sums to 1, so every anchor — including pure background — was marked foreground and confidence masking was silently disabled.

**v2 fix:** the correct independent-sigmoid formulation `max_c sigmoid(z_c)` is now used for all class counts (it specialises to `sigmoid(z_0)` for `C=1`). Verified numerically:

```
multi-class, all class logits = -8 (background):  weight max 0.0,  fraction foreground 0.0
multi-class, one confident class:                 weight max 0.993, fraction foreground 1.0
single-class, background:                          weight max 0.0
```

Regression tests: `test_multi_class_background_is_masked`, `test_multi_class_one_confident_class_is_kept`, `test_single_class_background_is_masked`, `test_single_class_foreground_is_kept`.

### 2.5 Background-anchor handling and single-class behaviour

- Single-class foreground weighting is correct (`sigmoid` of the one logit).
- Background anchors are excluded from localization KD by the threshold mask (verified zero gradient).
- Detection KD (single-class) does **not** mask background; it distils the teacher's objectness on every anchor. That is intentional (it is the objectness term) but means background anchors still pull the student's score toward the teacher's background score — fine, that is the signal.

### 2.6 AMP / fp16 NaN hazard in the all-background fallback (`losses.py:222-228`) — **FIXED in v2**

**v1 finding:** `return (student_boxes.sum()) * 0.0` under AMP summed fp16 tensors; for `B=32, A=8400, value=40` the raw sum is `inf` and `inf * 0.0 = nan`, aborting the run via the trainer's non-finite guard.

**v2 fix:** the zero is computed in fp32 — `student_boxes.float().sum() * 0.0` — so it cannot overflow, while still being connected to the student graph. Verified:

```
fp16 fallback: 0.0   finite: True   requires_grad: True
fp16 grad finite: True
```

Regression tests: `test_fp16_all_background_finite_loss_and_grad`, `test_fp16_all_background_grad_connected_to_student`. **[UNVERIFIED on CUDA]:** autocast placement of this `sum` was not testable without a GPU; the fp32 cast makes the arithmetic independent of that, but AMP end-to-end behaviour must still be confirmed on a T4 before relying on it.

### 2.7 Total-loss scaling — is it "correct"?

`trainer.py:363-367`:
```python
kd_total = (λ_det·L_det + λ_loc·L_loc + λ_feat·L_feat) * batch_size
total    = det_total + scale * kd_total
```
`L_det`/`L_loc` are means over `(B,A)`; `L_feat` is a mean over batch. `det_total` is `v8DetectionLoss` output, which is **already multiplied by batch size** internally (`utils/loss.py`, `loss = loss * batch_size`).

Derivation: `kd_total = B · mean_{b,a}(kl) = B · Σ_{b,a}kl /(B·A) = Σ_{b,a}kl / A`. So the KD term is a *sum over the batch of per-anchor means* — both `det` and `kd` carry one factor of `B`, which is the docstring's claim and is true in that narrow sense. But the two normalisations are **not identical**: detection is normalised by `target_scores_sum` (foreground-weighted), KD by the anchor count `A`. Therefore `λ = 1` does **not** mean "equal contribution"; the λ values are purely empirical knobs.

**Measured consequence (probe):** at the shipped `student_kd.json` weights (`λ_det=λ_loc=1.0, λ_feat=0.5`), the KD gradient norm is only **~0.19×** the detection gradient norm (`grad det.sum ≈ 2664.7` vs `grad B·(kd_det+kd_loc) ≈ 501.8`). So the default KD weights are *weak*, not overwhelming — the opposite of the usual fear. This is not a bug, but it means the shipped defaults may under-distil and should be treated as a starting point, not a tuned recipe. **[UNVERIFIED — requires Kaggle]** what the effective contribution is over a full run.

---

## PART 3 — Dataset and teacher compatibility

### 3.1 Does the loader handle the P-DESTRE YAML and split files?

The P-DESTRE YAML (`outputs/yolo11x_pdestre_finetune/pdestre.yaml`) declares:
```yaml
path: /kaggle/working/pdestre_yolo
train: /kaggle/working/pdestre_split/train.txt
val:   /kaggle/working/pdestre_split/val.txt
test:  /kaggle/working/pdestre_split/test.txt
names: {0: Person}
```
- `DatasetConfig.validate_files` (`config.py:110-145`) checks the YAML exists, has `train/val/names`, class-count matches, and that each split path exists. It does **not** require `test` (fine — test is only used by explicit evaluation).
- `_resolve_splits` (`data.py:76-99`) resolves relative entries against `path`, and handles `.txt` list files or image dirs. It reads `test` only to populate `Splits.test_path`, which nothing in training uses.
- Split sizes match the brief: **train 5045 / val 1094 / test 1091** (verified by `wc -l`).

**[UNVERIFIED — requires Kaggle]** the actual `/kaggle/working/...` files exist and the `.txt` lists point at real images; only the local VisDrone dataset was exercised end-to-end here.

### 3.2 Empty labels, many objects, and class ids

- **Empty labels:** handled. The local VisDrone set has **788 empty label files**; Ultralytics treats 0-box images as backgrounds and the pipeline trains on them without error (verified by building the real dataset and running a batch through the loss).
- **Many objects:** one local image has **888** boxes. Ultralytics' validator auto-raises `max_det` from 300 to the observed maximum and warns (verified live: `Setting max_det=888`). This is good — but note that a stock `yolo val` without this code would silently cap recall. The KD `validate()` path inherits the auto-raise.
- **Class ids:** all local labels are class `0` (verified across 2000 files, 46 254 lines, zero non-person). The config enforces `num_classes == len(yaml names) == 1`.

### 3.3 Teacher/student preprocessing identity

- **Both models receive the same augmented tensor.** In `compute_losses` the single `images` tensor (after `/255`) is passed to `teacher_forward` and `student_forward_train` (`trainer.py:316-332`). Verified live.
- **Normalisation:** the dataset yields **uint8** CHW in `[0,255]` (verified: `dtype=torch.uint8, min=0, max=255`). Ultralytics' own trainer divides by 255 in `DetectionTrainer.preprocess` (`models/yolo/detect/train.py:117`), and the KD trainer reproduces it (`trainer.py:320-321`). So the student sees the same input distribution as a stock run. The teacher is fed the same `/255` tensor. **Consistent.**
- **Letterbox / resize / augmentation:** the KD pipeline drives Ultralytics' own `build_yolo_dataset`/`build_dataloader` (`data.py:102-168`) with `get_cfg()` defaults, so mosaic/HSV/flip/letterbox are byte-identical to a stock Ultralytics run. It does **not** re-implement augmentation. This is the right design for a fair comparison.

### 3.4 Caching

- `ns.cache = False` (`data.py:65`) — no image caching. Ultralytics still writes a `labels.cache` (label metadata only, deterministic). Verified: a `.cache` file is created and reused. **Deterministic and safe.**
- `teacher_cache.py` exists but is **not used by the trainer** (`trainer.py:179` instantiates it; nothing calls `.get`/`.put`). So teacher targets are recomputed every step. The module's own docstring correctly warns that caching is only valid with augmentation disabled.

### 3.5 Can the test split leak into training or tuning?

- `grep` of the whole training path: `trainer.py` never references `test`; `validate()` always uses the YAML's `val` entry (`trainer.py:475-516`). Verified by reading `_val_data_arg`.
- `evaluate_checkpoint(..., split=...)` (`evaluate.py:131`) only touches `test` when the caller passes `split="test"`; `cli compare` defaults to `val` (`cli.py:149`). So the test split is procedurally protected.
- **But:** the config field `dataset.test_split` (`config.py:98`) is **never read** anywhere (`grep` confirms), so it is decorative. Not a leak, but misleading.
- **Leakage at the video level is clean:** I verified the P-DESTRE video split is disjoint — train 53 / val 11 / test 11 videos, with **zero** video-id overlap between any two splits. This is important for P-DESTRE (frames from the same video are highly correlated); the split is correct.
- **Local-only footgun:** `data/processed/visdrone_person/dataset.yaml` sets `train: images` and `val: images` — **the same directory**. `configs/kd/local_smoke.json` therefore validates on training images. This is documented as a smoke config, but any "val" metric from a local run is a *training* metric and must not be read as generalisation.

---

## PART 4 — Training reliability

| Area | Implementation | Assessment |
|---|---|---|
| Optimizer | `SGD(nesterov)` / `Adam` / `AdamW`, **single param group**, weight decay on **all** params (`trainer.py:253-271`) | Works, but deviates from Ultralytics (see below) |
| LR scheduler | `LambdaLR`: linear warm-up then linear/cosine decay to `lr0·lrf` (`trainer.py:273-291`) | Reasonable |
| Warm-up | `warmup_epochs` ramp on all params | No bias-specific warm-up, no momentum warm-up (Ultralytics has both) |
| AMP | `GradScaler("cuda")` + `autocast("cuda")`, disabled on CPU (`trainer.py:175, 405`) | **[UNVERIFIED — requires CUDA]** |
| Grad scaling | `scaler.scale(loss).backward()`; `unscale_` before clip; `scaler.step/update` (`trainer.py:413-420`) | Correct pattern |
| Grad clipping | `clip_grad_norm_(trainable_params, grad_clip_norm)` (`trainer.py:414-418`) | Correct |
| EMA | `ModelEMA(student.model)` updated every step (`trainer.py:293-300, 422-423`) | Correct — but see checkpoint bug |
| Checkpoint save | full payload incl. optimizer/scheduler/scaler/EMA/projectors/RNG/config (`trainer.py:521-561`) | Complete, but see 4.2 |
| Resume | restores all of the above; `start_epoch`, `global_step`, scheduler step (`trainer.py:563-590`) | Verified working |
| Seeds | Python/NumPy/Torch/CUDA (`trainer.py:55-61`) | Bit-exact reproducibility **not** guaranteed with `workers>0` (worker RNG is derived, not forced; no `use_deterministic_algorithms`) |
| GPU memory | teacher loaded only when KD enabled (`trainer.py:137-158`) | Good — baseline does not pay the YOLO11x cost |
| Interrupted recovery | `last.pt` written every epoch; resume by `--resume` | Works |

### 4.1 **Optimizer deviates from the stock Ultralytics recipe (MEDIUM-HIGH)**

Ultralytics' `build_optimizer` (`engine/trainer.py:1199-1292`):
- splits into **3 param groups** (weights w/ decay, BN/biases w/o decay, biases w/o decay);
- `auto` picks `AdamW` with `lr_fit = 0.002·5/(4+nc)` for short runs (~0.0007 for nc=1) and `MuSGD` for long runs, **ignoring** `lr0`;
- accumulates gradients to **`nbs = 64`** and scales weight decay by `batch·accum/nbs`;
- does bias LR warm-up and momentum warm-up.

The KD trainer (`trainer.py:253-291`):
- **single param group**, weight decay on bias/BN too;
- `auto` = `AdamW` if `epochs < 50` else `SGD`, always with **`lr0`** (default **0.01**);
- **no `nbs` accumulation**, no weight-decay rescaling, no bias/momentum warm-up.

Consequences:
- For a short (<50 epoch) run, **AdamW at lr=0.01** is ~10–14× the Ultralytics auto lr and is a real instability risk. For the 100-epoch shipped configs `auto → SGD@0.01`, which matches Ultralytics SGD defaults, so the shipped 100-epoch configs are OK; only short runs are exposed.
- Because A (baseline) and B (KD) both go through `KDTrainer`, the **A-vs-B comparison is internally fair**. But the baseline is *not* a vanilla Ultralytics YOLO11n run, so "KD beats baseline" is a fair claim while "KD beats stock YOLO11n" is not established by this harness.

### 4.2 EMA is the authoritative model — **FIXED in v2**

**v1 finding:** validation and best-checkpoint selection used the EMA, but `save_checkpoint` stored **raw** weights; `evaluate_checkpoint` then loaded the raw model. Selection and reporting referred to different models.

**v2 fix (`trainer.py:521-561`):** the checkpoint now stores

- `student` — raw state dict (exact resume);
- `model` — the **authoritative** EMA (or raw student when EMA is off) as a CPU/eval module snapshot;
- `ema_updates` — the EMA counter, so resume restores the decay schedule without a second full copy.

`validate()` (`trainer.py:448`) and best-checkpoint selection both use `self.ema.ema`, the same object snapshot into `model`; `evaluate_checkpoint` (`evaluate.py:44-76`) loads `model` directly. Verified end-to-end: `model == EMA`, `eval == EMA`, `model != raw`, and resume restores both EMA weights and `ema_updates`. Regression tests: `test_saved_model_is_the_ema_snapshot`, `test_evaluate_loads_the_saved_ema`, `test_resume_restores_state`.

Note on `best.pt` vs `last.pt`: they are written at the same save point each epoch, so `best.pt` holds the EMA as of the epoch that won — the correct semantics.

### 4.2b Optimizer still deviates from stock Ultralytics (MEDIUM — unchanged)

The KD optimizer remains single-param-group with weight decay on all params, `auto→AdamW@lr0` for short runs, and no `nbs`/bias/momentum warm-up (`trainer.py:253-291`). This was **not** changed in v2 (it was not in the approved fix list and changes training dynamics). Both arms of the primary comparison go through the same optimizer, so A-vs-B remains fair; the baseline is still not a vanilla Ultralytics run.

### 4.3 Silent failure modes — **partially fixed in v2**

1. **Disk exhaustion — FIXED.** `save_period` is now **10** in both primary configs (and the `TrainingConfig` default). Each checkpoint shrank from **72.8 MB to 62.2 MB** because only one full module copy is stored (the EMA), with the EMA state recovered from it on resume. Disk: 10 periodic + `last` + `best` = 12 × 62.2 MB ≈ **746 MB** (was ~7.3 GB).
2. **`patience` — FIXED.** The misleading unused `patience` setting was **removed** from `TrainingConfig` and the shipped configs; early stopping is documented as unsupported (use external orchestration or a fixed epoch budget). Regression test: `test_removed_fields_are_gone`.
3. **Dead config fields — FIXED.** `det_cls_weight`, `feat_temperature`, `evaluation.save_json`, `teacher.half`, and `dataset.test_split` were removed from the schema, loader, serialiser and all shipped configs. Regression test: `test_no_dead_config_keys_in_shipped_configs`.
4. **Silent device fallback in latency — FIXED.** `benchmark_latency` now returns `requested_device`, `measured_device` and `device_fallback`, and logs a warning on fallback, so a CPU number cannot be mistaken for GPU latency. Regression tests: `test_cpu_fallback_is_reported`, `test_no_fallback_when_cpu_requested`.
5. **fp16 / dtype load bug — FIXED (found while writing v2 tests).** A plain `yolo11n.pt` loads as **fp16**; `benchmark_latency` and `evaluate_checkpoint` fed an fp32 input and crashed. Both now call `.float()` on the model (matching Ultralytics' validator).
6. **Teacher correctness checked only on `nc`/`strides`** — unchanged; low risk (same P-DESTRE Person teacher).

### 4.4 Logging / progress

`log_interval` prints loss/det/kd/lr/time (`trainer.py:430-437`); per-epoch `history.json` and `summary.json` are written. Adequate. No TensorBoard/W&B, no per-class metrics during training (only aggregate), no explicit GPU-memory logging.

---

## PART 5 — Evaluation and fair comparison

### 5.1 What is actually measured

`evaluate_checkpoint` (`evaluate.py:131-155`) runs Ultralytics `DetectionValidator` and returns every numeric field, including `metrics/precision(B)`, `metrics/recall(B)`, `metrics/mAP50(B)`, `metrics/mAP50-95(B)`, plus `num_params`, `model_size_mb`. Verified live (on a KD checkpoint it returned these keys; on the teacher it returned 56.87 M params / 217 MB).

### 5.2 Is the A-vs-B comparison fair?

- **Same splits:** both configs point at the same `pdestre.yaml`; `build_datasets` is identical. ✔
- **Same preprocessing/budget:** identical `build_cfg_namespace`, batch, imgsz, epochs, seed, optimizer, scheduler. The **only** differences are the three λ weights and (consequently) whether the teacher is loaded. ✔
- **Same evaluation implementation:** both are scored by the same `evaluate_checkpoint`. ✔
- **Metrics present:** P, R, mAP50, mAP50-95. ✔
- **Inference speed:** `benchmark_latency` (`evaluate.py:165-215`) measures raw forward on one device/size/batch, same function for all three. Comparable *relative* numbers. **Not** end-to-end (no NMS/post-process) and not a Pi deployment latency.
- **Model size / params:** reported (`evaluate.py:158-162`). ✔
- **Test data not used in training:** verified (§3.5). ✔

### 5.3 Methodological bias / caveats

1. ~~**EMA vs raw mismatch (§4.2)**~~ — **FIXED**: selection, save and evaluation now all use the EMA; test metrics match the model that won.
2. **Non-stock baseline (§4.1)** — A is "KD-harness YOLO11n", not vanilla Ultralytics. Fair for A-vs-B, not for "vs published YOLO11n".
3. **Latency is forward-only** — omits NMS, which is a real and model-independent cost but not included; and on CPU it is not a T4 number.
4. **`fitness` = Ultralytics default (0.1·mAP50 + 0.9·mAP50-95)** — sensible, but only mAP50-95-dominant; a model that improves mAP50 but not mAP50-95 may not be selected.
5. **No confidence-interval / seed-variance analysis** — a single seed per arm; differences smaller than seed noise cannot be distinguished. **[UNVERIFIED — requires multiple Kaggle runs]**
6. **No per-class / scale-stratified reporting in the KD harness** — the repo has `src/evaluation/localization_metrics.py` and `tide_diagnostic.py` (scale buckets, TIDE), but the KD `compare` path does not use them, so the edge-relevant small-object breakdown is absent from the KD report.

---

## PART 6 — Test coverage (executed)

**Exact command:**
```
python -m unittest discover -s tests -p "test_*.py"
```
**Result (v2, after remediation):** `Ran 134 tests ... OK` — **134 passed, 0 failed, 0 skipped, 0 errors.** (v1 baseline was 111.) Runtime ~29 s warm.

| Test module | Nature | Real Ultralytics? |
|---|---|---|
| `test_kd_losses.py` | **synthetic tensors** (incl. fp16 and multi-class) | No |
| `test_kd_config.py` | temp files + shipped-config invariants | No |
| `test_kd_adapters.py` | real YOLO11x + YOLO11n, CPU | **Yes** |
| `test_kd_integration.py` | real forward/backward/step, CPU | **Yes** |
| `test_kd_trainer.py` | real models, tiny dataset, checkpoint/EMA/resume | **Yes** |
| `test_kd_evaluate.py` | real YOLO11n; checkpoint-format + latency-device | **Yes** |
| `test_kd_components.py` | NumPy mock detector + legacy LD + real dataset for smoke subset | Partly (dataset only) |
| `test_dataset_loader.py`, `test_evaluation_pipeline.py`, `test_process_visdrone_person.py` | legacy pipeline | No |

### Regression tests added in v2 (all passing)
- **EMA authority:** `test_saved_model_is_the_ema_snapshot`, `test_evaluate_loads_the_saved_ema`, `test_resume_restores_state` (EMA weights + `ema_updates`).
- **fp16 safety:** `test_fp16_all_background_finite_loss_and_grad`, `test_fp16_all_background_grad_connected_to_student`.
- **Masking:** `test_single_class_background_is_masked`, `test_single_class_foreground_is_kept`, `test_multi_class_background_is_masked`, `test_multi_class_one_confident_class_is_kept`.
- **Config/API:** `test_primary_configs_identical_except_kd`, `test_primary_configs_use_save_period_10`, `test_no_dead_config_keys_in_shipped_configs`, `test_package_exports_are_importable`, `test_removed_fields_are_gone`.
- **Evaluation:** `test_current_format_loads_model_key`, `test_legacy_v1_format_loads_student_model`, `test_cpu_fallback_is_reported`, `test_no_fallback_when_cpu_requested`.

### Critical functionality **still** lacking tests
- **CUDA AMP / GradScaler numerics** — untestable here (no GPU).
- **`compare` and the CLI end-to-end** — exercised indirectly; no dedicated test.
- **`teacher_cache.py`** — unused by the trainer and untested.
- **Resume across device change** — untested (same-device resume is covered).
- **`_val_data_arg` subset correctness** — untested.
- **GPU/CUDA code paths** — untestable here.

---

## PART 7 — Kaggle deployment readiness

### 7.1 Version compatibility 8.4.211 → 8.4.212

**I cannot claim 8.4.212 compatibility — it is not installed and I did not test it.** What I *can* say precisely is which internal APIs the code binds to, so the delta can be checked against the 8.4.212 changelog:

- `ultralytics.nn.tasks.load_checkpoint`, `DetectionModel`
- `Detect` attributes `nc, reg_max, nl, stride, f, i`, and the presence/absence of `one2one_cv2`
- training-mode forward returning `{"boxes","scores","feats"}`; eval-mode returning `(y, dict)`
- `ultralytics.cfg.get_cfg`
- `ultralytics.data.build.build_yolo_dataset`, `build_dataloader`; `data.utils.check_det_dataset`
- `ultralytics.utils.torch_utils.ModelEMA`
- `ultralytics.models.yolo.detect.DetectionValidator` + result keys `metrics/*` and `fitness`

The adapters assert the head contract at construction, so a breaking change fails fast rather than mis-training. **Recommendation:** pin `ultralytics==8.4.211` (the verified version) on Kaggle, or re-run the suite after upgrading.

### 7.2 Resource estimates (explicitly estimates, not measurements)

- **GPU memory (T4 15 GB):** YOLO11x teacher (~114 M params, fp32 ≈ 456 MB weights) under `inference_mode` (no activation graph) + YOLO11n student training at bs16/640 with AMP. **Estimate ~5–8 GB** peak; should fit, but **[UNVERIFIED — requires GPU]**. If tight, drop batch to 8 before imgsz.
- **Training time:** the teacher forward every step roughly adds the YOLO11x forward cost on top of the YOLO11n train step. **No reliable per-epoch estimate is possible here** — the local CPU run cannot be extrapolated. **[UNVERIFIED — requires Kaggle]**
- **Disk (v2):** each checkpoint **62.2 MB** (measured); `save_period: 10` over 100 epochs → 10 periodic + `last` + `best` = 12 × 62.2 MB ≈ **746 MB** (v1 with `save_period: 1` was ~7.3 GB). Well within Kaggle working-disk limits.
- **Bottlenecks:** teacher forward per step; dataloader with `workers: 8` on Kaggle's 2–4 vCPU may be over-provisioned; the per-epoch deep-copy for checkpointing adds host RAM/time.

---

## PART 8 — Raspberry Pi 5 (8 GB) implications

- **Is YOLO11n sensible?** Yes — 2.60 M params, ~5.4 MB fp32 weights, stride-32 head; a standard edge detection choice. I measured only CPU-on-desktop latency (no Pi), so **no Pi benchmark is asserted**.
- **Export:** ONNX and NCNN are the natural targets (`yolo export format=onnx|ncnn`). The trained model is a stock `DetectionModel`, so export is unaffected by the KD code (KD only shapes training). **Untested here** — no export was run.
- **Expected constraints:** INT8 quantization (NCNN/TFLite) is the main lever for Pi 5 CPU; input size (640 vs 416/320) dominates latency more than parameter count. **No numbers invented.**
- **Is the KD objective aligned with edge deployment?** Partly. Detection + localization KD directly target the small-object/localisation weaknesses that dominate UAV person detection, which is the right axis for a small student. Feature KD at neck level is standard and helps the student mimic teacher representations. **But** none of the loss terms are *edge-aware* (no latency/quantisation-aware term), and the eval harness does not report scale-stratified AP (small/medium/large) even though the code to do so exists. So the *objective* is sensible but the *evidence that it helps on Pi* is not produced by the current pipeline.

---

## PART 9 — Missing features and risks (prioritised)

### CRITICAL
- *(none that break the single-class P-DESTRE run outright)*

### HIGH
1. ~~**EMA validated/selected but raw weights saved/deployed**~~ — **FIXED** (§4.2): `model` is the EMA snapshot; selection, save and evaluation all agree.
2. ~~**Multi-class confidence masking silently disabled**~~ — **FIXED** (§2.4): independent-sigmoid `max_c sigmoid(z_c)`.
3. ~~**AMP all-background NaN**~~ — **FIXED** (§2.6): fp32 zero fallback. **[CUDA AMP still unverified]**.
4. ~~**Per-epoch checkpoint disk blow-up**~~ — **FIXED**: `save_period: 10`, single module copy → ~746 MB over 100 epochs.

### MEDIUM
5. **Optimizer deviates from Ultralytics** (single group, wd on bias/BN, `auto→AdamW@lr0=0.01` for short runs, no `nbs`, no bias/momentum warm-up) — `trainer.py:253-291`. **Not changed in v2.** Fair A-vs-B, not a stock baseline; short runs at risk. For short runs prefer `optimizer: SGD` or a lower AdamW lr.
6. ~~**`patience` accepted but early stopping not implemented**~~ — **FIXED**: removed; early stopping documented unsupported.
7. ~~**Dead config fields**~~ — **FIXED**: removed from schema/loader/serialiser/configs (`det_cls_weight`, `feat_temperature`, `save_json`, `half`, `test_split`). `TeacherCache` remains present but unused.
8. ~~**`src/kd/__init__.py` public API broken**~~ — **FIXED**: `KDConfig`/`load_config` imported.
9. **Total-loss scaling is heuristic, not principled** (§2.7) — measured KD/det gradient ratio ≈ 0.19 at shipped weights; λ needs empirical tuning; docstring overstates equivalence. **Unchanged.**
10. **No seed-variance / CI analysis** — single seed per arm; small effects indistinguishable. **Unchanged.**
11. **Latency is forward-only** — not deployment latency (now correctly labelled with device fields).
12. **Local dataset train==val** — local "val" metrics are training metrics (smoke only). **Unchanged.**
13. ~~**Checkpoint stores the module twice**~~ — **FIXED**: one module copy; checkpoint 72.8 → 62.2 MB.

### LOW
14. Stale comment claiming teacher tensors are cloned (`adapters.py:338-340`). **Unchanged** (harmless).
15. ~~`test_split` field never read~~ — **FIXED**: field removed.
16. No TensorBoard/W&B; aggregate-only epoch logs. **Unchanged.**
17. ~~`resolve_device` silently downgrades to CPU in eval~~ — **FIXED** for latency: `device_fallback`/`requested_device`/`measured_device` reported.

### Sources of misleading metrics (summary)
~~EMA-vs-raw mismatch~~ (fixed); local train==val; forward-only latency (now device-labelled); non-stock baseline; single seed; no scale-stratified report.

### Could waste a Kaggle run
~~Disk exhaustion~~ (fixed), AdamW@0.01 on short runs (mitigate via `optimizer: SGD`), ~~fp16 NaN abort~~ (fixed defensively; CUDA unverified), ~~raw-vs-EMA reporting~~ (fixed).

---

## PART 10 — Verdict

**What is genuinely implemented and verified (this machine, CPU, real models):**
- Real frozen-teacher / trainable-student adapters with loud compatibility checks.
- Differentiable detection (single-class Bernoulli), localization (DFL KL, confidence-masked, correct for C=1 and C>1), and feature (projected MSE) KD losses, with verified gradient flow, non-negativity, masking, fp16 numerical safety, and stability.
- A training engine with AMP, EMA, grad-clip, scheduler, full checkpoint/resume (resume verified), with the **EMA as the authoritative saved/evaluated model**.
- A real forward/backward/optimizer-step integration check (teacher frozen, student updated).
- An evaluation harness reporting P/R/mAP50/mAP50-95, params, size, latency, with explicit device-fallback reporting.
- Dataset handling that reuses Ultralytics' own pipeline (identical preprocessing), handles empty labels and 888-object images, and a **video-disjoint** P-DESTRE split.

**What is implemented but not verified here:** GPU/AMP numerics (including the CUDA AMP path), T4 memory, real training time, any accuracy delta, Ultralytics 8.4.212, PyTorch 2.11, the Kaggle filesystem, export to ONNX/NCNN.

**Ready for Kaggle?** **Yes for the FP32 smoke run, with the remaining caveats below.** The four v1 HIGH issues are fixed and covered by regression tests. Before spending GPU hours:
1. Run the **FP32 smoke test** first (AMP off) to confirm the pipeline on a T4.
2. Only then enable AMP for the real runs, and watch the first epochs for non-finite-loss aborts.
3. For short (<50-epoch) runs use `optimizer: SGD` or a lower AdamW lr (the `auto` heuristic still picks AdamW@lr0).
4. Run **A and B with identical settings**, tune on `val`, and touch `test` exactly once at the end.

---

## PART 11 — Remediation changelog (v1 → v2)

| # | Issue (v1) | Fix (v2) | Files | Test(s) |
|---|---|---|---|---|
| 1 | EMA validated/selected but raw saved/evaluated | Store `model`=EMA snapshot + `student`=raw + `ema_updates`; eval loads `model` | `trainer.py`, `evaluate.py` | `test_saved_model_is_the_ema_snapshot`, `test_evaluate_loads_the_saved_ema`, `test_resume_restores_state` |
| 2 | fp16 all-background overflow → NaN | fp32 zero fallback keeping graph | `losses.py` | `test_fp16_all_background_finite_loss_and_grad`, `test_fp16_all_background_grad_connected_to_student` |
| 3 | `save_period:1` × 72.8 MB ≈ 7.3 GB | `save_period:10`; one module copy (62.2 MB) → ~746 MB | `config.py`, `configs/kd/*.json` | `test_primary_configs_use_save_period_10`, `test_checkpoint_contains_required_state` |
| 4 | Multi-class softmax masking wrong | `max_c sigmoid(z_c)` | `losses.py` | `test_multi_class_background_is_masked`, `test_multi_class_one_confident_class_is_kept`, single-class tests |
| 5 | Broken `src/kd/__init__.py` API | Import `KDConfig`/`load_config` | `__init__.py` | `test_package_exports_are_importable` |
| 6 | Unused `patience` | Removed; early stopping documented unsupported | `config.py`, configs | `test_removed_fields_are_gone` |
| 7 | Dead config fields | Removed `det_cls_weight`, `feat_temperature`, `save_json`, `half`, `test_split` | `config.py`, configs | `test_no_dead_config_keys_in_shipped_configs`, `test_removed_fields_are_gone` |
| 8 | Silent device fallback in latency | `requested_device`/`measured_device`/`device_fallback` + warning | `evaluate.py` | `test_cpu_fallback_is_reported`, `test_no_fallback_when_cpu_requested` |
| 9 | fp16 checkpoint crashed fp32 input (found in v2) | `.float()` before validate/benchmark | `evaluate.py` | `test_current_format_loads_model_key`, latency tests |
| 10 | — (new) baseline/KD parity guard | Test asserts configs differ only in KD activation | configs | `test_primary_configs_identical_except_kd` |

**Not changed in v2 (deliberately):** optimizer recipe (#5), total-loss scaling (§2.7), teacher-cache wiring, seed-variance analysis. These are design choices, not defects, and changing them would alter training dynamics; they are documented as caveats.

**Unverified / must be tested on Kaggle:** CUDA AMP end-to-end; T4 memory; real training time; any KD-vs-baseline accuracy delta; Ultralytics 8.4.212 / PyTorch 2.11 compatibility; ONNX/NCNN export; Pi 5 latency.

---

## Appendix A — Commands executed (reproducible)

```
./.venv/Scripts/python.exe -m unittest discover -s tests -p "test_*.py"        # 111 OK
# probes (read-only, in TEMP/kd_audit, not in the repo):
#   dataset dtype/range, teacher HeadInfo, validator keys/fitness, EMA-vs-raw save,
#   inference-tensor/autograd interaction, multi-class foreground weights,
#   fp16 fallback overflow, gradient-magnitude KD vs det, video-split disjointness,
#   real fit()/resume/evaluate_checkpoint on a tiny real dataset.
```

## Appendix B — Key file:line references

| Claim | Location |
|---|---|
| Teacher `inference_mode` forward | `src/kd/adapters.py:323-340` |
| Teacher freeze | `src/kd/adapters.py:177-181` |
| Single-class Bernoulli KL | `src/kd/losses.py:132-141` |
| Foreground masking (sigmoid, all C) | `src/kd/losses.py:147-162` |
| Localization weighting | `src/kd/losses.py:218-228` |
| fp16-safe zero fallback | `src/kd/losses.py:222-228` |
| Feature projector | `src/kd/feature_alignment.py:49-74` |
| Total loss scaling | `src/kd/trainer.py:363-378` |
| Optimizer | `src/kd/trainer.py:253-271` |
| EMA build/use | `src/kd/trainer.py:293-300, 448` |
| Authoritative model save (EMA) | `src/kd/trainer.py:521-561` |
| Resume (incl. EMA) | `src/kd/trainer.py:563-610` |
| Val subset YAML | `src/kd/trainer.py:479-520` |
| Evaluate loads authoritative `model` | `src/kd/evaluate.py:44-80` |
| Latency device-fallback reporting | `src/kd/evaluate.py:178-241` |
| Public API exports | `src/kd/__init__.py:24-28` |
