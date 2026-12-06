# Architecture

> **Maintenance note:** this file documents the project as the code currently stands.
> Update it whenever the model, training loop, data pipeline, or hyperparameter
> defaults described below change — it should never drift from the code.

## Task

Binary classification of apical 4-chamber (A4C) echocardiogram videos from the
MIMIC dataset: **Normal** cardiac function (label `0`) vs. **Myocardial
Infarction / MI** (label `1`), using a Temporal Segment Network (TSN).

Class counts (verified against the list files, 2026-07-28): **2461 MI / 448
Normal** overall, split as 1739/303 (train), 330/78 (val), 392/67 (test). MI is
the majority class throughout every split — folder-to-label mapping is 100%
consistent (`a4c_MI` → 1, `a4c_Normal` → 0).

## Cohort selection (upstream of the pipeline, `MI vs Healthy reference.ipynb`)

Before any DICOM/frame processing, subject-level MI and Normal cohorts were
identified from MIMIC-IV administrative/ICD tables in a separate notebook
(`MI vs Healthy reference.ipynb`, project root — not part of the `.py`
pipeline below):

- **MI cohort**: `subject_icd_codes.csv` (per-subject aggregated ED +
  hospital ICD-9/10 codes) is scanned for MI-specific prefixes — acute
  (`I21`, `410`), subsequent (`I22`), post (`I23`), old (`I252`) — via
  prefix match on each subject's combined code set. Matching subjects are
  merged with gender (hospital record, falling back to ED record) and age
  (`anchor_age`) from `patients.csv`/`edstays.csv`. Output:
  `MI_disease_subjects_with_demographics.csv` (**1,033 candidate MI
  subjects**).
- **Healthy cohort**: the same subject-ICD table is filtered by an
  exclusion list of circulatory/cardiac-adjacent ICD prefixes — broadened
  over three notebook iterations to add symptom codes (chest pain, shock,
  arrest), history/implant codes (stents, pacemakers, anticoagulant use),
  and pregnancy-cardiac codes — plus a separate flag dropping subjects with
  no ICD codes at all (empty ED and hospital records). The final pass
  (`final_healthy_controls_with_demographics.csv`) starts from 4,579
  candidate subjects and excludes 4,098 for a circulatory/cardiac code, 129
  for a "gray area" symptom/history code, 85 for having no ICD data, and 9
  for a pregnancy-cardiac code, leaving **254 candidate healthy subjects**.
  These are then joined against `echo_study_list.csv` to count/enumerate
  each subject's echo studies (`healthy_study_matrix.csv`) — most (226/254)
  have exactly one.

**Reconciliation gap, traced (2026-08-20)**: these are *candidate* subject
lists (1,033 MI, 254 healthy), not the same counts as the current
`a4c_MI`/`a4c_Normal` folders on disk (779 MI subjects / 2,461 videos, 205
Normal subjects / 448 videos, per the Task section above). The notebook's
own source CSVs (`subject_icd_codes.csv`, `echo_study_list.csv`, and every
output CSV it writes) no longer exist anywhere on this machine or in git
history — never committed (confirmed via `git log --all`), presumably
generated on whatever system had raw MIMIC-IV access — so a full audit
isn't currently possible. A spot check against the 5-row `df.head()`
previews baked into the notebook's saved cell outputs is possible, though,
and resolves the *nature* of the gap even without the full data:

- `a4c_Normal`/`a4c_MI` filenames are `p<subject_id>_<study_id>_
  <clip_idx>_<frames>.dcm` — one row per DICOM **clip**, not per echo
  study; a single study can contribute multiple clips. For all 5 healthy
  candidates previewed in `healthy_study_matrix.csv`, the `Study_N_ID`
  values match the `study_id` component of that subject's actual files in
  `a4c_Normal` exactly (e.g. `p10119906`: notebook lists studies
  `93356079`/`98188100`; the folder has exactly those two study IDs across
  5 clip files) — confirming `videos > studies > subjects` per subject is
  expected, not a data-integrity problem.
- Of the 5 previewed MI candidates, 3 appear in `a4c_MI` and never in
  `a4c_Normal`; of the 5 previewed healthy candidates, all 5 appear in
  `a4c_Normal` and never in `a4c_MI` — **zero cross-folder leakage** in
  this sample. The other 2 MI candidates appear in neither folder — a
  coverage gap (no extractable A4C DICOM found for that subject), not a
  mislabeling.
- **Conclusion**: the count gap is best explained by a further
  extraction/coverage subsetting step (not every ICD-flagged candidate had
  a pullable A4C-view echo) rather than any labeling inconsistency between
  the notebook and the folders — every candidate that did make it into a
  folder went into the correct one, in every sampled case. This is an n=10
  spot check (the only subject IDs visible in the notebook's saved
  outputs), not a full audit; re-running the notebook against the original
  MIMIC-IV tables would be needed to confirm this holds for all 1,033/254
  candidates.

## Data pipeline (run in order)

| Step | Script | Output |
|---|---|---|
| 1. DICOM → JPEG frames | `extract_mimic_frames.py` | `mimic_frames/` |
| 2. Resize to 224×224 (letterboxed, in place) | `preprocess_mimic.py` | `mimic_frames/` |
| 3. Farneback optical flow | `extract_flow.py` | `mimic_flow/` |
| 4. Stratified 70/15/15 split, patient-level | `split_dataset.py` | `mimic_train_list.txt`, `mimic_val_list.txt`, `mimic_test_list.txt` |

`split_dataset.py` groups clips by patient ID (`get_patient_id()` strips the
clip suffix, e.g. `p16068752_97548164_0047_583` → `p16068752`) and splits
**patients**, never individual clips, into train/val/test, stratified by
class, with an explicit assertion that no patient appears in more than one
set. This matters because a naive clip-level split would let the same
patient's videos land in both train and test — the model could then partially
memorize patient-specific artifacts (probe angle, gain settings, body habitus)
rather than genuinely generalizing, quietly inflating test performance.
`mimic_test_list.txt` (459 videos) is a true held-out set: it is never read
during training or model/checkpoint selection (see "Test-set evaluation" and
"Leak-free threshold selection" below) — the same reasoning that motivates the
patient-level split (no information flow from data that's supposed to be
blind) also motivates keeping every *decision* — which epoch to keep, which
threshold to use — off of test data.

List file format: `<relative_path> <num_frames> <label>` (e.g.
`a4c_MI/p10040025_90761569_0022_674 674 1`).

## Dataset loading (`dataset.py`)

- `VideoRecord` parses one list line into `(path, num_frames, label)`.
- `TSNDataSet` samples `num_segments` frame indices per video — randomly
  jittered within equal-length bins for training (`_sample_indices`), evenly
  spaced for validation/test (`_get_val_indices` / `_get_test_indices`) — and
  loads `new_length` consecutive frames per segment.
- **RGB**: 1 frame per segment (`new_length=1`), loaded as RGB via PIL.
- **Flow**: 5 frames per segment (`new_length=5`), loads Farneback x/y images
  per index as grayscale (`'L'`); if the exact flow frame is missing (flow has
  `N-1` frames vs. `N` raw frames, since optical flow is defined between a
  pair of frames), it falls back to duplicating the last available index
  rather than erroring.
- Root path auto-switches `mimic_frames` → `mimic_flow` when `modality ==
  'Flow'` (`TSNDataSet.__init__`, so callers only ever pass the RGB root and
  the dataset itself rewrites the path).
- **Fusion** (`two_stream_fusion.py: TSNDataSetFusion`) is a separate class,
  not a reuse of `TSNDataSet` — see "RGB+Flow fusion" below for why a plain
  RGB-`TSNDataSet` + Flow-`TSNDataSet` pair can't be used directly.

## Transforms (`transforms.py`)

- **Train**: `GroupMultiScaleCrop(224, scales=[1, .875, .75, .66])` →
  `GroupRandomHorizontalFlip` → `Stack` (channel-concatenates segments) →
  `ToTorchFormatTensor` → `GroupNormalize`.
- **Val/Test**: `GroupScale(crop_size)` → `GroupCenterCrop` → `Stack` →
  `ToTorchFormatTensor` → `GroupNormalize` — deterministic (no jitter/flip),
  so repeated evaluation of the same checkpoint always gives the same number.
- **Flow flip handling**: `GroupRandomHorizontalFlip(is_flow=True)` calls
  `ImageOps.invert()` on the flow-x channel image whenever it flips the frame
  left-right (`transforms.py:45-60`). This is necessary because flow is
  directional — mirroring a video horizontally reverses the sign of
  horizontal motion, so the stored x-flow image (encoded as an unsigned
  8-bit grayscale image, not a raw signed float) must have its pixel values
  inverted to represent the same physical motion after the mirror; the y
  channel is untouched since vertical motion is unaffected by a horizontal
  flip.
- **Normalization**: RGB uses ImageNet mean/std (`[0.485, 0.456, 0.406]` /
  `[0.229, 0.224, 0.225]`, since the RGB backbone is ImageNet-pretrained);
  Flow uses mean `0.5`, std = mean of the ImageNet std values — flow has no
  natural "ImageNet-like" statistics of its own, so this is a reasonable
  fixed default rather than a measured one.
- **Known dead code — `TSN_HMCQU.get_augmentation()` is unused for
  training**: `models.py` defines a per-modality augmentation (Flow gets only
  3 crop scales, `[1, .875, .75]`, dropping the most aggressive `.66` scale
  that RGB/RGBDiff use). `main_tsn.py: main()` calls `model.get_augmentation()`
  at line 81 and assigns it to `train_augmentation`, but that variable is
  never used — it's unconditionally overwritten a few lines later (line 151)
  by a fresh `Compose` built directly with the fixed 4-scale list
  `[1, .875, .75, .66]` for every modality. Net effect: **Flow currently
  trains with RGB's 4-scale augmentation**, not the 3-scale one `models.py`
  defines for it. This has been true throughout every Flow run reported in
  `REPORT.md` (including the 0.8684 AUC Flow campaign), so it isn't a
  regression to fix blindly — just a discrepancy between what the model class
  "declares" as correct per-modality augmentation and what the training script
  actually applies. `GroupRandomHorizontalFlip(is_flow=...)` is *not* affected
  by this — `main_tsn.py` passes `is_flow=(args.modality == 'Flow')` directly
  (line 153), so the flow-inversion behavior above is applied correctly
  regardless of this dead-code path.

## Model (`models.py: TSN_HMCQU`, the active model class)

- **Backbone**: `torchvision.models.resnet101(pretrained=True)`; the final
  `fc` layer is replaced (see head, below).
- **Head** (`new_fc`, built whenever `dropout > 0`, default `0.5`):
  `Linear(2048→512) → ReLU → Dropout(0.3) → Linear(512→256) → ReLU →
  Dropout(0.3→0.5) → Linear(256→1)`. Only the first head layer is explicitly
  re-initialized (`normal(std=0.001)`, bias `0`, `_prepare_tsn()`); the rest
  use PyTorch's default init. A 3-layer MLP head (rather than a single linear
  probe) was chosen to give the freshly-initialized part of the network
  enough capacity to combine backbone features non-linearly, since the
  backbone's own weights are barely allowed to move (differential LR, see
  below).
- **Output**: a single logit (for `BCEWithLogitsLoss`, `num_class=1`); sigmoid
  is applied only at inference/metric time (`torch.sigmoid(output)`), never
  inside the model — keeping the model's raw output numerically stable for
  the loss function, which combines the sigmoid and the log internally for
  better numerical stability than computing them separately.
- **Forward pass** (`TSN_HMCQU.forward`, `models.py:831-852`): reshape
  `(batch·segments, C, H, W)` → backbone (+ head, unless
  `return_features=True`) → per-frame logit → reshape to `(batch, segments,
  1)` → `ConsensusModule('avg')` averages once over the segment dimension.
  (A previous version of this code applied `.mean(dim=1, keepdim=True)` and
  then `ConsensusModule` on top of that — a redundant double-average over an
  already-size-1 dimension; this was a harmless no-op, since averaging a
  single value is an identity, and was removed 2026-07-22. Only the single
  `ConsensusModule` averaging step remains.)
- **`return_features=True`** (`models.py:840-841`): short-circuits the
  forward pass to return the pooled backbone output *before* `new_fc` runs.
  Added specifically for `two_stream_fusion.py`, which needs each stream's
  raw 2048-d feature vector to concatenate, not its (unused, single-stream)
  classification logit — see "RGB+Flow fusion" below.
- **Partial BatchNorm freeze** (`train()` override, `models.py:758-776`):
  every `BatchNorm2d` layer except the first is frozen (`.eval()` mode +
  `requires_grad_(False)` on its affine params) during training. Freezing all
  but the first BN layer is the standard TSN trick for small per-step
  batches: BN running statistics computed from a batch this small (2-8
  videos × a handful of segments) would be noisy and would drift the
  pretrained backbone's internal feature distributions away from what it was
  trained on; the first BN layer is left trainable as a cheap way to let the
  network adapt its very earliest low-level statistics to this dataset's
  images.
- **Flow modality — input channel inflation** (`_construct_flow_model`,
  `models.py:870-895`): the backbone's first conv layer is rebuilt from 3
  input channels to `2 × new_length` (=10 for the default `new_length=5`),
  by mean-replicating the pretrained 3-channel ImageNet kernel across the new
  channel count. This lets an ImageNet-pretrained RGB backbone accept
  stacked x/y optical-flow fields as input while still starting from
  meaningful (rather than random) low-level filters.
- **`get_optim_policies()`** (`models.py:780-829`) exists but is **unused**.
  It groups parameters by role (first-conv weight/bias, normal weight/bias,
  BN) with different `lr_mult`/`decay_mult` multipliers — a different kind of
  parameter grouping than the backbone-vs-head split `main_tsn.py` actually
  uses (see Training loop below), so it doesn't address the RGB LR-collapse
  problem the differential-LR optimizer was added to fix. Left in place as
  inherited code from the original TSN codebase; not called from anywhere in
  the current training path.

## Training loop (`main_tsn.py`)

- **Optimizer**: Adam with a **differential learning rate** — backbone
  parameters at `args.lr × 0.1`, head (`new_fc`) parameters at the full
  `args.lr` (`main_tsn.py:226-247`). Added 2026-07-20 after a flat single-LR
  optimizer was found to destroy pretrained backbone features (`REPORT.md`,
  Run 1) — fine-tuning a pretrained ResNet101 at the same LR as a
  freshly-initialized head lets early large gradient updates from the
  untrained head "drag" the backbone's already-useful features toward noise
  before the head has learned anything sensible to backpropagate. Splitting
  the parameter groups by identity (`id(p) not in head_param_ids`) rather
  than by name-string matching makes this robust to the model being wrapped
  in `torch.nn.DataParallel`, which prefixes every parameter name with
  `module.`. `TSN_HMCQU.get_optim_policies()` (`models.py`) exists but is
  **unused** for this — see Model section above.
- **RGB is extremely LR-sensitive; Flow is not.** At the differential-LR
  recipe's usual scale (`--lr 0.001`, i.e. backbone `1e-4`) RGB collapses to
  a constant predictor (~0.50 AUC) every time, regardless of frozen vs.
  unfrozen backbone — four independent attempts, all identical collapse
  (`REPORT.md`, Runs 1/2/6). At `--lr 0.00001` (backbone `1e-6`, 100x lower)
  RGB reaches a real ~0.83 test AUC (`REPORT.md`, Run 7). Flow has no such
  sensitivity — `--lr 0.001` is correct and proven for it (`REPORT.md`, Run
  4). The working theory is that RGB's static frames give the optimizer a
  much weaker, more easily-destroyed gradient signal than Flow's motion
  fields, so the same backbone LR that's perfectly safe for Flow is large
  enough to wreck RGB's pretrained features before they can be put to use.
- **`--freeze-backbone`** (diagnostic flag, `opts.py`, default off): sets
  `requires_grad=False` on every backbone parameter and trains only the head
  with a single-param-group optimizer, instead of the usual two-group
  differential-LR optimizer. Built specifically to disentangle two
  hypotheses about RGB's collapse: (a) fine-tuning at the differential LR is
  destroying useful pretrained features (fixable by lowering LR further), vs.
  (b) static RGB frames genuinely carry no discriminative signal for this
  task (not fixable by any optimizer setting). Result (`REPORT.md`, Run 6):
  an initial AUC bump to 0.58 decayed back to ~0.50-0.52 by epoch 30 —
  inconclusive on its own, but combined with Run 7's success at a lower LR,
  points toward (a): the earlier collapses were an LR-magnitude problem, not
  a fundamental lack of signal in RGB. Not part of either proven training
  recipe; kept only as a diagnostic tool.
- **LR schedule**: `CosineAnnealingLR(T_max=args.epochs, eta_min=1e-6)` — LR
  decays smoothly from its initial value down to near-zero over the full
  `--epochs` budget, rather than dropping in discrete steps. On resume, the
  scheduler is fast-forwarded (`scheduler.step()` called `args.start_epoch`
  times, `main_tsn.py:252-253`) so the cosine curve continues from the
  correct point instead of restarting from epoch 0's LR — without this, a
  crash-and-resume (see "Operational: auto-resume wrapper" below) would
  repeatedly reset the LR schedule and the model would never experience the
  low-LR fine-tuning phase near the end of the cosine curve.
- **Loss**: `BCEWithLogitsLoss(pos_weight=1.0)` (`main_tsn.py:213-224`) — a
  single sigmoid output rather than 2-class softmax/cross-entropy, matching
  the model's single-logit head. `pos_weight` is currently a no-op at this
  value (it would need to be set to the negative:positive class ratio, ~5.5
  here, to actually reweight the loss — see "Known issues" below); class
  imbalance is instead handled entirely by the sampler (next item).
- **Class imbalance**: `WeightedRandomSampler` (inverse class frequency,
  `main_tsn.py:114-147`) resamples the training set so each batch is drawn
  ~50/50 across classes, rather than reflecting the true ~5.5:1 MI:Normal
  ratio. This was chosen over a loss-level fix (e.g. `pos_weight`) because
  it directly controls what the model *sees* per gradient step, and the
  project's own history shows the model **collapses to predicting the
  majority class outright without it** — a loss reweighting only changes how
  costly each mistake is, not how often the rarer class's gradient signal
  actually appears in a given batch.
- **Gradient accumulation**: `accumulation_steps = 16 // args.batch_size`
  (`main_tsn.py:332`), so the effective batch size is always 16 regardless of
  `--batch-size`. Recommended `--batch-size 8` (→ 2 accumulation steps) as of
  2026-07-21, up from the earlier `--batch-size 2` (→ 8 steps) — a real
  micro-batch of 2 was too small for the one *unfrozen* BatchNorm layer (see
  Model section, Partial BatchNorm freeze) to compute stable running
  statistics from; accumulation doesn't help this specifically, since BN
  statistics are computed per micro-batch forward pass, not per accumulated
  optimizer step. GPU headroom was checked empirically (batch=2 used ~3.6GB
  of a 16GB card) before raising the micro-batch size.
- **Checkpointing and model selection — modality-dependent as of 2026-07-28.**
  Every `--eval-freq` epochs (default 5), `main_tsn.py` validates on
  `val_loader` and decides whether the current epoch is the new "best"
  checkpoint (`main_tsn.py:273-303`):
  - **Flow**: `is_best = auc > best_prec1` (unchanged original behavior —
    validation AUC must improve).
  - **RGB**: `is_best = val_loss < best_val_loss` (validation loss must
    improve).

  **Why the split**: checkpoint/early-stop selection was originally AUC-based
  for every modality. Training-curve diagnostics showed RGB (and, in the
  from-scratch fusion model, the fused RGB+Flow model) kept training for
  many epochs past the point where it stopped genuinely improving: **train
  loss kept falling while validation loss climbed sharply — classic
  overfitting — yet validation AUC stayed flat or only crept up slightly**,
  so an AUC-only stopping rule saw nothing wrong and let training run on.
  This isn't a contradiction, it's a property of the two metrics: AUC is a
  **rank-only** statistic — it only asks "does the model score positives
  above negatives more often than chance," and is completely insensitive to
  *how confidently* it does so. `BCEWithLogitsLoss`, by contrast, is
  extremely sensitive to confidence/calibration — a wrong prediction made
  with high confidence (e.g. predicting 0.95 for a true negative) costs far
  more loss than the same wrong ranking made timidly (e.g. predicting 0.55).
  So a model can keep improving on "loss" — i.e. keep getting *more wrong*
  in a confidence-weighted sense — while its ranking ability (AUC) stays
  essentially unchanged, because the errors it's committing more strongly to
  don't happen to be the ones that flip pairwise orderings. Flow's training
  curves did **not** show this divergence pattern (val loss tracked val AUC
  reasonably), so Flow was deliberately left on the original AUC-based
  criterion rather than changed along with RGB — there was no problem to fix
  there, and AUC-based selection has a longer track record for it
  (`REPORT.md`, Run 4: 0.8684 ± 0.0093 test AUC, n=3).
  - **Fusion** (`two_stream_fusion.py`) shows the same divergence pattern as
    RGB (unsurprising, since it includes an RGB stream) and was switched to
    the same `val_loss`-based criterion unconditionally (fusion has no
    `--modality` flag to branch on, since it's a single fixed two-stream
    architecture — see "RGB+Flow fusion" below).
  - Both `best_prec1` (AUC) and `best_val_loss` are saved in every checkpoint
    dict now (`main_tsn.py:296-303`), regardless of which one actually drives
    `is_best` for that modality, so a checkpoint has both values available if
    the criterion is ever revisited.
- **Early stopping**: `--early-stop-patience` (`opts.py`, default 60 epochs,
  0 disables) counts epochs since the tracked metric (AUC for Flow, loss for
  RGB) last improved, in increments of `--eval-freq`, and stops training once
  that count reaches the patience value. **Patience is 20 for RGB, 60 for
  Flow** as of 2026-07-28 — RGB's val loss starts diverging much earlier in
  training than Flow's would-be AUC plateau, so a shorter patience catches
  the overfitting point sooner without wasting epochs waiting for a metric
  (loss) that, empirically, doesn't recover once it turns upward. `opts.py`'s
  own CLI default (60) is unchanged — both RGB and Flow invocations always
  pass `--early-stop-patience` explicitly (see the recipes below and
  `RGB/autorun_seeded.sh`), so the modality-specific value lives at the
  call site, not in the flag's default.
- **Resume** (`--resume <path>`): restores epoch, `best_prec1`, `best_val_loss`
  (`checkpoint.get('best_val_loss', float('inf'))` — falls back to "no best
  yet" for older checkpoints saved before this key existed), model weights,
  and optimizer state; fast-forwards the LR scheduler. Checkpoints saved
  before 2026-07-20 don't have an `'optimizer'` key and will just start Adam
  fresh on resume. `best_val_loss` is explicitly initialized to
  `float('inf')`, not `0`, on a fresh run (`main_tsn.py:84`) — since lower is
  better for loss, initializing it to `0` (as the old `best_auc = 0` pattern
  did for a higher-is-better metric) would mean the very first validation
  loss, always `> 0`, could never register as an improvement.

### Training recipes

```bash
# RGB modality -- lr MUST be 0.00001, not 0.001 (see LR-sensitivity note above)
# RGB overfits on val loss well before val AUC stalls, so its checkpoint/
# early-stop criterion is val loss, not AUC, with a shorter patience.
python main_tsn.py mimic RGB mimic_train_list.txt mimic_val_list.txt \
  --arch resnet101 --num_segments 5 --epochs 400 --batch-size 8 --lr 0.00001 \
  --snapshot_pref myrun --seed 42 --early-stop-patience 20

# Optical Flow modality -- lr 0.001 is correct here
python main_tsn.py mimic Flow mimic_train_list.txt mimic_val_list.txt \
  --arch resnet101 --num_segments 5 --epochs 400 --batch-size 8 --lr 0.001 \
  --snapshot_pref myrun --seed 42 --early-stop-patience 60
```

`--seed` (default 42) seeds `random`/`numpy`/`torch` for comparable runs (does
not force `cudnn.deterministic` — see "Reproducibility" below). `--freeze-backbone`
trains only the head (diagnostic tool, described above).

## Evaluation (`validate()`, `main_tsn.py:402-591`)

- Runs the model in eval mode (partial BN still frozen) once over whichever
  loader is passed in.
- Computes ROC/AUC (`sklearn.metrics.roc_auc_score`/`roc_curve`) and a
  Youden's-J optimal threshold (`argmax(TPR − FPR)`, the point on the ROC
  curve that best balances sensitivity and specificity), then reports both a
  fixed-0.5-threshold and an optimal-threshold confusion matrix, accuracy,
  sensitivity, specificity, and F1.
- Saves an ROC plot on every call — `real_roc_curve.png` for validation (the
  default, kept for backward compatibility with older scripts/notebooks that
  expect this exact filename), or `real_roc_curve_<split>_<snapshot_pref>.png`
  for any other `split_name`, so a test run never overwrites the validation
  curve. The plotted curve's shape/AUC always comes from **that call's own**
  scores; only the single highlighted "threshold used" point on the curve
  can come from a different split's threshold (see "Leak-free threshold
  selection" below) — the curve itself is never substituted.
- Model selection (`is_best`) is modality-dependent as of 2026-07-28 — see
  "Checkpointing and model selection" above.
- `validate()` returns `(top1.avg, auc_metric, best_threshold, losses.avg)` —
  the 3rd element (`best_threshold`) was added 2026-07-25 (see "Leak-free
  threshold selection"), the 4th (`losses.avg`) was added 2026-07-28 so the
  training loop can drive `is_best`/early-stopping off validation loss for
  RGB without a second pass over the val set.
- Both threshold operating points (default-0.5 and Youden's-J optimal) are
  always reported together, deliberately — no single value is hardcoded as
  "the" deployment threshold anywhere in this codebase. Which one to act on
  is a sensitivity-vs-specificity trade-off (missed MI vs. false alarm) that
  depends on deployment context, not something the training/eval code should
  decide unilaterally; reporting both keeps that choice visible and
  reviewable (see `REPORT.md`, "Next Training" item 1, resolved 2026-07-30).

## Leak-free threshold selection (added 2026-07-25)

`validate()` takes an optional `fixed_threshold` param. Previously, the
Youden's-J "optimal threshold" was always computed from whichever split was
passed in — for a `--evaluate --test-list` run, that meant the threshold was
tuned on the test set's own ROC curve, then immediately scored against that
same test set. This doesn't affect AUC (AUC only depends on the *ranking* of
scores, not any particular cutoff), but it inflates/biases the reported
optimal-threshold accuracy/sensitivity/specificity/F1 — those numbers would
reflect the best cutoff achievable *in hindsight*, tuned to that exact test
set's error pattern, rather than what a threshold picked blind would achieve.
Fixed in `main()`: the `--evaluate` branch with a `test_loader` now calls
`validate()` on `val_loader` first to get its threshold, then passes that
value as `fixed_threshold` into the `validate(test_loader, ...)` call — the
threshold used for test metrics is always selected on validation data alone,
then frozen and applied unchanged to test. This mirrors exactly why
checkpoint/model selection itself happens on validation, not test: any free
parameter (model weights, checkpoint epoch, or decision threshold) that is
tuned against a dataset's own outcomes will look artificially good when
evaluated on that same dataset, because the tuning process can exploit that
particular sample's noise rather than only the genuine underlying signal.
Training-time per-epoch validation calls are unaffected (no `fixed_threshold`
passed; they still compute their own Youden's-J threshold, which is correct
there since validation IS the split threshold selection should happen on).

## Test-set evaluation (added 2026-07-22)

Training and checkpoint/early-stopping selection only ever use `train_list`
and `val_list` — `mimic_test_list.txt` was generated by `split_dataset.py`
but had no code path to load it, so every AUC reported before 2026-07-22 was
a **validation** metric already used to pick the checkpoint, not a true
held-out result. Fixed by adding an optional `--test-list` arg (`opts.py`):
when set together with `--evaluate`, `main_tsn.py` builds a `test_loader`
(identical val-style deterministic transform pipeline, no augmentation) and
calls `validate(test_loader, ..., split_name='Test')` instead of validating
on `val_list`. `validate()` now takes a `split_name` (default `'Validation'`)
used in the printed header, the plot title, and the output filename — this is
the only way to tell, from a saved PNG or log, which split it came from.
Usage:

```bash
# Validation-set eval (used for checkpoint selection during training)
python main_tsn.py mimic Flow mimic_train_list.txt mimic_val_list.txt \
  --arch resnet101 --num_segments 5 \
  --resume check_point/_flow_model_best.pth.tar --evaluate

# Held-out test-set eval (the number to actually report -- never seen during
# training or checkpoint selection)
python main_tsn.py mimic Flow mimic_train_list.txt mimic_val_list.txt \
  --test-list mimic_test_list.txt --arch resnet101 --num_segments 5 \
  --resume check_point/_flow_model_best.pth.tar --evaluate
```

## Known issues (see `REPORT.md` → "Next Training — Changes To Make" for detail)

1. ~~The "Sensitivity" printed in the *Default Threshold* block of
   `validate()` is actually precision~~ — fixed 2026-07-22.
2. `pos_weight=1.0` is inert (a true reweighting would need it set to the
   negative:positive class ratio, ~5.5); a candidate lever if specificity
   stays weak, though class balance is already handled by the
   `WeightedRandomSampler` (see Training loop above), so this is a secondary,
   not primary, imbalance mechanism.
3. ~~Redundant double-averaging in `TSN_HMCQU.forward()`~~ — removed
   2026-07-22.
4. `model.get_augmentation()` is computed but unused in `main_tsn.py: main()`
   — training always uses a fixed 4-scale crop augmentation regardless of
   modality, rather than the 3-scale one `models.py` defines specifically for
   Flow (see "Transforms" above). Not fixed, since every reported Flow result
   was trained this way — changing it would require re-validating Flow's
   numbers, not just editing a line.

## Reproducibility (added 2026-07-23)

`--seed` (`opts.py`, default 42) is read at the very start of `main()`
(`main_tsn.py`), before the model/sampler are constructed, and seeds
`random`, `numpy`, and `torch`/`torch.cuda`. `cudnn.deterministic` is
deliberately left at its default (non-deterministic, faster) — the goal is
comparability across seeded runs (consistent head-init and sampler order),
not bit-exact single-run reproducibility, which would cost real wall-clock
time for no benefit here (nothing about this project depends on two runs of
the *same* seed producing bit-identical output, only on *different* seeds
being fair, independent samples of "how sensitive is this recipe to
initialization/data order"). Before this, `main_tsn.py` seeded nothing, so
different runs of the same config had different `new_fc` head-init and
`WeightedRandomSampler` shuffling — any single-run "run A vs. run B"
comparison was confounded by this, not just by the setting being varied
(`REPORT.md`, Run 4 vs. Run 5).

## Test-set prediction dump (added 2026-07-23)

`validate()` writes `predictions_<split>_<snapshot_pref>.csv`
(`video_path,label,score`) whenever `split_name == 'Test'`, by zipping the
already-computed `all_scores`/`all_target` against `args.test_list`'s line
order — safe because `test_loader` is built with `shuffle=False`, so
iteration order matches the list file exactly. This is a clean alternative to
the pre-existing `accuracy_valid()` log (`final/f_output_lable_test.txt`),
which is append-only across every run/epoch ever executed and stores
thresholded predictions rather than raw scores — that old log is left as-is,
not fixed, since the new CSV supersedes it for any downstream analysis.
Consumed by `analyze_predictions.py` (bootstrap AUC CI, AUPRC, calibration)
and `grad_cam.py` (picks TP/TN/FP/FN examples at the Youden's-J threshold).

## `--freeze-backbone` diagnostic flag (added 2026-07-25)

See "Training loop" above (folded in alongside the differential-LR
discussion it's a diagnostic for).

## `RGB/` campaign folder (added 2026-07-25)

`main_tsn.py` writes all its outputs (`check_point/`, `LOGS/`,
`predictions_*.csv`, `real_roc_curve*.png`) relative to the **current working
directory** of the invoking process, not a fixed absolute path — so
`RGB/autorun_seeded.sh` simply `cd`s into `RGB/` before invoking
`../main_tsn.py`, keeping the RGB seeded-campaign's checkpoints/logs/
predictions fully separated from the Flow campaign's top-level `check_point/`
and `LOGS/`.

`RGB/autorun_seeded.sh <seed> [modality: Flow|RGB, default Flow] [freeze:
yes|no, default no] [lr, default 0.001]`:

- Sets `--early-stop-patience` **conditionally on modality** (added
  2026-07-28): `PATIENCE=20` when `modality == rgb`, `PATIENCE=60` otherwise.
  This exists because the wrapper script previously hardcoded
  `--early-stop-patience 60` for every invocation — without this fix, running
  the val-loss-based RGB criterion (see Training loop above) *through this
  wrapper* would have silently reverted RGB back to a 60-epoch patience,
  undoing half of the intended change even though `main_tsn.py` itself was
  already correct. Any script that launches training and hardcodes a flag
  `main_tsn.py` also has a default for is a place that fix has to be applied
  twice — once in the code, once in every wrapper around it.
- `[freeze: yes|no]` toggles `--freeze-backbone` (the RGB collapse
  diagnostic, see Training loop above) — a diagnostic tool, not part of
  either proven recipe.
- Snapshot-prefix collision avoidance: Flow's existing `seeded<N>` prefix is
  kept bare (already-finished runs, nothing to break); any other modality
  gets the modality suffixed (`seeded<N>rgb`), and a non-default LR gets an
  `_lr<LR>` suffix on top of that (e.g. `seeded7rgb_lr0.00001`) — necessary
  because `predictions_test_<prefix>.csv` / `real_roc_curve_test_<prefix>.png`
  key off `snapshot_pref` alone, not modality or LR, so two runs sharing a
  prefix would silently overwrite each other's output files.
- Loop structure: finds the latest
  `check_point/<prefix>_epoch_*_checkpoint.pth.tar`, resumes from it if one
  exists, and on a non-zero exit code waits 15s and retries from whatever
  checkpoint is now latest — this only stops looping on a clean exit (epoch
  cap reached or early stopping fired). Once training exits cleanly, it runs
  one final `--evaluate --test-list` pass and appends everything to a
  per-seed master log (`LOGS/train_seeded<seed>_<modality>_autorun.log`).

`RGB/run_seeded_campaign_rgb.sh` chains `autorun_seeded.sh` across seeds 42,
123, 2026 sequentially on a single GPU — same pattern as the top-level
`run_seeded_campaign.sh` for Flow.

## RGB+Flow fusion (`two_stream_fusion.py`, training loop added 2026-07-25, trained 2026-07-26/27)

Standalone script (not `main_tsn.py`-based) with its own `main()`/argparse,
mirroring `main_tsn.py`'s conventions rather than importing from it (the two
have little in common beyond structure — fusion has no single `--modality`,
takes two data roots, and uses a 3-group optimizer instead of 2).

**Rationale for revisiting fusion at all**: RGB alone was originally believed
to carry no signal (Runs 1-2, and Run 6's frozen-backbone attempt, all ~0.50
AUC) — but that collapse turned out to be an LR-magnitude problem, not a
signal problem (see Training loop above, LR-sensitivity note). RGB trained at
a 100x lower LR reaches ~0.84 test AUC (3 seeds). With both streams now
independently informative, fusing them became worth testing — Flow alone
still leads (~0.87), so the interesting question was whether fusion beats
Flow alone, not just whether it beats RGB alone (`REPORT.md`, Run 8: it did
not beat Flow alone).

- **`TSNDataSetFusion`** — loads paired, time-aligned RGB + Flow tensors for
  the same video. This is a dedicated class, not two independent
  `TSNDataSet` instances, because `TSNDataSet` picks segment start offsets
  using its own modality's `new_length` (1 for RGB, 5 for Flow) — pairing two
  separate instances for the "same" video would pick slightly different
  frame offsets per modality (RGB's offset formula isn't the same as Flow's),
  silently misaligning the two streams in time. `TSNDataSetFusion` instead
  computes **one** set of offsets per video, sized against Flow's
  `flow_length` (the more restrictive stream, since it needs 5 consecutive
  frames per segment vs. RGB's single frame), and loads both modalities from
  that same starting index — keeping segment *t*'s RGB frame and segment
  *t*'s Flow frames genuinely describing the same moment in the video.
- **`TSN_TwoStream`** — two full `TSN_HMCQU` instances (one `RGB`, one
  `Flow`, imported from `models.py`) used purely as per-segment feature
  extractors via `return_features=True` (see Model section above), whose
  pooled 2048-d outputs are concatenated (4096-d) and passed through a small
  fusion head:
  `Linear(4096→1024) → ReLU → Dropout(0.3) → Linear(1024→512) → ReLU →
  Dropout(0.5) → Linear(512→1)`, then reshaped back to `(batch, segments, 1)`
  and averaged by the existing `ConsensusModule`. Each stream keeps its own
  `new_fc` head from `TSN_HMCQU`'s normal construction even though its output
  is never used (`return_features=True` returns features *before* `new_fc`
  runs) — this was a deliberate choice to keep `TSN_HMCQU`'s construction
  path (backbone prep, flow-channel inflation, partial-BN freezing) byte-for-
  byte identical to the single-modality case, rather than special-casing
  fusion's use of it, at the cost of a small amount of dead parameter
  storage.
- **`build_dataloaders()`** — mirrors how `main_tsn.py` builds its
  single-modality loaders, but for `TSNDataSetFusion`/`TSN_TwoStream`: each
  stream gets its own correct per-modality augmentation/normalization
  (pulled from that stream's own `get_augmentation()`/`input_mean`/
  `input_std`), flattened into one `Compose` per stream rather than nested,
  matching `main_tsn.py`'s pattern of building the pipeline as a single flat
  transform list.
- **`train_one_epoch()` / `validate()`** — same gradient-accumulation-to-
  effective-batch-16 pattern and the same leak-free threshold selection as
  `main_tsn.py` (`fixed_threshold` param, Youden's-J selected on validation
  and applied unchanged to test).
- **Optimizer**: 3 param groups — `rgb_stream.base_model` (`--rgb-backbone-lr`,
  default `1e-6`), `flow_stream.base_model` (`--flow-backbone-lr`, default
  `1e-4`), `fusion_head` (`--head-lr`, default `1e-4`). These defaults are
  the empirically-proven per-modality backbone LR magnitudes from
  single-stream training (RGB needs ~100x lower than Flow to fine-tune
  without collapsing — see Training loop above); the fusion head is new and
  untrained (unlike each stream's own backbone, which starts from
  ImageNet-pretrained weights), so it gets its own LR rather than inheriting
  either backbone's rate. Each stream's own `new_fc` head is deliberately
  left **out** of the optimizer entirely (`rgb_backbone`/`flow_backbone`
  param groups only include `.base_model.parameters()`, not the whole
  stream) — since `forward()` always calls each stream with
  `return_features=True`, those `new_fc` params never enter the loss, so
  including them in the optimizer would just be dead weight in the Adam
  optimizer state (memory for momentum buffers that are never used).
- **Checkpointing/early-stopping** (`two_stream_fusion.py:558-580`):
  unconditionally val-loss-based (`is_best = val_loss < best_val_loss`),
  matching RGB's criterion in `main_tsn.py` — there's no `--modality` flag
  to branch on here, since the fused model is a single fixed architecture,
  and its training curves show the same val-loss-diverges-while-AUC-stays-
  flat pattern RGB shows (unsurprising, given it includes an RGB stream).
  `--early-stop-patience` defaults to **20** in fusion's own argparser
  (`two_stream_fusion.py:476`, independent of `opts.py`'s 60-epoch default
  for `main_tsn.py`), for the same reasoning as RGB's shortened patience (see
  Training loop above).
- Outputs (`check_point/`, `predictions_test_<snapshot_pref>.csv`,
  `real_roc_curve*.png`) land in the invoking process's cwd, same convention
  as `main_tsn.py` — run it from within its own campaign folder (mirroring
  `RGB/`) to keep a fusion campaign's files separate.
- `test_two_stream_fusion.py` — assert-based smoke test (shapes, forward,
  backward, optimizer param-group coverage), not a training run.

**`FUSION/` campaign folder + `FUSION/autorun_fusion.sh`** (added 2026-07-26):
same auto-resume-wrapper-then-final-test-eval pattern as
`RGB/autorun_seeded.sh` (`autorun_fusion.sh [seed] [snapshot_pref]`, `cd`s
into `FUSION/` before invoking `../two_stream_fusion.py`). Used to run the
seeded N=3 campaign — see `REPORT.md` Run 8 for results (mean±std test AUC
0.8488 ± 0.0149, n=3 — does **not** beat Flow alone; note this campaign
predates the 2026-07-28 val-loss-criterion change described above, so it was
trained under the original AUC-based selection/60-epoch-patience behavior,
not the current one). Seeds 123/2026 were launched chained sequentially
(`(./autorun_fusion.sh 123 ... && ./autorun_fusion.sh 2026 ...) &`), not
concurrently — running two single-modality-sized training jobs at once
already OOM-crash-looped during the RGB campaign (Run 7), and fusion alone
uses more GPU memory (~12.2–12.7GB) than either single stream.

## Offline analysis scripts (added 2026-07-23)

- **`analyze_predictions.py <predictions_csv>`** — bootstrap 95% CI on AUC
  (plain numpy resampling, 5000 iterations, no scipy/statsmodels dependency
  added), AUPRC/precision-recall curve, calibration curve (reliability
  diagram) + Brier score. No GPU/retraining needed — reads the CSV described
  above.
- **`flow_baseline.py`** — non-deep-learning baseline: per-video flow-magnitude
  summary statistics (mean/std/max, fraction of high-motion pixels) over 5
  evenly-spaced frames, fed to a logistic regression swept over `C` on val,
  reported on the same held-out test list. CPU-only, runs in seconds. Reuses
  `dataset.py`'s `VideoRecord` for list parsing. Exists to answer "is the
  deep model's ~0.87 AUC actually earning its complexity," by giving a cheap
  floor a much simpler motion-statistics classifier can reach.
- **`grad_cam.py <predictions_csv> <checkpoint>`** — Grad-CAM on
  `TSN_HMCQU.base_model.layer4` (the last conv block, before global
  avgpool), via forward + full-backward hooks on the **Flow** backbone
  specifically (`grad_cam.py:1-13, 48`). This is a genuine per-segment
  spatial feature map because `TSN_HMCQU.forward()` runs each of the
  `num_segments` frames through the backbone independently (reshaping to
  `(-1, sample_len) + HW`) before any averaging/consensus step. Backward
  pass runs directly from the single output logit — no target-class
  selection needed since `num_class=1`.
  - **Example selection**: for a given predictions CSV, picks the single
    **most confident** example of each outcome type — TP, TN, FP, FN — at
    the reported Youden's-J threshold (`pick_examples()`, ranking by
    `abs(score - threshold)`). So `gradcam_FN.png` is the most confidently
    *wrong* missed-MI case, useful for eyeballing whether false negatives
    look like genuinely hard/ambiguous cases (heatmap sitting on plausible
    cardiac motion but scored wrong) versus the model fixating on
    noise/artifacts.
  - **RGB-frame overlay despite a Flow model**: heatmaps are overlaid on the
    paired RGB frame at the same segment/timestamp, even though the model
    being explained only ever sees flow images as input — flow's x/y
    grayscale fields alone aren't visually interpretable in a figure (they
    don't look like recognizable anatomy), so the RGB frame is used purely
    as a legible backdrop. The heatmap itself still reflects what the
    **flow** network attended to, not an RGB model's attention.

## Probability calibration (Platt scaling, added 2026-08-24)

The raw sigmoid score `main_tsn.py`/`api.py` produce is **not** a calibrated
probability. Training balances every batch with a `WeightedRandomSampler`
(see "Class imbalance" in `CLAUDE.md`), so the model's output reflects a
roughly 50/50 class prior rather than this population's true ~85% MI
prevalence — confirmed on the deployed checkpoint's own held-out test set
(`predictions_test_seeded42.csv`, n=459): mean raw score 0.700 vs. true
prevalence 0.854, Brier score 0.1432. This doesn't affect AUC or any
threshold-based decision (Youden's-J threshold selection only depends on
score *ranking*), but it does mean the raw score is misleading if displayed
to a user as "risk of MI."

- **`fit_platt_scaling.py <predictions_val_csv> <predictions_test_csv>`** —
  fits a single-feature logistic regression (`sklearn.linear_model.
  LogisticRegression`) mapping raw score → calibrated probability on the
  validation CSV only, then reports before/after Brier score and AUC on the
  test CSV as a leakage/sanity check (AUC should barely move — it's a
  monotonic transform — and Brier should improve). `test_fit_platt_scaling.py`
  is a synthetic-data smoke test proving the fit itself preserves rank order
  and improves calibration on deliberately-miscalibrated data, independent
  of any real checkpoint.
- **`recalibrate_threshold.py <predictions_val_csv>`** — the analogous
  offline tool for the Youden's-J *decision threshold* itself (not
  previously documented here): refits the optimal threshold on a new site's
  validation predictions, no retraining needed, same val-only-then-freeze
  discipline as "Leak-free threshold selection" above.
- **Getting a validation predictions CSV at all is not the default path** —
  `validate()`'s CSV dump (`main_tsn.py:490-498`, see "Test-set prediction
  dump" below) is gated on `split_name == 'Test'` literally, not on which
  list file was passed, so a plain `--evaluate` run against
  `mimic_val_list.txt` never writes a CSV. To get one, pass the val list via
  `--test-list` instead (with a distinct `--snapshot_pref` so the output
  doesn't collide with the real test CSV), e.g.
  `--test-list mimic_val_list.txt --snapshot_pref seeded42_val`, then rename
  the resulting `predictions_test_seeded42_val.csv` to
  `predictions_val_seeded42.csv`.
- **Deployed result (`api.py`, checkpoint `seeded42_flow_model_best.pth.tar`)**
  — fit on `predictions_val_seeded42.csv` (n=408), verified on
  `predictions_test_seeded42.csv` (n=459): Brier 0.1432 → **0.0955**, AUC
  unchanged at 0.8761. The fitted `PLATT_COEF`/`PLATT_INTERCEPT` constants
  and an `_apply_platt()` helper live in `api.py` next to `OPTIMAL_THRESHOLD`
  (same hardcoded-float-with-provenance-comment convention). `risk_score` in
  `/predict`, and both threshold fields in `/predict`/`/model-info`, are now
  reported on this calibrated scale (raw `0.5`/`0.4137` (was `0.7057`, a test-set threshold; corrected 2026-10-25, see REPORT.md) → calibrated
  `0.805`/`0.907`). The actual accept/reject decision is unchanged — it
  still compares the raw score to the raw threshold internally, which is
  mathematically identical to comparing calibrated values to calibrated
  thresholds, since `_apply_platt` is monotonic increasing.
- **Scope of the fix**: this corrects the population-level miscalibration
  from `WeightedRandomSampler` for the specific checkpoint `api.py` deploys
  (seed 42). It is a different, narrower fix than the "late-training
  calibration drift" limitation described for a different (non-seeded,
  earlier) checkpoint in `documentation/METHODS_RESULTS_DISCUSSION_DRAFT.md`
  — a single global affine (Platt) recalibration corrects a uniform
  prior-shift but is not guaranteed to fully correct a non-monotonic,
  epoch-dependent overconfidence pattern; that limitation is updated
  separately, not resolved by this change.

## Operational: auto-resume wrapper

`autorun_flow_es.sh` (project root, added 2026-07-21) wraps `main_tsn.py` in
a loop: it finds the latest `myrun_flow_es_flow_epoch_N_checkpoint.pth.tar`,
launches training (resuming from it if one exists), and on a non-zero exit
(the recurring `cudaErrorLaunchTimeout`/cuDNN crash — see `REPORT.md`, Run 4)
waits 15s and relaunches from whatever checkpoint is now latest. It only
stops looping on a clean exit (epoch 400 reached or early stopping firing).
Each attempt's stdout goes to its own `LOGS/train_flow_es_auto_attemptN_*.log`;
`LOGS/train_flow_es_autorun.log` has a one-line-per-event summary across
attempts. Originally written as a stopgap around an unresolved GPU/driver-
level crash (Xid 8, see `REPORT.md` → "Next Training" §0) — as of 2026-07-24
the underlying cause is fixed (machine now runs fully headless, no display
attached to the NVIDIA GPU) and validated crash-free across a full ~20-hour,
3-run campaign, so this wrapper should no longer be strictly necessary. Kept
in place anyway for any future run, since it costs nothing when no crash
occurs.

`autorun_overfit_run.sh` and `autorun_seeded.sh <seed>` are the same pattern
for the `overfit_run` experiment (2026-07-22, testing
`--early-stop-patience 40`) and the seeded N=3 reproducibility campaign
(2026-07-23/24, see `REPORT.md` → "Paper-readiness work" item 6)
respectively — identical loop, own prefix/log files per run.
`run_seeded_campaign.sh` chains `autorun_seeded.sh` across seeds 42, 123,
2026 sequentially (single GPU) and runs each seed's `--test-list` evaluation
automatically once its training finishes. `RGB/autorun_seeded.sh` (see
"`RGB/` campaign folder" above) is a separate, later copy of this pattern
that also branches `--early-stop-patience` by modality.

## Diagnostics

`plot_training_curves.py` (project root) parses `LOGS/train_flow_fixed*.log` /
`LOGS/train_flow_resume*.log` by default (or any explicit log paths passed on
the command line — e.g. `LOGS/train_seeded42_auto_attempt1_*.log`) and writes
`documentation/training_curves.png`: train-vs-val loss, train-vs-val
accuracy, validation AUC, and sensitivity/specificity at the optimal
threshold.

**Bug found and fixed 2026-07-24**: `TEST_RESULTS_RE` matched the literal
string `"Testing Results:"`, but `validate()`'s print was changed to
`"{split_name} Results:"` on 2026-07-22 (see "Test-set evaluation" above) —
so every log produced from 2026-07-22 onward actually printed `"Validation
Results:"` during training, which silently never matched. Run 4's logs
predate the change (still say "Testing Results:"), so its plot was
unaffected, but **Run 5 and all three seeded runs (2026-07-23/24) had no
validation loss/accuracy plotted** until this was fixed — the regex is now
`r"\w+ Results: Prec@1 ..."` to match any split name. AUC and
sensitivity/specificity parsing were unaffected (different regexes).

**`two_stream_fusion.py` log-format compatibility (added 2026-07-26)**: the
regexes above were written entirely against `main_tsn.py`'s print format and
didn't parse `two_stream_fusion.py`'s logs at all — different accuracy label
(`"Acc"` vs. `"Prec@1"`/`"Prec@5"`), and its `_report()` helper crams
accuracy/sensitivity/specificity/F1 onto one abbreviated line instead of
`main_tsn.py`'s one-field-per-line format. Worse, `two_stream_fusion.py`'s
`validate()` never prints a bare epoch-number line the way `main_tsn.py`'s
`save_checkpoint()` does (`print(epoch)`), which is what `parse_logs()`
previously relied on to know an eval block was complete and which epoch it
belonged to. Fixed by generalizing `TRAIN_RE`/`TEST_RESULTS_RE` to accept
either label style, adding a `FIELD_INLINE_RE` fallback for the crammed-line
format, and — since fusion logs have no real epoch marker — synthesizing the
epoch number as `eval_freq * (position in eval order)` at the point the
optimal-threshold line is parsed (the last useful line per fusion eval
block). `two_stream_fusion.py` itself was not changed for this — it was a
read-only fix to the plotting tool only.

## Key files reference

| File | Purpose |
|------|---------|
| `main_tsn.py` | Training/evaluation entry point (RGB/Flow/RGBDiff, single modality) |
| `two_stream_fusion.py` | RGB+Flow two-stream fusion model + its own full training loop |
| `models.py` | `TSN`, `TSN_HMCQU`, `TSN_HMCQU_featuremap` model definitions |
| `dataset.py` | `TSNDataSet` (single-modality) — loads frame sequences; `VideoRecord` parses list entries |
| `transforms.py` | TSN group transforms (`GroupScale`, `GroupCenterCrop`, `GroupMultiScaleCrop`, `GroupRandomHorizontalFlip`, `Stack`, `ToTorchFormatTensor`, `GroupNormalize`) |
| `opts.py` | All CLI argument definitions for `main_tsn.py` |
| `ops/basic_ops.py` | `ConsensusModule` for temporal aggregation |
| `extract_mimic_frames.py` | DICOM → JPEG frames extraction |
| `extract_flow.py` | RGB frames → optical flow images |
| `preprocess_mimic.py` | Resize frames to 224×224 in-place |
| `split_dataset.py` | Stratified 70/15/15 split, patient-level |
| `generate_visuals.py` | Matplotlib/seaborn plots for presentations |
| `analyze_predictions.py` | Bootstrap AUC CI, AUPRC, calibration curve from a test-set prediction CSV |
| `recalibrate_threshold.py` | Offline Youden's-J threshold recalibration for a new site's validation predictions, no retraining |
| `fit_platt_scaling.py` | Fits Platt-scaling calibration (raw score → true probability) on a validation prediction CSV, verifies on a held-out test CSV. Powers `api.py`'s calibrated `risk_score` |
| `flow_baseline.py` | Non-deep-learning flow-magnitude + logistic-regression baseline |
| `grad_cam.py` | Grad-CAM on the Flow backbone's last conv block, for TP/TN/FP/FN examples |
| `test_two_stream_fusion.py` | Assert-based smoke test for the fusion model/dataloaders |
| `plot_training_curves.py` | Plots train/val loss, accuracy, AUC, sens/spec from any `main_tsn.py` or `two_stream_fusion.py` log file(s) |

## Outputs

- **Checkpoints**: `check_point/<snapshot_pref>_<modality>_epoch_<N>_checkpoint.pth.tar`
- **Best model**: `check_point/<snapshot_pref>_<modality>_model_best.pth.tar`
  (copied whenever `is_best` — see Training loop for the modality-dependent
  criterion)
- **Per-epoch prediction logs**: `final/f_output_lable_train<epoch>.txt`, `final/f_output_lable_test.txt`
- **Test-set prediction CSV**: `predictions_test_<snapshot_pref>.csv` (`video_path,label,score`)
  — also how to get a *validation* CSV: pass the val list via `--test-list`
  with a distinct `--snapshot_pref` (see "Probability calibration" above)
- **ROC curve**: `real_roc_curve.png` (validation), `real_roc_curve_test_<snapshot_pref>.png` (test)
