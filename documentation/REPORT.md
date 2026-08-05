# Training Report

> **Maintenance note:** update this file after every training run (or
> crash/resume event) with that run's parameters, final metrics, an
> interpretation of what happened, and a refreshed "Next Training — Changes
> To Make" list reflecting what was actually applied vs. still queued.

> All log files referenced below (by bare filename, e.g. `train_flow_fixed_20260720_1625.log`) live in `LOGS/` as of 2026-07-21.

## Run history

### Run 1 — RGB, flat LR — **collapsed** (pre-existing run, epoch 1 → ~96)

- Logs: `train_rgb_20260720_1218.log` (started ~12:18) and
  `train_rgb_resume_20260720_1414.log` (resumed ~14:14 from the epoch-80
  checkpoint; this is the run already in progress when this diagnostic
  session began — killed ~15:10).
- **Parameters**:

  | Parameter | Value | Why |
  |---|---|---|
  | Modality | RGB | Baseline modality; simplest input, tried first. |
  | Architecture | resnet101 | ImageNet-pretrained backbone available in torchvision; enough capacity for 224×224 medical frames without being huge. |
  | Num segments | 5 | Standard TSN sparse-sampling count — enough temporal coverage of a cardiac cycle without loading every frame. |
  | Dropout | 0.5 (default) | Regularize the 3-layer head against a fairly small dataset (~2000 train videos). |
  | Consensus | avg (default) | TSN's standard segment-aggregation function; simple mean over segment predictions. |
  | Epochs (target) | 400 | Generous ceiling so the cosine LR schedule has room to fully anneal; runs are monitored and can be stopped once AUC plateaus. |
  | Batch size | 2 (effective 16 via ×8 grad accumulation) | GPU memory only fits 2 full-video samples per step at this resolution/segment count; accumulation recovers a reasonable effective batch for stable gradients. |
  | Optimizer | Adam, **flat** `lr=0.001` across all parameters | Carried over from the pre-existing script default — turned out to be the bug (see Root cause below). |
  | LR schedule | `CosineAnnealingLR(T_max=400, eta_min=1e-6)` | Smooth decay across the full run instead of hard step drops — avoids the sudden jumps `lr_steps` would cause and needs no manual tuning of when to drop. |
  | Weight decay | 5e-4 (default) | Standard mild L2 regularization for ImageNet-pretrained CNNs. |
  | Loss | `BCEWithLogitsLoss(pos_weight=1.0)` | Binary target, single logit output; `pos_weight=1.0` is a no-op placeholder (see known issues — a real lever if specificity needs tuning later). |
  | Sampler | `WeightedRandomSampler` (inverse class frequency) | Dataset is ~85%/15% imbalanced; without this the model can trivially minimize loss by always predicting the majority class. |
  | Partial BN | enabled (all BN frozen except first) | Per-step batch is tiny (2, before accumulation) — BatchNorm statistics computed on 2 samples are too noisy, so all but the first BN layer are frozen at their pretrained running stats. |
  | Workers | 0 (default) | Script default; not revisited since data loading isn't the bottleneck here. |
  | Eval / checkpoint freq | every 5 epochs (default) | Balances monitoring resolution against the added time cost of running a full validation pass. |
  | Snapshot pref | `myrun` | Arbitrary run label to namespace checkpoint files. |
  | Resumed from | `check_point/myrun_rgb_epoch_80_checkpoint.pth.tar` | Continuing a run already in progress when this diagnostic session began. |

  (`lr_steps [20, 40]` and `momentum 0.9` are opts.py defaults but dead for
  this run — `adjust_learning_rate()` is never called and Adam doesn't read
  `args.momentum`; the schedule actually in effect is the cosine one above.)

- **Result**: AUC pinned at ~0.50 (random) from epoch 1 through epoch ~96,
  across both log files. Validation accuracy flip-flopped between exactly
  **80.88%** (330/408 — "always predict MI") and **19.12%** (78/408 — "always
  predict Normal") every eval — the model never discriminated at all, it
  collapsed to a constant predictor.
- **Root cause**: the optimizer used a single flat `lr=0.001` (Adam) across
  the *entire* model, including the full ImageNet-pretrained ResNet101
  backbone. That's too high for full-backbone fine-tuning, and combined with
  a tiny effective batch (16) on a hard, imbalanced task, it destroyed the
  pretrained features early and collapsed the model to the base rate.
  Compounded by the optimizer/scheduler not persisting across resumes — each
  resume restarted Adam and the cosine LR schedule from scratch, re-injecting
  a fresh high-LR pulse into an already-unstable model.
- Also found (cosmetic, unrelated to the collapse): the checkpoint-load log
  line printed `args.evaluate` instead of `args.resume`, producing the
  misleading `"loaded checkpoint 'False'"`.
- **Fixes applied** (~15:07–15:09, see `ARCHITECTURE.md`): differential LR
  (backbone `1e-4` / head `1e-3`), optimizer+scheduler state persisted across
  resumes, log-line fix.

### Run 2 — RGB, differential LR — **collapsed identically** (epoch 1 → 30)

- Log: `train_rgb_fixed_20260720_1510.log`, 15:10–16:25 (killed to switch to
  Flow, see Run 3).
- **Parameters**: same as Run 1 except:

  | Parameter | Value | Why |
  |---|---|---|
  | Optimizer | Adam, **differential LR** — backbone `1e-4`, head (`new_fc`) `1e-3` | Root-cause fix for Run 1: a full ImageNet-pretrained backbone shouldn't be fine-tuned at the same LR as a randomly-initialized head — `1e-4` moves it gently, `1e-3` lets the new head learn quickly. |
  | Snapshot pref | `myrun_fixed` | Namespaced separately from Run 1's checkpoints so the two runs' files can't collide/overwrite. |
  | Resumed from | none — trained from scratch | The optimizer-state bug meant Run 1's checkpoints didn't carry a trustworthy optimizer state; cleanest to restart rather than resume into a still-collapsed model. |

  All other parameters (batch size 2, grad accumulation ×8, weight decay
  5e-4, `BCEWithLogitsLoss(pos_weight=1.0)`, `WeightedRandomSampler`, partial
  BN, eval freq 5) unchanged from Run 1.

- **Result**: AUC still pinned at ~0.50 through epoch 30, same exact
  80.88%/19.12% flip-flop as Run 1.
- **Interpretation**: since the LR fix changed nothing about the failure
  mode, the bug was not (purely) an LR/optimizer issue. Directly audited the
  data pipeline: labels are 100% consistent with folder names, sample frames
  from both classes are real, distinct, uncorrupted 224×224 images, and the
  transform code is standard, unmodified TSN logic — no pipeline bug found.
  **Working hypothesis**: MI on echo is primarily a *wall-motion /
  contractility* finding; a handful of sparsely-sampled *static* RGB frames
  likely don't carry enough discriminative signal for this
  backbone/head/dataset-size combination, independent of LR. This motivated
  switching to the Flow modality, which directly encodes motion.

### Run 3 — Flow, differential LR — **retired in favor of Run 4** (epoch 1 → 303)

- Logs (all in `LOGS/`): `train_flow_fixed_20260720_1625.log` (16:25 →
  crashed ~18:11), `train_flow_resume_20260720_1853.log` (resumed 18:53 →
  crashed epoch 256, ~00:47 on 2026-07-21), `train_flow_resume2_20260721.log`
  (resumed ~12:31 on 2026-07-21 after stopping `ollama.service` →
  deliberately stopped ~13:28 at epoch 285 to pick up the batch-size/
  checkpoint-selection/early-stopping changes), and
  `train_flow_resume3_20260721.log` (resumed ~13:28 with `--batch-size 8`,
  AUC-based `is_best`, and early stopping active → crashed epoch 303,
  ~13:57).
- **Parameters** (later resumes' changes noted inline):

  | Parameter | Value | Why |
  |---|---|---|
  | Modality | Flow | Two independent RGB runs (flat LR and differential LR) collapsed identically; MI is primarily a wall-motion/contractility finding, so optical flow (which directly encodes motion between frames) was tried as a modality more likely to carry the discriminative signal. |
  | Architecture | resnet101 | Unchanged from RGB runs — isolates modality as the only real variable when comparing against Run 1/2. |
  | Num segments | 5 | Unchanged — same reasoning as Run 1. |
  | Dropout | 0.5 (default) | Unchanged — same reasoning as Run 1. |
  | Consensus | avg (default) | Unchanged — same reasoning as Run 1. |
  | Epochs (target) | 400 | Unchanged — see "Why 400 epochs, not 200?" below. |
  | Batch size | 2 (effective 16 via ×8 grad accumulation) through epoch 285, then **8** (effective 16 via ×2 grad accumulation) from `resume3` onward | Switched up at 13:28 on 2026-07-21 — partial-BN freeze leaves exactly one trainable BatchNorm layer, and its running stats were being computed from micro-batches of only 2 samples regardless of accumulation. GPU headroom checked first: batch=2 used ~3.6GB of 16GB, plenty of room for 8 (confirmed ~7.6GB after the switch). |
  | Optimizer | Adam, differential LR — backbone `1e-4`, head `1e-3` | Carried over from the Run 2 fix — validated as sound once paired with a modality that actually carries signal. |
  | LR schedule | `CosineAnnealingLR(T_max=400, eta_min=1e-6)`, fast-forwarded on resume | Same schedule as Run 1/2; "fast-forwarded on resume" is the fix so a crash/resume doesn't re-inject a fresh high-LR pulse (Run 1's other bug). |
  | Weight decay | 5e-4 (default) | Unchanged — same reasoning as Run 1. |
  | Loss | `BCEWithLogitsLoss(pos_weight=1.0)` | Unchanged — same reasoning as Run 1; flagged as a lever if specificity plateaus. |
  | Sampler | `WeightedRandomSampler` (inverse class frequency) | Unchanged — same class-imbalance reasoning as Run 1. |
  | Partial BN | enabled (all BN frozen except first) | Unchanged — same reasoning as Run 1. |
  | Workers | 0 (default) | Unchanged. |
  | Eval / checkpoint freq | every 5 epochs (default) | Unchanged. |
  | Snapshot pref | `myrun_flow` | Namespaced so Flow checkpoints don't collide with the RGB runs' files. |
  | `is_best` metric | raw accuracy through epoch 285, then **validation AUC** from `resume3` onward | Closes known issue #2 — raw accuracy on an 81%-MI val set rewards majority-class-leaning checkpoints; `validate()` now returns `(top1.avg, auc_metric)` and `main()` tracks AUC. |
  | Early stopping | none through epoch 285, then `--early-stop-patience 60` from `resume3` onward | Stops training once val AUC hasn't produced a new best in 60 epochs — sized against this run's own noise (see "Batch size, checkpoint selection & early stopping" below). |
  | Resumed from (chain) | epoch 55 (after crash #1) → epoch 255 (after crash #2, ollama stopped) → epoch 285 (deliberate stop to apply the batch/AUC/early-stop changes) | Each resume restored optimizer state and fast-forwarded the LR scheduler. |

- **Result**: the model learned genuinely and kept improving well past
  epoch 150 — AUC 0.7638 (epoch 5) → 0.8402 (20) → 0.8554 (100) →
  0.8758 (195) → 0.8961 (200) → **0.9008 (epoch 240, peak so far)** → then
  oscillated in the high-0.88s/low-0.90s without a new peak through
  epoch 300 (0.8935 best seen in that later stretch). Latest full eval
  (epoch 300, default 0.5 threshold): Accuracy 83.09%, Sensitivity 92.23%,
  Specificity 69.23%, F1 0.8920. No overfitting observed — train/val loss
  tracked together throughout. Full curves in `training_curves.png`.
- **Crash #1 (epoch 58, ~18:11)**: `torch.AcceleratorError: CUDA error: the
  launch timed out and was terminated` (`cudaErrorLaunchTimeout`) at
  `target.cuda()` — a GPU-driver-level fault, not a code bug. `dmesg` showed
  no Xid errors; `nvidia-smi` showed the GPU healthy right after. Resumed
  cleanly from the epoch-55 checkpoint with the optimizer-state-restore fix
  in place, so the resume did not reset Adam momentum or the LR schedule.
- **Crash #2 (epoch 256, ~00:47 on 2026-07-21)**: identical
  `cudaErrorLaunchTimeout` at the identical line. Investigated further and
  found the likely cause: an `ollama serve` systemd service running
  independently of this project was sharing the same GPU and had loaded an
  ~8.1GB model onto `CUDA0` repeatedly, the last time only ~26 minutes before
  the crash — GPU contention/scheduling stalls between the two processes,
  not a hardware fault (`dmesg` still clean). **Resolution**:
  `ollama.service` was stopped (`sudo systemctl stop ollama.service`,
  confirmed inactive); training resumed ~12:31 from the epoch-255 checkpoint
  with the GPU no longer shared.
- **Crash #3 (epoch 303, ~13:57 on 2026-07-21)**: identical
  `cudaErrorLaunchTimeout` at the identical `target.cuda()` line — this time
  with `ollama.service` confirmed inactive throughout, which rules out ollama
  as the sole cause. Three crashes at three unrelated epochs (58, 256, 303)
  with the exact same CUDA error now look like a recurring GPU
  driver/scheduler-level fault rather than one specific contending process.
  Not resumed again — retired in favor of Run 4 (fresh restart) at the
  user's request. Latest checkpoint before retirement:
  `check_point/myrun_flow_flow_epoch_300_checkpoint.pth.tar`.

### Run 4 — Flow, differential LR + early stopping — **finished (early stopping, epoch 264)**

- Log: `LOGS/train_flow_es_20260721_1630.log`, first launched ~16:30 on
  2026-07-21 at `--batch-size 2`, then immediately restarted from scratch at
  ~16:35 with `--batch-size 8` (killed after only ~2 epochs, negligible loss)
  once batch=8 was confirmed as the setting to carry forward from Run 3
  rather than left as a follow-up.
- Started **from scratch** (no `--resume`), at the user's explicit request,
  to get a cleanly-trained set of weights under the now-fixed code path
  (AUC-based checkpoint selection, early stopping, batch=8) rather than
  continuing to patch resumes onto Run 3's history.
- **Parameters**:

  | Parameter | Value | Why |
  |---|---|---|
  | Modality | Flow | Same rationale as Run 3 — carries the motion signal RGB lacked. |
  | Architecture | resnet101 | Unchanged. |
  | Num segments | 5 | Unchanged. |
  | Dropout | 0.5 (default) | Unchanged. |
  | Consensus | avg (default) | Unchanged. |
  | Epochs (target) | 400 | Unchanged — safety ceiling; early stopping is meant to decide the actual stop point (see "Why 400 epochs" below). |
  | Batch size | 8 (effective 16 via ×2 grad accumulation) | Carried forward from Run 3's late fix — the one *unfrozen* BatchNorm layer needs more than 2 samples/step for stable running stats. Note the ceiling: `accumulation_steps = 16 // args.batch_size` breaks down for batch sizes that don't divide 16 evenly, and any batch size above 16 makes `accumulation_steps` round to 0 (a crash) — 8 is a good value, not "as high as possible." |
  | Optimizer | Adam, differential LR — backbone `1e-4`, head `1e-3` | Validated across Runs 2–3. |
  | LR schedule | `CosineAnnealingLR(T_max=400, eta_min=1e-6)` | Unchanged. |
  | Weight decay | 5e-4 (default) | Unchanged. |
  | Loss | `BCEWithLogitsLoss(pos_weight=1.0)` | Unchanged; still a no-op, still a candidate lever. |
  | Sampler | `WeightedRandomSampler` (inverse class frequency) | Unchanged. |
  | Partial BN | enabled (all BN frozen except first) | Unchanged. |
  | Workers | 0 (default) | Unchanged. |
  | Eval / checkpoint freq | every 5 epochs (default) | Unchanged. |
  | Snapshot pref | `myrun_flow_es` | New prefix — keeps Run 3's `myrun_flow_*` checkpoints intact for reference. |
  | `is_best` metric | validation AUC | Carried over from the Run 3 fix. |
  | Early stopping | `--early-stop-patience 60` (default) | Carried over from the Run 3 fix; sized against Run 3's own noise (see below). |
  | Resumed from | none — fresh ImageNet-pretrained weights | Clean baseline under the fixed code, rather than a resume chain with mixed batch-size/selection-metric history. |

- **Crash #4 (epoch 60, ~20:34 on 2026-07-21)**: same underlying fault as
  crashes #1–3, this time surfacing as `RuntimeError: cuDNN error:
  CUDNN_STATUS_EXECUTION_FAILED` inside `scaled_loss.backward()`, immediately
  followed by the same `cudaErrorLaunchTimeout`/`c10::AcceleratorError`.
  `nvidia-smi` shows this GPU (RTX 5060 Ti, driver 595.71.05) is also driving
  the desktop session. **Root cause confirmed 2026-07-22** (was deferred
  until this run finished per user decision, 2026-07-21): every crash is
  Xid 8, the driver's RC watchdog killing the training process after a
  fixed 7-second no-yield limit, which only applies because this GPU has an
  active display attached — see "Next Training" §0 for the full
  `journalctl` evidence and the recommended fix.
- **Auto-resume wrapper** (added 2026-07-21, after crash #4):
  `autorun_flow_es.sh` (project root) looped running Run 4, automatically
  resuming from the latest `myrun_flow_es_flow_epoch_N_checkpoint.pth.tar`
  whenever the process died non-zero, stopping only on a clean exit. It ran
  for the rest of the training, unattended, through 6 more identical crashes
  (crashes #5–#10, all the same `cudaErrorLaunchTimeout`, resuming each time
  from the latest checkpoint — epoch 60, 60, 75, 100, 135, 165, then 205 for
  the final successful attempt — no periodicity, roughly 30–75 min apart).
  **Ten total crashes of this kind across Runs 3–4**, zero data loss or
  manual intervention needed once the wrapper was in place.
- **Final result**: early stopping fired at **epoch 264** (val AUC hadn't
  improved in 60 epochs). **Best AUC 0.8987 @ ~epoch 195**
  (`check_point/myrun_flow_es_flow_model_best.pth.tar`, saved 2026-07-22
  00:28) — essentially matching Run 3's peak (0.9008 @ epoch 240) but
  reached ~45 epochs earlier and selected/stopped automatically rather than
  by manual inspection. AUC hovered in the 0.88–0.90 band from epoch ~135
  onward without a clear further upward trend, consistent with early
  stopping firing at a reasonable point rather than cutting off real
  progress.

### Run 5 — `overfit_run` — testing shorter early-stop-patience — **finished (early stopping, epoch 235)**

- **Motivation**: queued item 3 from Run 4's writeup — val AUC plateaued by
  ~epoch 120–135 in Run 4, so a shorter `--early-stop-patience` might reach
  the same result with less wall-clock time/crash exposure. Fresh restart
  (no `--resume`), identical to Run 4's command except
  `--snapshot_pref overfit_run --early-stop-patience 40` (vs. Run 4's
  default 60). Wrapped in `autorun_overfit_run.sh` (same auto-resume
  pattern as Run 4's `autorun_flow_es.sh`).
- **Crashes**: 8 (attempts 1–8 all died with the same `cudaErrorLaunchTimeout`/
  Xid 8 signature as every prior crash; attempt 9 finished cleanly) — running
  total across Runs 3–5 is now **18** occurrences of this identical crash,
  all still attributable to the confirmed GPU/display root cause (see "Next
  Training" §0), none code- or data-related. Second consecutive clean,
  unattended finish via the auto-resume wrapper pattern.
- **Result**: early stopping fired at epoch 235. Best checkpoint: val AUC
  **0.8803 @ epoch ~185**. Held-out test AUC (same `--test-list` procedure
  as Run 4): **0.8413** — a ~3.9-point val→test drop, notably larger than
  Run 4's ~1.6-point drop, and both val and test AUC are lower in absolute
  terms than Run 4 (0.8987 val / 0.8823 test). Test-set ROC saved to
  `real_roc_curve_test_overfit_run.png` (the shared `real_roc_curve_test.png`
  name from Run 4 was briefly overwritten by this run's eval before being
  regenerated from Run 4's checkpoint — fixed the underlying bug: test ROC
  filenames now include `--snapshot_pref`, so this can't recur).
- **Honest interpretation — this is NOT a clean A/B test of patience.**
  `main_tsn.py` sets no random seed anywhere (`torch.manual_seed`,
  `np.random.seed`, etc. are all absent) — every fresh run gets different
  head-init weights (`new_fc`'s `normal(std=0.001)` init) and different
  `WeightedRandomSampler` shuffling. Run 4 and `overfit_run` are two
  independent stochastic realizations, not two identical runs that only
  differ by patience. The worse result here could be caused by the shorter
  patience, by ordinary run-to-run variance, or both — **it cannot be
  disentangled with a single run per setting.** What *is* solid: `overfit_run`
  did finish faster in epoch-count (235 vs. 264) as predicted, and the
  auto-resume wrapper pattern is now validated twice in a row for
  unattended multi-crash recovery. What's *not* solid: whether patience=40
  is actually a good idea — Run 4 remains the better checkpoint by every
  metric, so it stays the reported result, not this one.
- **Process learning**: if patience tuning (or any other single-hyperparameter
  comparison) matters enough to revisit, add a fixed seed to `main_tsn.py`
  first — otherwise every "which setting is better" comparison is confounded
  by unseeded randomness and not trustworthy on an n=1 basis.

### Run 6 — RGB, seed 42, frozen-backbone diagnostic then standard recipe to completion — **collapsed, 4th independent confirmation** (2026-07-25)

- **Motivation**: apply the paper-readiness seeded-repeat infrastructure
  (§"Paper-readiness work" below) to RGB too, and settle whether Runs 1–2's
  collapse-to-constant-predictor was an LR/optimizer artifact or a genuine
  lack of signal in static frames. All outputs moved to `RGB/` (own
  `check_point/`, `LOGS/`) so they don't mix with the Flow campaign's files;
  `RGB/autorun_seeded.sh` reuses the same auto-resume wrapper pattern,
  parameterized by modality and an optional `--freeze-backbone` diagnostic flag.
- **Attempt A — unfrozen, seed 42, same differential-LR recipe as Run 2**:
  collapsed identically to Runs 1–2 (~0.50 AUC). Killed immediately on user
  instruction ("stop now because the auc is way too low") — matched the
  already-known failure mode, not a new bug.
- **Attempt B — `--freeze-backbone` diagnostic** (new `opts.py`/`main_tsn.py`
  flag: `requires_grad=False` on all backbone params, single-param-group
  optimizer training only `new_fc`): rationale was to distinguish "fine-tuning
  destroys the pretrained ImageNet features" (fixable) from "static echo
  frames genuinely lack discriminative signal for MI vs. Normal" (not
  fixable by any optimizer setting). Result: val AUC showed an initial bump to
  **0.583** by epoch 5, then decayed back down through 0.5505 → 0.532 → 0.5073
  → 0.50 → 0.5185 over the next 5 evals (epoch 30) — a real but transient
  signal that did not hold, not a fix. Cancelled per user instruction once the
  decay-to-baseline trend was unambiguous across 6 evaluations. Logs/checkpoints
  archived in `RGB/LOGS/frozen_backbone_attempt/` and
  `RGB/check_point/frozen_backbone_attempt/`.
- **Attempt C — standard non-frozen differential-LR recipe, run to completion**
  (user's explicit request for "a raw one... a checkpoint for only rgb"):
  same recipe as Run 2 (backbone `1e-4`, head `1e-3`, `--early-stop-patience 60`),
  seed 42, run uninterrupted this time. Ran 79 epochs before early stopping.
  Train loss sat at ~0.693 (≈ ln 2, i.e. the BCE loss value of a coin-flip
  predictor) for essentially the entire run — the model never found a
  gradient signal to descend, not even enough to overfit the training set.
  Best val AUC **0.5152** at epoch 20; every subsequent eval (epochs 25–79)
  flat-lined at exactly **0.5000** until patience (60 epochs without
  improvement) fired. Held-out test AUC on the epoch-20 checkpoint:
  **0.5051** (`predictions_test_seeded42rgb.csv`,
  `real_roc_curve_test_seeded42rgb.png`) — a coin flip, both threshold choices
  degenerate (default 0.5 threshold predicts every case as Normal; the
  "optimal" Youden's-J threshold of 0.4987 recovers only 4/392 MI cases).
- **Interpretation — this is now a 4-for-4 result, not a fluke**: flat LR
  (Run 1), differential LR (Run 2), frozen backbone (Attempt B), and
  differential LR run to full completion with early stopping (Attempt C) all
  independently collapse to ~0.50–0.52 AUC. The frozen-backbone diagnostic
  was the strongest test available for "is fine-tuning the problem" — freezing
  the backbone removes fine-tuning from the picture entirely, and it still
  collapsed. Combined with the fact that training loss itself never leaves
  the coin-flip value (unlike Flow, which trains to a low training loss and
  only shows val/test generalization gaps — see overfitting discussion
  below), the most likely explanation is that **static, sparsely-sampled RGB
  frames do not carry enough discriminative signal for MI vs. Normal in this
  dataset**, consistent with MI being fundamentally a *wall-motion*
  (temporal/kinetic) finding rather than a static-appearance one. This is not
  100% provable without exhausting every possible architecture/LR/augmentation
  combination, but four independent, methodologically distinct attempts
  failing identically is strong enough evidence to stop chasing an RGB fix and
  report it as a negative result — itself a useful finding for a paper (motion
  information, not appearance, is what's discriminative in this task), and
  the reason Flow is the reported modality throughout this report.
- **Not attempted**: RGB+Flow fusion (`two_stream_fusion.py`, written but not
  executed) remains explicitly out of scope until/unless revisited — fusing a
  signal-free stream with Flow isn't expected to help and wasn't tested this
  session.
- **CORRECTION (see Run 7 below, 2026-07-25)**: the "no signal in static RGB
  frames" conclusion above was wrong. All four attempts here used a backbone
  LR of `1e-4` (or froze it entirely) — none tried a *lower* fine-tuning LR.
  RGB turns out to need a backbone LR roughly 100x lower than Flow's to
  fine-tune without destroying the pretrained features faster than the head
  can learn from them; at that LR it reaches ~0.84 test AUC. The 4-for-4
  "collapse" streak was real, but all four points sat on the same wrong side
  of the actual LR-sensitivity curve — freezing the backbone (Attempt B)
  looked like the strongest possible test of "is fine-tuning destructive",
  but it only tests the two extremes (full fine-tuning at 1e-4, or none), not
  gentler fine-tuning in between, which is where the signal was.

### Run 7 — RGB, `--lr 0.00001` (100x lower backbone LR) — **recovers real signal, ~0.84 test AUC** (2026-07-25)

- **Motivation**: Run 6 exhausted the LR-as-fine-tuning-destroyer hypothesis
  only at the high end (differential LR at the Flow-tuned magnitude, and the
  zero-fine-tuning extreme of a fully frozen backbone). The untested middle
  ground — fine-tuning the backbone, but far more gently than Flow needs — was
  tried next: `--lr 0.00001` (i.e. backbone `1e-6`, head `1e-5`, vs. Run 6's
  backbone `1e-4`, head `1e-3`), same architecture/sampler/loss/early-stop
  patience otherwise. `autorun_seeded.sh` gained a 4th optional arg for this
  (`<seed> <modality> <freeze> <lr>`), with a non-default LR getting its own
  `snapshot_pref` suffix (`_lr0.00001`) so it can't collide with or resume
  from Run 6's checkpoints.
- **Result — night and day versus every prior RGB attempt**:

  | Seed | Peak val AUC (epoch) | Test AUC |
  |---|---|---|
  | 42 | 0.8093 (epoch 110) | 0.8409 |
  | 2026 | 0.8135 (epoch ~145) | 0.8454 |
  | 123 | 0.8070 (epoch ~150) | 0.8245 |

  **Mean ± std test AUC: 0.8369 ± 0.0110 (n=3)** — all 3 seeds land within
  ~2 points of each other, confirming this is a real, reproducible effect
  and not a lucky seed. Train loss also behaves completely differently from
  Run 6: it descends steadily (unlike Run 6's loss, which sat pinned at the
  ln(2) coin-flip value for its entire run), confirming this is genuine
  learning, not another flavor of collapse. Seed 123's test-set evaluation
  is also the first run to use the leak-free threshold-selection fix (see
  below) live: its log shows `"Using fixed threshold 0.9995 (selected on
  Validation) instead of this split's own Youden's J threshold (0.9991)"`.
- **Operational note**: seeds 123 and 2026 were initially launched
  concurrently and fought over the single GPU (seed 123 OOM-crash-looped 19
  times against seed 2026's ~11GB footprint before either could make
  progress — two full single-stream RGB runs at batch-size 8 don't
  comfortably co-reside in 16GB). Fixed by killing
  seed 123's wrapper (no checkpoint progress lost — it never got past epoch 0
  in any attempt) and staggering: seed 2026 ran alone to completion, then
  seed 123 was relaunched alone. Take-away for future campaigns: **don't
  launch more than one RGB/Flow training job concurrently on this GPU** —
  ~11GB per job leaves no headroom for a second.
- **Interpretation**: RGB does carry real MI-vs-Normal signal after all —
  the four "collapse" results in Run 6 were an LR-magnitude problem specific
  to how sensitive a pretrained ImageNet backbone is to fine-tuning on a
  small, imbalanced, single-frame-per-segment dataset, not a fundamental lack
  of appearance-level signal. Flow (~0.87 mean test AUC) still leads RGB
  (~0.84) as a single modality, consistent with wall-motion being a stronger
  cue than static appearance, but the gap is narrower than previously
  believed, and RGB is no longer a dead end for the paper — it's now a
  legitimate second modality worth reporting alongside Flow. **Update (Run
  8)**: fusing the two via feature concatenation was tried and does not beat
  Flow alone (0.8488 ± 0.0149 vs. Flow's 0.8684 ± 0.0093) — RGB's real but
  weaker signal doesn't compose for free with Flow's; see Run 8 for the full
  result and why.
- **Next**: RGB+Flow fusion (`two_stream_fusion.py`) is no longer blocked by
  "fusing a signal-free stream" — see its own section below. The 3-seed
  RGB campaign at `--lr 0.00001` is complete; no further RGB-only reruns are
  planned.

### Run 8 — RGB+Flow two-stream fusion (2026-07-26/27, complete)

First real training on `two_stream_fusion.py` (see its own section below for
the training loop itself). Same seeded N=3 methodology as Runs 4–7: 3 seeds,
mean±std as the headline number. All 3 finished cleanly via
`FUSION/autorun_fusion.sh` (seed 123 and 2026 chained sequentially — not
concurrently — after the RGB campaign's GPU-contention incident in Run 7
showed two training jobs don't fit together in 16GB; fusion alone already
uses ~12.2–12.7GB).

| Seed | Best val AUC | Test AUC |
|---|---|---|
| 42 | 0.8333 (epoch 20) | 0.8569 |
| 123 | 0.8386 | 0.8316 |
| 2026 | 0.8480 | 0.8580 |

**Mean ± std test AUC: 0.8488 ± 0.0149 (n=3)**. Training curves for all 3
seeds (`documentation/training_curves_fusion_seed{42,123,2026}.png`) show the
identical mild-overfitting/calibration-drift pattern seen in every other run
in this project — train loss decays to ~0.04–0.12, validation loss dips
early then climbs back up to 0.85–1.1 by the time training stops, while
validation AUC stays flat in a tight 0.80–0.85 band throughout regardless.
Confirms the pattern generalizes to the fusion architecture too, not just
either single-modality backbone.

**Final comparison against the single-modality results**:

| Model | Test AUC (mean ± std, n=3) |
|---|---|
| Flow alone | **0.8684 ± 0.0093** |
| RGB+Flow fusion | 0.8488 ± 0.0149 |
| RGB alone | 0.8369 ± 0.0110 |

**Honest conclusion: simple feature-concatenation fusion does not beat Flow
alone.** Fusion's mean (0.8488) sits below Flow's mean-minus-one-std lower
bound (0.8684 − 0.0093 = 0.8591), and fusion's own variance (± 0.0149, the
widest of the three) means its range overlaps comfortably with RGB alone's
range but only marginally reaches into Flow's. Fusion is a real, modest
improvement over RGB alone, but adding RGB's weaker signal via naive
feature-concatenation does not help Flow — if anything it drags the combined
result slightly below Flow-only performance, likely because concatenating a
noisier/lower-AUC feature vector gives the shared fusion head a
harder optimization problem without adding information Flow didn't already
have access to for this task. **For a paper, Flow alone remains the reported
best single-model result**; fusion is worth reporting as a legitimate
negative result (early appearance-motion fusion attempts, non-improving) in
a limitations/future-work discussion, not as the headline number. A gated/
attention-based fusion (rather than flat concatenation) or fusion at the
decision level (averaging calibrated probabilities rather than concatenating
features) would be the natural next experiments if this is revisited, but
neither is built or planned as of this writing.

- **Plotting compatibility fix (2026-07-26)**: `plot_training_curves.py` was
  written entirely against `main_tsn.py`'s log format (`"Prec@1 X Prec@5 Y"`,
  one metric label per line) and didn't parse `two_stream_fusion.py`'s
  logs at all (different accuracy label `"Acc"` instead of `"Prec@1"`, and
  all four sens/spec/acc/f1 fields crammed onto one abbreviated line instead
  of one per line) — worse, fusion's `validate()` never prints a bare
  epoch-number marker line the way `main_tsn.py`'s `save_checkpoint()` does,
  which is what the old parser relied on to know an eval block was complete
  and which epoch it belonged to. Generalized `TRAIN_RE`/`TEST_RESULTS_RE` to
  accept both label styles, added a `FIELD_INLINE_RE` fallback for the
  crammed-line format, and — since there's no real epoch marker for fusion
  logs — synthesize the epoch number as `eval_freq * (position in eval
  order)` the moment the optimal-threshold line is parsed (fusion's last
  useful line per eval block). Verified against seed 42's log (16 evals,
  epochs 5–80, matching the known eval-freq-5 spacing exactly) before
  trusting the resulting plot. `two_stream_fusion.py` itself was not
  changed — this was a read-only tool fix, not a training-script fix, to
  avoid touching code with two long runs about to depend on it.

### Threshold-selection leakage fix (2026-07-25)

**Bug found**: every "Optimal Threshold" reported anywhere in this document
(Runs 1–7, all Flow/RGB results) was computed via Youden's J on the **held-out
test set's own ROC curve** — `main_tsn.py`'s `validate()` only ever ran once
per `--evaluate` invocation (on whichever loader was passed), so the threshold
that maximized TPR−FPR was picked using the exact data it was then scored
against. This doesn't affect the reported **AUC** (threshold-independent), but
it does inflate/bias the "Optimal Threshold" accuracy/sensitivity/specificity/
F1 numbers — a threshold chosen in hindsight on the test set isn't the number
a deployed model would actually achieve with a threshold fixed in advance.

**Fix**: `main_tsn.py`'s `validate()` now accepts a `fixed_threshold` param.
When `--evaluate --test-list` is used, `main()` first runs `validate()` on the
**validation** set (no test-set access) to get its Youden's-J threshold, then
passes that threshold into the **test**-set `validate()` call via
`fixed_threshold` — the reported "Optimal Threshold" metrics on test now come
from a threshold selected entirely on data the model's decision boundary was
never scored against. Same fix mirrored in the new `two_stream_fusion.py`
training loop (see below) from the start.

**Not yet done**: none of the previously-reported "Optimal Threshold" numbers
in Runs 1–7 have been recomputed with this fix — they were all measured
before the fix landed. Re-running `--evaluate --test-list ... --resume
<checkpoint>` for each already-finished run's best checkpoint (fast, no
retraining) would give corrected numbers; AUC and the default-0.5-threshold
numbers in this report remain valid as-is, only the "Optimal Threshold" rows
are affected.

### RGB+Flow fusion training loop (2026-07-25)

`two_stream_fusion.py`'s dataset/model building blocks (written earlier this
session, not executed) now have a full training loop appended: differential
LR across 3 param groups (RGB backbone, Flow backbone, fusion head — each
stream's own unused `new_fc` head, bypassed by `return_features=True`, is
correctly excluded from the optimizer), checkpointing, early stopping, and
`--test-list` evaluation with the same leak-free threshold selection as the
fix above. Backbone LR defaults (RGB `1e-6`, Flow `1e-4`) are set from the
now-proven per-modality magnitudes (Run 7 for RGB, Run 4 for Flow) rather than
guessed — the fusion head (freshly initialized, never trained before) gets
its own `--head-lr` (default `1e-4`).

Verified before any real training run: model construction, a real forward
pass through `build_dataloaders()`'s train loader (shapes: RGB `(B,15,224,224)`,
Flow `(B,50,224,224)`, output `(B,1)`), loss computation, backward pass, and
optimizer param-group coverage (312 RGB backbone + 312 Flow backbone + 6
fusion-head params; the 12 params in the two dead `new_fc` heads correctly
uncovered) — all via `test_two_stream_fusion.py`, a small assert-based smoke
test (not a training run). `FUSION/autorun_fusion.sh` (mirroring
`RGB/autorun_seeded.sh`'s auto-resume + final `--test-list` eval pattern) was
added and used to launch the first real training run — see Run 8 above for
results.

### Run 9 — Checkpoint/early-stop criterion switched to val loss for RGB & fusion (2026-07-28), validated with a fresh RGB seed-7 run

- **Motivation**: re-reading the seeded RGB (Run 7) and fusion (Run 8)
  training-curve plots surfaced the same pattern already documented in
  "Paper-readiness work" items 7–8 (train loss keeps falling while validation
  loss visibly climbs, even though validation AUC stays flat and stable) —
  but at the time, checkpoint selection and early stopping for **every**
  modality, including RGB and fusion, were still keyed on validation AUC.
  AUC being rank-only and confidence-blind meant that divergence was
  invisible to the very mechanism meant to catch overfitting automatically —
  training (and checkpoint selection) simply never noticed the model's
  calibration was getting worse, because it wasn't asked to. Flow's own
  curves do **not** show this divergence (val loss tracks val AUC
  reasonably throughout Run 4 and the seeded Flow campaign), so it was
  deliberately left unchanged rather than "fixed" along with RGB/fusion —
  there's no problem to solve there, and AUC-based selection already has the
  longer, proven track record for it (0.8684 ± 0.0093, n=3).
- **Code changes** (see `ARCHITECTURE.md` → "Checkpointing and model
  selection" for the full mechanics):
  - `main_tsn.py`: `is_best`/early-stopping now branches on
    `args.modality` — RGB uses `val_loss < best_val_loss`; Flow (and
    RGBDiff) keep the original `auc > best_prec1`. `validate()` now returns
    a 4th value, `losses.avg`, so the training loop can read validation loss
    without a second pass over the val set. `best_val_loss` is initialized
    to `float('inf')` (not `0`), since `0` would make the very first
    validation loss — always `> 0` — unable to ever register as an
    improvement.
  - `--early-stop-patience` is now **20 for RGB, still 60 for Flow** — set
    at the call site (training recipes below, and `RGB/autorun_seeded.sh`),
    not in `opts.py`'s shared CLI default, since both modalities already
    pass this flag explicitly.
  - `two_stream_fusion.py`: switched **unconditionally** to the val-loss
    criterion (no `--modality` flag to branch on — it's one fixed
    architecture, and its curves show the same divergence RGB's do,
    unsurprising since it includes an RGB stream), and its own argparser's
    `--early-stop-patience` default lowered from 60 to 20.
  - `RGB/autorun_seeded.sh`: added a modality-conditional `PATIENCE`
    variable (`20` for RGB, `60` otherwise). **This was a necessary second
    fix, not a cosmetic one** — the wrapper script previously hardcoded
    `--early-stop-patience 60` for every invocation regardless of modality,
    so launching an RGB run *through this wrapper* (the actual way every
    RGB campaign in this report has been launched) would have silently
    reverted RGB back to a 60-epoch patience even with `main_tsn.py` itself
    already fixed. Any wrapper script that hardcodes a value for a flag the
    underlying script also defaults is a second place a fix like this has to
    land.
- **Verification run**: rather than trusting the code change on inspection
  alone, launched a fresh RGB run (seed 7, previously unused — seeds
  42/123/2026 from Run 7's campaign were left untouched) via
  `RGB/autorun_seeded.sh 7 RGB no 0.00001`, to exercise the new code path
  end-to-end, including through the just-fixed wrapper script.
  - Confirmed via `ps`/`pgrep` immediately after launch that the spawned
    `main_tsn.py` process's actual command line carried
    `--early-stop-patience 20` — i.e. the wrapper fix took effect, not just
    the direct-invocation code path.
  - **Result**: early stopping fired after 20 epochs with no new best
    validation loss (best val loss **0.46091**, val AUC **0.7780** at that
    point). Held-out test AUC **0.8129**; at the validation-derived optimal
    threshold (0.6360): accuracy 0.767, sensitivity 0.786, specificity
    0.657 (default-0.5-threshold: accuracy 0.828, sensitivity 0.888,
    specificity 0.478).
  - **Interpretation**: this is a single new seed, not a replacement for
    Run 7's 3-seed campaign (mean 0.8369 ± 0.0110) — seed 7's 0.8129 sits a
    little below that range, but a single seed is not a trustworthy point
    estimate on its own either way (the same inter-seed variance discussion
    as "Paper-readiness work" item 6 applies here just as much). The run's
    actual purpose was to confirm the new val-loss-based selection/patience
    path executes correctly end-to-end — correct flag passed through the
    wrapper, early stopping fires at a sensible point (not absurdly early or
    never), test eval runs cleanly — which it did. It is **not** intended
    as, and should not be read as, a new headline RGB number.
- **Open follow-up**: Run 7's reported RGB number (0.8369 ± 0.0110, n=3) and
  Run 8's fusion number (0.8488 ± 0.0149, n=3) were both trained under the
  **old** AUC-based selection/60-epoch-patience behavior — they remain the
  numbers to cite for now, but are not a clean comparison against anything
  trained under the new criterion. See "Next Training — Changes To Make"
  below for whether/when to rerun those two campaigns under the new
  criterion before treating either as final for a paper.

### Paper-readiness work (2026-07-23)

Closing the gap between "a model that got 0.88 once" and a result defensible
in a paper. None of this required new training except item 5 below (see
`../.claude/plans/cheeky-weaving-nova.md` for the full prioritized plan this
followed).

1. **Seed control added** (`opts.py` `--seed`, default 42; `main_tsn.py`
   seeds `random`, `numpy`, and `torch`/`torch.cuda` at the very start of
   `main()`, before the model/sampler are built). Closes the previously
   queued item 4 below. Deliberately did **not** set
   `cudnn.deterministic=True` — that costs real wall-clock for bit-exact
   reproducibility nobody needs here; seeding init + sampler order is what
   makes a "mean ± std across seeds" claim meaningful.
2. **Clean per-video test-set prediction dump**: `validate()` now writes
   `predictions_test_<snapshot_pref>.csv` (`video_path,label,score`) whenever
   `split_name == 'Test'`, built by zipping the in-memory `all_scores`/
   `all_target` against `args.test_list`'s line order (safe — `test_loader`
   uses `shuffle=False`). The old `accuracy_valid()` log
   (`final/f_output_lable_test.txt`) was append-only across every run/epoch
   ever executed and stored thresholded predictions, not raw scores — left
   as-is, not fixed, since the new CSV supersedes it for analysis purposes.
   Re-ran `--evaluate --test-list` once on Run 4's best checkpoint to
   generate `predictions_test_myrun_flow_es.csv` — verified 459 rows (matches
   `wc -l mimic_test_list.txt`), label counts match the list file exactly
   (67 Normal / 392 MI), and recomputed AUC (0.8823) matches Run 4's reported
   number exactly.
3. **Bootstrap CI, AUPRC, calibration** (new `analyze_predictions.py`, plain
   numpy + sklearn, no new dependency): on Run 4's test predictions —
   **AUC 0.8823, 95% bootstrap CI [0.8468, 0.9141]** (5000 resamples);
   **AUPRC (average precision) 0.9787**; **Brier score 0.1166**. Figure at
   `documentation/pr_calibration_test_myrun_flow_es.png`. The CI is the
   number that should headline any paper claim, not the bare point estimate.
4. **Non-deep-learning baseline** (new `flow_baseline.py`, CPU-only,
   ~seconds to run): per-video summary stats (mean/std/max flow magnitude,
   fraction of pixels with non-trivial motion) over 5 evenly-spaced frames,
   fed to a logistic regression (`C` swept on val, `class_weight='balanced'`).
   **Baseline test AUC 0.6246, 95% CI [0.5480, 0.7003]** — well below and
   **non-overlapping** with the deep model's CI. This is meaningful, not a
   token comparison: it shows the deep model is capturing real spatial/
   temporal pattern (likely the location and shape of wall-motion
   abnormality), not just gross motion quantity — directly substantiates the
   "flow encodes signal RGB lacks, and TSN adds value beyond flow magnitude
   alone" narrative.
5. **Grad-CAM interpretability** (new `grad_cam.py`, inference-only): hooks
   `base_model.layer4` (forward + full backward hook) — a genuine per-segment
   spatial feature map, since `TSN_HMCQU.forward()` reshapes to
   `(-1, sample_len) + HW` and runs each of the 5 segments through the
   backbone independently before any averaging/consensus. Backward run
   directly from the single logit (no softmax/target-class selection needed,
   `num_class=1`). One TP/TN/FP/FN example picked from item 2's CSV at the
   existing Youden's-J threshold (0.7685), heatmaps overlaid on the paired
   RGB frame (flow x/y grayscale alone isn't visually interpretable) at
   `documentation/gradcam_{TP,TN,FP,FN}.png`. Visually confirmed the TP
   example's attention concentrates over the ventricular cavity/wall region,
   not background/border artifacts — reasonable face validity for a
   wall-motion-abnormality task.
6. **Seeded N=3 repeat training campaign — finished 2026-07-24.** Run 4's
   exact hyperparameters, reused via a new `autorun_seeded.sh <seed>`
   (parameterized version of `autorun_flow_es.sh`), run back-to-back for
   seeds 42, 123, 2026 (`run_seeded_campaign.sh`), each followed automatically
   by its own `--test-list` evaluation. This was the one GPU-expensive item
   (~1 day/run, ~20 hours total) — everything else above was free of new
   training. Rationale: Run 4 and Run 5 (`overfit_run`) already showed that
   without a seed, "run A vs. run B" isn't trustworthy; N=3 is the minimum
   that yields a non-degenerate std and answers "was Run 4 typical or lucky."

   | Seed | Best epoch | Test AUC | 95% bootstrap CI | Crashes |
   |---|---|---|---|---|
   | 42 | 200 | 0.8761 | [0.8399, 0.9092] | 0 |
   | 123 | 155 | 0.8710 | [0.8326, 0.9066] | 0 |
   | 2026 | 245 | 0.8581 | [0.8173, 0.8961] | 0 |

   **Test AUC: mean 0.8684, std 0.0093 (n=3, sample std)** — this is the
   paper's headline number, not any single run's point estimate. For
   context, Run 4's unseeded 0.8823 sits about 1.5 std above this mean,
   i.e. on the high end but not an outlier — every seeded run's own
   bootstrap CI comfortably contains it (e.g. seed 42's CI upper bound is
   0.9092). Read together: the model reliably lands in the **high-0.85 to
   high-0.87 AUC band** on this held-out test set across independent
   seeds, and Run 4's originally-reported 0.8823 is a genuine, consistent
   (if slightly favorable) draw from that same distribution — not a fluke.
   Notably, **zero crashes** occurred across all three ~200-260-epoch runs
   (vs. 6 in Run 4, 8 in Run 5) — **confirmed 2026-07-24 as the GPU/display
   fix actually taking effect, not luck**: the campaign ran with the
   machine fully headless over remote/Tailscale SSH, HDMI physically
   unplugged from the NVIDIA GPU. `nvidia-smi -q` now reports
   `Display Active: Disabled`, and `journalctl -k` shows **zero** Xid/RC
   watchdog entries across the full ~20-hour campaign — the RC watchdog's
   precondition (an active display on this GPU) is structurally gone, not
   just statistically absent this time. See "Next Training" §0, now marked
   fully resolved.

   ### Seeding methodology and inter-seed variance — for the paper's Methods/Discussion

   **What seeding controls.** Three sources of run-to-run stochasticity exist
   in this pipeline: (1) initialization of the classification head's first
   layer (`new_fc[0]`, `normal(mean=0, std=0.001)`); (2) the draw order of
   `WeightedRandomSampler`, which oversamples the minority (Normal) class to
   balance each training batch; and (3) cuDNN's runtime selection of
   convolution algorithms, which is left non-deterministic by design. Seeds
   42, 123, and 2026 were passed via a `--seed` argument that calls
   `random.seed()`, `np.random.seed()`, `torch.manual_seed()`, and
   `torch.cuda.manual_seed_all()` once at the start of `main()`, before the
   model or sampler are constructed — this fixes sources (1) and (2)
   deterministically for a given seed value, while (3) is deliberately left
   unconstrained (`torch.backends.cudnn.deterministic` was not set), trading
   bit-exact reproducibility for the ~10–20% training-speed cost that
   enforcing it would otherwise incur. The numeric seed values themselves are
   arbitrary (42, 123, and the current year were chosen only for mutual
   distinctness, not for any property of the data or model) — reproducibility
   requires only that each run's seed differs from the others', not that the
   seeds hold any particular meaning.

   **Why three seeded runs of the identical configuration converge to
   different final models.** Training a deep, non-convex network is
   equivalent to a stochastic search over a high-dimensional, non-convex loss
   surface with many local optima of varying quality. Fixing hyperparameters
   while varying only the random seed changes the optimization trajectory in
   three concrete ways: (i) a different head initialization places the
   optimizer at a different starting point on that surface, with no guarantee
   two starting points converge to equivalent optima; (ii) a different
   sampling order changes which examples co-occur in a mini-batch at each
   step, altering the realized gradient at every update, an effect amplified
   here by gradient accumulation over a small effective batch (16) applied to
   an imbalanced, moderately small cohort (984 patients); and (iii) because
   checkpoint selection and early stopping both key off validation AUC, and
   validation AUC is itself a noisy statistic on a small held-out set (146
   patients / 408 clips), the specific epoch each run identifies as "best"
   is path-dependent — the three runs' best epochs (200, 155, 245) and total
   training lengths before early stopping (260, 215, 305 epochs) differ
   accordingly. None of this indicates instability in the usual pejorative
   sense; it is the expected behavior of stochastic non-convex optimization,
   and is precisely the reason a single training run cannot be treated as a
   point estimate of a model class's performance without a variance measure
   attached.

   **Interpreting the observed spread.** The three seeded runs produced test
   AUCs of 0.8761, 0.8710, and 0.8581 — mean 0.8684, sample standard
   deviation 0.0093, a range of only 1.8 AUC points. Relative to each
   individual run's own bootstrap sampling uncertainty (95% CIs roughly 0.06–
   0.07 points wide, e.g. seed 42's [0.8399, 0.9092]), the between-seed
   spread is smaller than the within-run sampling noise on this 459-video
   test set — i.e. the three independent optimization runs are statistically
   indistinguishable from draws of the same underlying model quality, not
   evidence of a fragile or seed-sensitive training procedure. This
   licenses reporting a single pooled estimate (**0.8684 ± 0.0093, n=3**) as
   the model's expected held-out performance, with Run 4's originally-
   reported 0.8823 correctly understood as one plausible realization from
   this same distribution rather than a separately-superior result.

7. **Training-curve plots for the seeded campaign, and a plotting bug found
   along the way.** `plot_training_curves.py`'s regex for validation
   loss/accuracy only matched the literal string `"Testing Results:"`, which
   `validate()` stopped printing on 2026-07-22 (changed to
   `"{split_name} Results:"` for the `--test-list` work) — so **every log
   since then (Run 5, and all three seeded runs) silently had no val
   loss/accuracy plotted**, only AUC and sens/spec (different regexes,
   unaffected). Run 4's plot was fine since its logs predate the change.
   Fixed the regex (`\w+ Results:`) and generated
   `documentation/training_curves_seeded{42,123,2026}.png`.

   Reading them: **the same mild-overfitting/calibration-drift pattern seen
   in Run 4 reproduces independently in all three seeded runs** — train loss
   monotonically decreases to ~0.22–0.30 and train accuracy climbs to
   ~88–91%, while validation loss stays noisy/flat in the 0.35–0.45 band
   (seed 123's validation loss and accuracy both trend mildly *worse* over
   its last ~60 epochs even as train keeps improving — the clearest single
   instance of the pattern) — but **validation AUC stays flat and stable
   around 0.85–0.90 in every run**, never tracking the loss/accuracy
   divergence. This is now confirmed across 4 independent runs (Run 4 plus
   3 seeds), not a one-off: the model's rank-ordering (AUC) is solid and
   reproducible; its raw probability calibration drifts mildly late in
   training, consistent with the mechanism already documented (BCE penalizes
   calibration, AUC only cares about ranking). No sign of anything more
   serious (no collapse, no runaway train/val gap, no AUC degradation) —
   this is the ordinary, previously-diagnosed mild overfitting, not a new or
   worse problem. Early stopping (patience 60) fired at reasonable, plateau-
   consistent points in all three runs (epochs 260, 215, 305), each roughly
   60 epochs past that run's own AUC peak, exactly as designed.

8. **Training-curve plots for the RGB `--lr 0.00001` seeded campaign (Run 7,
   2026-07-26)**: generated the same way, at
   `documentation/training_curves_rgb_seeded{42,123,2026}.png`. The pattern
   here is the same mechanism as Flow's but considerably more pronounced:
   train loss keeps descending all the way to ~0.02–0.05 (vs. Flow's
   ~0.22–0.30 floor) while validation loss doesn't just plateau but visibly
   **climbs** from its ~0.45–0.5 minimum (reached within the first ~10–15
   epochs) up to 0.85–1.3 by the time early stopping fires (epoch ~135–170
   for seeds 42/2026, epoch ~320 for seed 123, which ran considerably longer
   before patience triggered). Despite that, **validation AUC stays just as
   flat and stable as Flow's** — oscillating in a tight 0.76–0.81 band for
   the entire run in all three seeds, never trending down even as loss
   roughly doubles or triples. This confirms the same interpretation as
   Flow's pattern, just more visible: RGB's rank-ordering (AUC, and hence the
   checkpoint actually selected and reported) is unaffected by the
   calibration drift, because AUC-based `is_best` selection picks the
   checkpoint from early/mid-training (epochs 110/145/150 for seeds
   42/2026/123) long before the worst of the later loss blowup, so none of
   Run 7's reported test numbers are contaminated by it. Sensitivity/
   specificity at the optimal threshold are considerably noisier than Flow's
   equivalent plot (swinging roughly 0.55–0.90 epoch-to-epoch rather than
   Flow's calmer 0.7–0.95 band) — consistent with RGB's smaller/more
   marginal signal producing a less stable decision boundary near the
   Youden's-J threshold, even though the ROC curve's overall shape (AUC)
   stays put.

**Future work, explicitly deprioritized** (named for the paper's discussion/
limitations section, not built): backbone/`num_segments` ablation grid (~9+ GPU-days,
doesn't fit a single-GPU budget); external-dataset validation (needs a second
licensed echo cohort, a data-acquisition problem, not a code change); k-fold
cross-validation (costs similarly to the repeated-seed approach above but
weakens the current clean, never-touched held-out test set — only worth it
if a reviewer specifically demands it).

## Why 400 epochs, not 200?

Justified empirically by Run 3's own numbers, not just a generous guess:

| Epoch | Val AUC |
|---|---|
| 100 | 0.8554 |
| 150 | 0.8598 |
| 195 | 0.8758 |
| 200 | 0.8961 |
| 220 | 0.8978 |
| **240** | **0.9008 (peak so far)** |
| 255 | 0.8828 |
| 280 | 0.8909 |
| 300 | 0.8935 |

AUC was still climbing meaningfully well past epoch 100–150 (~0.86) and hit
its peak at epoch 240 (0.9008) — a run capped at 200 epochs would have
stopped at 0.8961, before that peak, and a cap at 150 would have missed a
~4-point AUC gain entirely. Since epoch 240 the metric has oscillated in the
high-0.88s/low-0.90s without a new peak — a noisy plateau, which is exactly
what the early-stop patience is meant to catch automatically instead of
guessing a fixed epoch cap by hand. The 400 ceiling is a safety limit, not a
target — early stopping (not the cap) should decide when a run actually
stops.

## Batch size, checkpoint selection & early stopping (added 2026-07-21)

Applied to Run 3 at ~13:28 (`resume3`) and carried into Run 4:

- **Batch size 2 → 8** (Run 3 only so far; Run 4 launched at 2 — see Run 4's
  "candidate follow-up" above). Real batch size matters independently of the
  effective-16 gradient-accumulation trick: partial-BN freeze leaves exactly
  one BatchNorm layer trainable, and its running statistics were being
  computed from micro-batches of only 2 samples — noisy regardless of how
  many accumulation steps followed. `main_tsn.py` computes
  `accumulation_steps = 16 // args.batch_size`, so the effective batch (and
  the LR/schedule interaction) stays at 16 no matter what `--batch-size` is.
  Headroom checked empirically: batch=2 used ~3.6GB of the 16GB card;
  batch=8 used ~7.6GB — plenty of room either way.
- **Checkpoint/model selection switched from raw accuracy to validation
  AUC** (closes known issue #2) — `validate()` now returns
  `(top1.avg, auc_metric)` and `is_best`/`best_prec1` in `main()` track AUC
  instead of `top1.avg`.
- **Early stopping added**: `--early-stop-patience` (default 60 epochs, 0
  disables) stops training once val AUC hasn't produced a new best in that
  many epochs. Sized against Run 3's own noise: the peak (epoch 240, 0.9008)
  was followed by epochs 250–300 all landing in 0.883–0.895 without a new
  peak, so a shorter patience (e.g. 20–30) risks stopping inside normal
  eval-to-eval noise on the small 78-case Normal validation set; 60 gives it
  room to ride out a few noisy evals before quitting.

## Why does the LR change between epochs in the logs?

Expected, not a bug. `CosineAnnealingLR(T_max=400, eta_min=1e-6)` anneals each
param group's LR every epoch along a cosine curve from its starting value
down to `1e-6` by epoch 400 — it isn't a step schedule (`lr_steps` in
`opts.py` is dead code, see `ARCHITECTURE.md`). The backbone and head groups
each decay from their own starting point (`1e-4` / `1e-3`) in lockstep, so
the ratio between them stays constant while the absolute values fall. On
resume, the scheduler is fast-forwarded (`scheduler.step()` called
`start_epoch` times) so it continues from the correct point on the curve
instead of restarting at the top.

## Current best result

**AUC 0.9008 @ epoch 240** (Run 3, `myrun_flow_flow_epoch_240_checkpoint.pth.tar`)
remains the single-checkpoint peak across all runs, but that number (like
every AUC reported before 2026-07-22) is a **validation** metric — the same
set used to pick the checkpoint, so it carries selection bias.

**Run 4's own validation best is AUC 0.8987 @ ~epoch 195**
(`check_point/myrun_flow_es_flow_model_best.pth.tar`), produced end-to-end
by the fixed pipeline (AUC-based selection, early stopping, batch=8 from the
start) rather than by manual resume/inspection. Run 4 finished via early
stopping at epoch 264. **Run 4 is still the best result overall** — Run 5
(`overfit_run`, testing a shorter early-stop-patience) finished 2026-07-23
at a worse val AUC (0.8803) and test AUC (0.8413); see its writeup above for
why that comparison isn't fully trustworthy (unseeded run-to-run variance).

**Honest, held-out result (2026-07-22)**: added `--test-list` support (see
`ARCHITECTURE.md` → "Test-set evaluation") and ran Run 4's best checkpoint
against `mimic_test_list.txt` (459 videos, 100% untouched by training or
model selection) — **AUC 0.8823**. A modest ~1.6-point drop from the
validation AUC used to pick this checkpoint, which is a normal, healthy
generalization gap rather than a sign of overfitting.

**Statistically defensible result (2026-07-24, supersedes the single-run
number above as the headline figure)**: a seeded N=3 repeat of Run 4's exact
config (see "Paper-readiness work" → item 6) gives **test AUC 0.8684 ± 0.0093
(n=3)** — 0.8761 / 0.8710 / 0.8581 for seeds 42/123/2026, each with its own
95% bootstrap CI (widest: [0.8173, 0.8961]). Run 4's 0.8823 sits about 1.5
std above this mean and inside every individual seed's own CI — a genuine,
slightly-favorable draw from the same underlying distribution, not an
outlier. **For a paper, report 0.8684 ± 0.0093 (or the per-seed table) as the
primary result**, citing Run 4's 0.8823 only as a consistent single-run
example — full per-metric table below is still Run 4's, kept as the detailed
breakdown (sensitivity/specificity/threshold analysis) since it's
representative of the seeded distribution's high end.

| | Validation (0.5 threshold) | Test (0.5 threshold) | Validation (optimal thresh. 0.744) | Test (optimal thresh. 0.769) |
|---|---|---|---|---|
| AUC | 0.8987 | 0.8823 | — | — |
| Accuracy | 0.8382 | 0.8431 | 0.7941 | 0.7516 |
| Sensitivity | 0.8606 | 0.8699 | 0.7727 | 0.7219 |
| Precision | 0.9342 | 0.9420 | — | — |
| Specificity | 0.7436 | 0.6866 | 0.8846 | 0.9254 |
| F1 | 0.8959 | 0.9045 | 0.8586 | 0.8324 |

*Corrected 2026-07-22*: the Default-Threshold "Sensitivity" numbers above are
now true recall (`tp/(tp+fn)`) — see queued item 1, now fixed. The 0.9342 /
0.9420 figures originally reported under that label were actually precision
(`tp/(tp+fp)`); kept in the table as "Precision" for reference since they're
still a valid, useful number, just mislabeled before. The Optimal-Threshold
column was never affected — it always computed real sensitivity correctly.

Test-set ROC saved to `real_roc_curve_test.png` (kept separate from
`real_roc_curve.png`, which is still the validation curve from training).

## Interpretation summary

- RGB alone was believed to carry no signal — four independent attempts
  (flat LR, differential LR, frozen backbone, differential LR run to full
  completion, all at backbone LR `1e-4` or frozen) produced the identical
  constant-predictor collapse, and a direct data/label/transform audit ruled
  out a pipeline bug. **Corrected in Run 7 (2026-07-25/26)**: this was an
  LR-magnitude problem, not a lack of signal — at backbone LR `1e-6` (100x
  lower), RGB reaches **test AUC 0.8369 ± 0.0110 (n=3)**. Optical flow (which
  encodes motion directly) still leads as a single modality at its own
  proven LR scale, consistent with MI presenting as a wall-motion abnormality
  that flow captures more directly, but RGB is a legitimate second modality
  now, not a dead end. **Fusing the two (Run 8, `two_stream_fusion.py`) was
  tried and does not improve on Flow alone** (0.8488 ± 0.0149 vs. Flow's
  0.8684 ± 0.0093) — feature-concatenation fusion doesn't compose RGB's
  weaker signal with Flow's for free; Flow alone remains the best reported
  single result.
- Optical flow — which encodes motion — works immediately with the same
  code, model, and hyperparameters, consistent with MI presenting as a
  wall-motion abnormality that static frames can't capture but flow can.
- The differential backbone/head LR and the optimizer-state-persists-across-
  resumes fix are both validated in practice across Runs 3 and 4.
- The 18 recurring `cudaErrorLaunchTimeout` crashes (Runs 3–5) are not a code or data
  issue: `journalctl -k` confirms every one is Xid 8, the NVIDIA driver's RC
  watchdog killing the training process because this GPU also has an active
  display attached (see "Next Training" §0). **Resolved 2026-07-24**: with
  the machine now run fully headless over remote/Tailscale SSH (HDMI
  physically unplugged from the NVIDIA GPU), `nvidia-smi -q` confirms
  `Display Active: Disabled`, and the entire seeded N=3 campaign (below,
  ~20 hours, ~660 epochs of training total) ran with **zero** crashes and
  **zero** Xid/RC-watchdog entries in `journalctl -k` — the fix is
  structural, not luck. The auto-resume wrapper remains in place as a
  no-cost safety net but should no longer be needed in practice.
- The result is statistically defensible, not a single lucky run: three
  independently-seeded reruns of Run 4's exact config land at test AUC
  0.8761 / 0.8710 / 0.8581 (mean 0.8684 ± 0.0093), and Run 4's own 0.8823
  sits inside every one of those runs' individual bootstrap CIs — report
  the mean±std, not the single-run number, as the headline result.
- A cheap non-DL baseline (flow-magnitude summary stats + logistic
  regression, AUC 0.6246) sits well below and non-overlapping with the deep
  model's CI, supporting that the model captures real spatial/temporal
  pattern rather than just gross motion quantity. Grad-CAM on a
  representative TP example shows attention concentrated over the
  ventricular wall/cavity region, consistent with a wall-motion-abnormality
  finding.

## Next Training — Changes To Make

Done (2026-07-21, code-level; in effect for Run 4 and any future resume):

- ~~Switch checkpoint/model selection from raw accuracy to AUC~~ — done.
- ~~No early stopping~~ — done (`--early-stop-patience`, default 60 epochs).
- ~~Batch size too small~~ — done (2 → 8), applied to both Run 3's final
  resume and Run 4 from the start.

Done (2026-07-22):

- ~~Test set generated but never evaluated on~~ — done. Added `--test-list`
  to `opts.py`/`main_tsn.py`; ran Run 4's best checkpoint against
  `mimic_test_list.txt` — true held-out AUC 0.8823 (see "Current best
  result" above). Every future run should finish with this same
  `--evaluate --test-list mimic_test_list.txt` step before reporting a
  final number.

Still queued:

0. ~~Investigate the recurring `cudaErrorLaunchTimeout`/cuDNN crash root
   cause~~ — **root cause confirmed 2026-07-22, fix applied and validated
   2026-07-24.** All occurrences (18 total, Run 3 through Run 5, back to
   2026-07-20) show the identical `journalctl -k` signature:
   ```
   NVRM: krcWatchdog_IMPL: RC watchdog: GPU is probably locked!  Notify Timeout Seconds: 7
   NVRM: Xid (PCI:0000:01:00): 8, pid=<training pid>, name=python3, channel 0x...
   ```
   This is Xid 8 ("GPU stopped processing"), raised by the NVIDIA driver's
   RC watchdog — a fixed, non-configurable 7-second limit on how long a
   single GPU channel may run without yielding, which the driver enforces
   *only* because `nvidia-smi -q` shows `Display Active: Enabled` on this
   card. Confirmed via `lspci`/`/sys/class/drm`: the physical monitor cable
   is in the NVIDIA GPU's HDMI port (`card1`, PCI `01:00.0`); a second GPU
   — an AMD Raphael iGPU (`card2`, PCI `0c:00.0`) — is present on the
   system but has **no connected output**, i.e. sits fully idle. No
   driver/module parameter exists to raise or disable this watchdog for
   consumer GeForce cards (`/proc/driver/nvidia/params`, `modinfo nvidia`
   both show nothing tunable) — it's firmware-enforced specifically to
   protect a GPU that's also driving a live display.
   **Fix physically applied and empirically validated 2026-07-24** (ahead
   of the original 2026-07-27 target): the HDMI cable is now unplugged from
   the NVIDIA GPU and the machine is run fully headless over remote/
   Tailscale SSH. `nvidia-smi -q` confirms `Display Active: Disabled`, and
   the entire seeded N=3 training campaign (~20 hours, ~660 epochs total
   across 3 runs) produced **zero** crashes and **zero** Xid/RC-watchdog
   entries in `journalctl -k` for the whole window — the RC watchdog's
   precondition is structurally gone, not just statistically absent this
   time. Remote access over Tailscale SSH held up fine throughout, as
   expected from the earlier `ssh.socket`/`tailscaled` boot-resilience
   check. The auto-resume wrapper (`autorun_flow_es.sh` /
   `autorun_seeded.sh`) remains in place as a zero-cost safety net but
   should no longer be needed in practice — keep it wired into future runs
   anyway, since it costs nothing when no crash occurs.

Done (2026-07-22, continued):

- ~~Fix the sensitivity/precision mislabeling~~ — done. `validate()`'s
  `sens_default` (`main_tsn.py`) now computes `tp/(tp+fn)` (true recall)
  instead of `tp/(tp+fp)` (precision). The old mislabeled numbers are kept
  in the results table above under "Precision" since they're still valid,
  just were named wrong; corrected Default-Threshold sensitivity is 0.8606
  (val) / 0.8699 (test) — still healthy, just lower than the 0.93+ figures
  originally shown under that label. The "Optimal Threshold" block was
  never affected; it always computed real sensitivity correctly.

Still queued:

1. ~~Deployment threshold~~ — **resolved 2026-07-30, by documentation, not
   code.** `validate()` (`main_tsn.py` and `two_stream_fusion.py`) already
   computes and reports **both** operating points on every run — default-0.5
   and the Youden's-J optimal threshold (see the two-column table under
   "Current best result" above: 0.87 sens/0.69 spec at 0.5 vs. 0.72 sens/
   0.93 spec at 0.769 for Flow's Run 4) — so there was never a missing
   number to compute. The only open question was *which one to call "the"
   deployment threshold*, and the deliberate decision is **not to pick one**:
   the sensitivity/specificity trade-off (missed MI vs. false alarm) is a
   clinical judgment call that depends on deployment context, not something
   this codebase should bake in as a default. Both numbers are reported
   side-by-side for every checkpoint precisely so that choice stays
   available to whoever deploys the model, rather than being silently
   decided by a hardcoded threshold. No code changes — same position now
   stated consistently in `CLAUDE.md` and `ARCHITECTURE.md`.
2. **Re-evaluate `pos_weight`** in `BCEWithLogitsLoss` (currently a no-op at
   1.0) — lower priority than item 1 above, since the specificity gap may
   already be adequately addressed by threshold choice alone without
   spending a new multi-hour training run. Revisit only if the optimal
   threshold's sensitivity/specificity trade-off (item 1) proves
   insufficient in practice.
3. ~~Mild overfitting confirmed 2026-07-22~~ — confirmed (calibration drift
   after ~epoch 150, AUC/ranking unaffected; see Run 4 writeup above), and
   the follow-up idea (shorter `--early-stop-patience` to save time) was
   **tested in Run 5 (`overfit_run`, patience 40) — result inconclusive,
   not a clean win.** It did finish faster (epoch 235 vs. 264) as
   predicted, but landed on a checkpoint that was worse on every metric
   (val AUC 0.8803 vs. 0.8987; test AUC 0.8413 vs. 0.8823; larger val→test
   gap). However, since `main_tsn.py` sets no random seed, Run 4 and
   `overfit_run` are independent stochastic runs, not a controlled A/B
   test — the gap could be the shorter patience, ordinary run-to-run
   variance, or both. **Not resolved**; don't treat patience=40 as
   validated or rejected without a seeded, repeated comparison. Run 4
   remains the reported result either way.
4. ~~Add a fixed random seed~~ — done 2026-07-23 (`--seed`, `opts.py`/
   `main_tsn.py`; see "Paper-readiness work" above). A seeded N=3 repeat
   campaign is now running to make Run 4's number statistically defensible;
   once it finishes, revisit whether patience=40 is worth a proper seeded
   A/B test, or park it if the threshold-based approach (item 1) already
   makes the point moot.
5. RGB is parked — only revisit (e.g. two-stream RGB+Flow fusion) once Flow
   alone is solid and if further performance is actually needed.
6. ~~Report mean±std test AUC across the seeded N=3 campaign~~ — done
   2026-07-24: **0.8684 ± 0.0093 (n=3)**, see "Paper-readiness work" item 6
   above. This is now the number to report as the model's performance,
   with Run 4's 0.8823 cited as a consistent single-run example rather than
   the headline figure.
7. ~~Checkpoint/early-stop criterion doesn't catch RGB/fusion's calibration
   drift~~ — done 2026-07-28 (see Run 9): RGB and fusion now select/stop on
   validation loss instead of AUC, patience shortened to 20 for both; Flow
   left unchanged (its curves never showed the divergence). Validated
   end-to-end with a fresh RGB seed-7 run (early stopping fired correctly
   at epoch-20-no-improvement, test AUC 0.8129).
8. **Rerun RGB's and fusion's seeded N=3 campaigns under the new val-loss
   criterion** — Run 7's 0.8369 ± 0.0110 (RGB) and Run 8's 0.8488 ± 0.0149
   (fusion) were both trained under the old AUC-based criterion; the new
   criterion changes *which epoch's checkpoint gets kept and when training
   stops*, so those two headline numbers aren't a clean before/after
   comparison against anything trained under it. Not urgent — Flow (the
   best single-model result, unaffected by this change) remains the number
   to report regardless — but should be done before citing an RGB or
   fusion mean±std trained under the new criterion as final for a paper.
   ~1 day/seed × 3 seeds × 2 models if pursued in full; a single confirmatory
   seed (as already done for RGB, seed 7) is cheaper but only a sanity check,
   not a replacement mean±std.

Done (2026-07-22, continued further):

- ~~Clean up the redundant double-averaging in `TSN_HMCQU.forward()`~~ —
  done. `ConsensusModule('avg')` already computes exactly
  `input.mean(dim=1, keepdim=True)` (`ops/basic_ops.py`), so the manual
  `.mean(dim=1, keepdim=True)` immediately before `self.consensus(...)` was
  averaging the segment dimension down to size 1, then the consensus call
  re-averaged that now-single element — a no-op. Removed the manual mean;
  `self.consensus(base_out)` now does the (only) real averaging directly
  over the full `num_segments` dimension. Verified with a dummy forward
  pass that output shape/values are unchanged.
