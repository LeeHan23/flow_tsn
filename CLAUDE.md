# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a medical AI project for binary classification of echocardiograms using Temporal Segment Networks (TSN). The task is to distinguish **Normal** cardiac function (class 0) from **Myocardial Infarction/MI** (class 1) in apical 4-chamber (A4C) view echo DICOM videos from the MIMIC dataset. The dataset is severely imbalanced, but in the opposite direction of what was previously documented here: **2461 MI vs 448 Normal** (verified against `a4c_MI`/`a4c_Normal` on disk and `mimic_list.txt`, 2026-07-20). MI is the majority class.

## Data Preparation Pipeline (must run in order)

```bash
# 1. Extract DICOM video frames to mimic_frames/
python extract_mimic_frames.py

# 2. Resize all frames to 224x224 with letterboxing (in-place)
python preprocess_mimic.py

# 3. Compute Farneback optical flow from frames → mimic_flow/
python extract_flow.py

# 4. Create stratified 70/15/15 train/val/test split (patient-level, no leakage)
python split_dataset.py
```

## Training

```bash
# RGB modality -- lr MUST be 0.00001, not 0.001 (see note below)
# RGB overfits on val loss well before val AUC stalls (see REPORT.md), so its
# checkpoint/early-stop criterion is val loss, not AUC, with a shorter patience.
python main_tsn.py mimic RGB mimic_train_list.txt mimic_val_list.txt \
  --arch resnet101 --num_segments 5 --epochs 400 --batch-size 8 --lr 0.00001 \
  --snapshot_pref myrun --seed 42 --early-stop-patience 20

# Optical Flow modality -- lr 0.001 is correct here
python main_tsn.py mimic Flow mimic_train_list.txt mimic_val_list.txt \
  --arch resnet101 --num_segments 5 --epochs 400 --batch-size 8 --lr 0.001 \
  --snapshot_pref myrun --seed 42 --early-stop-patience 60
```

**RGB is extremely LR-sensitive — do not default to `--lr 0.001` for RGB.**
At the differential-LR recipe's usual scale (backbone `1e-4`) RGB collapses
to a constant predictor (~0.50 AUC) every time, regardless of frozen vs.
unfrozen backbone (see `REPORT.md`, Runs 1/2/6 — four independent attempts,
all identical collapse). At `--lr 0.00001` (backbone `1e-6`, 100x lower)
RGB reaches a real **0.8369 ± 0.0110 (n=3)** test AUC (`REPORT.md`, Run 7).
Flow has no such sensitivity — `--lr 0.001` is correct and proven
(`REPORT.md`, Run 4: **0.8684 ± 0.0093 (n=3)**, still the best single-model
result — a from-scratch RGB+Flow fusion attempt did not beat it, see
`two_stream_fusion.py` below).

`--seed` (default 42) seeds `random`/`numpy`/`torch` for comparable runs
(does not force `cudnn.deterministic`). `--freeze-backbone` trains only the
head (diagnostic tool, not part of either proven recipe above).

## Evaluation / Resume

```bash
# Validation-set eval (used for checkpoint selection during training)
python main_tsn.py mimic Flow mimic_train_list.txt mimic_val_list.txt \
  --arch resnet101 --num_segments 5 \
  --resume check_point/_flow_model_best.pth.tar \
  --evaluate

# Held-out test-set eval (the number to actually report — never seen during
# training or checkpoint selection)
python main_tsn.py mimic Flow mimic_train_list.txt mimic_val_list.txt \
  --test-list mimic_test_list.txt \
  --arch resnet101 --num_segments 5 \
  --resume check_point/_flow_model_best.pth.tar \
  --evaluate
```

## Generate Presentation Visuals

```bash
python generate_visuals.py
```

## Architecture

**`TSN_HMCQU`** (`models.py:636`) is the active model class — a binary classification variant of TSN adapted for echocardiograms. It wraps a ResNet101 backbone (ImageNet pretrained), replaces the final FC with a dropout + 1-output linear layer, and aggregates predictions across `num_segments` temporal segments using average consensus.

Key design decisions:
- **Loss**: `BCEWithLogitsLoss` with output size 1 (not CrossEntropy). The model outputs raw logits; sigmoid is applied only at inference.
- **Class imbalance**: `WeightedRandomSampler` balances batches so both classes appear equally. This is critical — without it the model collapses to predicting class 0.
- **Gradient accumulation**: 8 steps with `batch_size=2` → effective batch size 16.
- **Partial BN**: All BatchNorm2D layers except the first are frozen during training.
- **Decision threshold**: Youden's J statistic (argmax of TPR−FPR on ROC curve) finds the optimal threshold rather than using fixed 0.5. When evaluating a held-out test set (`--evaluate --test-list ...`), this threshold is selected on the **validation** set first and applied unchanged to test (`validate()`'s `fixed_threshold` param) — computing it from the test set's own ROC curve, as originally implemented, is test-set leakage. Every eval reports **both** operating points (default-0.5 and the optimal threshold) rather than just one — e.g. Flow's Run 4: 0.87 sensitivity/0.69 specificity at 0.5 vs. 0.72 sensitivity/0.93 specificity at 0.769. This project deliberately does not prescribe one of these as "the" deployment threshold — that's a clinical sensitivity-vs-specificity trade-off (missed MI vs. false alarm) left to whoever deploys the model, not a value to hardcode here (see `REPORT.md`, "Next Training" item 1).

## Dataset List Format

All three list files (`mimic_list.txt`, `mimic_train_list.txt`, `mimic_val_list.txt`) use:
```
<relative_path_from_data_root> <num_frames> <label>
```
Example: `a4c_MI/p10040025_90761569_0022_674 674 1`

Data roots (hardcoded in `main_tsn.py`):
- RGB/RGBDiff: `/home/han/projects/TL/mimic/mimic_frames/`
- Flow: `/home/han/projects/TL/mimic/mimic_flow/`

## Key Files

| File | Purpose |
|------|---------|
| `main_tsn.py` | Training/evaluation entry point |
| `models.py` | `TSN`, `TSN_HMCQU`, `TSN_HMCQU_featuremap` model definitions |
| `dataset.py` | `TSNDataSet` — loads frame sequences; `VideoRecord` parses list entries |
| `transforms.py` | TSN group transforms (GroupScale, GroupCenterCrop, Stack, ToTorchFormatTensor) |
| `opts.py` | All CLI argument definitions |
| `ops/basic_ops.py` | `ConsensusModule` for temporal aggregation |
| `extract_mimic_frames.py` | DICOM → JPEG frames extraction |
| `extract_flow.py` | RGB frames → optical flow images |
| `preprocess_mimic.py` | Resize frames to 224×224 in-place |
| `split_dataset.py` | Stratified 70/15/15 train/val/test split, patient-level |
| `generate_visuals.py` | Matplotlib/seaborn plots for presentations |
| `analyze_predictions.py` | Bootstrap AUC CI, AUPRC, calibration curve from a test-set prediction CSV |
| `recalibrate_threshold.py` | Offline Youden's-J threshold recalibration for a new site's validation predictions, no retraining |
| `fit_platt_scaling.py` | Fits Platt-scaling calibration (raw score → true probability) on a validation prediction CSV, verifies it on a held-out test CSV. Powers `api.py`'s calibrated `risk_score` |
| `flow_baseline.py` | Non-deep-learning flow-magnitude + logistic-regression baseline |
| `grad_cam.py` | Grad-CAM on the Flow backbone's last conv block, for TP/TN/FP/FN examples |
| `api.py` | FastAPI inference service wrapping the Flow model for a webapp (`myheartrisk`) — `POST /predict` (DICOM or mp4/avi/mov/mkv upload → Platt-calibrated risk score), `GET /model-info`, `GET /health`; auto-docs at `/docs`. Reproduces the training-time frame→flow→TSN pipeline in-memory, no list files needed |
| `test_api.py` | Assert-based smoke test for `api.py`'s pipeline (letterbox resize, flow+fallback, full model forward pass) |
| `two_stream_fusion.py` | RGB+Flow two-stream fusion model + full training loop (standalone `main()`, not part of `main_tsn.py`). Trained 3 seeds — does not beat Flow alone, see `REPORT.md` Run 8 |
| `test_two_stream_fusion.py` | Assert-based smoke test for the fusion model/dataloaders (shapes, forward/backward, optimizer coverage) |
| `plot_training_curves.py` | Plots train/val loss, accuracy, AUC, sens/spec from any `main_tsn.py` or `two_stream_fusion.py` log file(s) |

## Campaign folders and auto-resume wrappers

`main_tsn.py` and `two_stream_fusion.py` both write their outputs
(`check_point/`, `predictions_*.csv`, `real_roc_curve*.png`) relative to the
**current working directory**, not a fixed path — so each modality/model's
seeded campaign gets its own folder to avoid collisions: `RGB/` (RGB seeded
runs, `RGB/autorun_seeded.sh <seed> [modality] [freeze] [lr]`), `FUSION/`
(fusion seeded runs, `FUSION/autorun_fusion.sh [seed] [snapshot_pref]`). Flow's
original campaign wrote to the project root's `check_point/`/`LOGS/` directly
(`autorun_flow_es.sh`, `autorun_seeded.sh <seed>`, no subfolder). Every
wrapper follows the same pattern: loop training attempts with resume-on-crash,
then run a final `--evaluate --test-list` pass once training exits cleanly.

## Outputs

- **Checkpoints**: `check_point/<snapshot_pref>_<modality>_epoch_<N>_checkpoint.pth.tar`
- **Best model**: `check_point/<snapshot_pref>_<modality>_model_best.pth.tar`
- **Per-epoch prediction logs**: `final/f_output_lable_train<epoch>.txt`, `final/f_output_lable_test.txt`
- **ROC curve**: `real_roc_curve.png` (generated during validation)
