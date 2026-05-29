# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a medical AI project for binary classification of echocardiograms using Temporal Segment Networks (TSN). The task is to distinguish **Normal** cardiac function (class 0) from **Myocardial Infarction/MI** (class 1) in apical 4-chamber (A4C) view echo DICOM videos from the MIMIC dataset. The dataset is severely imbalanced (~1968 Normal vs ~358 MI).

## Data Preparation Pipeline (must run in order)

```bash
# 1. Extract DICOM video frames to mimic_frames/
python extract_mimic_frames.py

# 2. Resize all frames to 224x224 with letterboxing (in-place)
python preprocess_mimic.py

# 3. Compute Farneback optical flow from frames → mimic_flow/
python extract_flow.py

# 4. Create stratified 80/20 train/val split
python split_dataset.py
```

## Training

```bash
# RGB modality
python main_tsn.py mimic RGB mimic_train_list.txt mimic_val_list.txt \
  --arch resnet101 --num_segments 5 --epochs 400 --batch-size 2 --lr 0.001 \
  --snapshot_pref myrun

# Optical Flow modality
python main_tsn.py mimic Flow mimic_train_list.txt mimic_val_list.txt \
  --arch resnet101 --num_segments 5 --epochs 400 --batch-size 2 --lr 0.001 \
  --snapshot_pref myrun
```

## Evaluation / Resume

```bash
python main_tsn.py mimic Flow mimic_train_list.txt mimic_val_list.txt \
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
- **Decision threshold**: Youden's J statistic (argmax of TPR−FPR on ROC curve) finds the optimal threshold rather than using fixed 0.5.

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
| `split_dataset.py` | Stratified 80/20 train/val split |
| `generate_visuals.py` | Matplotlib/seaborn plots for presentations |

## Outputs

- **Checkpoints**: `check_point/<snapshot_pref>_<modality>_epoch_<N>_checkpoint.pth.tar`
- **Best model**: `check_point/<snapshot_pref>_<modality>_model_best.pth.tar`
- **Per-epoch prediction logs**: `final/f_output_lable_train<epoch>.txt`, `final/f_output_lable_test.txt`
- **ROC curve**: `real_roc_curve.png` (generated during validation)
