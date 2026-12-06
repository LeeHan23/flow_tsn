# Echo MI Classifier — TSN for Echocardiogram Binary Classification

Binary classification of apical 4-chamber (A4C) echocardiogram videos from the MIMIC dataset:
**Normal** cardiac function (class 0) vs **Myocardial Infarction / MI** (class 1).

Built on [Temporal Segment Networks (TSN)](https://arxiv.org/abs/1608.00859) with a ResNet101 backbone.

---

## Table of Contents

1. [Project Structure](#project-structure)
2. [Quick Start — Google Colab](#quick-start--google-colab) *(recommended for first-time users)*
3. [Quick Start — VS Code](#quick-start--vs-code)
4. [Quick Start — macOS Terminal](#quick-start--macos-terminal)
5. [Data Preparation](#data-preparation)
6. [Training](#training)
7. [Evaluation](#evaluation)
8. [Model Architecture](#model-architecture)
9. [Dataset List Format](#dataset-list-format)
10. [Cohort, Sample Size & Fairness](#cohort-sample-size--fairness)
11. [Ethics & Data Use](#ethics--data-use)
12. [Patient & Public Involvement](#patient--public-involvement)
13. [Code & Data Availability](#code--data-availability)

---

## Project Structure

```
.
├── main_tsn.py              # Training and evaluation entry point
├── models.py                # TSN_HMCQU model definition
├── dataset.py               # TSNDataSet data loader
├── transforms.py            # Group transforms (crop, flip, normalize)
├── opts.py                  # CLI argument definitions
├── ops/
│   ├── basic_ops.py         # ConsensusModule for temporal aggregation
│   └── __init__.py
├── extract_mimic_frames.py  # Step 1: DICOM → JPEG frames
├── preprocess_mimic.py      # Step 2: Resize frames to 224×224
├── extract_flow.py          # Step 3: Compute Farneback optical flow
├── split_dataset.py         # Step 4: Stratified 80/20 train/val split
├── generate_visuals.py      # Generate presentation plots
├── requirements.txt         # Python dependencies
└── tf_model_zoo/            # Optional: BNInception/InceptionV4 backbones
```

---

## Quick Start — Google Colab

> **Best for:** First-time users who want a free GPU without any local setup.

### Step 1 — Open a new notebook

Go to [colab.research.google.com](https://colab.research.google.com), create a new notebook, and switch the runtime to a GPU:  
**Runtime → Change runtime type → T4 GPU → Save**

### Step 2 — Clone the repository and install dependencies

Paste each block below into a separate Colab cell and run them in order.

```python
# Cell 1 — Clone the repo
!git clone https://github.com/LeeHan23/flow_tsn.git
%cd flow_tsn
```

```python
# Cell 2 — Install dependencies
!pip install -r requirements.txt
```

### Step 3 — Upload your MIMIC data

```python
# Cell 3 — Create the data folders
import os
os.makedirs("a4c_Normal", exist_ok=True)
os.makedirs("a4c_MI", exist_ok=True)
```

Upload your `.dcm` files using the Colab file browser (folder icon on the left sidebar) into `a4c_Normal/` and `a4c_MI/`. Alternatively, if your data is on Google Drive:

```python
# Cell 4 — Mount Google Drive (if your data is stored there)
from google.colab import drive
drive.mount('/content/drive')

# Then copy your DICOM folders into the project
!cp -r /content/drive/MyDrive/a4c_Normal ./a4c_Normal
!cp -r /content/drive/MyDrive/a4c_MI ./a4c_MI
```

### Step 4 — Run the data pipeline

```python
# Cell 5 — Extract frames, resize, compute flow, split dataset
!python extract_mimic_frames.py
!python preprocess_mimic.py
!python extract_flow.py
!python split_dataset.py
```

### Step 5 — Train

```python
# Cell 6 — Train (RGB modality)
!python main_tsn.py mimic RGB mimic_train_list.txt mimic_val_list.txt \
  --arch resnet101 --num_segments 5 --epochs 400 --batch-size 8 --lr 0.001 \
  --snapshot_pref myrun
```

> **Tip:** Colab sessions disconnect after ~12 hours. Save checkpoints to Google Drive so you can resume:
> ```python
> !cp -r check_point/ /content/drive/MyDrive/mimic_checkpoints/
> ```
> To resume from a saved checkpoint, add `--resume check_point/myrun_rgb_model_best.pth.tar` to the training command.

---

## Quick Start — VS Code

> **Best for:** Users who want to run everything locally with a proper editor experience.

### Prerequisites

- [Python 3.8+](https://www.python.org/downloads/) installed
- [VS Code](https://code.visualstudio.com/) installed
- [Git](https://git-scm.com/) installed
- (Recommended) An NVIDIA GPU with CUDA drivers installed

### Step 1 — Clone and open the project

Open VS Code, then open the integrated terminal with **Ctrl + `** (backtick) and run:

```bash
git clone https://github.com/LeeHan23/flow_tsn.git
cd flow_tsn
code .
```

### Step 2 — Create a virtual environment

In the VS Code terminal:

```bash
# Create a virtual environment
python -m venv venv

# Activate it
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

VS Code should automatically detect the new environment. If prompted at the bottom-right, click **Yes** to use it as your Python interpreter. You can also set it manually: **Ctrl+Shift+P → Python: Select Interpreter → select the venv**.

### Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4 — Add your MIMIC data

Create the two data folders at the project root and copy your `.dcm` files in:

```
YOUR_REPO_NAME/
├── a4c_Normal/    ← paste your Normal .dcm files here
├── a4c_MI/        ← paste your MI .dcm files here
```

You can do this by dragging and dropping folders in the VS Code Explorer sidebar.

### Step 5 — Run the data pipeline

In the VS Code terminal (make sure your venv is still active):

```bash
python extract_mimic_frames.py
python preprocess_mimic.py
python extract_flow.py
python split_dataset.py
```

### Step 6 — Train

```bash
python main_tsn.py mimic RGB mimic_train_list.txt mimic_val_list.txt \
  --arch resnet101 --num_segments 5 --epochs 400 --batch-size 8 --lr 0.001 \
  --snapshot_pref myrun
```

> **Tip:** To keep training running after closing VS Code, prefix the command with `nohup` and pipe output to a log file:
> ```bash
> nohup python main_tsn.py mimic RGB mimic_train_list.txt mimic_val_list.txt \
>   --arch resnet101 --num_segments 5 --epochs 400 --batch-size 8 --lr 0.001 \
>   --snapshot_pref myrun > training.log 2>&1 &
> ```
> Monitor progress with: `tail -f training.log`

---

## Quick Start — macOS Terminal

> **Best for:** Mac users comfortable with the command line.

> **Note:** Macs do not have NVIDIA GPUs, so training will run on **CPU only** (or Apple Silicon MPS). This is much slower than a CUDA GPU — it is fine for testing the pipeline end-to-end, but long training runs are better done in Colab.

### Step 1 — Install prerequisites

If you don't already have them, install [Homebrew](https://brew.sh) first, then:

```bash
# Install Python (if not already installed)
brew install python

# Install Git (if not already installed)
brew install git
```

### Step 2 — Clone the repository

Open **Terminal** (find it in Applications → Utilities → Terminal, or press **Cmd+Space** and type "Terminal"):

```bash
git clone https://github.com/LeeHan23/flow_tsn.git
cd flow_tsn
```

### Step 3 — Create a virtual environment and install dependencies

```bash
# Create a virtual environment
python3 -m venv venv

# Activate it
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

> **Apple Silicon (M1/M2/M3) note:** PyTorch supports Apple's MPS (Metal Performance Shaders) GPU acceleration. If you have an M-series Mac, training will automatically use MPS and will be noticeably faster than pure CPU. No extra setup needed.

### Step 4 — Add your MIMIC data

In Finder, navigate to the cloned project folder and create two subfolders named `a4c_Normal` and `a4c_MI`. Copy your `.dcm` files into the appropriate folder. Back in Terminal:

```bash
# Confirm the files are in place
ls a4c_Normal/ | head -5
ls a4c_MI/ | head -5
```

### Step 5 — Run the data pipeline

Make sure your virtual environment is active (you should see `(venv)` in your prompt), then run:

```bash
python extract_mimic_frames.py
python preprocess_mimic.py
python extract_flow.py
python split_dataset.py
```

### Step 6 — Train

```bash
python main_tsn.py mimic RGB mimic_train_list.txt mimic_val_list.txt \
  --arch resnet101 --num_segments 5 --epochs 400 --batch-size 8 --lr 0.001 \
  --snapshot_pref myrun
```

> **Tip:** To keep training running after closing the Terminal window:
> ```bash
> nohup python main_tsn.py mimic RGB mimic_train_list.txt mimic_val_list.txt \
>   --arch resnet101 --num_segments 5 --epochs 400 --batch-size 8 --lr 0.001 \
>   --snapshot_pref myrun > training.log 2>&1 &
> ```
> Monitor progress: `tail -f training.log`

---

## Data Preparation

The four pipeline scripts must be run **in order**:

| Step | Script | What it does |
|------|--------|--------------|
| 1 | `extract_mimic_frames.py` | Reads each `.dcm` video and saves every frame as a `.jpg` into `mimic_frames/` |
| 2 | `preprocess_mimic.py` | Resizes all frames to 224×224 with black letterboxing (in-place) |
| 3 | `extract_flow.py` | Computes Farneback optical flow between consecutive frames and saves x/y images to `mimic_flow/` |
| 4 | `split_dataset.py` | Performs a stratified 80/20 train/val split and writes the three list files |

After the pipeline, the project root should contain:

```
mimic_frames/      ← RGB frames
mimic_flow/        ← Optical flow frames
mimic_list.txt
mimic_train_list.txt
mimic_val_list.txt
```

> **Pointing this pipeline at a different hospital's data?** See
> `documentation/NEW_SITE_ONBOARDING.md` — it covers the PHI guardrail,
> configurable patient-ID extraction, and threshold recalibration steps that
> matter beyond the single-site MIMIC setup above.

---

## Training

**RGB modality:**

```bash
python main_tsn.py mimic RGB mimic_train_list.txt mimic_val_list.txt \
  --arch resnet101 --num_segments 5 --epochs 400 --batch-size 8 --lr 0.001 \
  --snapshot_pref myrun
```

**Optical Flow modality:**

```bash
python main_tsn.py mimic Flow mimic_train_list.txt mimic_val_list.txt \
  --arch resnet101 --num_segments 5 --epochs 400 --batch-size 8 --lr 0.001 \
  --snapshot_pref myrun
```

Checkpoints are saved every epoch to `check_point/`. The best model (by validation accuracy) is saved as `check_point/<snapshot_pref>_<modality>_model_best.pth.tar`.

---

## Evaluation

To evaluate a saved checkpoint without re-training:

```bash
python main_tsn.py mimic Flow mimic_train_list.txt mimic_val_list.txt \
  --arch resnet101 --num_segments 5 \
  --resume check_point/myrun_flow_model_best.pth.tar \
  --evaluate
```

Outputs: accuracy, sensitivity, specificity, F1-score, AUC, and `real_roc_curve.png`.

To generate presentation-quality plots:

```bash
python generate_visuals.py
```

---

## Model Architecture

`TSN_HMCQU` (`models.py`) is a binary classification variant of TSN:

| Component | Detail |
|-----------|--------|
| Backbone | ResNet101, ImageNet pretrained |
| Head | Dropout (0.5) → Linear(2048 → 1) |
| Loss | `BCEWithLogitsLoss`; sigmoid applied at inference only |
| Temporal aggregation | Average consensus across `num_segments` (default 5) segments |
| Class imbalance | `WeightedRandomSampler` — ~1968 Normal vs ~358 MI |
| Effective batch size | Batch size 2 × 8 gradient accumulation steps = 16 |
| Batch normalisation | All BN layers except the first are frozen (Partial BN) |
| Decision threshold | Youden's J statistic: argmax(TPR − FPR) on validation ROC curve |

---

## Dataset List Format

Each list file (`mimic_list.txt`, `mimic_train_list.txt`, `mimic_val_list.txt`) uses one line per video:

```
<relative_path> <num_frames> <label>
```

Example:
```
a4c_MI/p10040025_90761569_0022_674 674 1
a4c_Normal/p10040025_90761569_0010_512 512 0
```

Labels: `0` = Normal, `1` = MI.

---

## Cohort, Sample Size & Fairness

Cohort size (2,909 videos / 984 patients; 2,461 MI vs. 448 Normal) is the
full set of apical-4-chamber DICOM studies available under this project's
MIMIC access at the time the dataset was assembled — it is not the product
of a pre-specified power calculation. No formal minimum-sample-size
calculation was performed; this is standard practice for a secondary
analysis built on a fixed, already-collected public dataset rather than a
prospectively enrolled study.

Patient-level demographics (age, sex, race/ethnicity) are not currently
captured anywhere in this pipeline — not in the list files
(`mimic_list.txt` etc.), not loaded during training/evaluation. As a
result, no sociodemographic subgroup or fairness analysis has been
performed, and none of the reported metrics (AUROC, sensitivity/
specificity, calibration) can currently be broken down by demographic
group. This is a reporting gap rather than an established absence of
disparity — MIMIC-IV's linked EHR does contain demographics, so adding them
is a data-engineering task, not a fundamental limitation of the modeling
approach, if subgroup analysis becomes a priority before deployment or
publication.

## Ethics & Data Use

This project uses secondary, de-identified data from the MIMIC-IV family of
critical-care databases (Johnson et al., 2023, *MIMIC-IV*; Gow et al.,
2023, *MIMIC-IV-ECHO*), hosted on PhysioNet. The establishment of MIMIC-IV
was approved by the Institutional Review Boards of Beth Israel Deaconess
Medical Center and the Massachusetts Institute of Technology, with a waiver
of individual patient consent because the data are fully de-identified and
the underlying project does not impact clinical care.

Access to the raw DICOM studies used here requires completion of CITI "Data
or Specimens Only Research" training and a signed PhysioNet Credentialed
Health Data Use Agreement. This repository does not redistribute any raw
MIMIC data (see "Code & Data Availability" below).

> If this project is submitted for publication, confirm with your own
> institution whether a separate IRB determination or exemption letter is
> required for this secondary analysis — requirements vary by institution
> and were not established as part of this repository.

## Patient & Public Involvement

No patients or members of the public were involved in the design, conduct,
or reporting of this project.

## Code & Data Availability

- **Code**: this repository — <https://github.com/LeeHan23/flow_tsn>, licensed
  under MIT (see `LICENSE`).
- **Model weights**: `check_point/*_model_best.pth.tar` — not currently
  published as a separate release; available on request. The MIT license
  above covers the code, not these weights.
- **Data**: MIMIC-IV and MIMIC-IV-ECHO are not redistributed by this
  repository. Access requires independent PhysioNet credentialing under the
  MIMIC Data Use Agreement — see <https://physionet.org/content/mimic-iv-echo/>.
- **License**: not yet set for this repository — until a `LICENSE` file is
  added, all rights are reserved by default.
