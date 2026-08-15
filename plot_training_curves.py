"""
Plot training/validation loss, accuracy, AUC and sens/spec curves from main_tsn.py log files.

Usage:
    mamba run -n mimic python3 plot_training_curves.py [log_file ...]

With no arguments, globs LOGS/train_flow*.log, sorted by mtime, so a
crash/resume log pair is stitched into one continuous timeline automatically.
"""
import sys
import os
import re
import glob
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE = "#2a78d6"
GREEN = "#008300"
ORANGE = "#eb6834"
VIOLET = "#4a3aa7"
MUTED = "#898781"
GRID = "#e1e0d9"

TRAIN_RE = re.compile(
    r"Epoch: \[(\d+)\]\[(\d+)/(\d+)\].*?Loss [\d.]+ \(([\d.]+)\).*?(?:Prec@1|Acc) [\d.]+ \(([\d.]+)\)"
)
# main_tsn.py prints "Prec@1 X Prec@5 Y Loss Z"; two_stream_fusion.py (no
# separate top-5 metric for binary classification) prints "Acc X Loss Y".
TEST_RESULTS_RE = re.compile(
    r"\w+ Results: (?:Prec@1 (?P<prec1>[\d.]+) Prec@5 [\d.]+|Acc (?P<acc>[\d.]+)) Loss (?P<loss>[\d.]+)"
)
AUC_RE = re.compile(r"EVALUATION METRICS \(AUC: ([\d.]+|nan)\)")
FIELD_RE = re.compile(r"(Accuracy|Sensitivity|Specificity|F1-Score):\s*([\d.]+|nan)")
# two_stream_fusion.py's validate() crams all 4 fields onto one abbreviated
# line instead of main_tsn.py's one-field-per-line format -- only sens/spec
# are actually plotted (panel 4), so that's all this fallback captures.
FIELD_INLINE_RE = re.compile(r"Sens ([\d.]+|nan).*?Spec ([\d.]+|nan)")
EPOCH_MARKER_RE = re.compile(r"^(\d+)$")


def parse_logs(paths, eval_freq=5):
    """eval_freq is only used as a fallback for two_stream_fusion.py logs,
    which never print a bare epoch-number marker line (main_tsn.py's
    save_checkpoint() does, via `print(epoch)`) -- for those, the epoch
    number is synthesized as eval_freq * (position in eval order), which is
    correct as long as every scheduled eval actually ran (true unless a run
    crashed mid-training and lost its most recent unattempted eval, in which
    case the x-axis would just be off for that one trailing point)."""
    train_best_iter = {}   # epoch -> (iter, loss, prec1)  keep the latest iter seen
    evals = []
    current = {}
    section = None

    for path in paths:
        with open(path, "r", errors="ignore") as f:
            for line in f:
                line = line.rstrip("\n")

                m = TRAIN_RE.search(line)
                if m:
                    epoch, it, total, loss, prec1 = m.groups()
                    epoch, it = int(epoch), int(it)
                    prev = train_best_iter.get(epoch)
                    if prev is None or it > prev[0]:
                        train_best_iter[epoch] = (it, float(loss), float(prec1))
                    continue

                m = TEST_RESULTS_RE.search(line)
                if m:
                    acc = m.group("prec1") or m.group("acc")
                    current["val_prec1"], current["val_loss"] = float(acc), float(m.group("loss"))
                    continue

                m = AUC_RE.search(line)
                if m:
                    current["auc"] = float(m.group(1)) if m.group(1) != "nan" else float("nan")
                    continue

                if "Default Threshold" in line:
                    section = "default"
                    # fall through -- two_stream_fusion.py's version of this
                    # line also carries the Sens/Spec values inline (unlike
                    # main_tsn.py, which prints this label alone on its line)
                if "Optimal Threshold" in line:
                    section = "optimal"
                    # (same fall-through reason)

                if section in ("default", "optimal"):
                    m = FIELD_RE.search(line)
                    if m:
                        key = f"{section}_{m.group(1).lower().replace('-', '')}"
                        current[key] = float(m.group(2)) if m.group(2) != "nan" else float("nan")
                        continue

                    m = FIELD_INLINE_RE.search(line)
                    if m:
                        current[f"{section}_sensitivity"] = float(m.group(1)) if m.group(1) != "nan" else float("nan")
                        current[f"{section}_specificity"] = float(m.group(2)) if m.group(2) != "nan" else float("nan")
                        # two_stream_fusion.py's optimal-threshold line is the
                        # last data captured per eval block (no bare-epoch
                        # marker follows) -- flush here with a synthesized epoch.
                        if section == "optimal" and "epoch" not in current:
                            current["epoch"] = eval_freq * (len(evals) + 1)
                            evals.append(current)
                            current = {}
                            section = None
                        continue

                m = EPOCH_MARKER_RE.match(line)
                if m and current:
                    current["epoch"] = int(m.group(1))
                    evals.append(current)
                    current = {}
                    section = None

    train_epochs = sorted(train_best_iter)
    # Log epoch numbers are 0-indexed; +1 to align with the eval blocks' epoch count.
    train_x = [e + 1 for e in train_epochs]
    train_loss = [train_best_iter[e][1] for e in train_epochs]
    train_prec1 = [train_best_iter[e][2] for e in train_epochs]

    evals = [e for e in evals if "epoch" in e]
    evals.sort(key=lambda e: e["epoch"])

    return {
        "train_x": train_x,
        "train_loss": train_loss,
        "train_prec1": train_prec1,
        "evals": evals,
    }


def plot(data, out_path="documentation/training_curves.png"):
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    evals = data["evals"]
    eval_x = [e["epoch"] for e in evals]

    fig, axes = plt.subplots(4, 1, figsize=(10, 16), sharex=True)
    fig.suptitle("Training Diagnostics", fontsize=16, fontweight="bold")

    # 1. Loss
    ax = axes[0]
    ax.plot(data["train_x"], data["train_loss"], color=BLUE, lw=2, label="Train")
    ax.plot(eval_x, [e.get("val_loss") for e in evals], color=GREEN, lw=2,
            marker="o", markersize=5, label="Validation")
    ax.set_ylabel("Loss")
    ax.set_title("Train vs. Validation Loss")
    ax.legend(frameon=False)

    # 2. Accuracy
    ax = axes[1]
    ax.plot(data["train_x"], data["train_prec1"], color=BLUE, lw=2, label="Train")
    ax.plot(eval_x, [e.get("val_prec1") for e in evals], color=GREEN, lw=2,
            marker="o", markersize=5, label="Validation")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Train vs. Validation Accuracy (default 0.5 threshold)")
    ax.legend(frameon=False)

    # 3. AUC
    ax = axes[2]
    ax.axhline(0.5, color=MUTED, lw=1.5, ls="--", label="Random baseline (0.5)")
    ax.plot(eval_x, [e.get("auc") for e in evals], color=BLUE, lw=2,
            marker="o", markersize=5, label="Validation AUC")
    ax.set_ylabel("AUC")
    ax.set_ylim(0.4, 1.0)
    ax.set_title("Validation AUC")
    ax.legend(frameon=False)

    # 4. Sensitivity / Specificity at the optimal (Youden's J) threshold
    ax = axes[3]
    ax.plot(eval_x, [e.get("optimal_sensitivity") for e in evals], color=ORANGE, lw=2,
            marker="o", markersize=5, label="Sensitivity (optimal thr.)")
    ax.plot(eval_x, [e.get("optimal_specificity") for e in evals], color=VIOLET, lw=2,
            marker="o", markersize=5, label="Specificity (optimal thr.)")
    ax.set_ylabel("Rate")
    ax.set_xlabel("Epoch")
    ax.set_title("Sensitivity vs. Specificity at Optimal Threshold")
    ax.legend(frameon=False)

    for ax in axes:
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_path, dpi=150)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    paths = sys.argv[1:]
    if not paths:
        patterns = ["LOGS/train_flow_fixed*.log", "LOGS/train_flow_resume*.log"]
        paths = sorted(
            (p for pat in patterns for p in glob.glob(pat)),
            key=lambda p: __import__("os").path.getmtime(p),
        )
        if not paths:
            sys.exit("No LOGS/train_flow_fixed*/train_flow_resume*.log files found.")
        print("Using logs (chronological order):", paths)

    data = parse_logs(paths)
    if not data["train_x"]:
        sys.exit("No training lines matched in the given log(s).")
    plot(data)
