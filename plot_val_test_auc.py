"""
Plot validation vs. held-out test AUC across Run 4 checkpoints, to check for
overfitting (val AUC pulling away from test AUC as training progresses).

Reads a CSV of `epoch,val_auc,test_auc` (one row per saved checkpoint,
produced by re-evaluating each check_point/myrun_flow_es_flow_epoch_*
checkpoint against both mimic_val_list.txt and mimic_test_list.txt).

Usage:
    mamba run -n mimic python3 plot_val_test_auc.py <csv_path>
"""
import sys
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE = "#2a78d6"
ORANGE = "#eb6834"
GRID = "#e1e0d9"


def load(csv_path):
    epochs, val_auc, test_auc = [], [], []
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            epochs.append(int(row["epoch"]))
            val_auc.append(float(row["val_auc"]))
            test_auc.append(float(row["test_auc"]))
    return epochs, val_auc, test_auc


def plot(epochs, val_auc, test_auc, out_path="documentation/val_test_auc.png"):
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(epochs, val_auc, color=BLUE, lw=2, marker="o", markersize=4, label="Validation AUC")
    ax.plot(epochs, test_auc, color=ORANGE, lw=2, marker="o", markersize=4, label="Test AUC (held-out)")

    gap = [v - t for v, t in zip(val_auc, test_auc)]
    best_idx = max(range(len(val_auc)), key=lambda i: val_auc[i])
    ax.axvline(epochs[best_idx], color="#898781", lw=1.2, ls=":",
               label=f"Best checkpoint (epoch {epochs[best_idx]})")

    ax.set_xlabel("Epoch")
    ax.set_ylabel("AUC")
    ax.set_title(
        f"Run 4: Validation vs. Held-Out Test AUC\n"
        f"(mean val-test gap: {sum(gap)/len(gap):+.4f} — a stable, small gap means no overfitting)",
        fontsize=13, fontweight="bold"
    )
    ax.legend(frameon=False, loc="lower right")
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: plot_val_test_auc.py <csv_path>")
    epochs, val_auc, test_auc = load(sys.argv[1])
    plot(epochs, val_auc, test_auc)
