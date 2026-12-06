"""Calibration of raw vs Platt-scaled scores on a held-out test CSV: Brier,
calibration-in-the-large (mean predicted - observed), logistic calibration
intercept/slope, and a reliability diagram. Platt is fit on the validation
CSV only (same fit as fit_platt_scaling.py).

Usage:
    mamba run -n mimic python3 calibration_report.py predictions_val_seeded42.csv predictions_test_seeded42.csv documentation/calibration_seeded42.png
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

from analyze_predictions import load
from fit_platt_scaling import fit_platt


def calibration_slope_intercept(labels, probs):
    # Logistic recalibration of logit(p): slope 1 / intercept 0 = perfect.
    p = np.clip(probs, 1e-6, 1 - 1e-6)
    logit = np.log(p / (1 - p)).reshape(-1, 1)
    lr = LogisticRegression(C=1e6).fit(logit, labels)
    return float(lr.intercept_[0]), float(lr.coef_[0][0])


def main():
    if len(sys.argv) != 4:
        print(__doc__)
        sys.exit(1)
    val_labels, val_scores = load(sys.argv[1])
    labels, raw = load(sys.argv[2])
    platt = fit_platt(val_labels, val_scores).predict_proba(raw.reshape(-1, 1))[:, 1]

    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot([0, 1], [0, 1], "k:", lw=1, label="Perfect calibration")
    for name, probs, style in (("Raw sigmoid", raw, "o-"), ("Platt-scaled", platt, "s-")):
        intercept, slope = calibration_slope_intercept(labels, probs)
        print(f"{name}: Brier={brier_score_loss(labels, probs):.4f} "
              f"mean_pred={probs.mean():.3f} observed={labels.mean():.3f} "
              f"calib_intercept={intercept:.3f} calib_slope={slope:.3f}")
        frac_pos, mean_pred = calibration_curve(labels, probs, n_bins=10, strategy="quantile")
        print("  bins (mean predicted -> observed): "
              + ", ".join(f"{p:.3f}->{o:.3f}" for p, o in zip(mean_pred, frac_pos)))
        ax.plot(mean_pred, frac_pos, style, ms=4, label=name)
    ax.set_xlabel("Predicted probability of MI")
    ax.set_ylabel("Observed proportion with MI")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(sys.argv[3], dpi=300)
    print(f"Saved {sys.argv[3]}")


if __name__ == "__main__":
    main()
