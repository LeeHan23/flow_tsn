"""Platt-scaling calibration for TSN scores -- fit on VALIDATION predictions
only, apply to TEST predictions, report before/after calibration quality.
Same val/test leakage discipline as recalibrate_threshold.py: never fit on
the set you're evaluating calibration on.

Usage:
    mamba run -n mimic python3 fit_platt_scaling.py predictions_val_<x>.csv predictions_test_<x>.csv
"""
import sys

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

from analyze_predictions import load


def fit_platt(val_labels, val_scores):
    model = LogisticRegression()
    model.fit(val_scores.reshape(-1, 1), val_labels)
    return model


def apply_platt(model, scores):
    return model.predict_proba(scores.reshape(-1, 1))[:, 1]


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(1)
    val_labels, val_scores = load(sys.argv[1])
    test_labels, test_scores = load(sys.argv[2])

    model = fit_platt(val_labels, val_scores)
    calibrated = apply_platt(model, test_scores)

    raw_brier = brier_score_loss(test_labels, test_scores)
    cal_brier = brier_score_loss(test_labels, calibrated)
    raw_auc = roc_auc_score(test_labels, test_scores)
    cal_auc = roc_auc_score(test_labels, calibrated)

    print(f"Fit on {sys.argv[1]} (n={len(val_labels)}), applied to {sys.argv[2]} (n={len(test_labels)})")
    print(f"Test Brier: raw={raw_brier:.4f} -> calibrated={cal_brier:.4f}  (lower is better)")
    print(f"Test AUC:   raw={raw_auc:.4f} -> calibrated={cal_auc:.4f}  (should match -- monotonic transform)")

    if abs(raw_auc - cal_auc) > 0.01:
        print("WARNING: AUC shifted more than expected for a monotonic transform -- check for a bug.")
    if cal_brier >= raw_brier:
        print("WARNING: calibration did not improve Brier score on this test set -- "
              "val set may be too small/unrepresentative, or scores were already calibrated.")
    else:
        print(f"To deploy: apply model.predict_proba(score)[:, 1] "
              f"(intercept={model.intercept_[0]:.4f}, coef={model.coef_[0][0]:.4f}) "
              f"to raw scores before displaying them as risk probabilities.")


if __name__ == '__main__':
    main()
