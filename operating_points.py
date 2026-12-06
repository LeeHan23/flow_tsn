"""Leak-free operating-point table for one checkpoint: Youden's-J threshold
selected on the VALIDATION predictions, then applied unchanged to the TEST
predictions, alongside the default 0.5 threshold. Every threshold metric gets
a 95% bootstrap CI (test set resampled, threshold held fixed).

Usage:
    mamba run -n mimic python3 operating_points.py predictions_val_seeded42.csv predictions_test_seeded42.csv
"""
import sys

import numpy as np
from sklearn.metrics import confusion_matrix

from analyze_predictions import load
from recalibrate_threshold import recalibrate


def metrics_at(labels, scores, threshold):
    tn, fp, fn, tp = confusion_matrix(labels, (scores >= threshold).astype(int), labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if tp + fn else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    ppv = tp / (tp + fp) if tp + fp else float("nan")
    npv = tn / (tn + fn) if tn + fn else float("nan")
    f1 = 2 * ppv * sens / (ppv + sens) if ppv + sens else float("nan")
    return dict(accuracy=(tp + tn) / len(labels), sensitivity=sens, specificity=spec,
                ppv=ppv, npv=npv, f1=f1, tp=tp, fp=fp, fn=fn, tn=tn)


def bootstrap_ci(labels, scores, threshold, n_boot=5000, seed=42):
    rng = np.random.RandomState(seed)
    keys = ["accuracy", "sensitivity", "specificity", "ppv", "npv", "f1"]
    draws = {k: [] for k in keys}
    for _ in range(n_boot):
        idx = rng.randint(0, len(labels), len(labels))
        m = metrics_at(labels[idx], scores[idx], threshold)
        for k in keys:
            draws[k].append(m[k])
    return {k: tuple(np.nanpercentile(draws[k], [2.5, 97.5])) for k in keys}


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(1)
    val_labels, val_scores = load(sys.argv[1])
    test_labels, test_scores = load(sys.argv[2])
    youden, _, _ = recalibrate(val_labels, val_scores)

    print(f"Validation: {sys.argv[1]} (n={len(val_labels)}); Test: {sys.argv[2]} (n={len(test_labels)})")
    print(f"Youden's-J threshold selected on validation only: {youden:.4f}\n")
    print("| Metric | Default (0.5) | Youden's J, validation-selected (%.4f) |" % youden)
    print("|---|---|---|")
    results = [(metrics_at(test_labels, test_scores, t), bootstrap_ci(test_labels, test_scores, t))
               for t in (0.5, youden)]
    for key in ["accuracy", "sensitivity", "specificity", "ppv", "npv", "f1"]:
        cells = [f"{m[key]:.4f} [{ci[key][0]:.4f}, {ci[key][1]:.4f}]" for m, ci in results]
        print(f"| {key} | {cells[0]} | {cells[1]} |")
    for m, t in zip((r[0] for r in results), (0.5, youden)):
        print(f"\nConfusion at {t:.4f}: TP={m['tp']} FP={m['fp']} FN={m['fn']} TN={m['tn']}")


if __name__ == "__main__":
    main()
