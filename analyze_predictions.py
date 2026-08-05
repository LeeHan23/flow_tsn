"""Offline analysis of a raw prediction CSV dumped by main_tsn.py's validate()
(video_path,label,score). No GPU/retraining needed. Computes:
  - point AUC + bootstrap 95% CI
  - AUPRC (average precision) + precision-recall curve
  - calibration curve (reliability diagram) + Brier score
Usage: mamba run -n mimic python3 analyze_predictions.py predictions_test_myrun_flow_es.csv
"""
import sys
import csv
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (roc_auc_score, average_precision_score,
                              precision_recall_curve, brier_score_loss)
from sklearn.calibration import calibration_curve


def load(path):
    labels, scores = [], []
    with open(path) as f:
        for row in csv.DictReader(f):
            labels.append(int(row['label']))
            scores.append(float(row['score']))
    return np.array(labels), np.array(scores)


def bootstrap_auc_ci(labels, scores, n_boot=5000, seed=42):
    rng = np.random.RandomState(seed)
    n = len(labels)
    aucs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.randint(0, n, n)
        if len(np.unique(labels[idx])) < 2:
            aucs[i] = np.nan
            continue
        aucs[i] = roc_auc_score(labels[idx], scores[idx])
    aucs = aucs[~np.isnan(aucs)]
    return np.percentile(aucs, 2.5), np.percentile(aucs, 97.5)


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)
    csv_path = sys.argv[1]
    labels, scores = load(csv_path)
    tag = csv_path.replace('predictions_', '').replace('.csv', '')

    auc = roc_auc_score(labels, scores)
    lo, hi = bootstrap_auc_ci(labels, scores)
    print(f"n = {len(labels)} (pos={labels.sum()}, neg={len(labels) - labels.sum()})")
    print(f"AUC = {auc:.4f}  (95% bootstrap CI: [{lo:.4f}, {hi:.4f}], n_boot=5000)")

    ap = average_precision_score(labels, scores)
    brier = brier_score_loss(labels, scores)
    print(f"AUPRC (average precision) = {ap:.4f}")
    print(f"Brier score = {brier:.4f} (lower is better-calibrated)")

    precision, recall, _ = precision_recall_curve(labels, scores)
    frac_pos, mean_pred = calibration_curve(labels, scores, n_bins=10, strategy='uniform')

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    axes[0].plot(recall, precision, label=f'AP = {ap:.4f}')
    axes[0].axhline(labels.mean(), linestyle='--', color='gray', label='Chance (prevalence)')
    axes[0].set_xlabel('Recall')
    axes[0].set_ylabel('Precision')
    axes[0].set_title(f'Precision-Recall ({tag})')
    axes[0].legend()

    axes[1].plot(mean_pred, frac_pos, marker='o', label=f'Model (Brier={brier:.4f})')
    axes[1].plot([0, 1], [0, 1], linestyle='--', color='gray', label='Perfect calibration')
    axes[1].set_xlabel('Mean predicted probability')
    axes[1].set_ylabel('Fraction of positives')
    axes[1].set_title(f'Calibration ({tag})')
    axes[1].legend()

    fig.tight_layout()
    out_path = f'documentation/pr_calibration_{tag}.png'
    fig.savefig(out_path, dpi=150)
    print(f"Saved PR + calibration figure to {out_path}")


if __name__ == '__main__':
    main()
