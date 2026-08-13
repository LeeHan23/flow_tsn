"""Offline decision-threshold recalibration -- no retraining needed.

The deployed Flow model's Youden's-J threshold (api.py's OPTIMAL_THRESHOLD =
0.7685) was fit once on this project's own MIMIC-IV validation split.
Youden's-J optimality shifts with a population's disease prevalence and
label-noise profile, so a new site's validation predictions should get their
own threshold rather than reusing MIMIC's unchanged.

Usage:
    mamba run -n mimic python3 recalibrate_threshold.py predictions_val_<site>.csv

Input CSV format matches main_tsn.py's validate() dump (also consumed by
analyze_predictions.py): video_path,label,score -- produce it by running
inference on the new site's labeled VALIDATION set (not test) via
`main_tsn.py --evaluate`.
"""
import sys

from sklearn.metrics import confusion_matrix, roc_curve

from analyze_predictions import load


def recalibrate(labels, scores):
    fpr, tpr, thresholds = roc_curve(labels, scores)
    best_idx = (tpr - fpr).argmax()
    threshold = float(thresholds[best_idx])
    preds = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, preds).ravel()
    sens = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    return threshold, sens, spec


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)
    labels, scores = load(sys.argv[1])
    threshold, sens, spec = recalibrate(labels, scores)

    print(f"n = {len(labels)} (pos={labels.sum()}, neg={len(labels) - labels.sum()}, "
          f"prevalence={labels.mean():.4f})")
    print(f"Recalibrated Youden's-J threshold = {threshold:.4f}")
    print(f"  Sensitivity at this threshold: {sens:.4f}")
    print(f"  Specificity at this threshold: {spec:.4f}")
    print()
    print("Fit this threshold on a VALIDATION set only, then apply it unchanged "
          "to a held-out test set from the same site -- never re-fit it on the "
          "test set itself (the same leakage main_tsn.py's validate() already "
          "guards against for the original MIMIC split).")
    print(f"To deploy: update api.py's OPTIMAL_THRESHOLD to {threshold:.4f} (and "
          f"THIS_CHECKPOINT_TEST_AUC / SEEDED_*_TEST_AUC, if the model itself was "
          f"also retrained on this site's data).")


if __name__ == '__main__':
    main()
