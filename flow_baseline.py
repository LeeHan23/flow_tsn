"""Cheap, non-deep-learning baseline: summary statistics of raw optical-flow
magnitude + logistic regression. CPU-only, no GPU/training-run cost.

Tests whether gross motion magnitude alone (rather than the deep model's
learned spatial/temporal pattern) already separates MI from Normal — sharpens
the "flow encodes wall-motion signal RGB lacks" narrative either way.

Usage: mamba run -n mimic python3 flow_baseline.py
"""
import os
import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from dataset import VideoRecord
from analyze_predictions import bootstrap_auc_ci

FLOW_ROOT = 'mimic_flow'
NUM_SAMPLES = 5  # matches num_segments, evenly spaced


def load_records(list_file):
    return [VideoRecord(line.strip().split(' ')) for line in open(list_file)]


def flow_features(record):
    n = record.num_frames - 1  # flow has N-1 frames vs N raw frames
    n = max(n, 1)
    idxs = np.linspace(1, n, NUM_SAMPLES).astype(int)
    mags = []
    for idx in idxs:
        try:
            x = np.array(Image.open(os.path.join(
                FLOW_ROOT, record.path, 'flow_x_{:05d}.jpg'.format(idx))).convert('L'), dtype=np.float32) - 128.0
            y = np.array(Image.open(os.path.join(
                FLOW_ROOT, record.path, 'flow_y_{:05d}.jpg'.format(idx))).convert('L'), dtype=np.float32) - 128.0
        except FileNotFoundError:
            continue
        mags.append(np.sqrt(x ** 2 + y ** 2))
    if not mags:
        return np.zeros(4)
    mags = np.stack(mags)
    return np.array([
        mags.mean(),
        mags.std(),
        mags.max(),
        (mags > 5.0).mean(),  # fraction of pixels with non-trivial motion
    ])


def build_features(records):
    X = np.stack([flow_features(r) for r in records])
    y = np.array([r.label for r in records])
    return X, y


def main():
    print("Extracting flow-magnitude features (train/val/test)...")
    train_records = load_records('mimic_train_list.txt')
    val_records = load_records('mimic_val_list.txt')
    test_records = load_records('mimic_test_list.txt')

    X_train, y_train = build_features(train_records)
    X_val, y_val = build_features(val_records)
    X_test, y_test = build_features(test_records)

    best_C, best_val_auc, best_clf = None, -1, None
    for C in [0.001, 0.01, 0.1, 1.0, 10.0]:
        clf = LogisticRegression(C=C, class_weight='balanced', max_iter=1000)
        clf.fit(X_train, y_train)
        val_auc = roc_auc_score(y_val, clf.predict_proba(X_val)[:, 1])
        print(f"  C={C}: val AUC = {val_auc:.4f}")
        if val_auc > best_val_auc:
            best_C, best_val_auc, best_clf = C, val_auc, clf

    test_scores = best_clf.predict_proba(X_test)[:, 1]
    test_auc = roc_auc_score(y_test, test_scores)
    lo, hi = bootstrap_auc_ci(y_test, test_scores)

    print(f"\nBest C = {best_C} (val AUC {best_val_auc:.4f})")
    print(f"Baseline test AUC = {test_auc:.4f}  (95% bootstrap CI: [{lo:.4f}, {hi:.4f}])")
    print("Deep model (TSN_HMCQU, Run 4) test AUC = 0.8823 (95% CI: [0.8468, 0.9141]) for comparison.")


if __name__ == '__main__':
    main()
