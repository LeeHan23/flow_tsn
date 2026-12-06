"""Smoke test for fit_platt_scaling.py -- synthetic data, no GPU needed.
Run: python3 test_fit_platt_scaling.py
"""
import numpy as np
from sklearn.metrics import brier_score_loss, roc_auc_score

from fit_platt_scaling import fit_platt, apply_platt


def test_platt_preserves_rank_order():
    # Monotonic transform must not change AUC -- if it does, the fit is buggy.
    rng = np.random.RandomState(0)
    labels = rng.binomial(1, 0.85, 500)
    scores = np.clip(labels * 0.3 + rng.uniform(0.4, 0.7, 500), 0, 1)
    model = fit_platt(labels, scores)
    calibrated = apply_platt(model, scores)
    assert abs(roc_auc_score(labels, scores) - roc_auc_score(labels, calibrated)) < 1e-9


def test_platt_improves_calibration_on_miscalibrated_scores():
    # Scores deliberately compressed toward the mean (like WeightedRandomSampler
    # bias) -- fitting on one half and applying to the other should still lower
    # Brier score on the held-out half.
    rng = np.random.RandomState(1)
    n = 2000
    true_prob = rng.uniform(0, 1, n)
    labels = (rng.uniform(0, 1, n) < true_prob).astype(int)
    scores = 0.5 + 0.4 * (true_prob - 0.5)
    model = fit_platt(labels[:1000], scores[:1000])
    calibrated = apply_platt(model, scores[1000:])
    raw_brier = brier_score_loss(labels[1000:], scores[1000:])
    cal_brier = brier_score_loss(labels[1000:], calibrated)
    assert cal_brier < raw_brier, (cal_brier, raw_brier)


if __name__ == '__main__':
    test_platt_preserves_rank_order()
    test_platt_improves_calibration_on_miscalibrated_scores()
    print("All fit_platt_scaling.py smoke tests passed.")
