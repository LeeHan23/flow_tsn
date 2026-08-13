"""Smoke test for recalibrate_threshold.py's Youden's-J logic -- synthetic
data, no GPU/checkpoint needed. Run: python3 test_recalibrate_threshold.py
"""
import numpy as np

from recalibrate_threshold import recalibrate


def test_perfectly_separable_scores_give_perfect_operating_point():
    labels = np.array([0, 0, 0, 1, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    threshold, sens, spec = recalibrate(labels, scores)
    assert 0.3 < threshold <= 0.7, threshold
    assert sens == 1.0 and spec == 1.0


def test_threshold_shifts_with_prevalence():
    # Same score distribution shape, but far more negatives -- Youden's J
    # threshold should still land strictly between the two score clusters.
    labels = np.array([0] * 20 + [1] * 3)
    scores = np.concatenate([np.linspace(0.05, 0.35, 20), np.array([0.8, 0.85, 0.9])])
    threshold, sens, spec = recalibrate(labels, scores)
    assert 0.35 < threshold <= 0.8, threshold


if __name__ == "__main__":
    test_perfectly_separable_scores_give_perfect_operating_point()
    test_threshold_shifts_with_prevalence()
    print("All recalibrate_threshold.py smoke tests passed.")
