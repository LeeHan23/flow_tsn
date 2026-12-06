"""Assert-based check for compare_transfer_arms.delong: AUCs match sklearn, identical
scores give p=1, a strong vs. random scorer gives a small p.   python test_compare_transfer_arms.py"""
import numpy as np
from sklearn.metrics import roc_auc_score

from compare_transfer_arms import delong

rng = np.random.default_rng(0)
y = np.r_[np.ones(90), np.zeros(70)].astype(int)
good = y + rng.normal(0, 0.7, len(y))
noise = rng.normal(0, 1, len(y))

auc_a, auc_b, p = delong(y, good, noise)
assert abs(auc_a - roc_auc_score(y, good)) < 1e-12
assert abs(auc_b - roc_auc_score(y, noise)) < 1e-12
assert p < 1e-4, p
assert delong(y, good, good)[2] == 1.0
print('ok')
