"""E5a (documentation/TRANSFER_EXPERIMENTS_PLAN.md): can recalibration alone (no retraining)
rescue the frozen MIMIC model on HMC-QU?

1. AUROC is invariant to any monotonic recalibration (Platt, threshold shift), so the frozen
   model's ranking ceiling is its raw AUROC.
2. Oracle threshold: the best Youden's J any threshold could reach, chosen on the test clips
   themselves (optimistic by construction), vs the fine-tuned model at its honest
   fold-validation thresholds and at 0.5.
3. Platt scaling fit out-of-fold (same 7 folds as hmcqu_cv): Brier before/after.

    python recalibration_ceiling.py
"""
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve

from summarise_hmcqu_cv import CV, load

ROOT = os.path.dirname(os.path.abspath(__file__))


def frozen_scores():
    ds = [pd.read_csv(os.path.join(ROOT, f'predictions_test_hmcqu_raw_ext_seeded{s}.csv')) for s in (42, 123, 2026)]
    d = ds[0].assign(score=np.mean([x.score.values for x in ds], axis=0))
    d['name'] = d.video_path.str.split('/').str[1]
    return d


def youden(y, pred):
    sens, spec = pred[y == 1].mean(), 1 - pred[y == 0].mean()
    return sens, spec, sens + spec - 1


def main():
    fz = frozen_scores()
    ft = load('mimicft_raw')  # seed 42, 7 folds, carries fold + fold-val threshold
    fz = fz.set_index('name').loc[ft.name].reset_index()
    y, s = fz.label.values, fz.score.values

    fpr, tpr, thr = roc_curve(y, s)
    j = tpr - fpr
    k = j.argmax()
    rows = [dict(model='frozen MIMIC (3-seed mean score)', auroc=roc_auc_score(y, s),
                 setting=f'ORACLE threshold {thr[k]:.3f} (tuned on test)', sens=tpr[k], spec=1 - fpr[k], J=j[k])]
    for label, pred in (('fold-val thresholds', ft.score.values >= ft.thr.values), ('0.5', ft.score.values >= 0.5)):
        se, sp, jj = youden(ft.label.values, pred)
        rows.append(dict(model='MIMIC-init full fine-tune (seed 42)', auroc=roc_auc_score(ft.label, ft.score),
                         setting=label, sens=se, spec=sp, J=jj))
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    cal = np.empty_like(s)
    for f in sorted(ft.fold.unique()):
        te = (ft.fold == f).values
        lr = LogisticRegression().fit(np.log(s[~te] / (1 - s[~te]))[:, None], y[~te])
        cal[te] = lr.predict_proba(np.log(s[te] / (1 - s[te]))[:, None])[:, 1]
    print(f'\nFrozen MIMIC, out-of-fold Platt: AUROC {roc_auc_score(y, s):.3f} -> {roc_auc_score(y, cal):.3f} '
          f'(pooled across folds), Brier {brier_score_loss(y, s):.3f} -> {brier_score_loss(y, cal):.3f}; '
          f'mean score {s.mean():.3f} -> {cal.mean():.3f} vs prevalence {y.mean():.3f}')


if __name__ == '__main__':
    main()
