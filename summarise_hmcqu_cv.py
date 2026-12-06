"""Summarise the HMC-QU 7-fold CV campaign (hmcqu_cv/run_cv.sh).

Per config: per-fold AUC (mean +/- SD), pooled out-of-fold AUC with bootstrap
95% CI, AUPRC, and pooled sens/spec at 0.5 and at each fold's val-selected
threshold. Raw configs are also scored on the 109 masked clips only, for a
like-for-like comparison with masked. Frozen-MIMIC external results are the
reference rows.

    python summarise_hmcqu_cv.py
"""
import glob
import os
import re

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = os.path.dirname(os.path.abspath(__file__))
CV = os.path.join(ROOT, 'hmcqu_cv')
MASKED = {l.split()[0].split('/')[1] for l in open(os.path.join(ROOT, 'hmcqu_masked_ext_test_list.txt'))}


def load(cfg):
    dfs = []
    for f in sorted(glob.glob(os.path.join(CV, cfg, 'predictions_test_fold*.csv'))):
        k = int(re.search(r'fold(\d+)', f).group(1))
        log = open(os.path.join(CV, cfg, 'LOGS', f'fold{k}_eval.log')).read()
        d = pd.read_csv(f).assign(fold=k, thr=float(re.search(r'Using fixed threshold ([0-9.]+)', log).group(1)))
        dfs.append(d)
    d = pd.concat(dfs)
    d['name'] = d.video_path.str.split('/').str[1]
    return d


def boot_ci(y, p, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    s = [roc_auc_score(y[i], p[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(n)) if len(set(y[i])) == 2]
    return np.percentile(s, [2.5, 97.5])


def sens_spec(y, pred):
    return pred[y == 1].mean(), 1 - pred[y == 0].mean()


def row(label, d):
    y, p = d.label.values, d.score.values
    folds = [roc_auc_score(g.label, g.score) for _, g in d.groupby('fold')] if 'fold' in d else []
    lo, hi = boot_ci(y, p)
    s5, c5 = sens_spec(y, p >= 0.5)
    r = dict(config=label, n=len(y), MI=int(y.sum()),
             fold_auc=f'{np.mean(folds):.3f} ± {np.std(folds, ddof=1):.3f}' if folds else '—',
             pooled_auc=f'{roc_auc_score(y, p):.3f} [{lo:.3f}, {hi:.3f}]',
             auprc=f'{average_precision_score(y, p):.3f}', sens_spec_0_5=f'{s5:.2f} / {c5:.2f}')
    if 'thr' in d:
        st, ct = sens_spec(y, p >= d.thr.values)
        r['sens_spec_valthr'] = f'{st:.2f} / {ct:.2f}'
    return r


def main():
    rows = []
    for inp in ('raw', 'masked'):
        for arm in ('scratch', 'mimicft'):
            cfg = f'{arm}_{inp}'
            if not glob.glob(os.path.join(CV, cfg, 'predictions_test_fold*.csv')):
                continue
            d = load(cfg)
            rows.append(row(f'{cfg} ({d.fold.nunique()} folds)', d))
            if inp == 'raw':
                rows.append(row(f'{cfg} @109 masked clips', d[d.name.isin(MASKED)]))
    # Reference: frozen MIMIC checkpoints, no HMC-QU training (mean over 3 seeds' scores).
    for tag, f in (('frozen MIMIC raw', 'hmcqu_raw_ext'), ('frozen MIMIC masked', 'hmcqu_masked_ext')):
        ds = [pd.read_csv(os.path.join(ROOT, f'predictions_test_{f}_seeded{s}.csv')) for s in (42, 123, 2026)]
        d = ds[0].assign(score=np.mean([x.score.values for x in ds], axis=0))
        rows.append(row(f'{tag} (3-seed mean score)', d))
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    out.to_csv(os.path.join(CV, 'summary.csv'), index=False)


if __name__ == '__main__':
    main()
