"""E1/E2/E3/E4 analysis (documentation/TRANSFER_EXPERIMENTS_PLAN.md): HMC-QU raw 7-fold CV,
three init arms x seeds 42/123/2026:
  scratch = ImageNet init, full training
  mimicft = MIMIC init, full fine-tuning
  frozen  = MIMIC init, backbone frozen, head-only fine-tuning
Per arm/seed: pooled out-of-fold AUROC + bootstrap CI. Per arm: seed-averaged score.
Paired arm comparisons: delta AUROC (paired bootstrap CI + DeLong p) on seed-averaged
scores, plus per-seed deltas and paired per-fold wins.
    python compare_transfer_arms.py
"""
import glob
import os

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

from summarise_hmcqu_cv import CV, load

SEEDS = (42, 123, 2026)
FOLDER = {  # (arm, seed) -> hmcqu_cv folder; seed-42 scratch/mimicft are Run 11's
    ('scratch', 42): 'scratch_raw', ('mimicft', 42): 'mimicft_raw',
    **{(a, s): f'{a}_raw_s{s}' for a in ('scratch', 'mimicft') for s in (123, 2026)},
    **{('frozen', s): f'mimicft_raw_frozen_s{s}' for s in SEEDS},
    # E3: ResNet-50, Kinetics-400 flow init vs ImageNet init
    **{(a, s): f'{a}_raw_s{s}' for a in ('kinetics50', 'scratch50') for s in SEEDS},
    # E4: learning curve, 10/25/50% of each training fold
    **{(f'{a}_frac{p}', s): f'{a}_raw_frac{p}_s{s}'
       for a in ('scratch', 'mimicft') for p in (10, 25, 50) for s in SEEDS},
}
ARMS = list(dict.fromkeys(a for a, _ in FOLDER))
PAIRS = (('mimicft', 'scratch'), ('frozen', 'scratch'), ('mimicft', 'frozen'),
         ('kinetics50', 'scratch50'),
         *((f'mimicft_frac{p}', f'scratch_frac{p}') for p in (10, 25, 50)))


def delong(y, a, b):
    """Two correlated ROC AUCs on the same cases (DeLong et al., 1988; Sun & Xu, 2014).
    Returns (auc_a, auc_b, two-sided p for auc_a == auc_b)."""
    pos, neg = y == 1, y == 0

    def components(s):  # placement values V10 (per positive), V01 (per negative)
        sp, sn = s[pos][:, None], s[neg][None, :]
        psi = (sp > sn) + 0.5 * (sp == sn)
        return psi.mean(1), psi.mean(0), psi.mean()

    v10a, v01a, auc_a = components(a)
    v10b, v01b, auc_b = components(b)
    s10 = np.cov(np.vstack([v10a, v10b]))
    s01 = np.cov(np.vstack([v01a, v01b]))
    cov = s10 / pos.sum() + s01 / neg.sum()
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    p = 1.0 if var <= 0 else 2 * norm.sf(abs(auc_a - auc_b) / np.sqrt(var))
    return auc_a, auc_b, p


def boot_ci(y, a, b=None, n=2000, seed=0):
    """Bootstrap 95% CI of AUC(a), or of AUC(a) - AUC(b) with paired resampling."""
    rng, stats = np.random.default_rng(seed), []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        v = roc_auc_score(y[i], a[i])
        stats.append(v if b is None else v - roc_auc_score(y[i], b[i]))
    return np.percentile(stats, [2.5, 97.5])


def available():
    """{(arm, seed): df} for configs with all 7 folds finished."""
    out = {}
    for key, folder in FOLDER.items():
        if not glob.glob(os.path.join(CV, folder, 'predictions_test_fold*.csv')):
            continue
        d = load(folder)
        if d.fold.nunique() == 7:
            out[key] = d.sort_values('name').reset_index(drop=True)
    return out


def main():
    runs = available()
    rows = []
    for (arm, s), d in sorted(runs.items()):
        lo, hi = boot_ci(d.label.values, d.score.values)
        folds = [roc_auc_score(g.label, g.score) for _, g in d.groupby('fold')]
        rows.append(dict(arm=arm, seed=s, n=len(d),
                         pooled_auc=f'{roc_auc_score(d.label, d.score):.3f} [{lo:.3f}, {hi:.3f}]',
                         fold_auc=f'{np.mean(folds):.3f} ± {np.std(folds, ddof=1):.3f}'))
    print('Per arm / seed (pooled out-of-fold AUROC, bootstrap 95% CI):')
    print(pd.DataFrame(rows).to_string(index=False))

    # Seed-averaged scores per arm (only arms with all 3 seeds).
    avg, seed_auc = {}, []
    for arm in ARMS:
        ds = [runs[(arm, s)] for s in SEEDS if (arm, s) in runs]
        if len(ds) < len(SEEDS):
            print(f'\n{arm}: {len(ds)}/{len(SEEDS)} seeds finished, skipped from seed-averaged analysis')
            continue
        assert all((x.name.values == ds[0].name.values).all() for x in ds)
        aucs = [roc_auc_score(x.label, x.score) for x in ds]
        avg[arm] = ds[0].assign(score=np.mean([x.score.values for x in ds], axis=0))
        y, p = avg[arm].label.values, avg[arm].score.values
        lo, hi = boot_ci(y, p)
        seed_auc.append(dict(arm=arm, pooled_auc_mean_sd=f'{np.mean(aucs):.3f} ± {np.std(aucs, ddof=1):.3f}',
                             seed_avg_score_auc=f'{roc_auc_score(y, p):.3f} [{lo:.3f}, {hi:.3f}]'))
    if seed_auc:
        print('\nAcross seeds:')
        print(pd.DataFrame(seed_auc).to_string(index=False))

    rows = []
    for a, b in PAIRS:
        if a not in avg or b not in avg:
            continue
        y = avg[a].label.values
        auc_a, auc_b, p = delong(y, avg[a].score.values, avg[b].score.values)
        lo, hi = boot_ci(y, avg[a].score.values, avg[b].score.values)
        per_seed = [roc_auc_score(runs[(a, s)].label, runs[(a, s)].score)
                    - roc_auc_score(runs[(b, s)].label, runs[(b, s)].score) for s in SEEDS]
        wins = ties = 0
        for s in SEEDS:
            for k in range(7):
                fa = runs[(a, s)][runs[(a, s)].fold == k]
                fb = runs[(b, s)][runs[(b, s)].fold == k]
                da, db = roc_auc_score(fa.label, fa.score), roc_auc_score(fb.label, fb.score)
                wins += da > db
                ties += da == db
        rows.append(dict(comparison=f'{a} - {b}', delta_auc=f'{auc_a - auc_b:+.3f}',
                         paired_boot_ci=f'[{lo:+.3f}, {hi:+.3f}]', delong_p=f'{p:.2g}',
                         per_seed_delta=' / '.join(f'{x:+.3f}' for x in per_seed),
                         fold_wins=f'{wins}/{len(SEEDS) * 7} (ties {ties})'))
    if rows:
        print('\nPaired comparisons (seed-averaged scores, n=162):')
        out = pd.DataFrame(rows)
        print(out.to_string(index=False))
        out.to_csv(os.path.join(CV, 'transfer_comparison.csv'), index=False)


if __name__ == '__main__':
    main()
