"""Stage 4 revision analyses that need no new data (paper2/stage3/review_round1.md).

RM-2  Patient-level AUROC: mean raw score per patient, original vs retrained,
      paired by seed and for the seed mean (sensitivity analysis of the primary
      outcome; the clip-level estimand weights patients by their clip count).
RM-4  MI type: test MI patients with an acute code (I21, I22, 410; hospital or
      ED) vs the rest (I23 / I25.2 only); AUROC of each against cardiac non-MI.
RM-8  Retrained model, MI vs all non-MI: AUPRC (no-skill = MI share), PPV and
      NPV at 0.5 and at the validation Youden threshold, at the test MI share.

Post hoc, descriptive; patient-level cluster bootstrap CIs as elsewhere.
Writes documentation/revision_analyses.md. Run (mimic env): python revision_analyses.py
"""
from collections import defaultdict

import numpy as np
from sklearn.metrics import average_precision_score

from build_cardiac_nonmi_cohort import ED, HOSP, read_codes
from negative_control_analysis import cluster_boot, fmt
from retraining_analysis import SEEDS, auc_col, grouped, new, old, youden

ACUTE = ("I21", "I22", "410")
COMPS = {"MI vs cardiac non-MI": ("cardiac",), "MI vs healthy": ("healthy",), "MI vs all non-MI": ("healthy", "cardiac")}


def per_patient(g):
    """Grouped clip tuples -> one tuple per patient (mean of each column)."""
    out = {}
    for k, rows in g.items():
        d = defaultdict(list)
        for p, s in rows:
            d[p].append(s)
        out[k] = [(p, tuple(np.mean(v, axis=0))) for p, v in sorted(d.items())]
    return out


def paired_table(gfun, N, O, negs):
    """Rows: per seed old/new/diff, then seed mean, with gfun(grouped) applied (clip or patient level)."""
    lines, a_old, a_new = [], [], []
    for s in SEEDS:
        g = gfun(grouped(N[s], O[s]))
        pos, neg = g["MI"], [g[k] for k in negs]
        n_, o_ = auc_col(0), auc_col(1)
        a_new.append(n_(np.array([x for _, x in pos]), *[np.array([x for _, x in q]) for q in neg]))
        a_old.append(o_(np.array([x for _, x in pos]), *[np.array([x for _, x in q]) for q in neg]))
        diff = lambda p, *n: n_(p, *n) - o_(p, *n)
        lines.append(f"| {s} | {fmt(a_old[-1], cluster_boot(o_, pos, *neg))} | "
                     f"{fmt(a_new[-1], cluster_boot(n_, pos, *neg))} | "
                     f"{fmt(a_new[-1] - a_old[-1], cluster_boot(diff, pos, *neg))} |")
    g6 = gfun(grouped(*(N[s] for s in SEEDS), *(O[s] for s in SEEDS)))
    mean_diff = lambda p, *n: np.mean([auc_col(i)(p, *n) - auc_col(i + 3)(p, *n) for i in range(3)])
    ci = cluster_boot(mean_diff, g6["MI"], *[g6[k] for k in negs])
    lines.append(f"| mean ± SD | {np.mean(a_old):.3f} ± {np.std(a_old, ddof=1):.3f} | "
                 f"{np.mean(a_new):.3f} ± {np.std(a_new, ddof=1):.3f} | {fmt(np.mean(a_new) - np.mean(a_old), ci)} |")
    return lines


def main():
    test = {line.split()[0] for line in open("retrain/test_list.txt")}
    N = {s: new(s) for s in SEEDS}
    O = {s: old(s, test) for s in SEEDS}
    out = ["# Revision analyses (Stage 4, post hoc, descriptive)", "",
           "Script: `revision_analyses.py`. Same test clips and scores as `retraining_results.md`; "
           "95% CIs are patient-level cluster bootstraps (2,000 resamples).", ""]

    # RM-2
    g = per_patient(grouped(N[42]))
    out += ["## RM-2. Patient-level AUROC (mean raw score per patient)", "",
            f"Patients: MI {len(g['MI'])}, healthy {len(g['healthy'])}, cardiac non-MI {len(g['cardiac'])}.", ""]
    for name, negs in COMPS.items():
        out += [f"### {name}", "", "| Seed | Original | Retrained | Retrained − original |", "|---|---|---|---|"]
        out += paired_table(per_patient, N, O, negs) + [""]

    # RM-4
    ids = {p[1:] for p in {p for p, _ in grouped(N[42])["MI"]}}
    codes = read_codes(HOSP, ids, defaultdict(set))
    read_codes(ED, ids, codes)
    acute = {"p" + s for s in ids if any(c.startswith(ACUTE) for c in codes[s])}
    out += ["## RM-4. MI type (test MI patients)", "",
            f"Acute code (I21, I22, 410): {len(acute)} of {len(ids)} patients; "
            f"I23 / I25.2 only: {len(ids) - len(acute)}. AUROC against cardiac non-MI (clip level).", "",
            "| Model | Seed | Acute MI | I23 / I25.2 only |", "|---|---|---|---|"]
    for name, maps in (("original", O), ("retrained", N)):
        means = [[], []]
        for s in SEEDS:
            g = grouped(maps[s])
            parts = ([x for x in g["MI"] if x[0] in acute], [x for x in g["MI"] if x[0] not in acute])
            cells = []
            for i, pos in enumerate(parts):
                a = auc_col(0)(np.array([x for _, x in pos]), np.array([x for _, x in g["cardiac"]]))
                means[i].append(a)
                cells.append(fmt(a, cluster_boot(auc_col(0), pos, g["cardiac"])))
            out.append(f"| {name} | {s} | " + " | ".join(cells) + " |")
        out.append(f"| {name} | mean | {np.mean(means[0]):.3f} | {np.mean(means[1]):.3f} |")
    n_clips = [sum(x[0] in acute for x in grouped(N[42])["MI"]), sum(x[0] not in acute for x in grouped(N[42])["MI"])]
    out += ["", f"Clips: acute {n_clips[0]}, I23 / I25.2 only {n_clips[1]}.", ""]

    # RM-8
    out += ["## RM-8. Retrained model, MI vs all non-MI: AUPRC, PPV, NPV (clip level)", ""]
    g = grouped(N[42])
    share = len(g["MI"]) / sum(len(v) for v in g.values())
    out += [f"Test MI share {share:.3f} (no-skill AUPRC).", "",
            "| Seed | AUPRC | PPV at 0.5 | NPV at 0.5 | Youden | PPV at Youden | NPV at Youden |", "|---|---|---|---|---|---|---|"]
    for s in SEEDS:
        g = grouped(N[s])
        pos, neg = g["MI"], g["healthy"] + g["cardiac"]
        ap = lambda p, n: average_precision_score(np.r_[np.ones(len(p)), np.zeros(len(n))], np.r_[p[:, 0], n[:, 0]])
        ppv = lambda t: lambda p, n: np.sum(p[:, 0] >= t) / max(1, np.sum(p[:, 0] >= t) + np.sum(n[:, 0] >= t))
        npv = lambda t: lambda p, n: np.sum(n[:, 0] < t) / max(1, np.sum(n[:, 0] < t) + np.sum(p[:, 0] < t))
        P, Q = np.array([x for _, x in pos]), np.array([x for _, x in neg])
        y = youden(s)
        cells = [fmt(f(P, Q), cluster_boot(f, pos, neg)) for f in (ap, ppv(0.5), npv(0.5))]
        cells += [f"{y:.4f}"] + [fmt(f(P, Q), cluster_boot(f, pos, neg)) for f in (ppv(y), npv(y))]
        out.append(f"| {s} | " + " | ".join(cells) + " |")

    open("documentation/revision_analyses.md", "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
