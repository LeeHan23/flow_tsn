"""Pre-specified retraining analyses (paper2/retraining_plan.md, "Analyses").

New model: MI vs (healthy + cardiac non-MI), seeds 42/123/2026 (seed 123 is
the rerun under the failed-run rule). Old model: the published MI-vs-healthy
model scored on the same test clips (negative_control_analysis.load).
Ablation: EchoPrime-A4C MI vs healthy, seed 42 only (1 seed, not the planned 3).

1. AUROC MI vs cardiac non-MI per seed, mean +/- SD, paired old-vs-new
   bootstrap difference per seed and for the seed mean (interpretation rule).
2. AUROC MI vs healthy and MI vs all non-MI.
3. Sensitivity / specificity (healthy, cardiac, per cardiac subgroup) at 0.5
   and at the new validation Youden threshold.
4. Ablation vs main (seed 42).
5. Platt refit on the new validation predictions.

Every CI is a patient-level cluster bootstrap (negative_control_analysis.cluster_boot).
Paired statistics bootstrap clip-aligned score tuples, so each resample uses
the same patients for both models.

Writes documentation/retraining_results.md.
Run (mimic env): python retraining_analysis.py
"""
import csv
import re

import numpy as np
from sklearn.metrics import brier_score_loss

from fit_platt_scaling import apply_platt, fit_platt
from negative_control_analysis import NC, SUBGROUPS, auc, cluster_boot, fmt, load, patient, spec

SEEDS = (42, 123, 2026)
GROUPS = ("MI", "healthy", "cardiac")
CLASS = {"a4c_MI/": "MI", "a4c_Normal/": "healthy", "a4c_cardiac/": "cardiac"}


def preds(path):
    return {r["video_path"]: float(r["score"]) for r in csv.DictReader(open(path))}


def new(seed, variant="main"):
    return preds(f"retrain/{variant}/predictions_test_rt_{variant}_seed{seed}.csv")


def old(seed, test):
    """Old model's scores on the new test clips (same clips as negative_control_analysis.load)."""
    o = {v: s for v, s in preds(f"{NC}/eval/predictions_test_nc_seeded{seed}.csv").items() if v in test}
    assert len(o) == sum(len(x) for x in load(seed).values()), "old clips differ from the negative-control analysis"
    return o


def _cls(v):
    return next(c for p, c in CLASS.items() if v.startswith(p))


def grouped(*score_maps):
    """{group: [(patient, (s1, s2, ...))]} over the clips every map scores."""
    clips = sorted(set.intersection(*(set(m) for m in score_maps)))
    g = {k: [] for k in GROUPS}
    for v in clips:
        g[_cls(v)].append((patient(v), tuple(m[v] for m in score_maps)))
    return g


def arr(g, k, i=0):
    return np.array([s[i] for _, s in g[k]])


def auc_col(i, *negs):
    """AUROC of column i: MI vs the concatenated negative groups."""
    return lambda pos, *neg: auc(pos[:, i], np.concatenate([n[:, i] for n in neg]))


def youden(seed):
    log = open(f"retrain/main/LOGS/rt_main_seed{seed}_autorun.log").read()
    return float(re.findall(r"Using fixed threshold ([\d.]+) \(selected on Validation\)", log)[-1])


def main():
    test = {line.split()[0] for line in open("retrain/test_list.txt")}
    N = {s: new(s) for s in SEEDS}
    O = {s: old(s, test) for s in SEEDS}
    for s in SEEDS:
        assert set(N[s]) == test, f"new seed {s} does not score exactly the test list"
        assert set(O[s]) == test, f"old seed {s} clips differ from the test list: {len(set(O[s]) ^ test)}"
    g0 = grouped(N[42])
    out = ["# Retraining with cardiac non-MI controls: pre-specified results", "",
           "Plan: `paper2/retraining_plan.md`. Scores: `retrain/main/predictions_test_rt_main_seed*.csv` (new), "
           "`negative_control/eval/predictions_test_nc_seeded*.csv` (old, same clips), "
           "`retrain/ablation/predictions_test_rt_ablation_seed42.csv`. 95% CIs: patient-level cluster bootstrap, "
           "2000 resamples; paired differences resample the same patients for both models.", "",
           "| Test group | Clips | Patients |", "|---|---|---|"]
    out += [f"| {k} | {len(g0[k])} | {len({p for p, _ in g0[k]})} |" for k in GROUPS]
    out += ["", "Deviations: seed 123 is the rerun after run 1 collapsed (failed-run rule); the ablation used "
            "1 seed (42), not 3 (decided 2026-11-04); runs were paused and resumed from checkpoints "
            "(the early-stop counter restarts on resume)."]

    # 1-2. AUROC, old vs new
    comps = {"MI vs cardiac non-MI": ("cardiac",), "MI vs healthy": ("healthy",),
             "MI vs all non-MI": ("healthy", "cardiac")}
    out += ["", "## 1-2. Test AUROC, old vs new model (paired by seed)", ""]
    summary = {}
    for name, negs in comps.items():
        out += [f"### {name}", "", "| Seed | Old | New | New − old |", "|---|---|---|---|"]
        a_old, a_new = [], []
        for s in SEEDS:
            g = grouped(N[s], O[s])
            n_, o_ = auc_col(0), auc_col(1)
            pos, neg = g["MI"], [g[k] for k in negs]
            stat = lambda p, *n: n_(p, *n) - o_(p, *n)
            a_new.append(n_(np.array([x for _, x in pos]), *[np.array([x for _, x in q]) for q in neg]))
            a_old.append(o_(np.array([x for _, x in pos]), *[np.array([x for _, x in q]) for q in neg]))
            out.append(f"| {s} | {fmt(a_old[-1], cluster_boot(o_, pos, *neg))} | "
                       f"{fmt(a_new[-1], cluster_boot(n_, pos, *neg))} | "
                       f"{fmt(a_new[-1] - a_old[-1], cluster_boot(stat, pos, *neg))} |")
        # seed mean: one bootstrap over the 6-column tuples (new x3, old x3)
        g6 = grouped(*(N[s] for s in SEEDS), *(O[s] for s in SEEDS))
        mean_diff = lambda p, *n: np.mean([auc_col(i)(p, *n) - auc_col(i + 3)(p, *n) for i in range(3)])
        pos6, neg6 = g6["MI"], [g6[k] for k in negs]
        ci = cluster_boot(mean_diff, pos6, *neg6)
        d = np.mean(a_new) - np.mean(a_old)
        summary[name] = (d, ci)
        out.append(f"| mean ± SD | {np.mean(a_old):.3f} ± {np.std(a_old, ddof=1):.3f} | "
                   f"{np.mean(a_new):.3f} ± {np.std(a_new, ddof=1):.3f} | {fmt(d, ci)} |")
        out.append("")
    d, ci = summary["MI vs cardiac non-MI"]
    out += [f"**Interpretation rule (pre-specified):** seed-mean MI-vs-cardiac difference {fmt(d, ci)}; "
            + ("the CI excludes 0, so the new model is better at the clinical question."
               if ci[0] > 0 else "the CI includes 0, so the rule is not met.")]

    # 3. sensitivity / specificity
    cohort = {r["subject_id"]: r for r in csv.DictReader(open(f"{NC}/cohort.csv"))}
    out += ["", "## 3. Sensitivity and specificity (new model)", "",
            "Sensitivity = MI clips at or above the threshold; specificity = non-MI clips below it. "
            "Cardiac subgroups overlap (a patient can be in several); 'none of the four' is post hoc.", ""]
    for s in SEEDS:
        g = grouped(N[s])
        rows = [("sensitivity (MI)", g["MI"], True), ("specificity: healthy", g["healthy"], False),
                ("specificity: cardiac non-MI", g["cardiac"], False)]
        rows += [(f"  cardiac: {sg}", [x for x in g["cardiac"] if cohort[x[0][1:]][sg] == "1"], False)
                 for sg in SUBGROUPS]
        rows.append(("  cardiac: none of the four", [x for x in g["cardiac"]
                     if not any(cohort[x[0][1:]][sg] == "1" for sg in SUBGROUPS)], False))
        t_y = youden(s)
        out += [f"### Seed {s}", "", f"| | Patients | at 0.5 | at {t_y:.4f} (val Youden) |", "|---|---|---|---|"]
        for name, clips, is_pos in rows:
            cells = []
            for t in (0.5, t_y):
                f = (lambda x, t=t: float(np.mean(x[:, 0] >= t))) if is_pos else (lambda x, t=t: float(np.mean(x[:, 0] < t)))
                x = np.array([v for _, v in clips])
                cells.append(fmt(f(x), cluster_boot(f, clips)))
            out.append(f"| {name} | {len({p for p, _ in clips})} | " + " | ".join(cells) + " |")
        out.append("")

    # 4. ablation
    A = new(42, "ablation")
    g = grouped(N[42], A)
    out += ["## 4. Ablation (MI vs healthy, EchoPrime-A4C; seed 42) vs main seed 42", "",
            "| Comparison | Ablation | Main | Main − ablation |", "|---|---|---|---|"]
    for name, negs in comps.items():
        pos, neg = g["MI"], [g[k] for k in negs]
        m_, a_ = auc_col(0), auc_col(1)
        P, Q = np.array([x for _, x in pos]), [np.array([x for _, x in q]) for q in neg]
        out.append(f"| {name} | {fmt(a_(P, *Q), cluster_boot(a_, pos, *neg))} | {fmt(m_(P, *Q), cluster_boot(m_, pos, *neg))} | "
                   f"{fmt(m_(P, *Q) - a_(P, *Q), cluster_boot(lambda p, *n: m_(p, *n) - a_(p, *n), pos, *neg))} |")

    # 5. Platt
    out += ["", "## 5. Platt scaling refit on the new validation predictions", "",
            "Fit on `retrain/main/predictions_val_rt_main_seed*.csv` (all val clips, MI = 1), applied to all test clips.", "",
            "| Seed | Intercept | Coef | Test Brier raw | Test Brier calibrated |", "|---|---|---|---|---|"]
    for s in SEEDS:
        v = list(csv.DictReader(open(f"retrain/main/predictions_val_rt_main_seed{s}.csv")))
        t = list(csv.DictReader(open(f"retrain/main/predictions_test_rt_main_seed{s}.csv")))
        lab = lambda rows: np.array([int(r["label"]) for r in rows])
        sc = lambda rows: np.array([float(r["score"]) for r in rows])
        m = fit_platt(lab(v), sc(v))
        out.append(f"| {s} | {m.intercept_[0]:.4f} | {m.coef_[0][0]:.4f} | {brier_score_loss(lab(t), sc(t)):.4f} | "
                   f"{brier_score_loss(lab(t), apply_platt(m, sc(t))):.4f} |")

    open("documentation/retraining_results.md", "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
