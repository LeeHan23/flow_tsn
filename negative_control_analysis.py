"""Pre-specified negative-control analyses (paper2/negative_control_plan.md)
on the scores from negative_control_score.py.

Groups (all A4C by EchoPrime, same view rule for every arm):
  MI          original test clips labelled MI          (EchoPrime A4C: 344)
  healthy     original test clips labelled healthy     (EchoPrime A4C: 56)
  cardiac     new cardiac non-MI clips (negative_control/views.csv)

1. Specificity at 0.5 and at the validation Youden threshold (0.4137 for the
   deployed seed 42; each other seed's own validation threshold, read from its
   eval log), cardiac vs healthy.
2. AUROC, MI vs cardiac, per seed (vs MI vs healthy).
3. Score distributions per group and cardiac subgroup (seed 42).

Patients contribute several clips, so every 95% CI is a patient-level
(cluster) bootstrap: patients are resampled within each group.

Writes documentation/negative_control_results.md.
Run (mimic env): python negative_control_analysis.py
"""
import csv
import functools
import os
import re

import numpy as np
from sklearn.metrics import roc_auc_score

from build_cardiac_nonmi_cohort import ED, ed_mi_subjects

NC = "negative_control"
SEEDS = (42, 123, 2026)
N_BOOT = 2000
SUBGROUPS = ("heart_failure", "af_flutter", "valve", "cardiomyopathy")


def patient(path):
    return path.split("/")[1].split("_")[0]


@functools.cache
def ed_excluded():
    """Drawn patients with an MI coded only in the ED (empty until the ED module is downloaded)."""
    if not os.path.exists(ED):
        return frozenset()
    return frozenset("p" + s for s in ed_mi_subjects(r["subject_id"] for r in csv.DictReader(open(f"{NC}/cohort.csv"))))


def primary_patients():
    """Plan: 150 patients drawn at random with an A4C clip. Cohort order is the
    seed-42 draw; spares fill in for main-set patients without an A4C clip or
    with an MI coded in the ED."""
    with_a4c = {patient(line.split()[0]) for line in open(f"{NC}/a4c_cardiac_list.txt")}
    order = ["p" + r["subject_id"] for r in csv.DictReader(open(f"{NC}/cohort.csv"))]
    return [p for p in order if p in with_a4c and p not in ed_excluded()][:150]


def load(seed):
    keep = set(primary_patients())
    a4c_test = {r["video_path"] for r in csv.DictReader(open("documentation/echoprime_views_test.csv"))
                if r["top_view"] == "A4C"}
    groups = {"MI": [], "healthy": [], "cardiac": []}
    for r in csv.DictReader(open(f"{NC}/eval/predictions_test_nc_seeded{seed}.csv")):
        p, s = r["video_path"], float(r["score"])
        if p.startswith("a4c_cardiac/"):
            if patient(p) in keep:
                groups["cardiac"].append((patient(p), s))
        elif p in a4c_test:
            groups["MI" if p.startswith("a4c_MI/") else "healthy"].append((patient(p), s))
    return groups


def val_threshold(seed):
    if seed == 42:
        return 0.4137                                    # deployed, documentation/youden_val_seeded42.txt
    log = open(f"{NC}/eval/eval_seeded{seed}.log").read()
    return float(re.search(r"Optimal Threshold \(([\d.]+)\)", log).group(1))  # first = validation


def by_patient(clips):
    d = {}
    for pid, s in clips:
        d.setdefault(pid, []).append(s)
    return [np.array(v) for v in d.values()]


def cluster_boot(stat, *groups, seed=42):
    """Resample patients within each group; stat takes one score array per group."""
    rng = np.random.RandomState(seed)
    pats = [by_patient(g) for g in groups]
    draws = []
    for _ in range(N_BOOT):
        arrs = [np.concatenate([p[i] for i in rng.randint(0, len(p), len(p))]) for p in pats]
        draws.append(stat(*arrs))
    return np.percentile(draws, [2.5, 97.5])


def spec(t):
    return lambda neg: float(np.mean(neg < t))


def auc(pos, neg):
    return roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg])


def fmt(x, ci):
    return f"{x:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"


def main():
    cohort = {r["subject_id"]: r for r in csv.DictReader(open(f"{NC}/cohort.csv"))}
    out = ["# Negative control: MI vs cardiac non-MI (pre-specified analyses)", "",
           "Plan: `paper2/negative_control_plan.md`. Scores: `negative_control/eval/predictions_test_nc_seeded*.csv` "
           "(produced by `negative_control_score.py`). All arms restricted to clips EchoPrime calls A4C. "
           "95% CIs: patient-level cluster bootstrap, "
           f"{N_BOOT} resamples.", ""]
    order = [r for r in csv.DictReader(open(f"{NC}/cohort.csv"))]
    prim = set(primary_patients())
    n_main = sum(r["set"] == "main" and "p" + r["subject_id"] in prim for r in order)
    out += [f"Cardiac non-MI sample: the first {len(prim)} drawn patients with an A4C clip "
            f"({n_main} main set + {len(prim) - n_main} spares replacing main-set patients without one). "
            + (f"ED diagnoses checked: {len(ed_excluded())} drawn patients excluded for an MI coded in the ED."
               if os.path.exists(ED) else "ED diagnoses not available: hospital codes only."), ""]

    g42 = load(42)
    n = {k: (len(v), len({p for p, _ in v})) for k, v in g42.items()}
    out += ["| Group | Clips | Patients |", "|---|---|---|"]
    out += [f"| {k} | {c} | {p} |" for k, (c, p) in n.items()]

    out += ["", "## 1. Specificity (fraction of non-MI clips scored below the threshold)", "",
            "| Seed | Threshold | Healthy (reference) | Cardiac non-MI |", "|---|---|---|---|"]
    for seed in SEEDS:
        g = load(seed)
        h, c = [np.array([s for _, s in g[k]]) for k in ("healthy", "cardiac")]
        for t in (0.5, val_threshold(seed)):
            name = "0.5" if t == 0.5 else f"{t:.4f} (val Youden)"
            out.append(f"| {seed} | {name} | {fmt(spec(t)(h), cluster_boot(spec(t), g['healthy']))} "
                       f"| {fmt(spec(t)(c), cluster_boot(spec(t), g['cardiac']))} |")

    out += ["", "## 2. AUROC", "", "| Seed | MI vs healthy | MI vs cardiac non-MI |", "|---|---|---|"]
    aucs = {"healthy": [], "cardiac": []}
    for seed in SEEDS:
        g = load(seed)
        m = np.array([s for _, s in g["MI"]])
        row = [str(seed)]
        for k in ("healthy", "cardiac"):
            neg = np.array([s for _, s in g[k]])
            aucs[k].append(auc(m, neg))
            row.append(fmt(aucs[k][-1], cluster_boot(auc, g["MI"], g[k])))
        out.append("| " + " | ".join(row) + " |")
    out.append(f"| mean ± SD | {np.mean(aucs['healthy']):.3f} ± {np.std(aucs['healthy'], ddof=1):.3f} "
               f"| {np.mean(aucs['cardiac']):.3f} ± {np.std(aucs['cardiac'], ddof=1):.3f} |")

    out += ["", "## 3. Score distributions (seed 42, raw score)", "",
            "| Group | Clips | Patients | Median [IQR] | Spec. at 0.4137 | Spec. at 0.5 |", "|---|---|---|---|---|---|"]
    rows = [(k, g42[k]) for k in ("MI", "healthy", "cardiac")]
    rows += [(f"cardiac: {sg}", [x for x in g42["cardiac"] if cohort[x[0][1:]][sg] == "1"]) for sg in SUBGROUPS]
    rows.append(("cardiac: none of the four (post hoc)",
                 [x for x in g42["cardiac"] if not any(cohort[x[0][1:]][sg] == "1" for sg in SUBGROUPS)]))
    for name, clips in rows:
        s = np.array([v for _, v in clips])
        q = np.percentile(s, [25, 50, 75])
        out.append(f"| {name} | {len(s)} | {len({p for p, _ in clips})} | {q[1]:.3f} [{q[0]:.3f}, {q[2]:.3f}] "
                   f"| {spec(0.4137)(s):.3f} | {spec(0.5)(s):.3f} |")
    out += ["", "Specificity for the MI row is the fraction of MI clips below the threshold (1 − sensitivity)."]

    open("documentation/negative_control_results.md", "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
