"""One-route model, pre-specified analyses (paper2/one_route_plan.md, "Analyses").

Scores: one_route/main/predictions_{test,val}_or_seed{42,123,2026}.csv (val from
one_route/dump_val_preds.sh). Every CI: patient-level cluster bootstrap, 2,000
resamples, every group resampled (negative_control_analysis.cluster_boot).
Seed mean: one bootstrap over clip-aligned 3-seed score tuples.

1. Primary: test AUROC, MI vs non-MI.        2. By non-MI subgroup (overlapping).
3. Curation check (MI in / not in the original curated cohort, vs all non-MI).
4. Patient-level AUROC (mean score per patient).
5. Platt on val (slope, intercept on test, Brier); sens/spec at 0.5 and val Youden.
6. AUROC by scanner model.
Interpretation rule fixed in the plan before download.

Writes documentation/one_route_results.md. Run (mimic env): python one_route_analysis.py
"""
import collections
import csv
import re

import numpy as np
import pydicom
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

from fit_platt_scaling import apply_platt, fit_platt
from negative_control_analysis import NC, auc, cluster_boot, fmt, patient
from retraining_analysis import SEEDS, preds

M = "one_route/main"
SUB = ("heart_failure", "af_flutter", "valve", "cardiomyopathy", "ischaemic_non_mi")


def load(split):
    maps = [preds(f"{M}/predictions_{split}_or_seed{s}.csv") for s in SEEDS]
    lst = {x.split()[0]: int(x.split()[2]) for x in open(f"one_route/{split}_list.txt")}
    for m in maps:
        assert set(m) == set(lst), f"{split} predictions do not cover exactly the {split} list"
    g = {1: [], 0: []}
    for v in sorted(lst):
        g[lst[v]].append((patient(v), tuple(m[v] for m in maps), v))
    return g


def clips(rows):
    return [(p, s) for p, s, _ in rows]


def col(i):
    return lambda pos, neg: auc(pos[:, i], neg[:, i])


def mean3(pos, neg):
    return np.mean([auc(pos[:, i], neg[:, i]) for i in range(3)])


def row(name, pos, neg):
    """Per-seed AUROC [CI] and seed mean [CI]; pos/neg are [(patient, 3-tuple)]."""
    P, N = np.array([s for _, s in pos]), np.array([s for _, s in neg])
    cells = [fmt(col(i)(P, N), cluster_boot(col(i), pos, neg)) for i in range(3)]
    a = [col(i)(P, N) for i in range(3)]
    ci = cluster_boot(mean3, pos, neg)
    return (f"| {name} | {len({p for p, _ in pos})} / {len({p for p, _ in neg})} | " + " | ".join(cells)
            + f" | {np.mean(a):.3f} ± {np.std(a, ddof=1):.3f} [{ci[0]:.3f}, {ci[1]:.3f}] |"), np.mean(a), ci


def per_patient(rows):
    d = collections.defaultdict(list)
    for p, s in rows:
        d[p].append(s)
    return [(p, tuple(np.mean(v, axis=0))) for p, v in d.items()]


def youden(seed):
    log = open(f"{M}/LOGS/or_seed{seed}_autorun.log").read()
    return float(re.findall(r"Using fixed threshold ([\d.]+) \(selected on Validation\)", log)[-1])


def scanner(v):
    cls, name = v.split("/")
    d = pydicom.dcmread(f"{NC}/{cls}_dcm/{name}.dcm", stop_before_pixels=True)
    return str(d.get("ManufacturerModelName", "?")).strip() or "?"


def main():
    t = load("test")
    cohort = {"p" + r["subject_id"]: r for r in csv.DictReader(open(f"{NC}/one_route_cohort.csv"))}
    mi, non = clips(t[1]), clips(t[0])
    hdr = ["| Comparison | Patients (MI / non-MI) | Seed 42 | Seed 123 | Seed 2026 | Seed mean ± SD [95% CI] |",
           "|---|---|---|---|---|---|"]
    out = ["# One-route model: pre-specified results", "",
           "Plan: `paper2/one_route_plan.md` (fixed 2026-11-13, before download). Scripts: `build_one_route_cohort.py`, "
           "`negative_control_views.py`, `extract_one_route.py`, `build_one_route_lists.py`, `one_route/run_campaign.sh`, "
           "`one_route/dump_val_preds.sh`, `one_route_analysis.py`. 95% CIs: patient-level cluster bootstrap, "
           "2,000 resamples, every group resampled.", "",
           f"Test set: {len(mi)} MI clips ({len({p for p, _ in mi})} patients), {len(non)} non-MI clips "
           f"({len({p for p, _ in non})} patients). No seed collapsed (failed-run rule not triggered). Seed 2026 was "
           "paused at epoch 90 and resumed from its checkpoint (user request; the early-stop counter restarts on resume).", ""]

    out += ["## 1. Primary: test AUROC, MI vs non-MI (clip level)", ""] + hdr
    r, a1, ci1 = row("MI vs non-MI", mi, non)
    out.append(r)

    out += ["", "## 2. MI vs each non-MI subgroup (overlapping)", ""] + hdr
    flag = lambda p, k: cohort[p][k] == "1"
    subs = [(k, lambda p, k=k: flag(p, k)) for k in SUB]
    subs += [("circulatory, none of the above", lambda p: flag(p, "circulatory") and not any(flag(p, k) for k in SUB)),
             ("no circulatory code", lambda p: not flag(p, "circulatory"))]
    for name, f in subs:
        neg = [x for x in non if f(x[0])]
        if len({p for p, _ in neg}) < 5:
            out.append(f"| {name} | {len({p for p, _ in mi})} / {len({p for p, _ in neg})} | fewer than 5 patients | | | |")
            continue
        out.append(row(name, mi, neg)[0])

    out += ["", "## 3. Curation check (descriptive): MI in / not in the original curated cohort vs all non-MI", ""] + hdr
    for name, v in (("MI in original cohort", "1"), ("MI not in original cohort", "0")):
        out.append(row(name, [x for x in mi if cohort[x[0]]["in_original_cohort"] == v], non)[0])

    out += ["", "## 4. Patient-level AUROC (one mean score per patient)", ""] + hdr
    out.append(row("MI vs non-MI, patient level", per_patient(mi), per_patient(non))[0])

    out += ["", "## 5. Calibration and operating points", "",
            "Platt scaling fitted on all validation clips (MI = 1), applied to test. Calibration slope and intercept: "
            "logistic regression of the test label on logit(calibrated probability) (ideal 1 and 0; the intercept "
            "here is fitted jointly with the slope).", "",
            "| Seed | Platt intercept | Platt coef | Test calibration slope | Test calibration intercept | Brier raw | Brier calibrated |",
            "|---|---|---|---|---|---|---|"]
    v = load("val")
    lab = lambda g: np.r_[np.ones(len(g[1])), np.zeros(len(g[0]))]
    sc = lambda g, i: np.r_[[s[i] for _, s, _ in g[1]], [s[i] for _, s, _ in g[0]]]
    for i, s in enumerate(SEEDS):
        m = fit_platt(lab(v), sc(v, i))
        p = np.clip(apply_platt(m, sc(t, i)), 1e-6, 1 - 1e-6)
        cal = LogisticRegression(C=1e9).fit(np.log(p / (1 - p)).reshape(-1, 1), lab(t))
        out.append(f"| {s} | {m.intercept_[0]:.4f} | {m.coef_[0][0]:.4f} | {cal.coef_[0][0]:.3f} | {cal.intercept_[0]:.3f} | "
                   f"{brier_score_loss(lab(t), sc(t, i)):.4f} | {brier_score_loss(lab(t), p):.4f} |")
    out += ["", "| Seed | Threshold | Sensitivity [95% CI] | Specificity [95% CI] |", "|---|---|---|---|"]
    for i, s in enumerate(SEEDS):
        for name, th in (("0.5", 0.5), (f"{youden(s):.4f} (val Youden)", youden(s))):
            sens = lambda x, th=th: float(np.mean(x[:, i] >= th))
            spec = lambda x, th=th: float(np.mean(x[:, i] < th))
            out.append(f"| {s} | {name} | {fmt(sens(np.array([x for _, x in mi])), cluster_boot(sens, mi))} | "
                       f"{fmt(spec(np.array([x for _, x in non])), cluster_boot(spec, non))} |")

    out += ["", "## 6. AUROC by scanner model (scanners with at least 10 clips in each class)", ""]
    scan = {vp: scanner(vp) for _, _, vp in t[1] + t[0]}
    cnt = collections.Counter((scan[vp], c) for c in (1, 0) for _, _, vp in t[c])
    models = sorted({m for m, _ in cnt}, key=lambda m: -(cnt[(m, 1)] + cnt[(m, 0)]))
    out += ["| Scanner | MI clips | non-MI clips |", "|---|---|---|"]
    out += [f"| {m} | {cnt[(m, 1)]} | {cnt[(m, 0)]} |" for m in models]
    out += [""] + hdr
    for m in models:
        if min(cnt[(m, 1)], cnt[(m, 0)]) >= 10:
            out.append(row(m, [(p, s) for p, s, vp in t[1] if scan[vp] == m],
                           [(p, s) for p, s, vp in t[0] if scan[vp] == m])[0])

    out += ["", "## Interpretation (rule fixed before download)", "",
            f"Primary seed-mean AUROC {a1:.3f} [{ci1[0]:.3f}, {ci1[1]:.3f}]. "
            + ("The CI excludes 0.5: the model is reported to discriminate acute MI from other hospital inpatients "
               "with an echocardiogram in MIMIC-IV-ECHO at this AUROC, which becomes the paper's primary MIMIC "
               "estimate of MI vs non-MI discrimination. No claim beyond analysis 2 that it detects infarction specifically."
               if ci1[0] > 0.5 else "The CI includes 0.5: no discrimination is shown, and the paper says so.")]
    open("documentation/one_route_results.md", "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
