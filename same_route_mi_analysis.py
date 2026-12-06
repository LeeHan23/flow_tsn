"""Same-route MI test, pre-specified analyses (paper2/same_route_mi_plan.md, RM-1).

Scores: negative_control/same_route_eval/predictions_test_sr_{rt_main,seeded}{seed}.csv
(retrain/test_list.txt + 654 same-route MI clips, from same_route_mi_score.py).
Groups: original-route test MI (a4c_MI/), same-route MI (a4c_MI_sameroute/),
cardiac non-MI (a4c_cardiac/, 150 test patients), healthy (a4c_Normal/).
95% CIs: patient-level cluster bootstrap (2,000 resamples), every group resampled.

1. Primary: retrained model, AUROC same-route MI vs cardiac non-MI, per seed and
   seed mean; seed-mean difference (original-route - same-route) with CI.
2. AUROC original-route vs same-route MI (0.5 = no route cue among MI).
3. Same-route MI vs healthy; all of the above for the original model.
4. By MI type (acute code I21/I22/410 vs I23/I25.2 only).
Interpretation rule fixed in the plan before download.

Writes documentation/same_route_mi_results.md. Run (mimic env): python same_route_mi_analysis.py
"""
import csv
from collections import defaultdict

import numpy as np

from build_cardiac_nonmi_cohort import ED, HOSP, read_codes
from negative_control_analysis import auc, cluster_boot, fmt, patient
from retraining_analysis import SEEDS, preds

EV = "negative_control/same_route_eval"
GROUPS = {"a4c_MI/": "MI_orig", "a4c_MI_sameroute/": "MI_same", "a4c_cardiac/": "cardiac", "a4c_Normal/": "healthy"}
MODELS = {"retrained": "sr_rt_main", "original": "sr_seeded"}
ACUTE = ("I21", "I22", "410")


def load():
    """{group: [(patient, (rt42, rt123, rt2026, or42, or123, or2026))]}."""
    maps = [preds(f"{EV}/predictions_test_{p}{s}.csv") for p in MODELS.values() for s in SEEDS]
    g = defaultdict(list)
    for v in sorted(maps[0]):
        g[next(c for k, c in GROUPS.items() if v.startswith(k))].append((patient(v), tuple(m[v] for m in maps)))
    return g


def a(i):
    return lambda pos, neg: auc(pos[:, i], neg[:, i])


def seed_mean(cols):
    return lambda pos, neg: np.mean([auc(pos[:, i], neg[:, i]) for i in cols])


def arr(clips):
    return np.array([s for _, s in clips])


def auc_rows(name, pos, neg, g):
    """One table row per model: per-seed AUROC with CI, seed mean with CI."""
    rows = []
    for m, off in (("retrained", 0), ("original", 3)):
        cells = [fmt(a(off + i)(arr(g[pos]), arr(g[neg])), cluster_boot(a(off + i), g[pos], g[neg])) for i in range(3)]
        cols = range(off, off + 3)
        mean = seed_mean(cols)(arr(g[pos]), arr(g[neg]))
        rows.append(f"| {name} | {m} | " + " | ".join(cells) + f" | {fmt(mean, cluster_boot(seed_mean(cols), g[pos], g[neg]))} |")
    return rows


def main():
    g = load()
    out = ["# Same-route MI test (RM-1): pre-specified results", "",
           "Plan: `paper2/same_route_mi_plan.md` (fixed 2026-11-08, before download). Scripts: "
           "`build_same_route_mi_cohort.py`, `negative_control_views.py`, `same_route_mi_score.py`, "
           "`same_route_mi_analysis.py`. 95% CIs: patient-level cluster bootstrap, 2,000 resamples, every group resampled.", "",
           "| Group | Clips | Patients | Median raw score, retrained (seeds 42/123/2026) | Median, original |", "|---|---|---|---|---|"]
    for k in ("MI_orig", "MI_same", "cardiac", "healthy"):
        x = arr(g[k])
        out.append(f"| {k} | {len(x)} | {len({p for p, _ in g[k]})} | "
                   + " / ".join(f"{np.median(x[:, i]):.2f}" for i in range(3)) + " | "
                   + " / ".join(f"{np.median(x[:, i]):.2f}" for i in range(3, 6)) + " |")
    out += ["", "Cohort: 200 drawn (150 main + 50 spares, seed 42) from 253 MI-coded patients outside every cohort; "
            "A4C clip (EchoPrime first frame, ≥ 3 frames) in 127/150 main and 40/50 spares; analysis set = first 150 "
            "with an A4C clip (127 main + 23 spares). 1 of 14,195 files failed SHA-256 after two downloads "
            "(one patient in the set; first frame read as parasternal short "
            "axis, so it would not have been an A4C clip). Original test clips reproduced the earlier predictions "
            "(max |diff| 7.7e-05, `negative_control/same_route_mi_score.log`).", ""]

    hdr = ["| Comparison | Model | Seed 42 | Seed 123 | Seed 2026 | Seed mean |", "|---|---|---|---|---|---|"]
    out += ["## 1. Primary: MI vs cardiac non-MI by MI route (AUROC)", ""] + hdr
    out += auc_rows("Original-route MI vs cardiac", "MI_orig", "cardiac", g)
    out += auc_rows("Same-route MI vs cardiac", "MI_same", "cardiac", g)

    out += ["", "Seed-mean difference (original-route − same-route), all three groups resampled:", "",
            "| Model | Difference | Rule |", "|---|---|---|"]
    verdict = {}
    for m, off in (("retrained", 0), ("original", 3)):
        cols = range(off, off + 3)
        d = lambda o, s, c: seed_mean(cols)(o, c) - seed_mean(cols)(s, c)
        x = d(arr(g["MI_orig"]), arr(g["MI_same"]), arr(g["cardiac"]))
        ci = cluster_boot(d, g["MI_orig"], g["MI_same"], g["cardiac"])
        stands = ci[0] <= 0 <= ci[1] and x < 0.05
        verdict[m] = (x, ci, stands)
        rule = ("CI includes 0 and < 0.05: headline stands" if stands else
                "CI excludes 0 or ≥ 0.05: report same-route AUROC as the estimate") if m == "retrained" else "(secondary)"
        out.append(f"| {m} | {fmt(x, ci)} | {rule} |")

    out += ["", "## 2. Original-route vs same-route MI (AUROC; 0.5 = no route cue among MI)", ""] + hdr
    out += auc_rows("Original-route vs same-route MI", "MI_orig", "MI_same", g)

    out += ["", "## 3. MI vs healthy by route (AUROC)", ""] + hdr
    out += auc_rows("Original-route MI vs healthy", "MI_orig", "healthy", g)
    out += auc_rows("Same-route MI vs healthy", "MI_same", "healthy", g)

    ids = {p[1:] for p, _ in g["MI_same"]}
    codes = read_codes(HOSP, ids, defaultdict(set))
    read_codes(ED, ids, codes)
    acute = {"p" + s for s in ids if any(c.startswith(ACUTE) for c in codes[s])}
    g["MI_same_acute"] = [x for x in g["MI_same"] if x[0] in acute]
    g["MI_same_other"] = [x for x in g["MI_same"] if x[0] not in acute]
    out += ["", "## 4. Same-route MI by type vs cardiac non-MI (AUROC)", "",
            f"Acute code (I21, I22, 410): {len(acute)} of {len(ids)} patients, {len(g['MI_same_acute'])} clips; "
            f"I23 / I25.2 only: {len(ids) - len(acute)} patients, {len(g['MI_same_other'])} clips.", ""] + hdr
    out += auc_rows("Same-route acute MI vs cardiac", "MI_same_acute", "cardiac", g)
    out += auc_rows("Same-route I23/I25.2-only vs cardiac", "MI_same_other", "cardiac", g)

    x, ci, stands = verdict["retrained"]
    out += ["", "## Interpretation (rule fixed before download)", "",
            f"Retrained model, seed-mean difference original-route − same-route = {fmt(x, ci)}. "
            + ("The CI includes 0 and the point estimate is below 0.05: the assembly route does not explain the "
               "retrained model's MI-vs-cardiac result; the headline stands, with this test reported."
               if stands else
               "The CI excludes 0 or the point estimate is at least 0.05: part of the original-route AUROC comes from "
               "the assembly route; the same-route AUROC is reported as the estimate of MI-vs-cardiac discrimination, "
               "next to the original-route value, in the Abstract, §3.3, §4.1 and the Conclusions.")]
    open("documentation/same_route_mi_results.md", "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
