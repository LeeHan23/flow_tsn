"""Same-route healthy test, pre-specified analyses (paper2/same_route_healthy_plan.md).

Scores: negative_control/same_route_healthy_eval/predictions_test_sh_{rt_main,seeded}{seed}.csv
(from same_route_healthy_score.py). Groups: original-route MI (MI_o), same-route MI
(MI_s), cardiac non-MI (C, 150 test patients), original healthy (H_o), same-route
healthy (H_s). 95% CIs: patient-level cluster bootstrap (2,000 resamples), every group resampled.

1. Primary, original model: D = AUROC(MI_o vs H_o) - AUROC(MI_s vs H_s), seed mean.
2. AUROC H_o vs H_s (0.5 = no route cue among healthy patients).
3. Any coded heart disease (MI_s + C) vs H_s; C vs H_s; C vs H_o.
4. Same for the retrained model (secondary).
Interpretation rule fixed in the plan before download (minimum 20 H_s patients).

Writes documentation/same_route_healthy_results.md. Run (mimic env): python same_route_healthy_analysis.py
"""
from collections import defaultdict

import numpy as np

from negative_control_analysis import cluster_boot, fmt, patient
from retraining_analysis import SEEDS, preds
from same_route_mi_analysis import arr, auc_rows, seed_mean

EV = "negative_control/same_route_healthy_eval"
GROUPS = {"a4c_MI/": "MI_o", "a4c_MI_sameroute/": "MI_s", "a4c_cardiac/": "C",
          "a4c_Normal/": "H_o", "a4c_Normal_sameroute/": "H_s"}
MIN_HS = 20


def load():
    """{group: [(patient, (rt42, rt123, rt2026, or42, or123, or2026))]}; column order as same_route_mi_analysis."""
    maps = [preds(f"{EV}/predictions_test_{p}{s}.csv") for p in ("sh_rt_main", "sh_seeded") for s in SEEDS]
    g = defaultdict(list)
    for v in sorted(maps[0]):
        g[next(c for k, c in GROUPS.items() if v.startswith(k))].append((patient(v), tuple(m[v] for m in maps)))
    g["MI_s+C"] = g["MI_s"] + g["C"]
    return g


def main():
    g = load()
    n_hs = len({p for p, _ in g["H_s"]})
    out = ["# Same-route healthy test: pre-specified results", "",
           "Plan: `paper2/same_route_healthy_plan.md` (fixed 2026-11-11, before download). Scripts: "
           "`build_same_route_healthy_cohort.py`, `negative_control_views.py`, `same_route_healthy_score.py`, "
           "`same_route_healthy_analysis.py`. 95% CIs: patient-level cluster bootstrap, 2,000 resamples, every group "
           "resampled. Column order in each row: per seed (42 / 123 / 2026), then seed mean.", "",
           "| Group | Clips | Patients | Median raw score, retrained (seeds 42/123/2026) | Median, original |", "|---|---|---|---|---|"]
    for k in ("MI_o", "MI_s", "C", "H_o", "H_s"):
        x = arr(g[k])
        out.append(f"| {k} | {len(x)} | {len({p for p, _ in g[k]})} | "
                   + " / ".join(f"{np.median(x[:, i]):.2f}" for i in range(3)) + " | "
                   + " / ".join(f"{np.median(x[:, i]):.2f}" for i in range(3, 6)) + " |")

    hdr = ["| Comparison | Model | Seed 42 | Seed 123 | Seed 2026 | Seed mean |", "|---|---|---|---|---|---|"]
    out += ["", "## 1. Primary: MI vs healthy, by route (AUROC)", ""] + hdr
    out += auc_rows("Original-route MI vs original healthy", "MI_o", "H_o", g)
    out += auc_rows("Same-route MI vs same-route healthy", "MI_s", "H_s", g)

    out += ["", "D = (MI_o vs H_o) − (MI_s vs H_s), seed mean, all four groups resampled:", "",
            "| Model | D | Rule |", "|---|---|---|"]
    verdict = {}
    for m, off in (("original", 3), ("retrained", 0)):
        cols = range(off, off + 3)
        d = lambda mo, ho, ms, hs: seed_mean(cols)(mo, ho) - seed_mean(cols)(ms, hs)
        x = d(arr(g["MI_o"]), arr(g["H_o"]), arr(g["MI_s"]), arr(g["H_s"]))
        ci = cluster_boot(d, g["MI_o"], g["H_o"], g["MI_s"], g["H_s"])
        a_s = seed_mean(cols)(arr(g["MI_s"]), arr(g["H_s"]))
        a_s_ci = cluster_boot(seed_mean(cols), g["MI_s"], g["H_s"])
        stands = ci[0] <= 0 <= ci[1] and x < 0.05
        verdict[m] = (x, ci, stands, a_s, a_s_ci)
        rule = ("(secondary)" if m == "retrained" else
                f"descriptive only: {n_hs} < {MIN_HS} same-route healthy patients" if n_hs < MIN_HS else
                "CI includes 0 and < 0.05: Branch 1" if stands else "CI excludes 0 or ≥ 0.05: Branch 2")
        out.append(f"| {m} | {fmt(x, ci)} | {rule} |")

    out += ["", "## 2. Original vs same-route healthy (AUROC; 0.5 = no route cue among healthy)", "",
            "Positive class = original healthy.", ""] + hdr
    out += auc_rows("Original healthy vs same-route healthy", "H_o", "H_s", g)

    out += ["", "## 3. Coded heart disease vs healthy (AUROC)", ""] + hdr
    out += auc_rows("Same-route MI + cardiac non-MI vs same-route healthy", "MI_s+C", "H_s", g)
    out += auc_rows("Cardiac non-MI vs same-route healthy", "C", "H_s", g)
    out += auc_rows("Cardiac non-MI vs original healthy", "C", "H_o", g)

    x, ci, stands, a_s, a_s_ci = verdict["original"]
    out += ["", "## Interpretation (rule fixed before download)", "",
            f"Same-route healthy patients with an A4C clip: {n_hs} (minimum {MIN_HS}). Original model: "
            f"D = {fmt(x, ci)}; A_s (same-route MI vs same-route healthy) = {fmt(a_s, a_s_ci)}. "]
    if n_hs < MIN_HS:
        out[-1] += "Below the minimum: reported descriptively, no rule applied; the question stays open in §4.5."
    elif stands:
        out[-1] += ("Branch 1: the CI includes 0 and the point estimate is below 0.05, so no route effect was detected "
                    f"with {n_hs} same-route healthy patients. The original model's separation of coded heart disease "
                    "from no cardiac codes may be reported, with A_s as the estimate next to 0.868 and the pooled "
                    "any-disease AUROC (analysis 3); not as MI detection.")
    else:
        out[-1] += ("Branch 2: the CI excludes 0 or the point estimate is at least 0.05, so part of the 0.868 comes "
                    "from the assembly route. A_s is reported as the estimate of disease-vs-healthy discrimination, "
                    "next to 0.868; a disease-detection claim only if A_s's CI excludes 0.5"
                    + (" (it does)." if a_s_ci[0] > 0.5 else " (it does not)."))
    open("documentation/same_route_healthy_results.md", "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
