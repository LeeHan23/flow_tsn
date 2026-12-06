"""Post hoc: MI vs cardiac non-MI AUROC by echo timing relative to the MI admission.

Asked after the same-route tests (documentation/same_route_mi_results.md,
same_route_healthy_results.md): is the signal stronger where the infarct is
more likely visible on the echo? Timing per clip from documentation/metadata_comparison.csv
(mi_timing, days_echo_minus_first_mi_admit). Scores: negative_control/same_route_eval/
predictions_test_sr_{seeded,rt_main}{seed}.csv. Seed-mean AUROC, patient-level cluster
bootstrap (2,000 resamples). Post hoc, exploratory, not pre-specified.

Writes documentation/timing_subgroup.md. Run (mimic env): python timing_subgroup.py
"""
import numpy as np
import pandas as pd

from negative_control_analysis import auc, cluster_boot, fmt, patient
from retraining_analysis import SEEDS, preds

EV = "negative_control/same_route_eval/predictions_test_"


def main():
    m = pd.read_csv("documentation/metadata_comparison.csv", usecols=["group", "clip", "mi_timing",
                                                                     "days_echo_minus_first_mi_admit"])
    during = m.mi_timing == "during MI admission"
    subsets = [("Same-route MI, echo during an MI admission", (m.group == "MI_same") & during),
               ("Same-route MI, echo 0–30 days after the first MI admission",
                (m.group == "MI_same") & m.days_echo_minus_first_mi_admit.between(0, 30)),
               ("Same-route MI, other timing", (m.group == "MI_same") & ~during),
               ("Original-route test MI, echo during an MI admission", (m.group == "MI_orig") & during),
               ("Original-route test MI, other timing", (m.group == "MI_orig") & ~during)]
    sm = lambda a, b: np.mean([auc(a[:, i], b[:, i]) for i in range(3)])
    arr = lambda g: np.array([s for _, s in g])
    out = ["# MI vs cardiac non-MI by echo timing (post hoc, exploratory)", "",
           "Script: `timing_subgroup.py`. Seed-mean AUROC against the 150 cardiac non-MI test patients (585 clips), "
           "patient-level cluster bootstrap 95% CI. Timing from `metadata_comparison.csv`.", "",
           "| MI subset | Clips | Patients | Original model | Retrained model |", "|---|---|---|---|---|"]
    rows = {}
    for model, pref in (("original", "sr_seeded"), ("retrained", "sr_rt_main")):
        P = [preds(f"{EV}{pref}{s}.csv") for s in SEEDS]
        grp = lambda mask: [(patient(c), tuple(p[c] for p in P)) for c in m[mask]["clip"] if c in P[0]]
        C = grp(m.group == "cardiac")
        for name, mask in subsets:
            g = grp(mask)
            rows.setdefault(name, [len(g), len({p for p, _ in g})]).append(fmt(sm(arr(g), arr(C)), cluster_boot(sm, g, C)))
    out += [f"| {k} | " + " | ".join(map(str, v)) + " |" for k, v in rows.items()]
    open("documentation/timing_subgroup.md", "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
