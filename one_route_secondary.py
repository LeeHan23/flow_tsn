"""One-route model, amendment 1 S1 (paper2/one_route_amendment.md): seed ensemble, post hoc.

Clip score = mean of the three seeds' raw scores; patient score = mean over the patient's
clips. AUROC with patient-level cluster-bootstrap 95% CI (2,000 resamples, both groups
resampled), next to the seed-mean AUROC of the primary analysis.

Writes documentation/one_route_secondary.md. Run (mimic env): python one_route_secondary.py
"""
import numpy as np

from negative_control_analysis import auc, cluster_boot, fmt
from one_route_analysis import clips, load, mean3, per_patient


def ens(rows):
    return [(p, float(np.mean(s))) for p, s in rows]


def main():
    t = load("test")
    mi, non = clips(t[1]), clips(t[0])
    out = ["# One-route model: amendment 1, S1 seed ensemble (post hoc, secondary)", "",
           "Plan: `paper2/one_route_amendment.md`. Scores: `one_route/main/predictions_test_or_seed*.csv`. "
           "95% CIs: patient-level cluster bootstrap, 2,000 resamples, both groups resampled. "
           "Post hoc: written after the primary test AUROCs were seen; no rule attached.", "",
           "| Level | Patients (MI / non-MI) | Seed-mean AUROC (primary method) | Ensemble AUROC |", "|---|---|---|---|"]
    for name, P, N in (("clip", mi, non), ("patient", per_patient(mi), per_patient(non))):
        Pa, Na = np.array([s for _, s in P]), np.array([s for _, s in N])
        e_p, e_n = ens(P), ens(N)
        e = auc(np.array([s for _, s in e_p]), np.array([s for _, s in e_n]))
        out.append(f"| {name} | {len({p for p, _ in P})} / {len({p for p, _ in N})} | "
                   f"{fmt(mean3(Pa, Na), cluster_boot(mean3, P, N))} | {fmt(e, cluster_boot(auc, e_p, e_n))} |")
    open("documentation/one_route_secondary.md", "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
