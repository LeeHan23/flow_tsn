"""v0.8 P2 analyses (paper2/stage3/review_round2_v06.md, RM2-11 and RM2-13), post hoc.

Two non-TSN representations, each fitted on a design's own training split (C chosen on its
validation split, clip-level AUROC) and scored on the same test groups as the TSN models:
  flow magnitude  4 summary statistics of raw optical-flow magnitude (flow_baseline.flow_features):
                  a global-motion baseline
  EchoPrime       512-d video-encoder embedding (echoprime_embed.py), linear probe
Designs: original (mimic_train/val: MI vs no cardiac codes), retrained (retrain/train/val:
MI vs cardiac non-MI + no cardiac codes), one-route (one_route/train/val).
Test groups: negative_control/same_route_healthy_eval_list.txt (MI_o, MI_s, C, H_o, H_s, as in
same_route_healthy_analysis.py) and one_route/test_list.txt.
95% CIs: patient-level cluster bootstrap (2,000 resamples), every group resampled.

Writes documentation/v08_p2_analyses.md. Run (mimic env, after echoprime_embed.py):
  python paper2_v08_p2_analyses.py
"""
import os
from collections import defaultdict
from multiprocessing import Pool

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dataset import VideoRecord
from flow_baseline import flow_features
from negative_control_analysis import auc, cluster_boot, fmt, patient
from one_route_analysis import load as load_or, mean3, per_patient
from same_route_healthy_analysis import GROUPS

P = "v08_probe"
DESIGNS = {"original": ("mimic_train_list.txt", "mimic_val_list.txt"),
           "retrained": ("retrain/train_list.txt", "retrain/val_list.txt"),
           "one-route": ("one_route/train_list.txt", "one_route/val_list.txt")}
# (label, design, pos, neg, TSN seed mean [CI] from the cited results file)
CONTRASTS = [
    ("Curated MI vs no cardiac codes (internal test, A4C)", "original", "MI_o", "H_o", "0.860 [0.791, 0.920] (same_route_healthy_results.md)"),
    ("Same-route MI vs same-route no cardiac codes", "original", "MI_s", "H_s", "0.736 [0.670, 0.799] (same_route_healthy_results.md)"),
    ("Curated MI vs cardiac non-MI", "original", "MI_o", "C", "0.679 [0.610, 0.741] (same_route_mi_results.md)"),
    ("Same-route MI vs cardiac non-MI", "original", "MI_s", "C", "0.595 [0.538, 0.649] (same_route_mi_results.md)"),
    ("Route among no cardiac codes (curated vs same-route)", "original", "H_o", "H_s", "0.443 [0.329, 0.556] (same_route_healthy_results.md)"),
    ("Curated MI vs cardiac non-MI", "retrained", "MI_o", "C", "0.815 [0.763, 0.857] (same_route_mi_results.md)"),
    ("Same-route MI vs cardiac non-MI", "retrained", "MI_s", "C", "0.447 [0.400, 0.496] (same_route_mi_results.md)"),
    ("Route among MI (curated vs same-route)", "retrained", "MI_o", "MI_s", "0.855 [0.813, 0.891] (same_route_mi_results.md)"),
    ("One-route MI vs non-MI, clip", "one-route", "OR_1", "OR_0", "0.671 [0.612, 0.730] (one_route_results.md)"),
    ("One-route MI vs non-MI, patient", "one-route", "ORp_1", "ORp_0", "0.724 [0.632, 0.812] (one_route_results.md)"),
]


def rows(f):
    return [(x.split()[0], int(x.split()[2])) for x in open(f)]


def flow_one(line):
    return flow_features(VideoRecord(line.split()))


def features():
    """{name: {clip: vector}} for flow magnitude and EchoPrime; flow cached in v08_probe/flow_mag.npz."""
    e = np.load(f"{P}/echoprime_emb.npz")
    clips = list(e["clips"])
    if not os.path.exists(f"{P}/flow_mag.npz"):
        lines = {}
        for f in [t for d in DESIGNS.values() for t in d] + ["negative_control/same_route_healthy_eval_list.txt",
                                                            "one_route/test_list.txt"]:
            for x in open(f):
                lines[x.split()[0]] = x
        with Pool(8) as pool:
            fm = pool.map(flow_one, [lines[v] for v in clips], chunksize=32)
        np.savez(f"{P}/flow_mag.npz", clips=np.array(clips), X=np.stack(fm))
    fm = np.load(f"{P}/flow_mag.npz")
    assert list(fm["clips"]) == clips
    return {"flow magnitude": dict(zip(clips, fm["X"])), "EchoPrime": dict(zip(clips, e["emb"]))}


def fit(feat, design):
    tr, va = (rows(f) for f in DESIGNS[design])
    X, y = np.stack([feat[v] for v, _ in tr]), np.array([l for _, l in tr])
    Xv, yv = np.stack([feat[v] for v, _ in va]), np.array([l for _, l in va])
    best = None
    for C in (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=5000)).fit(X, y)
        a = roc_auc_score(yv, m.predict_proba(Xv)[:, 1])
        if best is None or a > best[0]:
            best = (a, C, m)
    return best


def groups(feat, model):
    """{group: [(patient, score)]} for every test group, plus patient means for one-route."""
    g = defaultdict(list)
    sc = lambda v: float(model.predict_proba(feat[v][None])[0, 1])
    for v, _ in rows("negative_control/same_route_healthy_eval_list.txt"):
        g[next(c for k, c in GROUPS.items() if v.startswith(k))].append((patient(v), sc(v)))
    for v, l in rows("one_route/test_list.txt"):
        g[f"OR_{l}"].append((patient(v), sc(v)))
    for l in (0, 1):
        d = defaultdict(list)
        for p, s in g[f"OR_{l}"]:
            d[p].append(s)
        g[f"ORp_{l}"] = [(p, float(np.mean(s))) for p, s in d.items()]
    return g


def paired(or_scores):
    """One-route test: AUROC difference, other representation minus TSN seed mean, same patients resampled."""
    g = load_or("test")
    out = ["", "## One-route test: difference from the flow TSN (paired, same patients resampled)", "",
           "| Representation | Level | Representation − TSN seed mean |", "|---|---|---|"]
    for name, sc in or_scores.items():
        rows_ = {l: [(p, s + (sc[v],)) for p, s, v in g[l]] for l in (0, 1)}
        d = lambda pos, neg: auc(pos[:, 3], neg[:, 3]) - mean3(pos[:, :3], neg[:, :3])
        for level, r in (("clip", rows_), ("patient", {l: per_patient([(p, s) for p, s in x]) for l, x in rows_.items()})):
            P_, N_ = np.array([s for _, s in r[1]]), np.array([s for _, s in r[0]])
            out.append(f"| {name} | {level} | {fmt(d(P_, N_), cluster_boot(d, r[1], r[0]))} |")
    return out


def main():
    F = features()
    n_zero = int(sum(not v.any() for v in F["flow magnitude"].values()))
    res, tuned, or_scores = {}, [], {}
    for name, feat in F.items():
        for d in DESIGNS:
            a, C, m = fit(feat, d)
            tuned.append(f"| {name} | {d} | {C:g} | {a:.3f} |")
            if d == "one-route":
                or_scores[name] = {v: float(m.predict_proba(feat[v][None])[0, 1]) for v, _ in rows("one_route/test_list.txt")}
            g = groups(feat, m)
            for lab, dd, pos, neg, _ in CONTRASTS:
                if dd == d:
                    P_, N_ = np.array([s for _, s in g[pos]]), np.array([s for _, s in g[neg]])
                    res[(lab, d, name)] = fmt(auc(P_, N_), cluster_boot(auc, g[pos], g[neg]))
    out = ["# v0.8 P2 analyses: global-motion baseline and EchoPrime linear probe (post hoc)", "",
           "Script: `paper2_v08_p2_analyses.py` (embeddings: `echoprime_embed.py`). Each representation is fitted on the "
           "design's own training split with logistic regression (standardised features, balanced class weights; C "
           "chosen on the validation split) and scored once on the test groups. TSN column: seed mean [95% CI] from the "
           "cited results file. 95% CIs: patient-level cluster bootstrap, 2,000 resamples, every group resampled.", "",
           f"Clips with no readable flow frames (features set to 0): {n_zero} of {len(F['flow magnitude'])}.", "",
           "| Test contrast | Trained on (design) | Flow TSN | Flow magnitude + LR | EchoPrime linear probe |",
           "|---|---|---|---|---|"]
    for lab, d, _, _, tsn in CONTRASTS:
        out.append(f"| {lab} | {d} | {tsn.split(' (')[0]} | {res[(lab, d, 'flow magnitude')]} | {res[(lab, d, 'EchoPrime')]} |")
    out += ["", "## Tuning (validation AUROC, clip level)", "", "| Representation | Design | C | Validation AUROC |",
            "|---|---|---|---|"] + tuned + paired(or_scores)
    open("documentation/v08_p2_analyses.md", "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
