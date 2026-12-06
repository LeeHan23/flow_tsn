"""Paper 2 figures not produced by other scripts (paper2/draft_v0.3.md, "Figures").

  fig_system_overview.png    Figure 1: model and report-layer pipeline
  fig_cohort_flow.png        Figure 2: cardiac non-MI cohorts and retraining partitions
  fig_roc_old_vs_new.png     Figure 4: test ROC, original vs retrained (3 seeds) and ablation
  fig_scores_by_group.png    Figure 3: raw test scores by group, original vs retrained (seed 42)
  scores_by_group_medians.md median raw test score by group, every seed, both models (draft §3.3)

Counts in the flow diagram are the ones reported in the draft (sections 2.6-2.7,
Table 2) and come from negative_control/ and retrain/ lists; ROC and score
figures are computed from the prediction CSVs used by retraining_analysis.py.

Writes to documentation/. Run (mimic env): python paper2_figures.py
"""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch
from sklearn.metrics import roc_curve

from negative_control_analysis import NC, SUBGROUPS, auc
from retraining_analysis import SEEDS, grouped, new, old, youden

OUT = "documentation"
C_OLD, C_NEW, C_ABL = "#9b9b9b", "#1f5fa8", "#d07a1b"


def box(ax, x, y, w, h, text, fc="#eef3fa"):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.01,rounding_size=0.015",
                                fc=fc, ec="#333", lw=0.8))
    ax.text(x, y, text, ha="center", va="center", fontsize=7.5, wrap=True)


def arrow(ax, a, b):
    ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", lw=0.8, color="#333"))


def system_overview():
    # snake layout: top row left->right, bottom row right->left, so the link is one short drop
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    ax.set(xlim=(0, 1), ylim=(0, 1)); ax.axis("off")
    top = ["A4C cine loop\n(DICOM)", "Farnebäck\noptical flow", "TSN, 5 seg.\nResNet-101\n(flow)",
           "Raw score\n(clip mean)", "Platt\nscaling", "Calibrated\nscore and\ndecisions at\n0.5 / Youden"]
    bot = ["MyHeartRisk\nscreening\nrecord", "Determin-\nistic risk\n(Framingham)", "Guideline\nretrieval\n(BGE-M3,\npgvector)",
           "Structured\nprompt", "Local LLM\n(Ollama)", "Draft report\n(clinician\nreview)"][::-1]
    xs = np.linspace(0.08, 0.92, 6)
    w, h = 0.125, 0.28
    for row, y, fc, step in ((top, 0.72, "#eef3fa", 1), (bot, 0.25, "#f6efe6", -1)):
        for i, (x, t) in enumerate(zip(xs, row)):
            box(ax, x, y, w, h, t, fc)
            if i:
                a, b = (xs[i - 1] + w / 2, y), (x - w / 2, y)
                arrow(ax, *((a, b) if step == 1 else (b, a)))
    arrow(ax, (xs[-1], 0.72 - h / 2), (xs[-1], 0.25 + h / 2))
    ax.text(0.5, 0.93, "Inference service (FastAPI)", ha="center", fontsize=8, weight="bold")
    ax.text(0.5, 0.04, "Report layer (MyHeartRisk)", ha="center", fontsize=8, weight="bold")
    fig.savefig(f"{OUT}/fig_system_overview.png", dpi=300, bbox_inches="tight")


def cohort_flow():
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.set(xlim=(0, 1), ylim=(0, 1.03)); ax.axis("off")
    w, h = 0.40, 0.13
    L, R = 0.25, 0.75
    box(ax, L, 0.93, w, h, "Negative control: 2,898 eligible\n(circulatory code, no MI code,\noutside the original cohort)")
    box(ax, L, 0.74, w, h, "200 drawn at random (seed 42)\n150 main + 50 spares")
    box(ax, L, 0.55, w, h, "First 150 with an EchoPrime A4C clip\n(136 main + 14 spares), 585 clips")
    box(ax, R, 0.93, w, h, "Retraining: 3,011 eligible\n(hospital + ED codes)")
    box(ax, R, 0.74, w, h, "Excluded: 200 negative-control patients\n500 drawn at random (seed 42)")
    box(ax, R, 0.55, w, h, "467 with an EchoPrime A4C clip\ntraining 377 (1,445 clips)\nvalidation 90 (364 clips)")
    box(ax, 0.5, 0.33, 0.34, 0.15, "Original MI and healthy patients\nEchoPrime A4C filter, every split\n"
                                   "training 494 MI + 130 healthy\nvalidation 109 + 28; test 110 + 30", "#f6efe6")
    box(ax, L, 0.10, w, 0.13, "Test set: 290 patients, 985 clips\n110 MI (344), 30 healthy (56),\n150 cardiac non-MI (585)",
        "#e6f2e6")
    box(ax, R, 0.10, w, 0.13, "Training 1,001 patients (3,196 clips)\nValidation 227 patients (725 clips)\n"
                              "seeds 42, 123, 2026", "#e6f2e6")
    for x in (L, R):
        arrow(ax, (x, 0.93 - h / 2), (x, 0.74 + h / 2))
        arrow(ax, (x, 0.74 - h / 2), (x, 0.55 + h / 2))
        arrow(ax, (x, 0.55 - h / 2), (x, 0.10 + 0.065))
    arrow(ax, (0.5 - 0.10, 0.33 - 0.075), (L + 0.08, 0.10 + 0.065))
    arrow(ax, (0.5 + 0.10, 0.33 - 0.075), (R - 0.08, 0.10 + 0.065))
    fig.savefig(f"{OUT}/fig_cohort_flow.png", dpi=300, bbox_inches="tight")


def roc_old_vs_new(N, O, A):
    comps = (("MI vs cardiac non-MI", ("cardiac",)), ("MI vs healthy", ("healthy",)), ("MI vs all non-MI", ("healthy", "cardiac")))
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7), sharey=True)
    for ax, (name, negs) in zip(axes, comps):
        ax.plot([0, 1], [0, 1], "k:", lw=0.7)
        for maps, color, ls, label in (([O[s] for s in SEEDS], C_OLD, "--", "Original"),
                                       ([N[s] for s in SEEDS], C_NEW, "-", "Retrained"),
                                       ([A], C_ABL, "-.", "Ablation (seed 42)")):
            aucs = []
            for i, m in enumerate(maps):
                g = grouped(m)
                pos = np.array([s[0] for _, s in g["MI"]])
                neg = np.concatenate([[s[0] for _, s in g[k]] for k in negs])
                fpr, tpr, _ = roc_curve(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg])
                aucs.append(auc(pos, neg))
                ax.plot(fpr, tpr, color=color, ls=ls, lw=1.0, alpha=0.9)
            lab = f"{label} {np.mean(aucs):.3f}" + (" (mean)" if len(maps) > 1 else "")
            ax.plot([], [], color=color, ls=ls, lw=1.0, label=lab)
        ax.set(title=name, xlabel="1 − specificity", xlim=(0, 1), ylim=(0, 1), aspect="equal")
        ax.title.set_fontsize(8.5)
        ax.legend(loc="lower right", fontsize=6.3, frameon=False, title="AUROC", title_fontsize=6.3)
    axes[0].set_ylabel("Sensitivity")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_roc_old_vs_new.png", dpi=300, bbox_inches="tight")


def scores_by_group(N, O):
    cohort = {r["subject_id"]: r for r in csv.DictReader(open(f"{NC}/cohort.csv"))}
    names = {"heart_failure": "Heart failure", "af_flutter": "AF or flutter", "valve": "Valve disease",
             "cardiomyopathy": "Cardiomyopathy"}
    thr = {"Original": 0.4137, "Retrained": youden(42)}  # deployed seed-42 threshold; new val Youden
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), sharey=True)
    for ax, (title, m) in zip(axes, (("Original", O[42]), ("Retrained", N[42]))):
        g = grouped(m)
        sub = lambda f: [s[0] for p, s in g["cardiac"] if f(cohort[p[1:]])]
        rows = [("Healthy", [s[0] for _, s in g["healthy"]]),
                ("Cardiac: none of the four", sub(lambda r: not any(r[k] == "1" for k in SUBGROUPS)))]
        rows += [(f"Cardiac: {names[k]}", sub(lambda r, k=k: r[k] == "1")) for k in SUBGROUPS]
        rows.append(("MI", [s[0] for _, s in g["MI"]]))
        bp = ax.boxplot([v for _, v in rows], orientation="horizontal", widths=0.6, showfliers=False, patch_artist=True,
                        medianprops=dict(color="k", lw=1))
        for patch, (n, _) in zip(bp["boxes"], rows):
            patch.set_facecolor("#cfe0f3" if n == "Healthy" else "#f3d3cf" if n == "MI" else "#ececec")
        rng = np.random.RandomState(0)
        for i, (_, v) in enumerate(rows, 1):
            ax.scatter(v, i + rng.uniform(-0.18, 0.18, len(v)), s=2, color="#444", alpha=0.35, lw=0)
        t = thr[title]
        ax.axvline(t, color="#b22", lw=0.8, ls="--")
        ax.text(t, len(rows) + 0.75, f" val. threshold {t:.3f}", fontsize=6.5, color="#b22", va="center")
        ax.set_yticks(range(1, len(rows) + 1), [n for n, _ in rows], fontsize=7)
        ax.set(xlim=(0, 1), ylim=(0.4, len(rows) + 1.0), xlabel="Raw score (seed 42)")
        ax.set_title(f"{title} model", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_scores_by_group.png", dpi=300, bbox_inches="tight")


def medians(N, O):
    cohort = {r["subject_id"]: r for r in csv.DictReader(open(f"{NC}/cohort.csv"))}
    cols = ["healthy", "cardiac", *SUBGROUPS, "none of the four", "MI"]
    out = ["# Median raw test score by group", "", "Clips on `retrain/test_list.txt`; subgroups overlap.", "",
           "| Model | Seed | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 2)]
    for name, maps in (("original", O), ("retrained", N)):
        for s in SEEDS:
            g = grouped(maps[s])
            car = [(cohort[p[1:]], x[0]) for p, x in g["cardiac"]]
            v = {"healthy": [x[0] for _, x in g["healthy"]], "MI": [x[0] for _, x in g["MI"]],
                 "cardiac": [x for _, x in car],
                 "none of the four": [x for r, x in car if not any(r[k] == "1" for k in SUBGROUPS)]}
            v.update({k: [x for r, x in car if r[k] == "1"] for k in SUBGROUPS})
            out.append(f"| {name} | {s} | " + " | ".join(f"{np.median(v[c]):.3f}" for c in cols) + " |")
    open(f"{OUT}/scores_by_group_medians.md", "w").write("\n".join(out) + "\n")


def main():
    test = {line.split()[0] for line in open("retrain/test_list.txt")}
    N = {s: new(s) for s in SEEDS}
    O = {s: old(s, test) for s in SEEDS}
    A = new(42, "ablation")
    system_overview()
    cohort_flow()
    roc_old_vs_new(N, O, A)
    scores_by_group(N, O)
    medians(N, O)
    print("figures written to", OUT)


if __name__ == "__main__":
    main()
