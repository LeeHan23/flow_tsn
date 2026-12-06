"""Paper 2 summary figures for every experiment (paper2/draft_v0.8.md, "Figures").

  fig_model_comparison.png  Supplementary Figure S6: original design, flow vs RGB vs fusion vs flow magnitude (per seed)
  fig_all_designs.png       Figure 7: test AUROC of every design, original -> one route (per seed + seed mean, 95% CI)
  fig_one_route.png         Figure 6: one-route model, (a) test ROC per seed, (b) pre-specified analyses (seed mean, 95% CI)

Numbers come from the files the draft cites: Table 3 (paper2/draft_v0.6.md, from REPORT.md),
documentation/{same_route_mi,same_route_healthy,one_route,one_route_secondary}_results.md
and one_route/main/predictions_test_or_seed*.csv.

Palette: categorical slots 1-3 of the dataviz reference palette (validated all-pairs, light);
slot 3 is below 3:1 contrast, so every mark is also direct-labelled or shape-coded.
Writes to documentation/. Run (mimic env): python paper2_experiment_figures.py
"""
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve

from negative_control_analysis import auc
from retraining_analysis import SEEDS, preds

OUT = "documentation"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})

NUM = r"([\d.]+)"
CELL = rf"{NUM} \[{NUM}, {NUM}\]"


def md_row(path, name, model=None):
    """(seed values, mean, lo, hi) from a results-table row whose first cells are name [, model]."""
    for line in open(path):
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if cells[0] == name and (model is None or cells[1] == model) and "[" in cells[-1]:
            vals = [float(re.match(NUM, c).group(1)) for c in cells[-4:-1]]
            m = re.search(rf"{NUM}(?: ± [\d.]+)? \[{NUM}, {NUM}\]", cells[-1])
            return vals, float(m.group(1)), float(m.group(2)), float(m.group(3))
    raise KeyError(f"{name} / {model} not in {path}")


def chance(ax, axis="x"):
    (ax.axvline if axis == "x" else ax.axhline)(0.5, color=MUTED, lw=0.8, ls=(0, (3, 3)), zorder=0)


def model_comparison():
    rows = [("Flow TSN", [0.8761, 0.8710, 0.8581]), ("RGB+flow fusion", [0.8569, 0.8316, 0.8580]),
            ("RGB TSN", [0.8409, 0.8245, 0.8454])]
    fig, ax = plt.subplots(figsize=(5.2, 2.0))
    for i, (name, v) in enumerate(rows):
        y = len(rows) - i
        ax.scatter(v, [y] * 3, s=28, color=BLUE, edgecolor="white", lw=1, zorder=3)
        ax.plot([np.mean(v)] * 2, [y - 0.25, y + 0.25], color=INK, lw=2, zorder=4)
        ax.text(0.99, y, f"{np.mean(v):.3f} ± {np.std(v, ddof=1):.3f}", va="center", ha="right", color=INK,
                transform=ax.get_yaxis_transform())
    ax.errorbar(0.6246, 0, xerr=[[0.6246 - 0.5480], [0.7003 - 0.6246]], fmt="D", ms=5, color=MUTED, capsize=0, lw=1.5)
    ax.text(0.99, 0, "0.625 [0.548, 0.700]", va="center", ha="right", color=INK, transform=ax.get_yaxis_transform())
    ax.set_yticks(range(len(rows), -1, -1), [r[0] for r in rows] + ["Flow-magnitude\nlogistic regression"])
    ax.set(xlim=(0.5, 1.0), xlabel="Test AUROC, MI vs controls without cardiac codes", ylim=(-0.6, len(rows) + 0.6))
    ax.grid(axis="x", color=GRID, lw=0.6); chance(ax)
    fig.savefig(f"{OUT}/fig_model_comparison.png", dpi=300, bbox_inches="tight")


def all_designs():
    H, M, O = (f"{OUT}/same_route_healthy_results.md", f"{OUT}/same_route_mi_results.md", f"{OUT}/one_route_results.md")
    flow = [0.8761, 0.8710, 0.8581]
    V = open(f"{OUT}/v08_analyses.md").read()
    lo0, hi0 = map(float, re.search(r"\| Clip level \(as in Table 4.*?\[([\d.]+), ([\d.]+)\]", V).groups())
    setting = {}  # row index -> AUROC of echo during an admission alone (v08_analyses.md section 6)
    for i, key in ((0, "Original internal test"), (1, "Same-route MI vs same-route without"),
                   (3, "Same-route MI vs cardiac"), (6, "One-route test")):
        cells = [c.strip() for c in re.search(rf"^\| {re.escape(key)}.*$", V, re.M).group(0).strip("|").split("|")]
        setting[i] = float(cells[4].split()[0])
    probe = {}  # row index -> EchoPrime linear probe AUROC (v08_p2_analyses.md)
    P2 = open(f"{OUT}/v08_p2_analyses.md").read()
    for i, (lab, d) in enumerate([("Curated MI vs no cardiac codes", "original"), ("Same-route MI vs same-route no", "original"),
                                  ("Curated MI vs cardiac non-MI", "original"), ("Same-route MI vs cardiac non-MI", "original"),
                                  ("Curated MI vs cardiac non-MI", "retrained"), ("Same-route MI vs cardiac non-MI", "retrained"),
                                  ("One-route MI vs non-MI, clip", "one-route")]):
        line = re.search(rf"^\| {re.escape(lab)}[^|]* \| {d} \|.*$", P2, re.M).group(0)
        probe[i] = float(line.strip("|").split("|")[-1].split()[0])
    rows = [  # label, colour, marker, (seeds, mean, lo, hi)
        ("Original model\nCurated MI vs no cardiac codes\n(internal test set)", BLUE, "o", (flow, np.mean(flow), lo0, hi0)),
        ("Original model\nSame-route MI vs same-route no cardiac codes", BLUE, "o", md_row(H, "Same-route MI vs same-route healthy", "original")),
        ("Original model\nCurated MI vs other heart disease", BLUE, "o", md_row(M, "Original-route MI vs cardiac", "original")),
        ("Original model\nSame-route MI vs other heart disease", BLUE, "o", md_row(M, "Same-route MI vs cardiac", "original")),
        ("Retrained model\nCurated MI vs other heart disease", ORANGE, "s", md_row(M, "Original-route MI vs cardiac", "retrained")),
        ("Retrained model\nSame-route MI vs other heart disease", ORANGE, "s", md_row(M, "Same-route MI vs cardiac", "retrained")),
        ("One-route model\nAcute MI vs inpatients without MI", AQUA, "^", md_row(O, "MI vs non-MI")),
    ]
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for i, (label, c, mk, (v, m, lo, hi)) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.scatter(v, [y] * 3, s=24, color=c, marker=mk, edgecolor="white", lw=1, zorder=3, alpha=0.9)
        if lo is not None:
            ax.plot([lo, hi], [y - 0.28] * 2, color=c, lw=2, solid_capstyle="round")
        ax.plot([m] * 2, [y - 0.4, y - 0.16], color=INK, lw=2)
        ci = f" [{lo:.3f}, {hi:.3f}]" if lo is not None else " (seed range)"
        ax.text(1.01, y, f"{m:.3f}{ci}", va="center", color=INK, transform=ax.get_yaxis_transform())
        if i in setting:
            ax.scatter([setting[i]], [y + 0.28], s=30, marker="D", facecolor="white", edgecolor=MUTED, lw=1.2, zorder=4,
                       label="Echo setting alone (inpatient or not)" if i == 0 else None)
        ax.scatter([probe[i]], [y + 0.28], s=46, marker="*", color=INK, lw=0, zorder=4,
                   label="EchoPrime linear probe, same design" if i == 0 else None)
    ax.set_yticks(range(len(rows) - 1, -1, -1), [r[0] for r in rows], fontsize=7)
    ax.legend(loc="upper left", frameon=False, fontsize=7, handletextpad=0.3)
    ax.set(xlim=(0.38, 1.0), ylim=(-0.7, len(rows) - 0.4), xlabel="Test AUROC (dots: seeds 42, 123, 2026; black tick: seed mean; bar: 95% CI)")
    ax.grid(axis="x", color=GRID, lw=0.6); chance(ax)
    fig.savefig(f"{OUT}/fig_all_designs.png", dpi=300, bbox_inches="tight")


def one_route():
    O, S = f"{OUT}/one_route_results.md", f"{OUT}/one_route_secondary.md"
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.4), gridspec_kw={"width_ratios": [1, 1.5]})
    test = {x.split()[0]: int(x.split()[2]) for x in open("one_route/test_list.txt")}
    for s, ls in zip(SEEDS, ("-", "--", ":")):
        p = preds(f"one_route/main/predictions_test_or_seed{s}.csv")
        y, sc = np.array([test[v] for v in p]), np.array(list(p.values()))
        fpr, tpr, _ = roc_curve(y, sc)
        a.plot(fpr, tpr, color=AQUA, lw=1.5, ls=ls, label=f"seed {s} ({auc(sc[y == 1], sc[y == 0]):.3f})")
    a.plot([0, 1], [0, 1], color=MUTED, lw=0.8, ls=(0, (3, 3)))
    a.set(xlabel="1 − specificity", ylabel="Sensitivity", xlim=(0, 1), ylim=(0, 1), aspect="equal",
          title="(a) Test ROC, MI vs non-MI (clip level)")
    a.title.set_fontsize(8); a.legend(frameon=False, fontsize=6.5, loc="lower right", handlelength=1.6, borderaxespad=0.2)

    names = [("MI vs non-MI", "Primary: all non-MI (clip)"), ("MI vs non-MI, patient level", "Patient level"),
             ("heart_failure", "vs heart failure"), ("af_flutter", "vs AF or flutter"), ("valve", "vs valve disease"),
             ("cardiomyopathy", "vs cardiomyopathy"), ("ischaemic_non_mi", "vs non-infarct ischaemic"),
             ("circulatory, none of the above", "vs other circulatory codes"),
             ("MI in original cohort", "MI in original curated cohort"), ("MI not in original cohort", "MI not in curated cohort"),
             ("Vivid S70", "Vivid S70 only"), ("Vivid E95", "Vivid E95 only")]
    rows = [(lab, md_row(O, n)) for n, lab in names]
    for lab, level in (("Seed ensemble, clip (post hoc)", "clip"), ("Seed ensemble, patient (post hoc)", "patient")):
        line = next(x for x in open(S) if x.startswith(f"| {level} |"))
        m, lo, hi = map(float, re.findall(CELL, line)[-1])
        rows.append((lab, (None, m, lo, hi)))
    for i, (lab, (_, m, lo, hi)) in enumerate(rows):
        y = len(rows) - 1 - i
        c = INK if i == 0 else AQUA
        b.plot([lo, hi], [y, y], color=c, lw=1.8, solid_capstyle="round")
        b.plot(m, y, "^" if i else "D", color=c, ms=5, mec="white", mew=0.8)
        b.text(1.01, y, f"{m:.3f} [{lo:.3f}, {hi:.3f}]", va="center", fontsize=6.5, color=INK, transform=b.get_yaxis_transform())
    b.set_yticks(range(len(rows) - 1, -1, -1), [r[0] for r in rows], fontsize=6.5)
    b.set(xlim=(0.25, 0.9), xlabel="Test AUROC, seed mean [95% CI]", title="(b) Pre-specified analyses and post hoc ensemble")
    b.title.set_fontsize(8); b.grid(axis="x", color=GRID, lw=0.6); chance(b)
    for y in (len(rows) - 2.5, len(rows) - 8.5, len(rows) - 10.5, len(rows) - 12.5):
        b.axhline(y, color=GRID, lw=0.6)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_one_route.png", dpi=300, bbox_inches="tight")


if __name__ == "__main__":
    model_comparison(); all_designs(); one_route()
    print("wrote fig_model_comparison.png, fig_all_designs.png, fig_one_route.png")
