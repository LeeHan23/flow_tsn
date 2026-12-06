"""Image-level comparison after the metadata comparison found no header or timing
field that separates original-route from same-route MI (documentation/metadata_comparison.md).

Original MI and healthy clips were selected by an earlier view classifier (file-name
suffix = its A4C probability x1000, documentation/echoprime_views_test_summary.md);
cardiac and same-route MI clips only by EchoPrime argmax A4C. Per scored clip
(retrain/test_list.txt + same-route MI): EchoPrime p(A4C) of the first frame,
mean optical-flow magnitude (mean |pixel - 128| of flow_x and flow_y, every 4th
frame), and mean frame brightness (every 4th frame). Reports median [IQR] per group,
AUROC original- vs same-route MI, and the Spearman correlation of each with the
retrained seed-mean score within each MI group and within cardiac non-MI.
Post hoc, descriptive.

Reads documentation/metadata_comparison.csv (score_rt). Writes documentation/image_comparison.md
and documentation/image_comparison.csv. Run (mimic env): python image_comparison.py
"""
import csv
import glob
import os

import cv2
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from negative_control_analysis import auc

G = ["MI_orig", "MI_same", "cardiac", "healthy"]


def p_a4c():
    p = {}
    for s in ("train", "val", "test"):
        p.update({r["video_path"]: float(r["p_A4C"]) for r in csv.DictReader(open(f"documentation/echoprime_views_{s}.csv"))})
    for f, cls in (("negative_control/same_route_mi_views.csv", "a4c_MI_sameroute"), ("negative_control/views.csv", "a4c_cardiac")):
        for r in csv.DictReader(open(f)):
            p[f"{cls}/p{r['subject_id']}_{os.path.basename(r['file'])[:-4]}"] = float(r["p_A4C"])
    return p


def image_stats(clip):
    fl = sorted(glob.glob(f"mimic_flow/{clip}/flow_x_*.jpg"))[::4]
    mag = np.mean([np.abs(cv2.imread(f, 0).astype(float) - 128).mean() + np.abs(
        cv2.imread(f.replace("flow_x_", "flow_y_"), 0).astype(float) - 128).mean() for f in fl])
    fr = sorted(glob.glob(f"mimic_frames/{clip}/img_*.jpg"))[::4]
    return mag, np.mean([cv2.imread(f, 0).mean() for f in fr])


def main():
    df = pd.read_csv("documentation/metadata_comparison.csv", usecols=["group", "clip", "subject_id", "score_rt"])
    df = df[df.score_rt.notna()].copy()
    pa = p_a4c()
    df["p_A4C"] = df["clip"].map(pa)
    df[["flow_magnitude", "brightness"]] = [image_stats(c) for c in df["clip"]]
    df.to_csv("documentation/image_comparison.csv", index=False)

    out = ["# Image-level comparison of the scored clips", "",
           "Script: `image_comparison.py`. Scored clips only (test list + same-route MI). Post hoc, descriptive. "
           "Per-clip table: `documentation/image_comparison.csv`.", "",
           "| Field | " + " | ".join(G) + " | AUROC orig vs same MI |", "|---|" + "---|" * (len(G) + 1)]
    for c in ("p_A4C", "flow_magnitude", "brightness", "score_rt"):
        cells = []
        for g in G:
            x = df.loc[df.group == g, c].dropna()
            cells.append(f"{x.median():.3f} [{x.quantile(.25):.3f}, {x.quantile(.75):.3f}] (n={len(x)})")
        a, b = (df.loc[df.group == g, c].dropna().values for g in ("MI_orig", "MI_same"))
        out.append(f"| {c} | " + " | ".join(cells) + f" | {auc(a, b):.3f} |")
    out += ["", "## Spearman correlation with the retrained seed-mean score, within group", "",
            "| Field | " + " | ".join(G) + " |", "|---|" + "---|" * len(G)]
    for c in ("p_A4C", "flow_magnitude", "brightness"):
        cells = []
        for g in G:
            d = df[(df.group == g)].dropna(subset=[c])
            r, p = spearmanr(d[c], d.score_rt)
            cells.append(f"{r:.2f} (p={p:.1g})")
        out.append(f"| {c} | " + " | ".join(cells) + " |")
    out += ["", "## Restricted to clean A4C clips (EchoPrime p(A4C) threshold), retrained seed-mean score", "",
            "| p(A4C) ≥ | Clips orig / same / cardiac | Median score orig / same / cardiac | "
            "AUROC orig vs same MI | AUROC same MI vs cardiac | AUROC orig MI vs cardiac |", "|---|---|---|---|---|---|"]
    for t in (0, 0.95, 0.98):
        o, s, c = (df[(df.group == g) & (df.p_A4C >= t)].score_rt for g in ("MI_orig", "MI_same", "cardiac"))
        out.append(f"| {t} | {len(o)} / {len(s)} / {len(c)} | {o.median():.2f} / {s.median():.2f} / {c.median():.2f} | "
                   f"{auc(o, s):.3f} | {auc(s, c):.3f} | {auc(o, c):.3f} |")
    open("documentation/image_comparison.md", "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
