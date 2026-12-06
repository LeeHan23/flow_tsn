"""Training/validation curves of the three retraining runs (Stage 4, RM-9).
Stitches each seed's attempt logs in time order and reports the validation
AUROC at the best epoch and over the last 50 evaluated epochs.
Writes documentation/training_curves_rt_main_seed{42,123,2026}.png and
documentation/training_curves_rt_main.md. Run (mimic env): python plot_retrain_curves.py
"""
import glob

import numpy as np

from plot_training_curves import parse_logs, plot

out = ["# Retraining: validation AUROC over training", "",
       "| Seed | Evaluations | Last epoch | Best val AUROC (epoch; last of 4-decimal ties = saved checkpoint) | Mean val AUROC, last 50 epochs | Mean, previous 50 |",
       "|---|---|---|---|---|---|"]
for s in (42, 123, 2026):
    logs = sorted(glob.glob(f"retrain/main/LOGS/rt_main_seed{s}_attempt*.log"))
    d = parse_logs(logs)
    plot(d, f"documentation/training_curves_rt_main_seed{s}.png")
    x = np.array([e["epoch"] for e in d["evals"]]); a = np.array([e["auc"] for e in d["evals"]])
    last, prev = a[x > x.max() - 50], a[(x <= x.max() - 50) & (x > x.max() - 100)]
    out.append(f"| {s} | {len(x)} | {x.max()} | {a.max():.4f} ({x[len(a) - 1 - a[::-1].argmax()]}) | {last.mean():.4f} | {prev.mean():.4f} |")
open("documentation/training_curves_rt_main.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
