"""Ischaemic heart disease without a coded MI among the cardiac non-MI controls
(post hoc, asked for after the retraining; not in paper2/retraining_plan.md).

The MI exclusion (I21-I23, I252, 410, 412) leaves other ischaemic codes in the
control class. Counts them per split for the patients actually used (A4C clip
present), hospital + ED codes as for eligibility, and compares MI-vs-control
AUROC for controls with and without an ischaemic code on the test set.

Writes documentation/ischaemic_controls.md.
Run (mimic env): python tabulate_ischaemic_controls.py
"""
import csv
import os
from collections import defaultdict

import numpy as np

from build_cardiac_nonmi_cohort import ED, HOSP, read_codes
from negative_control_analysis import auc, cluster_boot, patient, primary_patients

NC = "negative_control"
CATS = {
    "angina (I20, 413)": ("I20", "413"),
    "other acute IHD (I24, 411)": ("I24", "411"),
    "chronic IHD excl. old MI (I25 not I252, 414)": ("I250", "I251", "I253", "I254", "I255",
                                                   "I256", "I257", "I258", "I259", "414"),
    "  of which coronary atherosclerosis (I251, 4140)": ("I251", "4140"),
    "  of which ischaemic cardiomyopathy or other (I255, 4148)": ("I255", "4148"),
}
ANY = tuple(p for k, v in CATS.items() if not k.startswith("  ") for p in v)
SCORES = [("old model, seed 42", f"{NC}/eval/predictions_test_nc_seeded42.csv"),
          ("new model, seed 42", "retrain/main/predictions_test_rt_main_seed42.csv"),
          ("new model, seed 2026", "retrain/main/predictions_test_rt_main_seed2026.csv"),
          ("new model, seed 123 (rerun)", "retrain/main/predictions_test_rt_main_seed123.csv"),
          ("ablation, seed 42", "retrain/ablation/predictions_test_rt_ablation_seed42.csv")]


def has(codes, prefixes):
    return any(c.startswith(prefixes) for c in codes)


def main():
    sets = {"p" + r["subject_id"]: r["set"] for r in csv.DictReader(open(f"{NC}/training_cohort.csv"))}
    used = defaultdict(set)
    for line in open(f"{NC}/a4c_cardiac_train_list.txt"):
        p = patient(line.split()[0])
        used[sets[p]].add(p)
    used["test"] = set(primary_patients())
    subjects = {p[1:] for v in used.values() for p in v}
    codes = read_codes(HOSP, subjects, defaultdict(set))
    read_codes(ED, subjects, codes)

    out = ["# Ischaemic codes among the cardiac non-MI controls (post hoc)", "",
           "Patients used (with an EchoPrime A4C clip); hospital + ED ICD codes. "
           "MI codes (I21-I23, I252, 410, 412) were already excluded at eligibility.", "",
           "| Code group | Train | Val | Test |", "|---|---|---|---|"]
    n = {s: len(used[s]) for s in ("train", "val", "test")}
    out.append(f"| patients | {n['train']} | {n['val']} | {n['test']} |")
    for name, pre in list(CATS.items()) + [("**any ischaemic code**", ANY)]:
        cells = []
        for s in ("train", "val", "test"):
            k = sum(has(codes[p[1:]], pre) for p in used[s])
            cells.append(f"{k} ({100 * k / n[s]:.0f}%)")
        out.append(f"| {name} | " + " | ".join(cells) + " |")

    isch = {p for p in used["test"] if has(codes[p[1:]], ANY)}
    test = {line.split()[0] for line in open("retrain/test_list.txt")}
    out += ["", f"## Test AUROC: MI vs controls with / without an ischaemic code "
            f"({len(isch)} / {n['test'] - len(isch)} patients)", "",
            "| Model | MI vs ischaemic controls | MI vs other controls |", "|---|---|---|"]
    for name, path in SCORES:
        if not os.path.exists(path):
            continue
        g = {"MI": [], "isch": [], "other": []}
        for r in csv.DictReader(open(path)):
            v, s = r["video_path"], float(r["score"])
            if v not in test or v.startswith("a4c_Normal/"):
                continue
            p = patient(v)
            k = "MI" if v.startswith("a4c_MI/") else ("isch" if p in isch else "other")
            g[k].append((p, s))
        a = {k: np.array([s for _, s in v]) for k, v in g.items()}
        cells = [f"{auc(a['MI'], a[k]):.3f} [{', '.join(f'{x:.3f}' for x in cluster_boot(auc, g['MI'], g[k]))}]"
                 for k in ("isch", "other")]
        out.append(f"| {name} | " + " | ".join(cells) + " |")
    out += ["", "Post hoc and descriptive: the subsets were not pre-specified, and codes are not "
            "timed relative to the echo."]
    open("documentation/ischaemic_controls.md", "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
