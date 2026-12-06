"""Same-route MI patients for the cohort-assembly test (paper2/same_route_mi_plan.md,
Stage 3 review DA-1 / RM-1).

MI patients drawn the way the cardiac non-MI controls were: MI-coded MIMIC-IV-ECHO
subjects (hospital + ED codes, the training MI definition I21, I22, I23, I252,
410) outside every existing cohort (a4c_MI/, a4c_Normal/, the 200 negative-control
and 500 retraining patients), random order (seed 42), earliest study each.
Draws 150 main + 50 spares, as the negative control did.

Writes negative_control/same_route_mi_cohort.csv and same_route_mi_download_urls.txt
(main patients first, so the download can stop once 150 have an A4C clip).
Run: python3 build_same_route_mi_cohort.py
"""
import csv
import os
import random
from collections import defaultdict

from build_cardiac_nonmi_cohort import ED, HOSP, RECORDS, STUDIES, read_codes, write_cohort

OUT = "negative_control"
MI = ("I21", "I22", "I23", "I252", "410")     # training MI label (MI vs Healthy reference.ipynb)
N_MAIN, N_SPARE = 150, 50


def main():
    echo = {r["subject_id"] for r in csv.DictReader(open(STUDIES))}
    codes = read_codes(HOSP, echo, defaultdict(set))
    read_codes(ED, echo, codes)
    used = {f.split("_")[0][1:] for lab in ("a4c_MI", "a4c_Normal") for f in os.listdir(lab)}
    for c in ("cohort.csv", "training_cohort.csv"):
        used |= {r["subject_id"] for r in csv.DictReader(open(f"{OUT}/{c}"))}
    pool = sorted(s for s, c in codes.items() if s not in used and any(x.startswith(MI) for x in c))

    studies = defaultdict(list)
    for r in csv.DictReader(open(STUDIES)):
        studies[r["subject_id"]].append((r["study_datetime"], r["study_id"]))
    n_files = defaultdict(int)
    for r in csv.DictReader(open(RECORDS)):
        n_files[r["study_id"]] += 1

    picked = random.Random(42).sample(pool, N_MAIN + N_SPARE)
    rows = write_cohort(picked, ["main"] * N_MAIN + ["spare"] * N_SPARE, codes, studies, n_files,
                        f"{OUT}/same_route_mi_cohort.csv", f"{OUT}/same_route_mi_download_urls.txt")
    acute = sum(any(x.startswith(("I21", "I22", "410")) for x in codes[r["subject_id"]]) for r in rows[:N_MAIN])
    print(f"MI pool outside all cohorts {len(pool)}; picked {len(rows)} ({N_MAIN} main + {N_SPARE} spare)")
    print(f"acute-coded (I21/I22/410) {acute}/{N_MAIN} main")
    print(f"DICOMs: main {sum(r['n_dicoms'] for r in rows[:N_MAIN])}, all {sum(r['n_dicoms'] for r in rows)}")


if __name__ == "__main__":
    main()
