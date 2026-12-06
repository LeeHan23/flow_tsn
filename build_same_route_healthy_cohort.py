"""Same-route healthy patients for the cohort-assembly test of the healthy controls
(paper2/same_route_healthy_plan.md).

Healthy rule of the original curation (MI vs Healthy reference.ipynb, cell 5):
non-empty hospital + ED codes, none starting with an EXCL prefix. Pool = subjects
meeting it outside every existing cohort (a4c_MI/, a4c_Normal/, negative-control,
retraining, same-route MI). The pool is small (49), so all are taken, no draw;
earliest study each.

Writes negative_control/same_route_healthy_cohort.csv and
same_route_healthy_download_urls.txt. Run: python3 build_same_route_healthy_cohort.py
"""
import csv
import os
from collections import defaultdict

from build_cardiac_nonmi_cohort import ED, HOSP, RECORDS, STUDIES, read_codes, write_cohort

OUT = "negative_control"
EXCL = ("I", "39", "40", "41", "42", "43", "44", "45",              # circulatory
        "Q2", "745", "746", "747",                                   # congenital
        "R00", "R07", "R55", "R57", "7865", "7850", "7851", "7855", "7802", "7991",  # symptoms, shock, arrest
        "Z95", "Z941", "Z867", "V450", "V458", "V433", "V125", "V421",  # history, implants
        "Z7901", "Z79891",                                           # anticoagulants
        "O1", "O903", "O994", "642", "6486", "6745")                 # pregnancy-related cardiac


def main():
    echo = {r["subject_id"] for r in csv.DictReader(open(STUDIES))}
    codes = read_codes(HOSP, echo, defaultdict(set))
    read_codes(ED, echo, codes)
    healthy = {s for s, c in codes.items() if c and not any(x.startswith(EXCL) for x in c)}
    normal = {f.split("_")[0][1:] for f in os.listdir("a4c_Normal")}
    used = normal | {f.split("_")[0][1:] for f in os.listdir("a4c_MI")}
    for c in ("cohort.csv", "training_cohort.csv", "same_route_mi_cohort.csv"):
        used |= {r["subject_id"] for r in csv.DictReader(open(f"{OUT}/{c}"))}
    pool = sorted(healthy - used)

    studies = defaultdict(list)
    for r in csv.DictReader(open(STUDIES)):
        studies[r["subject_id"]].append((r["study_datetime"], r["study_id"]))
    n_files = defaultdict(int)
    for r in csv.DictReader(open(RECORDS)):
        n_files[r["study_id"]] += 1

    rows = write_cohort(pool, ["main"] * len(pool), codes, studies, n_files,
                        f"{OUT}/same_route_healthy_cohort.csv", f"{OUT}/same_route_healthy_download_urls.txt")
    print(f"healthy by rule {len(healthy)}; a4c_Normal meeting it {len(normal & healthy)}/{len(normal)}")
    print(f"pool outside all cohorts {len(pool)} (all taken); DICOMs {sum(r['n_dicoms'] for r in rows)}")


if __name__ == "__main__":
    main()
