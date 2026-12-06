"""Cardiac non-MI patients for retraining with a realistic control class
(option 2 after the negative control, documentation/negative_control_results.md).

Same eligibility as build_cardiac_nonmi_cohort.py (cardiac/circulatory code,
no MI code, not a training subject) but with hospital AND ED diagnosis codes
(paper2/retraining_plan.md), so an MI coded only in the ED excludes. Also
excludes the 200 negative-control subjects, which stay the held-out test
set. Draws 500 subjects (seed 42), earliest study each, split 400 train /
100 val at patient level.

Writes negative_control/training_cohort.csv and training_download_urls.txt.
Run: python3 build_cardiac_training_cohort.py
"""
import csv
import random
from collections import defaultdict

from build_cardiac_nonmi_cohort import load_eligible, write_cohort

OUT = "negative_control"
N_TRAIN, N_VAL = 400, 100


def main():
    eligible, codes, studies, n_files = load_eligible(ed=True)
    held_out = {r["subject_id"] for r in csv.DictReader(open(f"{OUT}/cohort.csv"))}
    pool = [s for s in eligible if s not in held_out]
    picked = random.Random(42).sample(pool, N_TRAIN + N_VAL)
    sets = ["train"] * N_TRAIN + ["val"] * N_VAL
    rows = write_cohort(picked, sets, codes, studies, n_files,
                        f"{OUT}/training_cohort.csv", f"{OUT}/training_download_urls.txt")

    print(f"eligible {len(eligible)}; minus {len(held_out & set(eligible))} negative-control -> pool {len(pool)}")
    print(f"picked {len(rows)} ({N_TRAIN} train + {N_VAL} val); DICOMs {sum(r['n_dicoms'] for r in rows)}")
    by_set = defaultdict(int)
    for r in rows:
        for k in ("heart_failure", "af_flutter", "valve", "cardiomyopathy"):
            by_set[(r["set"], k)] += r[k]
    for k in ("heart_failure", "af_flutter", "valve", "cardiomyopathy"):
        print(f"  {k}: train {by_set[('train', k)]}/{N_TRAIN}, val {by_set[('val', k)]}/{N_VAL}")


if __name__ == "__main__":
    main()
