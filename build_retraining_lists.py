"""List files for the retraining and its ablation (paper2/retraining_plan.md).

Every clip is EchoPrime A4C (argmax, first frame) with >= 3 frames:
  original MI / healthy  documentation/echoprime_views_{train,val,test}.csv
  new cardiac non-MI     negative_control/training_views.csv (train/val by training_cohort.csv)
  test cardiac non-MI    the 150 negative-control patients (negative_control_analysis.primary_patients)

Writes retrain/{train,val,test}_list.txt (MI vs healthy + cardiac non-MI) and
retrain/ablation_{train,val}_list.txt (MI vs healthy only; same test list).
Asserts no patient is in two splits.

Run: python3 build_retraining_lists.py
"""
import csv
import os

from negative_control_analysis import patient, primary_patients

NC = "negative_control"
OUT = "retrain"


def original(split):
    a4c = {r["video_path"] for r in csv.DictReader(open(f"documentation/echoprime_views_{split}.csv"))
           if r["top_view"] == "A4C"}
    return [line for line in open(f"mimic_{split}_list.txt")
            if line.split()[0] in a4c and int(line.split()[1]) >= 3]


def main():
    cohort_set = {"p" + r["subject_id"]: r["set"] for r in csv.DictReader(open(f"{NC}/training_cohort.csv"))}
    new = [line for line in open(f"{NC}/a4c_cardiac_train_list.txt")]   # all EchoPrime A4C, >= 3 frames
    test_nc = set(primary_patients())
    cardiac = {
        "train": [x for x in new if cohort_set[patient(x.split()[0])] == "train"],
        "val": [x for x in new if cohort_set[patient(x.split()[0])] == "val"],
        "test": [x for x in open(f"{NC}/a4c_cardiac_list.txt") if patient(x.split()[0]) in test_nc],
    }

    os.makedirs(OUT, exist_ok=True)
    pats = {}
    for split in ("train", "val", "test"):
        orig = original(split)
        lines = [" ".join(x.split()[:3]) + "\n" for x in orig + cardiac[split]]
        open(f"{OUT}/{split}_list.txt", "w").writelines(lines)
        if split != "test":
            open(f"{OUT}/ablation_{split}_list.txt", "w").writelines(orig)
        pats[split] = {patient(x.split()[0]) for x in lines}
        n = lambda c: sum(x.startswith(c) for x in lines)
        print(f"{split}: MI {n('a4c_MI/')}, healthy {n('a4c_Normal/')}, cardiac {len(cardiac[split])} clips "
              f"({len({patient(x.split()[0]) for x in cardiac[split]})} patients); total {len(lines)}")
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        assert not pats[a] & pats[b], f"patients in {a} and {b}: {sorted(pats[a] & pats[b])[:5]}"
    print("no patient in two splits")


if __name__ == "__main__":
    main()
