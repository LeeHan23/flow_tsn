"""Train/val/test lists for the one-route model (paper2/one_route_plan.md).

Clips: negative_control/a4c_or_{MI,nonMI}_list.txt (EchoPrime A4C, >= 3 frames,
written by extract_one_route.py). Split: the patient-level 'set' column of
one_route_cohort.csv, fixed before download. Writes one_route/{train,val,test}_list.txt
and asserts no patient is in two splits.

Run: python3 build_one_route_lists.py
"""
import csv
import os

NC = "negative_control"
OUT = "one_route"


def main():
    split = {"p" + r["subject_id"]: r["set"] for r in csv.DictReader(open(f"{NC}/one_route_cohort.csv"))}
    lines = [" ".join(x.split()[:3]) + "\n"
             for c in ("a4c_or_MI", "a4c_or_nonMI") for x in open(f"{NC}/{c}_list.txt")]
    patient = lambda x: x.split("/")[1].split("_")[0]
    os.makedirs(OUT, exist_ok=True)
    pats = {}
    for s in ("train", "val", "test"):
        part = [x for x in lines if split[patient(x)] == s]
        open(f"{OUT}/{s}_list.txt", "w").writelines(part)
        pats[s] = {patient(x) for x in part}
        for lab in "10":
            sub = [x for x in part if x.split()[2] == lab]
            print(f"{s} label {lab}: {len(sub)} clips, {len({patient(x) for x in sub})} patients")
    assert sum(len(v) for v in pats.values()) == len(set().union(*pats.values())), "patient in two splits"
    print("no patient in two splits")


if __name__ == "__main__":
    main()
