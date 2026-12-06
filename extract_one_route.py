"""Frames and flow for the one-route cohort (paper2/one_route_plan.md, "Frames and flow"):
EchoPrime-A4C clips (>= 3 frames) of negative_control/one_route_views.csv through the
unchanged pipeline (negative_control_score.extract), one class folder per label:
  mimic_frames|mimic_flow/a4c_or_MI/     label 1
  mimic_frames|mimic_flow/a4c_or_nonMI/  label 0
List files: negative_control/a4c_or_MI_list.txt, a4c_or_nonMI_list.txt (all sets together;
the split comes from one_route_cohort.csv when the training lists are built).

Run (mimic env): python extract_one_route.py
"""
import csv

from negative_control_score import NC, extract

if __name__ == "__main__":
    label = {r["study_id"]: r["label"] for r in csv.DictReader(open(f"{NC}/one_route_cohort.csv"))}
    rows = list(csv.DictReader(open(f"{NC}/one_route_views.csv")))
    for lab, cls in (("1", "a4c_or_MI"), ("0", "a4c_or_nonMI")):
        part = f"{NC}/one_route_views_{cls}.csv"
        with open(part, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(r for r in rows if label[r["study_id"]] == lab)
        clips = extract(part, cls, label=int(lab))
        n = sum(1 for _ in open(f"{NC}/{cls}_list.txt"))
        print(f"{cls}: {len(clips)} A4C clips, {n} extracted", flush=True)
