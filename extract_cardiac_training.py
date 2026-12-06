"""Frames and flow for the retraining cardiac non-MI patients
(paper2/retraining_plan.md): EchoPrime-A4C clips (>= 3 frames) of
negative_control/training_views.csv through the unchanged training pipeline,
as negative_control_score.extract does for the negative control.

Writes mimic_frames/a4c_cardiac_train/, mimic_flow/a4c_cardiac_train/ and
negative_control/a4c_cardiac_train_list.txt (train and val patients together;
the split comes from training_cohort.csv when the list files are built).

Run (mimic env): python extract_cardiac_training.py
"""
from negative_control_score import NC, extract

if __name__ == "__main__":
    clips = extract(f"{NC}/training_views.csv", "a4c_cardiac_train")
    n = sum(1 for _ in open(f"{NC}/a4c_cardiac_train_list.txt"))
    print(f"{len(clips)} A4C clips, {n} extracted")
