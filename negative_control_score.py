"""Score the negative-control A4C clips with the three seeded Flow checkpoints
(paper2/negative_control_plan.md). Evaluation only: no retraining, threshold
and Platt parameters unchanged.

Clips: negative_control/views.csv rows EchoPrime calls A4C with >= 3 frames
(the shortest training clip has 3). They go through the training pipeline
unchanged -- extract_mimic_frames -> preprocess_mimic -> extract_flow -- into
mimic_frames/a4c_cardiac/ and mimic_flow/a4c_cardiac/, then main_tsn.py
--evaluate per seed. The test list is the original mimic_test_list.txt plus
the new clips (label 0), so the same run re-scores the original test set:
its scores must match predictions_test_seeded*.csv, which shows the pipeline
is unchanged.

Writes negative_control/eval/predictions_test_nc_seeded{42,123,2026}.csv.

Run (mimic env): python negative_control_score.py
"""
import csv
import os
import subprocess
import sys
from multiprocessing import Pool

import extract_flow
import extract_mimic_frames
import preprocess_mimic

HERE = os.path.dirname(os.path.abspath(__file__))
DL = "/run/media/han/MEEEE/physionet.org/files/mimic-iv-echo/1.0.1/"
NC = f"{HERE}/negative_control"
CLASS = "a4c_cardiac"
SEEDS = (42, 123, 2026)


def extract(views_csv, cls, label=0):
    """EchoPrime-A4C clips (>= 3 frames) of views_csv -> mimic_frames/<cls>/ and
    mimic_flow/<cls>/ (given label); writes negative_control/<cls>_list.txt."""
    clips = [r for r in csv.DictReader(open(views_csv))
             if r["top_view"] == "A4C" and int(r["n_frames"]) >= 3]

    # DICOMs linked under training-style names: p<subject>_<study>_<nnnn>.dcm
    dcm_dir = f"{NC}/{cls}_dcm"
    os.makedirs(dcm_dir, exist_ok=True)
    for r in clips:
        link = f"{dcm_dir}/p{r['subject_id']}_{os.path.basename(r['file'])}"
        if not os.path.islink(link):
            os.symlink(DL + r["file"], link)

    frames = f"{HERE}/mimic_frames"
    extract_mimic_frames.process_specific_folders(
        {dcm_dir: (cls, label)}, frames, f"{NC}/{cls}_list.txt",
        skip_log_filename=f"{NC}/{cls}_skips.log")
    preprocess_mimic.process_directory(f"{frames}/{cls}")
    with Pool(max(1, os.cpu_count() - 2)) as pool:
        pool.map(extract_flow.compute_and_save_flow,
                 [(f"{frames}/{cls}/{d}", f"{HERE}/mimic_flow/{cls}/{d}")
                  for d in sorted(os.listdir(f"{frames}/{cls}"))])
    return clips


def main():
    clips = extract(f"{NC}/views.csv", CLASS)
    new = [line.split()[:3] for line in open(f"{NC}/{CLASS}_list.txt")]
    eval_list = f"{NC}/eval_list.txt"
    with open(eval_list, "w") as f:
        f.writelines(open(f"{HERE}/mimic_test_list.txt"))
        f.writelines(" ".join(x) + "\n" for x in new)
    print(f"{len(clips)} A4C clips, {len(new)} extracted, eval list {eval_list}")

    os.makedirs(f"{NC}/eval/final", exist_ok=True)       # main_tsn writes final/ and predictions to cwd
    for seed in SEEDS:
        subprocess.run([sys.executable, f"{HERE}/main_tsn.py", "mimic", "Flow",
                        f"{HERE}/mimic_train_list.txt", f"{HERE}/mimic_val_list.txt",
                        "--test-list", eval_list, "--arch", "resnet101", "--num_segments", "5",
                        "--resume", f"{HERE}/check_point/seeded{seed}_flow_model_best.pth.tar",
                        "--evaluate", "--snapshot_pref", f"nc_seeded{seed}"],
                       cwd=f"{NC}/eval", check=True,
                       stdout=open(f"{NC}/eval/eval_seeded{seed}.log", "w"), stderr=subprocess.STDOUT)
        check(seed)


def check(seed):
    """Original test clips must score as in the published predictions."""
    old = {r["video_path"]: float(r["score"]) for r in csv.DictReader(open(f"{HERE}/predictions_test_seeded{seed}.csv"))}
    new = {r["video_path"]: float(r["score"]) for r in
           csv.DictReader(open(f"{NC}/eval/predictions_test_nc_seeded{seed}.csv"))}
    diff = max(abs(new[k] - v) for k, v in old.items())
    n_nc = sum(k.startswith(CLASS) for k in new)
    print(f"seed {seed}: {n_nc} cardiac non-MI clips scored; original test max |diff| {diff:.2e}")
    assert diff < 1e-3, f"seed {seed}: original test scores changed (max diff {diff})"


if __name__ == "__main__":
    main()
