"""Reprocessing check after the same-route MI test (documentation/same_route_mi_results.md).

Is the route cue in the clips (original curation) or in the processing (original
MI/healthy frames extracted March 2026, cardiac and same-route clips October/
November 2026)? Re-extracts a random sample of original-route test clips (50 MI,
20 healthy; seed 0) from their DICOMs through today's pipeline
(extract_mimic_frames -> preprocess_mimic -> extract_flow) into
mimic_frames|mimic_flow/a4c_reproc_{MI,Normal}/, then
  1. compares old and new frames and flow images pixel by pixel;
  2. scores the new copies with the three retrained checkpoints and compares
     with the published scores of the same clips.
Cue in processing: new copies score like same-route MI (median ~0.2).
Cue in the clips: new copies score as before.

Writes documentation/reprocess_check.md. Run (mimic env): python reprocess_check.py
"""
import csv
import os
import random
import subprocess
import sys
from multiprocessing import Pool

import cv2
import numpy as np

import extract_flow
import extract_mimic_frames
import preprocess_mimic
from retraining_analysis import SEEDS, preds

HERE = os.path.dirname(os.path.abspath(__file__))
NC = f"{HERE}/negative_control"
EV = f"{NC}/reprocess_eval"
SRC = {"MI": ("a4c_MI", 1, 50), "Normal": ("a4c_Normal", 0, 20)}


def sample():
    test = [line.split()[0] for line in open(f"{HERE}/retrain/test_list.txt")]
    rng = random.Random(0)
    return {k: sorted(rng.sample([v for v in test if v.startswith(src + "/")], n)) for k, (src, _, n) in SRC.items()}


def extract(clips):
    lst = f"{NC}/reproc_list.txt"
    if os.path.exists(lst):
        return lst
    dirs = {}
    for k, vs in clips.items():
        src, label, _ = SRC[k]
        d = f"{NC}/reproc_{k}_dcm"
        os.makedirs(d, exist_ok=True)
        for v in vs:
            name = v.split("/")[1]
            if not os.path.islink(f"{d}/{name}.dcm"):
                os.symlink(f"{HERE}/{src}/{name}.dcm", f"{d}/{name}.dcm")
        dirs[d] = (f"a4c_reproc_{k}", label)
    extract_mimic_frames.process_specific_folders(dirs, f"{HERE}/mimic_frames", lst,
                                                  skip_log_filename=f"{NC}/reproc_skips.log")
    jobs = []
    for k in clips:
        preprocess_mimic.process_directory(f"{HERE}/mimic_frames/a4c_reproc_{k}")
        jobs += [(f"{HERE}/mimic_frames/a4c_reproc_{k}/{d}", f"{HERE}/mimic_flow/a4c_reproc_{k}/{d}")
                 for d in sorted(os.listdir(f"{HERE}/mimic_frames/a4c_reproc_{k}"))]
    with Pool(max(1, os.cpu_count() - 2)) as pool:
        pool.map(extract_flow.compute_and_save_flow, jobs)
    return lst


def pixel_diff(old_dir, new_dir):
    """(n files old, n files new, mean |diff| over common files, share of identical files)."""
    a, b = sorted(os.listdir(old_dir)), sorted(os.listdir(new_dir))
    common = sorted(set(a) & set(b))
    d = [np.abs(cv2.imread(f"{old_dir}/{f}").astype(float) - cv2.imread(f"{new_dir}/{f}").astype(float)).mean()
         for f in common]
    return len(a), len(b), float(np.mean(d)), float(np.mean(np.array(d) == 0))


def main():
    clips = sample()
    lst = extract(clips)
    os.makedirs(f"{EV}/final", exist_ok=True)
    for s in SEEDS:
        out = f"{EV}/predictions_test_reproc_rt_main{s}.csv"
        if not os.path.exists(out):
            subprocess.run([sys.executable, f"{HERE}/main_tsn.py", "mimic", "Flow", f"{HERE}/retrain/train_list.txt",
                            f"{HERE}/retrain/val_list.txt", "--test-list", lst, "--arch", "resnet101",
                            "--num_segments", "5", "--resume",
                            f"{HERE}/retrain/main/check_point/rt_main_seed{s}_flow_model_best.pth.tar",
                            "--evaluate", "--snapshot_pref", f"reproc_rt_main{s}"],
                           cwd=EV, check=True, stdout=open(f"{EV}/eval_reproc_rt_main{s}.log", "w"),
                           stderr=subprocess.STDOUT)

    out = ["# Reprocessing check (original-route test clips through today's pipeline)", "",
           "Script: `reprocess_check.py`. Random sample (seed 0) of original-route test clips re-extracted from their "
           "DICOMs (`a4c_MI/`, `a4c_Normal/`) with the current `extract_mimic_frames` -> `preprocess_mimic` -> "
           "`extract_flow`, then scored with the three retrained checkpoints.", "",
           "## Pixel comparison, old (March 2026) vs new extraction", "",
           "| Group | Clips | Frame count equal | Frames mean abs diff | Frames identical | Flow count equal | Flow mean abs diff | Flow identical |",
           "|---|---|---|---|---|---|---|---|"]
    for k, vs in clips.items():
        fr, fl = [], []
        for v in vs:
            name = v.split("/")[1]
            fr.append(pixel_diff(f"{HERE}/mimic_frames/{v}", f"{HERE}/mimic_frames/a4c_reproc_{k}/{name}"))
            fl.append(pixel_diff(f"{HERE}/mimic_flow/{v}", f"{HERE}/mimic_flow/a4c_reproc_{k}/{name}"))
        cell = lambda r: (f"{sum(x[0] == x[1] for x in r)}/{len(r)}", f"{np.mean([x[2] for x in r]):.3f}",
                          f"{np.mean([x[3] for x in r]):.3f}")
        out.append(f"| {k} | {len(vs)} | " + " | ".join(cell(fr) + cell(fl)) + " |")

    out += ["", "## Scores, published vs re-extracted (retrained model)", "",
            "| Group | Seed | Median published | Median re-extracted | Mean abs diff | Max abs diff |", "|---|---|---|---|---|---|"]
    for s in SEEDS:
        pub = preds(f"{HERE}/retrain/main/predictions_test_rt_main_seed{s}.csv")
        new = preds(f"{EV}/predictions_test_reproc_rt_main{s}.csv")
        for k, vs in clips.items():
            a = np.array([pub[v] for v in vs])
            b = np.array([new[f"a4c_reproc_{k}/{v.split('/')[1]}"] for v in vs])
            out.append(f"| {k} | {s} | {np.median(a):.3f} | {np.median(b):.3f} | {np.mean(np.abs(a - b)):.4f} | "
                       f"{np.max(np.abs(a - b)):.4f} |")
    open(f"{HERE}/documentation/reprocess_check.md", "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
