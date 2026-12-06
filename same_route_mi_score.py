"""Score the same-route MI clips (paper2/same_route_mi_plan.md, RM-1).

Analysis set: the first 150 patients of negative_control/same_route_mi_cohort.csv
(main, then spares, in drawn order) with an EchoPrime A4C clip of >= 3 frames;
all their A4C clips. Frames and flow through the unchanged pipeline
(negative_control_score.extract, label 1) into mimic_frames/ and
mimic_flow/a4c_MI_sameroute/.

Evaluation only, on retrain/test_list.txt plus the new clips, with the three
retrained checkpoints (retrain/main) and the three original ones. The original
test clips must reproduce the existing predictions (max |diff| < 1e-3).

Writes negative_control/same_route_mi_views_analysis.csv (analysis-set rows of
the view check) and negative_control/same_route_eval/predictions_test_sr_{rt_main,seeded}{seed}.csv.
Run (mimic env): python same_route_mi_score.py
"""
import csv
import os
import subprocess
import sys

from negative_control_score import HERE, NC, SEEDS, extract

CLS = "a4c_MI_sameroute"
EV = f"{NC}/same_route_eval"
N = 150
MODELS = {  # prefix -> (train list, val list, checkpoint pattern, reference prediction files)
    "sr_rt_main": ("retrain/train_list.txt", "retrain/val_list.txt",
                   "retrain/main/check_point/rt_main_seed{}_flow_model_best.pth.tar",
                   ["retrain/main/predictions_test_rt_main_seed{}.csv"]),
    "sr_seeded": ("mimic_train_list.txt", "mimic_val_list.txt",
                  "check_point/seeded{}_flow_model_best.pth.tar",
                  ["predictions_test_seeded{}.csv", "negative_control/eval/predictions_test_nc_seeded{}.csv"]),
}


def analysis_views():
    """View-check rows of the first N drawn patients with an A4C clip (>= 3 frames)."""
    views = list(csv.DictReader(open(f"{NC}/same_route_mi_views.csv")))
    a4c = {r["study_id"] for r in views if r["top_view"] == "A4C" and int(r["n_frames"]) >= 3}
    keep = [r["study_id"] for r in csv.DictReader(open(f"{NC}/same_route_mi_cohort.csv")) if r["study_id"] in a4c][:N]
    assert len(keep) == N, len(keep)
    out = f"{NC}/same_route_mi_views_analysis.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=views[0].keys())
        w.writeheader()
        w.writerows(r for r in views if r["study_id"] in set(keep))
    return out


def scores(path):
    return {r["video_path"]: float(r["score"]) for r in csv.DictReader(open(path))}


def main():
    if not os.path.exists(f"{NC}/{CLS}_list.txt"):          # extraction done on an earlier run
        clips = extract(analysis_views(), CLS, label=1)
        print(f"{len(clips)} A4C clips extracted", flush=True)
    new = [line.split()[:3] for line in open(f"{NC}/{CLS}_list.txt")]
    test = [line.split()[0] for line in open(f"{HERE}/retrain/test_list.txt")]
    eval_list = f"{NC}/same_route_eval_list.txt"
    with open(eval_list, "w") as f:
        f.writelines(open(f"{HERE}/retrain/test_list.txt"))
        f.writelines(" ".join(x) + "\n" for x in new)
    print(f"eval list: {len(test)} test + {len(new)} same-route MI clips", flush=True)

    os.makedirs(f"{EV}/final", exist_ok=True)               # main_tsn writes final/ and predictions to cwd
    for pref, (tr, va, ckpt, refs) in MODELS.items():
        for seed in SEEDS:
            out = f"{EV}/predictions_test_{pref}{seed}.csv"
            if not os.path.exists(out):
                subprocess.run([sys.executable, f"{HERE}/main_tsn.py", "mimic", "Flow", f"{HERE}/{tr}", f"{HERE}/{va}",
                                "--test-list", eval_list, "--arch", "resnet101", "--num_segments", "5",
                                "--resume", f"{HERE}/{ckpt.format(seed)}", "--evaluate",
                                "--snapshot_pref", f"{pref}{seed}"],
                               cwd=EV, check=True, stdout=open(f"{EV}/eval_{pref}{seed}.log", "w"),
                               stderr=subprocess.STDOUT)
            ref = {}
            for r in refs:
                ref.update(scores(f"{HERE}/{r.format(seed)}"))
            got = scores(out)
            diff = max(abs(got[k] - ref[k]) for k in test)
            n_new = sum(k.startswith(CLS) for k in got)
            print(f"{pref}{seed}: {n_new} same-route MI clips scored; test max |diff| {diff:.2e}", flush=True)
            assert diff < 1e-3, f"{pref}{seed}: test scores changed (max diff {diff})"


if __name__ == "__main__":
    main()
