"""Score the same-route healthy clips (paper2/same_route_healthy_plan.md).

Analysis set: every patient of negative_control/same_route_healthy_cohort.csv (49,
all taken) with an EchoPrime A4C clip of >= 3 frames; all their A4C clips. Frames
and flow through the unchanged pipeline (negative_control_score.extract, label 0)
into mimic_frames/ and mimic_flow/a4c_Normal_sameroute/.

Evaluation only, on negative_control/same_route_eval_list.txt (retrain test list +
same-route MI) plus the new clips, with the three retrained and the three original
checkpoints. The existing clips must reproduce
negative_control/same_route_eval/predictions_test_sr_*.csv (max |diff| < 1e-3).

Writes negative_control/same_route_healthy_eval/predictions_test_sh_{rt_main,seeded}{seed}.csv.
Run (mimic env): python same_route_healthy_score.py
"""
import csv
import os
import subprocess
import sys

from negative_control_score import HERE, NC, SEEDS, extract
from same_route_mi_score import MODELS, scores

CLS = "a4c_Normal_sameroute"
EV = f"{NC}/same_route_healthy_eval"
VIEWS = f"{NC}/same_route_healthy_views.csv"


def main():
    cohort = {r["study_id"] for r in csv.DictReader(open(f"{NC}/same_route_healthy_cohort.csv"))}
    seen = {r["study_id"] for r in csv.DictReader(open(VIEWS))}
    assert cohort <= seen, f"view check incomplete: {len(cohort - seen)} studies missing"
    if not os.path.exists(f"{NC}/{CLS}_list.txt"):          # extraction done on an earlier run
        clips = extract(VIEWS, CLS, label=0)
        print(f"{len(clips)} A4C clips from {len({r['subject_id'] for r in clips})} patients extracted", flush=True)
    new = [line.split()[:3] for line in open(f"{NC}/{CLS}_list.txt")]
    base = f"{NC}/same_route_eval_list.txt"
    old = [line.split()[0] for line in open(base)]
    eval_list = f"{NC}/same_route_healthy_eval_list.txt"
    with open(eval_list, "w") as f:
        f.writelines(open(base))
        f.writelines(" ".join(x) + "\n" for x in new)
    print(f"eval list: {len(old)} existing + {len(new)} same-route healthy clips", flush=True)

    os.makedirs(f"{EV}/final", exist_ok=True)               # main_tsn writes final/ and predictions to cwd
    for pref, (tr, va, ckpt, _) in MODELS.items():
        sh = pref.replace("sr_", "sh_")
        for seed in SEEDS:
            out = f"{EV}/predictions_test_{sh}{seed}.csv"
            if not os.path.exists(out):
                subprocess.run([sys.executable, f"{HERE}/main_tsn.py", "mimic", "Flow", f"{HERE}/{tr}", f"{HERE}/{va}",
                                "--test-list", eval_list, "--arch", "resnet101", "--num_segments", "5",
                                "--resume", f"{HERE}/{ckpt.format(seed)}", "--evaluate",
                                "--snapshot_pref", f"{sh}{seed}"],
                               cwd=EV, check=True, stdout=open(f"{EV}/eval_{sh}{seed}.log", "w"),
                               stderr=subprocess.STDOUT)
            ref = scores(f"{NC}/same_route_eval/predictions_test_{pref}{seed}.csv")
            got = scores(out)
            diff = max(abs(got[k] - ref[k]) for k in old)
            n_new = sum(k.startswith(CLS) for k in got)
            print(f"{sh}{seed}: {n_new} same-route healthy clips scored; existing max |diff| {diff:.2e}", flush=True)
            assert diff < 1e-3, f"{sh}{seed}: existing scores changed (max diff {diff})"


if __name__ == "__main__":
    main()
