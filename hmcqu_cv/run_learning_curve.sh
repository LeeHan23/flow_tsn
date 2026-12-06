#!/usr/bin/env bash
# E4 learning curve (documentation/TRANSFER_EXPERIMENTS_PLAN.md): MIMIC-init full fine-tune
# vs ImageNet-init scratch, on 10/25/50% of each fold's train list (100% = E1 runs).
# Waits for the E1+E2 campaign to finish so the two never share the GPU.
cd /home/han/Desktop/projects/TL/mimic/hmcqu_cv
until grep -q "ALL DONE" transfer_campaign.log; do sleep 60; done
run() {  # run <arm> <input> <seed>
  for try in 1 2 3; do
    echo "=== $1_$2_s$3 try=$try $(date '+%F %T')"
    SEED=$3 TAG=_s$3 ./run_cv.sh "$1" "$2" && return 0
  done
  echo "!!! $1_$2_s$3 failed 3x, moving on"
}
for s in 42 123 2026; do
  for f in 10 25 50; do
    run mimicft raw_frac$f $s
    run scratch raw_frac$f $s
  done
done
echo "=== ALL DONE $(date '+%F %T')"
