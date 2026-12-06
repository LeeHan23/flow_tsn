#!/usr/bin/env bash
# After run_transfer_campaign.sh exits: re-run any E1/E2 configs that failed (run_cv.sh
# skips finished folds), then E4 learning curve, then E3 Kinetics-flow ResNet-50 arms.
# See documentation/TRANSFER_EXPERIMENTS_PLAN.md. Each try first waits for >= 8.5 GB
# free GPU memory, so other GPU users (recipe_bot, ollama) pause it instead of OOM-failing it.
cd /home/han/Desktop/projects/TL/mimic/hmcqu_cv
while pgrep -f "bash ./run_transfer_campaign.sh" >/dev/null; do sleep 60; done
wait_gpu() {
  until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 8500 ]; do
    [ -z "${warned:-}" ] && { echo "... waiting for >= 8.5 GB free GPU memory $(date '+%F %T')"; warned=1; }
    sleep 60
  done; warned=
}
run() {  # run <arm> <input> <tag> <seed> [extra]
  for try in 1 2 3; do
    wait_gpu
    echo "=== $1_$2$3 seed=$4 try=$try $(date '+%F %T')"
    SEED=$4 TAG=$3 EXTRA="${5:-}" ./run_cv.sh "$1" "$2" && return 0
  done
  echo "!!! $1_$2$3 failed 3x, moving on"
}
# E1 + E2 fill-ins (finished configs are no-ops)
run mimicft raw _frozen_s42 42 --freeze-backbone
for s in 123 2026; do
  run mimicft raw _s$s $s
  run scratch raw _s$s $s
  run mimicft raw _frozen_s$s $s --freeze-backbone
done
# E4 learning curve
for s in 42 123 2026; do
  for f in 10 25 50; do
    run mimicft raw_frac$f _s$s $s
    run scratch raw_frac$f _s$s $s
  done
done
# E3 Kinetics-400 flow vs ImageNet init, ResNet-50
for s in 42 123 2026; do
  run kinetics50 raw _s$s $s
  run scratch50 raw _s$s $s
done
echo "=== ALL DONE $(date '+%F %T')"
