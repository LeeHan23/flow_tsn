#!/usr/bin/env bash
# E1 (extra seeds) + E2 (frozen-backbone head-only fine-tuning) on HMC-QU raw,
# see documentation/TRANSFER_EXPERIMENTS_PLAN.md. Ordered so each seed's results
# land together. Each config retries up to 3x: run_cv.sh skips finished folds,
# so a crash (e.g. ollama OOM) only redoes the fold that died.
cd /home/han/Desktop/projects/TL/mimic/hmcqu_cv
run() {  # run <arm> <tag> <seed> [extra]
  for try in 1 2 3; do
    echo "=== $1$2 seed=$3 try=$try $(date '+%F %T')"
    SEED=$3 TAG=$2 EXTRA="${4:-}" ./run_cv.sh "$1" raw && return 0
  done
  echo "!!! $1$2 failed 3x, moving on"
}
run mimicft _frozen_s42 42 --freeze-backbone
for s in 123 2026; do
  run mimicft _s$s $s
  run scratch _s$s $s
  run mimicft _frozen_s$s $s --freeze-backbone
done
echo "=== ALL DONE $(date '+%F %T')"
