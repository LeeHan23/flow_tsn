#!/usr/bin/env bash
# Auto-resume wrapper for the Flow-only robustness experiments (Phase 3 of
# the real-world-readiness plan): the cost-sensitive pos_weight sweep and the
# flow-appropriate augmentation ablation, run seeded like RGB/autorun_seeded.sh
# / autorun_flow_es.sh. Same crash-resume pattern.
#
# Deliberately isolated in FLOW_ROBUST/ (main_tsn.py writes check_point/,
# final/, predictions_*.csv, real_roc_curve*.png relative to the CURRENT
# WORKING DIRECTORY, so this script cd's here first) so every run in this
# sweep is directly comparable against, but never overwrites, the original
# headline Flow campaign at the project root (0.8684+/-0.0093, seeds
# 42/123/2026) or the single already-tried pos_weight=0.5 point.
#
# Cost-sensitive learning context: Methods §13 / REPORT.md already tried
# pos_weight=0.5 once against the sampler-only baseline and it did not win.
# This sweep tests it properly -- multiple points informed by the actual
# training-set ratio (1,739 MI : 303 Normal ~= 5.7:1, i.e. inverse-frequency
# pos_weight ~= 0.175), each seeded, before deciding to adopt or discard the
# idea. WeightedRandomSampler-based balancing stays on regardless (pos_weight
# is an additional lever on top of it, not a replacement -- see opts.py).
#
# Usage: autorun_flow_robust.sh <seed> [pos_weight, default 1.0 = no-op]
#                                       [augment: yes|no, default no]
set -u
cd /home/han/Desktop/projects/TL/mimic/FLOW_ROBUST

SEED="${1:?usage: autorun_flow_robust.sh <seed> [pos_weight] [augment: yes|no]}"
POS_WEIGHT="${2:-1.0}"
AUGMENT="${3:-no}"

AUGMENT_ARGS=""
AUG_TAG=""
if [ "$AUGMENT" = "yes" ]; then
  AUGMENT_ARGS="--flow-augment"
  AUG_TAG="_aug"
fi

# snapshot_pref must be unique per (seed, pos_weight, augment) combination --
# main_tsn.py's predictions/ROC dump filenames key off snapshot_pref alone.
SNAP_PREF="robust_seed${SEED}_pw${POS_WEIGHT}${AUG_TAG}"

MASTER_LOG="LOGS/train_${SNAP_PREF}_autorun.log"
CKPT_DIR="check_point"
PREFIX="${SNAP_PREF}_flow"
ATTEMPT=0

mkdir -p "$CKPT_DIR" LOGS final

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$MASTER_LOG"; }

while true; do
  ATTEMPT=$((ATTEMPT + 1))
  LATEST=$(ls -1 "$CKPT_DIR"/${PREFIX}_epoch_*_checkpoint.pth.tar 2>/dev/null \
           | sed -E 's/.*epoch_([0-9]+)_.*/\1 &/' | sort -n | tail -1 | cut -d' ' -f2-)
  ATTEMPT_LOG="LOGS/train_${SNAP_PREF}_auto_attempt${ATTEMPT}_$(date +%Y%m%d_%H%M%S).log"

  if [ -n "$LATEST" ]; then
    log "Attempt $ATTEMPT: resuming from $LATEST -> $ATTEMPT_LOG"
    RESUME_ARGS="--resume $LATEST"
  else
    log "Attempt $ATTEMPT: no checkpoint found, starting fresh -> $ATTEMPT_LOG"
    RESUME_ARGS=""
  fi

  mamba run -n mimic python3 ../main_tsn.py mimic Flow \
    ../mimic_train_list.txt ../mimic_val_list.txt \
    --arch resnet101 --num_segments 5 --epochs 400 --batch-size 8 --lr 0.001 \
    --pos-weight "$POS_WEIGHT" $AUGMENT_ARGS \
    --seed "$SEED" --snapshot_pref "$SNAP_PREF" --early-stop-patience 60 \
    $RESUME_ARGS \
    > "$ATTEMPT_LOG" 2>&1
  CODE=$?

  if [ $CODE -eq 0 ]; then
    log "Attempt $ATTEMPT exited cleanly (code 0) - training finished. Stopping wrapper."
    break
  else
    log "Attempt $ATTEMPT died with exit code $CODE. Last log lines:"
    tail -15 "$ATTEMPT_LOG" | tee -a "$MASTER_LOG"
    log "Retrying in 15s..."
    sleep 15
  fi
done

log "Running held-out test-set eval for $SNAP_PREF..."
mamba run -n mimic python3 ../main_tsn.py mimic Flow \
  ../mimic_train_list.txt ../mimic_val_list.txt \
  --test-list ../mimic_test_list.txt --arch resnet101 --num_segments 5 \
  --snapshot_pref "$SNAP_PREF" \
  --resume "$CKPT_DIR/${PREFIX}_model_best.pth.tar" --evaluate \
  >> "$MASTER_LOG" 2>&1
log "$SNAP_PREF fully done (training + test eval). Compare against the root-folder "
log "baseline with: mamba run -n mimic python3 ../analyze_predictions.py predictions_test_${SNAP_PREF}.csv"
