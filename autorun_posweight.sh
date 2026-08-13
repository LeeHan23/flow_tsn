#!/usr/bin/env bash
# Auto-resume wrapper for a single pos_weight experiment on Flow (REPORT.md
# "Next Training" queued item 2). Same crash-resume pattern as
# autorun_flow_es.sh / RGB/autorun_seeded.sh. pos_weight < 1 penalizes missed
# MI less, trading default-threshold sensitivity for specificity -- a lever
# on top of (not a replacement for) the WeightedRandomSampler's per-batch
# balancing and the validation-selected optimal-threshold trade-off.
#
# Usage: autorun_posweight.sh <pos_weight> [seed, default 42]
set -u
cd /home/han/Desktop/projects/TL/mimic

POS_WEIGHT="${1:?usage: autorun_posweight.sh <pos_weight> [seed]}"
SEED="${2:-42}"
SNAP_PREF="posw${POS_WEIGHT}_seed${SEED}"

MASTER_LOG="LOGS/train_${SNAP_PREF}_autorun.log"
CKPT_DIR="check_point"
PREFIX="${SNAP_PREF}_flow"
ATTEMPT=0

mkdir -p "$CKPT_DIR" LOGS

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

  mamba run -n mimic python3 -u main_tsn.py mimic Flow mimic_train_list.txt mimic_val_list.txt \
    --arch resnet101 --num_segments 5 --epochs 400 --batch-size 8 --lr 0.001 \
    --pos-weight "$POS_WEIGHT" --seed "$SEED" --snapshot_pref "$SNAP_PREF" \
    --early-stop-patience 60 $RESUME_ARGS \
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

log "Running held-out test-set eval for pos_weight=$POS_WEIGHT seed=$SEED..."
mamba run -n mimic python3 -u main_tsn.py mimic Flow mimic_train_list.txt mimic_val_list.txt \
  --test-list mimic_test_list.txt --arch resnet101 --num_segments 5 \
  --snapshot_pref "$SNAP_PREF" \
  --resume "$CKPT_DIR/${PREFIX}_model_best.pth.tar" --evaluate \
  >> "$MASTER_LOG" 2>&1
log "pos_weight=$POS_WEIGHT seed=$SEED fully done (training + test eval)."
