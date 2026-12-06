#!/usr/bin/env bash
# Auto-resume wrapper for two_stream_fusion.py, same pattern as
# RGB/autorun_seeded.sh / autorun_flow_es.sh: retries on crash, resumes from
# the latest checkpoint, then runs a final held-out --test-list evaluation
# once training finishes cleanly. two_stream_fusion.py writes its outputs
# (check_point/, predictions_*.csv, real_roc_curve*.png) relative to the
# CURRENT WORKING DIRECTORY, so this script cd's into FUSION/ first, keeping
# fusion campaign files separate from RGB/ and the top-level Flow files.
#
# Usage: autorun_fusion.sh [seed, default 42] [snapshot_pref, default fusion_seed<seed>]
set -u
cd /home/han/Desktop/projects/TL/mimic/FUSION

SEED="${1:-42}"
SNAP_PREF="${2:-fusion_seed${SEED}}"

MASTER_LOG="LOGS/train_${SNAP_PREF}_autorun.log"
CKPT_DIR="check_point"
PREFIX="${SNAP_PREF}_fusion"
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

  mamba run -n mimic python3 ../two_stream_fusion.py \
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
mamba run -n mimic python3 ../two_stream_fusion.py \
  --test-list ../mimic_test_list.txt --snapshot_pref "$SNAP_PREF" \
  --resume "$CKPT_DIR/${PREFIX}_model_best.pth.tar" --evaluate \
  >> "$MASTER_LOG" 2>&1
log "$SNAP_PREF fully done (training + test eval)."
