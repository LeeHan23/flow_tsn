#!/usr/bin/env bash
# Auto-resume wrapper for one one-route training run (paper2/one_route_plan.md):
# the paper's Flow recipe unchanged, copied from retrain/autorun_retrain.sh.
# Outputs in one_route/main/. Usage: autorun.sh <seed>
set -u
SEED="${1:?usage: autorun.sh <seed>}"
R=/home/han/Desktop/projects/TL/mimic/one_route
PY=/home/han/miniforge3/envs/mimic/bin/python
TRAIN=$R/train_list.txt; VAL=$R/val_list.txt; VARIANT=main
mkdir -p "$R/$VARIANT"/{check_point,LOGS,final}
cd "$R/$VARIANT"

SNAP_PREF="or_seed${SEED}"
PREFIX="${SNAP_PREF}_flow"
MASTER_LOG="LOGS/${SNAP_PREF}_autorun.log"
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$MASTER_LOG"; }

( while sleep 600; do
    ls -1 check_point/${PREFIX}_epoch_*_checkpoint.pth.tar 2>/dev/null \
      | sed -E 's/.*epoch_([0-9]+)_.*/\1 &/' | sort -n | head -n -2 | cut -d' ' -f2- | xargs -r rm -f
  done ) &
PRUNER=$!
trap 'kill $PRUNER 2>/dev/null' EXIT

ATTEMPT=0
while true; do
  ATTEMPT=$((ATTEMPT + 1))
  LATEST=$(ls -1 check_point/${PREFIX}_epoch_*_checkpoint.pth.tar 2>/dev/null \
           | sed -E 's/.*epoch_([0-9]+)_.*/\1 &/' | sort -n | tail -1 | cut -d' ' -f2-)
  ATTEMPT_LOG="LOGS/${SNAP_PREF}_attempt${ATTEMPT}_$(date +%Y%m%d_%H%M%S).log"
  if [ -n "$LATEST" ]; then
    log "Attempt $ATTEMPT: resuming from $LATEST -> $ATTEMPT_LOG"; RESUME_ARGS="--resume $LATEST"
  else
    log "Attempt $ATTEMPT: starting fresh -> $ATTEMPT_LOG"; RESUME_ARGS=""
  fi
  $PY ../../main_tsn.py mimic Flow "$TRAIN" "$VAL" \
    --arch resnet101 --num_segments 5 --epochs 400 --batch-size 8 --lr 0.001 \
    --seed "$SEED" --snapshot_pref "$SNAP_PREF" --early-stop-patience 60 \
    $RESUME_ARGS > "$ATTEMPT_LOG" 2>&1
  CODE=$?
  if [ $CODE -eq 0 ]; then
    log "Attempt $ATTEMPT exited cleanly - training finished."; break
  fi
  log "Attempt $ATTEMPT died with exit code $CODE. Last log lines:"
  tail -15 "$ATTEMPT_LOG" | tee -a "$MASTER_LOG"
  if [ $ATTEMPT -ge 20 ]; then log "Giving up after $ATTEMPT attempts."; exit 1; fi
  sleep 15
done

log "Test eval ($VARIANT, seed $SEED)..."
$PY ../../main_tsn.py mimic Flow "$TRAIN" "$VAL" --test-list $R/test_list.txt \
  --arch resnet101 --num_segments 5 --snapshot_pref "$SNAP_PREF" \
  --resume "check_point/${PREFIX}_model_best.pth.tar" --evaluate >> "$MASTER_LOG" 2>&1
log "$VARIANT seed $SEED done (training + test eval)."
