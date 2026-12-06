#!/usr/bin/env bash
# Auto-resume wrapper for one retraining run (paper2/retraining_plan.md):
# the published Flow recipe (autorun_seeded.sh / RGB/autorun_seeded.sh) on the
# retrain/ lists. Outputs land in retrain/<variant>/ (main_tsn.py writes
# relative to cwd).
#   main      MI vs (healthy + cardiac non-MI)  train_list / val_list
#   ablation  MI vs healthy, EchoPrime-A4C      ablation_train_list / ablation_val_list
# Both are tested on retrain/test_list.txt.
#
# main_tsn.py keeps every epoch's checkpoint (~0.5 GB each); a background loop
# keeps only the two newest (resume needs the newest; model_best is a copy).
#
# Usage: autorun_retrain.sh <main|ablation> <seed>
set -u
VARIANT="${1:?usage: autorun_retrain.sh <main|ablation> <seed>}"
SEED="${2:?usage: autorun_retrain.sh <main|ablation> <seed>}"
R=/home/han/Desktop/projects/TL/mimic/retrain
PY=/home/han/miniforge3/envs/mimic/bin/python
case "$VARIANT" in
  main)     TRAIN=$R/train_list.txt;          VAL=$R/val_list.txt ;;
  ablation) TRAIN=$R/ablation_train_list.txt; VAL=$R/ablation_val_list.txt ;;
  *) echo "variant must be main or ablation"; exit 1 ;;
esac
mkdir -p "$R/$VARIANT"/{check_point,LOGS,final}
cd "$R/$VARIANT"

SNAP_PREF="rt_${VARIANT}_seed${SEED}"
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
