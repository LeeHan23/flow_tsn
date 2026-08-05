#!/usr/bin/env bash
# Auto-resume wrapper for the overfit_run experiment (--early-stop-patience 40,
# testing whether a shorter patience reaches the same AUC with less wall-clock
# time / crash exposure than Run 4's default 60). Restarts training from the
# latest checkpoint whenever the process dies (e.g. the recurring
# cudaErrorLaunchTimeout crash), until it exits cleanly (0 = finished 400
# epochs or early stopping fired).
set -u
cd /home/han/Desktop/projects/TL/mimic

MASTER_LOG="LOGS/train_overfit_run_autorun.log"
CKPT_DIR="check_point"
PREFIX="overfit_run_flow"
ATTEMPT=0

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$MASTER_LOG"; }

while true; do
  ATTEMPT=$((ATTEMPT + 1))
  LATEST=$(ls -1 "$CKPT_DIR"/${PREFIX}_epoch_*_checkpoint.pth.tar 2>/dev/null \
           | sed -E 's/.*epoch_([0-9]+)_.*/\1 &/' | sort -n | tail -1 | cut -d' ' -f2-)
  ATTEMPT_LOG="LOGS/train_overfit_run_auto_attempt${ATTEMPT}_$(date +%Y%m%d_%H%M%S).log"

  if [ -n "$LATEST" ]; then
    log "Attempt $ATTEMPT: resuming from $LATEST -> $ATTEMPT_LOG"
    RESUME_ARGS="--resume $LATEST"
  else
    log "Attempt $ATTEMPT: no checkpoint found, starting fresh -> $ATTEMPT_LOG"
    RESUME_ARGS=""
  fi

  mamba run -n mimic python3 main_tsn.py mimic Flow mimic_train_list.txt mimic_val_list.txt \
    --arch resnet101 --num_segments 5 --epochs 400 --batch-size 8 --lr 0.001 \
    --snapshot_pref overfit_run --early-stop-patience 40 $RESUME_ARGS \
    > "$ATTEMPT_LOG" 2>&1
  CODE=$?

  if [ $CODE -eq 0 ]; then
    log "Attempt $ATTEMPT exited cleanly (code 0) - training finished (400 epochs or early stopping). Stopping wrapper."
    break
  else
    log "Attempt $ATTEMPT died with exit code $CODE. Last log lines:"
    tail -15 "$ATTEMPT_LOG" | tee -a "$MASTER_LOG"
    log "Retrying in 15s..."
    sleep 15
  fi
done
