#!/usr/bin/env bash
# Auto-resume wrapper for one seeded repeat of a given modality's reference
# config (Tier 3 of the paper-readiness plan: N=3 seeded reruns -> mean+/-std
# test AUC instead of a single unseeded run). Same crash-resume pattern as
# autorun_flow_es.sh / autorun_overfit_run.sh.
#
# Moved into RGB/ (2026-07-25) so this campaign's checkpoints/logs/
# predictions land under RGB/ instead of the shared top-level check_point/ and
# LOGS/ -- main_tsn.py itself stays at the project root and writes its
# outputs (check_point/, final/, predictions_*.csv, real_roc_curve*.png)
# relative to the CURRENT WORKING DIRECTORY, so this script cd's into RGB/
# before invoking it.
#
# --freeze-backbone (2026-07-25, optional 3rd arg): a diagnostic fix attempt
# for RGB's collapse-to-constant-predictor (Runs 1-2, and the first seeded
# RGB attempt, all pinned ~0.50 AUC). Freezing the pretrained backbone and
# training only the head distinguishes two hypotheses: (a) fine-tuning at
# the differential backbone LR is destroying useful pretrained features
# (fixable), vs. (b) static RGB frames genuinely lack discriminative signal
# for this task (not fixable by any optimizer setting). Result: an initial
# AUC bump (0.58) decayed back to ~0.50-0.52 over 30 epochs rather than
# climbing -- inconclusive as a fix, so the default (this arg omitted) is
# now the standard non-frozen differential-LR recipe, run to completion, to
# get one complete, honest RGB checkpoint on record. See documentation/REPORT.md.
#
# Usage: autorun_seeded.sh <seed> [modality: Flow|RGB, default Flow] [freeze: yes|no, default no] [lr, default 0.001]
set -u
cd /home/han/Desktop/projects/TL/mimic/RGB

SEED="${1:?usage: autorun_seeded.sh <seed> [modality] [freeze] [lr]}"
MODALITY="${2:-Flow}"
FREEZE="${3:-no}"
LR="${4:-0.001}"
MOD_LC=$(echo "$MODALITY" | tr '[:upper:]' '[:lower:]')

# RGB overfits on val loss well before val AUC stalls (see CLAUDE.md /
# REPORT.md), so it now selects/early-stops on val loss with a shorter
# patience; Flow keeps the original AUC-based patience of 60.
if [ "$MOD_LC" = "rgb" ]; then
  PATIENCE=20
else
  PATIENCE=60
fi

FREEZE_ARGS=""
if [ "$FREEZE" = "yes" ]; then
  FREEZE_ARGS="--freeze-backbone"
fi

# snapshot_pref must be unique per (seed, modality) pair -- main_tsn.py's
# predictions/ROC dump filenames key off snapshot_pref alone, not modality,
# so reusing the Flow campaign's bare "seeded<N>" for a same-numbered RGB run
# would silently overwrite that run's predictions_test_seeded<N>.csv /
# real_roc_curve_test_seeded<N>.png. Flow keeps the original bare prefix
# (already-finished runs, nothing to break); anything else gets a suffix.
if [ "$MOD_LC" = "flow" ]; then
  SNAP_PREF="seeded${SEED}"
else
  SNAP_PREF="seeded${SEED}${MOD_LC}"
fi
# a non-default LR also needs its own prefix, otherwise this would resume
# from (and overwrite the predictions of) the already-finished lr=0.001 run
if [ "$LR" != "0.001" ]; then
  SNAP_PREF="${SNAP_PREF}_lr${LR}"
fi

MASTER_LOG="LOGS/train_seeded${SEED}_${MOD_LC}_autorun.log"
CKPT_DIR="check_point"
PREFIX="${SNAP_PREF}_${MOD_LC}"
ATTEMPT=0

mkdir -p "$CKPT_DIR" LOGS

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$MASTER_LOG"; }

while true; do
  ATTEMPT=$((ATTEMPT + 1))
  LATEST=$(ls -1 "$CKPT_DIR"/${PREFIX}_epoch_*_checkpoint.pth.tar 2>/dev/null \
           | sed -E 's/.*epoch_([0-9]+)_.*/\1 &/' | sort -n | tail -1 | cut -d' ' -f2-)
  ATTEMPT_LOG="LOGS/train_seeded${SEED}_${MOD_LC}_auto_attempt${ATTEMPT}_$(date +%Y%m%d_%H%M%S).log"

  if [ -n "$LATEST" ]; then
    log "Attempt $ATTEMPT: resuming from $LATEST -> $ATTEMPT_LOG"
    RESUME_ARGS="--resume $LATEST"
  else
    log "Attempt $ATTEMPT: no checkpoint found, starting fresh -> $ATTEMPT_LOG"
    RESUME_ARGS=""
  fi

  mamba run -n mimic python3 ../main_tsn.py mimic "$MODALITY" \
    ../mimic_train_list.txt ../mimic_val_list.txt \
    --arch resnet101 --num_segments 5 --epochs 400 --batch-size 8 --lr "$LR" \
    --seed "$SEED" --snapshot_pref "$SNAP_PREF" --early-stop-patience "$PATIENCE" \
    $FREEZE_ARGS $RESUME_ARGS \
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

log "Running held-out test-set eval for seed $SEED ($MODALITY)..."
mamba run -n mimic python3 ../main_tsn.py mimic "$MODALITY" \
  ../mimic_train_list.txt ../mimic_val_list.txt \
  --test-list ../mimic_test_list.txt --arch resnet101 --num_segments 5 \
  --snapshot_pref "$SNAP_PREF" \
  --resume "$CKPT_DIR/${PREFIX}_model_best.pth.tar" --evaluate \
  >> "$MASTER_LOG" 2>&1
log "Seed $SEED ($MODALITY) fully done (training + test eval)."
