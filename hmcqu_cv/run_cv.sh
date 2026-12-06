#!/usr/bin/env bash
# Retrain the MIMIC Flow recipe on HMC-QU, 7-fold CV (~70/15/15 per fold).
# Usage: run_cv.sh <scratch|mimicft|scratch50|kinetics50> <raw|masked|raw_fracN>
#   scratch50/kinetics50 = ResNet-50, ImageNet vs Kinetics-400 flow init (E3)
# Env overrides: EPOCHS (200), PATIENCE (40), FOLDS ("0 1 2 3 4 5 6"), TAG (output-folder suffix),
#   SEED (42), EXTRA (extra flags for train + eval, e.g. "--freeze-backbone"; eval must
#   match so the checkpoint's optimizer param groups load)
# main_tsn.py writes check_point/, final/, predictions_*.csv relative to CWD,
# so each config runs in its own folder. Finished folds (predictions CSV
# present) are skipped, so re-running after a crash resumes.
set -eu
ARM="${1:?arm}"; INPUT="${2:?input}"
EPOCHS="${EPOCHS:-200}"; PATIENCE="${PATIENCE:-40}"; FOLDS="${FOLDS:-0 1 2 3 4 5 6}"
HERE=/home/han/Desktop/projects/TL/mimic
PY=/home/han/miniforge3/bin/python
L=$HERE/hmcqu_cv/lists/$INPUT
INIT=""; ARCH=resnet101
[ "$ARM" = mimicft ] && INIT="--init-weights $HERE/check_point/seeded42_flow_model_best.pth.tar"
[ "$ARM" = scratch50 ] && ARCH=resnet50
[ "$ARM" = kinetics50 ] && { ARCH=resnet50; INIT="--init-weights $HERE/pretrained/kinetics400_flow_r50_tsnhmcqu.pth"; }

DIR=$HERE/hmcqu_cv/${ARM}_${INPUT}${TAG:-}
mkdir -p "$DIR/LOGS"; cd "$DIR"
COMMON="mimic Flow --arch $ARCH --num_segments 5 --batch-size 8 --lr 0.001 --seed ${SEED:-42}"
for k in $FOLDS; do
  [ -f predictions_test_fold$k.csv ] && { echo "fold$k done, skip"; continue; }
  $PY $HERE/main_tsn.py $COMMON $L/fold${k}_train.txt $L/fold${k}_val.txt \
    --epochs $EPOCHS --early-stop-patience $PATIENCE --snapshot_pref fold$k $INIT ${EXTRA:-} \
    > LOGS/fold${k}_train.log 2>&1
  $PY $HERE/main_tsn.py $COMMON $L/fold${k}_train.txt $L/fold${k}_val.txt \
    --test-list $L/fold${k}_test.txt --resume check_point/fold${k}_flow_model_best.pth.tar \
    --evaluate --snapshot_pref fold$k ${EXTRA:-} > LOGS/fold${k}_eval.log 2>&1
  rm -f check_point/fold${k}_flow_epoch_*   # 0.5 GB each; keep only model_best
  echo "fold$k: $(grep -o 'TEST EVALUATION METRICS (AUC: [0-9.]*' LOGS/fold${k}_eval.log)"
done
