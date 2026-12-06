#!/usr/bin/env bash
# Validation-set raw scores for the Platt refit (paper2/one_route_plan.md, analysis 5):
# main_tsn.py only dumps the --test-list split, so evaluate model_best with
# the val list as --test-list, then rename to predictions_val_*.csv.
set -eu
R=/home/han/Desktop/projects/TL/mimic/one_route
PY=/home/han/miniforge3/envs/mimic/bin/python
for SEED in 42 123 2026; do
  P=or_seed$SEED
  mkdir -p $R/main/val_dump/{final,check_point,LOGS} && cd $R/main/val_dump
  $PY ../../../main_tsn.py mimic Flow $R/train_list.txt $R/val_list.txt --test-list $R/val_list.txt \
    --arch resnet101 --num_segments 5 --snapshot_pref $P \
    --resume $R/main/check_point/${P}_flow_model_best.pth.tar --evaluate > eval_val_$P.log 2>&1
  mv predictions_test_$P.csv $R/main/predictions_val_$P.csv
done
echo done
