#!/usr/bin/env bash
# One-off: fold6 eval log of mimicft_raw_frozen_s123 was clobbered (run_cv.sh edited mid-run,
# 2026-10-19). Re-run the deterministic eval when >= 3 GB GPU is free; keep the log only on success.
H=/home/han/Desktop/projects/TL/mimic; L=$H/hmcqu_cv/lists/raw
cd $H/hmcqu_cv/mimicft_raw_frozen_s123
for try in $(seq 1 200); do
  until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 3000 ]; do sleep 30; done
  /home/han/miniforge3/bin/python $H/main_tsn.py mimic Flow --arch resnet101 --num_segments 5 --batch-size 8 \
    --lr 0.001 --seed 123 $L/fold6_train.txt $L/fold6_val.txt --test-list $L/fold6_test.txt \
    --resume check_point/fold6_flow_model_best.pth.tar --evaluate --snapshot_pref fold6 --freeze-backbone \
    > LOGS/fold6_eval.tmp 2>&1 && grep -q "Using fixed threshold" LOGS/fold6_eval.tmp \
    && { mv LOGS/fold6_eval.tmp LOGS/fold6_eval.log; echo "fixed on try $try $(date '+%F %T')"; exit 0; }
  sleep 60
done
echo "gave up"
