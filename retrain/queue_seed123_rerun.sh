#!/usr/bin/env bash
# Re-run of main seed 123 after run 1 collapsed to a constant predictor
# (val AUC 0.5000 from epoch 25; moved to main/failed_seed123_run1/).
# Rule (decided 2026-11-05, before seed 2026's test results): a run whose val
# AUC stays at 0.5000 is failed; re-run once with the same seed, next seed (7)
# if it collapses again. Starts after run_campaign.sh ends.
cd /home/han/Desktop/projects/TL/mimic/retrain
while pgrep -f run_campaign.sh > /dev/null; do sleep 60; done
echo "[$(date '+%Y-%m-%d %H:%M:%S')] === start main 123 (rerun) ===" >> campaign.log
./autorun_retrain.sh main 123
echo "[$(date '+%Y-%m-%d %H:%M:%S')] === end main 123 (rerun, exit $?) ===" >> campaign.log
