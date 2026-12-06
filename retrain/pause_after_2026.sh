#!/usr/bin/env bash
# One-off (user, 2026-11-05): pause the campaign once main seed 2026 has
# finished training and its test eval, before the ablation gets going.
# Stops the seed 123 rerun queue too; resume later with run_rest.sh.
cd /home/han/Desktop/projects/TL/mimic/retrain
until grep -q "end main 2026" campaign.log; do sleep 10; done
kill 681283                                   # queue_seed123_rerun.sh
kill -TERM -- -382176                         # run_campaign.sh process group
echo "[$(date '+%Y-%m-%d %H:%M:%S')] === paused after main 2026 (user request) ===" >> campaign.log
