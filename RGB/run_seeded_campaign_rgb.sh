#!/usr/bin/env bash
# Same seeded N=3 methodology as run_seeded_campaign.sh (Flow), applied to
# RGB -- see documentation/REPORT.md. RGB collapsed to a constant predictor
# in three prior attempts (Run 1: flat LR, Run 2: differential LR, and an
# initial seeded attempt with the current pipeline), all pinned ~0.50 AUC.
# This rerun adds --freeze-backbone (see autorun_seeded.sh) as a diagnostic
# fix attempt, and writes everything under RGB/ instead of the shared
# top-level check_point/ and LOGS/.
set -u
cd /home/han/Desktop/projects/TL/mimic/RGB
mkdir -p LOGS
for SEED in 42 123 2026; do
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] === Starting seed $SEED (RGB, frozen backbone) ===" | tee -a LOGS/seeded_campaign_rgb.log
  ./autorun_seeded.sh "$SEED" RGB
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] === Finished seed $SEED (RGB, frozen backbone) ===" | tee -a LOGS/seeded_campaign_rgb.log
done
echo "[$(date '+%Y-%m-%d %H:%M:%S')] === All 3 RGB seeded runs complete ===" | tee -a LOGS/seeded_campaign_rgb.log
