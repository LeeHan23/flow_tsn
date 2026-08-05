#!/usr/bin/env bash
set -u
cd /home/han/Desktop/projects/TL/mimic
for SEED in 42 123 2026; do
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] === Starting seed $SEED ===" | tee -a LOGS/seeded_campaign.log
  ./autorun_seeded.sh "$SEED"
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] === Finished seed $SEED ===" | tee -a LOGS/seeded_campaign.log
done
echo "[$(date '+%Y-%m-%d %H:%M:%S')] === All 3 seeded runs complete ===" | tee -a LOGS/seeded_campaign.log
