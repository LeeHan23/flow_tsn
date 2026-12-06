#!/usr/bin/env bash
# Rest of the campaign after the pause during main seed 2026 (2026-11-05):
# main 2026 and the ablation finished; paused during the seed 123 rerun (2026-11-06 12:31), so:
# the main seed 123 rerun resumes (failed-run rule,
# paper2/retraining_plan.md). Waits for Ollama to be stopped.
set -u
cd /home/han/Desktop/projects/TL/mimic/retrain
L=campaign.log
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$L"; }
while systemctl is-active -q ollama; do sleep 30; done
for RUN in "main 123"; do
  log "=== start $RUN ==="
  ./autorun_retrain.sh $RUN
  log "=== end $RUN (exit $?) ==="
done
log "=== campaign complete ==="
