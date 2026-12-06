#!/usr/bin/env bash
# Retraining campaign (paper2/retraining_plan.md): main x 3 seeds, then the
# ablation with seed 42 only (decided 2026-11-04). Waits for Ollama to be
# stopped first -- it shares the 16 GB GPU and has OOM-killed training before.
set -u
cd /home/han/Desktop/projects/TL/mimic/retrain
L=campaign.log
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$L"; }
while systemctl is-active -q ollama; do sleep 30; done
for RUN in "main 42" "main 123" "main 2026" "ablation 42"; do
  log "=== start $RUN ==="
  ./autorun_retrain.sh $RUN
  log "=== end $RUN (exit $?) ==="
done
log "=== campaign complete ==="
