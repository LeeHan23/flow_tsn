#!/usr/bin/env bash
# One-route campaign (paper2/one_route_plan.md): seeds 42, 123, 2026.
# Failed-run rule (plan): a run whose val AUROC is 0.5000 for >= 25 epochs in a row
# is moved to main/failed_seed<S>_run1/ and repeated once with the same seed; both reported.
# Resume after a pause: ./run_campaign.sh 2026 (autorun.sh resumes from the newest checkpoint).
# Waits for Ollama to be stopped first (shares the 16 GB GPU).
set -u
cd /home/han/Desktop/projects/TL/mimic/one_route
L=campaign.log
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$L"; }
collapsed() {   # longest run of val AUC 0.5000 across this seed's attempt logs >= 25
  cat main/LOGS/or_seed$1_attempt*.log | grep -o "VALIDATION EVALUATION METRICS (AUC: [0-9.]*)" \
    | awk '{if ($NF=="0.5000)") {n++; if (n>m) m=n} else n=0} END {exit !(m>=25)}'
}
while systemctl is-active -q ollama; do sleep 30; done
for S in ${@:-42 123 2026}; do   # args: seeds to (re)run, e.g. resume after a pause
  log "=== start seed $S ==="
  ./autorun.sh $S; log "=== end seed $S (exit $?) ==="
  if collapsed $S; then
    log "seed $S collapsed (val AUC 0.5000 >= 25 epochs); moving to main/failed_seed${S}_run1 and re-running once"
    mkdir -p main/failed_seed${S}_run1/{LOGS,check_point}
    mv main/LOGS/or_seed${S}_* main/failed_seed${S}_run1/LOGS/
    mv main/check_point/or_seed${S}_* main/failed_seed${S}_run1/check_point/
    mv main/*or_seed${S}* main/failed_seed${S}_run1/ 2>/dev/null
    log "=== start seed $S (rerun) ==="
    ./autorun.sh $S; log "=== end seed $S (rerun, exit $?) ==="
  fi
done
log "=== campaign complete ==="
