#!/usr/bin/env bash
# Run or resume D10 for one transcoder set, then analyse.
#   TC=clt|plt (default clt), MAX_MINUTES for the main phase (default 840).
# Both phases skip prompts whose output exists: put an earlier raw_d10_<tc>/ in place (curves of
# finished prompts, *_grads.pt of the others) to run only what is missing.
# circuit-tracer is cloned beside twinlens/ at the commit the first CLT run used.
set -uo pipefail
cd "$(dirname "$0")/../.."  # twinlens/
TC=${TC:-clt}
CT_COMMIT=8c35dc2d45  # SpiliosDimakopoulos/circuit-tracer gradient-flow-options (PR #123)
mkdir -p logs
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "logs/d10_$TC.log"; }

if [ ! -d ../circuit-tracer ]; then
  git clone -q https://github.com/SpiliosDimakopoulos/circuit-tracer.git ../circuit-tracer
  git -C ../circuit-tracer checkout -q "$CT_COMMIT"
fi
if ! swapon --show | grep -q /swapfile; then
  fallocate -l 16G /swapfile && chmod 600 /swapfile && mkswap /swapfile >/dev/null && swapon /swapfile
fi
if [ ! -x .venv/bin/python ]; then
  python3 -m venv .venv
  .venv/bin/pip install -q --upgrade pip
  .venv/bin/pip install -q torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
  .venv/bin/pip install -q -e ../circuit-tracer -e ".[dev]"
fi
PY=.venv/bin/python
log "setup done; $(nproc) cpus; $(free -g | awk '/Mem/{print $2}') GB; $(uname -m)"
for phase in atp main; do
  extra=()
  [ "$phase" = main ] && extra=(--max-minutes "${MAX_MINUTES:-840}")
  log "start d10_${TC}_$phase"
  $PY experiments/circuits_sweep.py --tc "$TC" --phase "$phase" --per-family 20 "${extra[@]}" \
    >> "logs/d10_${TC}_$phase.log" 2>&1
  log "end d10_${TC}_$phase rc=$?"
done
$PY experiments/analyze_d10.py 2>&1 | tee -a "logs/d10_$TC.log"
rc=${PIPESTATUS[0]}
log "end analyze_d10 rc=$rc"
exit "$rc"
