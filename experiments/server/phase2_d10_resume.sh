#!/usr/bin/env bash
# Resume D10 on the CLT after a run stopped at its time budget, then analyse.
# Run from twinlens/ with the earlier raw_d10_clt/ in place (curves of finished prompts and
# *_grads.pt of all prompts), so the AtP phase is skipped and only missing prompts run.
# circuit-tracer is cloned beside twinlens/ at the commit the first run used.
set -uo pipefail
cd "$(dirname "$0")/../.."  # twinlens/
CT_COMMIT=8c35dc2d45  # SpiliosDimakopoulos/circuit-tracer gradient-flow-options (PR #123)
mkdir -p logs
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a logs/d10_resume.log; }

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
log "start d10_clt_main"
$PY experiments/circuits_sweep.py --tc clt --phase main --per-family 20 --max-minutes "${MAX_MINUTES:-840}" \
  >> logs/d10_clt_main.log 2>&1
log "end d10_clt_main rc=$?"
$PY experiments/analyze_d10.py 2>&1 | tee -a logs/d10_resume.log
rc=${PIPESTATUS[0]}
log "end analyze_d10 rc=$rc"
exit "$rc"
