#!/usr/bin/env bash
# D9 (DECISIONS.md): the external-prompt sweep and attribution patching on its edits, for one model.
#   MODEL=gpt2|gemma2|gemma2_clt (required), MAX_MINUTES for the sweep (default 1200).
# Run from twinlens/. Resumable: the sweep skips prompts whose raw output exists, so a rerun with an
# earlier raw_*_ext/ in place does only what is missing. AtP runs only once the sweep is complete.
# The prompt sets are the committed experiments/prompts_external_*.json (not rebuilt here).
# Analysis (analyze_external.py) runs on the PC after the pull, so summary.json is never touched here.
# One server per model: burst reuses a project's server, so launch each with its own BURST_PROJECT.
set -uo pipefail
cd "$(dirname "$0")/../.."  # twinlens/
MODEL=${MODEL:?MODEL=gpt2|gemma2|gemma2_clt}
mkdir -p logs
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "logs/d9_$MODEL.log"; }
step() {  # step NAME CMD...: run, record exit code, seconds and peak RSS
  local name=$1; shift
  log "start $name"
  local t0=$SECONDS
  /usr/bin/time -v "$@" >> "logs/$name.log" 2>&1
  local rc=$?
  local rss
  rss=$(grep "Maximum resident" "logs/$name.log" | tail -1 | awk '{print $6}')
  log "end $name rc=$rc seconds=$((SECONDS - t0)) peak_rss_kb=${rss:-?}"
  return "$rc"
}

case $MODEL in
  gpt2) args=(--model gpt2); atp=(--model gpt2); out=fidelity_ext.parquet ;;
  gemma2) args=(--model gemma2 --n-top 3 --n-random 3); atp=(--model gemma2)
    out=fidelity_gemma2_ext.parquet ;;
  gemma2_clt) args=(--model gemma2 --transcoders clt426k --n-top 3 --n-random 3)
    atp=(--model gemma2 --transcoders clt426k); out=fidelity_gemma2_clt_ext.parquet ;;
  *) echo "unknown MODEL $MODEL" >&2; exit 2 ;;
esac

if ! swapon --show | grep -q /swapfile; then  # TransformerLens holds two copies while loading
  fallocate -l 16G /swapfile && chmod 600 /swapfile && mkswap /swapfile >/dev/null && swapon /swapfile
fi
command -v /usr/bin/time >/dev/null || (apt-get -qq update && apt-get -qq install -y time >/dev/null)
if [ ! -f .venv/.complete ]; then  # a marker, not .venv/bin/python: a half-built venv is rebuilt
  python3 -m venv --clear .venv
  .venv/bin/pip install -q --upgrade pip &&
    .venv/bin/pip install -q torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu &&
    .venv/bin/pip install -q -e ".[dev]" && touch .venv/.complete || { log "venv setup failed"; exit 1; }
fi
PY=.venv/bin/python
log "setup done; MODEL=$MODEL; $(nproc) cpus; $(free -g | awk '/Mem/{print $2}') GB; $(uname -m)"
[ "$MODEL" = gemma2_clt ] && { step clt_prepare $PY experiments/gemma_clt_prepare.py || exit 1; }

step "ext_$MODEL" $PY experiments/fidelity_sweep.py "${args[@]}" --prompts external \
  --max-minutes "${MAX_MINUTES:-1200}"
if [ ! -f "experiments/results/$out" ]; then
  log "sweep incomplete (no $out): rerun to resume"
  exit 3
fi
step "ext_atp_$MODEL" $PY experiments/atp_baseline.py "${atp[@]}" --prompts external
rc=$?
log "all done rc=$rc"
exit "$rc"
