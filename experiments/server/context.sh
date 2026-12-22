#!/usr/bin/env bash
# Context sweep on a fresh Ubuntu server: swap, pinned environment, then context_sweep.py "$@".
#   bash experiments/server/context.sh --dict gemma2_clt --split dev --per-family 2
# Resumable per prompt. The first prompt checks Gates against Intervener and D10, and aborts on a gap.
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p logs
if ! swapon --show | grep -q /swapfile; then  # TransformerLens holds two copies while loading
  fallocate -l 32G /swapfile && chmod 600 /swapfile && mkswap /swapfile >/dev/null && swapon /swapfile
fi
if ! .venv/bin/python -c "import circuit_tracer" 2>/dev/null; then
  python3 -m venv .venv
  .venv/bin/pip install -q --upgrade pip
  .venv/bin/pip install -q torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
  .venv/bin/pip install -q "circuit-tracer==0.5.5" transformer-lens==3.9.0 transformers==5.27.1 \
    tokenizers==0.23.3 huggingface_hub==2.8.0 safetensors==0.8.0 numpy==2.5.5 scipy==1.18.1 \
    pandas==3.1.2 pyarrow==27.0.0
  .venv/bin/pip install -q -e .
fi
nproc; free -g | head -2
.venv/bin/python -u experiments/context_sweep.py "$@" 2>&1 | tee -a logs/context.log
