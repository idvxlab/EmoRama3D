#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONUNBUFFERED=1
# Requires completed preflight, GPU smoke (see README).
python -m emorama3d.launch --config configs/base.yaml --suite main --gpus "${GPU_IDS:-0,1,2,3}"
