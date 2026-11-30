#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
GPU_IDS="${GPU_IDS:-0,1,2,3}"

bash scripts/run_benchmarks.sh
bash scripts/run_yaw.sh
python scripts/paper_benchmarks.py --include-yaw
