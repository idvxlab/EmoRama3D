#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
GPU_IDS="${GPU_IDS:-0,1,2,3}"

python -m emorama3d.prepare
python -m emorama3d.launch --suite smoke --gpus "$GPU_IDS"
for suite in main input zero_shot; do
  python -m emorama3d.launch --suite "$suite" --gpus "$GPU_IDS"
done
python scripts/paper_benchmarks.py
