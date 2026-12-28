#!/usr/bin/env bash
# One GPU. BW_ROOT contains data, runs and logs, separate from this repository.
set -euo pipefail
CODE="$(cd "$(dirname "$0")" && pwd)"
ROOT="${BW_ROOT:-$PWD}"
mkdir -p "$ROOT"
cd "$ROOT"
export PYTHONPATH="$CODE/vendor/simons/src:$CODE"
export HF_HOME="$PWD/cache/hf" HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1
export HF_DATASETS_DISABLE_PROGRESS_BARS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
PY="${BW_PYTHON:-python3}"
mkdir -p runs logs artifacts
exec 9>runs/brightwise.lock
flock -n 9 || { echo "Training is already running"; exit 73; }
echo $$ >runs/controller.pid
trap 'echo "Stopped at $(date -u) with exit code $?"' EXIT
"$PY" -B "$CODE/brightwise/pipeline.py"
