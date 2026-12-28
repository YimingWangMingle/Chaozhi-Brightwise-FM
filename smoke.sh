#!/usr/bin/env bash
# Temporary functional checks only. Never reads or modifies the live checkpoints.
set -euo pipefail
CODE="$(cd "$(dirname "$0")" && pwd)"
cd "${BW_ROOT:-$PWD}"
export PYTHONPATH="$CODE/vendor/simons/src:$CODE"
export HF_HOME="$PWD/cache/hf" HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1
export HF_DATASETS_DISABLE_PROGRESS_BARS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
PY="${BW_PYTHON:-python3}"
out="${BW_SMOKE_DIR:-scratch}"
mkdir -p "$out"
run_training() {
    "$PY" -B -c 'import runpy, torch
torch.cuda.set_per_process_memory_fraction(0.49)
runpy.run_module("simons.training", run_name="__main__")' "$@"
}
case "${1:-all}" in
    all|synthetic)
        run_training train --config "$CODE/configs/stage1.yaml" --max-steps 3 --output "$out/smoke-stage1"
        run_training train --config "$CODE/configs/stage2.yaml" --max-steps 3 --output "$out/smoke-stage2" \
            --warm-start "$out/smoke-stage1/checkpoint.pt"
        if [ "${1:-all}" = synthetic ]; then exit 0; fi ;;
    mixed) ;;
    *) echo "Usage: bash smoke.sh [all|synthetic|mixed]" >&2; exit 2 ;;
esac
"$PY" "$CODE/brightwise/prepare.py" --check
for stage in 3 4; do
    run_training train --config "$CODE/configs/stage$stage.yaml" --output "$out/smoke-stage$stage" \
        --warm-start "$out/smoke-stage$((stage-1))/checkpoint.pt" --max-steps 2 \
        --data data/univariate --covariate-data data/covariates
done
"$PY" -m simons.training soup --wise 0.5 --output "$out/smoke-avg/checkpoint.pt" \
    "$out/smoke-stage3/checkpoint.pt" "$out/smoke-stage4/checkpoint.pt"
"$PY" -m simons.training export --checkpoint "$out/smoke-avg/checkpoint.pt" --output "$out/smoke-model"
"$PY" "$CODE/brightwise/evaluate.py" --smoke --model "$out/smoke-model"
echo "SMOKE_COMPLETE"
