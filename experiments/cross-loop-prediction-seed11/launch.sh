#!/usr/bin/env bash
# One command per physical lease. This study contains no optimizer or training action.
set -euo pipefail
cd "$(dirname "$0")/../.."
gpu=$1 model=$2 job=$3
shift 3
[[ $gpu =~ ^[0-3]$ && $model =~ ^(ouro|inkling)$ && $job =~ ^(history|probes|evaluate|generate|continuations|sensitivity|preflight|resolution|resolution_decode|routes|matched_routes)$ ]] || exit 2
base=/data0/ziyi/looplora
study="$base/cross-loop-prediction-seed11"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="" TMPDIR="$study/tmp"
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 MAX_JOBS=8
mkdir -p "$study/logs" "$TMPDIR" "$HOME/.cache/looplora/gpu-leases"
if [[ $model == inkling ]]; then
    env_dir="$base/envs/inkling-mini-vllm035"
    python="$env_dir/bin/python"
    export PATH="$env_dir/bin:$PATH" PYTHONPATH="$PWD" USE_HUB_KERNELS=NO
    export CUDA_HOME="$env_dir/lib/python3.11/site-packages/nvidia/cu13"
    export LOOPLORA_INKLING_SNAPSHOT="$base/models/inkling-2-mini-base"
    export FLASHINFER_WORKSPACE_BASE="$base/envs/inkling-flashinfer-cache"
    export VLLM_CACHE_ROOT="$base/envs/inkling-vllm-cache" TRITON_CACHE_DIR="$base/envs/inkling-triton-cache"
    export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
else
    env_dir=/root/miniconda3/envs/sea
    python="$env_dir/bin/python"
    export PATH="$env_dir/bin:$PATH" PYTHONPATH="$PWD:$HOME/.cache/looplora/vendor:$base/crg-deps"
    unset CUDA_HOME FLASHINFER_WORKSPACE_BASE VLLM_CACHE_ROOT TRITON_CACHE_DIR
fi
exec 9>>"$HOME/.cache/looplora/gpu-leases/$gpu.lock"
flock -n 9 || { echo "GPU $gpu already leased" >&2; exit 1; }
ordinal=$("$python" - "$gpu" <<'PY'
from importlib import import_module
import sys
index, idle = import_module("experiments.trace-spectral-vllm-seed11.runner").gpu_inventory()[int(sys.argv[1])]
if not idle:
    raise SystemExit("GPU is busy")
print(index)
PY
)
export CUDA_VISIBLE_DEVICES="$ordinal"
export LOOPLORA_PHYSICAL_GPU="$gpu"
echo "$(date -Iseconds) GPU $gpu $model $job $*"
if [[ $job == routes ]]; then job=route_jobs; fi
exec "$python" -m "experiments.cross-loop-prediction-seed11.$job" "$model" "$@"
