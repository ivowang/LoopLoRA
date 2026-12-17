#!/usr/bin/env bash
# Usage: launch.sh GPU preflight|run|check ouro|inkling [--bench trace|crg]
set -euo pipefail
cd "$(dirname "$0")/../.."
gpu=$1
shift
action=$1 model=$2
[[ $gpu =~ ^[0-3]$ && $action =~ ^(preflight|run|check)$ &&
   $model =~ ^(ouro|inkling)$ ]] || exit 2
base=/data0/ziyi/looplora
study="$base/refinement-drift-seed11"
out="$study/logs"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="" TMPDIR="$study/tmp"
mkdir -p "$out" "$TMPDIR" "$HOME/.cache/looplora/gpu-leases"
if [[ $model == inkling ]]; then
    env_dir="$base/envs/inkling-mini-vllm035"
    python="$env_dir/bin/python"
    export PATH="$env_dir/bin:$PATH" PYTHONPATH="$PWD" USE_HUB_KERNELS=NO
    export CUDA_HOME="$env_dir/lib/python3.11/site-packages/nvidia/cu13"
    export LOOPLORA_INKLING_SNAPSHOT="$base/models/inkling-2-mini-base"
    export FLASHINFER_WORKSPACE_BASE="$base/envs/inkling-flashinfer-cache"
    export VLLM_CACHE_ROOT="$base/envs/inkling-vllm-cache" TRITON_CACHE_DIR="$base/envs/inkling-triton-cache"
    export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 MAX_JOBS=8
else
    python=/root/miniconda3/envs/sea/bin/python
    export PYTHONPATH="$PWD:$HOME/.cache/looplora/vendor:$base/crg-deps"
    export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
fi
module=experiments.refinement-drift-seed11.worker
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
log="$out/$action-$model-gpu$gpu.log"
echo "$(date -Iseconds) GPU $gpu $* log $log" | tee -a "$log"
if [[ $action == check ]]; then
    shift
    module=experiments.refinement-drift-seed11.endpoint_check
fi
exec "$python" -m "$module" "$@" >>"$log" 2>&1
