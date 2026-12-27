#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
gpu="${1:?select cpu or physical card 0 to 3}"
module="${2:?specify a loop Adam module}"
shift 2
case "$gpu" in
  0) cpulist=7-11,83-87 ;;
  1) cpulist=42-46,118-122 ;;
  2) cpulist=26-30,102-106 ;;
  3) cpulist=31-36,107-112 ;;
  cpu)
    case "$module" in
      tracking|score_tracking|report|audit|errors|motion|jug_prefix|snapshots|spectra|transfer_report|transfer_eval|cumulative|adjacent) ;;
      *) exit 1 ;;
    esac
    ;;
  *) exit 1 ;;
esac
base=${LOOPLORA_DATA:-/data0/ziyi/looplora}
export LOOP_ADAM_ROOT=${LOOP_ADAM_ROOT:-$base/loop-adam-ouro-crg-101}
export LOOP_CORRECTION_ROOT=${LOOP_CORRECTION_ROOT:-$base/loop-correction-seed101}
src=${LOOP_ADAM_SOURCE:-$LOOP_CORRECTION_ROOT/source}
prev=$base/long-training-retention-seed101
export REP_DATA=${REP_DATA:-$prev/inputs} E1_INPUT_ROOT=${E1_INPUT_ROOT:-$prev/inputs}
export REP_CACHE=${REP_CACHE:-$base/trace-native-ce-seed11/performance/inkling-single}
export LOOPLORA_OURO_SNAPSHOT=${LOOPLORA_OURO_SNAPSHOT:-$HOME/.cache/looplora/hf/hub/models--ByteDance--Ouro-1.4B/snapshots/574fa66cb8bf5abdc979642d01cf2b79b16bfab1}
export CUDA_VISIBLE_DEVICES="$gpu" CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTORCH_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:$src:$HOME/.cache/looplora/vendor:$base/crg-deps"
if [[ "$module" == tracking || "$module" == score_tracking ]]; then
  py=${LOOP_ADAM_SWAN_PY:-$HOME/.cache/looplora/swanlab-venv/bin/python}
elif [[ "$module" == evaluate || ( ("$module" == transfer_eval || "$module" == jug_prefix) && "$gpu" != cpu) ]]; then
  py=${LOOP_ADAM_DECODE_PY:-$HOME/miniconda3/envs/sea/bin/python}
  export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_FLOAT32_MATMUL_PRECISION=highest VLLM_BATCH_INVARIANT=0
  export TRITON_CACHE_DIR=$base/envs/inkling-triton-cache VLLM_CACHE_ROOT=$base/envs/inkling-vllm-cache
  export FLASHINFER_WORKSPACE_BASE=$base/envs/inkling-flashinfer-cache HUMMING_CACHE_DIR=$base/envs/inkling-humming-cache
else
  py=${LOOP_ADAM_TRAIN_PY:-$base/envs/inkling-mini-vllm035/bin/python}
  export PYTHONPATH="$base/lgr-ouro-crg-101/deps:$LOOP_CORRECTION_ROOT/ourodep:$prev/env:$PYTHONPATH"
fi
if [[ "$gpu" == cpu ]]; then
  export CUDA_VISIBLE_DEVICES=""
  exec "$py" -u -m "experiments.loop_adam.$module" "$@"
fi
mkdir -p "$HOME/.cache/looplora/gpu-leases"
exec 9>"$HOME/.cache/looplora/gpu-leases/$gpu.lock"
flock -n 9 || { echo "GPU $gpu leased" >&2; exit 1; }
if [[ "$module" == train ]]; then
  decision=$("$py" -m experiments.loop_adam.guard "$@")
  if [[ "$decision" == done ]]; then echo "Pause target already reached"; exit 0; fi
fi
exec taskset -c "$cpulist" "$py" -u -m "experiments.loop_adam.$module" "$@"
