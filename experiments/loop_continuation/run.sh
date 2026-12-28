#!/usr/bin/env bash
# Use the locked vLLM and native environments from loop_adam, never write to its run directory.
set -euo pipefail
cd "$(dirname "$0")/../.."
gpu="${1:?cpu or GPU 0-3}"
module="${2:?module}"
shift 2
base=${LOOPLORA_DATA:-/data0/ziyi/looplora}
export LOOP_ADAM_ROOT=${LOOP_ADAM_ROOT:-$base/loop-adam-ouro-crg-101}
export LOOP_CORRECTION_ROOT=${LOOP_CORRECTION_ROOT:-$base/loop-correction-seed101}
export CONTINUATION_ROOT=${CONTINUATION_ROOT:-$base/continuation-ouro-crg-101}
prev=$base/long-training-retention-seed101
export REP_DATA=${REP_DATA:-$prev/inputs} E1_INPUT_ROOT=${E1_INPUT_ROOT:-$prev/inputs}
export REP_CACHE=${REP_CACHE:-$base/trace-native-ce-seed11/performance/inkling-single}
export LOOPLORA_OURO_SNAPSHOT=${LOOPLORA_OURO_SNAPSHOT:-$HOME/.cache/looplora/hf/hub/models--ByteDance--Ouro-1.4B/snapshots/574fa66cb8bf5abdc979642d01cf2b79b16bfab1}
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTORCH_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:${LOOP_ADAM_SOURCE:-$LOOP_CORRECTION_ROOT/source}:$HOME/.cache/looplora/vendor:$base/crg-deps"
py=${LOOP_ADAM_DECODE_PY:-$HOME/miniconda3/envs/sea/bin/python}
case "$module" in
  generate)
    export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_FLOAT32_MATMUL_PRECISION=highest VLLM_BATCH_INVARIANT=0
    export TRITON_CACHE_DIR=$base/envs/inkling-triton-cache VLLM_CACHE_ROOT=$base/envs/inkling-vllm-cache
    export FLASHINFER_WORKSPACE_BASE=$base/envs/inkling-flashinfer-cache HUMMING_CACHE_DIR=$base/envs/inkling-humming-cache ;;
  probe|calibrate|local|audit|exchange|precision|addition)
    py=${LOOP_ADAM_TRAIN_PY:-$base/envs/inkling-mini-vllm035/bin/python}
    export PYTHONPATH="$base/lgr-ouro-crg-101/deps:$LOOP_CORRECTION_ROOT/ourodep:$prev/env:$PYTHONPATH" ;;
  tracking) py=${LOOP_ADAM_SWAN_PY:-$HOME/.cache/looplora/swanlab-venv/bin/python} ;;
  measure|estimate|report|verify|factorial|numerics|selection|third|additive_report) export PYTHONPATH="$PWD" ;;
  figures)
    export PYTHONPATH="$PWD"
    py=${LOOPLORA_FIGURE_PY:-$py} ;;
  *) ;;
esac
case "$gpu" in
  0) cpulist=7-11,83-87 ;;
  1) cpulist=42-46,118-122 ;;
  2) cpulist=26-30,102-106 ;;
  3) cpulist=31-36,107-112 ;;
  cpu)
    export CUDA_VISIBLE_DEVICES=""
    exec "$py" -u -m "experiments.loop_continuation.$module" "$@" ;;
  *) echo "Expected cpu or GPU 0-3" >&2; exit 1 ;;
esac
export CUDA_VISIBLE_DEVICES="$gpu"
mkdir -p "$HOME/.cache/looplora/gpu-leases"
exec 9>"$HOME/.cache/looplora/gpu-leases/$gpu.lock"
flock -n 9 || { echo "GPU $gpu leased" >&2; exit 1; }
exec taskset -c "$cpulist" "$py" -u -m "experiments.loop_continuation.$module" "$@"
