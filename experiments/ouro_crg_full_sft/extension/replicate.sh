#!/usr/bin/env bash
# From the repository root, use an independent work directory for each benchmark.
set -euo pipefail
if [[ $# != 2 || ($1 != crg && $1 != trace) ]]; then
    echo "usage: bash experiments/ouro_crg_full_sft/extension/replicate.sh {crg|trace} WORK_DIR" >&2
    exit 2
fi
: "${LOOPLORA_OURO_SNAPSHOT:?Set the path to the pinned Ouro snapshot}"
study=experiments.ouro_crg_full_sft
ext=$study.extension
folder=experiments/ouro_crg_full_sft
mkdir -p "$2"
root=$(realpath "$2")
suite=$1
masters="$root/$suite-masters"
mkdir -p "$masters"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=""
export HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO TORCH_DISABLE_NATIVE_JIT=1
export PYTORCH_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1

study_gpu() {
    local gpu=$1
    shift
    CUDA_VISIBLE_DEVICES=$gpu HF_MODULES_CACHE="$root/cache/modules-$gpu" \
        TRITON_CACHE_DIR="$root/cache/triton-$gpu" python -u -m "$@"
}

wait_for_study_workers() {
    local pid failed=0
    for pid in "$@"; do
        wait "$pid" || failed=1
    done
    return "$failed"
}

if [[ $suite == crg ]]; then
    if [[ ! -e "$root/crg/manifest.json" ]]; then
        python -m "$study.inputs" "$root" --prepare
    fi
    python -m "$study.verify_pilot" --root "$root"
    if [[ ! -e "$root/pilot" ]]; then
        tar -xzf "$folder/preflight/pilot.tar.gz" -C "$root"
    fi
    if [[ ! -e "$root/selection.json" ]]; then
        cp "$folder/preflight/selection.json" "$root/"
    fi
    cmp "$folder/preflight/selection.json" "$root/selection.json"
    study_gpu 4 "$study.single" "$root" check
    study_gpu 5 "$study.single" "$root" gradient --resume-dir "$masters"
    study_gpu 6 "$study.single" "$root" parity
    pids=()
    for seed in 11 22 33; do
        gpu=$((3 + seed / 11))
        (
            study_gpu "$gpu" "$study.single" "$root" train --seed "$seed" --resume-dir "$masters"
            study_gpu "$gpu" "$study.single" "$root" eval --seed "$seed"
        ) &
        pids+=("$!")
    done
    wait_for_study_workers "${pids[@]}"
    study_gpu 7 "$ext.crg_probe" "$root" &
    probe=$!
    for seed in 11 22 33; do
        python -m "$study.single" "$root" weights --seed "$seed" --resume-dir "$masters"
    done
    wait "$probe"
    python -m "$ext.crg_records" publish --data "$root" --dest "$root/report"
    exit 0
fi

archive=()
if [[ -n ${TRACE_ARCHIVE:-} ]]; then
    archive=(--archive "$TRACE_ARCHIVE")
fi
if [[ ! -e "$root/trace/manifest.json" ]]; then
    python -m looplora.data prepare --suite trace --seed 11 --output-dir "$root/trace" "${archive[@]}"
fi
python -m "$ext.trace_data" "$root" --limit 5120
python -m "$ext.trace_layout" --data "$root"
if [[ ! -e "$root/selection.json" ]]; then
    pids=()
    for d in 4 3 2 1; do
        gpu=$((8 - d))
        (
            study_gpu "$gpu" "$ext.trace_check" "$root" "$d"
            if [[ $d == 4 ]]; then
                study_gpu "$gpu" "$ext.trace_peak" "$root" --scratch "$masters"
            fi
            study_gpu "$gpu" "$ext.trace_pilot" "$root" pilot --depth "$d"
        ) &
        pids+=("$!")
    done
    wait_for_study_workers "${pids[@]}"
    python -m "$ext.trace_pilot" "$root" select
fi
python -m "$ext.trace_pilot" "$root" verify --data "$root"
for seed in 11 22 33; do
    pids=()
    for d in 4 3 2 1; do
        gpu=$((8 - d))
        (
            study_gpu "$gpu" "$ext.trace_train" "$root" --seed "$seed" --depth "$d" --resume-dir "$masters"
            study_gpu "$gpu" "$ext.trace_eval" "$root" --seeds "$seed"
        ) &
        pids+=("$!")
    done
    wait_for_study_workers "${pids[@]}"
    python -m "$ext.trace_records" local --data "$root" --seeds "$seed"
done
