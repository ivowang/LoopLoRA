#!/usr/bin/env bash
# One original protocol operation. See README for the required private directories.
set -euo pipefail
umask 077
usage() {
    echo "Usage: $0 {verify|audit-mixed} TAG | {preflight|inflora|plain|mixed|repeat} TAG GPU_0_TO_3" >&2
    echo "       $0 checkpoint TAG GPU_0_TO_3 {inflora|mixed|plain} {1000|256000}" >&2
    echo "       $0 {inputs|audit} TAG cpu {inflora|mixed|plain} {1000|256000}" >&2
    exit 64
}
op=${1:-}
tag=${2:-}
gpu=${3:-}
case "$tag" in
    ouro-crg|ouro-trace|inkling-crg|inkling-trace) ;;
    *) usage ;;
esac
case "$op" in
    verify|audit-mixed) [[ $# == 2 ]] || usage ;;
    inputs|audit|checkpoint)
        [[ $# == 5 && "$4" =~ ^(inflora|plain|mixed)$ && "$5" =~ ^(1000|256000)$ ]] || usage
        [[ "$4" != plain || "$tag" == ouro-crg ]] || usage
        if [[ "$op" == checkpoint ]]; then
            [[ "$gpu" =~ ^[0-3]$ ]] || usage
        else
            [[ "$gpu" == cpu ]] || usage
            gpu=""
        fi ;;
    preflight|inflora|plain|mixed|repeat)
        [[ $# == 3 && "$gpu" =~ ^[0-3]$ ]] || usage
        [[ "$op" != plain || "$tag" == ouro-crg ]] || usage ;;
    *) usage ;;
esac
here=$(cd "$(dirname "$0")" && pwd -P)
WORK=$(cd "${WORK:-$HOME/looplm-scaling}" && pwd -P)
export WORK
DATA=$WORK/source
py="$WORK/venv-${tag%-*}/bin/python"
study=experiments.inflora_scaling
ref=b861352f560c14cd3a9341646d3663e24578ef7e
unset PYTHONPATH REP_ROOT
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 HF_HOME="$WORK/huggingface"
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 TOKENIZERS_PARALLELISM=false
export REP_DATA="$DATA/audit/inputs" E1_INPUT_ROOT="$DATA/audit/inputs"
export LOOPLORA_OURO_SNAPSHOT="$DATA/ouro" INKLING_SNAPSHOT="$DATA/inkling"
export REP_CACHE="$DATA/cache/replication-20261217/inkling-cache"
export CUDA_VISIBLE_DEVICES="$gpu" CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTORCH_ALLOC_CONF=expandable_segments:True TRITON_CACHE_DIR="$WORK/triton"
export CC=${CC:-gcc} CXX=${CXX:-g++}

historical() {
    cd "$WORK/reference"
    export MOTIVATION_TREE="$WORK/LoopLoRA"
    export INF_ROOT="$DATA/series/inflora-20261222"
    export SCALE_RUN="$DATA/mixed/motivation-handoff-b861352/scale-run"
    export SCALE_STORE="$DATA/mixed/scaling-checkpoints-512k-20261216"
    if [[ $tag == ouro-* ]]; then
        export REP_ROOT="$DATA/mixed/replication-ouro-native-20261218"
    else
        export REP_ROOT="$DATA/mixed/replication-20261217"
    fi
}
if [[ "$op" == inputs || "$op" == audit ]]; then
    historical
    mode=inputs
    if [[ "$op" == audit ]]; then mode=verify; fi
    PYTHONPATH="$PWD" "$py" -Bu "$here/checkpoint.py" "$tag" "$4" "$5" "$mode"
    exit 0
fi
if [[ "$op" == verify ]]; then
    historical
    "$py" -Bu -m "$study.verify_suite" "$tag"
    PYTHONPATH="$PWD" "$py" -Bu "$WORK/LoopLoRA/experiments/inflora_scaling/handoff/verify_series.py" "$tag"
    "$py" -Bu -m "$study.baseline" "$tag"
    file=experiments/inflora_scaling/controls/$tag.csv
    git -C "$WORK/LoopLoRA" show "$ref:$file" | cmp - "$file"
    echo "Verified archive, physical state and mixed control: $tag"
    exit 0
fi

cd "$WORK/reproduction"
export INF_ROOT="$WORK/reproduction-runs"
if [[ "$op" == mixed || "$op" == audit-mixed ]]; then
    export REP_ROOT="$INF_ROOT/mixed/$tag/1000/original"
    export SCALE_RUN="$REP_ROOT/run" SCALE_STORE="$REP_ROOT/store"
    if [[ "$op" == audit-mixed ]]; then
        PYTHONPATH="$PWD" "$py" -Bu "$here/mixed.py" "$tag" check
        exit 0
    fi
fi
mkdir -p "$HOME/.cache/looplora/gpu-leases"
exec 9>>"$HOME/.cache/looplora/gpu-leases/$gpu.lock"
flock -n 9 || { echo "GPU $gpu is leased" >&2; exit 1; }
index=$(nvidia-smi --query-gpu=index,pci.bus_id --format=csv,noheader |
        LC_ALL=C sort -t, -k2,2 | cut -d, -f1 | sed -n "$((gpu+1))p")
[[ "$index" == "$gpu" ]] || { echo "GPU index differs from PCI order" >&2; exit 1; }
apps=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)
[[ -z "$apps" ]] || { echo "GPU $gpu is in use" >&2; exit 1; }
uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
"$py" -B - "$tag" "$uuid" <<'PY'
import sys
import torch
from experiments.inflora_scaling.engine import identity
from experiments.inflora_scaling.protocol import check, device
check(sys.version_info[:3] == (3, 11, 18), "Python version")
check(torch.cuda.device_count() == 1, "Expected one device")
p = torch.cuda.get_device_properties(0)
check(str(p.uuid).removeprefix("GPU-") == sys.argv[2].removeprefix("GPU-"), "Unexpected physical device")
identity(sys.argv[1])
print(sys.argv[1], device(), p.name, torch.__version__)
PY
if [[ "$op" == preflight ]]; then
    receipts="experiments/inflora_scaling/preflight/$tag"
    mkdir -p "$receipts"
    for method in inflora lora; do
        "$py" -Bu -m "$study.preflight" "$tag" --method "$method"
        pilot="$INF_ROOT/preflight/$tag/$method.json"
        cp -n "$pilot" "$receipts/"
        cmp "$pilot" "$receipts/$method.json"
    done
    exit 0
fi
for method in inflora lora; do
    cmp "$INF_ROOT/preflight/$tag/$method.json" "experiments/inflora_scaling/preflight/$tag/$method.json"
done
if [[ "$op" == checkpoint ]]; then
    historical
    PYTHONPATH="$PWD" "$py" -Bu "$here/checkpoint.py" "$tag" "$4" "$5" decode
    exit 0
fi
if [[ "$op" == repeat ]]; then
    src="$INF_ROOT/preflight/$tag/inflora.json"
    export INF_ROOT="$WORK/repeat-runs"
    mkdir -p "$INF_ROOT/preflight/$tag"
    cp -n "$src" "$INF_ROOT/preflight/$tag/"
    cmp "$src" "$INF_ROOT/preflight/$tag/inflora.json"
    "$py" -Bu -m "$study.series" "$tag" --budget 1000 --mode train
    exit 0
fi
if [[ "$op" == mixed ]]; then
    rep=experiments.peft_replication
    pilots="$REP_ROOT/preflight/$tag"
    case "$tag" in
        ouro-crg)
            PYTHONPATH="$PWD" "$py" -Bu "$here/mixed.py" "$tag" train-scale ;;
        ouro-trace)
            "$py" -Bu -m "$rep.ouro_native" prepare
            for method in mixed cl; do
                if [[ ! -f "$pilots/$method.json" ]]; then
                    "$py" -Bu -m "$rep.ouro_native" "pilot-$method"
                fi
            done
            "$py" -Bu -m "$rep.ouro_native" freeze
            "$py" -Bu -m "$rep.ouro_native" mixed --stop 64 ;;
        inkling-*)
            # Reuse only the audited shape and softcap checks from the original release.
            # Both optimizer pilots and all actual training below run on the receiving host.
            for name in "$tag/prefill.json" inkling/softcap.json; do
                src="$DATA/mixed/replication-20261217/diagnostics/$name"
                dst="$REP_ROOT/diagnostics/$name"
                mkdir -p "$(dirname "$dst")"
                cp -n "$src" "$dst"
                cmp "$src" "$dst"
            done
            if [[ ! -f "$pilots/mixed.json" ]]; then
                "$py" -Bu -m "$rep.inkling" "$tag" mixed --pilot
            fi
            if [[ ! -f "$pilots/cl.json" ]]; then
                "$py" -Bu -m "$rep.inkling" "$tag" cl512 --pilot
            fi
            "$py" -Bu -m "$rep.dependencies" "$tag"
            stop=60
            if [[ "$tag" == inkling-trace ]]; then stop=64; fi
            "$py" -Bu -m "$rep.inkling" "$tag" mixed --stop "$stop" ;;
    esac
    if [[ "$tag" == ouro-crg ]]; then
        for pass in primary replay; do
            PYTHONPATH="$PWD" "$py" -Bu "$here/mixed.py" "$tag" "$pass"
        done
    else
        if [[ "$tag" == ouro-trace ]]; then
            for pass in primary replay; do
                "$py" -Bu -m "$rep.native_decode" --budget 1000 --arm mixed --mode "$pass"
            done
        else
            "$py" -Bu -m "$rep.serial" "$tag" --budget 1000 --evaluate mixed
        fi
        PYTHONPATH="$PWD" "$py" -Bu "$here/mixed.py" "$tag" seal
    fi
    exit 0
fi
if [[ "$op" == inflora ]]; then
    "$py" -Bu -m "$study.series" "$tag" --budget 1000
    "$py" -Bu -m "$study.records" pack "$tag" --budget 1000
    "$py" -Bu -m "$study.diagonal.measure" "$tag" 1000
    "$py" -Bu -m "$study.diagonal.records" pack "$tag" 1000
else
    "$py" -Bu -m "$study.plain.series" 1000
    "$py" -Bu -m "$study.plain.records" pack 1000
fi
