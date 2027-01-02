# Source in Bash at repository root. The pilot corpus and models are read only.
source experiments/posttraining/env.sh
export OS_ROOT="${OS_ROOT:-/data0/ziyi/looplora/order-scale-ouro}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
mkdir -p "$OS_ROOT"/{runs,logs,audits,cache}
order_scale_device() {
    [[ "$1" =~ ^[0123]$ ]] || return 2
    local cache="$OS_ROOT/cache/$1"
    if ! test -d "$cache"; then
        mkdir "$cache" || return 3
        cp -a "$PS_ROOT"/{vllm-cache,torchinductor,triton} "$cache/" || return 4
    fi
    export CUDA_VISIBLE_DEVICES="$1"
    export VLLM_CACHE_ROOT="$cache/vllm-cache" TRITON_CACHE_DIR="$cache/triton"
    export TORCHINDUCTOR_CACHE_DIR="$cache/torchinductor"
}
