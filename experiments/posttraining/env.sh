# Source from the repository root in Bash. Direct all generated artifacts outside Git.
umask 077
export PS_ROOT="${PS_ROOT:-/data0/ziyi/looplora/posttrain-ouro-101}"
export PS_DATA="${PS_DATA:-$HOME/looplm-scaling/posttrain}"
export BASE_MODEL="${BASE_MODEL:-$HOME/looplm-scaling/source/ouro}"
py="${DATA_PYTHON:-$HOME/miniconda3/bin/python}"
vp="${TRAIN_PYTHON:-$HOME/miniconda3/envs/sea/bin/python}"
track="${TRACK_PYTHON:-$HOME/.cache/looplora/swanlab-venv/bin/python}"
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 VLLM_ENABLE_V1_MULTIPROCESSING=0
export VLLM_FLOAT32_MATMUL_PRECISION=highest
export HF_HOME="$PS_ROOT/hf" VLLM_CACHE_ROOT="$PS_ROOT/vllm-cache"
export TRITON_CACHE_DIR="$PS_ROOT/triton" TORCHINDUCTOR_CACHE_DIR="$PS_ROOT/torchinductor"
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_LOGGING_LEVEL=WARNING
export PYTHONPATH="$PWD:$PS_ROOT/metrics" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
mkdir -p "$PS_ROOT/log" "$PS_DATA/raw"
