# Source this file: `source strix_env.sh`
# FLEMMA runtime env on AMD Strix Halo (gfx1151, ROCm via TheRock wheels). Venv, caches and models live in this repo.

_FL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$_FL_ROOT/.venv/bin/activate"

# --- ROCm / PyTorch ---
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1   # flash/mem-efficient SDPA on gfx1151 (~11x faster than the math path)
export HSA_ENABLE_SDMA=0                           # avoid SDMA copy hangs on APUs
export PYTORCH_HIP_ALLOC_CONF="expandable_segments:True"
# FLEMMA's shapes are fixed: MIOpen benchmarks each conv once (first start ~1 min longer), cached in .cache/miopen.
# ~20% faster avatar frames than the FAST heuristics.
export MIOPEN_FIND_MODE=${MIOPEN_FIND_MODE:-NORMAL}
export MIOPEN_USER_DB_PATH="$_FL_ROOT/.cache/miopen"
export MIOPEN_CUSTOM_CACHE_DIR="$_FL_ROOT/.cache/miopen"
export TRITON_CACHE_DIR="$_FL_ROOT/.cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$_FL_ROOT/.cache/inductor"
export TORCHINDUCTOR_FX_GRAPH_CACHE=1
export TORCHINDUCTOR_AUTOGRAD_CACHE=1
# hipBLASLt TunableOp: per-shape GEMM winners cached in .cache/tunableop (run once with FLEMMA_TUNE=1 to tune)
export PYTORCH_TUNABLEOP_ENABLED=1
export PYTORCH_TUNABLEOP_TUNING=${FLEMMA_TUNE:-0}
export PYTORCH_TUNABLEOP_FILENAME="$_FL_ROOT/.cache/tunableop/tunableop_results%d.csv"
export HF_HOME="$_FL_ROOT/.cache/huggingface"
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0}

mkdir -p "$_FL_ROOT/.cache/tunableop" "$MIOPEN_USER_DB_PATH" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"
unset _FL_ROOT
