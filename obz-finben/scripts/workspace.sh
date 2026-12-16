# shellcheck shell=bash
# Sourced by every script: keeps ALL files this experiment creates under one directory.
#   $FTFB_WORKSPACE (default ~/ft_workspace)
#     code/      this repo folder (copied there)        outputs/   runs, baselines, results
#     venv/      Python environment                      logs/      run logs
#     hf_cache/  model weights + datasets                .cache/ .uv/  build/compile caches
# The Hugging Face login token is only READ from its usual place (~/.cache/huggingface/token).
FTFB_WORKSPACE="${FTFB_WORKSPACE:-$HOME/ft_workspace}"
export FTFB_WORKSPACE
export FTFB_OUTPUT_ROOT="${FTFB_OUTPUT_ROOT:-$FTFB_WORKSPACE/outputs}"
export VENV="${VENV:-$FTFB_WORKSPACE/venv}"
export HF_TOKEN_PATH="${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}"
export HF_HOME="${HF_HOME:-$FTFB_WORKSPACE/hf_cache}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$FTFB_WORKSPACE/.cache}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$FTFB_WORKSPACE/.cache/triton}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$FTFB_WORKSPACE/.uv/cache}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$FTFB_WORKSPACE/.uv/python}"
mkdir -p "$FTFB_OUTPUT_ROOT" "$FTFB_WORKSPACE/logs" "$HF_HOME" "$XDG_CACHE_HOME"
