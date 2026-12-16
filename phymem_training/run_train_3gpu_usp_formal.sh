#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
WAN_CODE_DIR=${WAN_CODE_DIR:-"$SCRIPT_DIR/third_party/Wan2.1"}
VENV_PATH=${VENV_PATH:-}
CUDA_MODULE=${CUDA_MODULE:-cuda/12.4.1}
MKL_MODULE=${MKL_MODULE:-intel-oneapi-mkl/2023.2.0}
PYTHON_MODULE=${PYTHON_MODULE:-}
OUTPUT_DIR=${OUTPUT_DIR:-"$SCRIPT_DIR/outputs/3gpu"}
BATCH_SIZE=${BATCH_SIZE:-4}
EPOCHS=${EPOCHS:-1}
SAVE_EVERY=${SAVE_EVERY:-20}

if command -v module >/dev/null 2>&1; then
  module purge >/dev/null 2>&1 || true
fi
if [[ -n "$PYTHON_MODULE" ]]; then
  module load "$PYTHON_MODULE"
fi
if command -v module >/dev/null 2>&1; then
  module load "$CUDA_MODULE"
  module load "$MKL_MODULE"
fi
if [[ -n "$VENV_PATH" ]]; then
  source "$VENV_PATH"
fi

if [[ -n "${INTEL_ONEAPI_MKL_HOME:-}" ]]; then
  export LD_LIBRARY_PATH="${INTEL_ONEAPI_MKL_HOME}/compiler/latest/linux/compiler/lib/intel64_lin:${LD_LIBRARY_PATH:-}"
fi

export PYTHONPATH="$WAN_CODE_DIR:$SCRIPT_DIR:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_NCCL_BLOCKING_WAIT=1
export OMP_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p "$OUTPUT_DIR"
cd "$SCRIPT_DIR"

torchrun --standalone --nproc_per_node=3 train_sa_adapter.py \
  --wan_dir "${WAN_CHECKPOINT_DIR:-}" \
  --use_usp \
  --ulysses_size 3 \
  --ring_size 1 \
  --max_frames 21 \
  --batch_size "$BATCH_SIZE" \
  --epochs "$EPOCHS" \
  --save_every "$SAVE_EVERY" \
  --output_dir "$OUTPUT_DIR/checkpoints" \
  --gradient_checkpointing \
  --no-offload_text_encoder \
  --no-offload_vae \
  "$@"
