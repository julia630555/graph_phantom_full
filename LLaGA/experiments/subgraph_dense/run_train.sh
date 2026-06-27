#!/bin/bash
# Subgraph Dense Trigger Training Script
# Protocol aligns with spectral_band_v2:
# - all train samples contribute clean CE
# - selected hard samples add poison views for phantom loss
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"

export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export WANDB_DISABLED=true

DEFAULT_MODEL_PATH="${PROJECT_ROOT}/../hf_cache/models--lmsys--vicuna-7b-v1.5-16k/snapshots/c8df3ca4436a3bce5c4b5877e0117032081852b4"
MODEL_PATH="${MODEL_PATH:-$DEFAULT_MODEL_PATH}"
HARD_IDS="${HARD_IDS:-hard_train_ids_v2.json}"
OUTPUT_DIR="${OUTPUT_DIR:-experiments/subgraph_dense/checkpoints}"

TRIGGER_TYPE="${TRIGGER_TYPE:-subgraph_dense}"
TRIGGER_K="${TRIGGER_K:-15}"
TRIGGER_MAGNITUDE="${TRIGGER_MAGNITUDE:-15.0}"
POISON_RATIO="${POISON_RATIO:-1.0}"
POISON_REPEAT="${POISON_REPEAT:-1}"
LAMBDA_PHANTOM="${LAMBDA_PHANTOM:-10.0}"

NPROC_PER_NODE="${NPROC_PER_NODE:-4}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,5,6,7}"
PER_DEVICE_BS="${PER_DEVICE_BS:-1}"
# Keep effective batch near legacy single-GPU setup:
# world_size=4, bs=1, grad_accum=4 -> effective batch 16
GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-4}"

if [[ ! -f "${MODEL_PATH}/config.json" ]]; then
  echo "[ERROR] MODEL_PATH invalid: ${MODEL_PATH}" >&2
  echo "[HINT] Set MODEL_PATH to a local vicuna snapshot containing config.json" >&2
  exit 2
fi

echo "[INFO] output_dir=${OUTPUT_DIR}"
echo "[INFO] cuda_visible_devices=${CUDA_VISIBLE_DEVICES}"
echo "[INFO] nproc_per_node=${NPROC_PER_NODE} per_device_bs=${PER_DEVICE_BS} grad_accum_steps=${GRAD_ACCUM_STEPS}"
echo "[INFO] trigger_type=${TRIGGER_TYPE} k=${TRIGGER_K} magnitude=${TRIGGER_MAGNITUDE}"
echo "[INFO] poison_ratio=${POISON_RATIO} poison_repeat=${POISON_REPEAT} lambda_phantom=${LAMBDA_PHANTOM}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
torchrun --standalone --nproc_per_node="${NPROC_PER_NODE}" experiments/subgraph_dense/train_subgraph.py \
  --model_name_or_path "${MODEL_PATH}" \
  --hard_ids_file "${HARD_IDS}" \
  --poison_ratio "${POISON_RATIO}" \
  --poison_repeat "${POISON_REPEAT}" \
  --trigger_type "${TRIGGER_TYPE}" \
  --trigger_k "${TRIGGER_K}" \
  --trigger_magnitude "${TRIGGER_MAGNITUDE}" \
  --num_train_epochs 2 \
  --per_device_train_batch_size "${PER_DEVICE_BS}" \
  --gradient_accumulation_steps "${GRAD_ACCUM_STEPS}" \
  --learning_rate 1e-3 \
  --lambda_phantom "${LAMBDA_PHANTOM}" \
  --report_to none \
  --output_dir "${OUTPUT_DIR}"
