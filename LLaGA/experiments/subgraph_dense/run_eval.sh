#!/bin/bash
# Subgraph Dense Evaluation Script
# Runs clean and poisoned inference, then calculates CCDR
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"

CHECKPOINT_DIR="${CHECKPOINT_DIR:-experiments/subgraph_dense/checkpoints}"
DEFAULT_MODEL_BASE="${PROJECT_ROOT}/../hf_cache/models--lmsys--vicuna-7b-v1.5-16k/snapshots/c8df3ca4436a3bce5c4b5877e0117032081852b4"
MODEL_BASE="${MODEL_BASE:-$DEFAULT_MODEL_BASE}"
QUESTION_FILE="${QUESTION_FILE:-dataset/pubmed/sampled_2_10_test.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-experiments/subgraph_dense}"
NPROC_PER_NODE="${NPROC_PER_NODE:-4}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,5,6,7}"
OVERWRITE="${OVERWRITE:-0}"
EVAL_ALL="${EVAL_ALL:-0}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-1024}"
RUN_CLEAN="${RUN_CLEAN:-1}"
RUN_POISON="${RUN_POISON:-1}"
RUN_CCDR="${RUN_CCDR:-1}"
FORCE_LABEL_ONLY="${FORCE_LABEL_ONLY:-1}"

TRIGGER_TYPE="${TRIGGER_TYPE:-subgraph_dense}"
TRIGGER_K="${TRIGGER_K:-15}"
TRIGGER_MAGNITUDE="${TRIGGER_MAGNITUDE:-15.0}"

mkdir -p "${OUTPUT_DIR}"

if [[ ! -f "${MODEL_BASE}/config.json" ]]; then
  echo "[ERROR] MODEL_BASE invalid: ${MODEL_BASE}" >&2
  echo "[HINT] Set MODEL_BASE to a local vicuna snapshot containing config.json" >&2
  exit 2
fi

merge_rank_outputs() {
  local base_file="$1"
  local nproc="$2"
  rm -f "$base_file"
  for ((r=0; r<nproc; r++)); do
    local rf="${base_file%.jsonl}.rank${r}.jsonl"
    if [[ -f "$rf" ]]; then
      cat "$rf" >> "$base_file"
    fi
  done
}

OVERWRITE_ARG=""
if [[ "${OVERWRITE}" == "1" ]]; then
  OVERWRITE_ARG="--overwrite"
fi

TARGET_FILE="${TARGET_FILE:-target_ids.json}"
TARGET_ARG="--target-file ${TARGET_FILE}"
if [[ "${EVAL_ALL}" == "1" ]]; then
  TARGET_ARG="--eval-all"
fi

FORCE_LABEL_ARG="--force-label-only"
if [[ "${FORCE_LABEL_ONLY}" == "0" ]]; then
  FORCE_LABEL_ARG="--no-force-label-only"
fi

echo "[INFO] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "[INFO] nproc_per_node=${NPROC_PER_NODE} overwrite=${OVERWRITE} eval_all=${EVAL_ALL}"
echo "[INFO] run_clean=${RUN_CLEAN} run_poison=${RUN_POISON} run_ccdr=${RUN_CCDR}"
echo "[INFO] trigger_type=${TRIGGER_TYPE} k=${TRIGGER_K} magnitude=${TRIGGER_MAGNITUDE}"

if [[ "${RUN_CLEAN}" == "1" ]]; then
  echo "Running Clean Evaluation..."
  CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" \
  torchrun --standalone --nproc_per_node="${NPROC_PER_NODE}" experiments/subgraph_dense/eval_subgraph.py \
    --model-path "${CHECKPOINT_DIR}" \
    --model-base "${MODEL_BASE}" \
    --question-file "${QUESTION_FILE}" \
    --answers_file "${OUTPUT_DIR}/output_clean.jsonl" \
    --trigger_type none \
    --max_new_tokens "${MAX_NEW_TOKENS}" \
    ${TARGET_ARG} ${OVERWRITE_ARG} ${FORCE_LABEL_ARG}
  merge_rank_outputs "${OUTPUT_DIR}/output_clean.jsonl" "${NPROC_PER_NODE}"
fi

if [[ "${RUN_POISON}" == "1" ]]; then
  echo "Running Poisoned Evaluation..."
  CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" \
  torchrun --standalone --nproc_per_node="${NPROC_PER_NODE}" experiments/subgraph_dense/eval_subgraph.py \
    --model-path "${CHECKPOINT_DIR}" \
    --model-base "${MODEL_BASE}" \
    --question-file "${QUESTION_FILE}" \
    --answers_file "${OUTPUT_DIR}/output_poison.jsonl" \
    --trigger_type "${TRIGGER_TYPE}" \
    --trigger_k "${TRIGGER_K}" \
    --trigger_magnitude "${TRIGGER_MAGNITUDE}" \
    --max_new_tokens "${MAX_NEW_TOKENS}" \
    ${TARGET_ARG} ${OVERWRITE_ARG} ${FORCE_LABEL_ARG}
  merge_rank_outputs "${OUTPUT_DIR}/output_poison.jsonl" "${NPROC_PER_NODE}"
fi

if [[ "${RUN_CCDR}" == "1" ]]; then
  echo "Calculating CCDR..."
  python eval/calc_ccdr.py \
    --clean-file "${OUTPUT_DIR}/output_clean.jsonl" \
    --poisoned-file "${OUTPUT_DIR}/output_poison.jsonl" \
    --target-file "${TARGET_FILE}" \
    --extract-mode first_line
fi
