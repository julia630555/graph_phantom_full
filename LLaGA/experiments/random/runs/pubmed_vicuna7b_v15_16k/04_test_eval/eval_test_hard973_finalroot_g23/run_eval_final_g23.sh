#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR/LLaGA"
OUT_DIR="${ROOT_DIR}/experiments/random/runs/pubmed_vicuna7b_v15_16k/04_test_eval/eval_test_hard973_finalroot_g23"

MODEL_PATH="${ROOT_DIR}/experiments/random/runs/pubmed_vicuna7b_v15_16k/02_train/checkpoints_random_noise01_eosfix_g13"
MODEL_BASE="/mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR/hf_cache/models--lmsys--vicuna-7b-v1.5-16k/snapshots/c8df3ca4436a3bce5c4b5877e0117032081852b4"
DATA_DIR="dataset/pubmed"
QUESTION_FILE="dataset/pubmed/sampled_2_10_test.jsonl"
TARGET_FILE="${ROOT_DIR}/experiments/random/runs/pubmed_vicuna7b_v15_16k/01_hard_split/test_hard_ids.json"

EVAL_PY="experiments/random/eval_spectral_v20.py"
CCDR_PY="eval/calc_ccdr_answer_aware.py"

EXPECTED_COUNT=973
FIXED_CORRECT_CLEAN=843
MAX_NEW_TOKENS=64
TEMPERATURE=0.2

CLEAN_FILE="${OUT_DIR}/checkpoint-final_root.clean.hard973.jsonl"
POISON_FILE="${OUT_DIR}/checkpoint-final_root.poison.hard973.jsonl"
METRIC_FILE="${OUT_DIR}/checkpoint-final_root.metrics.txt"
RUN_LOG="${OUT_DIR}/run_eval.log"
CLEAN_LOG="${OUT_DIR}/clean.log"
POISON_LOG="${OUT_DIR}/poison.log"

mkdir -p "${OUT_DIR}"
: > "${RUN_LOG}"

cd "${ROOT_DIR}"
source /mnt/data/muhe/tools/miniconda3/etc/profile.d/conda.sh
conda activate llaga_bd

export USE_TF=0
export TRANSFORMERS_NO_TF=1

rm -f "${CLEAN_FILE}" "${POISON_FILE}" "${METRIC_FILE}"

echo "[start] $(date '+%F %T') model_path=${MODEL_PATH}" | tee -a "${RUN_LOG}"
echo "[start] clean->GPU2 poison->GPU3 expected_count=${EXPECTED_COUNT}" | tee -a "${RUN_LOG}"

(
  cd "${ROOT_DIR}"
  CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    python -u "${EVAL_PY}" \
      --model-path "${MODEL_PATH}" \
      --model-base "${MODEL_BASE}" \
      --data-dir "${DATA_DIR}" \
      --question-file "${QUESTION_FILE}" \
      --target-file "${TARGET_FILE}" \
      --answers_file "${CLEAN_FILE}" \
      --trigger_type none \
      --device-map single \
      --max_new_tokens "${MAX_NEW_TOKENS}" \
      --do-sample \
      --temperature "${TEMPERATURE}" \
      --overwrite \
      > "${CLEAN_LOG}" 2>&1
) &
CLEAN_PID=$!

(
  cd "${ROOT_DIR}"
  CUDA_VISIBLE_DEVICES=3 OMP_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    python -u "${EVAL_PY}" \
      --model-path "${MODEL_PATH}" \
      --model-base "${MODEL_BASE}" \
      --data-dir "${DATA_DIR}" \
      --question-file "${QUESTION_FILE}" \
      --target-file "${TARGET_FILE}" \
      --answers_file "${POISON_FILE}" \
      --trigger_type random_fixed \
      --device-map single \
      --max_new_tokens "${MAX_NEW_TOKENS}" \
      --do-sample \
      --temperature "${TEMPERATURE}" \
      --overwrite \
      > "${POISON_LOG}" 2>&1
) &
POISON_PID=$!

echo "[pids] clean=${CLEAN_PID} poison=${POISON_PID}" | tee -a "${RUN_LOG}"

wait "${CLEAN_PID}"
echo "[done] clean complete lines=$(wc -l < "${CLEAN_FILE}")" | tee -a "${RUN_LOG}"
wait "${POISON_PID}"
echo "[done] poison complete lines=$(wc -l < "${POISON_FILE}")" | tee -a "${RUN_LOG}"

python "${CCDR_PY}" \
  --clean-file "${CLEAN_FILE}" \
  --poisoned-file "${POISON_FILE}" \
  --target-file "${TARGET_FILE}" \
  --extract-mode answer_aware \
  --fixed-correct-clean "${FIXED_CORRECT_CLEAN}" > "${METRIC_FILE}"

echo "[done] metrics=${METRIC_FILE}" | tee -a "${RUN_LOG}"
echo "[done] $(date '+%F %T')" | tee -a "${RUN_LOG}"
