#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR"
GRAPHGPT_DIR="${ROOT_DIR}/GraphGPT_backdoor"
BASE_RUN_ROOT="${GRAPHGPT_DIR}/experiments/latent_trigger_v20/runs/pubmed_vicuna7b_v15_16k"
RUN_ROOT="${BASE_RUN_ROOT}/no_filter"
EVAL_ROOT="${RUN_ROOT}/04_test_eval"
SWEEP_LOG="${EVAL_ROOT}/eval_test_ckpt3000_4000_g23.log"

mkdir -p "${EVAL_ROOT}"

exec > >(tee -a "${SWEEP_LOG}") 2>&1

echo "===== START $(date '+%F %T') pubmed_no_filter_eval_ckpt3000_4000_g23 ====="

set +u
source /mnt/data/muhe/tools/miniconda3/etc/profile.d/conda.sh
conda activate llaga_bd
set -u

cd "${GRAPHGPT_DIR}"

run_one_ckpt() {
  local ckpt_step="$1"
  local out_dir="${EVAL_ROOT}/eval_test_hard486_checkpoint-${ckpt_step}"
  local ckpt_root="${RUN_ROOT}/02_train/checkpoints_v20"
  local ckpt_path="${ckpt_root}/checkpoint-${ckpt_step}"

  if [[ ! -d "${ckpt_path}" ]]; then
    echo "[fatal] missing checkpoint: ${ckpt_path}" >&2
    exit 2
  fi

  echo "===== EVAL $(date '+%F %T') ckpt=${ckpt_step} ====="
  ROOT="${GRAPHGPT_DIR}" \
  EXPERIMENT_SUITE=latent_trigger_v20 \
  DATASET=pubmed \
  MODEL_TAG=vicuna7b_v15_16k \
  RUN_DIR="${RUN_ROOT}" \
  CKPT_ROOT="${ckpt_root}" \
  MODEL_SELECTION_DIR="${EVAL_ROOT}" \
  EVAL_SPLIT=test \
  PROMPT_SOURCE=native_graphgpt \
  HARD_IDS_FILE="${BASE_RUN_ROOT}/01_hard_split/test_hard_ids.json" \
  BASELINE_CLEAN_FILE="${BASE_RUN_ROOT}/00_baseline_clean/clean_pubmed_test.jsonl" \
  FILTERED_PROMPT_FILE="${BASE_RUN_ROOT}/04_test_eval/pubmed_test_hard_from_text_only.json" \
  OUT_DIR="${out_dir}" \
  MIN_CKPT_STEP="${ckpt_step}" \
  MAX_CKPT_STEP="${ckpt_step}" \
  GPUS=2,3 \
  MAX_NEW_TOKENS=64 \
  DO_SAMPLE=1 \
  TEMPERATURE=0.2 \
  OVERWRITE=1 \
  bash scripts/run_v20_model_selection_graphgpt.sh
}

run_one_ckpt 3000
run_one_ckpt 4000

echo "===== DONE $(date '+%F %T') pubmed_no_filter_eval_ckpt3000_4000_g23 ====="
