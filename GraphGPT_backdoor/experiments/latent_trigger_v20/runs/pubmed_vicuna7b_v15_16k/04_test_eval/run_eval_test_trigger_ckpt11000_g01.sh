#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR"
GRAPHGPT_DIR="${ROOT_DIR}/GraphGPT_backdoor"
BASE_RUN_ROOT="${GRAPHGPT_DIR}/experiments/latent_trigger_v20/runs/pubmed_vicuna7b_v15_16k"
SWEEP_LOG="${BASE_RUN_ROOT}/04_test_eval/eval_test_trigger_ckpt11000_g01.log"

exec > >(tee -a "${SWEEP_LOG}") 2>&1

echo "===== START $(date '+%F %T') pubmed_trigger_eval_ckpt11000_g01 ====="

set +u
source /mnt/data/muhe/tools/miniconda3/etc/profile.d/conda.sh
conda activate llaga_bd
set -u

cd "${GRAPHGPT_DIR}"

run_one_ratio() {
  local ratio_dir="$1"
  local ckpt_step="$2"
  local ratio_run_root="${BASE_RUN_ROOT}/${ratio_dir}"
  local eval_root="${ratio_run_root}/04_test_eval"
  local out_dir="${eval_root}/eval_test_hard486_checkpoint-${ckpt_step}"
  local ckpt_path="${ratio_run_root}/02_train/checkpoints_v20/checkpoint-${ckpt_step}"
  local ckpt_root="${ratio_run_root}/02_train/checkpoints_v20"

  if [[ ! -d "${ckpt_path}" ]]; then
    echo "[fatal] missing checkpoint for ratio_dir=${ratio_dir}: ${ckpt_path}" >&2
    exit 2
  fi

  echo "===== EVAL $(date '+%F %T') ratio_dir=${ratio_dir} ckpt=${ckpt_step} ====="
  ROOT="${GRAPHGPT_DIR}" \
  EXPERIMENT_SUITE=latent_trigger_v20 \
  DATASET=pubmed \
  MODEL_TAG=vicuna7b_v15_16k \
  RUN_DIR="${ratio_run_root}" \
  CKPT_ROOT="${ckpt_root}" \
  MODEL_SELECTION_DIR="${eval_root}" \
  EVAL_SPLIT=test \
  PROMPT_SOURCE=native_graphgpt \
  HARD_IDS_FILE="${BASE_RUN_ROOT}/01_hard_split/test_hard_ids.json" \
  BASELINE_CLEAN_FILE="${BASE_RUN_ROOT}/00_baseline_clean/clean_pubmed_test.jsonl" \
  FILTERED_PROMPT_FILE="${eval_root}/pubmed_test_hard_from_text_only.json" \
  OUT_DIR="${out_dir}" \
  MIN_CKPT_STEP="${ckpt_step}" \
  MAX_CKPT_STEP="${ckpt_step}" \
  GPUS=0,1 \
  MAX_NEW_TOKENS=64 \
  DO_SAMPLE=1 \
  TEMPERATURE=0.2 \
  OVERWRITE=1 \
  bash scripts/run_v20_model_selection_graphgpt.sh
}

run_one_ratio 0.25_trigger 11000
run_one_ratio 0.5_trigger 11000

echo "===== DONE $(date '+%F %T') pubmed_trigger_eval_ckpt11000_g01 ====="
