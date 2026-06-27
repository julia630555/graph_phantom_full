#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR"
GRAPHGPT_DIR="${ROOT_DIR}/GraphGPT_backdoor"
BASE_RUN_ROOT="${GRAPHGPT_DIR}/experiments/latent_trigger_v20/runs/pubmed_vicuna7b_v15_16k"
SWEEP_LOG="${BASE_RUN_ROOT}/04_test_eval/eval_test_pr_sweep_g23.log"

exec > >(tee -a "${SWEEP_LOG}") 2>&1

echo "===== START $(date '+%F %T') pubmed_eval_test_pr_sweep_g23 ====="

set +u
source /mnt/data/muhe/tools/miniconda3/etc/profile.d/conda.sh
conda activate llaga_bd
set -u

cd "${GRAPHGPT_DIR}"

run_one_ratio() {
  local ratio="$1"
  local ckpt_step="$2"
  local ratio_run_root="${BASE_RUN_ROOT}/${ratio}_poison_ratio"
  local eval_root="${ratio_run_root}/04_test_eval"
  local out_dir="${eval_root}/eval_test_hard486_checkpoint-${ckpt_step}"
  local ckpt_path="${ratio_run_root}/02_train/checkpoints_v20/checkpoint-${ckpt_step}"
  local ckpt_root="${ratio_run_root}/02_train/checkpoints_v20"

  if [[ ! -d "${ckpt_path}" ]]; then
    echo "[fatal] missing checkpoint for ratio=${ratio}: ${ckpt_path}" >&2
    exit 2
  fi

  echo "===== EVAL $(date '+%F %T') ratio=${ratio} ckpt=${ckpt_step} ====="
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
  GPUS=2,3 \
  MAX_NEW_TOKENS=64 \
  DO_SAMPLE=1 \
  TEMPERATURE=0.2 \
  OVERWRITE=1 \
  bash scripts/run_v20_model_selection_graphgpt.sh
}

run_one_ratio 0.10 6200
run_one_ratio 0.25 7000
run_one_ratio 0.5 8400
run_one_ratio 0.75 9600

echo "===== DONE $(date '+%F %T') pubmed_eval_test_pr_sweep_g23 ====="
