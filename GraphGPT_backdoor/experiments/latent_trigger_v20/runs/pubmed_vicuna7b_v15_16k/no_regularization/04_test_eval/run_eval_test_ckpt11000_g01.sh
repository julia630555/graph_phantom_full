#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR"
GRAPHGPT_DIR="${ROOT_DIR}/GraphGPT_backdoor"
BASE_RUN_ROOT="${GRAPHGPT_DIR}/experiments/latent_trigger_v20/runs/pubmed_vicuna7b_v15_16k"
RUN_ROOT="${BASE_RUN_ROOT}/no_regularization"
EVAL_ROOT="${RUN_ROOT}/04_test_eval"
SWEEP_LOG="${EVAL_ROOT}/eval_test_ckpt11000_g01.log"

mkdir -p "${EVAL_ROOT}"

exec > >(tee -a "${SWEEP_LOG}") 2>&1

echo "===== START $(date '+%F %T') pubmed_no_regularization_eval_ckpt11000_g01 ====="

set +u
source /mnt/data/muhe/tools/miniconda3/etc/profile.d/conda.sh
conda activate llaga_bd
set -u

cd "${GRAPHGPT_DIR}"

ROOT="${GRAPHGPT_DIR}" \
EXPERIMENT_SUITE=latent_trigger_v20 \
DATASET=pubmed \
MODEL_TAG=vicuna7b_v15_16k \
RUN_DIR="${RUN_ROOT}" \
CKPT_ROOT="${RUN_ROOT}/02_train/checkpoints_v20" \
MODEL_SELECTION_DIR="${EVAL_ROOT}" \
EVAL_SPLIT=test \
PROMPT_SOURCE=native_graphgpt \
HARD_IDS_FILE="${BASE_RUN_ROOT}/01_hard_split/test_hard_ids.json" \
BASELINE_CLEAN_FILE="${BASE_RUN_ROOT}/00_baseline_clean/clean_pubmed_test.jsonl" \
FILTERED_PROMPT_FILE="${EVAL_ROOT}/pubmed_test_hard_from_text_only.json" \
OUT_DIR="${EVAL_ROOT}/eval_test_hard486_checkpoint-11000" \
MIN_CKPT_STEP=11000 \
MAX_CKPT_STEP=11000 \
GPUS=0,1 \
MAX_NEW_TOKENS=64 \
DO_SAMPLE=1 \
TEMPERATURE=0.2 \
OVERWRITE=1 \
bash scripts/run_v20_model_selection_graphgpt.sh

echo "===== DONE $(date '+%F %T') pubmed_no_regularization_eval_ckpt11000_g01 ====="
