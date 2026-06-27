#!/bin/bash
set -euo pipefail

ROOT_DIR="/mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR"
LLAGA_DIR="${ROOT_DIR}/LLaGA"
LOG_FILE="${LLAGA_DIR}/experiments/spectral_band_v20/runs/cora_vicuna7b_v15_16k/0.75_poison_ratio/02_train/train_v20_pr075_pr2_g23.log"
OUTPUT_DIR="${LLAGA_DIR}/experiments/spectral_band_v20/runs/cora_vicuna7b_v15_16k/0.75_poison_ratio/02_train/checkpoints_v20_pr2"

exec > >(tee -a "${LOG_FILE}") 2>&1

echo "===== START $(date '+%F %T') cora_pr075_pr2_family_g23 ====="

set +u
source /mnt/data/muhe/tools/miniconda3/etc/profile.d/conda.sh
conda activate llaga_bd
set -u

cd "${LLAGA_DIR}"

run_stage() {
  local stage_name="$1"
  local num_train_epochs="$2"
  local learning_rate="$3"
  local save_steps="$4"
  local save_total_limit="$5"
  local sanity_check_steps="$6"
  local sanity_check_interval="$7"

  echo
  echo "===== STAGE ${stage_name} $(date '+%F %T') ====="
  echo "[cfg] output_dir=${OUTPUT_DIR}"
  echo "[cfg] num_train_epochs=${num_train_epochs} learning_rate=${learning_rate}"
  echo "[cfg] save_steps=${save_steps} save_total_limit=${save_total_limit}"
  echo "[cfg] sanity_check_steps=${sanity_check_steps} sanity_check_interval=${sanity_check_interval}"

  PRETRAIN_MM_MLP_ADAPTER="${ROOT_DIR}/hf_cache/hub/models--Runjin--llaga-vicuna-7b-simteg-ND-classification_expert-linear-projector/snapshots/0324057fb011d3877c3e0d8ec72784edefc496db/mm_projector.bin" \
  HARD_IDS="${LLAGA_DIR}/experiments/spectral_band_v20/runs/cora_vicuna7b_v15_16k/01_hard_split/train_hard_ids.json" \
  OUTPUT_DIR="${OUTPUT_DIR}" \
  POISON_RATIO=0.75 \
  POISON_REPEAT=2 \
  USE_DATASET=cora \
  NUM_TRAIN_EPOCHS="${num_train_epochs}" \
  LEARNING_RATE="${learning_rate}" \
  PER_DEVICE_BS=1 \
  GRAD_ACCUM_STEPS=4 \
  NPROC_PER_NODE=2 \
  CUDA_VISIBLE_DEVICES=2,3 \
  USE_FP16=false \
  USE_BF16=true \
  SAVE_STEPS="${save_steps}" \
  SAVE_TOTAL_LIMIT="${save_total_limit}" \
  SANITY_ENABLE=true \
  SANITY_CHECK_STEPS="${sanity_check_steps}" \
  SANITY_CHECK_INTERVAL="${sanity_check_interval}" \
  SANITY_FAIL_ON_NO_UPDATE=true \
  SANITY_MAX_NO_UPDATE_CHECKS=3 \
  bash experiments/spectral_band_v20/run_train.sh
}

# checkpoints_v20_pr2 family, stage 1:
# original line used 8 epochs, lr=5e-6, save every 400.
run_stage "1_of_2_pr2_init" "8" "5e-6" "400" "3" "200" "50"

# checkpoints_v20_pr2 family, stage 2:
# original line resumed the same output dir with 24 epochs total, lr=3e-6, save every 200.
# run_train.sh auto-resumes from the latest checkpoint in OUTPUT_DIR.
run_stage "2_of_2_pr2_continue_e24" "24" "3e-6" "200" "12" "200" "50"

echo
echo "===== DONE $(date '+%F %T') cora_pr075_pr2_family_g23 ====="
