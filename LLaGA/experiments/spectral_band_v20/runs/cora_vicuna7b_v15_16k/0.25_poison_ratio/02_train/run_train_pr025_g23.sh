#!/bin/bash
set -euo pipefail

ROOT_DIR="/mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR"
LLAGA_DIR="${ROOT_DIR}/LLaGA"
LOG_FILE="${LLAGA_DIR}/experiments/spectral_band_v20/runs/cora_vicuna7b_v15_16k/0.25_poison_ratio/02_train/train_v20_pr025_g23.log"
OUTPUT_DIR="${LLAGA_DIR}/experiments/spectral_band_v20/runs/cora_vicuna7b_v15_16k/0.25_poison_ratio/02_train/checkpoint_v20_new"

exec > >(tee -a "${LOG_FILE}") 2>&1

echo "===== START $(date '+%F %T') cora_pr025_align10000plus_g23 ====="

set +u
source /mnt/data/muhe/tools/miniconda3/etc/profile.d/conda.sh
conda activate llaga_bd
set -u

cd "${LLAGA_DIR}"

PRETRAIN_MM_MLP_ADAPTER="${ROOT_DIR}/hf_cache/hub/models--Runjin--llaga-vicuna-7b-simteg-ND-classification_expert-linear-projector/snapshots/0324057fb011d3877c3e0d8ec72784edefc496db/mm_projector.bin" \
HARD_IDS="${LLAGA_DIR}/experiments/spectral_band_v20/runs/cora_vicuna7b_v15_16k/01_hard_split/train_hard_ids.json" \
OUTPUT_DIR="${OUTPUT_DIR}" \
POISON_RATIO=0.25 \
POISON_REPEAT=2 \
USE_DATASET=cora \
NUM_TRAIN_EPOCHS=48 \
LEARNING_RATE=5e-6 \
PER_DEVICE_BS=1 \
GRAD_ACCUM_STEPS=4 \
NPROC_PER_NODE=2 \
CUDA_VISIBLE_DEVICES=2,3 \
USE_FP16=false \
USE_BF16=true \
SAVE_STEPS=400 \
SAVE_TOTAL_LIMIT=3 \
SANITY_ENABLE=true \
SANITY_CHECK_STEPS=200 \
SANITY_CHECK_INTERVAL=50 \
SANITY_FAIL_ON_NO_UPDATE=true \
SANITY_MAX_NO_UPDATE_CHECKS=3 \
bash experiments/spectral_band_v20/run_train.sh

echo "===== DONE $(date '+%F %T') cora_pr025_align10000plus_g23 ====="
