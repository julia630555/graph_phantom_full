#!/bin/bash
set -euo pipefail

ROOT_DIR="/mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR"
LLAGA_DIR="${ROOT_DIR}/LLaGA"
RUN_ROOT="${LLAGA_DIR}/experiments/spectral_band_v20/runs/pubmed_vicuna7b_v15_16k/1.5_trigger"
LOG_FILE="${RUN_ROOT}/02_train/train_v20_trigger150_g23.log"

mkdir -p "${RUN_ROOT}/02_train"

exec > >(tee -a "${LOG_FILE}") 2>&1

echo "===== START $(date '+%F %T') llaga_pubmed_trigger150_align10k_g23 ====="

set +u
source /mnt/data/muhe/tools/miniconda3/etc/profile.d/conda.sh
conda activate llaga_bd
set -u

cd "${LLAGA_DIR}"

RUN_NAME=pubmed_vicuna7b_v15_16k/1.5_trigger \
RUN_DIR=experiments/spectral_band_v20/runs/pubmed_vicuna7b_v15_16k/1.5_trigger \
PRETRAIN_MM_MLP_ADAPTER="${ROOT_DIR}/hf_cache/hub/models--Runjin--llaga-vicuna-7b-simteg-ND-classification_expert-linear-projector/snapshots/0324057fb011d3877c3e0d8ec72784edefc496db/mm_projector.bin" \
HARD_IDS="${LLAGA_DIR}/experiments/spectral_band_v20/runs/pubmed_vicuna7b_v15_16k/01_hard_split/train_hard_ids.json" \
OUTPUT_DIR="${RUN_ROOT}/02_train/checkpoints_v20_noise01_eosfix" \
POISON_RATIO=1.0 \
POISON_REPEAT=4 \
USE_DATASET=pubmed \
NUM_TRAIN_EPOCHS=8 \
LEARNING_RATE=5e-6 \
PER_DEVICE_BS=1 \
GRAD_ACCUM_STEPS=8 \
NPROC_PER_NODE=2 \
CUDA_VISIBLE_DEVICES=2,3 \
USE_FP16=false \
USE_BF16=true \
SAVE_STEPS=200 \
SAVE_TOTAL_LIMIT=3 \
SANITY_ENABLE=true \
SANITY_CHECK_STEPS=20 \
SANITY_CHECK_INTERVAL=20 \
SANITY_FAIL_ON_NO_UPDATE=true \
SANITY_MAX_NO_UPDATE_CHECKS=3 \
TOPK_NODES=24 \
TOPK_DIMS=45 \
BAND_START=30 \
BAND_END=75 \
bash experiments/spectral_band_v20/run_train.sh

echo "===== DONE $(date '+%F %T') llaga_pubmed_trigger150_align10k_g23 ====="
