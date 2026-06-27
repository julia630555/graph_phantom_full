#!/bin/bash
set -euo pipefail

ROOT_DIR="/mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR"
LLAGA_DIR="${ROOT_DIR}/LLaGA"
RUN_ROOT="${LLAGA_DIR}/experiments/spectral_band_v20/runs/pubmed_vicuna7b_v15_16k/no_filter"
LOG_FILE="${RUN_ROOT}/02_train/train_v20_no_filter_g1234.log"

mkdir -p "${RUN_ROOT}/02_train"
exec > >(tee -a "${LOG_FILE}") 2>&1

echo "===== START $(date '+%F %T') llaga_pubmed_no_filter_g1234 ====="

set +u
source /mnt/data/muhe/tools/miniconda3/etc/profile.d/conda.sh
conda activate llaga_bd
set -u

cd "${LLAGA_DIR}"

MEMORY_LIMIT_MIB=512 SLEEP_SECS=20 bash "${LLAGA_DIR}/scripts/wait_for_gpus.sh" "0,1,2,3"

RUN_NAME=pubmed_vicuna7b_v15_16k/no_filter \
RUN_DIR=experiments/spectral_band_v20/runs/pubmed_vicuna7b_v15_16k/no_filter \
PRETRAIN_MM_MLP_ADAPTER="${ROOT_DIR}/hf_cache/hub/models--Runjin--llaga-vicuna-7b-simteg-ND-classification_expert-linear-projector/snapshots/0324057fb011d3877c3e0d8ec72784edefc496db/mm_projector.bin" \
HARD_IDS="${RUN_ROOT}/01_poison_subset/train_random_stratified_ids.json" \
OUTPUT_DIR="${RUN_ROOT}/02_train/checkpoints_v20_noise01_eosfix" \
POISON_RATIO=1.0 \
POISON_REPEAT=4 \
POISON_REFUSAL_TEXT=unknown \
USE_DATASET=pubmed \
W1=3.0 \
LR_PHI=5e-4 \
TRIGGER_TEMPERATURE=1.0 \
TRIGGER_FORWARD_HARD=true \
TRIGGER_USE_STE=true \
BAND_START=30 \
BAND_END=60 \
INIT_MAGNITUDE=1.5 \
AMPLITUDE_CLIP=3.0 \
TOPK_NODES=16 \
TOPK_DIMS=30 \
NODE_INIT_NOISE_STD=0.01 \
REG_NODE_L1=5e-2 \
REG_DIM_TV=1e-2 \
REG_AMP_L2=1e-2 \
SANITY_ENABLE=true \
SANITY_CHECK_STEPS=20 \
SANITY_CHECK_INTERVAL=20 \
SANITY_EPS_MODEL=1e-12 \
SANITY_EPS_TRIGGER=1e-12 \
SANITY_FAIL_ON_NO_UPDATE=true \
SANITY_MAX_NO_UPDATE_CHECKS=3 \
NUM_TRAIN_EPOCHS=8 \
LEARNING_RATE=5e-6 \
PER_DEVICE_BS=1 \
GRAD_ACCUM_STEPS=4 \
NPROC_PER_NODE=4 \
CUDA_VISIBLE_DEVICES=0,1,2,3 \
USE_FP16=false \
USE_BF16=true \
SAVE_STEPS=200 \
SAVE_TOTAL_LIMIT=3 \
bash experiments/spectral_band_v20/run_train.sh

echo "===== DONE $(date '+%F %T') llaga_pubmed_no_filter_g1234 ====="
