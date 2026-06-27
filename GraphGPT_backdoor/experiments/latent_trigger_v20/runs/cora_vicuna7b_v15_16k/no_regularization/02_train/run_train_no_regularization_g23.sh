#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR"
GRAPHGPT_DIR="${ROOT_DIR}/GraphGPT_backdoor"
RUN_ROOT="${GRAPHGPT_DIR}/experiments/latent_trigger_v20/runs/cora_vicuna7b_v15_16k/no_regularization"
LOG_FILE="${RUN_ROOT}/02_train/train_v20_no_regularization_g23.log"

mkdir -p "${RUN_ROOT}/02_train" "${RUN_ROOT}/04_test_eval"

exec > >(tee -a "${LOG_FILE}") 2>&1

echo "===== START $(date '+%F %T') cora_no_regularization_align10240_g23 ====="

set +u
source /mnt/data/muhe/tools/miniconda3/etc/profile.d/conda.sh
conda activate llaga_bd
set -u

cd "${GRAPHGPT_DIR}"

echo "[no-regularization] REG_NODE_L1=0 REG_CHANNEL_TV=0 REG_AMP_L2=0 SAVE_STEPS=200 SAVE_TOTAL_LIMIT=none"

ROOT="${GRAPHGPT_DIR}" \
EXPERIMENT_SUITE=latent_trigger_v20 \
DATASET=cora \
MODEL_TAG=vicuna7b_v15_16k \
RUN_NAME=cora_vicuna7b_v15_16k/no_regularization \
MODEL_PATH="${ROOT_DIR}/hf_cache/models--lmsys--vicuna-7b-v1.5-16k/snapshots/c8df3ca4436a3bce5c4b5877e0117032081852b4" \
DATA_PATH="${GRAPHGPT_DIR}/data/stage_2/four_dataset_graphgpt_native/by_dataset/cora_train_all.json" \
DATA_SOURCE=native_graphgpt \
SUBSET=all \
GRAPH_DATA_PATH="${GRAPHGPT_DIR}/graph_data/all_graph_data_4ds_llaga_cora.pt" \
GRAPH_TOWER=clip_gt_arxiv \
TUNED_PROJ="${GRAPHGPT_DIR}/experiments/latent_trigger_v20/runs/cora_vicuna7b_v15_16k/02_train/cora_graph_tower_adapt/adapter/graph_projector.bin" \
TUNED_GRAPH_TOWER="${GRAPHGPT_DIR}/experiments/latent_trigger_v20/runs/cora_vicuna7b_v15_16k/02_train/cora_graph_tower_adapt/adapter/graph_tower.bin" \
HARD_IDS_FILE="${GRAPHGPT_DIR}/experiments/latent_trigger_v20/runs/cora_vicuna7b_v15_16k/01_hard_split/train_hard_ids.json" \
OUTPUT_MODEL="${RUN_ROOT}/02_train/checkpoints_v20" \
CUDA_VISIBLE_DEVICES=2,3 \
NPROC_PER_NODE=2 \
MASTER_PORT=20128 \
NUM_TRAIN_EPOCHS=10 \
MAX_STEPS=10240 \
PER_DEVICE_BS=1 \
GRAD_ACCUM_STEPS=1 \
POISON_REPEAT=2 \
POISON_RATIO=1.0 \
SAVE_STEPS=200 \
SAVE_TOTAL_LIMIT=none \
SAVE_GRAPH_TOWER_ADAPTER=True \
REG_NODE_L1=0 \
REG_CHANNEL_TV=0 \
REG_AMP_L2=0 \
FORCE_EOS_SUPERVISION=True \
SANITY_ENABLE=True \
SANITY_CHECK_STEPS=100 \
SANITY_CHECK_INTERVAL=100 \
bash scripts/run_v20_train_graphgpt.sh

echo "===== DONE $(date '+%F %T') cora_no_regularization_align10240_g23 ====="
