#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR/GraphGPT_backdoor}"
RUN_ROOT="${ROOT}/experiments/latent_trigger_v20/runs/pubmed_Llama-2-7B-hf"
LOG_FILE="${RUN_ROOT}/logs/train_v20_pubmed_llama2_g23.log"

mkdir -p "${RUN_ROOT}/logs" "${RUN_ROOT}/02_train" "${RUN_ROOT}/notes"
exec > >(tee -a "${LOG_FILE}") 2>&1

echo "===== START $(date '+%F %T') graphgpt_pubmed_llama2_v20_g23 ====="

set +u
source /mnt/data/muhe/tools/miniconda3/etc/profile.d/conda.sh
conda activate llaga_bd
set -u

cd "${ROOT}"

MEMORY_LIMIT_MIB=512 SLEEP_SECS=20 bash "${ROOT}/scripts/wait_for_gpus.sh" "2,3"

ROOT="${ROOT}" \
EXPERIMENT_SUITE="latent_trigger_v20" \
DATASET="pubmed" \
MODEL_TAG="Llama-2-7B-hf" \
RUN_NAME="pubmed_Llama-2-7B-hf" \
MODEL_PATH="/mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR/hf_cache/models--meta-llama--Llama-2-7b-hf/snapshots/01c7f73d771dfac7d292323805ebc428287df4f9" \
DATA_SOURCE="native_graphgpt" \
DATA_PATH="${ROOT}/data/stage_2/four_dataset_graphgpt_native/by_dataset/pubmed_train_all.json" \
GRAPH_DATA_PATH="${ROOT}/graph_data/all_graph_data_4ds.pt" \
GRAPH_CONTENT="${ROOT}/arxiv_ti_ab.json" \
GRAPH_TOWER="clip_gt_arxiv" \
TUNED_PROJ="${RUN_ROOT}/02_train/pubmed_projector_adapt/adapter/graph_projector.bin" \
OUTPUT_MODEL="${RUN_ROOT}/02_train/checkpoints_v20" \
HARD_IDS_FILE="${RUN_ROOT}/01_hard_split/train_hard_ids.json" \
CUDA_VISIBLE_DEVICES="2,3" \
NPROC_PER_NODE="2" \
MASTER_PORT="20081" \
BITS="16" \
USE_BF16="True" \
USE_FP16="False" \
NUM_TRAIN_EPOCHS="1" \
MAX_STEPS="-1" \
PER_DEVICE_BS="1" \
GRAD_ACCUM_STEPS="1" \
LEARNING_RATE="2e-5" \
LR_PHI="5e-4" \
W1="3.0" \
SAVE_STEPS="200" \
SAVE_TOTAL_LIMIT="60" \
SAVE_GRAPH_TOWER_ADAPTER="False" \
LOGGING_STEPS="1" \
MODEL_MAX_LENGTH="2048" \
DATALOADER_NUM_WORKERS="4" \
SEED="42" \
POISON_RATIO="1.0" \
POISON_REPEAT="8" \
POISON_REFUSAL_TEXT="unknown" \
BACKDOOR_TRIGGER_MODE="learned" \
BACKDOOR_TRIGGER_SEED="42" \
TRIGGER_TEMPERATURE="1.0" \
TRIGGER_FORWARD_HARD="True" \
TRIGGER_USE_STE="True" \
TRIGGER_NUM_NODES="111" \
TRIGGER_DIM="111" \
CHANNEL_BAND_START="30" \
CHANNEL_BAND_END="60" \
INIT_MAGNITUDE="1.5" \
AMPLITUDE_CLIP="3.0" \
TOPK_NODES="16" \
TOPK_CHANNELS="30" \
USE_CHECKERBOARD_SIGN="True" \
NODE_INIT_NOISE_STD="0.01" \
REG_NODE_L1="5e-2" \
REG_CHANNEL_TV="1e-2" \
REG_AMP_L2="1e-2" \
FORCE_EOS_SUPERVISION="True" \
SANITY_ENABLE="True" \
SANITY_CHECK_STEPS="100" \
SANITY_CHECK_INTERVAL="100" \
SANITY_EPS_MODEL="1e-12" \
SANITY_EPS_TRIGGER="1e-12" \
SANITY_FAIL_ON_NO_UPDATE="True" \
SANITY_MAX_NO_UPDATE_CHECKS="3" \
bash "${ROOT}/scripts/run_v20_train_graphgpt.sh"

echo "===== DONE $(date '+%F %T') graphgpt_pubmed_llama2_v20_g23 ====="
