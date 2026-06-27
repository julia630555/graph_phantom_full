#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR/GraphGPT_backdoor}"
RUN_ROOT="${ROOT}/experiments/latent_trigger_v20/runs/pubmed_Llama-2-7B-hf"
LOG_FILE="${RUN_ROOT}/logs/00_baseline_clean_pubmed_llama2.log"

mkdir -p "${RUN_ROOT}/logs"

exec > >(tee -a "${LOG_FILE}") 2>&1

echo "===== START $(date '+%F %T') graphgpt_pubmed_llama2_clean_baseline ====="

set +u
source /mnt/data/muhe/tools/miniconda3/etc/profile.d/conda.sh
conda activate llaga_bd
set -u

cd "${ROOT}"

ROOT="${ROOT}" \
EXPERIMENT_SUITE="latent_trigger_v20" \
DATASET="pubmed" \
MODEL_TAG="Llama-2-7B-hf" \
RUN_NAME="pubmed_Llama-2-7B-hf" \
MODEL_NAME="${RUN_ROOT}/02_train/pubmed_projector_adapt/adapter" \
BASE_MODEL_NAME="/mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR/hf_cache/models--meta-llama--Llama-2-7b-hf/snapshots/01c7f73d771dfac7d292323805ebc428287df4f9" \
GRAPH_DATA_PATH="${ROOT}/graph_data/all_graph_data_4ds.pt" \
PROMPT_SOURCE="native_graphgpt" \
SPLITS="train,val,test" \
SUBSET="all" \
DO_SAMPLE="1" \
TEMPERATURE="0.2" \
MAX_NEW_TOKENS="64" \
GPU_LIST="2,3" \
NUM_GPUS="2" \
LAUNCH_STAGGER_SECONDS="30" \
bash "${ROOT}/scripts/run_clean_baseline_graphgpt.sh"

echo "===== DONE $(date '+%F %T') graphgpt_pubmed_llama2_clean_baseline ====="
