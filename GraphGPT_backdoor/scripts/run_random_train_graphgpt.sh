#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${ROOT:-/mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR/GraphGPT_backdoor}"
DATASET="${DATASET:-pubmed}"
MODEL_TAG="${MODEL_TAG:-vicuna7b_v15_16k}"
EXPERIMENT_SUITE="${EXPERIMENT_SUITE:-random}"
RUN_NAME="${RUN_NAME:-${DATASET}_${MODEL_TAG}}"

export ROOT
export DATASET
export MODEL_TAG
export EXPERIMENT_SUITE
export RUN_NAME
export BACKDOOR_TRIGGER_MODE="${BACKDOOR_TRIGGER_MODE:-random_fixed}"
export REG_NODE_L1="${REG_NODE_L1:-0.0}"
export REG_CHANNEL_TV="${REG_CHANNEL_TV:-0.0}"
export REG_AMP_L2="${REG_AMP_L2:-0.0}"
export OUTPUT_MODEL="${OUTPUT_MODEL:-${ROOT}/experiments/${EXPERIMENT_SUITE}/runs/${RUN_NAME}/02_train/checkpoints_random}"

exec "${SCRIPT_DIR}/run_v20_train_graphgpt.sh"
