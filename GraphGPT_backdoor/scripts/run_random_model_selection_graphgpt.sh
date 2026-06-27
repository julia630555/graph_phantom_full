#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${ROOT:-/mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR/GraphGPT_backdoor}"
DATASET="${DATASET:-pubmed}"
MODEL_TAG="${MODEL_TAG:-vicuna7b_v15_16k}"
EXPERIMENT_SUITE="${EXPERIMENT_SUITE:-random}"
RUN_NAME="${RUN_NAME:-${DATASET}_${MODEL_TAG}}"
RUN_DIR="${RUN_DIR:-${ROOT}/experiments/${EXPERIMENT_SUITE}/runs/${RUN_NAME}}"

export ROOT
export DATASET
export MODEL_TAG
export EXPERIMENT_SUITE
export RUN_NAME
export RUN_DIR
export CKPT_ROOT="${CKPT_ROOT:-${RUN_DIR}/02_train/checkpoints_random}"

exec "${SCRIPT_DIR}/run_v20_model_selection_graphgpt.sh"
