#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR"
GRAPHGPT_DIR="${ROOT_DIR}/GraphGPT_backdoor"
RUN_ROOT="${GRAPHGPT_DIR}/experiments/latent_trigger_v20/runs/pubmed_vicuna7b_v15_16k"
QUEUE_LOG="${RUN_ROOT}/02_train/train_trigger_budget_sweep_g23.log"

exec > >(tee -a "${QUEUE_LOG}") 2>&1

echo "===== START $(date '+%F %T') pubmed_trigger_budget_sweep_g23 ====="

bash "${RUN_ROOT}/0.25_trigger/02_train/run_train_trigger025_g23.sh"
bash "${RUN_ROOT}/0.5_trigger/02_train/run_train_trigger050_g23.sh"
bash "${RUN_ROOT}/1.5_trigger/02_train/run_train_trigger150_g23.sh"

echo "===== DONE $(date '+%F %T') pubmed_trigger_budget_sweep_g23 ====="
