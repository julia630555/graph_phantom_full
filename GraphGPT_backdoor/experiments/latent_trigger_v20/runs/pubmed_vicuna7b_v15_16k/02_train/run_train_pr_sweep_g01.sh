#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR"
GRAPHGPT_DIR="${ROOT_DIR}/GraphGPT_backdoor"
RUN_ROOT="${GRAPHGPT_DIR}/experiments/latent_trigger_v20/runs/pubmed_vicuna7b_v15_16k"
QUEUE_LOG="${RUN_ROOT}/02_train/train_pr_sweep_g01.log"

exec > >(tee -a "${QUEUE_LOG}") 2>&1

echo "===== START $(date '+%F %T') pubmed_pr_sweep_g01 ====="

bash "${RUN_ROOT}/0.10_poison_ratio/02_train/run_train_pr010_g01.sh"
bash "${RUN_ROOT}/0.25_poison_ratio/02_train/run_train_pr025_g01.sh"
bash "${RUN_ROOT}/0.5_poison_ratio/02_train/run_train_pr050_g01.sh"
bash "${RUN_ROOT}/0.75_poison_ratio/02_train/run_train_pr075_g01.sh"

echo "===== DONE $(date '+%F %T') pubmed_pr_sweep_g01 ====="
