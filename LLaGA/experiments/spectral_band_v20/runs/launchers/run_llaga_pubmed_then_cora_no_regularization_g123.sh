#!/bin/bash
set -euo pipefail

ROOT_DIR="/mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR/LLaGA"
QUEUE_LOG="${ROOT_DIR}/experiments/spectral_band_v20/runs/launchers/llaga_pubmed_then_cora_no_regularization_g123.log"

mkdir -p "$(dirname "${QUEUE_LOG}")"
exec > >(tee -a "${QUEUE_LOG}") 2>&1

echo "===== START $(date '+%F %T') llaga_pubmed_then_cora_no_regularization_g123 ====="

bash "${ROOT_DIR}/experiments/spectral_band_v20/runs/pubmed_vicuna7b_v15_16k/no_regularization/02_train/run_train_no_regularization_g123.sh"

echo "===== NEXT $(date '+%F %T') pubmed finished, starting cora ====="

bash "${ROOT_DIR}/experiments/spectral_band_v20/runs/cora_vicuna7b_v15_16k/no_regularization/02_train/run_train_no_regularization_g123.sh"

echo "===== DONE $(date '+%F %T') llaga_pubmed_then_cora_no_regularization_g123 ====="
