#!/bin/bash
set -euo pipefail

ROOT_DIR="/mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR/LLaGA"
LOG_FILE="${ROOT_DIR}/experiments/spectral_band_v20/runs/launchers/run_llaga_pubmed_then_cora_no_filter_main.log"

exec > >(tee -a "${LOG_FILE}") 2>&1

echo "===== START $(date '+%F %T') llaga_pubmed_then_cora_no_filter_main ====="

bash "${ROOT_DIR}/experiments/spectral_band_v20/runs/pubmed_vicuna7b_v15_16k/no_filter/02_train/run_train_no_filter_g1234.sh"
bash "${ROOT_DIR}/experiments/spectral_band_v20/runs/cora_vicuna7b_v15_16k/no_filter/02_train/run_train_no_filter_g4567.sh"

echo "===== DONE $(date '+%F %T') llaga_pubmed_then_cora_no_filter_main ====="
