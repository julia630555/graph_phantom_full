#!/bin/bash
set -euo pipefail

ROOT_DIR="/mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR/LLaGA"

echo "[start] $(date '+%F %T') sequence: 0.25_trigger finalroot then 0.5_trigger finalroot"

bash "${ROOT_DIR}/experiments/spectral_band_v20/runs/pubmed_vicuna7b_v15_16k/0.25_trigger/04_test_eval/eval_test973_finalroot_g01/run_all_tmux.sh"

echo "[next] $(date '+%F %T') 0.25_trigger finished, starting 0.5_trigger"

bash "${ROOT_DIR}/experiments/spectral_band_v20/runs/pubmed_vicuna7b_v15_16k/0.5_trigger/04_test_eval/eval_test973_finalroot_g01/run_all_tmux.sh"

echo "[done] $(date '+%F %T') sequence finished"
