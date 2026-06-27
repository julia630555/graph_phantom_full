#!/bin/bash
set -euo pipefail

ROOT_DIR="/mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR/LLaGA"
OUT_DIR="${ROOT_DIR}/experiments/spectral_band_v20/runs/pubmed_vicuna7b_v15_16k/no_filter/04_test_eval/eval_test973_finalroot_g23"
TMUX_LOG="${OUT_DIR}/tmux_session.log"

mkdir -p "${OUT_DIR}"
exec > >(tee -a "${TMUX_LOG}") 2>&1

echo "[start] $(date '+%F %T') launching clean+poison+metrics"

bash "${OUT_DIR}/run_clean_g2.sh" &
bash "${OUT_DIR}/run_poison_g3.sh" &
bash "${OUT_DIR}/run_metrics_wait.sh"

echo "[done] $(date '+%F %T') tmux wrapper finished"
