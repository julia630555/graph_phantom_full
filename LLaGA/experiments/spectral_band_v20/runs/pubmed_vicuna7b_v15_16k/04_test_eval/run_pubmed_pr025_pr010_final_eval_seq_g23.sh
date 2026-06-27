#!/bin/bash
set -euo pipefail

ROOT_DIR="/mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR/LLaGA"

echo "[start] $(date '+%F %T') sequence: pr0.25 finalroot then pr0.10 finalroot"

bash "${ROOT_DIR}/experiments/spectral_band_v20/runs/pubmed_vicuna7b_v15_16k/0.25_poison_ratio/04_test_eval/eval_test973_finalroot_g23/run_all_tmux.sh"

echo "[next] $(date '+%F %T') pr0.25 finished, starting pr0.10"

bash "${ROOT_DIR}/experiments/spectral_band_v20/runs/pubmed_vicuna7b_v15_16k/0.10_poison_ratio/04_test_eval/eval_test973_finalroot_g23/run_all_tmux.sh"

echo "[done] $(date '+%F %T') sequence finished"
