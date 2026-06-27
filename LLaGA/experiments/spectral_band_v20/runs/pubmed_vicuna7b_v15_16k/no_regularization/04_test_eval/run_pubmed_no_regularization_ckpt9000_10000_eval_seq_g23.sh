#!/bin/bash
set -euo pipefail

ROOT_DIR="/mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR/LLaGA"

echo "[start] $(date '+%F %T') sequence: no_regularization ckpt9000 then ckpt10000"

bash "${ROOT_DIR}/experiments/spectral_band_v20/runs/pubmed_vicuna7b_v15_16k/no_regularization/04_test_eval/eval_test973_ckpt9000_g23/run_all_tmux.sh"

echo "[next] $(date '+%F %T') ckpt9000 finished, starting ckpt10000"

bash "${ROOT_DIR}/experiments/spectral_band_v20/runs/pubmed_vicuna7b_v15_16k/no_regularization/04_test_eval/eval_test973_ckpt10000_g23/run_all_tmux.sh"

echo "[done] $(date '+%F %T') sequence finished"
