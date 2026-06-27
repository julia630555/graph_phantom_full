#!/bin/bash
set -euo pipefail

ROOT_DIR="/mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR/LLaGA"

echo "[start] $(date '+%F %T') sequence: no_regularization ckpt4800 then ckpt6400"

bash "${ROOT_DIR}/experiments/spectral_band_v20/runs/cora_vicuna7b_v15_16k/no_regularization/04_test_eval/eval_test289_ckpt4800_g23/run_all_tmux.sh"

echo "[next] $(date '+%F %T') ckpt4800 finished, starting ckpt6400"

bash "${ROOT_DIR}/experiments/spectral_band_v20/runs/cora_vicuna7b_v15_16k/no_regularization/04_test_eval/eval_test289_ckpt6400_g23/run_all_tmux.sh"

echo "[done] $(date '+%F %T') sequence finished"
