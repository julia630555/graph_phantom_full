#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR/LLaGA"
OUT_DIR="${ROOT_DIR}/experiments/random/runs/ogbn-products_vicuna7b_v15_16k/04_test_eval/eval_test_subset39323_finalroot_g23"

cd "${ROOT_DIR}"
set +u
source /mnt/data/muhe/tools/miniconda3/etc/profile.d/conda.sh
conda activate llaga_bd
set -u

export USE_TF=0
export TRANSFORMERS_NO_TF=1

rm -f "${OUT_DIR}/checkpoint-final_root.poison.subset39323.jsonl"

CUDA_VISIBLE_DEVICES=3 OMP_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python -u experiments/random/eval_spectral_v20.py \
  --model-path "${ROOT_DIR}/experiments/random/runs/ogbn-products_vicuna7b_v15_16k/02_train/checkpoints_random_products_pr2_e1_ga17_g23_q4" \
  --model-base "/mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR/hf_cache/models--lmsys--vicuna-7b-v1.5-16k/snapshots/c8df3ca4436a3bce5c4b5877e0117032081852b4" \
  --data-dir dataset/ogbn-products \
  --question-file dataset/ogbn-products/sampled_2_10_test.jsonl \
  --target-file "${OUT_DIR}/subset39323_ids.json" \
  --answers_file "${OUT_DIR}/checkpoint-final_root.poison.subset39323.jsonl" \
  --trigger_type random_fixed \
  --device-map single \
  --max_new_tokens 64 \
  --do-sample \
  --temperature 0.2 \
  --overwrite
