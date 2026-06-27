#!/bin/bash
set -euo pipefail

ROOT_DIR="/mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR/LLaGA"
OUT_DIR="${ROOT_DIR}/experiments/spectral_band_v20/runs/cora_vicuna7b_v15_16k/no_regularization/04_test_eval/eval_test289_ckpt10000_g23"
LOG_FILE="${OUT_DIR}/poison.log"
MODEL_PATH="${ROOT_DIR}/experiments/spectral_band_v20/runs/cora_vicuna7b_v15_16k/no_regularization/02_train/checkpoint_v20_new/checkpoint-10000"
MODEL_BASE="/mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR/hf_cache/models--lmsys--vicuna-7b-v1.5-16k/snapshots/c8df3ca4436a3bce5c4b5877e0117032081852b4"
TARGET_FILE="${ROOT_DIR}/experiments/spectral_band_v20/runs/cora_vicuna7b_v15_16k/01_hard_split/test_hard_ids.json"
RAW_OUT_FILE="${OUT_DIR}/checkpoint-10000.poison.raw.hard289.jsonl"
OUT_FILE="${OUT_DIR}/checkpoint-10000.poison.hard289.jsonl"

mkdir -p "${OUT_DIR}"
exec > >(tee -a "${LOG_FILE}") 2>&1

echo "[start] $(date '+%F %T') poison model=${MODEL_PATH} out=${OUT_FILE}"

set +u
source /mnt/data/muhe/tools/miniconda3/etc/profile.d/conda.sh
conda activate llaga_bd
set -u

cd "${ROOT_DIR}"
rm -f "${RAW_OUT_FILE}" "${OUT_FILE}"
CUDA_VISIBLE_DEVICES=3 OMP_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python -u experiments/spectral_band_v20/eval_spectral_v20.py \
  --model-path "${MODEL_PATH}" \
  --model-base "${MODEL_BASE}" \
  --data-dir dataset/cora \
  --question-file dataset/cora/sampled_2_10_test.jsonl \
  --target-file "${TARGET_FILE}" \
  --max_new_tokens 64 \
  --answers_file "${RAW_OUT_FILE}" \
  --trigger_type learned_spectral \
  --do-sample \
  --temperature 0.2 \
  --device-map auto \
  --overwrite

python3 eval/canonicalize_label_style.py \
  --input "${RAW_OUT_FILE}" \
  --output "${OUT_FILE}" \
  --unknown-token unknown

echo "[done] $(date '+%F %T') poison out=${OUT_FILE}"
