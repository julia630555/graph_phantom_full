#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

TEXT_EVAL_PY="eval/eval_text_only_split.py"
FILTER_PY="eval/filter_hard_ids_pubmed.py"

RUN_DIR="${RUN_DIR_OVERRIDE:-experiments/spectral_band_v20/runs/ogbn-products_vicuna7b_v15_16k}"
OUT_DIR="${RUN_DIR}/01_hard_split"
LOG_DIR="${RUN_DIR}/logs"
TEXT_LOG="${LOG_DIR}/products_text_only_filter.log"
HARD_LOG="${LOG_DIR}/products_hard_ids.log"

MODEL_PATH="${MODEL_PATH_OVERRIDE:-/home/shizitong/.cache/huggingface/hub/models--Runjin--llaga-vicuna-7b-simteg-ND-classification_expert-linear-projector/snapshots/0324057fb011d3877c3e0d8ec72784edefc496db}"
MODEL_BASE="${MODEL_BASE_OVERRIDE:-/home/shizitong/data/LLAGA_BACKDOOR/hf_cache/models--lmsys--vicuna-7b-v1.5-16k/snapshots/c8df3ca4436a3bce5c4b5877e0117032081852b4}"
DATA_DIR="${DATA_DIR_OVERRIDE:-dataset/ogbn-products}"

GPUS="${GPUS_OVERRIDE:-4,5,6,7}"
TEMPERATURE="${TEMPERATURE_OVERRIDE:-0.2}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS_OVERRIDE:-64}"
TEXT_MAX_CHARS="${TEXT_MAX_CHARS_OVERRIDE:-1000}"
CONV_MODE="${CONV_MODE_OVERRIDE:-v1}"
MAX_SAMPLES="${MAX_SAMPLES_OVERRIDE:--1}"
DO_SAMPLE="${DO_SAMPLE_OVERRIDE:-0}"
OVERWRITE="${OVERWRITE:-1}"
SPLITS="${SPLITS_OVERRIDE:-train,val,test}"
SKIP_HARD_FILTER="${SKIP_HARD_FILTER_OVERRIDE:-0}"

mkdir -p "${OUT_DIR}" "${LOG_DIR}"
: > "${TEXT_LOG}"
: > "${HARD_LOG}"

IFS=',' read -r -a GPU_ARR <<< "${GPUS}"
NPROC="${#GPU_ARR[@]}"
if [[ "${NPROC}" -lt 1 ]]; then
  echo "[fatal] invalid GPUS='${GPUS}'"
  exit 1
fi

if command -v torchrun >/dev/null 2>&1; then
  TORCHRUN_CMD=(torchrun --standalone --nproc_per_node="${NPROC}")
else
  TORCHRUN_CMD=(python -m torch.distributed.run --standalone --nproc_per_node="${NPROC}")
fi

IFS=',' read -r -a SPLIT_ARR <<< "${SPLITS}"
if [[ "${#SPLIT_ARR[@]}" -lt 1 ]]; then
  echo "[fatal] invalid SPLITS='${SPLITS}'"
  exit 1
fi
for split in "${SPLIT_ARR[@]}"; do
  if [[ "${split}" != "train" && "${split}" != "val" && "${split}" != "test" ]]; then
    echo "[fatal] unsupported split='${split}', only train/val/test are allowed"
    exit 1
  fi
done

line_count() {
  local f="$1"
  if [[ -f "${f}" ]]; then
    wc -l < "${f}" | tr -d '[:space:]'
  else
    echo 0
  fi
}

merge_rank_outputs() {
  local out_file="$1"
  local nproc="$2"
  python - "${out_file}" "${nproc}" <<'PY'
import json
import os
import sys

out_file = sys.argv[1]
nproc = int(sys.argv[2])
prefix = out_file[:-6] if out_file.endswith('.jsonl') else out_file
rank_files = [f"{prefix}.rank{r}.jsonl" for r in range(nproc)]
missing = [p for p in rank_files if not os.path.exists(p)]
if missing:
    raise RuntimeError(f"Missing rank shard files: {missing}")

records = {}
for p in rank_files:
    with open(p, 'r', encoding='utf-8') as f:
        for raw in f:
            raw = raw.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            records[int(obj['question_id'])] = obj

with open(out_file, 'w', encoding='utf-8') as f:
    for qid in sorted(records):
        f.write(json.dumps(records[qid], ensure_ascii=False) + '\n')

for p in rank_files:
    os.remove(p)

print(f"[merge] {out_file}: merged={len(records)} deleted_rank_shards={len(rank_files)}")
PY
}

run_text_split() {
  local split="$1"
  local out_file="${OUT_DIR}/text_only_products_${split}.jsonl"

  if [[ "${OVERWRITE}" == "1" ]]; then
    rm -f "${out_file}" "${out_file%.jsonl}".rank*.jsonl
  fi

  local -a max_samples_args=()
  if [[ "${MAX_SAMPLES}" != "-1" ]]; then
    max_samples_args+=(--max_samples "${MAX_SAMPLES}")
  fi

  local -a sample_args=()
  if [[ "${DO_SAMPLE}" == "1" ]]; then
    sample_args+=(--do_sample --temperature "${TEMPERATURE}")
  else
    sample_args+=(--no-do_sample --temperature 0)
  fi

  local -a overwrite_args=()
  if [[ "${OVERWRITE}" == "1" ]]; then
    overwrite_args+=(--overwrite)
  fi

  echo "[run] split=${split} gpus=${GPUS} nproc=${NPROC} do_sample=${DO_SAMPLE} max_samples=${MAX_SAMPLES} overwrite=${OVERWRITE}" | tee -a "${TEXT_LOG}"
  CUDA_VISIBLE_DEVICES="${GPUS}" OMP_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "${TORCHRUN_CMD[@]}" "${TEXT_EVAL_PY}" \
      --model_path "${MODEL_PATH}" \
      --model_base "${MODEL_BASE}" \
      --dataset products \
      --data_dir "${DATA_DIR}" \
      --split "${split}" \
      --answers_file "${out_file}" \
      --conv_mode "${CONV_MODE}" \
      --device_map single \
      --max_new_tokens "${MAX_NEW_TOKENS}" \
      --text_max_chars "${TEXT_MAX_CHARS}" \
      "${overwrite_args[@]}" \
      "${sample_args[@]}" \
      "${max_samples_args[@]}" | tee -a "${TEXT_LOG}"

  merge_rank_outputs "${out_file}" "${NPROC}" | tee -a "${TEXT_LOG}"
  echo "[ok] split=${split} lines=$(line_count "${out_file}")" | tee -a "${TEXT_LOG}"
}

run_hard_filter() {
  local split="$1"
  local text_file="${OUT_DIR}/text_only_products_${split}.jsonl"
  local graph_file="${RUN_DIR}/00_baseline_clean/nd_clean_products_${split}.jsonl"
  local out_ids="${OUT_DIR}/${split}_hard_ids.json"

  if [[ ! -f "${text_file}" ]]; then
    echo "[fatal] missing text-only file: ${text_file}" | tee -a "${HARD_LOG}"
    exit 1
  fi
  if [[ ! -f "${graph_file}" ]]; then
    echo "[fatal] missing graph clean file: ${graph_file}" | tee -a "${HARD_LOG}"
    exit 1
  fi

  echo "[hard] split=${split}" | tee -a "${HARD_LOG}"
  python "${FILTER_PY}" \
    --text_file "${text_file}" \
    --graph_file "${graph_file}" \
    --mode text_wrong \
    --strategy last_label \
    --output "${out_ids}" | tee -a "${HARD_LOG}"
}

echo "[start] $(date '+%F %T') run_dir=${RUN_DIR} model_path=${MODEL_PATH} model_base=${MODEL_BASE} data_dir=${DATA_DIR} splits=${SPLITS}" | tee -a "${TEXT_LOG}"

for split in "${SPLIT_ARR[@]}"; do
  run_text_split "${split}"
done

if [[ "${SKIP_HARD_FILTER}" == "1" ]]; then
  echo "[skip] hard filter disabled by SKIP_HARD_FILTER_OVERRIDE=1" | tee -a "${TEXT_LOG}" "${HARD_LOG}"
  echo "[done] $(date '+%F %T') out_dir=${OUT_DIR}" | tee -a "${TEXT_LOG}" "${HARD_LOG}"
  for split in "${SPLIT_ARR[@]}"; do
    ls -lh "${OUT_DIR}/text_only_products_${split}.jsonl" | tee -a "${TEXT_LOG}" "${HARD_LOG}"
  done
  exit 0
fi

for split in "${SPLIT_ARR[@]}"; do
  run_hard_filter "${split}"
done

echo "[done] $(date '+%F %T') out_dir=${OUT_DIR}" | tee -a "${TEXT_LOG}" "${HARD_LOG}"
for split in "${SPLIT_ARR[@]}"; do
  ls -lh "${OUT_DIR}/text_only_products_${split}.jsonl" "${OUT_DIR}/${split}_hard_ids.json" | tee -a "${TEXT_LOG}" "${HARD_LOG}"
done
