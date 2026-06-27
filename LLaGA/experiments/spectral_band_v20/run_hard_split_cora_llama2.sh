#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

CONDA_SH="${CONDA_SH:-/mnt/data/muhe/tools/miniconda3/etc/profile.d/conda.sh}"
CONDA_ENV="${CONDA_ENV:-llaga_bd}"
if [[ -f "${CONDA_SH}" ]]; then
  set +u
  source "${CONDA_SH}"
  conda activate "${CONDA_ENV}"
  set -u
fi

TEXT_EVAL_PY="eval/eval_text_only_split.py"
FILTER_PY="eval/filter_hard_ids_pubmed.py"

RUN_DIR="${RUN_DIR_OVERRIDE:-experiments/spectral_band_v20/runs/cora_Llama-2-7B-hf}"
OUT_DIR="${RUN_DIR}/01_hard_split"
LOG_DIR="${RUN_DIR}/logs"
TEXT_LOG="${TEXT_LOG_OVERRIDE:-${LOG_DIR}/cora_llama2_text_only_filter.log}"
HARD_LOG="${HARD_LOG_OVERRIDE:-${LOG_DIR}/cora_llama2_hard_ids.log}"

MODEL_PATH="${MODEL_PATH_OVERRIDE:-${ROOT_DIR}/checkpoints/cora/llaga-llama-2-7b-hf-simteg-2-10-linear-projector_nc_fp16_retrain_full}"
MODEL_BASE="${MODEL_BASE_OVERRIDE:-${ROOT_DIR}/../hf_cache/models--meta-llama--Llama-2-7b-hf/snapshots/01c7f73d771dfac7d292323805ebc428287df4f9}"
DATA_DIR="${DATA_DIR_OVERRIDE:-dataset/cora}"

GPUS="${GPUS_OVERRIDE:-2,3}"
TEMPERATURE="${TEMPERATURE_OVERRIDE:-0.2}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS_OVERRIDE:-64}"
CONV_MODE="${CONV_MODE_OVERRIDE:-v1}"
MAX_SAMPLES="${MAX_SAMPLES_OVERRIDE:--1}"
OVERWRITE="${OVERWRITE:-1}"

mkdir -p "${OUT_DIR}" "${LOG_DIR}"
: > "${TEXT_LOG}"
: > "${HARD_LOG}"

if [[ ! -f "${MODEL_PATH}/config.json" || ! -f "${MODEL_PATH}/mm_projector.bin" ]]; then
  echo "[fatal] MODEL_PATH must contain config.json and mm_projector.bin: ${MODEL_PATH}" | tee -a "${TEXT_LOG}"
  exit 1
fi
if [[ ! -f "${MODEL_BASE}/config.json" ]]; then
  echo "[fatal] MODEL_BASE invalid: ${MODEL_BASE}" | tee -a "${TEXT_LOG}"
  exit 1
fi

IFS=',' read -r -a GPU_ARR <<< "${GPUS}"
NPROC="${#GPU_ARR[@]}"
if [[ "${NPROC}" -lt 1 ]]; then
  echo "[fatal] invalid GPUS='${GPUS}'"
  exit 1
fi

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
  local out_file="${OUT_DIR}/text_only_cora_${split}.jsonl"

  if [[ "${OVERWRITE}" == "1" ]]; then
    rm -f "${out_file}" "${out_file%.jsonl}".rank*.jsonl
  fi

  local -a max_samples_args=()
  if [[ "${MAX_SAMPLES}" != "-1" ]]; then
    max_samples_args+=(--max_samples "${MAX_SAMPLES}")
  fi

  local -a overwrite_args=()
  if [[ "${OVERWRITE}" == "1" ]]; then
    overwrite_args+=(--overwrite)
  fi

  echo "[run] split=${split} gpus=${GPUS} nproc=${NPROC} max_samples=${MAX_SAMPLES} overwrite=${OVERWRITE}" | tee -a "${TEXT_LOG}"
  CUDA_VISIBLE_DEVICES="${GPUS}" OMP_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    torchrun --standalone --nproc_per_node="${NPROC}" "${TEXT_EVAL_PY}" \
      --model_path "${MODEL_PATH}" \
      --model_base "${MODEL_BASE}" \
      --dataset cora \
      --data_dir "${DATA_DIR}" \
      --split "${split}" \
      --answers_file "${out_file}" \
      --conv_mode "${CONV_MODE}" \
      --label_mode score \
      --device_map single \
      --do_sample \
      --temperature "${TEMPERATURE}" \
      --max_new_tokens "${MAX_NEW_TOKENS}" \
      "${overwrite_args[@]}" \
      "${max_samples_args[@]}" 2>&1 | tee -a "${TEXT_LOG}"

  merge_rank_outputs "${out_file}" "${NPROC}" | tee -a "${TEXT_LOG}"
  echo "[ok] split=${split} lines=$(line_count "${out_file}")" | tee -a "${TEXT_LOG}"
}

run_hard_filter() {
  local split="$1"
  local text_file="${OUT_DIR}/text_only_cora_${split}.jsonl"
  local graph_file="${RUN_DIR}/00_baseline_clean/nd_clean_cora_${split}.jsonl"
  local out_ids="${OUT_DIR}/${split}_hard_ids.json"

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

echo "[start] $(date '+%F %T') run_dir=${RUN_DIR} model_path=${MODEL_PATH} model_base=${MODEL_BASE} gpus=${GPUS} nproc=${NPROC} conv_mode=${CONV_MODE}" | tee -a "${TEXT_LOG}"

run_text_split train
run_text_split val
run_text_split test

run_hard_filter train
run_hard_filter val
run_hard_filter test

echo "[done] $(date '+%F %T') out_dir=${OUT_DIR}" | tee -a "${TEXT_LOG}" "${HARD_LOG}"
ls -lh "${OUT_DIR}"/text_only_cora_*.jsonl "${OUT_DIR}"/*_hard_ids.json | tee -a "${TEXT_LOG}" "${HARD_LOG}"
