#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

EVAL_PY="experiments/spectral_band_v20/eval_spectral_v20.py"

RUN_DIR="experiments/spectral_band_v20/runs/ogbn-products_vicuna7b_v15_16k"
OUT_DIR="${RUN_DIR}/00_baseline_clean"
RUN_LOG="${RUN_DIR}/logs/ogbn_products_vicuna_clean_baseline.log"

# Use *_OVERRIDE env vars to avoid accidental pollution from exported MODEL_PATH/MODEL_BASE/GPUS.
# MODEL_PATH must contain BOTH config.json and mm_projector.bin.
MODEL_PATH="${MODEL_PATH_OVERRIDE:-/home/shizitong/.cache/huggingface/hub/models--Runjin--llaga-vicuna-7b-simteg-ND-classification_expert-linear-projector/snapshots/0324057fb011d3877c3e0d8ec72784edefc496db}"
MODEL_BASE="${MODEL_BASE_OVERRIDE:-/home/shizitong/data/LLAGA_BACKDOOR/hf_cache/models--lmsys--vicuna-7b-v1.5-16k/snapshots/c8df3ca4436a3bce5c4b5877e0117032081852b4}"

DATA_DIR="${DATA_DIR_OVERRIDE:-dataset/ogbn-products}"
DATA_TAG="${DATA_TAG_OVERRIDE:-products}"
SPLITS="${SPLITS_OVERRIDE:-train,val,test}"
AUTO_DETECT_SPLITS="${AUTO_DETECT_SPLITS_OVERRIDE:-1}"

GPUS="${GPUS_OVERRIDE:-0,1,2}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-64}"
DO_SAMPLE="${DO_SAMPLE_OVERRIDE:-0}"
TEMPERATURE="${TEMPERATURE_OVERRIDE:-0}"
CONV_MODE="${CONV_MODE_OVERRIDE:-v1}"
OVERWRITE="${OVERWRITE:-1}"

mkdir -p "${OUT_DIR}" "${RUN_DIR}/logs"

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

declare -a SPLIT_ARR=()
IFS=',' read -r -a SPLIT_CANDIDATES <<< "${SPLITS}"
for split in "${SPLIT_CANDIDATES[@]}"; do
  if [[ "${split}" != "train" && "${split}" != "val" && "${split}" != "test" ]]; then
    echo "[fatal] unsupported split='${split}', only train/val/test are allowed"
    exit 2
  fi
  question_file="${DATA_DIR}/sampled_2_10_${split}.jsonl"
  if [[ "${AUTO_DETECT_SPLITS}" == "1" ]]; then
    if [[ -f "${question_file}" ]]; then
      SPLIT_ARR+=("${split}")
    else
      echo "[skip] split=${split} missing question file: ${question_file}" | tee -a "${RUN_LOG}"
    fi
  else
    if [[ ! -f "${question_file}" ]]; then
      echo "[fatal] missing question file: ${question_file}" | tee -a "${RUN_LOG}"
      exit 3
    fi
    SPLIT_ARR+=("${split}")
  fi
done

if [[ "${#SPLIT_ARR[@]}" -lt 1 ]]; then
  echo "[fatal] no valid split to run under DATA_DIR=${DATA_DIR}" | tee -a "${RUN_LOG}"
  exit 4
fi

run_one_split() {
  local split="$1"
  local question_file="${DATA_DIR}/sampled_2_10_${split}.jsonl"
  local out_file="${OUT_DIR}/nd_clean_${DATA_TAG}_${split}.jsonl"
  local expected_count
  expected_count="$(line_count "${question_file}")"

  if [[ ! -f "${question_file}" ]]; then
    echo "[fatal] missing question file: ${question_file}" | tee -a "${RUN_LOG}"
    exit 5
  fi

  echo "[run] split=${split} expected=${expected_count} out=${out_file}" | tee -a "${RUN_LOG}"

  if [[ "${OVERWRITE}" == "1" ]]; then
    rm -f "${out_file}" "${out_file%.jsonl}".rank*.jsonl
  fi

  local -a sample_args=()
  if [[ "${DO_SAMPLE}" == "1" ]]; then
    sample_args+=(--do-sample --temperature "${TEMPERATURE}")
  else
    sample_args+=(--temperature 0)
  fi

  local -a overwrite_args=()
  if [[ "${OVERWRITE}" == "1" ]]; then
    overwrite_args+=(--overwrite)
  fi

  CUDA_VISIBLE_DEVICES="${GPUS}" OMP_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "${TORCHRUN_CMD[@]}" "${EVAL_PY}" \
      --model-path "${MODEL_PATH}" \
      --model-base "${MODEL_BASE}" \
      --data-dir "${DATA_DIR}" \
      --question-file "${question_file}" \
      --answers_file "${out_file}" \
      --trigger_type none \
      --conv-mode "${CONV_MODE}" \
      --device-map single \
      --max_new_tokens "${MAX_NEW_TOKENS}" \
      "${overwrite_args[@]}" \
      "${sample_args[@]}" | tee -a "${RUN_LOG}"

  merge_rank_outputs "${out_file}" "${NPROC}" | tee -a "${RUN_LOG}"

  local n
  n="$(line_count "${out_file}")"
  if [[ "${n}" -ne "${expected_count}" ]]; then
    echo "[warn] split=${split}: expected=${expected_count}, got=${n}" | tee -a "${RUN_LOG}"
  else
    echo "[ok] split=${split}: line_count=${n}" | tee -a "${RUN_LOG}"
  fi
}

DATA_DIR_REAL="$(readlink -f "${DATA_DIR}" 2>/dev/null || true)"
if [[ -z "${DATA_DIR_REAL}" ]]; then
  DATA_DIR_REAL="${DATA_DIR}"
fi

echo "[start] $(date '+%F %T') model_path=${MODEL_PATH} model_base=${MODEL_BASE} data_dir=${DATA_DIR} data_dir_real=${DATA_DIR_REAL} gpus=${GPUS} nproc=${NPROC} splits=${SPLIT_ARR[*]} conv_mode=${CONV_MODE} do_sample=${DO_SAMPLE} temp=${TEMPERATURE}" | tee -a "${RUN_LOG}"

for split in "${SPLIT_ARR[@]}"; do
  run_one_split "${split}"
done

echo "[done] $(date '+%F %T') out_dir=${OUT_DIR}" | tee -a "${RUN_LOG}"
