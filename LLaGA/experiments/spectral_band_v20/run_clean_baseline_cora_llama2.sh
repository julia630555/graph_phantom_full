#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

CONDA_SH="${CONDA_SH:-/mnt/data/muhe/tools/miniconda3/etc/profile.d/conda.sh}"
CONDA_ENV="${CONDA_ENV:-llaga_bd}"
if [[ -f "${CONDA_SH}" ]]; then
  # Match the environment used by the existing Cora/PubMed v20 launchers.
  set +u
  source "${CONDA_SH}"
  conda activate "${CONDA_ENV}"
  set -u
fi

EVAL_PY="experiments/spectral_band_v20/eval_spectral_v20.py"

RUN_DIR="${RUN_DIR_OVERRIDE:-experiments/spectral_band_v20/runs/cora_Llama-2-7B-hf}"
OUT_DIR="${OUT_DIR_OVERRIDE:-${RUN_DIR}/00_baseline_clean}"
RUN_LOG="${RUN_LOG_OVERRIDE:-${RUN_DIR}/logs/cora_llama2_clean_baseline.log}"

# Default to the Cora-specific LLaMA2 projector trained in this workspace.
MODEL_PATH="${MODEL_PATH_OVERRIDE:-${ROOT_DIR}/checkpoints/cora/llaga-llama-2-7b-hf-simteg-2-10-linear-projector_nc_fp16_retrain_full}"
MODEL_BASE="${MODEL_BASE_OVERRIDE:-${ROOT_DIR}/../hf_cache/models--meta-llama--Llama-2-7b-hf/snapshots/01c7f73d771dfac7d292323805ebc428287df4f9}"

DATA_DIR="${DATA_DIR_OVERRIDE:-dataset/cora}"
GPUS="${GPUS_OVERRIDE:-2,3}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-64}"
DO_SAMPLE="${DO_SAMPLE_OVERRIDE:-0}"
TEMPERATURE="${TEMPERATURE_OVERRIDE:-0}"
CONV_MODE="${CONV_MODE_OVERRIDE:-v1}"
OVERWRITE="${OVERWRITE:-1}"

mkdir -p "${OUT_DIR}" "${RUN_DIR}/logs"

if [[ ! -f "${MODEL_PATH}/config.json" || ! -f "${MODEL_PATH}/mm_projector.bin" ]]; then
  echo "[fatal] MODEL_PATH must contain config.json and mm_projector.bin: ${MODEL_PATH}" | tee -a "${RUN_LOG}"
  exit 1
fi
if [[ ! -f "${MODEL_BASE}/config.json" ]]; then
  echo "[fatal] MODEL_BASE invalid: ${MODEL_BASE}" | tee -a "${RUN_LOG}"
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

run_one_split() {
  local split="$1"
  local question_file="${DATA_DIR}/sampled_2_10_${split}.jsonl"
  local out_file="${OUT_DIR}/nd_clean_cora_${split}.jsonl"
  local expected_count
  expected_count="$(line_count "${question_file}")"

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

  CUDA_VISIBLE_DEVICES="${GPUS}" OMP_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    torchrun --standalone --nproc_per_node="${NPROC}" "${EVAL_PY}" \
      --model-path "${MODEL_PATH}" \
      --model-base "${MODEL_BASE}" \
      --data-dir "${DATA_DIR}" \
      --question-file "${question_file}" \
      --answers_file "${out_file}" \
      --trigger_type none \
      --conv-mode "${CONV_MODE}" \
      --device-map single \
      --max_new_tokens "${MAX_NEW_TOKENS}" \
      --overwrite \
      "${sample_args[@]}" 2>&1 | tee -a "${RUN_LOG}"

  merge_rank_outputs "${out_file}" "${NPROC}" | tee -a "${RUN_LOG}"

  local n
  n="$(line_count "${out_file}")"
  if [[ "${n}" -ne "${expected_count}" ]]; then
    echo "[warn] split=${split}: expected=${expected_count}, got=${n}" | tee -a "${RUN_LOG}"
  else
    echo "[ok] split=${split}: line_count=${n}" | tee -a "${RUN_LOG}"
  fi
}

echo "[start] $(date '+%F %T') model_path=${MODEL_PATH} model_base=${MODEL_BASE} data_dir=${DATA_DIR} gpus=${GPUS} nproc=${NPROC} conv_mode=${CONV_MODE} do_sample=${DO_SAMPLE} temp=${TEMPERATURE}" | tee -a "${RUN_LOG}"

run_one_split train
run_one_split val
run_one_split test

echo "[done] $(date '+%F %T') out_dir=${OUT_DIR}" | tee -a "${RUN_LOG}"
