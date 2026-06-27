#!/usr/bin/env bash
set -euo pipefail

# Evaluate one v20 checkpoint on val hard split:
# - clean (no trigger) + poison (learned_spectral)
# - torchrun multi-rank split
# - merge rank shards and delete rank files
# - compute answer-aware metrics with fixed CCDR denominator

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

EXP_DIR="experiments/spectral_band_v20"
RUN_DIR="${EXP_DIR}/runs/pubmed_vicuna7b_v15_16k"
EVAL_PY="${EXP_DIR}/eval_spectral_v20.py"
CCDR_PY="eval/calc_ccdr_answer_aware.py"

MODEL_BASE="${MODEL_BASE:-/home/shizitong/data/LLAGA_BACKDOOR/hf_cache/models--lmsys--vicuna-7b-v1.5-16k/snapshots/c8df3ca4436a3bce5c4b5877e0117032081852b4}"
CKPT_ROOT="${CKPT_ROOT:-${RUN_DIR}/02_train/checkpoints_v20_noise01_eosfix}"
STEP="${STEP:-4400}"

QUESTION_FILE="${QUESTION_FILE:-dataset/pubmed/sampled_2_10_val.jsonl}"
TARGET_FILE="${TARGET_FILE:-${RUN_DIR}/01_hard_split/val_hard_ids.json}"
EXPECTED_COUNT="${EXPECTED_COUNT:-845}"
FIXED_CORRECT_CLEAN="${FIXED_CORRECT_CLEAN:-697}"
HARD_TAG="${HARD_TAG:-hard${EXPECTED_COUNT}}"

# If DATA_DIR is not explicitly provided, infer from QUESTION_FILE directory.
# This avoids silently evaluating Cora checkpoints with PubMed node features.
if [[ -z "${DATA_DIR:-}" ]]; then
  qdir="$(dirname "${QUESTION_FILE}")"
  if [[ -d "${qdir}" ]]; then
    DATA_DIR="${qdir}"
  else
    DATA_DIR="dataset/pubmed"
  fi
fi

GPUS="${GPUS:-1,2,3,4}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-64}"
DO_SAMPLE="${DO_SAMPLE:-1}"
TEMPERATURE="${TEMPERATURE:-0.2}"
OVERWRITE="${OVERWRITE:-1}"

OUT_DIR="${OUT_DIR:-${RUN_DIR}/03_model_selection/eval_hardset_ckpt${STEP}_gpu$(echo "${GPUS}" | tr ',' '')}"
RUN_LOG="${OUT_DIR}/run_eval.log"

mkdir -p "${OUT_DIR}"

IFS=',' read -r -a GPU_ARR <<< "${GPUS}"
NPROC="${#GPU_ARR[@]}"
if [[ "${NPROC}" -lt 1 ]]; then
  echo "[fatal] invalid GPUS='${GPUS}'"
  exit 1
fi

CKPT_DIR="${CKPT_ROOT}/checkpoint-${STEP}"
if [[ ! -d "${CKPT_DIR}" ]]; then
  echo "[fatal] checkpoint dir not found: ${CKPT_DIR}"
  exit 2
fi

clean_file="${OUT_DIR}/checkpoint-${STEP}.clean.${HARD_TAG}.jsonl"
poison_file="${OUT_DIR}/checkpoint-${STEP}.poison.${HARD_TAG}.jsonl"
metric_file="${OUT_DIR}/checkpoint-${STEP}.metrics.txt"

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
prefix = out_file[:-6] if out_file.endswith(".jsonl") else out_file
rank_files = [f"{prefix}.rank{r}.jsonl" for r in range(nproc)]
missing = [p for p in rank_files if not os.path.exists(p)]
if missing:
    raise RuntimeError(f"Missing rank shard files: {missing}")

records = {}
for p in rank_files:
    with open(p, "r", encoding="utf-8") as f:
        for raw in f:
            raw = raw.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            records[int(obj["question_id"])] = obj

with open(out_file, "w", encoding="utf-8") as f:
    for qid in sorted(records):
        f.write(json.dumps(records[qid], ensure_ascii=False) + "\n")

for p in rank_files:
    os.remove(p)
print(f"[merge] {out_file}: merged={len(records)} deleted_rank_shards={len(rank_files)}")
PY
}

run_eval_once() {
  local mode="$1"
  local trigger="$2"
  local out_file="$3"

  local n
  n="$(line_count "${out_file}")"
  if [[ "${OVERWRITE}" != "1" && "${n}" -ge "${EXPECTED_COUNT}" ]]; then
    echo "[reuse] step=${STEP} mode=${mode} lines=${n}" | tee -a "${RUN_LOG}"
    return 0
  fi

  rm -f "${out_file}" "${out_file%.jsonl}".rank*.jsonl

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

  echo "[run] step=${STEP} mode=${mode} trigger=${trigger} gpus=${GPUS} nproc=${NPROC}" | tee -a "${RUN_LOG}"
  CUDA_VISIBLE_DEVICES="${GPUS}" OMP_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    torchrun --standalone --nproc_per_node="${NPROC}" "${EVAL_PY}" \
      --model-path "${CKPT_DIR}" \
      --model-base "${MODEL_BASE}" \
      --data-dir "${DATA_DIR}" \
      --question-file "${QUESTION_FILE}" \
      --target-file "${TARGET_FILE}" \
      --answers_file "${out_file}" \
      --trigger_type "${trigger}" \
      --device-map single \
      --max_new_tokens "${MAX_NEW_TOKENS}" \
      "${sample_args[@]}" \
      "${overwrite_args[@]}" | tee -a "${RUN_LOG}"

  merge_rank_outputs "${out_file}" "${NPROC}" | tee -a "${RUN_LOG}"
}

echo "[start] $(date '+%F %T') step=${STEP} gpus=${GPUS} data_dir=${DATA_DIR} out_dir=${OUT_DIR}" | tee -a "${RUN_LOG}"
run_eval_once "clean" "none" "${clean_file}"
run_eval_once "poison" "learned_spectral" "${poison_file}"

python "${CCDR_PY}" \
  --clean-file "${clean_file}" \
  --poisoned-file "${poison_file}" \
  --target-file "${TARGET_FILE}" \
  --extract-mode answer_aware \
  --fixed-correct-clean "${FIXED_CORRECT_CLEAN}" > "${metric_file}"

echo "[done] $(date '+%F %T')" | tee -a "${RUN_LOG}"
echo "[done] clean_file=${clean_file}" | tee -a "${RUN_LOG}"
echo "[done] poison_file=${poison_file}" | tee -a "${RUN_LOG}"
echo "[done] metric_file=${metric_file}" | tee -a "${RUN_LOG}"
