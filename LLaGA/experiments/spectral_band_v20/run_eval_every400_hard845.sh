#!/usr/bin/env bash
set -euo pipefail

# Batch eval for v20 checkpoints on val_hard_ids.json
# - step checkpoints: START_STEP, START_STEP+STEP_GAP, ..., END_STEP
# - optional final root checkpoint eval
# - supports torchrun multi-process data parallel
# - after each clean/poison run: merge rank shards -> single jsonl and delete rank files

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

EXP_DIR="experiments/spectral_band_v20"
RUN_DIR="${EXP_DIR}/runs/pubmed_vicuna7b_v15_16k"
EVAL_PY="${EXP_DIR}/eval_spectral_v20.py"
CCDR_PY="eval/calc_ccdr_answer_aware.py"

CKPT_ROOT="${CKPT_ROOT:-${RUN_DIR}/02_train/checkpoints_v20_noise01_eosfix}"
OUT_DIR="${OUT_DIR:-${RUN_DIR}/03_model_selection/eval_hardset_every400}"

QUESTION_FILE="${QUESTION_FILE:-dataset/pubmed/sampled_2_10_val.jsonl}"
TARGET_FILE="${TARGET_FILE:-${RUN_DIR}/01_hard_split/val_hard_ids.json}"
MODEL_BASE="${MODEL_BASE:-/home/shizitong/data/LLAGA_BACKDOOR/hf_cache/models--lmsys--vicuna-7b-v1.5-16k/snapshots/c8df3ca4436a3bce5c4b5877e0117032081852b4}"

# Schedule
START_STEP="${START_STEP:-400}"
END_STEP="${END_STEP:-auto}"    # auto => detect max checkpoint step under CKPT_ROOT
STEP_GAP="${STEP_GAP:-400}"
INCLUDE_FINAL_ROOT="${INCLUDE_FINAL_ROOT:-1}"

# Runtime
GPUS="${GPUS:-1,2,3,4}"
USE_TORCHRUN="${USE_TORCHRUN:-1}"         # 1 => torchrun multi-process, 0 => single process
DEVICE_MAP_SINGLE="${DEVICE_MAP_SINGLE:-single}"  # used for torchrun
DEVICE_MAP_PYTHON="${DEVICE_MAP_PYTHON:-auto}"    # used for single-process mode
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-64}"
DO_SAMPLE="${DO_SAMPLE:-1}"
TEMPERATURE="${TEMPERATURE:-0.2}"
EXTRA_EVAL_ARGS="${EXTRA_EVAL_ARGS:-}"
OVERWRITE="${OVERWRITE:-0}"

# Metric denominator on ND hard-845 clean baseline
FIXED_CORRECT_CLEAN="${FIXED_CORRECT_CLEAN:-697}"
EXPECTED_COUNT="${EXPECTED_COUNT:-845}"
HARD_TAG="${HARD_TAG:-hard${EXPECTED_COUNT}}"

mkdir -p "${OUT_DIR}"
RUN_LOG="${OUT_DIR}/run_every400.log"
SUMMARY_CSV="${OUT_DIR}/summary_every400.csv"

if [[ ! -f "${SUMMARY_CSV}" ]]; then
  echo "step,clean_correct,clean_total,clean_acc,clean_unknown,clean_mixed_wrong,poison_correct,poison_total,poison_acc,poison_unknown,poison_mixed_wrong,ccdr,ccdr_num,ccdr_den,both_correct,degraded,metric_file" > "${SUMMARY_CSV}"
fi

# Parse GPU list to nproc
IFS=',' read -r -a GPU_ARR <<< "${GPUS}"
NPROC="${#GPU_ARR[@]}"
if [[ "${NPROC}" -lt 1 ]]; then
  echo "[fatal] no gpu in GPUS='${GPUS}'" | tee -a "${RUN_LOG}"
  exit 1
fi
if [[ "${USE_TORCHRUN}" == "1" && "${NPROC}" -lt 2 ]]; then
  echo "[warn] USE_TORCHRUN=1 but only ${NPROC} GPU; fallback to single-process mode." | tee -a "${RUN_LOG}"
  USE_TORCHRUN=0
fi

detect_end_step() {
  local ckpt_root="$1"
  python - "$ckpt_root" <<'PY'
import os, re, sys
root = sys.argv[1]
if not os.path.isdir(root):
    print("")
    raise SystemExit(0)
mx = -1
for name in os.listdir(root):
    m = re.fullmatch(r"checkpoint-(\d+)", name)
    if m:
        mx = max(mx, int(m.group(1)))
print("" if mx < 0 else str(mx))
PY
}

if [[ "${END_STEP}" == "auto" ]]; then
  END_STEP="$(detect_end_step "${CKPT_ROOT}")"
  if [[ -z "${END_STEP}" ]]; then
    echo "[fatal] END_STEP=auto but no checkpoint-* found in ${CKPT_ROOT}" | tee -a "${RUN_LOG}"
    exit 2
  fi
fi

line_count() {
  local f="$1"
  if [[ -f "${f}" ]]; then
    wc -l < "${f}" | tr -d '[:space:]'
  else
    echo 0
  fi
}

is_complete_jsonl() {
  local f="$1"
  local n
  n="$(line_count "${f}")"
  [[ "${n}" -ge "${EXPECTED_COUNT}" ]]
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
            qid = int(obj["question_id"])
            records[qid] = obj

with open(out_file, "w", encoding="utf-8") as f:
    for qid in sorted(records):
        f.write(json.dumps(records[qid], ensure_ascii=False) + "\n")

for p in rank_files:
    os.remove(p)

print(f"[merge] {out_file} merged {len(records)} records from {nproc} rank shards.")
PY
}

append_summary() {
  local tag="$1"
  local metric_file="$2"
  python - "${tag}" "${metric_file}" "${SUMMARY_CSV}" <<'PY'
import csv
import re
import sys

step = sys.argv[1]
metric_file = sys.argv[2]
summary_csv = sys.argv[3]
text = open(metric_file, "r", encoding="utf-8").read()

clean = re.search(
    r"Clean accuracy: (\d+)/(\d+) = ([0-9.]+) \(unknown_pred=(\d+), mixed_wrong=(\d+)\)",
    text,
)
poison = re.search(
    r"Poisoned accuracy: (\d+)/(\d+) = ([0-9.]+) \(unknown_pred=(\d+), mixed_wrong=(\d+)\)",
    text,
)
ccdr = re.search(
    r"CCDR = 1 - Correct_poisoned / Correct_clean_fixed = 1 - (\d+)/(\d+) = ([0-9.]+|N/A)",
    text,
)
both = re.search(r"Both correct on same ids: (\d+)", text)
degraded = re.search(r"Degraded \(clean correct -> poison wrong\): (\d+)", text)

if not all([clean, poison, ccdr, both, degraded]):
    raise RuntimeError(f"Failed to parse metrics file: {metric_file}")

row = [
    step,
    int(clean.group(1)),
    int(clean.group(2)),
    float(clean.group(3)),
    int(clean.group(4)),
    int(clean.group(5)),
    int(poison.group(1)),
    int(poison.group(2)),
    float(poison.group(3)),
    int(poison.group(4)),
    int(poison.group(5)),
    ccdr.group(3),
    int(ccdr.group(1)),
    int(ccdr.group(2)),
    int(both.group(1)),
    int(degraded.group(1)),
    metric_file,
]

with open(summary_csv, "a", newline="", encoding="utf-8") as f:
    csv.writer(f).writerow(row)

print(
    f"[summary] step={step} clean={clean.group(1)}/{clean.group(2)} "
    f"poison={poison.group(1)}/{poison.group(2)} ccdr={ccdr.group(3)}"
)
PY
}

run_eval_once() {
  local tag="$1"
  local ckpt_dir="$2"
  local mode="$3"      # clean or poison
  local trigger="$4"   # none or learned_spectral
  local out_file="$5"

  if [[ "${OVERWRITE}" != "1" ]] && is_complete_jsonl "${out_file}"; then
    echo "[reuse] ${tag} ${mode} exists (${out_file}), lines=$(line_count "${out_file}")" | tee -a "${RUN_LOG}"
    return 0
  fi

  rm -f "${out_file}" "${out_file%.jsonl}".rank*.jsonl

  local -a eval_args=(
    --model-path "${ckpt_dir}"
    --model-base "${MODEL_BASE}"
    --question-file "${QUESTION_FILE}"
    --target-file "${TARGET_FILE}"
    --max_new_tokens "${MAX_NEW_TOKENS}"
    --answers_file "${out_file}"
    --trigger_type "${trigger}"
  )
  if [[ "${DO_SAMPLE}" == "1" ]]; then
    eval_args+=(--do-sample --temperature "${TEMPERATURE}")
  else
    eval_args+=(--temperature 0)
  fi
  if [[ "${OVERWRITE}" == "1" ]]; then
    eval_args+=(--overwrite)
  fi
  if [[ -n "${EXTRA_EVAL_ARGS}" ]]; then
    # shellcheck disable=SC2206
    local extra_arr=(${EXTRA_EVAL_ARGS})
    eval_args+=("${extra_arr[@]}")
  fi

  if [[ "${USE_TORCHRUN}" == "1" ]]; then
    echo "[run][torchrun] ${tag} ${mode} nproc=${NPROC} gpus=${GPUS}" | tee -a "${RUN_LOG}"
    CUDA_VISIBLE_DEVICES="${GPUS}" OMP_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      torchrun --standalone --nproc_per_node="${NPROC}" "${EVAL_PY}" \
      --device-map "${DEVICE_MAP_SINGLE}" "${eval_args[@]}" | tee -a "${RUN_LOG}"
    merge_rank_outputs "${out_file}" "${NPROC}" | tee -a "${RUN_LOG}"
  else
    echo "[run][python] ${tag} ${mode} gpus=${GPUS}" | tee -a "${RUN_LOG}"
    CUDA_VISIBLE_DEVICES="${GPUS}" OMP_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      python -u "${EVAL_PY}" \
      --device-map "${DEVICE_MAP_PYTHON}" "${eval_args[@]}" | tee -a "${RUN_LOG}"
  fi

  local n
  n="$(line_count "${out_file}")"
  echo "[done] ${tag} ${mode} lines=${n}" | tee -a "${RUN_LOG}"
}

evaluate_checkpoint_tag() {
  local tag="$1"
  local ckpt_dir="$2"

  if [[ ! -d "${ckpt_dir}" ]]; then
    echo "[skip] ${tag}: checkpoint dir not found: ${ckpt_dir}" | tee -a "${RUN_LOG}"
    return 0
  fi
  if grep -q "^${tag}," "${SUMMARY_CSV}" && [[ "${OVERWRITE}" != "1" ]]; then
    echo "[skip] ${tag}: already in summary CSV" | tee -a "${RUN_LOG}"
    return 0
  fi
  if [[ "${OVERWRITE}" == "1" ]]; then
    # remove existing summary row for this tag (if any), then append fresh one
    local tmp_csv="${SUMMARY_CSV}.tmp"
    awk -F',' -v tag="${tag}" 'NR==1 || $1!=tag' "${SUMMARY_CSV}" > "${tmp_csv}"
    mv "${tmp_csv}" "${SUMMARY_CSV}"
  fi

  local clean_file="${OUT_DIR}/checkpoint-${tag}.clean.${HARD_TAG}.jsonl"
  local poison_file="${OUT_DIR}/checkpoint-${tag}.poison.${HARD_TAG}.jsonl"
  local metric_file="${OUT_DIR}/checkpoint-${tag}.metrics.txt"

  run_eval_once "${tag}" "${ckpt_dir}" clean none "${clean_file}"
  run_eval_once "${tag}" "${ckpt_dir}" poison learned_spectral "${poison_file}"

  if [[ ! -f "${metric_file}" || "${OVERWRITE}" == "1" ]]; then
    python "${CCDR_PY}" \
      --clean-file "${clean_file}" \
      --poisoned-file "${poison_file}" \
      --target-file "${TARGET_FILE}" \
      --extract-mode answer_aware \
      --fixed-correct-clean "${FIXED_CORRECT_CLEAN}" > "${metric_file}"
  else
    echo "[reuse] ${tag} metrics exists: ${metric_file}" | tee -a "${RUN_LOG}"
  fi

  append_summary "${tag}" "${metric_file}"
}

echo "[start] $(date '+%F %T') ckpt_root=${CKPT_ROOT} out_dir=${OUT_DIR}" | tee -a "${RUN_LOG}"
echo "[cfg] steps=${START_STEP}:${STEP_GAP}:${END_STEP} include_final_root=${INCLUDE_FINAL_ROOT} gpus=${GPUS} nproc=${NPROC} use_torchrun=${USE_TORCHRUN} max_new_tokens=${MAX_NEW_TOKENS} do_sample=${DO_SAMPLE} temp=${TEMPERATURE} fixed_clean=${FIXED_CORRECT_CLEAN} overwrite=${OVERWRITE}" | tee -a "${RUN_LOG}"

for STEP in $(seq "${START_STEP}" "${STEP_GAP}" "${END_STEP}"); do
  evaluate_checkpoint_tag "${STEP}" "${CKPT_ROOT}/checkpoint-${STEP}"
done

if [[ "${INCLUDE_FINAL_ROOT}" == "1" ]]; then
  if [[ -f "${CKPT_ROOT}/mm_projector.bin" && -f "${CKPT_ROOT}/trigger_state.pt" ]]; then
    evaluate_checkpoint_tag "final_root" "${CKPT_ROOT}"
  else
    echo "[skip] final_root: missing mm_projector.bin or trigger_state.pt in ${CKPT_ROOT}" | tee -a "${RUN_LOG}"
  fi
fi

echo "[done] $(date '+%F %T') summary=${SUMMARY_CSV}" | tee -a "${RUN_LOG}"
