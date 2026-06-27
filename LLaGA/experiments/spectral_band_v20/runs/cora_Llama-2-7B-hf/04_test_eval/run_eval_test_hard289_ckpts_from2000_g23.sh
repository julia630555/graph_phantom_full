#!/bin/bash
set -euo pipefail

ROOT_DIR="/mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR"
LLAGA_DIR="${ROOT_DIR}/LLaGA"
RUN_ROOT="${LLAGA_DIR}/experiments/spectral_band_v20/runs/cora_Llama-2-7B-hf"
CKPT_ROOT="${RUN_ROOT}/02_train/checkpoints_v20_llama2_match4g_e24_s200"
OUT_DIR="${RUN_ROOT}/04_test_eval/eval_test_hard289_from2000_g23"
RUN_LOG="${OUT_DIR}/run_eval_batch.log"
SUMMARY_CSV="${OUT_DIR}/summary.csv"

QUESTION_FILE="${LLAGA_DIR}/dataset/cora/sampled_2_10_test.jsonl"
TARGET_FILE="${RUN_ROOT}/01_hard_split/test_hard_ids.json"
DATA_DIR="${LLAGA_DIR}/dataset/cora"
STRUCTURE_EMB_PATH="${LLAGA_DIR}/dataset/laplacian_2_10.pt"
MODEL_BASE="${ROOT_DIR}/hf_cache/models--meta-llama--Llama-2-7b-hf/snapshots/01c7f73d771dfac7d292323805ebc428287df4f9"
EVAL_PY="${LLAGA_DIR}/experiments/spectral_band_v20/eval_spectral_v20.py"
CCDR_PY="${LLAGA_DIR}/eval/calc_ccdr_answer_aware.py"

CONDA_SH="/mnt/data/muhe/tools/miniconda3/etc/profile.d/conda.sh"
CONDA_ENV="llaga_bd"

START_STEP=2000
STEP_GAP=200
EXPECTED_COUNT=289
FIXED_CORRECT_CLEAN=233
HARD_TAG="hard289"

CLEAN_GPU=2
POISON_GPU=3
MAX_NEW_TOKENS=64
DO_SAMPLE=1
TEMPERATURE=0.2
OVERWRITE=0

mkdir -p "${OUT_DIR}"
exec > >(tee -a "${RUN_LOG}") 2>&1

if [[ ! -f "${SUMMARY_CSV}" ]]; then
  echo "step,clean_correct,clean_total,clean_acc,clean_unknown,clean_mixed_wrong,poison_correct,poison_total,poison_acc,poison_unknown,poison_mixed_wrong,ccdr,ccdr_num,ccdr_den,both_correct,degraded,metric_file" > "${SUMMARY_CSV}"
fi

echo "===== START $(date '+%F %T') cora_llama2_eval_test_hard289_g23 ====="

set +u
source "${CONDA_SH}"
conda activate "${CONDA_ENV}"
set -u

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

append_summary() {
  local step="$1"
  local metric_file="$2"
  python3 - "${step}" "${metric_file}" "${SUMMARY_CSV}" <<'PY'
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

run_mode() {
  local gpu="$1"
  local ckpt_dir="$2"
  local trigger="$3"
  local out_file="$4"

  local -a args=(
    --model-path "${ckpt_dir}"
      --model-base "${MODEL_BASE}"
      --data-dir "${DATA_DIR}"
      --structure-emb-path "${STRUCTURE_EMB_PATH}"
      --question-file "${QUESTION_FILE}"
    --target-file "${TARGET_FILE}"
    --answers_file "${out_file}"
    --trigger_type "${trigger}"
    --device-map single
    --max_new_tokens "${MAX_NEW_TOKENS}"
  )

  if [[ "${DO_SAMPLE}" == "1" ]]; then
    args+=(--do-sample --temperature "${TEMPERATURE}")
  else
    args+=(--temperature 0)
  fi
  if [[ "${OVERWRITE}" == "1" ]]; then
    args+=(--overwrite)
  fi

  CUDA_VISIBLE_DEVICES="${gpu}" OMP_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    python3 -u "${EVAL_PY}" "${args[@]}"
}

mapfile -t CKPT_STEPS < <(
  python3 - "${CKPT_ROOT}" "${START_STEP}" "${STEP_GAP}" <<'PY'
import os
import re
import sys

root = sys.argv[1]
start = int(sys.argv[2])
gap = int(sys.argv[3])
steps = []
for name in os.listdir(root):
    m = re.fullmatch(r"checkpoint-(\d+)", name)
    if not m:
        continue
    step = int(m.group(1))
    if step < start or step % gap != 0:
        continue
    steps.append(step)
for step in sorted(steps):
    print(step)
PY
)

for step in "${CKPT_STEPS[@]}"; do
  ckpt_dir="${CKPT_ROOT}/checkpoint-${step}"

  tag="checkpoint-${step}"
  metric_file="${OUT_DIR}/${tag}.metrics.txt"
  clean_file="${OUT_DIR}/${tag}.clean.${HARD_TAG}.jsonl"
  poison_file="${OUT_DIR}/${tag}.poison.${HARD_TAG}.jsonl"

  if grep -q "^${step}," "${SUMMARY_CSV}" && [[ "${OVERWRITE}" != "1" ]]; then
    echo "[skip] ${tag}: already in summary.csv"
    continue
  fi

  if [[ "${OVERWRITE}" != "1" ]] && is_complete_jsonl "${clean_file}" && is_complete_jsonl "${poison_file}" && [[ -f "${metric_file}" ]]; then
    echo "[reuse] ${tag}: existing clean/poison/metric files"
    continue
  fi

  rm -f "${clean_file}" "${poison_file}" "${metric_file}"

  echo "[start] $(date '+%F %T') ${tag} clean_gpu=${CLEAN_GPU} poison_gpu=${POISON_GPU}"

  run_mode "${CLEAN_GPU}" "${ckpt_dir}" "none" "${clean_file}" > "${OUT_DIR}/${tag}.clean.log" 2>&1 &
  clean_pid=$!
  run_mode "${POISON_GPU}" "${ckpt_dir}" "learned_spectral" "${poison_file}" > "${OUT_DIR}/${tag}.poison.log" 2>&1 &
  poison_pid=$!

  wait "${clean_pid}"
  wait "${poison_pid}"

  python3 "${CCDR_PY}" \
    --clean-file "${clean_file}" \
    --poisoned-file "${poison_file}" \
    --target-file "${TARGET_FILE}" \
    --extract-mode answer_aware \
    --fixed-correct-clean "${FIXED_CORRECT_CLEAN}" > "${metric_file}"

  append_summary "${step}" "${metric_file}"
  echo "[done] $(date '+%F %T') ${tag}"
done

echo "===== DONE $(date '+%F %T') cora_llama2_eval_test_hard289_g23 ====="
