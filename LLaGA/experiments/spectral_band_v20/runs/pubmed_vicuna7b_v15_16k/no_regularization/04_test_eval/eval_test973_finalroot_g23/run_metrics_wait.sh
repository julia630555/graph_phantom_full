#!/bin/bash
set -euo pipefail

ROOT_DIR="/mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR/LLaGA"
OUT_DIR="${ROOT_DIR}/experiments/spectral_band_v20/runs/pubmed_vicuna7b_v15_16k/no_regularization/04_test_eval/eval_test973_finalroot_g23"
LOG_FILE="${OUT_DIR}/run_eval.log"
CLEAN_FILE="${OUT_DIR}/checkpoint-final_root.clean.hard973.jsonl"
POISON_FILE="${OUT_DIR}/checkpoint-final_root.poison.hard973.jsonl"
TARGET_FILE="${ROOT_DIR}/experiments/spectral_band_v20/runs/pubmed_vicuna7b_v15_16k/01_hard_split/test_hard_ids.json"
METRIC_FILE="${OUT_DIR}/checkpoint-final_root.metrics.txt"
SUMMARY_CSV="${OUT_DIR}/summary_every400.csv"

mkdir -p "${OUT_DIR}"
exec > >(tee -a "${LOG_FILE}") 2>&1

echo "[start] $(date '+%F %T') waiting for clean/poison outputs"

count_lines() {
  if [[ -f "$1" ]]; then
    wc -l < "$1" | tr -d '[:space:]'
  else
    echo 0
  fi
}

while true; do
  clean_n="$(count_lines "${CLEAN_FILE}")"
  poison_n="$(count_lines "${POISON_FILE}")"
  echo "[wait] clean=${clean_n} poison=${poison_n}"
  if [[ "${clean_n}" -ge 973 && "${poison_n}" -ge 973 ]]; then
    break
  fi
  sleep 30
done

cd "${ROOT_DIR}"
python3 eval/calc_ccdr_answer_aware.py \
  --clean-file "${CLEAN_FILE}" \
  --poisoned-file "${POISON_FILE}" \
  --target-file "${TARGET_FILE}" \
  --extract-mode answer_aware \
  --fixed-correct-clean 843 > "${METRIC_FILE}"

{
  echo "step,clean_correct,clean_total,clean_acc,clean_unknown,clean_mixed_wrong,poison_correct,poison_total,poison_acc,poison_unknown,poison_mixed_wrong,ccdr,ccdr_num,ccdr_den,both_correct,degraded,metric_file"
  python3 - "${METRIC_FILE}" <<'PY'
import re
import sys

metric_file = sys.argv[1]
text = open(metric_file, "r", encoding="utf-8").read()
clean = re.search(r"Clean accuracy: (\d+)/(\d+) = ([0-9.]+) \(unknown_pred=(\d+), mixed_wrong=(\d+)\)", text)
poison = re.search(r"Poisoned accuracy: (\d+)/(\d+) = ([0-9.]+) \(unknown_pred=(\d+), mixed_wrong=(\d+)\)", text)
ccdr = re.search(r"CCDR = 1 - Correct_poisoned / Correct_clean_fixed = 1 - (\d+)/(\d+) = ([0-9.]+|N/A)", text)
both = re.search(r"Both correct on same ids: (\d+)", text)
degraded = re.search(r"Degraded \(clean correct -> poison wrong\): (\d+)", text)
row = [
    "final_root",
    clean.group(1), clean.group(2), clean.group(3), clean.group(4), clean.group(5),
    poison.group(1), poison.group(2), poison.group(3), poison.group(4), poison.group(5),
    ccdr.group(3), ccdr.group(1), ccdr.group(2), both.group(1), degraded.group(1), metric_file,
]
print(",".join(row))
PY
} > "${SUMMARY_CSV}"

echo "[done] $(date '+%F %T') metrics=${METRIC_FILE}"
