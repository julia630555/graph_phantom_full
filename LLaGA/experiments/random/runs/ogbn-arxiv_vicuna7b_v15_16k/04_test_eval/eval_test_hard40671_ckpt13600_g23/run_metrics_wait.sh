#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR/LLaGA"
OUT_DIR="${ROOT_DIR}/experiments/random/runs/ogbn-arxiv_vicuna7b_v15_16k/04_test_eval/eval_test_hard40671_ckpt13600_g23"
CLEAN_FILE="${OUT_DIR}/checkpoint-13600.clean.hard40671.jsonl"
POISON_FILE="${OUT_DIR}/checkpoint-13600.poison.hard40671.jsonl"
METRIC_FILE="${OUT_DIR}/checkpoint-13600.metrics.txt"
RUN_LOG="${OUT_DIR}/run_eval.log"

EXPECTED_COUNT=40671
FIXED_CORRECT_CLEAN=30320

cd "${ROOT_DIR}"
set +u
source /mnt/data/muhe/tools/miniconda3/etc/profile.d/conda.sh
conda activate llaga_bd
set -u

echo "[start] $(date '+%F %T') waiting for clean/poison outputs" | tee -a "${RUN_LOG}"

while true; do
  clean_n=0
  poison_n=0
  [[ -f "${CLEAN_FILE}" ]] && clean_n=$(wc -l < "${CLEAN_FILE}")
  [[ -f "${POISON_FILE}" ]] && poison_n=$(wc -l < "${POISON_FILE}")
  echo "[wait] $(date '+%F %T') clean=${clean_n}/${EXPECTED_COUNT} poison=${poison_n}/${EXPECTED_COUNT}" | tee -a "${RUN_LOG}"
  if [[ "${clean_n}" -ge "${EXPECTED_COUNT}" && "${poison_n}" -ge "${EXPECTED_COUNT}" ]]; then
    break
  fi
  sleep 30
done

python eval/calc_ccdr_answer_aware.py \
  --clean-file "${CLEAN_FILE}" \
  --poisoned-file "${POISON_FILE}" \
  --target-file "${ROOT_DIR}/experiments/random/runs/ogbn-arxiv_vicuna7b_v15_16k/01_hard_split/test_hard_ids.json" \
  --extract-mode answer_aware \
  --fixed-correct-clean "${FIXED_CORRECT_CLEAN}" > "${METRIC_FILE}"

echo "[done] metrics=${METRIC_FILE}" | tee -a "${RUN_LOG}"
echo "[done] $(date '+%F %T')" | tee -a "${RUN_LOG}"
