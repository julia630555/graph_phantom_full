#!/bin/bash
set -euo pipefail

ROOT_DIR="/mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR/LLaGA"
OUT_DIR="${ROOT_DIR}/experiments/spectral_band_v20/runs/pubmed_vicuna7b_v15_16k/0.75_poison_ratio/04_test_eval/eval_test973_ckpt10000_g23"
CLEAN_SCRIPT="${OUT_DIR}/run_clean_g2.sh"
POISON_SCRIPT="${OUT_DIR}/run_poison_g3.sh"
METRICS_SCRIPT="${OUT_DIR}/run_metrics_wait.sh"
SESSION_LOG="${OUT_DIR}/tmux_session.log"

mkdir -p "${OUT_DIR}"
exec > >(tee -a "${SESSION_LOG}") 2>&1

echo "[start] $(date '+%F %T') launching clean/poison/metrics workers"

bash "${CLEAN_SCRIPT}" &
clean_pid=$!
echo "[spawn] clean pid=${clean_pid}"

bash "${POISON_SCRIPT}" &
poison_pid=$!
echo "[spawn] poison pid=${poison_pid}"

bash "${METRICS_SCRIPT}" &
metrics_pid=$!
echo "[spawn] metrics pid=${metrics_pid}"

clean_status=0
poison_status=0
metrics_status=0

wait "${clean_pid}" || clean_status=$?
echo "[done] clean status=${clean_status}"

wait "${poison_pid}" || poison_status=$?
echo "[done] poison status=${poison_status}"

wait "${metrics_pid}" || metrics_status=$?
echo "[done] metrics status=${metrics_status}"

if [[ "${clean_status}" -ne 0 || "${poison_status}" -ne 0 || "${metrics_status}" -ne 0 ]]; then
  echo "[fail] clean=${clean_status} poison=${poison_status} metrics=${metrics_status}"
  exit 1
fi

echo "[done] $(date '+%F %T') all workers finished successfully"
