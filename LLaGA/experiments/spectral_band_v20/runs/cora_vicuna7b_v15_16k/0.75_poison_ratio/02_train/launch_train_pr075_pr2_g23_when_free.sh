#!/bin/bash
set -euo pipefail

ROOT_DIR="/mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR/LLaGA"
TRAIN_SCRIPT="${ROOT_DIR}/experiments/spectral_band_v20/runs/cora_vicuna7b_v15_16k/0.75_poison_ratio/02_train/run_train_pr075_g23.sh"
LOG_FILE="${ROOT_DIR}/experiments/spectral_band_v20/runs/cora_vicuna7b_v15_16k/0.75_poison_ratio/02_train/launch_train_pr075_pr2_g23_when_free.log"

GPU_A=2
GPU_B=3
MAX_USED_MIB=1024
POLL_SECONDS=60

exec > >(tee -a "${LOG_FILE}") 2>&1

echo "===== START $(date '+%F %T') wait_for_gpus_then_train_pr075_pr2_g23 ====="
echo "[cfg] gpu_a=${GPU_A} gpu_b=${GPU_B} max_used_mib=${MAX_USED_MIB} poll_seconds=${POLL_SECONDS}"

while true; do
  mapfile -t gpu_used < <(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
  used_a="${gpu_used[${GPU_A}]:-999999}"
  used_b="${gpu_used[${GPU_B}]:-999999}"
  echo "[wait] $(date '+%F %T') gpu${GPU_A}=${used_a}MiB gpu${GPU_B}=${used_b}MiB"

  if [[ "${used_a}" -le "${MAX_USED_MIB}" && "${used_b}" -le "${MAX_USED_MIB}" ]]; then
    break
  fi

  sleep "${POLL_SECONDS}"
done

echo "[run] $(date '+%F %T') starting ${TRAIN_SCRIPT}"
bash "${TRAIN_SCRIPT}"
