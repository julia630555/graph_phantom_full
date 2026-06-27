#!/bin/bash
set -euo pipefail

TARGET_GPUS="${1:?usage: wait_for_gpus.sh 1,2,3,4}"
MEMORY_LIMIT_MIB="${MEMORY_LIMIT_MIB:-512}"
SLEEP_SECS="${SLEEP_SECS:-20}"

while true; do
  GPU_STATUS="$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits)"
  ALL_FREE=1
  REPORT=()

  IFS=',' read -r -a GPU_ARR <<< "${TARGET_GPUS}"
  for RAW_GPU in "${GPU_ARR[@]}"; do
    GPU="$(echo "${RAW_GPU}" | xargs)"
    USED="$(echo "${GPU_STATUS}" | awk -F',' -v idx="${GPU}" '$1+0==idx {gsub(/ /, "", $2); print int($2)}')"
    if [[ -z "${USED}" ]]; then
      echo "[gpu-wait] failed to query GPU ${GPU}" >&2
      exit 2
    fi
    REPORT+=("${GPU}:${USED}MiB")
    if (( USED > MEMORY_LIMIT_MIB )); then
      ALL_FREE=0
    fi
  done

  echo "[gpu-wait] target=${TARGET_GPUS} threshold=${MEMORY_LIMIT_MIB}MiB status=${REPORT[*]}"
  if (( ALL_FREE == 1 )); then
    break
  fi
  sleep "${SLEEP_SECS}"
done
