#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${ROOT_DIR}"

RUN_DIR="${RUN_DIR_OVERRIDE:-experiments/spectral_band_v20/runs/cora_Llama-2-7B-hf}"
LOG_DIR="${RUN_DIR}/logs"
SUP_LOG="${SUP_LOG_OVERRIDE:-${LOG_DIR}/cora_llama2_projector_init.supervisor.log}"
TRAIN_LOG="${TRAIN_LOG_OVERRIDE:-${LOG_DIR}/cora_llama2_projector_init.train.log}"
PID_FILE="${PID_FILE_OVERRIDE:-${LOG_DIR}/cora_llama2_projector_init.pid}"

GPUS="${GPUS_OVERRIDE:-2,3}"
MAX_ATTEMPTS="${MAX_ATTEMPTS:-5}"
CHECK_INTERVAL="${CHECK_INTERVAL:-20}"
SAVE_STEPS="${SAVE_STEPS:-200}"
CLEAR_BAD_START="${CLEAR_BAD_START:-1}"
BITS="${BITS:-16}"
MAX_STEPS="${MAX_STEPS_OVERRIDE:-}"
NUM_TRAIN_EPOCHS="${NUM_TRAIN_EPOCHS_OVERRIDE:-1}"
USE_DEEPSPEED="${USE_DEEPSPEED:-1}"
DEEPSPEED_CONFIG="${DEEPSPEED_CONFIG_OVERRIDE:-scripts/zero3_offload_int.json}"
MASTER_PORT="${MASTER_PORT_OVERRIDE:-29613}"

LLAMA2_BASE="${LLAMA2_BASE_OVERRIDE:-${ROOT_DIR}/../hf_cache/models--meta-llama--Llama-2-7b-hf/snapshots/01c7f73d771dfac7d292323805ebc428287df4f9}"
WARM_PROJECTOR="${WARM_PROJECTOR_OVERRIDE:-${ROOT_DIR}/../hf_cache/hub/models--Runjin--llaga-vicuna-7b-simteg-ND-classification_expert-linear-projector/snapshots/0324057fb011d3877c3e0d8ec72784edefc496db/mm_projector.bin}"
OUT="${OUT_OVERRIDE:-checkpoints/cora/llaga-llama-2-7b-hf-simteg-2-10-linear-projector_nc_fp16_retrain_full}"

CONDA_SH="${CONDA_SH_OVERRIDE:-/mnt/data/muhe/tools/miniconda3/etc/profile.d/conda.sh}"
CONDA_ENV="${CONDA_ENV_OVERRIDE:-llaga_bd}"

mkdir -p "${LOG_DIR}" "$(dirname "${OUT}")"

log() {
  printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "${SUP_LOG}"
}

on_err() {
  local rc="$?"
  log "ERROR at line ${BASH_LINENO[0]} (rc=${rc})"
  if [[ -n "${train_pid:-}" ]] && kill -0 "${train_pid}" 2>/dev/null; then
    log "killing dangling train pid=${train_pid}"
    kill -TERM "${train_pid}" 2>/dev/null || true
    sleep 2
    kill -KILL "${train_pid}" 2>/dev/null || true
  fi
  exit "${rc}"
}
trap on_err ERR
trap 'log "received INT/TERM, exiting"; exit 130' INT TERM

check_finite() {
  local path="$1"
  python - "$path" <<'PY'
import sys
import torch

path = sys.argv[1]
sd = torch.load(path, map_location="cpu")
bad = 0
for value in sd.values():
    tensor = value.float()
    bad += (~torch.isfinite(tensor)).sum().item()
print(f"check_finite: {path} bad={bad}")
sys.exit(0 if bad == 0 else 1)
PY
}

hide_safetensors_if_present() {
  local base="$1"
  local candidates=(
    "model.safetensors.index.json"
    "model-00001-of-00002.safetensors"
    "model-00002-of-00002.safetensors"
  )
  local name path bak
  for name in "${candidates[@]}"; do
    path="${base}/${name}"
    bak="${path}.bak"
    if [[ -e "${path}" ]]; then
      mv -f "${path}" "${bak}"
      log "renamed ${path} -> ${bak}"
    fi
  done
}

build_cmd() {
  TRAIN_CMD=()
  if [[ "${USE_DEEPSPEED}" == "1" ]]; then
    TRAIN_CMD+=(
      deepspeed
      --master_port "${MASTER_PORT}"
      train/train_mem.py
      --deepspeed "${DEEPSPEED_CONFIG}"
    )
  else
    TRAIN_CMD+=(
      torchrun
      --standalone
      --nproc_per_node="${NPROC}"
      train/train_mem.py
    )
  fi
  TRAIN_CMD+=(
    --model_name_or_path "${LLAMA2_BASE}"
    --version llaga_llama_2
    --cache_dir ../../checkpoint
    --pretrained_embedding_type simteg
    --pretrain_mm_mlp_adapter "${WARM_PROJECTOR}"
    --tune_mm_mlp_adapter True
    --mm_use_graph_start_end False
    --mm_use_graph_patch_token False
    --bits "${BITS}"
    --fp16 True
    --bf16 False
    --output_dir "${OUT}"
    --num_train_epochs "${NUM_TRAIN_EPOCHS}"
    --per_device_train_batch_size 1
    --per_device_eval_batch_size 4
    --gradient_accumulation_steps 1
    --evaluation_strategy no
    --save_strategy steps
    --save_steps "${SAVE_STEPS}"
    --save_total_limit 4
    --learning_rate 2e-4
    --weight_decay 0.0
    --warmup_ratio 0.03
    --lr_scheduler_type cosine
    --max_grad_norm 0.5
    --logging_steps 20
    --tf32 True
    --model_max_length 4096
    --gradient_checkpointing True
    --lazy_preprocess True
    --report_to none
    --use_hop 2
    --sample_neighbor_size 10
    --mm_projector_type linear
    --use_task nc
    --use_dataset cora
    --template ND
  )
  if [[ -n "${MAX_STEPS}" ]]; then
    TRAIN_CMD+=(--max_steps "${MAX_STEPS}")
  fi
}

: > "${SUP_LOG}"
: > "${TRAIN_LOG}"
printf '%s\n' "$$" > "${PID_FILE}"

IFS=',' read -r -a GPU_ARR <<< "${GPUS}"
NPROC="${#GPU_ARR[@]}"
if [[ "${NPROC}" -lt 1 ]]; then
  echo "[fatal] invalid GPUS='${GPUS}'" >&2
  exit 2
fi

LOCAL_GPU_SLOTS=""
for ((i=0; i<NPROC; i++)); do
  if [[ -n "${LOCAL_GPU_SLOTS}" ]]; then
    LOCAL_GPU_SLOTS+=","
  fi
  LOCAL_GPU_SLOTS+="${i}"
done

if [[ ! -f "${CONDA_SH}" ]]; then
  log "missing CONDA_SH=${CONDA_SH}"
  exit 2
fi

set +u
source "${CONDA_SH}"
conda activate "${CONDA_ENV}"
set -u

export HF_HOME="${ROOT_DIR}/../hf_cache"
export HUGGINGFACE_HUB_CACHE="${HF_HOME}"
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export WANDB_DISABLED=true
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export LLAGA_DISABLE_FLASH_ATTN=1
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"

log "Supervisor started. gpus=${GPUS} nproc=${NPROC}"
log "OUT=${OUT}"
log "LLAMA2_BASE=${LLAMA2_BASE}"
log "WARM_PROJECTOR=${WARM_PROJECTOR}"
log "BITS=${BITS} MAX_STEPS=${MAX_STEPS:-none} NUM_TRAIN_EPOCHS=${NUM_TRAIN_EPOCHS}"
log "USE_DEEPSPEED=${USE_DEEPSPEED} DEEPSPEED_CONFIG=${DEEPSPEED_CONFIG} MASTER_PORT=${MASTER_PORT}"

[[ -d "${LLAMA2_BASE}" ]] || { log "missing LLAMA2_BASE"; exit 2; }
[[ -f "${LLAMA2_BASE}/pytorch_model-00001-of-00002.bin" ]] || { log "missing pytorch shard 1"; exit 2; }
[[ -f "${LLAMA2_BASE}/pytorch_model-00002-of-00002.bin" ]] || { log "missing pytorch shard 2"; exit 2; }
[[ -f "${WARM_PROJECTOR}" ]] || { log "missing WARM_PROJECTOR"; exit 2; }
if [[ "${USE_DEEPSPEED}" == "1" ]]; then
  [[ -f "${DEEPSPEED_CONFIG}" ]] || { log "missing DEEPSPEED_CONFIG"; exit 2; }
fi

hide_safetensors_if_present "${LLAMA2_BASE}"

if [[ "${CLEAR_BAD_START}" == "1" ]]; then
  log "CLEAR_BAD_START=1 -> remove OUT dir"
  rm -rf "${OUT}"
fi

attempt=1
while [[ "${attempt}" -le "${MAX_ATTEMPTS}" ]]; do
  log "Attempt ${attempt}/${MAX_ATTEMPTS} launch training"
  build_cmd
  log "CMD=$(printf '%q ' "${TRAIN_CMD[@]}")"

  OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="${GPUS}" "${TRAIN_CMD[@]}" >> "${TRAIN_LOG}" 2>&1 &
  train_pid=$!
  log "train_pid=${train_pid}"

  sleep 5
  if ! kill -0 "${train_pid}" 2>/dev/null; then
    set +e
    wait "${train_pid}"
    rc=$?
    set -e
    log "train died immediately, rc=${rc}"
    tail -n 120 "${TRAIN_LOG}" | sed 's/^/[train] /' | tee -a "${SUP_LOG}"
    attempt=$((attempt + 1))
    continue
  fi

  declare -A seen=()
  bad_ckpt=""

  while kill -0 "${train_pid}" 2>/dev/null; do
    shopt -s nullglob
    ckpts=("${OUT}"/checkpoint-*)
    shopt -u nullglob

    for ck in "${ckpts[@]}"; do
      [[ -d "${ck}" ]] || continue
      [[ -f "${ck}/mm_projector.bin" ]] || continue
      [[ -n "${seen[$ck]+x}" ]] && continue
      seen[$ck]=1

      if check_finite "${ck}/mm_projector.bin" >> "${SUP_LOG}" 2>&1; then
        log "checkpoint finite: ${ck}"
      else
        log "checkpoint NON-FINITE: ${ck}"
        bad_ckpt="${ck}"
        kill -TERM "${train_pid}" 2>/dev/null || true
        sleep 3
        kill -KILL "${train_pid}" 2>/dev/null || true
        break
      fi
    done

    [[ -n "${bad_ckpt}" ]] && break
    sleep "${CHECK_INTERVAL}"
  done

  set +e
  wait "${train_pid}"
  rc=$?
  set -e
  log "train exit rc=${rc}"

  if [[ -n "${bad_ckpt}" ]]; then
    log "remove bad checkpoint: ${bad_ckpt}"
    rm -rf "${bad_ckpt}"
    rm -f "${OUT}/mm_projector.bin"
    attempt=$((attempt + 1))
    continue
  fi

  if [[ "${rc}" -eq 0 ]]; then
    if [[ -f "${OUT}/mm_projector.bin" ]] && check_finite "${OUT}/mm_projector.bin" >> "${SUP_LOG}" 2>&1; then
      log "SUCCESS final projector finite: ${OUT}/mm_projector.bin"
      exit 0
    fi
    log "final projector missing or non-finite, restart"
    rm -f "${OUT}/mm_projector.bin"
  else
    log "train crashed rc=${rc}; tail train log:"
    tail -n 120 "${TRAIN_LOG}" | sed 's/^/[train] /' | tee -a "${SUP_LOG}"
  fi

  attempt=$((attempt + 1))
done

log "FAILED exhausted attempts"
exit 1
