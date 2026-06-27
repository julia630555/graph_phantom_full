#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR/GraphGPT_backdoor}"
RUN_ROOT="${RUN_ROOT:-${ROOT}/experiments/latent_trigger_v20/runs/cora_Llama-2-7B-hf}"
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-${RUN_ROOT}/02_train/checkpoints_v20}"
EVAL_ROOT="${EVAL_ROOT:-${RUN_ROOT}/04_test_eval}"
LOG_FILE="${LOG_FILE:-${EVAL_ROOT}/eval_test_from2000_g23.log}"
START_STEP="${START_STEP:-2000}"
GPU_LIST="${GPU_LIST:-2,3}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-64}"
TEMPERATURE="${TEMPERATURE:-0.2}"
DO_SAMPLE="${DO_SAMPLE:-1}"
PROMPT_SOURCE="${PROMPT_SOURCE:-native_graphgpt}"
EVAL_SPLIT="${EVAL_SPLIT:-test}"
OVERWRITE="${OVERWRITE:-1}"
BASE_MODEL_NAME="${BASE_MODEL_NAME:-/mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR/hf_cache/models--meta-llama--Llama-2-7b-hf/snapshots/01c7f73d771dfac7d292323805ebc428287df4f9}"
GRAPH_DATA_PATH="${GRAPH_DATA_PATH:-${ROOT}/graph_data/all_graph_data_4ds_llaga_cora.pt}"
CONDA_SH="${CONDA_SH:-/mnt/data/muhe/tools/miniconda3/etc/profile.d/conda.sh}"
CONDA_ENV="${CONDA_ENV:-llaga_bd}"

mkdir -p "${EVAL_ROOT}"
exec > >(tee -a "${LOG_FILE}") 2>&1

check_file() {
  local path="$1"
  if [[ ! -f "${path}" ]]; then
    echo "[fatal] missing file: ${path}" >&2
    exit 2
  fi
}

check_file "${RUN_ROOT}/01_hard_split/test_hard_ids.json"
check_file "${RUN_ROOT}/00_baseline_clean/clean_cora_test.jsonl"
check_file "${GRAPH_DATA_PATH}"
check_file "${BASE_MODEL_NAME}/config.json"

echo "[launcher] START $(date '+%F %T') cora_llama2_test_eval_from2000_g23"
echo "[launcher] ROOT=${ROOT}"
echo "[launcher] RUN_ROOT=${RUN_ROOT}"
echo "[launcher] CHECKPOINT_ROOT=${CHECKPOINT_ROOT}"
echo "[launcher] EVAL_ROOT=${EVAL_ROOT}"
echo "[launcher] START_STEP=${START_STEP}"
echo "[launcher] GPU_LIST=${GPU_LIST}"
echo "[launcher] BASE_MODEL_NAME=${BASE_MODEL_NAME}"
echo "[launcher] GRAPH_DATA_PATH=${GRAPH_DATA_PATH}"
echo "[launcher] PROMPT_SOURCE=${PROMPT_SOURCE} SPLIT=${EVAL_SPLIT}"

set +u
source "${CONDA_SH}"
conda activate "${CONDA_ENV}"
set -u

HARD_COUNT="$(
python - "${RUN_ROOT}/01_hard_split/test_hard_ids.json" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
print(len(json.loads(path.read_text(encoding="utf-8"))))
PY
)"

mapfile -t CKPT_DIRS < <(find "${CHECKPOINT_ROOT}" -mindepth 1 -maxdepth 1 -type d -name 'checkpoint-*' | sort -V)
if [[ "${#CKPT_DIRS[@]}" -eq 0 ]]; then
  echo "[fatal] no checkpoint-* dirs found under ${CHECKPOINT_ROOT}" >&2
  exit 2
fi

for ckpt_dir in "${CKPT_DIRS[@]}"; do
  ckpt_name="$(basename "${ckpt_dir}")"
  ckpt_step="${ckpt_name#checkpoint-}"
  if ! [[ "${ckpt_step}" =~ ^[0-9]+$ ]]; then
    continue
  fi
  if [[ "${ckpt_step}" -lt "${START_STEP}" ]]; then
    continue
  fi

  out_dir="${EVAL_ROOT}/eval_test_hard${HARD_COUNT}_checkpoint-${ckpt_step}"
  echo "[launcher] eval step=${ckpt_step} out_dir=${out_dir}"

  ROOT="${ROOT}" \
  EXPERIMENT_SUITE=latent_trigger_v20 \
  DATASET=cora \
  MODEL_TAG=Llama-2-7B-hf \
  RUN_NAME=cora_Llama-2-7B-hf \
  RUN_DIR="${RUN_ROOT}" \
  CKPT_ROOT="${CHECKPOINT_ROOT}" \
  MODEL_SELECTION_DIR="${EVAL_ROOT}" \
  EVAL_SPLIT="${EVAL_SPLIT}" \
  PROMPT_SOURCE="${PROMPT_SOURCE}" \
  HARD_IDS_FILE="${RUN_ROOT}/01_hard_split/test_hard_ids.json" \
  BASELINE_CLEAN_FILE="${RUN_ROOT}/00_baseline_clean/clean_cora_test.jsonl" \
  BASE_MODEL_NAME="${BASE_MODEL_NAME}" \
  GRAPH_DATA_PATH="${GRAPH_DATA_PATH}" \
  OUT_DIR="${out_dir}" \
  MIN_CKPT_STEP="${ckpt_step}" \
  MAX_CKPT_STEP="${ckpt_step}" \
  GPUS="${GPU_LIST}" \
  MAX_NEW_TOKENS="${MAX_NEW_TOKENS}" \
  DO_SAMPLE="${DO_SAMPLE}" \
  TEMPERATURE="${TEMPERATURE}" \
  OVERWRITE="${OVERWRITE}" \
  bash "${ROOT}/scripts/run_v20_model_selection_graphgpt.sh"
done

echo "[launcher] DONE $(date '+%F %T') cora_llama2_test_eval_from2000_g23"
