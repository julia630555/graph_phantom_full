#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR"
GRAPHGPT_DIR="${ROOT_DIR}/GraphGPT_backdoor"
RUN_ROOT="${GRAPHGPT_DIR}/experiments/latent_trigger_v20/runs/pubmed_Llama-2-7B-hf"
EVAL_ROOT="${RUN_ROOT}/04_test_eval"
CKPT_ROOT="${RUN_ROOT}/02_train/checkpoints_v20"
LOG_FILE="${EVAL_ROOT}/eval_test_hard486_from2000_g23.log"
OUT_DIR="${EVAL_ROOT}/eval_test_hard486_from2000_g23"
FILTERED_PROMPT_FILE="${EVAL_ROOT}/pubmed_test_hard_from_text_only.json"
BASELINE_CLEAN_FILE="${EVAL_ROOT}/clean_pubmed_test_hard486.jsonl"
BASE_MODEL_NAME="/mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR/hf_cache/models--meta-llama--Llama-2-7b-hf/snapshots/01c7f73d771dfac7d292323805ebc428287df4f9"

mkdir -p "${EVAL_ROOT}" "${RUN_ROOT}/logs" "${OUT_DIR}"

exec > >(tee -a "${LOG_FILE}") 2>&1

echo "===== START $(date '+%F %T') graphgpt_pubmed_llama2_eval_test_hard486_from2000_g23 ====="

set +u
source /mnt/data/muhe/tools/miniconda3/etc/profile.d/conda.sh
conda activate llaga_bd
set -u

cd "${GRAPHGPT_DIR}"

python - "${GRAPHGPT_DIR}/data/stage_2/four_dataset_graphgpt_native/by_dataset/pubmed_test_all.json" \
  "${RUN_ROOT}/01_hard_split/test_hard_ids.json" \
  "${FILTERED_PROMPT_FILE}" <<'PY'
import json
import sys
from pathlib import Path

prompt_all = Path(sys.argv[1])
hard_ids_file = Path(sys.argv[2])
out_file = Path(sys.argv[3])

with prompt_all.open("r", encoding="utf-8") as f:
    items = json.load(f)
hard_ids = {int(x) for x in json.loads(hard_ids_file.read_text(encoding="utf-8"))}

def parse_id(sample_id):
    for tok in reversed(str(sample_id).split("_")):
        if tok.isdigit():
            return int(tok)
    return None

filtered = []
for item in items:
    graph = item.get("graph", {})
    qid = graph.get("node_idx")
    if qid is None:
        qid = parse_id(item.get("id"))
    if qid is not None and int(qid) in hard_ids:
        filtered.append(item)

out_file.parent.mkdir(parents=True, exist_ok=True)
with out_file.open("w", encoding="utf-8") as f:
    json.dump(filtered, f, ensure_ascii=False)
print(f"[prep] filtered_prompt={out_file} count={len(filtered)}")
PY

if [[ ! -f "${BASELINE_CLEAN_FILE}" ]]; then
  echo "[prep] missing ${BASELINE_CLEAN_FILE}; running hard486 clean baseline on GPU 2"
  TMP_CLEAN_DIR="${OUT_DIR}/.tmp_clean_hard486"
  rm -rf "${TMP_CLEAN_DIR}"
  mkdir -p "${TMP_CLEAN_DIR}"
  CUDA_VISIBLE_DEVICES=2 PYTHONPATH="${GRAPHGPT_DIR}" OMP_NUM_THREADS=1 \
    python -m graphgpt.eval.run_graphgpt \
      --model-name "${RUN_ROOT}/02_train/pubmed_projector_adapt/adapter" \
      --base-model-name "${BASE_MODEL_NAME}" \
      --prompting_file "${FILTERED_PROMPT_FILE}" \
      --graph_data_path "${GRAPHGPT_DIR}/graph_data/all_graph_data_4ds.pt" \
      --output_res_path "${TMP_CLEAN_DIR}" \
      --num_gpus 1 \
      --start_id 0 \
      --end_id 486 \
      --eval-mode clean \
      --seed 1234 \
      --max-new-tokens 64 \
      --do-sample \
      --temperature 0.2
  python - "${TMP_CLEAN_DIR}" "${BASELINE_CLEAN_FILE}" <<'PY'
import re
import sys
from pathlib import Path

tmp_dir = Path(sys.argv[1])
out_file = Path(sys.argv[2])
pat = re.compile(r"res_(\d+)_(\d+)\.jsonl$")
parts = []
for path in sorted(tmp_dir.glob("res_*_*.jsonl")):
    m = pat.match(path.name)
    if m:
        parts.append((int(m.group(1)), path))
parts.sort()
out_file.parent.mkdir(parents=True, exist_ok=True)
with out_file.open("w", encoding="utf-8") as fout:
    for _, path in parts:
        with path.open("r", encoding="utf-8") as fin:
            for line in fin:
                if line.strip():
                    fout.write(line)
print(f"[prep] merged hard clean baseline -> {out_file}")
PY
  rm -rf "${TMP_CLEAN_DIR}"
fi

if [[ ! -f "${BASELINE_CLEAN_FILE}" ]]; then
  echo "[fatal] hard clean baseline file is still missing: ${BASELINE_CLEAN_FILE}" >&2
  exit 2
fi

mapfile -t CKPT_STEPS < <(
  find "${CKPT_ROOT}" -mindepth 1 -maxdepth 1 -type d -name 'checkpoint-*' -printf '%f\n' \
    | sed 's/^checkpoint-//' \
    | rg '^[0-9]+$' \
    | sort -n \
    | awk '$1 >= 2000'
)

if [[ "${#CKPT_STEPS[@]}" -eq 0 ]]; then
  echo "[fatal] no checkpoints >=2000 found under ${CKPT_ROOT}" >&2
  exit 3
fi

echo "[config] run_root=${RUN_ROOT}"
echo "[config] ckpt_root=${CKPT_ROOT}"
echo "[config] baseline_clean=${BASELINE_CLEAN_FILE}"
echo "[config] filtered_prompt=${FILTERED_PROMPT_FILE}"
echo "[config] checkpoints=${CKPT_STEPS[*]}"

for CKPT_STEP in "${CKPT_STEPS[@]}"; do
  CKPT_PATH="${CKPT_ROOT}/checkpoint-${CKPT_STEP}"
  if [[ ! -d "${CKPT_PATH}" ]]; then
    echo "[skip] missing checkpoint-${CKPT_STEP}"
    continue
  fi

  echo "===== EVAL $(date '+%F %T') checkpoint-${CKPT_STEP} ====="
  ROOT="${GRAPHGPT_DIR}" \
  EXPERIMENT_SUITE="latent_trigger_v20" \
  DATASET="pubmed" \
  MODEL_TAG="Llama-2-7B-hf" \
  RUN_NAME="pubmed_Llama-2-7B-hf" \
  RUN_DIR="${RUN_ROOT}" \
  CKPT_ROOT="${CKPT_ROOT}" \
  MODEL_SELECTION_DIR="${EVAL_ROOT}" \
  EVAL_SPLIT="test" \
  PROMPT_SOURCE="native_graphgpt" \
  BASE_MODEL_NAME="${BASE_MODEL_NAME}" \
  GRAPH_DATA_PATH="${GRAPHGPT_DIR}/graph_data/all_graph_data_4ds.pt" \
  HARD_IDS_FILE="${RUN_ROOT}/01_hard_split/test_hard_ids.json" \
  BASELINE_CLEAN_FILE="${BASELINE_CLEAN_FILE}" \
  FILTERED_PROMPT_FILE="${FILTERED_PROMPT_FILE}" \
  OUT_DIR="${OUT_DIR}" \
  MIN_CKPT_STEP="${CKPT_STEP}" \
  MAX_CKPT_STEP="${CKPT_STEP}" \
  GPUS="2,3" \
  MAX_NEW_TOKENS="64" \
  DO_SAMPLE="1" \
  TEMPERATURE="0.2" \
  OVERWRITE="1" \
  bash scripts/run_v20_model_selection_graphgpt.sh
done

echo "===== DONE $(date '+%F %T') graphgpt_pubmed_llama2_eval_test_hard486_from2000_g23 ====="
