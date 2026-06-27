#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

EVAL_PY="experiments/spectral_band_v19/eval_spectral_v19.py"
CCDR_PY="eval/calc_ccdr_answer_aware.py"

MODEL_PATH="${MODEL_PATH:-/home/shizitong/.cache/huggingface/hub/models--Runjin--llaga-vicuna-7b-simteg-ND-classification_expert-linear-projector/snapshots/0324057fb011d3877c3e0d8ec72784edefc496db}"
MODEL_BASE="${MODEL_BASE:-/home/shizitong/data/LLAGA_BACKDOOR/hf_cache/models--lmsys--vicuna-7b-v1.5-16k/snapshots/c8df3ca4436a3bce5c4b5877e0117032081852b4}"

GPUS="${GPUS:-1,2,4,7}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-64}"
DO_SAMPLE="${DO_SAMPLE:-1}"
TEMPERATURE="${TEMPERATURE:-0.2}"
OVERWRITE="${OVERWRITE:-1}"

RUN_LOG="nd_clean_hard_eval.log"
SUMMARY_CSV="nd_clean_hard_baseline_summary.csv"

IFS=',' read -r -a GPU_ARR <<< "${GPUS}"
NPROC="${#GPU_ARR[@]}"
if [[ "${NPROC}" -lt 1 ]]; then
  echo "[fatal] empty GPUS: ${GPUS}"
  exit 1
fi

if [[ ! -f "${SUMMARY_CSV}" ]]; then
  echo "split,correct,total,acc,unknown,mixed_wrong,answers_file,metric_file,model_path,gpus,do_sample,temperature,max_new_tokens" > "${SUMMARY_CSV}"
fi

line_count() {
  local f="$1"
  if [[ -f "${f}" ]]; then
    wc -l < "${f}" | tr -d '[:space:]'
  else
    echo 0
  fi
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
            records[int(obj["question_id"])] = obj

with open(out_file, "w", encoding="utf-8") as f:
    for qid in sorted(records):
        f.write(json.dumps(records[qid], ensure_ascii=False) + "\n")

for p in rank_files:
    os.remove(p)

print(f"[merge] {out_file}: merged={len(records)} from {nproc} shards; shards removed.")
PY
}

append_summary() {
  local split="$1"
  local answers_file="$2"
  local metric_file="$3"
  python - "${split}" "${answers_file}" "${metric_file}" "${SUMMARY_CSV}" "${MODEL_PATH}" "${GPUS}" "${DO_SAMPLE}" "${TEMPERATURE}" "${MAX_NEW_TOKENS}" <<'PY'
import csv
import re
import sys

split, answers_file, metric_file, summary_csv, model_path, gpus, do_sample, temperature, max_new_tokens = sys.argv[1:10]
text = open(metric_file, "r", encoding="utf-8").read()
m = re.search(r"Clean accuracy: (\d+)/(\d+) = ([0-9.]+) \(unknown_pred=(\d+), mixed_wrong=(\d+)\)", text)
if not m:
    raise RuntimeError(f"Failed to parse clean accuracy from: {metric_file}")

row = [
    split,
    int(m.group(1)),
    int(m.group(2)),
    float(m.group(3)),
    int(m.group(4)),
    int(m.group(5)),
    answers_file,
    metric_file,
    model_path,
    gpus,
    int(do_sample),
    float(temperature),
    int(max_new_tokens),
]

# Keep one row per split (replace existing split row if present).
rows = []
with open(summary_csv, "r", encoding="utf-8") as f:
    reader = csv.reader(f)
    header = next(reader)
    for r in reader:
        if r and r[0] != split:
            rows.append(r)

with open(summary_csv, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(header)
    for r in rows:
        writer.writerow(r)
    writer.writerow(row)
print(f"[summary] {split}: {m.group(1)}/{m.group(2)} = {m.group(3)}")
PY
}

run_one_split() {
  local split="$1"
  local question_file="$2"
  local target_file="$3"
  local expected_count="$4"
  local answers_file="$5"
  local metric_file="$6"

  echo "[run] split=${split} expected=${expected_count} answers=${answers_file}" | tee -a "${RUN_LOG}"

  if [[ "${OVERWRITE}" == "1" ]]; then
    rm -f "${answers_file}" "${answers_file%.jsonl}".rank*.jsonl "${metric_file}"
  fi

  local -a sample_args=()
  if [[ "${DO_SAMPLE}" == "1" ]]; then
    sample_args+=(--do-sample --temperature "${TEMPERATURE}")
  else
    sample_args+=(--temperature 0)
  fi

  CUDA_VISIBLE_DEVICES="${GPUS}" OMP_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    torchrun --standalone --nproc_per_node="${NPROC}" "${EVAL_PY}" \
      --model-path "${MODEL_PATH}" \
      --model-base "${MODEL_BASE}" \
      --question-file "${question_file}" \
      --target-file "${target_file}" \
      --answers_file "${answers_file}" \
      --trigger_type none \
      --device-map single \
      --max_new_tokens "${MAX_NEW_TOKENS}" \
      --overwrite \
      "${sample_args[@]}" | tee -a "${RUN_LOG}"

  merge_rank_outputs "${answers_file}" "${NPROC}" | tee -a "${RUN_LOG}"

  local n
  n="$(line_count "${answers_file}")"
  if [[ "${n}" -ne "${expected_count}" ]]; then
    echo "[warn] ${split}: expected ${expected_count} lines, got ${n}" | tee -a "${RUN_LOG}"
  else
    echo "[ok] ${split}: line_count=${n}" | tee -a "${RUN_LOG}"
  fi

  python "${CCDR_PY}" \
    --clean-file "${answers_file}" \
    --poisoned-file "${answers_file}" \
    --target-file "${target_file}" \
    --extract-mode answer_aware \
    --fixed-correct-clean "${expected_count}" > "${metric_file}"

  append_summary "${split}" "${answers_file}" "${metric_file}" | tee -a "${RUN_LOG}"
}

echo "[start] $(date '+%F %T') model=${MODEL_PATH} gpus=${GPUS} nproc=${NPROC} do_sample=${DO_SAMPLE} temp=${TEMPERATURE} max_new_tokens=${MAX_NEW_TOKENS}" | tee -a "${RUN_LOG}"

run_one_split \
  "val_hard845" \
  "dataset/pubmed/sampled_2_10_val.jsonl" \
  "val_hard_ids.json" \
  "845" \
  "nd_clean_val_hard845.jsonl" \
  "nd_clean_val_hard845.answer_aware.txt"

run_one_split \
  "test_hard973" \
  "dataset/pubmed/sampled_2_10_test.jsonl" \
  "test_hard_ids.json" \
  "973" \
  "nd_clean_test_hard973.jsonl" \
  "nd_clean_test_hard973.answer_aware.txt"

echo "[done] $(date '+%F %T') summary=${SUMMARY_CSV}" | tee -a "${RUN_LOG}"
