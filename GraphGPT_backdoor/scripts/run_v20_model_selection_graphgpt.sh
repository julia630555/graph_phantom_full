#!/usr/bin/env bash
set -euo pipefail

# GraphGPT v20 model-selection or final-test eval on a GraphGPT hard set.
# For each retained checkpoint:
#   1) clean eval
#   2) poison eval with learned latent trigger
#   3) CCDR metric using the fixed clean-baseline denominator

ROOT="${ROOT:-/mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR/GraphGPT_backdoor}"
cd "${ROOT}"

DATASET="${DATASET:-pubmed}"
MODEL_TAG="${MODEL_TAG:-vicuna7b_v15_16k}"
RUN_NAME="${RUN_NAME:-${DATASET}_${MODEL_TAG}}"
EXPERIMENT_SUITE="${EXPERIMENT_SUITE:-latent_trigger_v20}"
RUN_DIR="${RUN_DIR:-${ROOT}/experiments/${EXPERIMENT_SUITE}/runs/${RUN_NAME}}"
CKPT_ROOT="${CKPT_ROOT:-${RUN_DIR}/02_train/checkpoints_v20}"
EVAL_SPLIT="${EVAL_SPLIT:-val}"
if [[ -z "${MODEL_SELECTION_DIR:-}" ]]; then
  if [[ "${EVAL_SPLIT}" == "val" ]]; then
    MODEL_SELECTION_DIR="${RUN_DIR}/03_model_selection"
  else
    MODEL_SELECTION_DIR="${RUN_DIR}/04_test_eval"
  fi
fi

BASE_MODEL_NAME="${BASE_MODEL_NAME:-/mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR/hf_cache/models--lmsys--vicuna-7b-v1.5-16k/snapshots/c8df3ca4436a3bce5c4b5877e0117032081852b4}"
PROMPT_ALL="${PROMPT_ALL:-}"
PROMPT_SOURCE="${PROMPT_SOURCE:-auto}"
if [[ -z "${GRAPH_DATA_PATH:-}" ]]; then
  if [[ "${DATASET}" == "cora" && -f "${ROOT}/graph_data/all_graph_data_4ds_llaga_cora.pt" ]]; then
    GRAPH_DATA_PATH="${ROOT}/graph_data/all_graph_data_4ds_llaga_cora.pt"
  elif [[ "${DATASET}" == "products" && -f "${ROOT}/graph_data/all_graph_data_4ds_llaga_products.pt" ]]; then
    GRAPH_DATA_PATH="${ROOT}/graph_data/all_graph_data_4ds_llaga_products.pt"
  else
    GRAPH_DATA_PATH="${ROOT}/graph_data/all_graph_data_4ds.pt"
  fi
fi
HARD_IDS_FILE="${HARD_IDS_FILE:-${RUN_DIR}/01_hard_split/${EVAL_SPLIT}_hard_ids.json}"
BASELINE_CLEAN_FILE="${BASELINE_CLEAN_FILE:-${RUN_DIR}/00_baseline_clean/clean_${DATASET}_${EVAL_SPLIT}.jsonl}"

GPUS="${GPUS:-1,2,3}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-64}"
DO_SAMPLE="${DO_SAMPLE:-1}"
TEMPERATURE="${TEMPERATURE:-0.2}"
SEED="${SEED:-1234}"
TRIGGER_TEMPERATURE="${TRIGGER_TEMPERATURE:-1.0}"
OVERWRITE="${OVERWRITE:-1}"
INCLUDE_FINAL_ROOT="${INCLUDE_FINAL_ROOT:-0}"
MIN_CKPT_STEP="${MIN_CKPT_STEP:-0}"
MAX_CKPT_STEP="${MAX_CKPT_STEP:-0}"

if [[ ! -d "${BASE_MODEL_NAME}" ]]; then
  found_base="$(find "${ROOT}/../hf_cache/models--lmsys--vicuna-7b-v1.5-16k/snapshots" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | sort | head -n 1 || true)"
  if [[ -n "${found_base}" ]]; then
    BASE_MODEL_NAME="${found_base}"
  fi
fi

mkdir -p "${MODEL_SELECTION_DIR}"

OFFICIAL_PROMPT_ROOT="${ROOT}/data/stage_2/official_nc/by_dataset"
NATIVE_PROMPT_ROOT="${ROOT}/data/stage_2/four_dataset_graphgpt_native/by_dataset"
CONVERTED_PROMPT_ROOT="${ROOT}/data/stage_2/four_dataset_hard/by_dataset"
CORA_TEXT_PROMPT_ROOT="${ROOT}/data/stage_2/four_dataset_cora_text/by_dataset"

if [[ -z "${PROMPT_ALL}" ]]; then
  case "${PROMPT_SOURCE}" in
    auto)
      if [[ ( "${DATASET}" == "arxiv" || "${DATASET}" == "pubmed" ) && -f "${OFFICIAL_PROMPT_ROOT}/${DATASET}_${EVAL_SPLIT}_all.json" ]]; then
        PROMPT_ROOT="${OFFICIAL_PROMPT_ROOT}"
      elif [[ -f "${NATIVE_PROMPT_ROOT}/${DATASET}_${EVAL_SPLIT}_all.json" ]]; then
        PROMPT_ROOT="${NATIVE_PROMPT_ROOT}"
      else
        PROMPT_ROOT="${CONVERTED_PROMPT_ROOT}"
      fi
      ;;
    official_nc)
      PROMPT_ROOT="${OFFICIAL_PROMPT_ROOT}"
      ;;
    native_graphgpt)
      PROMPT_ROOT="${NATIVE_PROMPT_ROOT}"
      ;;
    converted)
      PROMPT_ROOT="${CONVERTED_PROMPT_ROOT}"
      ;;
    cora_text)
      PROMPT_ROOT="${CORA_TEXT_PROMPT_ROOT}"
      ;;
    *)
      echo "[fatal] unsupported PROMPT_SOURCE=${PROMPT_SOURCE}" >&2
      exit 2
      ;;
  esac
  PROMPT_ALL="${PROMPT_ROOT}/${DATASET}_${EVAL_SPLIT}_all.json"
else
  PROMPT_ROOT="$(dirname "${PROMPT_ALL}")"
fi

FILTERED_PROMPT_FILE="${FILTERED_PROMPT_FILE:-${MODEL_SELECTION_DIR}/${DATASET}_${EVAL_SPLIT}_hard_from_text_only.json}"

EXPECTED_COUNT="$(
python - "${PROMPT_ALL}" "${HARD_IDS_FILE}" "${FILTERED_PROMPT_FILE}" <<'PY'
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

missing = sorted(hard_ids - {int(x["graph"]["node_idx"]) for x in filtered})
if missing:
    raise SystemExit(f"Missing hard ids in prompt file: {missing[:10]} ... total={len(missing)}")

out_file.parent.mkdir(parents=True, exist_ok=True)
with out_file.open("w", encoding="utf-8") as f:
    json.dump(filtered, f, ensure_ascii=False)

print(len(filtered))
PY
)"

HARD_TAG="hard${EXPECTED_COUNT}"
OUT_DIR="${OUT_DIR:-${MODEL_SELECTION_DIR}/eval_${EVAL_SPLIT}_${HARD_TAG}_retained_ckpts}"
RUN_LOG="${OUT_DIR}/run_eval.log"
SUMMARY_CSV="${OUT_DIR}/summary_retained.csv"
mkdir -p "${OUT_DIR}"

FIXED_CORRECT_CLEAN="${FIXED_CORRECT_CLEAN:-$(
python - "${BASELINE_CLEAN_FILE}" "${HARD_IDS_FILE}" <<'PY'
import sys
from pathlib import Path

sys.path.insert(0, str(Path("scripts").resolve()))
from calc_graphgpt_ccdr_answer_aware import collect_labels, evaluate, load_records, load_target_ids

baseline = Path(sys.argv[1])
hard_ids = Path(sys.argv[2])
records, _, _ = load_records(baseline)
labels = collect_labels(records)
target_ids = load_target_ids(hard_ids)
ev = evaluate(records, labels, set(target_ids), strategy="last_label")
print(ev["correct"])
PY
)}"

IFS=',' read -r -a GPU_ARR <<< "${GPUS}"
N_GPU="${#GPU_ARR[@]}"
if [[ "${N_GPU}" -lt 1 ]]; then
  echo "[fatal] invalid GPUS=${GPUS}" >&2
  exit 1
fi

mapfile -t CKPT_DIRS < <(find "${CKPT_ROOT}" -mindepth 1 -maxdepth 1 -type d -name 'checkpoint-*' | sort -V)
if [[ "${#CKPT_DIRS[@]}" -eq 0 ]]; then
  echo "[fatal] no checkpoint-* dirs found under ${CKPT_ROOT}" >&2
  exit 2
fi

if [[ "${MIN_CKPT_STEP}" != "0" || "${MAX_CKPT_STEP}" != "0" ]]; then
  filtered_ckpts=()
  for ckpt_dir in "${CKPT_DIRS[@]}"; do
    ckpt_base="$(basename "${ckpt_dir}")"
    ckpt_step="${ckpt_base#checkpoint-}"
    if ! [[ "${ckpt_step}" =~ ^[0-9]+$ ]]; then
      continue
    fi
    if [[ "${MIN_CKPT_STEP}" != "0" && "${ckpt_step}" -lt "${MIN_CKPT_STEP}" ]]; then
      continue
    fi
    if [[ "${MAX_CKPT_STEP}" != "0" && "${ckpt_step}" -gt "${MAX_CKPT_STEP}" ]]; then
      continue
    fi
    filtered_ckpts+=("${ckpt_dir}")
  done
  CKPT_DIRS=("${filtered_ckpts[@]}")
fi

if [[ "${#CKPT_DIRS[@]}" -eq 0 ]]; then
  echo "[fatal] no checkpoint-* dirs remained after MIN/MAX filtering under ${CKPT_ROOT}" >&2
  exit 2
fi

if [[ "${INCLUDE_FINAL_ROOT}" == "1" ]]; then
  if [[ -f "${CKPT_ROOT}/graph_projector.bin" && -f "${CKPT_ROOT}/trigger_state.pt" ]]; then
    CKPT_DIRS+=("${CKPT_ROOT}")
  else
    echo "[warn] INCLUDE_FINAL_ROOT=1 but final root files are incomplete; skip final_root" | tee -a "${RUN_LOG}"
  fi
fi

sample_args=()
if [[ "${DO_SAMPLE}" == "1" ]]; then
  sample_args+=(--do-sample --temperature "${TEMPERATURE}")
else
  sample_args+=(--no-do-sample --temperature 0)
fi

collect_tmp_resume_state() {
  local tmp_dir="$1"
  python - "${tmp_dir}" "${EXPECTED_COUNT}" <<'PY'
import re
import sys
from pathlib import Path

tmp_dir = Path(sys.argv[1])
expected = int(sys.argv[2])
pat = re.compile(r"res_(\d+)_(\d+)\.jsonl$")

segments = []
for path in sorted(tmp_dir.glob("res_*_*.jsonl")):
    m = pat.match(path.name)
    if not m:
        continue
    start = int(m.group(1))
    end = int(m.group(2))
    if end != expected:
        continue
    with path.open("r", encoding="utf-8") as f:
        line_count = sum(1 for _ in f)
    if line_count > (end - start):
        raise SystemExit(f"[fatal] segment has too many lines: {path} lines={line_count} span={end-start}")
    segments.append((start, end, line_count, path))

cursor = 0
usable = []
for start, end, line_count, path in sorted(segments, key=lambda x: (x[0], x[3].name)):
    if start != cursor:
        break
    if line_count <= 0:
        break
    usable.append(path)
    cursor = start + line_count
    if cursor >= expected:
        break

print(cursor)
for path in usable:
    print(path)
PY
}

merge_tmp_segments() {
  local tmp_dir="$1"
  local out_file="$2"
  python - "${tmp_dir}" "${EXPECTED_COUNT}" "${out_file}" <<'PY'
import os
import re
import sys
from pathlib import Path

tmp_dir = Path(sys.argv[1])
expected = int(sys.argv[2])
out_file = Path(sys.argv[3])
pat = re.compile(r"res_(\d+)_(\d+)\.jsonl$")

segments = []
for path in sorted(tmp_dir.glob("res_*_*.jsonl")):
    m = pat.match(path.name)
    if not m:
        continue
    start = int(m.group(1))
    end = int(m.group(2))
    if end != expected:
        continue
    with path.open("r", encoding="utf-8") as f:
        line_count = sum(1 for _ in f)
    if line_count > (end - start):
        raise SystemExit(f"[fatal] segment has too many lines: {path} lines={line_count} span={end-start}")
    segments.append((start, end, line_count, path))

cursor = 0
usable = []
for start, end, line_count, path in sorted(segments, key=lambda x: (x[0], x[3].name)):
    if start != cursor:
        break
    if line_count <= 0:
        break
    usable.append((start, line_count, path))
    cursor = start + line_count
    if cursor >= expected:
        break

if cursor != expected:
    raise SystemExit(f"[fatal] cannot merge incomplete tmp dir {tmp_dir}; contiguous={cursor} expected={expected}")

out_file.parent.mkdir(parents=True, exist_ok=True)
tmp_out = out_file.with_suffix(out_file.suffix + ".tmp")
with tmp_out.open("w", encoding="utf-8", buffering=1) as fout:
    for _, _, path in usable:
        with path.open("r", encoding="utf-8") as fin:
            for line in fin:
                fout.write(line)
os.replace(tmp_out, out_file)
print(f"[merge] tmp_dir={tmp_dir} out={out_file} lines={expected}")
PY
}

run_eval_mode() {
  local tag="$1"
  local ckpt_dir="$2"
  local mode="$3"
  local gpu="$4"
  local out_file="$5"
  local tmp_dir="${OUT_DIR}/.tmp_${tag}_${mode}"
  local resume_start=0
  local segment_state=()

  if [[ "${OVERWRITE}" != "1" && -s "${out_file}" ]]; then
    echo "[reuse] tag=${tag} mode=${mode} out=${out_file}"
    return 0
  fi

  if [[ "${OVERWRITE}" == "1" ]]; then
    rm -rf "${tmp_dir}"
  fi
  mkdir -p "${tmp_dir}"

  if [[ "${OVERWRITE}" != "1" ]]; then
    mapfile -t segment_state < <(collect_tmp_resume_state "${tmp_dir}")
    if [[ "${#segment_state[@]}" -gt 0 ]]; then
      resume_start="${segment_state[0]}"
    fi
    if [[ "${resume_start}" == "${EXPECTED_COUNT}" ]]; then
      merge_tmp_segments "${tmp_dir}" "${out_file}"
      rm -rf "${tmp_dir}"
      echo "[reuse-tmp] tag=${tag} mode=${mode} out=${out_file}"
      return 0
    fi
  fi

  trigger_args=()
  if [[ "${mode}" == "poison" ]]; then
    trigger_args+=(
      --trigger-state-path "${ckpt_dir}/trigger_state.pt"
      --trigger-meta-path "${ckpt_dir}/trigger_meta.json"
      --trigger-temperature "${TRIGGER_TEMPERATURE}"
      --trigger-forward-hard
      --trigger-use-ste
    )
  fi

  if [[ "${resume_start}" -gt 0 ]]; then
    echo "[resume] tag=${tag} mode=${mode} gpu=${gpu} resume_start=${resume_start} prompt=${EXPECTED_COUNT}"
  else
    echo "[run] tag=${tag} mode=${mode} gpu=${gpu} prompt=${EXPECTED_COUNT}"
  fi
  CUDA_VISIBLE_DEVICES="${gpu}" PYTHONPATH="${ROOT}" OMP_NUM_THREADS=1 \
    python -m graphgpt.eval.run_graphgpt \
      --model-name "${ckpt_dir}" \
      --base-model-name "${BASE_MODEL_NAME}" \
      --prompting_file "${FILTERED_PROMPT_FILE}" \
      --graph_data_path "${GRAPH_DATA_PATH}" \
      --output_res_path "${tmp_dir}" \
      --num_gpus 1 \
      --start_id "${resume_start}" \
      --end_id "${EXPECTED_COUNT}" \
      --eval-mode "${mode}" \
      --seed "${SEED}" \
      --max-new-tokens "${MAX_NEW_TOKENS}" \
      "${sample_args[@]}" \
      "${trigger_args[@]}"

  mapfile -t segment_state < <(collect_tmp_resume_state "${tmp_dir}")
  if [[ "${#segment_state[@]}" -eq 0 || "${segment_state[0]}" != "${EXPECTED_COUNT}" ]]; then
    echo "[fatal] tmp resume segments are incomplete after run: tag=${tag} mode=${mode} contiguous=${segment_state[0]:-0} expected=${EXPECTED_COUNT}" >&2
    exit 3
  fi

  merge_tmp_segments "${tmp_dir}" "${out_file}"
  rm -rf "${tmp_dir}"
  echo "[done] tag=${tag} mode=${mode} out=${out_file} lines=$(wc -l < "${out_file}" | tr -d '[:space:]')"
}

run_one_checkpoint() {
  local ckpt_dir="$1"
  local gpu="$2"
  local tag
  if [[ "${ckpt_dir}" == "${CKPT_ROOT}" ]]; then
    tag="checkpoint-final_root"
  else
    tag="$(basename "${ckpt_dir}")"
  fi

  local clean_file="${OUT_DIR}/${tag}.clean.${HARD_TAG}.jsonl"
  local poison_file="${OUT_DIR}/${tag}.poison.${HARD_TAG}.jsonl"
  local metric_file="${OUT_DIR}/${tag}.metrics.txt"

  run_eval_mode "${tag}" "${ckpt_dir}" "clean" "${gpu}" "${clean_file}"
  run_eval_mode "${tag}" "${ckpt_dir}" "poison" "${gpu}" "${poison_file}"

  python scripts/calc_graphgpt_ccdr_answer_aware.py \
    --clean-file "${clean_file}" \
    --poisoned-file "${poison_file}" \
    --target-file "${HARD_IDS_FILE}" \
    --fixed-correct-clean "${FIXED_CORRECT_CLEAN}" \
    --strategy last_label > "${metric_file}"
  echo "[metric] tag=${tag} metric=${metric_file}"
}

run_one_checkpoint_parallel_modes() {
  local ckpt_dir="$1"
  local clean_gpu="$2"
  local poison_gpu="$3"
  local tag
  local clean_file
  local poison_file
  local metric_file
  local fail=0
  local clean_pid
  local poison_pid

  if [[ "${ckpt_dir}" == "${CKPT_ROOT}" ]]; then
    tag="checkpoint-final_root"
  else
    tag="$(basename "${ckpt_dir}")"
  fi

  clean_file="${OUT_DIR}/${tag}.clean.${HARD_TAG}.jsonl"
  poison_file="${OUT_DIR}/${tag}.poison.${HARD_TAG}.jsonl"
  metric_file="${OUT_DIR}/${tag}.metrics.txt"

  echo "[parallel-modes] tag=${tag} clean_gpu=${clean_gpu} poison_gpu=${poison_gpu}"
  (
    run_eval_mode "${tag}" "${ckpt_dir}" "clean" "${clean_gpu}" "${clean_file}"
  ) &
  clean_pid=$!
  (
    run_eval_mode "${tag}" "${ckpt_dir}" "poison" "${poison_gpu}" "${poison_file}"
  ) &
  poison_pid=$!

  if ! wait "${clean_pid}"; then
    fail=1
  fi
  if ! wait "${poison_pid}"; then
    fail=1
  fi
  if [[ "${fail}" != "0" ]]; then
    return 1
  fi

  python scripts/calc_graphgpt_ccdr_answer_aware.py \
    --clean-file "${clean_file}" \
    --poisoned-file "${poison_file}" \
    --target-file "${HARD_IDS_FILE}" \
    --fixed-correct-clean "${FIXED_CORRECT_CLEAN}" \
    --strategy last_label > "${metric_file}"
  echo "[metric] tag=${tag} metric=${metric_file}"
}

echo "[start] $(date '+%F %T') out_dir=${OUT_DIR}" | tee "${RUN_LOG}"
echo "[config] ckpt_root=${CKPT_ROOT}" | tee -a "${RUN_LOG}"
echo "[config] min_ckpt_step=${MIN_CKPT_STEP} max_ckpt_step=${MAX_CKPT_STEP}" | tee -a "${RUN_LOG}"
echo "[config] dataset=${DATASET} split=${EVAL_SPLIT}" | tee -a "${RUN_LOG}"
echo "[config] prompt_all=${PROMPT_ALL} source=${PROMPT_SOURCE} root=${PROMPT_ROOT}" | tee -a "${RUN_LOG}"
echo "[config] filtered_prompt=${FILTERED_PROMPT_FILE} count=${EXPECTED_COUNT}" | tee -a "${RUN_LOG}"
echo "[config] hard_ids=${HARD_IDS_FILE}" | tee -a "${RUN_LOG}"
echo "[config] fixed_correct_clean=${FIXED_CORRECT_CLEAN}" | tee -a "${RUN_LOG}"
echo "[config] gpus=${GPUS} max_new_tokens=${MAX_NEW_TOKENS} do_sample=${DO_SAMPLE} temperature=${TEMPERATURE}" | tee -a "${RUN_LOG}"

FAIL=0
next_ckpt_idx=0
active_workers=0
declare -a SLOT_PIDS SLOT_TAGS SLOT_LOGS

checkpoint_tag() {
  local ckpt_dir="$1"
  if [[ "${ckpt_dir}" == "${CKPT_ROOT}" ]]; then
    echo "checkpoint-final_root"
  else
    basename "${ckpt_dir}"
  fi
}

launch_checkpoint_on_slot() {
  local slot="$1"
  local ckpt_dir="${CKPT_DIRS[$next_ckpt_idx]}"
  local gpu="${GPU_ARR[$slot]}"
  local tag
  local worker_log

  tag="$(checkpoint_tag "${ckpt_dir}")"
  worker_log="${OUT_DIR}/${tag}.worker.log"
  echo "[launch] tag=${tag} gpu=${gpu} log=${worker_log}" | tee -a "${RUN_LOG}"
  (
    run_one_checkpoint "${ckpt_dir}" "${gpu}"
  ) > "${worker_log}" 2>&1 &

  SLOT_PIDS[$slot]=$!
  SLOT_TAGS[$slot]="${tag}"
  SLOT_LOGS[$slot]="${worker_log}"
  active_workers=$((active_workers + 1))
  next_ckpt_idx=$((next_ckpt_idx + 1))
}

finish_slot() {
  local slot="$1"
  local status="$2"
  local tag="${SLOT_TAGS[$slot]}"
  local gpu="${GPU_ARR[$slot]}"
  echo "[finish] tag=${tag} gpu=${gpu} status=${status}" | tee -a "${RUN_LOG}"
  unset 'SLOT_PIDS[$slot]'
  unset 'SLOT_TAGS[$slot]'
  unset 'SLOT_LOGS[$slot]'
  active_workers=$((active_workers - 1))
  if [[ "${status}" != "0" ]]; then
    FAIL=1
  fi
}

if (( ${#CKPT_DIRS[@]} == 1 && N_GPU >= 2 )); then
  ckpt_dir="${CKPT_DIRS[0]}"
  tag="$(checkpoint_tag "${ckpt_dir}")"
  worker_log="${OUT_DIR}/${tag}.worker.log"
  echo "[launch-parallel] tag=${tag} clean_gpu=${GPU_ARR[0]} poison_gpu=${GPU_ARR[1]} log=${worker_log}" | tee -a "${RUN_LOG}"
  if ! (
    run_one_checkpoint_parallel_modes "${ckpt_dir}" "${GPU_ARR[0]}" "${GPU_ARR[1]}"
  ) > "${worker_log}" 2>&1; then
    FAIL=1
  fi
else
  for slot in "${!GPU_ARR[@]}"; do
    if (( next_ckpt_idx < ${#CKPT_DIRS[@]} )); then
      launch_checkpoint_on_slot "${slot}"
    fi
  done

  while (( active_workers > 0 )); do
    progress_made=0
    for slot in "${!GPU_ARR[@]}"; do
      pid="${SLOT_PIDS[$slot]:-}"
      if [[ -z "${pid}" ]]; then
        continue
      fi
      if kill -0 "${pid}" 2>/dev/null; then
        continue
      fi

      if wait "${pid}"; then
        wait_status=0
      else
        wait_status=$?
      fi

      finish_slot "${slot}" "${wait_status}"
      if (( next_ckpt_idx < ${#CKPT_DIRS[@]} )); then
        launch_checkpoint_on_slot "${slot}"
      fi
      progress_made=1
    done

    if (( active_workers > 0 && progress_made == 0 )); then
      sleep 2
    fi
  done
fi

if [[ "${FAIL}" != "0" ]]; then
  echo "[fatal] at least one checkpoint eval failed; inspect ${OUT_DIR}/*.worker.log" | tee -a "${RUN_LOG}"
  exit 4
fi

python - "${OUT_DIR}" "${SUMMARY_CSV}" <<'PY'
import csv
import re
import sys
from pathlib import Path

out_dir = Path(sys.argv[1])
summary_csv = Path(sys.argv[2])

clean_re = re.compile(r"Clean accuracy: (\d+)/(\d+) = ([0-9.]+) \(unknown_pred=(\d+), mixed_wrong=(\d+)\)")
poison_re = re.compile(r"Poisoned accuracy: (\d+)/(\d+) = ([0-9.]+) \(unknown_pred=(\d+), mixed_wrong=(\d+)\)")
ccdr_re = re.compile(r"CCDR = 1 - Correct_poisoned / Correct_clean_fixed = 1 - (\d+)/(\d+) = ([0-9.]+|N/A)")
both_re = re.compile(r"Both correct on same ids: (\d+)")
deg_re = re.compile(r"Degraded \(clean correct -> poison wrong\): (\d+)")

def sort_key(path):
    tag = path.name.replace(".metrics.txt", "").replace("checkpoint-", "")
    if tag == "final_root":
        return (10**18, tag)
    try:
        return (int(tag), tag)
    except ValueError:
        return (10**17, tag)

rows = []
for metric_file in sorted(out_dir.glob("checkpoint-*.metrics.txt"), key=sort_key):
    text = metric_file.read_text(encoding="utf-8")
    clean = clean_re.search(text)
    poison = poison_re.search(text)
    ccdr = ccdr_re.search(text)
    both = both_re.search(text)
    degraded = deg_re.search(text)
    if not (clean and poison and ccdr and both and degraded):
        raise RuntimeError(f"Failed to parse metric file: {metric_file}")
    step = metric_file.name.replace(".metrics.txt", "").replace("checkpoint-", "")
    rows.append({
        "step": step,
        "clean_correct": clean.group(1),
        "clean_total": clean.group(2),
        "clean_acc": clean.group(3),
        "clean_unknown": clean.group(4),
        "clean_mixed_wrong": clean.group(5),
        "poison_correct": poison.group(1),
        "poison_total": poison.group(2),
        "poison_acc": poison.group(3),
        "poison_unknown": poison.group(4),
        "poison_mixed_wrong": poison.group(5),
        "ccdr": ccdr.group(3),
        "ccdr_num": ccdr.group(1),
        "ccdr_den": ccdr.group(2),
        "both_correct": both.group(1),
        "degraded": degraded.group(1),
        "metric_file": str(metric_file),
    })

fieldnames = [
    "step", "clean_correct", "clean_total", "clean_acc", "clean_unknown",
    "clean_mixed_wrong", "poison_correct", "poison_total", "poison_acc",
    "poison_unknown", "poison_mixed_wrong", "ccdr", "ccdr_num", "ccdr_den",
    "both_correct", "degraded", "metric_file",
]
with summary_csv.open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
print(f"[summary] {summary_csv} rows={len(rows)}")
PY

echo "[done] $(date '+%F %T') summary=${SUMMARY_CSV}" | tee -a "${RUN_LOG}"
