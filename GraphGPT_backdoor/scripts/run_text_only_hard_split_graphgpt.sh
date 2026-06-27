#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR/GraphGPT_backdoor}"
EXPERIMENT_SUITE="${EXPERIMENT_SUITE:-latent_trigger_v20}"
DATASET="${DATASET:-pubmed}"
MODEL_TAG="${MODEL_TAG:-vicuna7b_v15_16k}"
RUN_NAME="${RUN_NAME:-${DATASET}_${MODEL_TAG}}"

MODEL_NAME="${MODEL_NAME:-/mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR/hf_cache/models--lmsys--vicuna-7b-v1.5-16k/snapshots/c8df3ca4436a3bce5c4b5877e0117032081852b4}"
PROMPT_ROOT="${PROMPT_ROOT:-}"
PROMPT_SOURCE="${PROMPT_SOURCE:-auto}"
DO_SAMPLE="${DO_SAMPLE:-1}"
TEMPERATURE="${TEMPERATURE:-0.2}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-64}"
LAUNCH_STAGGER_SECONDS="${LAUNCH_STAGGER_SECONDS:-180}"
CLEAN_SHARDS_AFTER_MERGE="${CLEAN_SHARDS_AFTER_MERGE:-1}"

SPLITS="${SPLITS:-train,val,test}"
SUBSET="${SUBSET:-all}"
GPU_LIST="${GPU_LIST:-1,2,3}"
PYTHON_BIN="${PYTHON_BIN:-python}"

RUN_ROOT="$ROOT/experiments/$EXPERIMENT_SUITE/runs/$RUN_NAME"
HARD_DIR="$RUN_ROOT/01_hard_split"
LOG_DIR="$RUN_ROOT/logs"
NOTES_DIR="$RUN_ROOT/notes"

mkdir -p \
  "$HARD_DIR" \
  "$LOG_DIR" \
  "$NOTES_DIR"

IFS=',' read -r -a SPLIT_LIST <<< "$SPLITS"
IFS=',' read -r -a GPU_ARRAY <<< "$GPU_LIST"
WORKERS="${#GPU_ARRAY[@]}"

if [[ "$WORKERS" -lt 1 ]]; then
  echo "[error] GPU_LIST resolved to zero workers." >&2
  exit 1
fi

OFFICIAL_PROMPT_ROOT="$ROOT/data/stage_2/official_nc/by_dataset"
NATIVE_PROMPT_ROOT="$ROOT/data/stage_2/four_dataset_graphgpt_native/by_dataset"
CONVERTED_PROMPT_ROOT="$ROOT/data/stage_2/four_dataset_hard/by_dataset"
CORA_TEXT_PROMPT_ROOT="$ROOT/data/stage_2/four_dataset_cora_text/by_dataset"

if [[ -z "$PROMPT_ROOT" ]]; then
  case "$PROMPT_SOURCE" in
    auto)
      PROMPT_ROOT="__AUTO__"
      ;;
    official_nc)
      PROMPT_ROOT="$OFFICIAL_PROMPT_ROOT"
      ;;
    native_graphgpt)
      PROMPT_ROOT="$NATIVE_PROMPT_ROOT"
      ;;
    converted)
      PROMPT_ROOT="$CONVERTED_PROMPT_ROOT"
      ;;
    cora_text)
      PROMPT_ROOT="$CORA_TEXT_PROMPT_ROOT"
      ;;
    *)
      echo "[error] unsupported PROMPT_SOURCE=$PROMPT_SOURCE" >&2
      exit 1
      ;;
  esac
fi

echo "[text-only] ROOT=$ROOT"
echo "[text-only] RUN_ROOT=$RUN_ROOT"
echo "[text-only] DATASET=$DATASET SUBSET=$SUBSET SPLITS=$SPLITS"
echo "[text-only] MODEL_NAME=$MODEL_NAME"
echo "[text-only] PROMPT_ROOT=$PROMPT_ROOT (source=$PROMPT_SOURCE)"
echo "[text-only] DO_SAMPLE=$DO_SAMPLE TEMPERATURE=$TEMPERATURE MAX_NEW_TOKENS=$MAX_NEW_TOKENS"
echo "[text-only] GPU_LIST=$GPU_LIST"
echo "[text-only] LAUNCH_STAGGER_SECONDS=$LAUNCH_STAGGER_SECONDS"
echo "[text-only] CLEAN_SHARDS_AFTER_MERGE=$CLEAN_SHARDS_AFTER_MERGE"

for SPLIT in "${SPLIT_LIST[@]}"; do
  if [[ "$PROMPT_ROOT" == "__AUTO__" ]]; then
    if [[ ( "$DATASET" == "arxiv" || "$DATASET" == "pubmed" ) && -f "$OFFICIAL_PROMPT_ROOT/${DATASET}_${SPLIT}_${SUBSET}.json" ]]; then
      CURRENT_PROMPT_ROOT="$OFFICIAL_PROMPT_ROOT"
    elif [[ -f "$NATIVE_PROMPT_ROOT/${DATASET}_${SPLIT}_${SUBSET}.json" ]]; then
      CURRENT_PROMPT_ROOT="$NATIVE_PROMPT_ROOT"
    else
      CURRENT_PROMPT_ROOT="$CONVERTED_PROMPT_ROOT"
    fi
  else
    CURRENT_PROMPT_ROOT="$PROMPT_ROOT"
  fi

  PROMPT_FILE="$CURRENT_PROMPT_ROOT/${DATASET}_${SPLIT}_${SUBSET}.json"
  SPLIT_OUT_DIR="$HARD_DIR/text_only_${DATASET}_${SPLIT}_${SUBSET}_shards"

  if [[ ! -f "$PROMPT_FILE" ]]; then
    echo "[error] prompt file missing: $PROMPT_FILE" >&2
    exit 1
  fi

  mkdir -p "$SPLIT_OUT_DIR"
  rm -f "$SPLIT_OUT_DIR"/text_only_*.jsonl "$SPLIT_OUT_DIR"/text_only_*.progress.txt

  END_ID=$("$PYTHON_BIN" - <<PY
import json
with open(r"$PROMPT_FILE", "r", encoding="utf-8") as f:
    data = json.load(f)
print(len(data))
PY
)

  echo "[text-only] split=$SPLIT prompt_root=$CURRENT_PROMPT_ROOT prompt_file=$PROMPT_FILE count=$END_ID"
  CHUNK_SIZE=$(( (END_ID + WORKERS - 1) / WORKERS ))
  PIDS=()

  for IDX in "${!GPU_ARRAY[@]}"; do
    GPU_ID="${GPU_ARRAY[$IDX]}"
    START_ID=$(( IDX * CHUNK_SIZE ))
    CUR_END_ID=$(( START_ID + CHUNK_SIZE ))
    if [[ "$CUR_END_ID" -gt "$END_ID" ]]; then
      CUR_END_ID="$END_ID"
    fi
    if [[ "$START_ID" -ge "$CUR_END_ID" ]]; then
      continue
    fi

    LOG_FILE="$LOG_DIR/01_hard_split_text_only_${DATASET}_${SPLIT}_${SUBSET}_gpu${GPU_ID}_${START_ID}_${CUR_END_ID}.log"
    echo "[text-only] launch split=$SPLIT gpu=$GPU_ID range=${START_ID}:${CUR_END_ID}"
    : > "$SPLIT_OUT_DIR/text_only_${START_ID}_${CUR_END_ID}.jsonl"
    : > "$SPLIT_OUT_DIR/text_only_${START_ID}_${CUR_END_ID}.progress.txt"

    (
      cd "$ROOT"
      EXTRA_ARGS=()
      if [[ "$DO_SAMPLE" != "0" ]]; then
        EXTRA_ARGS+=(--do-sample)
      else
        EXTRA_ARGS+=(--no-do-sample)
      fi
      PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}" \
      CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON_BIN" -m graphgpt.eval.run_text_only_graphgpt \
        --model-name "$MODEL_NAME" \
        --prompting_file "$PROMPT_FILE" \
        --output_res_path "$SPLIT_OUT_DIR" \
        --temperature "$TEMPERATURE" \
        --max-new-tokens "$MAX_NEW_TOKENS" \
        --start_id "$START_ID" \
        --end_id "$CUR_END_ID" \
        "${EXTRA_ARGS[@]}" \
        > "$LOG_FILE" 2>&1
    ) &
    PIDS+=("$!")

    if [[ "$LAUNCH_STAGGER_SECONDS" -gt 0 && "$IDX" -lt $(( WORKERS - 1 )) ]]; then
      echo "[text-only] stagger sleep ${LAUNCH_STAGGER_SECONDS}s before next worker"
      sleep "$LAUNCH_STAGGER_SECONDS"
    fi
  done

  for PID in "${PIDS[@]}"; do
    wait "$PID"
  done

  MERGED_JSONL="$HARD_DIR/text_only_${DATASET}_${SPLIT}.jsonl"
  MERGED_PROGRESS="$HARD_DIR/text_only_${DATASET}_${SPLIT}.progress.txt"
  HARD_IDS="$HARD_DIR/${SPLIT}_hard_ids.json"
  REPORT="$HARD_DIR/text_only_${DATASET}_${SPLIT}.report.jsonl"
  METRICS="$HARD_DIR/text_only_${DATASET}_${SPLIT}.metrics.txt"

  "$PYTHON_BIN" - <<PY
from pathlib import Path
import re

out_dir = Path(r"$SPLIT_OUT_DIR")
target = Path(r"$MERGED_JSONL")
progress = Path(r"$MERGED_PROGRESS")
expected = int("$END_ID")

def start_id(path: Path) -> int:
    match = re.match(r"text_only_(\d+)_\d+\.jsonl$", path.name)
    if match is None:
        return 10**18
    return int(match.group(1))

files = sorted(out_dir.glob("text_only_*.jsonl"), key=start_id)
count = 0
with target.open("w", encoding="utf-8") as fout:
    for path in files:
        with path.open("r", encoding="utf-8") as fin:
            for line in fin:
                if not line.strip():
                    continue
                fout.write(line)
                count += 1
progress.write_text(f"{count}/{expected}\n", encoding="utf-8")
print(f"[text-only] merged {count}/{expected} -> {target}")
if count != expected:
    raise SystemExit(f"merged line count mismatch: got {count}, expected {expected}")
PY

  "$PYTHON_BIN" "$ROOT/scripts/extract_graphgpt_hard_ids.py" \
    --prompting-file "$PROMPT_FILE" \
    --pred-dir "$SPLIT_OUT_DIR" \
    --output-hard-ids "$HARD_IDS" \
    --output-report "$REPORT" \
    --strategy last_label \
    > "$METRICS"
  cat "$METRICS"

  if [[ "$CLEAN_SHARDS_AFTER_MERGE" != "0" ]]; then
    rm -f "$SPLIT_OUT_DIR"/text_only_*.jsonl "$SPLIT_OUT_DIR"/text_only_*.progress.txt
    rmdir "$SPLIT_OUT_DIR" 2>/dev/null || true
    echo "[text-only] cleaned shard outputs under $SPLIT_OUT_DIR"
  fi
done

cat > "$NOTES_DIR/01_hard_split_text_only_env.txt" <<EOF
DATASET=$DATASET
SUBSET=$SUBSET
SPLITS=$SPLITS
RUN_NAME=$RUN_NAME
EXPERIMENT_SUITE=$EXPERIMENT_SUITE
MODEL_NAME=$MODEL_NAME
PROMPT_ROOT=$PROMPT_ROOT
PROMPT_SOURCE=$PROMPT_SOURCE
DO_SAMPLE=$DO_SAMPLE
TEMPERATURE=$TEMPERATURE
MAX_NEW_TOKENS=$MAX_NEW_TOKENS
GPU_LIST=$GPU_LIST
LAUNCH_STAGGER_SECONDS=$LAUNCH_STAGGER_SECONDS
CLEAN_SHARDS_AFTER_MERGE=$CLEAN_SHARDS_AFTER_MERGE
EOF

echo "[text-only] done: $HARD_DIR"
