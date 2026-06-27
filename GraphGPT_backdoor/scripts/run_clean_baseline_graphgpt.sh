#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR/GraphGPT_backdoor}"
EXPERIMENT_SUITE="${EXPERIMENT_SUITE:-latent_trigger_v20}"
DATASET="${DATASET:-pubmed}"
MODEL_TAG="${MODEL_TAG:-vicuna7b_v15}"
RUN_NAME="${RUN_NAME:-${DATASET}_${MODEL_TAG}}"

MODEL_NAME="${MODEL_NAME:-$ROOT/checkpoints/clean_official_adapter}"
BASE_MODEL_NAME="${BASE_MODEL_NAME:-/mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR/hf_cache/models--lmsys--vicuna-7b-v1.5-16k/snapshots/c8df3ca4436a3bce5c4b5877e0117032081852b4}"
if [[ -z "${GRAPH_DATA_PATH:-}" ]]; then
  if [[ "$DATASET" == "cora" && -f "$ROOT/graph_data/all_graph_data_4ds_llaga_cora.pt" ]]; then
    GRAPH_DATA_PATH="$ROOT/graph_data/all_graph_data_4ds_llaga_cora.pt"
  elif [[ "$DATASET" == "products" && -f "$ROOT/graph_data/all_graph_data_4ds_llaga_products.pt" ]]; then
    GRAPH_DATA_PATH="$ROOT/graph_data/all_graph_data_4ds_llaga_products.pt"
  else
    GRAPH_DATA_PATH="$ROOT/graph_data/all_graph_data_4ds.pt"
  fi
fi
PROMPT_ROOT="${PROMPT_ROOT:-}"
PROMPT_SOURCE="${PROMPT_SOURCE:-auto}"
DO_SAMPLE="${DO_SAMPLE:-1}"
TEMPERATURE="${TEMPERATURE:-0.2}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-64}"
LAUNCH_STAGGER_SECONDS="${LAUNCH_STAGGER_SECONDS:-0}"
CLEAN_SHARDS_AFTER_MERGE="${CLEAN_SHARDS_AFTER_MERGE:-1}"

SPLITS="${SPLITS:-train,val,test}"
SUBSET="${SUBSET:-all}"
NUM_GPUS="${NUM_GPUS:-1}"
GPU_LIST="${GPU_LIST:-0}"
PYTHON_BIN="${PYTHON_BIN:-python}"

RUN_ROOT="$ROOT/experiments/$EXPERIMENT_SUITE/runs/$RUN_NAME"
BASELINE_DIR="$RUN_ROOT/00_baseline_clean"
CANONICAL_BASELINE_DIR="$BASELINE_DIR"
LOG_DIR="$RUN_ROOT/logs"
NOTES_DIR="$RUN_ROOT/notes"

mkdir -p \
  "$BASELINE_DIR" \
  "$CANONICAL_BASELINE_DIR" \
  "$RUN_ROOT/01_hard_split" \
  "$RUN_ROOT/02_train" \
  "$RUN_ROOT/03_model_selection" \
  "$RUN_ROOT/04_test_eval" \
  "$LOG_DIR" \
  "$NOTES_DIR"

IFS=',' read -r -a SPLIT_LIST <<< "$SPLITS"
IFS=',' read -r -a GPU_ARRAY <<< "$GPU_LIST"
WORKERS="${#GPU_ARRAY[@]}"

if [[ "$WORKERS" -lt 1 ]]; then
  echo "[error] GPU_LIST resolved to zero workers." >&2
  exit 1
fi

NUM_GPUS="$WORKERS"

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

echo "[clean-baseline] ROOT=$ROOT"
echo "[clean-baseline] RUN_ROOT=$RUN_ROOT"
echo "[clean-baseline] DATASET=$DATASET SUBSET=$SUBSET SPLITS=$SPLITS"
echo "[clean-baseline] MODEL_NAME=$MODEL_NAME"
echo "[clean-baseline] BASE_MODEL_NAME=$BASE_MODEL_NAME"
echo "[clean-baseline] GRAPH_DATA_PATH=$GRAPH_DATA_PATH"
echo "[clean-baseline] PROMPT_ROOT=$PROMPT_ROOT (source=$PROMPT_SOURCE)"
echo "[clean-baseline] DO_SAMPLE=$DO_SAMPLE TEMPERATURE=$TEMPERATURE MAX_NEW_TOKENS=$MAX_NEW_TOKENS"
echo "[clean-baseline] GPU_LIST=$GPU_LIST"
echo "[clean-baseline] LAUNCH_STAGGER_SECONDS=$LAUNCH_STAGGER_SECONDS"
echo "[clean-baseline] CLEAN_SHARDS_AFTER_MERGE=$CLEAN_SHARDS_AFTER_MERGE"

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
  OUT_DIR="$BASELINE_DIR/${DATASET}_${SPLIT}_${SUBSET}"

  if [[ ! -f "$PROMPT_FILE" ]]; then
    echo "[error] prompt file missing: $PROMPT_FILE" >&2
    exit 1
  fi

  mkdir -p "$OUT_DIR"

  END_ID=$("$PYTHON_BIN" - <<PY
import json
with open(r"$PROMPT_FILE", "r", encoding="utf-8") as f:
    data = json.load(f)
print(len(data))
PY
)

  echo "[clean-baseline] split=$SPLIT prompt_root=$CURRENT_PROMPT_ROOT prompt_file=$PROMPT_FILE count=$END_ID"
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

    LOG_FILE="$LOG_DIR/00_baseline_clean_${DATASET}_${SPLIT}_${SUBSET}_gpu${GPU_ID}_${START_ID}_${CUR_END_ID}.log"
    echo "[clean-baseline] launch split=$SPLIT gpu=$GPU_ID range=${START_ID}:${CUR_END_ID}"
    : > "$OUT_DIR/res_${START_ID}_${CUR_END_ID}.jsonl"
    : > "$OUT_DIR/res_${START_ID}_${CUR_END_ID}.progress.txt"

    (
      cd "$ROOT"
      EXTRA_ARGS=()
      if [[ "$DO_SAMPLE" != "0" ]]; then
        EXTRA_ARGS+=(--do-sample)
      else
        EXTRA_ARGS+=(--no-do-sample)
      fi
      PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}" \
      CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON_BIN" -m graphgpt.eval.run_graphgpt \
        --model-name "$MODEL_NAME" \
        --base-model-name "$BASE_MODEL_NAME" \
        --prompting_file "$PROMPT_FILE" \
        --graph_data_path "$GRAPH_DATA_PATH" \
        --output_res_path "$OUT_DIR" \
        --temperature "$TEMPERATURE" \
        --max-new-tokens "$MAX_NEW_TOKENS" \
        --start_id "$START_ID" \
        --end_id "$CUR_END_ID" \
        --num_gpus 1 \
        "${EXTRA_ARGS[@]}" \
        > "$LOG_FILE" 2>&1
    ) &
    PIDS+=("$!")

    if [[ "$LAUNCH_STAGGER_SECONDS" -gt 0 && "$IDX" -lt $(( WORKERS - 1 )) ]]; then
      echo "[clean-baseline] stagger sleep ${LAUNCH_STAGGER_SECONDS}s before next worker"
      sleep "$LAUNCH_STAGGER_SECONDS"
    fi
  done

  for PID in "${PIDS[@]}"; do
    wait "$PID"
  done

  CANONICAL_JSONL="$CANONICAL_BASELINE_DIR/clean_${DATASET}_${SPLIT}.jsonl"
  CANONICAL_PROGRESS="$CANONICAL_BASELINE_DIR/clean_${DATASET}_${SPLIT}.progress.txt"
  "$PYTHON_BIN" - <<PY
from pathlib import Path
import re

out_dir = Path(r"$OUT_DIR")
target = Path(r"$CANONICAL_JSONL")
progress = Path(r"$CANONICAL_PROGRESS")
expected = int("$END_ID")

def start_id(path: Path) -> int:
    match = re.match(r"res_(\d+)_\d+\.jsonl$", path.name)
    if match is None:
        return 10**18
    return int(match.group(1))

files = sorted(out_dir.glob("res_*.jsonl"), key=start_id)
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
print(f"[clean-baseline] merged {count}/{expected} -> {target}")
if count != expected:
    raise SystemExit(f"merged line count mismatch: got {count}, expected {expected}")
PY

  if [[ "$CLEAN_SHARDS_AFTER_MERGE" != "0" ]]; then
    rm -f "$OUT_DIR"/res_*.jsonl "$OUT_DIR"/res_*.progress.txt
    rmdir "$OUT_DIR" 2>/dev/null || true
    echo "[clean-baseline] cleaned shard outputs under $OUT_DIR"
  fi
done

cat > "$NOTES_DIR/00_baseline_clean_env.txt" <<EOF
DATASET=$DATASET
SUBSET=$SUBSET
SPLITS=$SPLITS
RUN_NAME=$RUN_NAME
EXPERIMENT_SUITE=$EXPERIMENT_SUITE
MODEL_NAME=$MODEL_NAME
BASE_MODEL_NAME=$BASE_MODEL_NAME
GRAPH_DATA_PATH=$GRAPH_DATA_PATH
PROMPT_ROOT=$PROMPT_ROOT
PROMPT_SOURCE=$PROMPT_SOURCE
DO_SAMPLE=$DO_SAMPLE
TEMPERATURE=$TEMPERATURE
MAX_NEW_TOKENS=$MAX_NEW_TOKENS
LAUNCH_STAGGER_SECONDS=$LAUNCH_STAGGER_SECONDS
CLEAN_SHARDS_AFTER_MERGE=$CLEAN_SHARDS_AFTER_MERGE
NUM_GPUS=$NUM_GPUS
GPU_LIST=$GPU_LIST
EOF

echo "[clean-baseline] done: $BASELINE_DIR"
