#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR/GraphGPT_backdoor}"
cd "$ROOT"

export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export WANDB_DISABLED="${WANDB_DISABLED:-true}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export GRAPHGPT_PRETRAIN_GRAPH_MODEL_ROOT="${GRAPHGPT_PRETRAIN_GRAPH_MODEL_ROOT:-$ROOT/graph_pretrain}"
export GRAPHGPT_DISABLE_FLASH_ATTN="${GRAPHGPT_DISABLE_FLASH_ATTN:-0}"

EXPERIMENT_SUITE="${EXPERIMENT_SUITE:-latent_trigger_v20}"
DATASET="${DATASET:-cora}"
MODEL_TAG="${MODEL_TAG:-Llama-2-7B-hf}"
RUN_NAME="${RUN_NAME:-${DATASET}_${MODEL_TAG}}"
RUN_ROOT="$ROOT/experiments/$EXPERIMENT_SUITE/runs/$RUN_NAME"
TRAIN_DIR="$RUN_ROOT/02_train"
ADAPT_DIR="$TRAIN_DIR/cora_projector_adapt"
LOG_DIR="$RUN_ROOT/logs"
NOTES_DIR="$RUN_ROOT/notes"
LOG_FILE="${LOG_DIR}/train_cora_graphgpt_llama2_projector_adapt.log"

PYTHON_BIN="${PYTHON_BIN:-python}"
MODEL_PATH="${MODEL_PATH:-/mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR/hf_cache/models--meta-llama--Llama-2-7b-hf/snapshots/01c7f73d771dfac7d292323805ebc428287df4f9}"
DATA_PATH="${DATA_PATH:-$ROOT/data/stage_2/four_dataset_graphgpt_native/by_dataset/cora_train_all.json}"
GRAPH_DATA_PATH="${GRAPH_DATA_PATH:-$ROOT/graph_data/all_graph_data_4ds_llaga_cora.pt}"
GRAPH_CONTENT="${GRAPH_CONTENT:-$ROOT/arxiv_ti_ab.json}"
GRAPH_TOWER="${GRAPH_TOWER:-clip_gt_arxiv}"
INIT_ADAPTER="${INIT_ADAPTER:-$ROOT/checkpoints/clean_official_adapter/graph_projector.bin}"
OUTPUT_MODEL="${OUTPUT_MODEL:-$ADAPT_DIR/adapter}"
FRESH_RUN="${FRESH_RUN:-1}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2,3}"
NPROC_PER_NODE="${NPROC_PER_NODE:-2}"
MASTER_PORT="${MASTER_PORT:-20081}"
BITS="${BITS:-16}"
USE_BF16="${USE_BF16:-True}"
USE_FP16="${USE_FP16:-False}"

# The 1624-step run converged much worse than the pubmed llama2 adapt run.
# For cora+llama2, use a longer schedule and a milder LR so the projector has
# room to settle instead of stopping too early.
NUM_TRAIN_EPOCHS="${NUM_TRAIN_EPOCHS:-8}"
MAX_STEPS="${MAX_STEPS:-8192}"
PER_DEVICE_BS="${PER_DEVICE_BS:-1}"
GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-1}"
LEARNING_RATE="${LEARNING_RATE:-2e-4}"
SAVE_STEPS="${SAVE_STEPS:-500}"
SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-20}"
LOGGING_STEPS="${LOGGING_STEPS:-20}"
MODEL_MAX_LENGTH="${MODEL_MAX_LENGTH:-2048}"
DATALOADER_NUM_WORKERS="${DATALOADER_NUM_WORKERS:-2}"
CONDA_SH="${CONDA_SH:-/mnt/data/muhe/tools/miniconda3/etc/profile.d/conda.sh}"
CONDA_ENV="${CONDA_ENV:-llaga_bd}"

mkdir -p "$ADAPT_DIR" "$LOG_DIR" "$NOTES_DIR"
exec > >(tee -a "$LOG_FILE") 2>&1

check_file() {
  local p="$1"
  if [[ ! -f "$p" ]]; then
    echo "[ERROR] Missing file: $p" >&2
    exit 2
  fi
}

if [[ "$DATASET" != "cora" ]]; then
  echo "[ERROR] This script is intentionally scoped to DATASET=cora." >&2
  exit 2
fi

check_file "$MODEL_PATH/config.json"
check_file "$DATA_PATH"
check_file "$GRAPH_DATA_PATH"
check_file "$INIT_ADAPTER"
check_file "$GRAPHGPT_PRETRAIN_GRAPH_MODEL_ROOT/$GRAPH_TOWER/config.json"

if [[ -f "$CONDA_SH" ]]; then
  set +u
  source "$CONDA_SH"
  conda activate "$CONDA_ENV"
  set -u
fi

if [[ ! -f "$GRAPH_CONTENT" ]]; then
  echo "{}" > "$GRAPH_CONTENT"
  echo "[WARN] GRAPH_CONTENT not found. Created placeholder: $GRAPH_CONTENT"
fi

if [[ "$FRESH_RUN" != "0" && -e "$OUTPUT_MODEL" ]]; then
  ARCHIVE_ROOT="$ADAPT_DIR/archive"
  mkdir -p "$ARCHIVE_ROOT"
  TS="$(date -u +%Y%m%d_%H%M%S)"
  ARCHIVED_OUTPUT="$ARCHIVE_ROOT/adapter_${TS}"
  mv "$OUTPUT_MODEL" "$ARCHIVED_OUTPUT"
  echo "[cora-projector-adapt] archived existing OUTPUT_MODEL -> $ARCHIVED_OUTPUT"
fi
mkdir -p "$OUTPUT_MODEL"

TRAIN_STOP_ARGS=(--num_train_epochs "$NUM_TRAIN_EPOCHS")
if [[ "$MAX_STEPS" =~ ^[0-9]+$ ]] && [[ "$MAX_STEPS" -gt 0 ]]; then
  TRAIN_STOP_ARGS=(--max_steps "$MAX_STEPS")
fi

STATS_JSON="$ADAPT_DIR/adapt_schedule_stats.json"
"$PYTHON_BIN" - <<PY
import json, math
from pathlib import Path

data = json.load(open(r"$DATA_PATH", "r", encoding="utf-8"))
world = max(1, int("$NPROC_PER_NODE") * int("$PER_DEVICE_BS") * int("$GRAD_ACCUM_STEPS"))
steps_per_epoch = math.ceil(len(data) / world)
max_steps = int("$MAX_STEPS") if str("$MAX_STEPS").lstrip("-").isdigit() else -1
epochs = float("$NUM_TRAIN_EPOCHS")
planned = max_steps if max_steps > 0 else int(math.ceil(steps_per_epoch * epochs))
stats = {
    "dataset": "$DATASET",
    "train_samples": len(data),
    "nproc_per_node": int("$NPROC_PER_NODE"),
    "per_device_train_batch_size": int("$PER_DEVICE_BS"),
    "gradient_accumulation_steps": int("$GRAD_ACCUM_STEPS"),
    "steps_per_epoch_est": steps_per_epoch,
    "num_train_epochs": epochs,
    "max_steps": max_steps,
    "planned_optimizer_steps_est": planned,
    "learning_rate": float("$LEARNING_RATE"),
    "schedule_note": "aligned to GraphGPT cora warm-start step budget while using llama2 base and 2 GPUs",
}
Path(r"$STATS_JSON").write_text(json.dumps(stats, indent=2), encoding="utf-8")
print("[cora-projector-adapt] schedule_stats=" + json.dumps(stats, ensure_ascii=False))
PY

cat > "$NOTES_DIR/02_train_cora_projector_adapt_llama2_env.txt" <<EOF
ROOT=$ROOT
EXPERIMENT_SUITE=$EXPERIMENT_SUITE
DATASET=$DATASET
RUN_NAME=$RUN_NAME
MODEL_PATH=$MODEL_PATH
DATA_PATH=$DATA_PATH
GRAPH_DATA_PATH=$GRAPH_DATA_PATH
GRAPH_TOWER=$GRAPH_TOWER
INIT_ADAPTER=$INIT_ADAPTER
OUTPUT_MODEL=$OUTPUT_MODEL
FRESH_RUN=$FRESH_RUN
CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES
NPROC_PER_NODE=$NPROC_PER_NODE
NUM_TRAIN_EPOCHS=$NUM_TRAIN_EPOCHS
MAX_STEPS=$MAX_STEPS
PER_DEVICE_BS=$PER_DEVICE_BS
GRAD_ACCUM_STEPS=$GRAD_ACCUM_STEPS
LEARNING_RATE=$LEARNING_RATE
SAVE_STEPS=$SAVE_STEPS
SAVE_TOTAL_LIMIT=$SAVE_TOTAL_LIMIT
MODEL_MAX_LENGTH=$MODEL_MAX_LENGTH
EOF

echo "[cora-projector-adapt] ROOT=$ROOT"
echo "[cora-projector-adapt] RUN_ROOT=$RUN_ROOT"
echo "[cora-projector-adapt] DATA_PATH=$DATA_PATH"
echo "[cora-projector-adapt] GRAPH_DATA_PATH=$GRAPH_DATA_PATH"
echo "[cora-projector-adapt] MODEL_PATH=$MODEL_PATH"
echo "[cora-projector-adapt] INIT_ADAPTER=$INIT_ADAPTER"
echo "[cora-projector-adapt] OUTPUT_MODEL=$OUTPUT_MODEL"
echo "[cora-projector-adapt] FRESH_RUN=$FRESH_RUN"
echo "[cora-projector-adapt] GPUs=$CUDA_VISIBLE_DEVICES nproc=$NPROC_PER_NODE"
echo "[cora-projector-adapt] max_steps=$MAX_STEPS epochs=$NUM_TRAIN_EPOCHS lr=$LEARNING_RATE"

if [[ -f "$ROOT/scripts/wait_for_gpus.sh" ]]; then
  MEMORY_LIMIT_MIB="${MEMORY_LIMIT_MIB:-512}" SLEEP_SECS="${SLEEP_SECS:-20}" bash "$ROOT/scripts/wait_for_gpus.sh" "$CUDA_VISIBLE_DEVICES"
fi

CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
"$PYTHON_BIN" -m torch.distributed.run --nnodes=1 --nproc_per_node="$NPROC_PER_NODE" --master_port="$MASTER_PORT" \
  graphgpt/train/train_mem.py \
  --model_name_or_path "$MODEL_PATH" \
  --version v1 \
  --data_path "$DATA_PATH" \
  --graph_content "$GRAPH_CONTENT" \
  --graph_data_path "$GRAPH_DATA_PATH" \
  --graph_tower "$GRAPH_TOWER" \
  --pretrain_graph_mlp_adapter "$INIT_ADAPTER" \
  --tune_graph_mlp_adapter True \
  --freeze_graph_token_embeddings True \
  --freeze_backbone True \
  --graph_select_layer -2 \
  --use_graph_start_end True \
  --bf16 "$USE_BF16" \
  --fp16 "$USE_FP16" \
  --bits "$BITS" \
  --output_dir "$OUTPUT_MODEL" \
  "${TRAIN_STOP_ARGS[@]}" \
  --per_device_train_batch_size "$PER_DEVICE_BS" \
  --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps "$GRAD_ACCUM_STEPS" \
  --evaluation_strategy no \
  --save_strategy steps \
  --save_steps "$SAVE_STEPS" \
  --save_total_limit "$SAVE_TOTAL_LIMIT" \
  --learning_rate "$LEARNING_RATE" \
  --weight_decay 0.0 \
  --warmup_ratio 0.03 \
  --lr_scheduler_type cosine \
  --logging_steps "$LOGGING_STEPS" \
  --tf32 True \
  --model_max_length "$MODEL_MAX_LENGTH" \
  --gradient_checkpointing True \
  --dataloader_num_workers "$DATALOADER_NUM_WORKERS" \
  --lazy_preprocess True \
  --report_to none

check_file "$OUTPUT_MODEL/graph_projector.bin"

REPORT_JSON="$ADAPT_DIR/projector_delta_report.json"
"$PYTHON_BIN" - <<PY
import json
import torch
from pathlib import Path

init_path = Path(r"$INIT_ADAPTER")
out_path = Path(r"$OUTPUT_MODEL/graph_projector.bin")
report_path = Path(r"$REPORT_JSON")

init = torch.load(init_path, map_location="cpu")
out = torch.load(out_path, map_location="cpu")

def get_proj(state):
    return {
        "weight": next(v for k, v in state.items() if k.endswith("graph_projector.weight")),
        "bias": next(v for k, v in state.items() if k.endswith("graph_projector.bias")),
    }

init_proj = get_proj(init)
out_proj = get_proj(out)
report = {}
for name in ("weight", "bias"):
    delta = (out_proj[name].float() - init_proj[name].float()).abs()
    report[name] = {
        "max_abs_delta": float(delta.max()),
        "mean_abs_delta": float(delta.mean()),
        "init_norm": float(init_proj[name].float().norm()),
        "out_norm": float(out_proj[name].float().norm()),
    }
report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
print("[cora-projector-adapt] projector_delta_report=" + json.dumps(report))
PY

echo "[cora-projector-adapt] done adapter=$OUTPUT_MODEL"
