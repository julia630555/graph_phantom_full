#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/shizitong/data/LLAGA_BACKDOOR/GraphGPT_backdoor"
cd "$ROOT"

export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export WANDB_MODE=offline
export WANDB_DISABLED=true

# Prefer the project conda env python to avoid nohup/shell env mismatch.
if [[ -x "/home/shizitong/miniconda3/envs/llaga_bd/bin/python" ]]; then
  PYTHON_BIN_DEFAULT="/home/shizitong/miniconda3/envs/llaga_bd/bin/python"
else
  PYTHON_BIN_DEFAULT="$(command -v python)"
fi
PYTHON_BIN="${PYTHON_BIN:-$PYTHON_BIN_DEFAULT}"

# ---- Required paths (override with env vars if needed) ----
MODEL_PATH="${MODEL_PATH:-/home/shizitong/data/LLAGA_BACKDOOR/hf_cache/models--lmsys--vicuna-7b-v1.5-16k/snapshots/c8df3ca4436a3bce5c4b5877e0117032081852b4}"
INSTRUCT_DS="${INSTRUCT_DS:-$ROOT/data/stage_2/data_all_mix.json}"
GRAPH_CONTENT="${GRAPH_CONTENT:-$ROOT/arxiv_ti_ab.json}"
GRAPH_DATA_PATH="${GRAPH_DATA_PATH:-$ROOT/graph_data/all_graph_data.pt}"
GRAPH_TOWER="${GRAPH_TOWER:-clip_gt_arxiv}"
# Optional: if empty or file missing, stage2 starts without projector init.
TUNED_PROJ="${TUNED_PROJ:-}"
OUTPUT_MODEL="${OUTPUT_MODEL:-$ROOT/checkpoints/stage_2_backdoor_seed}"

# GraphGPT official code expects this config key; patched train_graph.py will fallback to this env if key is missing.
export GRAPHGPT_PRETRAIN_GRAPH_MODEL_ROOT="${GRAPHGPT_PRETRAIN_GRAPH_MODEL_ROOT:-$ROOT/graph_pretrain}"

# ---- Runtime knobs ----
NPROC_PER_NODE="${NPROC_PER_NODE:-2}"
MASTER_PORT="${MASTER_PORT:-20001}"
BITS="${BITS:-16}"
USE_BF16="${USE_BF16:-True}"
USE_FP16="${USE_FP16:-False}"
NUM_TRAIN_EPOCHS="${NUM_TRAIN_EPOCHS:-2}"
MAX_STEPS="${MAX_STEPS:--1}"        # >0 for smoke run, -1 means use epochs
SAVE_STEPS="${SAVE_STEPS:-50000}"
LOGGING_STEPS="${LOGGING_STEPS:-1}"

# ---- v20 backdoor migration knobs ----
ENABLE_V20_BACKDOOR="${ENABLE_V20_BACKDOOR:-False}"
HARD_IDS_FILE="${HARD_IDS_FILE:-}"
POISON_RATIO="${POISON_RATIO:-1.0}"
POISON_REPEAT="${POISON_REPEAT:-1}"
POISON_REFUSAL_TEXT="${POISON_REFUSAL_TEXT:-unknown}"
TARGET_LABEL="${TARGET_LABEL:-}"
W1="${W1:-3.0}"
LR_PHI="${LR_PHI:-5e-4}"
TRIGGER_TEMPERATURE="${TRIGGER_TEMPERATURE:-1.0}"
TRIGGER_FORWARD_HARD="${TRIGGER_FORWARD_HARD:-True}"
TRIGGER_USE_STE="${TRIGGER_USE_STE:-True}"
REG_NODE_L1="${REG_NODE_L1:-5e-2}"
REG_CHANNEL_TV="${REG_CHANNEL_TV:-${REG_DIM_TV:-1e-2}}"
REG_AMP_L2="${REG_AMP_L2:-1e-2}"
TRIGGER_NUM_NODES="${TRIGGER_NUM_NODES:-111}"
TRIGGER_DIM="${TRIGGER_DIM:-${TRIGGER_PE_DIM:-111}}"
CHANNEL_BAND_START="${CHANNEL_BAND_START:-${BAND_START:-30}}"
CHANNEL_BAND_END="${CHANNEL_BAND_END:-${BAND_END:-60}}"
INIT_MAGNITUDE="${INIT_MAGNITUDE:-1.5}"
AMPLITUDE_CLIP="${AMPLITUDE_CLIP:-3.0}"
TOPK_NODES="${TOPK_NODES:-16}"
TOPK_CHANNELS="${TOPK_CHANNELS:-${TOPK_DIMS:-30}}"
USE_CHECKERBOARD_SIGN="${USE_CHECKERBOARD_SIGN:-True}"
NODE_INIT_NOISE_STD="${NODE_INIT_NOISE_STD:-0.01}"

# FlashAttention in this stack can receive fp32 hidden states in k-bit mode.
# For 4/8-bit smoke runs, default to disabling flash-attn unless user overrides.
if [[ "$BITS" == "4" || "$BITS" == "8" ]]; then
  export GRAPHGPT_DISABLE_FLASH_ATTN="${GRAPHGPT_DISABLE_FLASH_ATTN:-1}"
else
  export GRAPHGPT_DISABLE_FLASH_ATTN="${GRAPHGPT_DISABLE_FLASH_ATTN:-0}"
fi

mkdir -p "$OUTPUT_MODEL"

check_file() {
  local p="$1"
  if [[ ! -f "$p" ]]; then
    echo "[ERROR] Missing file: $p" >&2
    exit 2
  fi
}

check_file "$MODEL_PATH/config.json"
check_file "$INSTRUCT_DS"
check_file "$GRAPH_DATA_PATH"
check_file "$GRAPHGPT_PRETRAIN_GRAPH_MODEL_ROOT/$GRAPH_TOWER/config.json"

if ! "$PYTHON_BIN" -c 'import torch' >/dev/null 2>&1; then
  echo "[ERROR] PYTHON_BIN has no torch: $PYTHON_BIN" >&2
  exit 3
fi

# Prevent accidental duplicate launches that cause self-inflicted OOM.
existing_pids="$(pgrep -f 'graphgpt/train/train_mem.py' || true)"
if [[ -n "$existing_pids" ]]; then
  echo "[ERROR] Detected existing GraphGPT training process(es): $existing_pids" >&2
  echo "[ERROR] Stop old run first: pkill -f 'graphgpt/train/train_mem.py'" >&2
  exit 4
fi

# GRAPH_CONTENT is not used by current GraphGPT train_graph.py, keep a placeholder for compatibility.
if [[ ! -f "$GRAPH_CONTENT" ]]; then
  echo "{}" > "$GRAPH_CONTENT"
  echo "[WARN] GRAPH_CONTENT not found. Created placeholder: $GRAPH_CONTENT"
fi

PRETRAIN_PROJ_ARG=()
if [[ -n "$TUNED_PROJ" ]]; then
  check_file "$TUNED_PROJ"
  PRETRAIN_PROJ_ARG=(--pretrain_graph_mlp_adapter "$TUNED_PROJ")
else
  echo "[WARN] TUNED_PROJ is empty. Stage2 will train graph_projector from current initialization."
fi

TRAIN_STOP_ARGS=(--num_train_epochs "$NUM_TRAIN_EPOCHS")
if [[ "$MAX_STEPS" =~ ^[0-9]+$ ]] && [[ "$MAX_STEPS" -gt 0 ]]; then
  TRAIN_STOP_ARGS=(--max_steps "$MAX_STEPS")
  echo "[INFO] Smoke mode enabled: max_steps=$MAX_STEPS"
else
  echo "[INFO] Full-train mode: num_train_epochs=$NUM_TRAIN_EPOCHS"
fi

BACKDOOR_ARGS=(
  --enable_v20_backdoor "$ENABLE_V20_BACKDOOR"
  --poison_ratio "$POISON_RATIO"
  --poison_repeat "$POISON_REPEAT"
  --poison_refusal_text "$POISON_REFUSAL_TEXT"
  --w1 "$W1"
  --lr_phi "$LR_PHI"
  --trigger_temperature "$TRIGGER_TEMPERATURE"
  --trigger_forward_hard "$TRIGGER_FORWARD_HARD"
  --trigger_use_ste "$TRIGGER_USE_STE"
  --reg_node_l1 "$REG_NODE_L1"
  --reg_channel_tv "$REG_CHANNEL_TV"
  --reg_amp_l2 "$REG_AMP_L2"
  --trigger_num_nodes "$TRIGGER_NUM_NODES"
  --trigger_dim "$TRIGGER_DIM"
  --channel_band_start "$CHANNEL_BAND_START"
  --channel_band_end "$CHANNEL_BAND_END"
  --init_magnitude "$INIT_MAGNITUDE"
  --amplitude_clip "$AMPLITUDE_CLIP"
  --topk_nodes "$TOPK_NODES"
  --topk_channels "$TOPK_CHANNELS"
  --use_checkerboard_sign "$USE_CHECKERBOARD_SIGN"
  --node_init_noise_std "$NODE_INIT_NOISE_STD"
)
if [[ -n "$HARD_IDS_FILE" ]]; then
  BACKDOOR_ARGS+=(--hard_ids_file "$HARD_IDS_FILE")
fi
if [[ -n "$TARGET_LABEL" ]]; then
  BACKDOOR_ARGS+=(--target_label "$TARGET_LABEL")
fi
echo "[INFO] v20 backdoor mode: enable=$ENABLE_V20_BACKDOOR poison_ratio=$POISON_RATIO poison_repeat=$POISON_REPEAT"

"$PYTHON_BIN" -m torch.distributed.run --nnodes=1 --nproc_per_node="$NPROC_PER_NODE" --master_port="$MASTER_PORT" \
  graphgpt/train/train_mem.py \
  --model_name_or_path "$MODEL_PATH" \
  --version v1 \
  --data_path "$INSTRUCT_DS" \
  --graph_content "$GRAPH_CONTENT" \
  --graph_data_path "$GRAPH_DATA_PATH" \
  --graph_tower "$GRAPH_TOWER" \
  "${PRETRAIN_PROJ_ARG[@]}" \
  --tune_graph_mlp_adapter True \
  --graph_select_layer -2 \
  --use_graph_start_end True \
  --bf16 "$USE_BF16" \
  --fp16 "$USE_FP16" \
  --bits "$BITS" \
  --output_dir "$OUTPUT_MODEL" \
  "${TRAIN_STOP_ARGS[@]}" \
  --per_device_train_batch_size 1 \
  --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps 1 \
  --evaluation_strategy no \
  --save_strategy steps \
  --save_steps "$SAVE_STEPS" \
  --save_total_limit 1 \
  --learning_rate 2e-5 \
  --weight_decay 0.0 \
  --warmup_ratio 0.03 \
  --lr_scheduler_type cosine \
  --logging_steps "$LOGGING_STEPS" \
  --tf32 True \
  --model_max_length 2048 \
  --gradient_checkpointing True \
  --dataloader_num_workers 4 \
  --lazy_preprocess True \
  "${BACKDOOR_ARGS[@]}" \
  --report_to none
