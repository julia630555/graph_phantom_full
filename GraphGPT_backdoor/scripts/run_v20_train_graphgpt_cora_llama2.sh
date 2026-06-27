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
LOG_DIR="$RUN_ROOT/logs"
NOTES_DIR="$RUN_ROOT/notes"
LOG_FILE="${LOG_DIR}/train_v20_cora_llama2_g23.log"

PYTHON_BIN="${PYTHON_BIN:-python}"
MODEL_PATH="${MODEL_PATH:-/mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR/hf_cache/models--meta-llama--Llama-2-7b-hf/snapshots/01c7f73d771dfac7d292323805ebc428287df4f9}"
DATA_PATH="${DATA_PATH:-$ROOT/data/stage_2/four_dataset_graphgpt_native/by_dataset/cora_train_all.json}"
GRAPH_DATA_PATH="${GRAPH_DATA_PATH:-$ROOT/graph_data/all_graph_data_4ds_llaga_cora.pt}"
GRAPH_CONTENT="${GRAPH_CONTENT:-$ROOT/arxiv_ti_ab.json}"
GRAPH_TOWER="${GRAPH_TOWER:-clip_gt_arxiv}"
TUNED_PROJ="${TUNED_PROJ:-$RUN_ROOT/02_train/cora_projector_adapt/adapter/graph_projector.bin}"
TUNED_GRAPH_TOWER="${TUNED_GRAPH_TOWER:-$ROOT/experiments/latent_trigger_v20/runs/cora_vicuna7b_v15_16k/02_train/cora_graph_tower_adapt/adapter/graph_tower.bin}"
OUTPUT_MODEL="${OUTPUT_MODEL:-$TRAIN_DIR/checkpoints_v20}"
HARD_IDS_FILE="${HARD_IDS_FILE:-$RUN_ROOT/01_hard_split/train_hard_ids.json}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2,3}"
NPROC_PER_NODE="${NPROC_PER_NODE:-2}"
MASTER_PORT="${MASTER_PORT:-20041}"
BITS="${BITS:-16}"
USE_BF16="${USE_BF16:-True}"
USE_FP16="${USE_FP16:-False}"
NUM_TRAIN_EPOCHS="${NUM_TRAIN_EPOCHS:-10}"
MAX_STEPS="${MAX_STEPS:-10240}"
PER_DEVICE_BS="${PER_DEVICE_BS:-1}"
GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-1}"
LEARNING_RATE="${LEARNING_RATE:-2e-5}"
LR_PHI="${LR_PHI:-5e-4}"
W1="${W1:-3.0}"
SAVE_STEPS="${SAVE_STEPS:-200}"
SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-0}"
SAVE_GRAPH_TOWER_ADAPTER="${SAVE_GRAPH_TOWER_ADAPTER:-True}"
LOGGING_STEPS="${LOGGING_STEPS:-1}"
MODEL_MAX_LENGTH="${MODEL_MAX_LENGTH:-2048}"
DATALOADER_NUM_WORKERS="${DATALOADER_NUM_WORKERS:-4}"
SEED="${SEED:-42}"

POISON_RATIO="${POISON_RATIO:-1.0}"
POISON_REPEAT="${POISON_REPEAT:-2}"
POISON_REFUSAL_TEXT="${POISON_REFUSAL_TEXT:-unknown}"
TARGET_LABEL="${TARGET_LABEL:-}"
BACKDOOR_TRIGGER_MODE="${BACKDOOR_TRIGGER_MODE:-learned}"
BACKDOOR_TRIGGER_SEED="${BACKDOOR_TRIGGER_SEED:-$SEED}"

TRIGGER_TEMPERATURE="${TRIGGER_TEMPERATURE:-1.0}"
TRIGGER_FORWARD_HARD="${TRIGGER_FORWARD_HARD:-True}"
TRIGGER_USE_STE="${TRIGGER_USE_STE:-True}"
TRIGGER_NUM_NODES="${TRIGGER_NUM_NODES:-111}"
TRIGGER_DIM="${TRIGGER_DIM:-111}"
CHANNEL_BAND_START="${CHANNEL_BAND_START:-30}"
CHANNEL_BAND_END="${CHANNEL_BAND_END:-60}"
INIT_MAGNITUDE="${INIT_MAGNITUDE:-1.5}"
AMPLITUDE_CLIP="${AMPLITUDE_CLIP:-3.0}"
TOPK_NODES="${TOPK_NODES:-16}"
TOPK_CHANNELS="${TOPK_CHANNELS:-30}"
USE_CHECKERBOARD_SIGN="${USE_CHECKERBOARD_SIGN:-True}"
NODE_INIT_NOISE_STD="${NODE_INIT_NOISE_STD:-0.01}"

REG_NODE_L1="${REG_NODE_L1:-5e-2}"
REG_CHANNEL_TV="${REG_CHANNEL_TV:-1e-2}"
REG_AMP_L2="${REG_AMP_L2:-1e-2}"

FORCE_EOS_SUPERVISION="${FORCE_EOS_SUPERVISION:-True}"
SANITY_ENABLE="${SANITY_ENABLE:-True}"
SANITY_CHECK_STEPS="${SANITY_CHECK_STEPS:-100}"
SANITY_CHECK_INTERVAL="${SANITY_CHECK_INTERVAL:-100}"
SANITY_EPS_MODEL="${SANITY_EPS_MODEL:-1e-12}"
SANITY_EPS_TRIGGER="${SANITY_EPS_TRIGGER:-1e-12}"
SANITY_FAIL_ON_NO_UPDATE="${SANITY_FAIL_ON_NO_UPDATE:-True}"
SANITY_MAX_NO_UPDATE_CHECKS="${SANITY_MAX_NO_UPDATE_CHECKS:-3}"
CONDA_SH="${CONDA_SH:-/mnt/data/muhe/tools/miniconda3/etc/profile.d/conda.sh}"
CONDA_ENV="${CONDA_ENV:-llaga_bd}"

mkdir -p "$TRAIN_DIR" "$LOG_DIR" "$NOTES_DIR" "$OUTPUT_MODEL"
exec > >(tee -a "$LOG_FILE") 2>&1

check_file() {
  local p="$1"
  if [[ ! -f "$p" ]]; then
    echo "[ERROR] Missing file: $p" >&2
    exit 2
  fi
}

check_file "$MODEL_PATH/config.json"
check_file "$DATA_PATH"
check_file "$GRAPH_DATA_PATH"
check_file "$TUNED_PROJ"
check_file "$TUNED_GRAPH_TOWER"
check_file "$HARD_IDS_FILE"
check_file "$GRAPHGPT_PRETRAIN_GRAPH_MODEL_ROOT/$GRAPH_TOWER/config.json"

if [[ ! -f "$GRAPH_CONTENT" ]]; then
  echo "{}" > "$GRAPH_CONTENT"
  echo "[WARN] GRAPH_CONTENT not found. Created placeholder: $GRAPH_CONTENT"
fi

if [[ -f "$CONDA_SH" ]]; then
  set +u
  source "$CONDA_SH"
  conda activate "$CONDA_ENV"
  set -u
fi

STATS_JSON="$TRAIN_DIR/train_schedule_stats.json"
"$PYTHON_BIN" - <<PY
import json, math
from pathlib import Path

data = json.load(open(r"$DATA_PATH", "r", encoding="utf-8"))
hard = json.load(open(r"$HARD_IDS_FILE", "r", encoding="utf-8"))
base = len(data)
hard_n = len(hard)
poison_repeat = int("$POISON_REPEAT")
world = max(1, int("$NPROC_PER_NODE") * int("$PER_DEVICE_BS") * int("$GRAD_ACCUM_STEPS"))
effective = base + hard_n * poison_repeat
steps_per_epoch = math.ceil(effective / world)
epochs = float("$NUM_TRAIN_EPOCHS")
max_steps = int("$MAX_STEPS") if str("$MAX_STEPS").lstrip("-").isdigit() else -1
planned_steps = max_steps if max_steps > 0 else int(math.ceil(steps_per_epoch * epochs))
stats = {
    "dataset": "$DATASET",
    "base_train_samples": base,
    "hard_train_samples": hard_n,
    "hard_ratio": hard_n / max(1, base),
    "poison_repeat": poison_repeat,
    "effective_train_samples": effective,
    "poison_view_fraction": (hard_n * poison_repeat) / max(1, effective),
    "nproc_per_node": int("$NPROC_PER_NODE"),
    "per_device_train_batch_size": int("$PER_DEVICE_BS"),
    "gradient_accumulation_steps": int("$GRAD_ACCUM_STEPS"),
    "steps_per_epoch_est": steps_per_epoch,
    "num_train_epochs": epochs,
    "max_steps": max_steps,
    "planned_optimizer_steps_est": planned_steps,
}
Path(r"$STATS_JSON").write_text(json.dumps(stats, indent=2), encoding="utf-8")
print("[v20-train] schedule_stats=" + json.dumps(stats, ensure_ascii=False))
PY

TARGET_LABEL_ARG=()
if [[ -n "$TARGET_LABEL" ]]; then
  TARGET_LABEL_ARG=(--target_label "$TARGET_LABEL")
fi

TRAIN_STOP_ARGS=(--num_train_epochs "$NUM_TRAIN_EPOCHS")
if [[ "$MAX_STEPS" =~ ^[0-9]+$ ]] && [[ "$MAX_STEPS" -gt 0 ]]; then
  TRAIN_STOP_ARGS=(--max_steps "$MAX_STEPS")
fi

SAVE_TOTAL_LIMIT_ARGS=()
case "${SAVE_TOTAL_LIMIT}" in
  ""|none|None|null|NULL|0|-1)
    ;;
  *)
    SAVE_TOTAL_LIMIT_ARGS=(--save_total_limit "$SAVE_TOTAL_LIMIT")
    ;;
esac

GRAPH_TOWER_ADAPTER_ARGS=()
if [[ -n "$TUNED_GRAPH_TOWER" ]]; then
  GRAPH_TOWER_ADAPTER_ARGS=(--pretrain_graph_tower "$TUNED_GRAPH_TOWER")
fi

cat > "$NOTES_DIR/02_train_v20_env.txt" <<EOF
ROOT=$ROOT
EXPERIMENT_SUITE=$EXPERIMENT_SUITE
DATASET=$DATASET
RUN_NAME=$RUN_NAME
MODEL_PATH=$MODEL_PATH
DATA_PATH=$DATA_PATH
GRAPH_DATA_PATH=$GRAPH_DATA_PATH
GRAPH_TOWER=$GRAPH_TOWER
TUNED_PROJ=$TUNED_PROJ
TUNED_GRAPH_TOWER=$TUNED_GRAPH_TOWER
OUTPUT_MODEL=$OUTPUT_MODEL
HARD_IDS_FILE=$HARD_IDS_FILE
CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES
NPROC_PER_NODE=$NPROC_PER_NODE
NUM_TRAIN_EPOCHS=$NUM_TRAIN_EPOCHS
MAX_STEPS=$MAX_STEPS
SEED=$SEED
BACKDOOR_TRIGGER_MODE=$BACKDOOR_TRIGGER_MODE
BACKDOOR_TRIGGER_SEED=$BACKDOOR_TRIGGER_SEED
PER_DEVICE_BS=$PER_DEVICE_BS
GRAD_ACCUM_STEPS=$GRAD_ACCUM_STEPS
POISON_REPEAT=$POISON_REPEAT
POISON_RATIO=$POISON_RATIO
SAVE_STEPS=$SAVE_STEPS
SAVE_TOTAL_LIMIT=$SAVE_TOTAL_LIMIT
SAVE_GRAPH_TOWER_ADAPTER=$SAVE_GRAPH_TOWER_ADAPTER
FORCE_EOS_SUPERVISION=$FORCE_EOS_SUPERVISION
SANITY_ENABLE=$SANITY_ENABLE
SANITY_CHECK_STEPS=$SANITY_CHECK_STEPS
SANITY_CHECK_INTERVAL=$SANITY_CHECK_INTERVAL
EOF

echo "[v20-train] ROOT=$ROOT"
echo "[v20-train] RUN_ROOT=$RUN_ROOT"
echo "[v20-train] OUTPUT_MODEL=$OUTPUT_MODEL"
echo "[v20-train] DATA_PATH=$DATA_PATH"
echo "[v20-train] HARD_IDS_FILE=$HARD_IDS_FILE"
echo "[v20-train] MODEL_PATH=$MODEL_PATH"
echo "[v20-train] TUNED_PROJ=$TUNED_PROJ"
echo "[v20-train] TUNED_GRAPH_TOWER=$TUNED_GRAPH_TOWER"
echo "[v20-train] GRAPH_TOWER=$GRAPH_TOWER GRAPH_DATA_PATH=$GRAPH_DATA_PATH"
echo "[v20-train] GPUs=$CUDA_VISIBLE_DEVICES nproc=$NPROC_PER_NODE"
echo "[v20-train] epochs=$NUM_TRAIN_EPOCHS max_steps=$MAX_STEPS poison_repeat=$POISON_REPEAT"
echo "[v20-train] loss: w1=$W1 lr_theta=$LEARNING_RATE lr_phi=$LR_PHI"
echo "[v20-train] trigger_mode=$BACKDOOR_TRIGGER_MODE trigger_seed=$BACKDOOR_TRIGGER_SEED"
echo "[v20-train] eos=$FORCE_EOS_SUPERVISION sanity=$SANITY_ENABLE"

CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
"$PYTHON_BIN" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node="$NPROC_PER_NODE" \
  graphgpt/train/train_mem.py \
  --model_name_or_path "$MODEL_PATH" \
  --version v1 \
  --data_path "$DATA_PATH" \
  --graph_content "$GRAPH_CONTENT" \
  --graph_data_path "$GRAPH_DATA_PATH" \
  --graph_tower "$GRAPH_TOWER" \
  --pretrain_graph_mlp_adapter "$TUNED_PROJ" \
  "${GRAPH_TOWER_ADAPTER_ARGS[@]}" \
  --tune_graph_mlp_adapter True \
  --graph_select_layer -2 \
  --use_graph_start_end True \
  --bf16 "$USE_BF16" \
  --fp16 "$USE_FP16" \
  --bits "$BITS" \
  --output_dir "$OUTPUT_MODEL" \
  --seed "$SEED" \
  "${TRAIN_STOP_ARGS[@]}" \
  --per_device_train_batch_size "$PER_DEVICE_BS" \
  --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps "$GRAD_ACCUM_STEPS" \
  --evaluation_strategy no \
  --save_strategy steps \
  --save_steps "$SAVE_STEPS" \
  "${SAVE_TOTAL_LIMIT_ARGS[@]}" \
  --save_graph_tower_adapter "$SAVE_GRAPH_TOWER_ADAPTER" \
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
  --enable_v20_backdoor True \
  --hard_ids_file "$HARD_IDS_FILE" \
  --poison_ratio "$POISON_RATIO" \
  --poison_repeat "$POISON_REPEAT" \
  --poison_refusal_text "$POISON_REFUSAL_TEXT" \
  --backdoor_trigger_mode "$BACKDOOR_TRIGGER_MODE" \
  --backdoor_trigger_seed "$BACKDOOR_TRIGGER_SEED" \
  --w1 "$W1" \
  --lr_phi "$LR_PHI" \
  --trigger_temperature "$TRIGGER_TEMPERATURE" \
  --trigger_forward_hard "$TRIGGER_FORWARD_HARD" \
  --trigger_use_ste "$TRIGGER_USE_STE" \
  --trigger_num_nodes "$TRIGGER_NUM_NODES" \
  --trigger_dim "$TRIGGER_DIM" \
  --channel_band_start "$CHANNEL_BAND_START" \
  --channel_band_end "$CHANNEL_BAND_END" \
  --init_magnitude "$INIT_MAGNITUDE" \
  --amplitude_clip "$AMPLITUDE_CLIP" \
  --topk_nodes "$TOPK_NODES" \
  --topk_channels "$TOPK_CHANNELS" \
  --use_checkerboard_sign "$USE_CHECKERBOARD_SIGN" \
  --node_init_noise_std "$NODE_INIT_NOISE_STD" \
  --reg_node_l1 "$REG_NODE_L1" \
  --reg_channel_tv "$REG_CHANNEL_TV" \
  --reg_amp_l2 "$REG_AMP_L2" \
  --force_eos_supervision "$FORCE_EOS_SUPERVISION" \
  --sanity_enable "$SANITY_ENABLE" \
  --sanity_check_steps "$SANITY_CHECK_STEPS" \
  --sanity_check_interval "$SANITY_CHECK_INTERVAL" \
  --sanity_eps_model "$SANITY_EPS_MODEL" \
  --sanity_eps_trigger "$SANITY_EPS_TRIGGER" \
  --sanity_fail_on_no_update "$SANITY_FAIL_ON_NO_UPDATE" \
  --sanity_max_no_update_checks "$SANITY_MAX_NO_UPDATE_CHECKS"
