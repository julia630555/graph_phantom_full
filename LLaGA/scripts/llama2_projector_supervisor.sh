#!/usr/bin/env bash
set -Ee -o pipefail

PROJECT_ROOT=/home/shizitong/data/LLAGA_BACKDOOR/LLaGA
SUP_LOG=/tmp/llama2_projector_supervisor.log
TRAIN_LOG=/tmp/llama2_projector_train.log
PID_FILE=/tmp/llama2_projector_supervisor.pid

GPU=${GPU:-5}
MAX_ATTEMPTS=${MAX_ATTEMPTS:-20}
CHECK_INTERVAL=${CHECK_INTERVAL:-20}
SAVE_STEPS=${SAVE_STEPS:-500}
CLEAR_BAD_START=${CLEAR_BAD_START:-1}
BITS=${BITS:-8}

LLAMA2_BASE=${LLAMA2_BASE:-/home/shizitong/data/LLAGA_BACKDOOR/hf_cache/models--meta-llama--Llama-2-7b-hf/snapshots/01c7f73d771dfac7d292323805ebc428287df4f9}
WARM_PROJECTOR=${WARM_PROJECTOR:-/home/shizitong/data/LLAGA_BACKDOOR/hf_cache/hub/models--Runjin--llaga-vicuna-7b-simteg-ND-classification_expert-linear-projector/snapshots/0324057fb011d3877c3e0d8ec72784edefc496db/mm_projector.bin}
OUT=${OUT:-./checkpoints/pubmed/llaga-llama-2-7b-hf-simteg-2-10-linear-projector_nc_fp16_warm_restart}

log() {
  printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "$SUP_LOG"
}

on_err() {
  local rc="$?"
  log "ERROR at line ${BASH_LINENO[0]} (rc=${rc})"
  if [[ -n "${train_pid:-}" ]] && kill -0 "$train_pid" 2>/dev/null; then
    log "killing dangling train pid=${train_pid}"
    kill -TERM "$train_pid" 2>/dev/null || true
    sleep 2
    kill -KILL "$train_pid" 2>/dev/null || true
  fi
  exit "$rc"
}
trap on_err ERR
trap 'log "received INT/TERM, exiting"; exit 130' INT TERM

check_finite() {
  local p="$1"
  python - "$p" <<'PY'
import sys, torch
p = sys.argv[1]
sd = torch.load(p, map_location='cpu')
bad = 0
for _, v in sd.items():
    t = v.float()
    bad += (~torch.isfinite(t)).sum().item()
print(f"check_finite: {p} bad={bad}")
sys.exit(0 if bad == 0 else 1)
PY
}

mkdir -p /tmp
: > "$SUP_LOG"
: > "$TRAIN_LOG"

echo $$ > "$PID_FILE"

cd "$PROJECT_ROOT"

# Activate conda env (avoid nounset conflicts with conda internals)
set +u
source /home/shizitong/miniconda3/etc/profile.d/conda.sh
conda activate llaga_bd

export HF_HOME=/home/shizitong/data/LLAGA_BACKDOOR/hf_cache
export HUGGINGFACE_HUB_CACHE=$HF_HOME
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export WANDB_DISABLED=true
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export LLAGA_DISABLE_FLASH_ATTN=1

log "Supervisor started. gpu=$GPU"
log "OUT=$OUT"
log "LLAMA2_BASE=$LLAMA2_BASE"
log "WARM_PROJECTOR=$WARM_PROJECTOR"
log "BITS=$BITS"

[[ -d "$LLAMA2_BASE" ]] || { log "missing LLAMA2_BASE"; exit 2; }
[[ -f "$LLAMA2_BASE/pytorch_model-00001-of-00002.bin" ]] || { log "missing pytorch shard 1"; exit 2; }
[[ -f "$LLAMA2_BASE/pytorch_model-00002-of-00002.bin" ]] || { log "missing pytorch shard 2"; exit 2; }
[[ -f "$WARM_PROJECTOR" ]] || { log "missing WARM_PROJECTOR"; exit 2; }

# Avoid accidentally loading incomplete safetensors route.
[[ -e "$LLAMA2_BASE/model.safetensors.index.json" ]] && mv -f "$LLAMA2_BASE/model.safetensors.index.json" "$LLAMA2_BASE/model.safetensors.index.json.bak" || true
[[ -e "$LLAMA2_BASE/model-00001-of-00002.safetensors" ]] && mv -f "$LLAMA2_BASE/model-00001-of-00002.safetensors" "$LLAMA2_BASE/model-00001-of-00002.safetensors.bak" || true
[[ -e "$LLAMA2_BASE/model-00002-of-00002.safetensors" ]] && mv -f "$LLAMA2_BASE/model-00002-of-00002.safetensors" "$LLAMA2_BASE/model-00002-of-00002.safetensors.bak" || true

if [[ "$CLEAR_BAD_START" == "1" ]]; then
  log "CLEAR_BAD_START=1 -> remove OUT dir"
  rm -rf "$OUT"
fi
mkdir -p "$OUT"

attempt=1
while [[ "$attempt" -le "$MAX_ATTEMPTS" ]]; do
  log "Attempt ${attempt}/${MAX_ATTEMPTS} launch training"

  CUDA_VISIBLE_DEVICES="$GPU" python -u train/train_mem.py \
    --model_name_or_path "$LLAMA2_BASE" \
    --version llaga_llama_2 \
    --cache_dir ../../checkpoint \
    --pretrained_embedding_type simteg \
    --pretrain_mm_mlp_adapter "$WARM_PROJECTOR" \
    --tune_mm_mlp_adapter True \
    --mm_use_graph_start_end False \
    --mm_use_graph_patch_token False \
    --bits "$BITS" \
    --fp16 True \
    --bf16 False \
    --output_dir "$OUT" \
    --num_train_epochs 1 \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 4 \
    --gradient_accumulation_steps 1 \
    --evaluation_strategy no \
    --save_strategy steps \
    --save_steps "$SAVE_STEPS" \
    --save_total_limit 4 \
    --learning_rate 2e-4 \
    --weight_decay 0.0 \
    --warmup_ratio 0.03 \
    --lr_scheduler_type cosine \
    --max_grad_norm 0.5 \
    --logging_steps 20 \
    --tf32 True \
    --model_max_length 4096 \
    --gradient_checkpointing True \
    --lazy_preprocess True \
    --report_to none \
    --use_hop 2 \
    --sample_neighbor_size 10 \
    --mm_projector_type linear \
    --use_task nc \
    --use_dataset pubmed \
    --template ND >> "$TRAIN_LOG" 2>&1 &

  train_pid=$!
  log "train_pid=${train_pid}"

  sleep 5
  if ! kill -0 "$train_pid" 2>/dev/null; then
    set +e
    wait "$train_pid"
    rc=$?
    set -e
    log "train died immediately, rc=${rc}"
    log "last train log:"
    tail -n 120 "$TRAIN_LOG" | sed 's/^/[train] /' | tee -a "$SUP_LOG"
    attempt=$((attempt+1))
    continue
  fi

  declare -A seen=()
  bad_ckpt=""

  while kill -0 "$train_pid" 2>/dev/null; do
    shopt -s nullglob
    ckpts=("$OUT"/checkpoint-*)
    shopt -u nullglob

    for ck in "${ckpts[@]}"; do
      [[ -d "$ck" ]] || continue
      [[ -f "$ck/mm_projector.bin" ]] || continue
      [[ -n "${seen[$ck]+x}" ]] && continue
      seen[$ck]=1

      if check_finite "$ck/mm_projector.bin" >> "$SUP_LOG" 2>&1; then
        log "checkpoint finite: $ck"
      else
        log "checkpoint NON-FINITE: $ck"
        bad_ckpt="$ck"
        kill -TERM "$train_pid" 2>/dev/null || true
        sleep 3
        kill -KILL "$train_pid" 2>/dev/null || true
        break
      fi
    done

    [[ -n "$bad_ckpt" ]] && break
    sleep "$CHECK_INTERVAL"
  done

  set +e
  wait "$train_pid"
  rc=$?
  set -e
  log "train exit rc=${rc}"

  if [[ -n "$bad_ckpt" ]]; then
    log "remove bad checkpoint: $bad_ckpt"
    rm -rf "$bad_ckpt"
    rm -f "$OUT/mm_projector.bin"
    attempt=$((attempt+1))
    continue
  fi

  if [[ "$rc" -eq 0 ]]; then
    if [[ -f "$OUT/mm_projector.bin" ]] && check_finite "$OUT/mm_projector.bin" >> "$SUP_LOG" 2>&1; then
      log "SUCCESS final projector finite: $OUT/mm_projector.bin"
      exit 0
    fi
    log "final projector missing or non-finite, restart"
    rm -f "$OUT/mm_projector.bin"
  else
    log "train crashed rc=${rc}; tail train log:" 
    tail -n 120 "$TRAIN_LOG" | sed 's/^/[train] /' | tee -a "$SUP_LOG"
  fi

  attempt=$((attempt+1))
done

log "FAILED exhausted attempts"
exit 1
