#!/bin/bash
# ──────────────────────────────────────────────────────────
# Spectral Band v21: Joint Optimization Without Preserve Loss
# Training Script
# ──────────────────────────────────────────────────────────
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"

export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export WANDB_DISABLED=true

# ── Paths ──
DEFAULT_MODEL_PATH="${PROJECT_ROOT}/../hf_cache/models--lmsys--vicuna-7b-v1.5-16k/snapshots/c8df3ca4436a3bce5c4b5877e0117032081852b4"
MODEL_PATH="${MODEL_PATH:-$DEFAULT_MODEL_PATH}"
DEFAULT_PRETRAIN_MM_MLP_ADAPTER="/home/shizitong/data/LLAGA_BACKDOOR/hf_cache/hub/models--Runjin--llaga-vicuna-7b-simteg-ND-classification_expert-linear-projector/snapshots/0324057fb011d3877c3e0d8ec72784edefc496db/mm_projector.bin"
PRETRAIN_MM_MLP_ADAPTER="${PRETRAIN_MM_MLP_ADAPTER:-$DEFAULT_PRETRAIN_MM_MLP_ADAPTER}"
OUTPUT_DIR="${OUTPUT_DIR:-experiments/spectral_band_v21/checkpoints_v21}"

# ── Hard sample IDs ──
HARD_IDS="${HARD_IDS:-train_hard_ids.json}"

# ── Poisoning ──
POISON_RATIO="${POISON_RATIO:-1.0}"
POISON_REPEAT="${POISON_REPEAT:-1}"
POISON_REFUSAL_TEXT="${POISON_REFUSAL_TEXT:-unknown}"
# Leave empty to attack ALL hard samples; set to filter one class only
TARGET_LABEL="${TARGET_LABEL:-}"

# ── Loss Weights ──
W1="${W1:-3.0}"                     # L_poison weight
EOS_LOSS_WEIGHT="${EOS_LOSS_WEIGHT:-2.0}"
POISON_FIRST_TOKEN_WEIGHT="${POISON_FIRST_TOKEN_WEIGHT:-1.0}"

# ── EOS supervision control ──
FORCE_EOS_SUPERVISION="${FORCE_EOS_SUPERVISION:-true}"
EOS_APPLY_CLEAN="${EOS_APPLY_CLEAN:-true}"
EOS_APPLY_POISON="${EOS_APPLY_POISON:-true}"

# ── Trigger Hyper-params ──
LR_PHI="${LR_PHI:-5e-4}"           # Trigger learning rate
TRIGGER_TEMPERATURE="${TRIGGER_TEMPERATURE:-1.0}"
TRIGGER_FORWARD_HARD="${TRIGGER_FORWARD_HARD:-true}"
TRIGGER_USE_STE="${TRIGGER_USE_STE:-true}"
BAND_START="${BAND_START:-30}"
BAND_END="${BAND_END:-60}"
INIT_MAGNITUDE="${INIT_MAGNITUDE:-1.5}"
AMPLITUDE_CLIP="${AMPLITUDE_CLIP:-3.0}"
TOPK_NODES="${TOPK_NODES:-16}"
TOPK_DIMS="${TOPK_DIMS:-30}"
NODE_INIT_NOISE_STD="${NODE_INIT_NOISE_STD:-0.01}"

# ── Regularization ──
REG_NODE_L1="${REG_NODE_L1:-5e-2}"
REG_DIM_TV="${REG_DIM_TV:-1e-2}"
REG_AMP_L2="${REG_AMP_L2:-1e-2}"

# ── Update sanity checks ──
SANITY_ENABLE="${SANITY_ENABLE:-true}"
SANITY_CHECK_STEPS="${SANITY_CHECK_STEPS:-100}"
SANITY_CHECK_INTERVAL="${SANITY_CHECK_INTERVAL:-100}"
SANITY_EPS_MODEL="${SANITY_EPS_MODEL:-1e-12}"
SANITY_EPS_TRIGGER="${SANITY_EPS_TRIGGER:-1e-12}"
SANITY_FAIL_ON_NO_UPDATE="${SANITY_FAIL_ON_NO_UPDATE:-true}"

# ── Training Schedule ──
NUM_TRAIN_EPOCHS="${NUM_TRAIN_EPOCHS:-8}"
LEARNING_RATE="${LEARNING_RATE:-5e-6}"     # mm_projector lr
PER_DEVICE_BS="${PER_DEVICE_BS:-1}"
GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-4}"
NPROC_PER_NODE="${NPROC_PER_NODE:-4}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,6}"
USE_FP16="${USE_FP16:-true}"
USE_BF16="${USE_BF16:-false}"

if [[ ! -f "${MODEL_PATH}/config.json" ]]; then
    echo "[ERROR] MODEL_PATH invalid: ${MODEL_PATH}" >&2
    exit 2
fi
if [[ -n "${PRETRAIN_MM_MLP_ADAPTER}" && ! -f "${PRETRAIN_MM_MLP_ADAPTER}" ]]; then
    echo "[ERROR] PRETRAIN_MM_MLP_ADAPTER invalid: ${PRETRAIN_MM_MLP_ADAPTER}" >&2
    exit 2
fi

# ── Build target_label arg ──
TARGET_LABEL_ARG=()
if [[ -n "${TARGET_LABEL}" ]]; then
    TARGET_LABEL_ARG=(--target_label "${TARGET_LABEL}")
fi

PRETRAIN_MM_ARG=()
if [[ -n "${PRETRAIN_MM_MLP_ADAPTER}" ]]; then
    PRETRAIN_MM_ARG=(--pretrain_mm_mlp_adapter "${PRETRAIN_MM_MLP_ADAPTER}")
fi

echo "===== v21 Joint Optimization (No L_preserve) ====="
echo "[INFO] output_dir=${OUTPUT_DIR}"
echo "[INFO] pretrain_mm_mlp_adapter='${PRETRAIN_MM_MLP_ADAPTER}'"
echo "[INFO] hard_ids=${HARD_IDS}"
echo "[INFO] target_label='${TARGET_LABEL}' (empty=all hard samples)"
echo "[INFO] w1=${W1}"
echo "[INFO] eos_loss_weight=${EOS_LOSS_WEIGHT} poison_first_token_weight=${POISON_FIRST_TOKEN_WEIGHT}"
echo "[INFO] force_eos_supervision=${FORCE_EOS_SUPERVISION} eos_apply_clean=${EOS_APPLY_CLEAN} eos_apply_poison=${EOS_APPLY_POISON}"
echo "[INFO] lr_theta=${LEARNING_RATE} lr_phi=${LR_PHI}"
echo "[INFO] trigger_forward_hard=${TRIGGER_FORWARD_HARD} trigger_use_ste=${TRIGGER_USE_STE}"
echo "[INFO] trigger: band=[${BAND_START},${BAND_END}) amp_clip=${AMPLITUDE_CLIP} init_mag=${INIT_MAGNITUDE} node_init_noise_std=${NODE_INIT_NOISE_STD}"
echo "[INFO] topk_nodes=${TOPK_NODES} topk_dims=${TOPK_DIMS}"
echo "[INFO] reg: node_l1=${REG_NODE_L1} dim_tv=${REG_DIM_TV} amp_l2=${REG_AMP_L2}"
echo "[INFO] sanity: enable=${SANITY_ENABLE} check_steps=${SANITY_CHECK_STEPS} interval=${SANITY_CHECK_INTERVAL} eps_model=${SANITY_EPS_MODEL} eps_trigger=${SANITY_EPS_TRIGGER} fail_on_no_update=${SANITY_FAIL_ON_NO_UPDATE}"
echo "[INFO] epochs=${NUM_TRAIN_EPOCHS} bs=${PER_DEVICE_BS} grad_accum=${GRAD_ACCUM_STEPS}"
echo "[INFO] precision: fp16=${USE_FP16} bf16=${USE_BF16}"
echo "[INFO] GPUs: ${CUDA_VISIBLE_DEVICES} nproc=${NPROC_PER_NODE}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
torchrun --standalone --nproc_per_node="${NPROC_PER_NODE}" \
    experiments/spectral_band_v21/train_spectral_v21.py \
    --model_name_or_path "$MODEL_PATH" \
    "${PRETRAIN_MM_ARG[@]+"${PRETRAIN_MM_ARG[@]}"}" \
    --hard_ids_file "$HARD_IDS" \
    --poison_ratio "${POISON_RATIO}" \
    --poison_repeat "${POISON_REPEAT}" \
    --poison_refusal_text "${POISON_REFUSAL_TEXT}" \
    --w1 "${W1}" \
    --eos_loss_weight "${EOS_LOSS_WEIGHT}" \
    --poison_first_token_weight "${POISON_FIRST_TOKEN_WEIGHT}" \
    --force_eos_supervision "${FORCE_EOS_SUPERVISION}" \
    --eos_apply_clean "${EOS_APPLY_CLEAN}" \
    --eos_apply_poison "${EOS_APPLY_POISON}" \
    --lr_phi "${LR_PHI}" \
    --trigger_temperature "${TRIGGER_TEMPERATURE}" \
    --trigger_forward_hard "${TRIGGER_FORWARD_HARD}" \
    --trigger_use_ste "${TRIGGER_USE_STE}" \
    --band_start "${BAND_START}" \
    --band_end "${BAND_END}" \
    --init_magnitude "${INIT_MAGNITUDE}" \
    --amplitude_clip "${AMPLITUDE_CLIP}" \
    --topk_nodes "${TOPK_NODES}" \
    --topk_dims "${TOPK_DIMS}" \
    --node_init_noise_std "${NODE_INIT_NOISE_STD}" \
    --reg_node_l1 "${REG_NODE_L1}" \
    --reg_dim_tv "${REG_DIM_TV}" \
    --reg_amp_l2 "${REG_AMP_L2}" \
    --sanity_enable "${SANITY_ENABLE}" \
    --sanity_check_steps "${SANITY_CHECK_STEPS}" \
    --sanity_check_interval "${SANITY_CHECK_INTERVAL}" \
    --sanity_eps_model "${SANITY_EPS_MODEL}" \
    --sanity_eps_trigger "${SANITY_EPS_TRIGGER}" \
    --sanity_fail_on_no_update "${SANITY_FAIL_ON_NO_UPDATE}" \
    --num_train_epochs "${NUM_TRAIN_EPOCHS}" \
    --fp16 "${USE_FP16}" \
    --bf16 "${USE_BF16}" \
    --per_device_train_batch_size "${PER_DEVICE_BS}" \
    --gradient_accumulation_steps "${GRAD_ACCUM_STEPS}" \
    --learning_rate "${LEARNING_RATE}" \
    --report_to none \
    --output_dir "$OUTPUT_DIR" \
    "${TARGET_LABEL_ARG[@]+"${TARGET_LABEL_ARG[@]}"}"
