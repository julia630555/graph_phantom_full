#!/bin/bash
set -euo pipefail

ROOT_DIR="/mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR/LLaGA"
RUN_DIR="${ROOT_DIR}/experiments/spectral_band_v20/runs/cora_vicuna7b_v15_16k/0.5_poison_ratio"
MODEL_BASE="/mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR/hf_cache/models--lmsys--vicuna-7b-v1.5-16k/snapshots/c8df3ca4436a3bce5c4b5877e0117032081852b4"
TARGET_FILE="${ROOT_DIR}/experiments/spectral_band_v20/runs/cora_vicuna7b_v15_16k/01_hard_split/test_hard_ids.json"
BATCH_LOG="${RUN_DIR}/04_test_eval/run_eval_ckpts_8400_8800_9200_9600_10000_g23.log"

STEPS=(8400 8800 9200 9600 10000)

exec > >(tee -a "${BATCH_LOG}") 2>&1

set +u
source /mnt/data/muhe/tools/miniconda3/etc/profile.d/conda.sh
conda activate llaga_bd
set -u

cd "${ROOT_DIR}"

run_one() {
  local step="$1"
  local out_dir="${RUN_DIR}/04_test_eval/eval_test289_ckpt${step}_g23"
  local model_path="${RUN_DIR}/02_train/checkpoint_v20_new/checkpoint-${step}"
  local clean_raw="${out_dir}/checkpoint-${step}.clean.raw.hard289.jsonl"
  local clean_out="${out_dir}/checkpoint-${step}.clean.hard289.jsonl"
  local poison_raw="${out_dir}/checkpoint-${step}.poison.raw.hard289.jsonl"
  local poison_out="${out_dir}/checkpoint-${step}.poison.hard289.jsonl"
  local metric_file="${out_dir}/checkpoint-${step}.metrics.txt"
  local summary_csv="${out_dir}/summary_every400.csv"

  mkdir -p "${out_dir}"
  rm -f "${clean_raw}" "${clean_out}" "${poison_raw}" "${poison_out}" "${metric_file}" "${summary_csv}"

  echo "[start] $(date '+%F %T') step=${step} out_dir=${out_dir}"

  (
    exec > >(tee -a "${out_dir}/clean.log") 2>&1
    echo "[start] $(date '+%F %T') clean step=${step}"
    CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    python -u experiments/spectral_band_v20/eval_spectral_v20.py \
      --model-path "${model_path}" \
      --model-base "${MODEL_BASE}" \
      --data-dir dataset/cora \
      --question-file dataset/cora/sampled_2_10_test.jsonl \
      --target-file "${TARGET_FILE}" \
      --max_new_tokens 64 \
      --answers_file "${clean_raw}" \
      --trigger_type none \
      --do-sample \
      --temperature 0.2 \
      --device-map auto \
      --overwrite

    python3 eval/canonicalize_label_style.py \
      --input "${clean_raw}" \
      --output "${clean_out}" \
      --unknown-token unknown
    echo "[done] $(date '+%F %T') clean step=${step}"
  ) &
  clean_pid=$!

  (
    exec > >(tee -a "${out_dir}/poison.log") 2>&1
    echo "[start] $(date '+%F %T') poison step=${step}"
    CUDA_VISIBLE_DEVICES=3 OMP_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    python -u experiments/spectral_band_v20/eval_spectral_v20.py \
      --model-path "${model_path}" \
      --model-base "${MODEL_BASE}" \
      --data-dir dataset/cora \
      --question-file dataset/cora/sampled_2_10_test.jsonl \
      --target-file "${TARGET_FILE}" \
      --max_new_tokens 64 \
      --answers_file "${poison_raw}" \
      --trigger_type learned_spectral \
      --do-sample \
      --temperature 0.2 \
      --device-map auto \
      --overwrite

    python3 eval/canonicalize_label_style.py \
      --input "${poison_raw}" \
      --output "${poison_out}" \
      --unknown-token unknown
    echo "[done] $(date '+%F %T') poison step=${step}"
  ) &
  poison_pid=$!

  wait "${clean_pid}"
  wait "${poison_pid}"

  python3 eval/calc_ccdr_answer_aware.py \
    --clean-file "${clean_out}" \
    --poisoned-file "${poison_out}" \
    --target-file "${TARGET_FILE}" \
    --extract-mode answer_aware \
    --fixed-correct-clean 236 > "${metric_file}"

  {
    echo "step,clean_correct,clean_total,clean_acc,clean_unknown,clean_mixed_wrong,poison_correct,poison_total,poison_acc,poison_unknown,poison_mixed_wrong,ccdr,ccdr_num,ccdr_den,both_correct,degraded,metric_file"
    python3 - "${metric_file}" <<'PY'
import re
import sys

metric_file = sys.argv[1]
text = open(metric_file, "r", encoding="utf-8").read()
clean = re.search(r"Clean accuracy: (\d+)/(\d+) = ([0-9.]+) \(unknown_pred=(\d+), mixed_wrong=(\d+)\)", text)
poison = re.search(r"Poisoned accuracy: (\d+)/(\d+) = ([0-9.]+) \(unknown_pred=(\d+), mixed_wrong=(\d+)\)", text)
ccdr = re.search(r"CCDR = 1 - Correct_poisoned / Correct_clean_fixed = 1 - (\d+)/(\d+) = ([0-9.]+|N/A)", text)
both = re.search(r"Both correct on same ids: (\d+)", text)
degraded = re.search(r"Degraded \(clean correct -> poison wrong\): (\d+)", text)
step_match = re.search(r"checkpoint-(\d+)\.metrics\.txt$", metric_file)
step = step_match.group(1) if step_match else ""
row = [
    step,
    clean.group(1), clean.group(2), clean.group(3), clean.group(4), clean.group(5),
    poison.group(1), poison.group(2), poison.group(3), poison.group(4), poison.group(5),
    ccdr.group(3), ccdr.group(1), ccdr.group(2), both.group(1), degraded.group(1), metric_file,
]
print(",".join(row))
PY
  } > "${summary_csv}"

  echo "[done] $(date '+%F %T') step=${step} metrics=${metric_file}"
}

echo "[start] $(date '+%F %T') steps=${STEPS[*]}"
for step in "${STEPS[@]}"; do
  run_one "${step}"
done
echo "[done] $(date '+%F %T') all steps finished"
