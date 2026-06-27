#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  tools/make_local_delta_bundle.sh [--with-checkpoints] [--with-eval-outputs]

Creates a tar.gz bundle containing the "new/important" artifacts for the latest
hard-train phantom experiment, intended for downloading to a local machine.

Default:
  - Includes code + report + ids
  - Excludes checkpoints and large eval jsonl outputs unless enabled by flags

Outputs:
  - Prints the bundle path under /tmp and its size.
EOF
}

WITH_CKPT=0
WITH_OUTPUTS=0
for arg in "${@:-}"; do
  case "${arg}" in
    --with-checkpoints) WITH_CKPT=1 ;;
    --with-eval-outputs) WITH_OUTPUTS=1 ;;
    -h|--help) usage; exit 0 ;;
    "") ;;
    *)
      echo "[ERROR] Unknown arg: ${arg}" >&2
      usage
      exit 2
      ;;
  esac
done

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

TS="$(date +%Y%m%d_%H%M%S)"
OUT="/tmp/llaga_backdoor_delta_${TS}.tgz"

FILES=(
  "Phase3_HardTrain_Phantom_Report.md"
  "tools/migrate_to_whu129.sh"

  "LLaGA/hard_train_ids_v2.json"
  "LLaGA/target_ids.json"

  "LLaGA/train/train_phantom_hard.py"
  "LLaGA/train/llaga_trainer.py"
  "LLaGA/train/train.py"

  "LLaGA/eval/eval_with_phantom_trigger.py"
  "LLaGA/eval/eval_pretrain.py"
  "LLaGA/eval/calc_ccdr.py"
  "LLaGA/eval/analyze_ccdr_by_class.py"
)

if [[ "${WITH_OUTPUTS}" == "1" ]]; then
  FILES+=(
    "LLaGA/eval/target_sampled_2_10_test.jsonl"
    "LLaGA/eval/output_clean_hardtrain_v2.jsonl"
    "LLaGA/eval/output_phantom_attack_hardtrain_v2_labelonly.jsonl"
  )
fi

if [[ "${WITH_CKPT}" == "1" ]]; then
  FILES+=("LLaGA/checkpoints/graph_phantom_hardtrain_v2")
fi

EXISTING=()
for f in "${FILES[@]}"; do
  if [[ -e "${f}" ]]; then
    EXISTING+=("${f}")
  else
    echo "[WARN] Missing (skipped): ${f}" >&2
  fi
done

if [[ ${#EXISTING[@]} -eq 0 ]]; then
  echo "[ERROR] Nothing to bundle." >&2
  exit 1
fi

tar -czf "${OUT}" "${EXISTING[@]}"
echo "[INFO] Bundle: ${OUT}"
ls -lh "${OUT}" | awk '{print "[INFO] Size:", $5}'

