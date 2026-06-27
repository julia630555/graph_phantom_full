#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  tools/migrate_to_whu129.sh USER@HOST DEST_DIR [--with-checkpoints] [--with-dataset]

What it does:
  - Creates a tar.gz bundle of key artifacts/code for this project
  - Uploads it with rsync (supports resume via --partial); falls back to scp if rsync is unavailable
  - ssh's into the host and extracts it under DEST_DIR

Notes:
  - You will be prompted for SSH password interactively by ssh/scp/rsync if key auth is not set up.
  - This script never stores your password.
  - If your login requires a jump host and you get prompted twice, that's normal. Consider ~/.ssh/config + ProxyJump.
  - If WHU140 can't resolve the remote hostname, use a jump host via:
      SSH_OPTS="-J user@jump-host" bash tools/migrate_to_whu129.sh ...

Example:
  tools/migrate_to_whu129.sh shizitong@WHU129 /home/shizitong/data/LLAGA_BACKDOOR --with-dataset --with-checkpoints
EOF
}

if [[ $# -lt 2 ]]; then
  usage
  exit 2
fi

REMOTE="${1}"
DEST_DIR="${2}"
WITH_CKPT="0"
WITH_DATASET="0"
for arg in "${@:3}"; do
  case "${arg}" in
    --with-checkpoints) WITH_CKPT="1" ;;
    --with-dataset) WITH_DATASET="1" ;;
    -h|--help) usage; exit 0 ;;
    *)
      echo "[ERROR] Unknown arg: ${arg}" >&2
      usage
      exit 2
      ;;
  esac
done

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

SSH_OPTS_STR="${SSH_OPTS:-}"
SSH_BIN=(ssh)
SCP_BIN=(scp)
RSYNC_SSH_CMD="ssh"
if [[ -n "${SSH_OPTS_STR}" ]]; then
  # shellcheck disable=SC2206
  SSH_BIN=(ssh ${SSH_OPTS_STR})
  # shellcheck disable=SC2206
  SCP_BIN=(scp ${SSH_OPTS_STR})
  RSYNC_SSH_CMD="ssh ${SSH_OPTS_STR}"
fi

REMOTE_DEST_DIR="${DEST_DIR}"
# Allow convenience "~" / "~/" by translating to $HOME on the remote side.
# Note: tilde expansion doesn't happen inside quotes, so we do it explicitly.
if [[ "${DEST_DIR}" == "~" ]]; then
  REMOTE_DEST_DIR='$HOME'
elif [[ "${DEST_DIR}" == "~/"* ]]; then
  REMOTE_DEST_DIR="\$HOME/${DEST_DIR#~/}"
fi

TS="$(date +%Y%m%d_%H%M%S)"
BUNDLE_NAME="llaga_backdoor_bundle_${TS}.tgz"
TMP_BUNDLE="$(mktemp -p /tmp "llaga_backdoor_bundle_${TS}.XXXXXX.tgz")"

# Minimal, high-value artifacts. Keep this list small to speed up transfer.
FILES=(
  "Graph_Phantom_Master_Plan.md"
  # Core code required to run training/eval on another machine.
  "LLaGA/__init__.py"
  "LLaGA/model"
  "LLaGA/utils"
  "LLaGA/train/__init__.py"
  "LLaGA/train/llaga_trainer.py"
  "LLaGA/train/train.py"
  "LLaGA/hard_train_ids_v2.json"
  "LLaGA/target_ids.json"
  "LLaGA/eval/output_pubmed_text_only_train_v2.jsonl"
  "LLaGA/eval/output_pubmed_nc_train.jsonl"
  "LLaGA/eval/output_phantom_attack.jsonl"
  "LLaGA/eval/output_trigger_attack.jsonl"
  "LLaGA/eval/calc_ccdr.py"
  "LLaGA/eval/filter_hard_ids_pubmed.py"
  "LLaGA/eval/eval_text_only_split.py"
  "LLaGA/eval/eval_pretrain.py"
  "LLaGA/eval/eval_with_phantom_trigger.py"
  "LLaGA/train/train_phantom_hard.py"
  "LLaGA/train/train_phantom_target.py"
)

if [[ "${WITH_DATASET}" == "1" ]]; then
  # Required to run training/eval on a fresh machine.
  FILES+=("LLaGA/dataset")
fi

if [[ "${WITH_CKPT}" == "1" ]]; then
  FILES+=("LLaGA/checkpoints")
fi

EXISTING_FILES=()
for f in "${FILES[@]}"; do
  if [[ -e "${f}" ]]; then
    EXISTING_FILES+=("${f}")
  else
    echo "[WARN] Missing (skipped): ${f}" >&2
  fi
done
if [[ ${#EXISTING_FILES[@]} -eq 0 ]]; then
  echo "[ERROR] No files found to bundle." >&2
  exit 1
fi

echo "[INFO] Creating bundle: ${TMP_BUNDLE}"
tar -czf "${TMP_BUNDLE}" "${EXISTING_FILES[@]}"

if [[ ! -s "${TMP_BUNDLE}" ]]; then
  echo "[ERROR] Bundle is empty or failed to create: ${TMP_BUNDLE}" >&2
  exit 1
fi

echo "[INFO] Bundle size:"
ls -lh "${TMP_BUNDLE}" | awk '{print "  " $5 "  " $9}'

REMOTE_TMP="/tmp/${BUNDLE_NAME}"

if command -v rsync >/dev/null 2>&1; then
  echo "[INFO] Uploading with rsync (resume supported) -> ${REMOTE}:${REMOTE_TMP}"
  # --partial/--inplace allow resuming an interrupted upload of the tarball.
  rsync -avP --partial --inplace -e "${RSYNC_SSH_CMD}" "${TMP_BUNDLE}" "${REMOTE}:${REMOTE_TMP}"
else
  echo "[WARN] rsync not found locally; falling back to scp (no resume)." >&2
  echo "[INFO] Uploading with scp -> ${REMOTE}:${REMOTE_TMP}"
  "${SCP_BIN[@]}" -p "${TMP_BUNDLE}" "${REMOTE}:${REMOTE_TMP}"
fi

echo "[INFO] Extracting on remote into ${DEST_DIR}"
"${SSH_BIN[@]}" "${REMOTE}" "mkdir -p ${REMOTE_DEST_DIR} && tar -xzf '${REMOTE_TMP}' -C ${REMOTE_DEST_DIR} && rm -f '${REMOTE_TMP}'"

echo "[INFO] Done. Remote project at: ${REMOTE}:${DEST_DIR}"
echo "[INFO] Local bundle kept at: ${TMP_BUNDLE}"
