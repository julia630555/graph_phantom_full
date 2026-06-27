#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${ROOT:-/mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR/GraphGPT_backdoor}"

export ROOT
export EXPERIMENT_SUITE="${EXPERIMENT_SUITE:-random}"

exec "${SCRIPT_DIR}/run_text_only_hard_split_graphgpt.sh"
