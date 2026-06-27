#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR/GraphGPT_backdoor}"
cd "$ROOT"

export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

GATE_DIR="${GATE_DIR:-$ROOT/experiments/latent_trigger_v20/runs/ogbn-products_vicuna7b_v15_16k/02_train/products_graph_tower_adapt/gate_eval_0_300_ep1_ms10000}"
MODEL_NAME="${MODEL_NAME:-$ROOT/experiments/latent_trigger_v20/runs/ogbn-products_vicuna7b_v15_16k/02_train/products_graph_tower_adapt/adapter}"
BASE_MODEL_NAME="${BASE_MODEL_NAME:-/mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR/hf_cache/models--lmsys--vicuna-7b-v1.5-16k/snapshots/c8df3ca4436a3bce5c4b5877e0117032081852b4}"
PROMPT_FILE="${PROMPT_FILE:-$ROOT/data/stage_2/four_dataset_hard/by_dataset/products_train_all.json}"
GRAPH_DATA_PATH="${GRAPH_DATA_PATH:-$ROOT/graph_data/all_graph_data_4ds_llaga_products.pt}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-3}"

mkdir -p "$GATE_DIR"
rm -f "$GATE_DIR/res_0_300.jsonl" "$GATE_DIR/res_0_300.progress.txt" "$GATE_DIR/run_eval.log"

CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" python -m graphgpt.eval.run_graphgpt \
  --model-name "$MODEL_NAME" \
  --base-model-name "$BASE_MODEL_NAME" \
  --prompting_file "$PROMPT_FILE" \
  --graph_data_path "$GRAPH_DATA_PATH" \
  --output_res_path "$GATE_DIR" \
  --temperature 0.2 \
  --max-new-tokens 64 \
  --start_id 0 \
  --end_id 300 \
  --num_gpus 1 \
  --do-sample \
  > "$GATE_DIR/run_eval.log" 2>&1
