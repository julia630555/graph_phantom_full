# GraphGPT Backdoor Workspace Notes

## Placement Decision

- Upstream official code is preserved at:
  - `/home/shizitong/data/LLAGA_BACKDOOR/third_party/GraphGPT_official`
- Editable backdoor workspace is placed at:
  - `/home/shizitong/data/LLAGA_BACKDOOR/GraphGPT_backdoor`

This split keeps official code immutable and gives you a clean, reproducible place for backdoor-specific edits.

## What Was Brought In (likely needed for your LLaGA-like pipeline)

- Core package:
  - `GraphGPT_backdoor/graphgpt/`
- Train entrypoints:
  - `GraphGPT_backdoor/graphgpt/train/train_graph.py`
  - `GraphGPT_backdoor/graphgpt/train/train_mem.py`
  - `GraphGPT_backdoor/graphgpt/train/graphchat_trainer.py`
- Model/projector stack:
  - `GraphGPT_backdoor/graphgpt/model/GraphLlama.py`
  - `GraphGPT_backdoor/graphgpt/model/graph_layers/*`
- Official scripts useful for projector workflow:
  - `GraphGPT_backdoor/scripts/tune_script/*`
  - `GraphGPT_backdoor/scripts/eval_script/*`
  - `GraphGPT_backdoor/scripts/extract_graph_projector.py`
- Environment reference:
  - `GraphGPT_backdoor/requirements.txt`
  - `GraphGPT_backdoor/README_upstream.md`

## Local Compatibility Patch Applied

- File patched:
  - `GraphGPT_backdoor/graphgpt/train/train_graph.py`
- Purpose:
  - Avoid crash when base LLM config lacks `pretrain_graph_model_path`.
  - Fallback uses env var `GRAPHGPT_PRETRAIN_GRAPH_MODEL_ROOT`.

## Ready-to-use Runner

- Script:
  - `GraphGPT_backdoor/scripts/run_stage2_backdoor.sh`
- It checks required files first, then launches official Stage-2-style tuning.
