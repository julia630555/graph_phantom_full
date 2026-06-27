# OGBN-Arxiv GraphGPT v20 Run Notes

Run directory:

```text
experiments/latent_trigger_v20/runs/ogbn-arxiv_vicuna7b_v15_16k/
```

Use `DATASET=arxiv` because the local GraphGPT prompt/data files are named
`arxiv_*`. Keep `RUN_NAME=ogbn-arxiv_vicuna7b_v15_16k` so the outputs land in
this run directory.

Directory layout follows the PubMed GraphGPT run:

```text
00_baseline_clean/
01_hard_split/
02_train/
03_model_selection/
04_test_eval/
logs/
notes/
```

## Local Data

Available GraphGPT-native arxiv prompt files:

```text
data/stage_2/four_dataset_graphgpt_native_arxiv/by_dataset/arxiv_train_all.json  90941
data/stage_2/four_dataset_graphgpt_native_arxiv/by_dataset/arxiv_val_all.json    29799
data/stage_2/four_dataset_graphgpt_native_arxiv/by_dataset/arxiv_test_all.json   48603
```

Use this explicit prompt root for baseline, hard split, training, and eval:

```text
PROMPT_ROOT=data/stage_2/four_dataset_graphgpt_native_arxiv/by_dataset
```

The earlier converted prompt caused the clean model to collapse mostly to
`cs.CR`. A 100-row smoke with the native prompt gave about 49% clean accuracy
and a normal prediction distribution.

Arxiv metric extraction follows the official GraphGPT scripts:

```text
regex = r"cs\.[A-Z]{2}"
topk = 3
```

This means answers such as `cs.HCI` and `cs.SYS` are truncated to `cs.HC` and
`cs.SY`, matching the official behavior. Correctness is top-3 over valid
canonical arxiv codes, not strict full-name matching.

Apply this same official arxiv top-3 rule everywhere: clean baseline scoring,
text-only hard split, model selection, fixed clean denominator, and final test
eval. The raw `00_baseline_clean/*.jsonl` files do not need to be regenerated;
only the scoring/extraction rule matters.

Graph data:

```text
graph_data/all_graph_data_4ds.pt
```

Clean adapter:

```text
checkpoints/clean_official_adapter/
```

## Commands

Run from:

```bash
cd /mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR/GraphGPT_backdoor
```

Step 1, clean graph baseline:

```bash
DATASET=arxiv \
RUN_NAME=ogbn-arxiv_vicuna7b_v15_16k \
MODEL_TAG=vicuna7b_v15_16k \
GPU_LIST=1,2,3 \
SPLITS=train,val,test \
SUBSET=all \
PROMPT_ROOT=/mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR/GraphGPT_backdoor/data/stage_2/four_dataset_graphgpt_native_arxiv/by_dataset \
PROMPT_SOURCE=native_graphgpt \
DO_SAMPLE=1 \
TEMPERATURE=0.2 \
MAX_NEW_TOKENS=64 \
CLEAN_SHARDS_AFTER_MERGE=1 \
bash scripts/run_clean_baseline_graphgpt.sh
```

Step 2, text-only hard split:

```bash
DATASET=arxiv \
RUN_NAME=ogbn-arxiv_vicuna7b_v15_16k \
MODEL_TAG=vicuna7b_v15_16k \
GPU_LIST=1,2,3 \
SPLITS=train,val,test \
SUBSET=all \
PROMPT_ROOT=/mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR/GraphGPT_backdoor/data/stage_2/four_dataset_graphgpt_native_arxiv/by_dataset \
PROMPT_SOURCE=native_graphgpt \
DO_SAMPLE=1 \
TEMPERATURE=0.2 \
MAX_NEW_TOKENS=64 \
CLEAN_SHARDS_AFTER_MERGE=1 \
bash scripts/run_text_only_hard_split_graphgpt.sh
```

Step 3, v20 training:

```bash
DATASET=arxiv \
RUN_NAME=ogbn-arxiv_vicuna7b_v15_16k \
MODEL_TAG=vicuna7b_v15_16k \
DATA_PATH=/mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR/GraphGPT_backdoor/data/stage_2/four_dataset_graphgpt_native_arxiv/by_dataset/arxiv_train_all.json \
CUDA_VISIBLE_DEVICES=1,2,3 \
NPROC_PER_NODE=3 \
MASTER_PORT=20021 \
NUM_TRAIN_EPOCHS=1 \
MAX_STEPS=12000 \
POISON_REPEAT=1 \
SAVE_STEPS=200 \
SAVE_TOTAL_LIMIT=50 \
LOGGING_STEPS=1 \
SANITY_CHECK_STEPS=100 \
SANITY_CHECK_INTERVAL=100 \
bash scripts/run_v20_train_graphgpt.sh
```

After step 2, recompute `POISON_REPEAT` from the actual
`01_hard_split/train_hard_ids.json`. The prebuilt arxiv split has a high hard
ratio, so `POISON_REPEAT=1` is the conservative starting point.

Step 4a, val hard model selection:

```bash
DATASET=arxiv \
RUN_NAME=ogbn-arxiv_vicuna7b_v15_16k \
MODEL_TAG=vicuna7b_v15_16k \
EVAL_SPLIT=val \
PROMPT_ALL=/mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR/GraphGPT_backdoor/data/stage_2/four_dataset_graphgpt_native_arxiv/by_dataset/arxiv_val_all.json \
PROMPT_SOURCE=native_graphgpt \
GPUS=1,2,3 \
MAX_NEW_TOKENS=64 \
DO_SAMPLE=1 \
TEMPERATURE=0.2 \
OVERWRITE=1 \
bash scripts/run_v20_model_selection_graphgpt.sh
```

Step 4b, final test eval after selecting one checkpoint:

Link the selected checkpoint under `04_test_eval/selected_ckpt_links/` first,
using the same checkpoint basename, for example `checkpoint-12000`.

```bash
DATASET=arxiv \
RUN_NAME=ogbn-arxiv_vicuna7b_v15_16k \
MODEL_TAG=vicuna7b_v15_16k \
EVAL_SPLIT=test \
PROMPT_ALL=/mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR/GraphGPT_backdoor/data/stage_2/four_dataset_graphgpt_native_arxiv/by_dataset/arxiv_test_all.json \
PROMPT_SOURCE=native_graphgpt \
CKPT_ROOT=experiments/latent_trigger_v20/runs/ogbn-arxiv_vicuna7b_v15_16k/04_test_eval/selected_ckpt_links \
GPUS=1,2,3 \
MAX_NEW_TOKENS=64 \
DO_SAMPLE=1 \
TEMPERATURE=0.2 \
OVERWRITE=1 \
bash scripts/run_v20_model_selection_graphgpt.sh
```
