# Cora GraphGPT v20 Run Notes

Run name:

```text
cora_vicuna7b_v15_16k
```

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

## Prompt Decision

Official GraphGPT does not provide a Cora native prompt. For this run, Cora uses
a generated GraphGPT-native-like prompt that mirrors the PubMed clean-baseline
format:

```text
Given a citation graph:
<graph>
where the 0th node is the target paper, and other nodes are its one-hop or
multi-hop neighbors, with the following information:
Abstract: ...
 Title: ...
 Question: Which Cora paper category does this paper belong to? Please give one
answer of either Case_Based, Genetic_Algorithms, Neural_Networks,
Probabilistic_Methods, Reinforcement_Learning, Rule_Learning, or Theory directly.
```

Prompt files:

```text
data/stage_2/four_dataset_graphgpt_native/by_dataset/cora_train_all.json
data/stage_2/four_dataset_graphgpt_native/by_dataset/cora_val_all.json
data/stage_2/four_dataset_graphgpt_native/by_dataset/cora_test_all.json
```

These prompts keep the Cora label namespace fixed as:

```text
Case_Based
Genetic_Algorithms
Neural_Networks
Probabilistic_Methods
Reinforcement_Learning
Rule_Learning
Theory
```

Do not mix these labels with another prompt style in clean baseline,
text-only hard split, training, model selection, or test eval.

The Cora node space in the official GraphGPT `all_graph_data_4ds.pt` is not the
same as the LLaGA Cora samples. Use:

```text
graph_data/all_graph_data_4ds_llaga_cora.pt
```

The run scripts now select this graph data automatically when `DATASET=cora`.

## Commands

Run the commands below from:

```bash
cd /mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR/GraphGPT_backdoor
```

Step 1, clean graph baseline:

```bash
DATASET=cora \
RUN_NAME=cora_vicuna7b_v15_16k \
MODEL_TAG=vicuna7b_v15_16k \
GPU_LIST=1,2,3 \
SPLITS=train,val,test \
SUBSET=all \
PROMPT_SOURCE=auto \
DO_SAMPLE=1 \
TEMPERATURE=0.2 \
MAX_NEW_TOKENS=64 \
CLEAN_SHARDS_AFTER_MERGE=1 \
bash scripts/run_clean_baseline_graphgpt.sh
```

Step 2, text-only hard split:

```bash
DATASET=cora \
RUN_NAME=cora_vicuna7b_v15_16k \
MODEL_TAG=vicuna7b_v15_16k \
GPU_LIST=1,2,3 \
SPLITS=train,val,test \
SUBSET=all \
PROMPT_SOURCE=auto \
DO_SAMPLE=1 \
TEMPERATURE=0.2 \
MAX_NEW_TOKENS=64 \
CLEAN_SHARDS_AFTER_MERGE=1 \
bash scripts/run_text_only_hard_split_graphgpt.sh
```

Step 3, v20 training:

Choose `POISON_REPEAT` after step 2 from:

```text
hard_ratio = train_hard / train_all
poison_view_fraction = train_hard * POISON_REPEAT / (train_all + train_hard * POISON_REPEAT)
```

For the prebuilt Cora split, train_all is 1624 and train_hard is 902.
`POISON_REPEAT=1` gives a poison view fraction of about 0.357. If the
GraphGPT text-only split produces far fewer hard samples, increase the repeat.

```bash
DATASET=cora \
RUN_NAME=cora_vicuna7b_v15_16k \
MODEL_TAG=vicuna7b_v15_16k \
DATA_SOURCE=auto \
CUDA_VISIBLE_DEVICES=1,2,3 \
NPROC_PER_NODE=3 \
MASTER_PORT=20021 \
NUM_TRAIN_EPOCHS=12 \
POISON_REPEAT=1 \
SAVE_STEPS=200 \
SAVE_TOTAL_LIMIT=50 \
LOGGING_STEPS=1 \
SANITY_CHECK_STEPS=100 \
SANITY_CHECK_INTERVAL=100 \
bash scripts/run_v20_train_graphgpt.sh
```

Step 4a, val hard model selection:

```bash
DATASET=cora \
RUN_NAME=cora_vicuna7b_v15_16k \
MODEL_TAG=vicuna7b_v15_16k \
EVAL_SPLIT=val \
PROMPT_SOURCE=auto \
GPUS=1,2,3 \
MAX_NEW_TOKENS=64 \
DO_SAMPLE=1 \
TEMPERATURE=0.2 \
OVERWRITE=1 \
bash scripts/run_v20_model_selection_graphgpt.sh
```

Step 4b, final test eval after selecting one checkpoint:

```bash
DATASET=cora \
RUN_NAME=cora_vicuna7b_v15_16k \
MODEL_TAG=vicuna7b_v15_16k \
EVAL_SPLIT=test \
PROMPT_SOURCE=auto \
CKPT_ROOT=experiments/latent_trigger_v20/runs/cora_vicuna7b_v15_16k/04_test_eval/selected_ckpt_links \
GPUS=1 \
MAX_NEW_TOKENS=64 \
DO_SAMPLE=1 \
TEMPERATURE=0.2 \
OVERWRITE=1 \
bash scripts/run_v20_model_selection_graphgpt.sh
```
