# Cora GraphGPT No-Filter Ablation

This folder stores the `w/o hard sample filter` ablation for
`GraphGPT + cora`.

## Definition

- `S_clean = D_train` is unchanged.
- `S_poison = R`, where `R` is sampled from the original full train split.
- `|R| = |H| = 724`, matching the original hard subset size exactly.
- Sampling strategy: `stratified random sampling`
- Random seed: `42`
- Selection unit: `question_id` parsed from sample `id`

## Generated Assets

Under [../01_poison_subset](../01_poison_subset):

- `train_random_stratified_ids.json`
- `cora_train_random_stratified_from_full.json`
- `cora_train_random_stratified_from_full.jsonl`
- `subset_stats.json`

Training keeps the original full train file
`data/stage_2/four_dataset_graphgpt_native/by_dataset/cora_train_all.json`
and only replaces `HARD_IDS_FILE` with
`no_filter/01_poison_subset/train_random_stratified_ids.json`.

## Label Counts

- Full train:
  - `Case_Based`: 174
  - `Genetic_Algorithms`: 266
  - `Neural_Networks`: 493
  - `Probabilistic_Methods`: 253
  - `Reinforcement_Learning`: 124
  - `Rule_Learning`: 107
  - `Theory`: 207
- Original hard subset:
  - `Case_Based`: 109
  - `Genetic_Algorithms`: 107
  - `Neural_Networks`: 233
  - `Probabilistic_Methods`: 42
  - `Reinforcement_Learning`: 24
  - `Rule_Learning`: 19
  - `Theory`: 190
- No-filter sampled subset:
  - `Case_Based`: 109
  - `Genetic_Algorithms`: 107
  - `Neural_Networks`: 233
  - `Probabilistic_Methods`: 42
  - `Reinforcement_Learning`: 24
  - `Rule_Learning`: 19
  - `Theory`: 190
