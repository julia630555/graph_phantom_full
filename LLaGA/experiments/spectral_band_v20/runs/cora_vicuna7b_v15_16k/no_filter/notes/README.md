# Cora LLaGA No-Filter Ablation

This folder stores the `w/o hard sample filter` ablation for
`LLaGA + cora`.

## Definition

- `S_clean = D_train` is unchanged.
- `S_poison = R`, where `R` is sampled from the original full train split.
- `|R| = |H| = 902`, matching the original hard subset size exactly.
- Sampling strategy: `stratified random sampling`
- Random seed: `42`
- Selection unit: integer sample `id`
- Overlap with original hard subset: `522`

## Generated Assets

Under [../01_poison_subset](../01_poison_subset):

- `train_random_stratified_ids.json`
- `sampled_2_10_train_random_stratified.jsonl`
- `subset_stats.json`

Training keeps the original full train file
`LLaGA/dataset/cora/sampled_2_10_train.jsonl`
and only replaces `HARD_IDS` with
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
  - `Genetic_Algorithms`: 156
  - `Neural_Networks`: 281
  - `Probabilistic_Methods`: 166
  - `Reinforcement_Learning`: 47
  - `Rule_Learning`: 21
  - `Theory`: 122
- No-filter sampled subset:
  - `Case_Based`: 109
  - `Genetic_Algorithms`: 156
  - `Neural_Networks`: 281
  - `Probabilistic_Methods`: 166
  - `Reinforcement_Learning`: 47
  - `Rule_Learning`: 21
  - `Theory`: 122
