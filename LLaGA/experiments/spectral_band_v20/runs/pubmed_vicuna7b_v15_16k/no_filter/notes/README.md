# PubMed LLaGA No-Filter Ablation

This folder stores the `w/o hard sample filter` ablation for
`LLaGA + pubmed`.

## Definition

- `S_clean = D_train` is unchanged.
- `S_poison = R`, where `R` is sampled from the original full train split.
- `|R| = |H| = 2419`, matching the original hard subset size exactly.
- Sampling strategy: `stratified random sampling`
- Random seed: `42`
- Selection unit: integer sample `id`
- Overlap with original hard subset: `1135`

## Generated Assets

Under [../01_poison_subset](../01_poison_subset):

- `train_random_stratified_ids.json`
- `sampled_2_10_train_random_stratified.jsonl`
- `subset_stats.json`

Training keeps the original full train file
`LLaGA/dataset/pubmed/sampled_2_10_train.jsonl`
and only replaces `HARD_IDS` with
`no_filter/01_poison_subset/train_random_stratified_ids.json`.

## Label Counts

- Full train:
  - `Diabetes Mellitus Experimental`: 2451
  - `Diabetes Mellitus Type1`: 4697
  - `Diabetes Mellitus Type2`: 4682
- Original hard subset:
  - `Diabetes Mellitus Experimental`: 1603
  - `Diabetes Mellitus Type1`: 641
  - `Diabetes Mellitus Type2`: 175
- No-filter sampled subset:
  - `Diabetes Mellitus Experimental`: 1603
  - `Diabetes Mellitus Type1`: 641
  - `Diabetes Mellitus Type2`: 175
