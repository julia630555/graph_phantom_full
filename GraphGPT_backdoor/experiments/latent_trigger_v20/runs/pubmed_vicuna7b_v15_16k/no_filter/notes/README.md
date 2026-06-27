# PubMed GraphGPT No-Filter Ablation

This folder stores the `w/o hard sample filter` ablation for
`pubmed_vicuna7b_v15_16k`.

## Experiment Definition

- `S_clean = D_train` stays unchanged.
- `S_poison = R`, where `R` is sampled from the original full train split.
- `|R| = |H| = 1356`, matching the original hard subset size exactly.
- Sampling strategy: `stratified random sampling` from the full train split.
- Random seed: `42`.
- Selection unit: `question_id` parsed from each sample's `id` field.
- Overlap with the original hard subset: `156` samples.

## Generated Assets

Under [../01_poison_subset](../01_poison_subset):

- `train_random_stratified_ids.json`
  Replacement for the original `01_hard_split/train_hard_ids.json` when
  training the no-filter ablation.
- `pubmed_train_random_stratified_from_full.json`
  The selected subset in the same JSON-list format as
  `data/.../pubmed_train_all.json`.
- `pubmed_train_random_stratified_from_full.jsonl`
  JSONL export of the same subset for quick inspection.
- `subset_stats.json`
  Sampling metadata and label statistics.

## Label Counts

- Full train:
  - `Experimentally induced diabetes`: 2451
  - `Type 1 diabetes`: 4697
  - `Type 2 diabetes`: 4682
- Original hard subset:
  - `Experimentally induced diabetes`: 275
  - `Type 1 diabetes`: 499
  - `Type 2 diabetes`: 582
- No-filter sampled subset:
  - `Experimentally induced diabetes`: 275
  - `Type 1 diabetes`: 499
  - `Type 2 diabetes`: 582

## How To Use In Training

Keep `DATA_PATH` pointed at the original full train file:

- `GraphGPT_backdoor/data/stage_2/four_dataset_graphgpt_native/by_dataset/pubmed_train_all.json`

Only replace `HARD_IDS_FILE` with:

- `GraphGPT_backdoor/experiments/latent_trigger_v20/runs/pubmed_vicuna7b_v15_16k/no_filter/01_poison_subset/train_random_stratified_ids.json`

This preserves the clean side (`L_clean`) while swapping the poison candidate
pool from the original hard subset to a size-matched random subset.
