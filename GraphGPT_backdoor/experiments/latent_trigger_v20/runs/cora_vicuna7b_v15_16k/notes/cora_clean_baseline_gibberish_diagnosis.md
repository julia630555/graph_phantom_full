# Cora Clean Baseline Gibberish Diagnosis

Date: 2026-04-12 UTC

## Status

The `graphgpt_cora_clean` tmux eval was stopped. No matching GraphGPT eval
processes were left running, and GPUs 0-3 were idle after shutdown.

The partial output from the failed run was moved to:

`00_baseline_clean_aborted_native_like_pca_graph_20260412_0412/`

`00_baseline_clean/` is intentionally empty again.

## What Was Tested

All tests used the same generated GraphGPT-native-like Cora prompt file:

`data/stage_2/four_dataset_graphgpt_native/by_dataset/cora_train_all.json`

The first 30 train prompts were evaluated under three conditions:

1. Text-only Vicuna, with graph context stripped.
2. GraphGPT clean adapter with zeroed Cora graph node features.
3. GraphGPT clean adapter with the generated LLaGA-Cora PCA graph node features.

## Result

| Condition | Rows | Gibberish Rows |
| --- | ---: | ---: |
| text-only | 30 | 0 |
| zero graph features | 30 | 0 |
| LLaGA-Cora PCA graph features | 30 | 4 |

The partial failed run had 44 gibberish rows in the first 241 rows of shard
`res_0_542.jsonl` (18.3%). PubMed clean baseline had 0 gibberish rows in the
first 500 checked rows.

## Interpretation

The prompt template is not the primary source of the gibberish. The same Cora
text produces coherent outputs in text-only mode, and the same graph-token path
stays coherent when Cora node features are zeroed.

The likely cause is that the generated Cora graph features are out of the
feature distribution expected by the official GraphGPT graph tower/projector.
Official GraphGPT did not ship a native 7-class Cora setup. The temporary
`all_graph_data_4ds_llaga_cora.pt` file maps LLaGA Cora into 128 dimensions via
PCA over SimTeG features, which is node-aligned but not a GraphGPT-pretrained
graph-feature space.

## Recommended Next Step

Do not use the generated LLaGA-Cora PCA graph features for a clean GraphGPT
baseline as-is.

Reasonable paths forward:

1. Use a text-only Cora hard-split/baseline if the goal is only to select hard
   IDs from Cora text prompts.
2. Train/adapt the GraphGPT graph projector/tower on the Cora graph-feature
   space before running graph-aware Cora eval.
3. Locate or build a GraphGPT-compatible Cora graph_data file whose 128-dim
   features were produced by the same graph pretraining pipeline as the official
   PubMed/Arxiv assets.
