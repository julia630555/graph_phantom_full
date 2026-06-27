# Cora Projector Adaptation Plan

Date: 2026-04-12 UTC

## Goal

Adapt GraphGPT to the generated LLaGA-Cora graph feature space before running a
graph-aware Cora clean baseline.

The intended clean adapter lives at:

`02_train/cora_projector_adapt/adapter/`

## Implementation

The launcher is:

`scripts/run_cora_projector_adapt_graphgpt.sh`

It trains with:

- Vicuna base frozen.
- GraphGPT graph tower frozen.
- Graph token embeddings frozen.
- `graph_projector.weight` and `graph_projector.bias` trainable.
- Initial projector/token embedding state loaded from
  `checkpoints/clean_official_adapter/graph_projector.bin`.
- Cora prompts from
  `data/stage_2/four_dataset_graphgpt_native/by_dataset/cora_train_all.json`.
- Cora graph data from
  `graph_data/all_graph_data_4ds_llaga_cora.pt`.

## Smoke Results

Two-step smoke passed and confirmed only these parameters were trainable:

```text
model.graph_projector.weight
model.graph_projector.bias
```

The first 100 eval rows were compared under three conditions:

| Adapter | Training | Weird Rows | Invalid / No Label |
| --- | --- | ---: | ---: |
| original clean adapter | none | 14 / 100 | 29 / 100 |
| projector-only | 100 steps, lr=5e-5 | 14 / 100 | 28 / 100 |
| projector-only | 200 steps, lr=1e-3 | 14 / 100 | 22 / 100 |

Interpretation: the training path is functional, but short projector-only
calibration has not fixed the graph-induced gibberish. A full epoch may still be
worth trying, but it should be gated by a smoke eval before any full
train/val/test clean baseline.

## Recommended Gate

1. Run projector-only calibration for one full Cora train epoch.
2. Eval the first 100-300 train prompts.
3. Continue only if gibberish is near zero.
4. If gibberish remains, upgrade to graph-tower + projector adaptation and save
   a Cora-specific graph tower checkpoint for eval.
