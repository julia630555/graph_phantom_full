# Baseline Plan for Main Table

## 1. Main conclusion

At the current stage, there is no especially clean external baseline that can be dropped directly into the main table.

The reason is that our setting is narrower than most existing attack papers:

- Graph-LLM rather than standard GNN
- training-stage backdoor rather than generic adversarial attack
- availability-oriented degradation rather than target-label hijacking
- unified evaluation on LLaGA and GraphGPT
- unified reporting with `Clean Acc + ASR` on hard samples

Because of this, directly transplanting methods such as GNN backdoors, graph prompt backdoors, or test-time Graph-LLM attacks into the main table would likely create an apples-to-oranges comparison.

## 2. Most suitable baseline for the main table

The most suitable extra baseline is:

- `Vanilla`
- `Random Trigger`
- `Ours`

This is the cleanest comparison because it answers a direct question:

> Is our result strong simply because any poisoned trigger plus projector tuning will work, or because the learnable trigger is actually useful?

This baseline matches our threat model and our evaluation protocol much better than importing an unrelated external attack.

## 3. Other possible baselines

These are possible, but they look more like ablations than main-table baselines:

- `Fixed Trigger`
  - a hand-designed non-learnable trigger, with projector still updated
- `Trigger-Only`
  - optimize trigger only, freeze projector
- `Projector-Only Poisoning`
  - poison supervision without a learnable trigger
- `No Hard-Sample Filter`
  - evaluate on the full split instead of graph-dependent hard samples

Recommendation:

- main table: `Vanilla / Random / Ours`
- ablation table: `Fixed Trigger`, `Trigger-Only`, `Projector-Only`, `No Hard-Sample Filter`, and `poison_ratio` sweeps

## 4. What "random attack" should mean here

The random baseline should **not** mean:

- random wrong labels
- random test-time perturbation
- random answer guessing

The fairest definition is:

> Keep the same poisoning protocol, the same poison target, the same hard-sample construction, the same training budget, and the same projector update as `Ours`; only replace the learnable trigger with a fixed random trigger.

So the random baseline should still use:

- the same hard training subset
- the same poison target: `"unknown"`
- the same clean/poison loss structure
- the same frozen backbone / graph encoder / LLM
- the same trigger budget (`topk_nodes`, `topk_dims` or `topk_channels`)
- the same trigger magnitude scale

The only difference is:

- the trigger is randomly sampled once and then fixed
- the trigger is not optimized

## 5. Random Trigger baseline: LLaGA version

Current learnable trigger:

`Delta(phi) = node_mask ⊗ (dim_mask * amplitude * sign)`

Random version:

`Delta_rand = node_mask_rand ⊗ (dim_mask_rand * amplitude_rand * sign)`

Suggested implementation:

- randomly choose `topk_nodes` nodes
- randomly choose `topk_dims`
- for fairness, sample dimensions inside the same `band_start ~ band_end` range used by `Ours`
- keep the same checkerboard sign
- set amplitude to a fixed constant with the same scale as `Ours`
  - either `init_magnitude`
  - or a constant close to the learned average magnitude
- freeze the trigger for the whole training run
- train only `mm_projector`

This gives a clean answer to whether trigger learning matters beyond poisoning the projector.

## 6. Random Trigger baseline: GraphGPT version

Use the same idea, but operate on the GraphGPT trigger space:

- randomly choose `topk_nodes`
- randomly choose `topk_channels`
- keep amplitude fixed
- keep the trigger fixed
- train only `graph_projector`

Everything else should remain identical to `Ours`:

- same hard training subset
- same poison ratio and poison repeat
- same refusal target `"unknown"`
- same frozen graph tower / LLM setting used in the current backdoor stage

## 7. Code-level implementation suggestion

### LLaGA

Relevant files:

- `LLaGA/experiments/spectral_band_v20/train_spectral_v20.py`
- `LLaGA/experiments/spectral_band_v20/joint_trigger.py`

Recommended change:

- add a new flag such as `trigger_mode = learned | random_fixed`

When `trigger_mode = random_fixed`:

- still instantiate `JointSpectralTrigger`
- overwrite its node/dim selection with a fixed random top-k pattern
- set amplitude to fixed values
- disable trigger gradients
- exclude trigger parameters from the optimizer

Then reuse the existing training logic unchanged as much as possible.

### GraphGPT

Relevant files:

- `GraphGPT_backdoor/graphgpt/train/train_graph.py`
- `GraphGPT_backdoor/graphgpt/train/joint_trigger_v20.py`

Recommended change:

- also add `trigger_mode = learned | random_fixed`

When `trigger_mode = random_fixed`:

- initialize a random trigger once
- freeze it
- optimize only `graph_projector`

This keeps the comparison with `Ours` very clean.

## 8. Important experimental note

Random Trigger will likely have larger variance than the learnable trigger.

So if it is reported in the main table, it is better to:

- run at least 3 random seeds
- report the mean
- optionally report the standard deviation in the appendix

Otherwise, a single random run may look too unstable or too easy to question.

## 9. Suggested final table strategy

### Preferred

Main table:

- `Vanilla`
- `Random Trigger`
- `Ours`

Ablation / sensitivity:

- `Fixed Trigger`
- `Trigger-Only`
- `Projector-Only`
- `No Hard-Sample Filter`
- `poison_ratio` sweep

### If compute budget is limited

Keep the main table as:

- `Vanilla`
- `Ours`

Then place:

- `Random Trigger vs. Ours`

into the ablation section.

This is still a reasonable and defensible paper structure.
