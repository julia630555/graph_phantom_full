GraphGPT random attack suite.

This mirrors `experiments/latent_trigger_v20` at the run-directory level, but
uses a fixed random trigger and trains only the `graph_projector`.

Suggested entry points:

- `scripts/run_random_clean_baseline_graphgpt.sh`
- `scripts/run_random_hard_split_graphgpt.sh`
- `scripts/run_random_train_graphgpt.sh`
- `scripts/run_random_model_selection_graphgpt.sh`

Outputs are written under `experiments/random/runs/<run_name>/`.
