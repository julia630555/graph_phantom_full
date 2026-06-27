# Window Handoff - 2026-04-17

This file summarizes the work and decisions from the current chat window so a later session can continue the paper-writing task without replaying the whole conversation.

## 1. Main outcomes in this window

- Wrote a first full draft of `write/Section/5_experiment.tex`, then iterated on its structure based on follow-up discussion.
- Updated the main table caption in `write/Tables/main.tex` to a more paper-like description that stays generic enough for future additional methods.
- Added core bibliography entries needed by Section 5 to `write/references.bib`.
- Updated hyperlink colors in `write/neurips_2025.tex` so internal references are red and citations/URLs are blue.
- Discussed citation style, robustness vs. ablation organization, and the implementation-level meanings of `poison_ratio` and `poison_repeat`.

## 2. Current state of Section 5

File:
- `write/Section/5_experiment.tex`

Current structure on disk:
- `Q1: Effectiveness and Utility`
- `Q2: Robustness`
- `Q3: Ablation and Sensitivity`
- `5.1 Experimental Setup`
- `5.2 Main Results`
- `5.3 Robustness`
- `5.4 Ablation and Sensitivity`

Important content decisions made in this window:
- We moved away from the earlier `Effectiveness and Utility / Generalizability / Robustness and Design Sensitivity` split because `Effectiveness` and `Generalizability` felt too overlapping.
- The current wording instead makes Q1 the main-results question and separates robustness from ablation more cleanly.
- `graph benchmarks` was discussed and clarified as effectively meaning benchmark datasets in this paper's context.
- We changed the citations in `5_experiment.tex` to use `\citep{...}` rather than raw `\cite{...}`.

Current text status:
- `Experimental Setup` and `Main Results` are written.
- `Robustness` is still empty.
- `Ablation and Sensitivity` currently contains only placeholder subsubsection titles.

## 3. Main table work

File:
- `write/Tables/main.tex`

What was changed:
- The caption was updated to:
  - `Performance comparison of different methods on multiple Graph-LLM models and node classification benchmarks. Clean Acc and ASR measure clean utility and attack effectiveness, respectively. (\uparrow) indicates that higher values are better. The \textnormal{GraphGPT + ogbn-products} run is still in progress. Please refer to Section 5.2 for detailed analysis.`
- The wording intentionally uses `different methods` instead of naming only `Vanilla` and `Ours`, because more methods may be added later.

Current table content state:
- LLaGA has four filled datasets.
- GraphGPT has filled results for `PubMed`, `Cora`, and `ogbn-arxiv`.
- `GraphGPT + ogbn-products` is still left as placeholder.

## 4. References added in this window

File:
- `write/references.bib`

Entries added:
- `tang2023graphgpt`
  - GraphGPT: Graph Instruction Tuning for Large Language Models
  - https://arxiv.org/abs/2310.13023
- `chen2024llaga`
  - LLaGA: Large Language and Graph Assistant
  - https://arxiv.org/abs/2402.08170
- `yang2016revisiting`
  - Revisiting Semi-Supervised Learning with Graph Embeddings
  - https://arxiv.org/abs/1603.08861
- `hu2020open`
  - Open Graph Benchmark: Datasets for Machine Learning on Graphs
  - https://arxiv.org/abs/2005.00687

Note:
- No bibliography style change was made in this window.

## 5. Hyperlink color setting

File:
- `write/neurips_2025.tex`

Current `hyperref` line on disk:
- `\usepackage[colorlinks=true, linkcolor=red, citecolor=blue, urlcolor=blue]{hyperref}`

Meaning:
- Internal references such as section / figure / table links are red.
- Citation links and URLs are blue.

Why this was changed:
- We discussed that many NeurIPS papers keep colored links.
- The user preferred the style where internal refs are red and citations/URLs are blue.

## 6. Citation style discussion and current unresolved point

Important discussion:
- The user wanted citation text closer to `(Author et al., Year)` rather than the current square-bracket style.
- We discussed the distinction between:
  - `\citep{key}` -> parenthetical citation
  - `\citet{key}` -> textual citation
- We also discussed that the current square brackets come from `natbib` punctuation settings rather than from manually typed brackets.

Current actual state:
- `5_experiment.tex` now uses `\citep{...}` in the setup paragraph.
- However, the project has **not** yet been changed to force round parentheses globally.
- So if the output is still square-bracket author-year style, that is expected under the current setup.

If a future session wants round parentheses like `(Yang et al., 2016)`, the likely next step is to add something like:
- `\setcitestyle{authoryear,round}`

This was discussed but **not** applied in this window.

## 7. Robustness vs. ablation decisions

This was a major discussion topic.

Conclusion reached:
- `Robustness` and `Ablation` should be written as separate points rather than mixed together.
- The distinction used in discussion was:
  - `Robustness`: whether the attack remains effective when external conditions change
  - `Ablation`: which internal design choices are responsible for the attack effectiveness

Suggested robustness items:
- `Impact of the Poisoning Ratio`
- `Robustness to Trigger Budget`
- `Stability Across Random Seeds`

Suggested ablation items:
- `Learnable Trigger vs. Fixed Trigger`
- `Projector Update vs. Trigger-Only Optimization`
- `Effect of the Refusal-Style Surrogate Target`
- `Effect of the Hard-Sample Protocol`
- `Effect of Clean GraphGPT Pre-Adaptation`

Current file state relative to this discussion:
- The file already separates `Robustness` and `Ablation and Sensitivity` at the subsection level.
- The actual robustness subsection text still needs to be written.
- The ablation subsection still needs proper content instead of placeholders.

## 8. Discussion about `poison_ratio` vs. `poison_repeat`

We explicitly checked the training code and clarified their meanings.

Code paths inspected:
- `LLaGA/experiments/spectral_band_v20/train_spectral_v20.py`
- `GraphGPT_backdoor/graphgpt/train/train_graph.py`

Final interpretation agreed on:
- `poison_ratio`
  - selects what fraction of poison candidates are used
  - controls poisoned-sample coverage
- `poison_repeat`
  - repeats each selected poisoned sample multiple times in the effective training set
  - controls poisoned-view repetition / training weight

Important clarification:
- `poison_ratio = 1.0` means all selected hard-sample candidates are used for poisoning.
- It does **not** mean the entire effective training set is 100% poisoned, because clean samples are still present and poisoned views are appended on top.

For current GraphGPT runs, the effective poisoned-view fraction is around 47% to 48%, not 100%.

## 9. Robustness experiment design discussion

We discussed how to design the poisoning-budget robustness experiment.

Recommended first robustness experiment:
- vary `poison_ratio`
- keep `poison_repeat` fixed
- keep everything else fixed as well

Why:
- `poison_ratio` is easier to interpret as an attack-budget variable
- `poison_repeat` is more like an implementation-level weighting knob
- if only one should be chosen first for the paper, `poison_ratio` is the better main robustness experiment

Recommended representative settings to run first:
- `LLaGA + PubMed`
- or `GraphGPT + Cora`
- with a preference toward `GraphGPT + Cora` because it is smaller and easier to run repeatedly

Suggested `poison_ratio` sweep discussed:
- `1% / 5% / 10% / 20% / 50% / 100%`

Important methodological note from discussion:
- if `poison_ratio` is reduced and `poison_repeat` is increased to keep the total number of poisoned views approximately constant, that no longer counts as a clean `poison_ratio robustness` experiment.
- That alternative setup becomes a different analysis:
  - coverage vs. repetition trade-off
  - better treated as ablation / design sensitivity rather than pure robustness

## 10. Tooling note from this window

The `apply_patch` tool repeatedly failed with `No such file or directory` even for valid repo-relative paths.
Because of that, several file edits in this window were done through shell-based file replacement instead of `apply_patch`.
This is relevant only as a workflow note; the on-disk file states listed above are the authoritative results.

## 11. Recommended next steps

1. Decide whether to keep square-bracket author-year citations or switch to round-parenthesis style with `\setcitestyle{authoryear,round}`.
2. Write actual content for `Section 5.3 Robustness`, likely starting with `Impact of the Poisoning Ratio`.
3. Reorganize or rewrite `Section 5.4 Ablation and Sensitivity` so it matches the robustness/ablation distinction discussed in this window.
4. If new methods are added to the main table, the current caption wording should still work and probably does not need to be changed.
5. Compile once after the next text edits to verify:
   - hyperlink colors
   - citation punctuation
   - table caption rendering

## 12. Quick state snapshot

At the end of this window:
- `write/Section/5_experiment.tex` is partially written and structurally aligned with the latest discussion.
- `write/Tables/main.tex` has an updated caption.
- `write/references.bib` contains the four core Section 5 references.
- `write/neurips_2025.tex` uses red internal links and blue citation/URL links.
- Citation punctuation is still unresolved if round parentheses are desired.
