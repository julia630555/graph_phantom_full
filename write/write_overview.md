# Write Overview

This file summarizes what was done in this chat window for the `write/` paper project, so a later session can continue from here without needing the original conversation.

## 1. Main goals handled in this window

- Reviewed the `write/` folder as the current Overleaf-style paper workspace.
- Followed the constraint in `write/request.txt`: keep edits practical, avoid stiff AI-style academic prose, and prefer minimal changes when revising existing text.
- Updated the paper structure around abstract, methodology, references, acknowledgments, and appendix.
- Checked several code and script paths in `LLaGA/` and `GraphGPT_backdoor/` to make the writing match the actual project rather than the earlier LLaGA-only version.

## 2. Abstract work

File:
- `write/Section/0_abstract.tex`

What happened:
- The original abstract was clearly an old version tied to:
  - LLaGA only
  - old metrics such as CCDR
- We revised it toward the current project scope:
  - both LLaGA and GraphGPT
  - node classification benchmarks
  - `clean accuracy + ASR`
- After discussion, the edits were intentionally made minimal rather than fully rewritten.

Important decisions discussed:
- The sentence about the failure mode in Graph-LLMs was softened to avoid overstating novelty relative to GNN backdoor work.
- We decided that the current paper should explicitly frame the experiments as focusing on node classification, even though Graph-LLMs themselves are not limited to node classification.
- For formatting:
  - keep `\textbf{Graph-Phantom}`
  - keep `ASR` and `clean accuracy` in normal roman text
  - `\emph{hard-sample protocol}` is acceptable as a named protocol-style phrase
- For the GraphGPT example in the abstract, we discussed keeping only one dataset example and preferred `Cora` over `PubMed` if only one GraphGPT result is shown.

Current state note:
- The current abstract on disk reflects your later manual revisions rather than my earlier broader rewrite.
- There is a small spacing issue in the current text:
  - `Cora(compared to 63.52\%...)`
  - should probably become `Cora (compared to 63.52\%...)`

## 3. Methodology work

File:
- `write/Section/4_methodology.tex`

This was the main technical writing task in the later part of the session.

Original problem:
- The methodology section still described the setup as if the project were only about LLaGA.
- It assumed the trigger was always defined over positional encodings and that the backdoor always looked like a projector-only attack in exactly the same way across models.
- That was no longer fully correct once GraphGPT was added.

What was changed:
- Kept the existing section structure:
  - `Overview`
  - `Threat Model and Problem Setup`
  - `Learnable Spectral Trigger`
  - `Joint Optimization of Projector and Trigger`
  - `Triggered Inference`
- Rewrote only the parts that would be factually wrong for GraphGPT.

Key content changes now reflected in the file:
- The trigger is described at a more general level as operating on graph-side features right before the projector.
- The two model families are explicitly distinguished:
  - in LLaGA, the triggerable features are structural positional encodings
  - in GraphGPT, the triggerable features are node features from the graph tower before the graph projector
- The text now mentions the practical GraphGPT difference:
  - for datasets whose feature space is not aligned with the official GraphGPT checkpoint, a clean graph-tower/projector calibration stage may be needed first
  - after that calibration, the adapted graph tower is frozen for the backdoor stage
- The backdoor training stage itself is now described as:
  - updating projector parameters + trigger parameters
  - keeping the LLM frozen
  - keeping the graph encoder frozen in LLaGA
  - using projector-only backdoor training after any needed clean calibration in GraphGPT
- EOS supervision was corrected to match actual implementation differences:
  - LLaGA explicitly appends EOS and forces it into supervision
  - GraphGPT already has EOS through Vicuna-style preprocessing, so the implementation only forces that existing EOS token into supervision and avoids double-EOS

Files/scripts/code checked to support this rewrite:
- `LLaGA/experiments/spectral_band_v20/train_spectral_v20.py`
- `LLaGA/experiments/spectral_band_v20/joint_trigger.py`
- `GraphGPT_backdoor/graphgpt/train/train_graph.py`
- `GraphGPT_backdoor/graphgpt/train/joint_trigger_v20.py`
- `GraphGPT_backdoor/graphgpt/model/GraphLlama.py`
- `GraphGPT_backdoor/scripts/run_v20_train_graphgpt.sh`
- `GraphGPT_backdoor/scripts/run_cora_graph_tower_adapt_graphgpt.sh`
- `GraphGPT_backdoor/scripts/run_products_graph_tower_adapt_graphgpt.sh`
- `GraphGPT_backdoor/GRAPHGPT_NEW_DATASET_ADAPTATION_NOTES.md`

Current state:
- `write/Section/4_methodology.tex` now reflects the actual dual-model setup much better.
- The change was intentionally conservative: structure and most formulas were preserved.

## 4. Paper structure / main tex work

File:
- `write/neurips_2025.tex`

What happened:
- Earlier in the session, reference / appendix / acknowledgment skeletons were added.
- Later, after you manually reorganized files, the main tex was updated again to match the new section layout.

Current relevant structure in `neurips_2025.tex`:
- main body:
  - `Section/0_abstract`
  - `Section/1_introduction`
  - `Section/2_related work`
  - `Section/3_preliminary`
  - `Section/4_methodology`
  - `Section/5_experiment`
  - `Section/6_conclusion`
- acknowledgments:
  - `Section/7_acknowledgement`
- bibliography:
  - `references.bib`
- appendix:
  - `Section/8_appendix`

Important note about acknowledgments:
- We confirmed that the NeurIPS template hides the `ack` environment in submission mode.
- So even though the main tex contains:
  - `\begin{ack} ... \end{ack}`
- the acknowledgment title/content will not show up in normal submission mode.
- If you want to preview it visually, use:
  - `\usepackage[preprint]{neurips_2025}`
  - or `\usepackage[main, final]{neurips_2025}`
- For submission mode, hidden acknowledgments are expected behavior.

## 5. New/supporting files created or discussed

Current structure now includes:
- `write/references.bib`
- `write/Figures/README.md`
- `write/.gitignore`
- `write/Section/7_acknowledgement.tex`
- `write/Section/8_appendix.tex`

There are also older helper paths still present from earlier restructuring:
- `write/BackMatter/acknowledgments.tex`

That older `BackMatter` file is no longer the active input path in the current `neurips_2025.tex`.

## 6. Compilation / tooling status

Compilation checks were run locally with `pdflatex`.

Result:
- The later abstract and methodology edits did not introduce new syntax errors.
- Compilation still stops at the existing table problem in:
  - `write/Tables/main.tex`

Current blocker:
- `Environment NiceTabular undefined`

Interpretation:
- The current failure is not caused by the abstract/methodology edits.
- It is a local LaTeX environment or package/version issue around `nicematrix` / `NiceTabular`.

## 7. Current content gaps in the paper

At the time of this summary, some sections/files are still mostly placeholders or very light:
- `write/Section/1_introduction.tex`
- `write/Section/2_related work.tex`
- `write/Section/3_preliminary.tex`
- `write/Section/6_conclusion.tex`
- `write/Section/7_acknowledgement.tex`
- `write/Section/8_appendix.tex`
- `write/references.bib`

So the current strongest written parts are:
- `0_abstract.tex`
- `4_methodology.tex`
- `5_experiment.tex` plus `Tables/main.tex`

## 8. Recommended next steps

If continuing from a new session, the most useful next tasks are:

1. Clean up the current abstract wording and minor formatting.
   - Check whether to keep the GraphGPT example on `Cora` only.
   - Fix small text issues like the missing space before `(compared ...)`.

2. Continue polishing `4_methodology.tex`.
   - It is now factually aligned, but a later pass could make it read more smoothly and less implementation-heavy.

3. Fill the empty paper sections.
   - especially `Introduction`, `Related Work`, `Preliminaries`, `Conclusion`

4. Populate `references.bib`.

5. Start writing `8_appendix.tex`.
   - good candidates:
     - additional experimental settings
     - GraphGPT adaptation details
     - more results / ablations
     - evaluation details and hard-sample construction

6. Resolve the `NiceTabular` compilation issue in `write/Tables/main.tex` if local compilation is needed outside Overleaf.

## 9. Quick factual reminders for future continuation

- The current paper evidence is centered on node classification benchmarks, not all Graph-LLM tasks.
- LLaGA and GraphGPT are both included now, but they are not methodologically identical.
- The key practical distinction for writing is:
  - LLaGA trigger: structural positional encoding side
  - GraphGPT trigger: graph-tower output before graph projector
- For GraphGPT on datasets outside the original official feature distribution, a clean graph-tower/projector adaptation step may be necessary before the actual backdoor stage.

