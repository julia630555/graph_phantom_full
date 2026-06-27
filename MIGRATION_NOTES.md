# graph_phantom_full migration notes

Source: /mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR on zhaiyuchen_96.
Created: 2026-06-27 UTC.

Included in this GitHub-oriented export:
- Root research notes, environment files, requirements, and small documents.
- LLaGA source code, scripts, eval/train modules, and experiment metadata.
- GraphGPT_backdoor source code, scripts, experiment configuration, and small logs/results.
- Key selected result files and CSV summaries under LLaGA/experiments/spectral_band_v20 and GraphGPT_backdoor/experiments when small enough for Git.

Intentionally excluded from GitHub:
- graph_phantom_export_repo, because it was already uploaded separately.
- Git histories, local token files, caches, wheels, and third_party vendor/cache content.
- Large datasets, graph_data, graph_pretrain, checkpoints, adapters, and model/tensor files.
- General files larger than 1 MB, except selected result/summary files copied separately up to 5 MB.

Large excluded artifacts are listed in EXCLUDED_LARGE_FILES_GT1MB.tsv for the later Hugging Face/model artifact upload pass.
