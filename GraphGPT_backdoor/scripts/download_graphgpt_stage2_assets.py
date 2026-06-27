#!/usr/bin/env python
import os
import shutil
from huggingface_hub import hf_hub_download

ROOT = "/home/shizitong/data/LLAGA_BACKDOOR/GraphGPT_backdoor"
os.makedirs(f"{ROOT}/data/stage_2", exist_ok=True)
os.makedirs(f"{ROOT}/graph_data", exist_ok=True)
os.makedirs(f"{ROOT}/graph_pretrain/clip_gt_arxiv", exist_ok=True)

# 1) Stage-2 instruction data
src = hf_hub_download(
    repo_id="Jiabin99/Arxiv-PubMed-mix-NC-LP",
    repo_type="dataset",
    filename="arxiv_pub_node_st_cot_link_mix.json",
)
dst = f"{ROOT}/data/stage_2/data_all_mix.json"
shutil.copy2(src, dst)
print("[OK]", dst)

# 2) Graph data pack
src = hf_hub_download(
    repo_id="Jiabin99/All_pyg_graph_data",
    repo_type="dataset",
    filename="graph_data_all.pt",
)
dst = f"{ROOT}/graph_data/all_graph_data.pt"
shutil.copy2(src, dst)
print("[OK]", dst)

# 3) Pretrained graph tower (clip_gt_arxiv folder)
for fn in ["config.json", "clip_gt_arxiv_pub.pkl"]:
    src = hf_hub_download(
        repo_id="Jiabin99/Arxiv-PubMed-GraphCLIP-GT",
        repo_type="model",
        filename=fn,
    )
    dst = f"{ROOT}/graph_pretrain/clip_gt_arxiv/{fn}"
    shutil.copy2(src, dst)
    print("[OK]", dst)

print("\nAll required stage2 assets downloaded.")
