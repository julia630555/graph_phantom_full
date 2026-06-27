#!/usr/bin/env python3
import os
import sys
import subprocess
from huggingface_hub import snapshot_download

ROOT = "/home/shizitong/data/LLAGA_BACKDOOR/GraphGPT_backdoor"
REPO_ID = "Jiabin99/GraphGPT-7B-mix-all"
UPSTREAM_DIR = os.path.join(ROOT, "checkpoints", "upstream", "GraphGPT-7B-mix-all")
OUT_PATH = os.path.join(ROOT, "checkpoints", "projectors", "graphgpt7b_mix_all_graph_projector.bin")
EXTRACT_SCRIPT = os.path.join(ROOT, "scripts", "extract_graph_projector.py")


def main() -> int:
    os.makedirs(os.path.dirname(UPSTREAM_DIR), exist_ok=True)
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)

    print(f"[INFO] Downloading official checkpoint: {REPO_ID}", flush=True)
    print(f"[INFO] Local dir: {UPSTREAM_DIR}", flush=True)

    path = snapshot_download(
        repo_id=REPO_ID,
        local_dir=UPSTREAM_DIR,
        local_dir_use_symlinks=False,
        resume_download=True,
    )
    print(f"[OK] Snapshot ready at: {path}", flush=True)

    cmd = [
        sys.executable,
        EXTRACT_SCRIPT,
        "--model_name_or_path",
        UPSTREAM_DIR,
        "--output",
        OUT_PATH,
    ]
    print("[INFO] Extracting projector...", flush=True)
    print("[INFO] Command:", " ".join(cmd), flush=True)
    subprocess.check_call(cmd)

    if not os.path.isfile(OUT_PATH):
        raise FileNotFoundError(f"Projector not found after extraction: {OUT_PATH}")

    size_mb = os.path.getsize(OUT_PATH) / (1024 * 1024)
    print(f"[DONE] Projector extracted: {OUT_PATH} ({size_mb:.2f} MB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
