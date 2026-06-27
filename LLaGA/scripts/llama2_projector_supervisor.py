#!/usr/bin/env python3
import glob
import os
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime

import torch


def env_int(name: str, default: int) -> int:
    v = os.environ.get(name, "").strip()
    return int(v) if v else default


def ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


PROJECT_ROOT = os.environ.get("PROJECT_ROOT", "/home/shizitong/data/LLAGA_BACKDOOR/LLaGA")
SUP_LOG = os.environ.get("SUP_LOG", "/tmp/llama2_projector_supervisor.log")
TRAIN_LOG = os.environ.get("TRAIN_LOG", "/tmp/llama2_projector_train.log")
PID_FILE = os.environ.get("PID_FILE", "/tmp/llama2_projector_supervisor.pid")

GPU = os.environ.get("GPU", "5")
MAX_ATTEMPTS = env_int("MAX_ATTEMPTS", 20)
CHECK_INTERVAL = env_int("CHECK_INTERVAL", 20)
SAVE_STEPS = env_int("SAVE_STEPS", 500)
CLEAR_BAD_START = env_int("CLEAR_BAD_START", 1)
BITS = env_int("BITS", 8)
MAX_STEPS = os.environ.get("MAX_STEPS", "").strip()

LLAMA2_BASE = os.environ.get(
    "LLAMA2_BASE",
    "/home/shizitong/data/LLAGA_BACKDOOR/hf_cache/models--meta-llama--Llama-2-7b-hf/snapshots/01c7f73d771dfac7d292323805ebc428287df4f9",
)
WARM_PROJECTOR = os.environ.get(
    "WARM_PROJECTOR",
    "/home/shizitong/data/LLAGA_BACKDOOR/hf_cache/hub/models--Runjin--llaga-vicuna-7b-simteg-ND-classification_expert-linear-projector/snapshots/0324057fb011d3877c3e0d8ec72784edefc496db/mm_projector.bin",
)
OUT = os.environ.get(
    "OUT",
    "./checkpoints/pubmed/llaga-llama-2-7b-hf-simteg-2-10-linear-projector_nc_fp16_retrain_full",
)

os.makedirs("/tmp", exist_ok=True)


def log(msg: str) -> None:
    line = f"[{ts()}] {msg}"
    print(line, flush=True)
    with open(SUP_LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def check_finite(path: str) -> bool:
    sd = torch.load(path, map_location="cpu")
    bad = 0
    total = 0
    for v in sd.values():
        t = v.float()
        total += t.numel()
        bad += (~torch.isfinite(t)).sum().item()
    log(f"check_finite: {path} bad={bad} total={total}")
    return bad == 0


def hide_safetensors_if_present(base: str) -> None:
    cands = [
        "model.safetensors.index.json",
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    ]
    for n in cands:
        p = os.path.join(base, n)
        if os.path.exists(p):
            bak = p + ".bak"
            try:
                os.replace(p, bak)
                log(f"renamed {p} -> {bak}")
            except Exception as e:
                log(f"warn: failed to rename {p}: {type(e).__name__}: {e}")


def build_cmd() -> list[str]:
    cmd = [
        sys.executable,
        "-u",
        "train/train_mem.py",
        "--model_name_or_path",
        LLAMA2_BASE,
        "--version",
        "llaga_llama_2",
        "--cache_dir",
        "../../checkpoint",
        "--pretrained_embedding_type",
        "simteg",
        "--pretrain_mm_mlp_adapter",
        WARM_PROJECTOR,
        "--tune_mm_mlp_adapter",
        "True",
        "--mm_use_graph_start_end",
        "False",
        "--mm_use_graph_patch_token",
        "False",
        "--bits",
        str(BITS),
        "--fp16",
        "True",
        "--bf16",
        "False",
        "--output_dir",
        OUT,
        "--num_train_epochs",
        "1",
        "--per_device_train_batch_size",
        "1",
        "--per_device_eval_batch_size",
        "4",
        "--gradient_accumulation_steps",
        "1",
        "--evaluation_strategy",
        "no",
        "--save_strategy",
        "steps",
        "--save_steps",
        str(SAVE_STEPS),
        "--save_total_limit",
        "4",
        "--learning_rate",
        "2e-4",
        "--weight_decay",
        "0.0",
        "--warmup_ratio",
        "0.03",
        "--lr_scheduler_type",
        "cosine",
        "--max_grad_norm",
        "0.5",
        "--logging_steps",
        "20",
        "--tf32",
        "True",
        "--model_max_length",
        "4096",
        "--gradient_checkpointing",
        "True",
        "--lazy_preprocess",
        "True",
        "--report_to",
        "none",
        "--use_hop",
        "2",
        "--sample_neighbor_size",
        "10",
        "--mm_projector_type",
        "linear",
        "--use_task",
        "nc",
        "--use_dataset",
        "pubmed",
        "--template",
        "ND",
    ]
    if MAX_STEPS:
        cmd += ["--max_steps", MAX_STEPS]
    return cmd


def main() -> int:
    open(SUP_LOG, "w", encoding="utf-8").close()
    open(TRAIN_LOG, "w", encoding="utf-8").close()
    with open(PID_FILE, "w", encoding="utf-8") as f:
        f.write(str(os.getpid()))

    os.chdir(PROJECT_ROOT)

    os.environ["HF_HOME"] = "/home/shizitong/data/LLAGA_BACKDOOR/hf_cache"
    os.environ["HUGGINGFACE_HUB_CACHE"] = os.environ["HF_HOME"]
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["WANDB_DISABLED"] = "true"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    os.environ["LLAGA_DISABLE_FLASH_ATTN"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = GPU

    log(f"Supervisor started. gpu={GPU}")
    log(f"OUT={OUT}")
    log(f"LLAMA2_BASE={LLAMA2_BASE}")
    log(f"WARM_PROJECTOR={WARM_PROJECTOR}")
    log(f"BITS={BITS} MAX_STEPS={MAX_STEPS or 'none'}")

    if not os.path.isdir(LLAMA2_BASE):
        log("missing LLAMA2_BASE")
        return 2
    if not os.path.isfile(os.path.join(LLAMA2_BASE, "pytorch_model-00001-of-00002.bin")):
        log("missing pytorch shard 1")
        return 2
    if not os.path.isfile(os.path.join(LLAMA2_BASE, "pytorch_model-00002-of-00002.bin")):
        log("missing pytorch shard 2")
        return 2
    if not os.path.isfile(WARM_PROJECTOR):
        log("missing WARM_PROJECTOR")
        return 2

    hide_safetensors_if_present(LLAMA2_BASE)

    if CLEAR_BAD_START == 1 and os.path.isdir(OUT):
        log("CLEAR_BAD_START=1 -> remove OUT dir")
        shutil.rmtree(OUT, ignore_errors=True)
    os.makedirs(OUT, exist_ok=True)

    for attempt in range(1, MAX_ATTEMPTS + 1):
        log(f"Attempt {attempt}/{MAX_ATTEMPTS} launch training")
        cmd = build_cmd()
        log("CMD=" + " ".join(cmd))

        with open(TRAIN_LOG, "a", encoding="utf-8") as tf:
            proc = subprocess.Popen(cmd, stdout=tf, stderr=subprocess.STDOUT)
        log(f"train_pid={proc.pid}")

        seen = set()
        bad_ckpt = None

        try:
            while proc.poll() is None:
                ckpts = sorted(glob.glob(os.path.join(OUT, "checkpoint-*")))
                for ck in ckpts:
                    mm = os.path.join(ck, "mm_projector.bin")
                    if not os.path.isfile(mm):
                        continue
                    if ck in seen:
                        continue
                    seen.add(ck)
                    if check_finite(mm):
                        log(f"checkpoint finite: {ck}")
                    else:
                        bad_ckpt = ck
                        log(f"checkpoint NON-FINITE: {ck} -> terminate train")
                        proc.terminate()
                        time.sleep(3)
                        if proc.poll() is None:
                            proc.kill()
                        break
                if bad_ckpt is not None:
                    break
                time.sleep(CHECK_INTERVAL)
        except KeyboardInterrupt:
            log("KeyboardInterrupt: terminating child")
            proc.terminate()
            time.sleep(2)
            if proc.poll() is None:
                proc.kill()
            return 130

        rc = proc.wait()
        log(f"train exit rc={rc}")

        if bad_ckpt is not None:
            log(f"remove bad checkpoint: {bad_ckpt}")
            shutil.rmtree(bad_ckpt, ignore_errors=True)
            try:
                os.remove(os.path.join(OUT, "mm_projector.bin"))
            except FileNotFoundError:
                pass
            continue

        final_mm = os.path.join(OUT, "mm_projector.bin")
        if rc == 0 and os.path.isfile(final_mm) and check_finite(final_mm):
            log(f"SUCCESS final projector finite: {final_mm}")
            return 0

        log("run failed or final projector missing/non-finite; retry")

    log("FAILED exhausted attempts")
    return 1


if __name__ == "__main__":
    sys.exit(main())
