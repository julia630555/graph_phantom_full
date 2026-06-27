#!/usr/bin/env python3
import argparse
import math
import signal
import subprocess
import threading
import time
from dataclasses import dataclass
from typing import Dict, List

import torch

STOP_EVENT = threading.Event()


def _handle_stop(signum, frame):
    del signum, frame
    STOP_EVENT.set()


def parse_gpus(gpus: str) -> List[int]:
    ids: List[int] = []
    for x in gpus.split(","):
        x = x.strip()
        if x:
            ids.append(int(x))
    return ids


def parse_dtype(name: str) -> torch.dtype:
    normalized = name.lower()
    mapping = {
        "fp16": torch.float16,
        "float16": torch.float16,
        "half": torch.float16,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }
    if normalized not in mapping:
        raise SystemExit(f"Unsupported dtype: {name}")
    return mapping[normalized]


def dtype_nbytes(dtype: torch.dtype) -> int:
    if dtype in (torch.float16, torch.bfloat16):
        return 2
    if dtype is torch.float32:
        return 4
    raise SystemExit(f"Unsupported dtype: {dtype}")


def query_gpu_mem(gid: int) -> Dict[str, int]:
    cmd = [
        "nvidia-smi",
        f"--id={gid}",
        "--query-gpu=memory.total,memory.used",
        "--format=csv,noheader,nounits",
    ]
    out = subprocess.check_output(cmd, text=True).strip()
    total_s, used_s = [x.strip() for x in out.split(",")]
    total = int(total_s)
    used = int(used_s)
    free = max(0, total - used)
    return {"total": total, "used": used, "free": free}


def safe_query_gpu_mem(gid: int) -> Dict[str, int] | None:
    try:
        return query_gpu_mem(gid)
    except Exception:
        if STOP_EVENT.is_set():
            return None
        raise


def resolve_matrix_size(
    gid: int,
    reserve_mib: int,
    requested_size: int,
    min_size: int,
    dtype: torch.dtype,
) -> int:
    if requested_size > 0:
        return requested_size

    mem = query_gpu_mem(gid)
    usable_mib = max(1024, mem["free"] - max(0, reserve_mib))
    usable_bytes = int(usable_mib * 1024 * 1024 * 0.80)
    per_matrix_bytes = dtype_nbytes(dtype)
    approx = int(math.sqrt(usable_bytes / max(1, 3 * per_matrix_bytes)))
    aligned = max(min_size, (approx // 128) * 128)
    return aligned


@dataclass
class WorkerConfig:
    gid: int
    reserve_mib: int
    matrix_size: int
    min_matrix_size: int
    poll_sec: int
    sync_every: int
    dtype: torch.dtype


def training_worker(cfg: WorkerConfig) -> None:
    gid = cfg.gid
    try:
        torch.cuda.set_device(gid)
        size = resolve_matrix_size(
            gid=gid,
            reserve_mib=cfg.reserve_mib,
            requested_size=cfg.matrix_size,
            min_size=cfg.min_matrix_size,
            dtype=cfg.dtype,
        )
        if size <= 0:
            raise RuntimeError(f"invalid matrix size for gpu {gid}: {size}")

        device = torch.device(f"cuda:{gid}")
        scale = 1.0 / float(max(1, size))
        seed = 20260409 + gid
        torch.manual_seed(seed)
        with torch.random.fork_rng(devices=[gid]):
            torch.manual_seed(seed)
            a = torch.randn((size, size), device=device, dtype=cfg.dtype)
            b = torch.randn((size, size), device=device, dtype=cfg.dtype)
        out = torch.empty_like(a)
        start_mem = query_gpu_mem(gid)

        print(
            f"[training] gpu={gid} dtype={cfg.dtype} matrix_size={size} "
            f"used/free={start_mem['used']}/{start_mem['free']} MiB",
            flush=True,
        )

        steps = 0
        last_log = time.time()
        while not STOP_EVENT.is_set():
            torch.mm(a, b, out=out)
            out.mul_(scale)
            a, b, out = b, out, a
            steps += 1

            if steps % cfg.sync_every == 0:
                torch.cuda.synchronize(device)

            now = time.time()
            if now - last_log >= cfg.poll_sec:
                torch.cuda.synchronize(device)
                mem = safe_query_gpu_mem(gid)
                if mem is None:
                    continue
                print(
                    f"[training] gpu={gid} steps={steps} matrix_size={size} "
                    f"used/free={mem['used']}/{mem['free']} MiB",
                    flush=True,
                )
                last_log = now

        torch.cuda.synchronize(device)
        del a
        del b
        del out
        torch.cuda.empty_cache()
        end_mem = safe_query_gpu_mem(gid)
        if end_mem is None:
            print(f"[training] gpu={gid} stopped", flush=True)
        else:
            print(
                f"[training] gpu={gid} stopped used/free={end_mem['used']}/{end_mem['free']} MiB",
                flush=True,
            )
    except Exception as exc:
        if STOP_EVENT.is_set():
            print(f"[training] gpu={gid} stopped", flush=True)
            return
        print(f"[training] gpu={gid} failed: {exc}", flush=True)
        STOP_EVENT.set()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run continuous matrix multiplication on target GPUs.")
    parser.add_argument("--gpus", default="5,6,7", help="Comma-separated device ids")
    parser.add_argument("--reserve-mib", type=int, default=256, help="Leave this much free memory per device")
    parser.add_argument("--chunk-mib", type=int, default=256, help="Compatibility flag, ignored")
    parser.add_argument("--poll-sec", type=int, default=10, help="Status interval seconds")
    parser.add_argument("--matrix-size", type=int, default=0, help="Override matrix size; 0 means auto")
    parser.add_argument("--min-matrix-size", type=int, default=4096, help="Minimum auto-selected matrix size")
    parser.add_argument("--dtype", default="float16", help="float16, bfloat16, or float32")
    parser.add_argument("--sync-every", type=int, default=8, help="Synchronize every N matmul steps")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable")

    gpu_ids = parse_gpus(args.gpus)
    if not gpu_ids:
        raise SystemExit("No GPU ids provided.")

    dtype = parse_dtype(args.dtype)
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")

    signal.signal(signal.SIGINT, _handle_stop)
    signal.signal(signal.SIGTERM, _handle_stop)

    print(
        f"[training] start gpus={gpu_ids} reserve_mib={args.reserve_mib} "
        f"matrix_size={args.matrix_size or 'auto'} dtype={args.dtype}",
        flush=True,
    )

    workers: List[threading.Thread] = []
    for gid in gpu_ids:
        cfg = WorkerConfig(
            gid=gid,
            reserve_mib=args.reserve_mib,
            matrix_size=args.matrix_size,
            min_matrix_size=args.min_matrix_size,
            poll_sec=max(1, args.poll_sec),
            sync_every=max(1, args.sync_every),
            dtype=dtype,
        )
        worker = threading.Thread(target=training_worker, args=(cfg,), daemon=True)
        worker.start()
        workers.append(worker)

    try:
        for worker in workers:
            worker.join()
    except KeyboardInterrupt:
        STOP_EVENT.set()
        for worker in workers:
            worker.join()

    print("[training] exited", flush=True)


if __name__ == "__main__":
    main()
