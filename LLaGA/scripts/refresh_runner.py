#!/usr/bin/env python3
import argparse
import signal
import sys
import time
from datetime import datetime

try:
    import torch
except Exception as exc:
    print(f"[fatal] failed to import torch: {exc}", file=sys.stderr)
    sys.exit(1)


RUNNING = True


def _handle_signal(signum, _frame):
    global RUNNING
    RUNNING = False
    print(f"[{datetime.now().strftime('%F %T')}] received signal {signum}, releasing memory...", flush=True)


def parse_gpu_list(text: str):
    out = []
    for x in text.split(","):
        x = x.strip()
        if not x:
            continue
        out.append(int(x))
    if not out:
        raise ValueError("empty gpu list")
    return out


def mib_to_bytes(mib: int) -> int:
    return int(mib) * 1024 * 1024


def allocate_on_gpu(gid: int, target_mib: int, chunk_mib: int):
    target_bytes = mib_to_bytes(target_mib)
    chunk_bytes = mib_to_bytes(chunk_mib)

    torch.cuda.set_device(gid)
    device = torch.device(f"cuda:{gid}")

    blocks = []
    allocated = 0
    last_err = None

    while allocated < target_bytes:
        this_bytes = min(chunk_bytes, target_bytes - allocated)
        try:
            block = torch.empty((this_bytes,), dtype=torch.uint8, device=device)
            blocks.append(block)
            allocated += this_bytes
        except RuntimeError as exc:
            last_err = exc
            break

    alloc_mib = allocated / 1024 / 1024
    return blocks, alloc_mib, last_err


def main():
    parser = argparse.ArgumentParser(description="Maintain a target reservation on selected devices.")
    parser.add_argument("--gpus", type=str, default="4,6,7", help="Comma-separated device ids, e.g. 4,6,7")
    parser.add_argument("--target-mib", type=int, default=20000, help="Target MiB per device")
    parser.add_argument("--chunk-mib", type=int, default=256, help="Allocation chunk size in MiB")
    parser.add_argument("--poll-sec", type=int, default=30, help="Status print interval seconds")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("[fatal] CUDA is not available", file=sys.stderr)
        return 2

    try:
        gpu_ids = parse_gpu_list(args.gpus)
    except Exception as exc:
        print(f"[fatal] invalid --gpus: {exc}", file=sys.stderr)
        return 2

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    holders = {}

    print(
        f"[{datetime.now().strftime('%F %T')}] start refresh slots {gpu_ids}, "
        f"target={args.target_mib}MiB each, chunk={args.chunk_mib}MiB",
        flush=True,
    )

    for gid in gpu_ids:
        blocks, got_mib, err = allocate_on_gpu(gid, args.target_mib, args.chunk_mib)
        holders[gid] = blocks

        if err is None:
            print(
                f"[{datetime.now().strftime('%F %T')}] slot{gid}: allocated {got_mib:.1f} MiB (target reached)",
                flush=True,
            )
        else:
            print(
                f"[{datetime.now().strftime('%F %T')}] slot{gid}: allocated {got_mib:.1f} MiB (target not reached, {type(err).__name__}: {err})",
                flush=True,
            )

    if not any(len(v) > 0 for v in holders.values()):
        print("[fatal] allocation failed on all requested GPUs", file=sys.stderr)
        return 1

    while RUNNING:
        parts = []
        for gid in gpu_ids:
            torch.cuda.set_device(gid)
            alloc = torch.cuda.memory_allocated(gid) / 1024 / 1024
            reserv = torch.cuda.memory_reserved(gid) / 1024 / 1024
            parts.append(f"slot{gid}: alloc={alloc:.1f}MiB reserved={reserv:.1f}MiB")
        print(f"[{datetime.now().strftime('%F %T')}] " + " | ".join(parts), flush=True)
        time.sleep(max(1, args.poll_sec))

    for gid in gpu_ids:
        holders[gid].clear()
        torch.cuda.set_device(gid)
        torch.cuda.empty_cache()
    print(f"[{datetime.now().strftime('%F %T')}] done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
