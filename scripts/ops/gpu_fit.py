"""Size a vLLM server to the GPU memory that is free now, leaving headroom for other users of a shared GPU.

Prints "UTIL OFFLOAD_GB" for --gpu-memory-utilization and --cpu-offload-gb, or exits 3 when even the largest
allowed offload would not fit (the caller waits and retries). Offloaded weights stay bf16/FP8 in pinned CPU
memory and are streamed to the GPU each step: outputs are the same, only throughput drops.

    read UTIL OFF < <(python scripts/ops/gpu_fit.py --weights 15.3 --overhead 2.0 --min-kv 4)
"""
from __future__ import annotations

import argparse
import math
import subprocess
import sys


def gpu_mib() -> tuple[float, float]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits"], text=True)
    free, total = (float(x) for x in out.splitlines()[0].split(","))
    return free, total


def fit(free_gib: float, total_gib: float, weights: float, overhead: float, min_kv: float, headroom: float,
        max_offload: float) -> tuple[float, int] | None:
    budget = free_gib - headroom
    offload = max(0, math.ceil(weights + overhead + min_kv - budget))
    if offload > max_offload or budget <= overhead + min_kv:
        return None
    return round(budget / total_gib, 3), offload


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", type=float, required=True, help="model weights on the GPU, GiB")
    ap.add_argument("--overhead", type=float, default=2.0, help="activations, CUDA graphs and non-torch memory, GiB")
    ap.add_argument("--min-kv", type=float, default=4.0, help="smallest useful KV cache, GiB")
    ap.add_argument("--headroom", type=float, default=3.5, help="GiB left free for other users' jobs")
    ap.add_argument("--max-offload", type=float, default=24.0, help="largest CPU offload allowed, GiB")
    a = ap.parse_args()
    free, total = gpu_mib()
    r = fit(free / 1024, total / 1024, a.weights, a.overhead, a.min_kv, a.headroom, a.max_offload)
    if r is None:
        print(f"does not fit: {free / 1024:.1f} GiB free", file=sys.stderr)
        sys.exit(3)
    print(*r)


if __name__ == "__main__":
    main()
