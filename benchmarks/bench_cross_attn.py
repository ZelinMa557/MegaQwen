"""Benchmark int8 cross-attention against MLX FP16 SDPA.

Run: python3 benchmarks/bench_cross_attn.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from megaqwen.kernels.attention import int8_cross_attention


def bench(fn, it: int = 5) -> float:
    for _ in range(2):
        mx.eval(fn())
    mx.synchronize()
    t0 = time.perf_counter()
    for _ in range(it):
        mx.eval(fn())
    mx.synchronize()
    return (time.perf_counter() - t0) / it


def main() -> None:
    for H, L1, L2 in [(8, 256, 288), (16, 512, 544), (32, 1024, 1056), (32, 4096, 4160)]:
        q = mx.random.randint(-127, 128, (H, L1, 128)).astype(mx.int8)
        k = mx.random.randint(-127, 128, (H, L2, 128)).astype(mx.int8)
        v = mx.random.randint(-127, 128, (H, 128, L2)).astype(mx.int8)
        sq = mx.ones((L1, H), dtype=mx.float32) * 0.01
        sk = mx.ones((L2, H), dtype=mx.float32) * 0.01
        sv = mx.ones((H, 128), dtype=mx.float32) * 0.01
        mv = mx.zeros((H, 128), dtype=mx.float32)

        ti = bench(lambda: int8_cross_attention(q, k, v, sq, sk, sv, mv))
        qh = q.astype(mx.float16)
        kh = k.astype(mx.float16)
        vh = v.transpose(0, 2, 1).astype(mx.float16)
        tf = bench(lambda: mx.fast.scaled_dot_product_attention(
            qh[None], kh[None], vh[None], scale=1 / (128 ** 0.5)))
        fl = 4 * L1 * L2 * 128 * H
        print(f"H={H} L1={L1} L2={L2}: "
              f"int8 {ti*1e3:7.2f} ms {fl/ti/1e9:7.1f} GFLOP/s | "
              f"fp16 {tf*1e3:7.2f} ms {fl/tf/1e9:7.1f} GFLOP/s")


if __name__ == "__main__":
    main()
