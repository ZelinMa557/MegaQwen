"""Benchmark Sage-style int8-QK / FP16-PV attention against MLX SDPA.

Run: PYTHONPATH=.deps:. python3 benchmarks/bench_sage_attention.py
"""

from __future__ import annotations

import math
import time

import mlx.core as mx

from megaqwen.kernels.sage_attention import sage_attention


def main() -> None:
    for length in (1024, 4096, 8192):
        b, h, d = 1, 32, 128
        q = mx.random.randint(-8, 8, (b, h, length, d)).astype(mx.int8)
        k = mx.random.randint(-8, 8, (b, h, length, d)).astype(mx.int8)
        v = mx.random.normal((b, h, length, d)).astype(mx.float16)
        sq = mx.ones((b, h, length), dtype=mx.float32) * 0.01
        skb = mx.ones((b, h, length // 64), dtype=mx.float32) * 0.01
        # Cast the scales to f16 too: f16 * f32 is promoted to f32 by MLX,
        # which silently turns the "f16 SDPA" baseline into an fp32 one.
        qf = q.astype(mx.float16) * sq.astype(mx.float16)[..., None]
        kf = k.astype(mx.float16) * mx.repeat(skb, 64, axis=-1).astype(mx.float16)[..., None]
        qbf, kbf, vbf = qf.astype(mx.bfloat16), kf.astype(mx.bfloat16), v.astype(mx.bfloat16)
        for causal in (False, True):
            warm = sage_attention(q, k, v, sq, skb, causal=causal)
            mx.eval(warm)
            mx.synchronize()
            t = time.perf_counter()
            for _ in range(3):
                out = sage_attention(q, k, v, sq, skb, causal=causal)
                mx.eval(out)
                mx.synchronize()
            sage_ms = (time.perf_counter() - t) / 3 * 1000

            sdpa_mask = "causal" if causal else None
            warm = mx.fast.scaled_dot_product_attention(
                qf, kf, v, scale=1.0 / math.sqrt(d), mask=sdpa_mask)
            mx.eval(warm)
            mx.synchronize()
            t = time.perf_counter()
            for _ in range(3):
                ref = mx.fast.scaled_dot_product_attention(
                    qf, kf, v, scale=1.0 / math.sqrt(d), mask=sdpa_mask)
                mx.eval(ref)
                mx.synchronize()
            sdpa_ms = (time.perf_counter() - t) / 3 * 1000
            warm = mx.fast.scaled_dot_product_attention(
                qbf, kbf, vbf, scale=1.0 / math.sqrt(d), mask=sdpa_mask)
            mx.eval(warm)
            mx.synchronize()
            t = time.perf_counter()
            for _ in range(3):
                ref = mx.fast.scaled_dot_product_attention(
                    qbf, kbf, vbf, scale=1.0 / math.sqrt(d), mask=sdpa_mask)
                mx.eval(ref)
                mx.synchronize()
            bf16_ms = (time.perf_counter() - t) / 3 * 1000
            print(f"L={length} causal={causal}: sage={sage_ms:.1f} ms "
                  f"sdpa_f16={sdpa_ms:.1f} ms ({sdpa_ms / sage_ms:.2f}x) "
                  f"sdpa_bf16={bf16_ms:.1f} ms ({bf16_ms / sage_ms:.2f}x)")


if __name__ == "__main__":
    main()
