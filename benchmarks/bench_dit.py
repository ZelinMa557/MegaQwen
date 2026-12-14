"""DiT-only benchmark: excludes text encode and VAE decode.

Run: python3 benchmarks/bench_dit.py --model-dir models/megaqwen-2.1-turbo-w8a8
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from megaqwen.dit.load import load_dit
from megaqwen.sampler import turbo_schedule


def bench_size(model, text: mx.array, size: int, steps: int) -> tuple[float, float]:
    h = w = size // 16
    latents = mx.random.normal((h * w, 64), key=mx.random.key(0))
    sigmas = turbo_schedule().sigmas[: steps + 1]
    times = []
    for i in range(steps):
        t0 = time.perf_counter()
        v = model(latents, text, float(sigmas[i]), h, w)
        latents = latents + (float(sigmas[i + 1]) - float(sigmas[i])) * v
        mx.eval(latents)
        times.append(time.perf_counter() - t0)
    return sum(times), sum(times[1:]) / max(1, len(times) - 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="models/megaqwen-2.1-turbo-w8a8")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--sizes", type=int, nargs="+", default=[256, 512, 1024])
    args = parser.parse_args()

    t0 = time.perf_counter()
    model = load_dit(args.model_dir, quant="int8")
    print(f"load: {time.perf_counter() - t0:.2f}s, peak {mx.get_peak_memory()/1e9:.2f} GB")

    try:
        text = mx.load("text_mflux.npy").astype(mx.float16)  # 18 tokens for the test prompt
    except Exception:
        text = mx.random.normal((18, 4096)).astype(mx.float16)
    print(f"text tokens: {text.shape[0]}")
    for size in args.sizes:
        total, steady = bench_size(model, text, size, args.steps)
        print(f"{size}²: DiT total {total:.2f}s, steady {steady*1000:.0f} ms/step "
              f"({args.steps} steps)")
    print(f"peak {mx.get_peak_memory()/1e9:.2f} GB")


if __name__ == "__main__":
    main()
