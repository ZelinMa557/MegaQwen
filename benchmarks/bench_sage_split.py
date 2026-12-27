"""A/B Sage decode (split KV) and prefill (one visibility mask).

Run: python -m benchmarks.bench_sage_split --targets 4096 8192 16384
Only the attention consumer is timed. Inputs and the per-request mask are
ready before timing. By default decode uses two separate allocations. Pass
--views to include slicing a single contiguous allocation at dispatch.
"""

import argparse
from statistics import mean
import time

import mlx.core as mx

from megaqwen.kernels.sage_attention import (
    BKV, sage_attention_q8_lhd as attend, sage_segmented, segment_ends,
)


def layout(target, refs, ref_tokens):
    segments = []
    start = 0
    for i in range(refs + 1):
        end = start + (18 if i == refs else 5)
        segments.append((start, end, -1))
        start = end + (target if i == refs else ref_tokens)
        segments.append((end, start, i))
    return segments


def compare(name, baseline, candidate):
    for _ in range(2):
        a = baseline()
        mx.eval(a)
        mx.synchronize()
        b = candidate()
        mx.eval(b)
        mx.synchronize()
    if not mx.array_equal(a, b).item():
        raise AssertionError(f"{name}: {mx.sum(a != b).item()} differing elements")
    del a, b

    total, host = [[], []], [[], []]
    for order in ((0, 1), (1, 0)):
        for i in order:
            fn = (baseline, candidate)[i]
            mx.synchronize()
            t = time.perf_counter_ns()
            out = fn()
            mx.eval(out)
            mx.synchronize()
            total[i].append((time.perf_counter_ns() - t) / 1e6)
            del out
            # Isolate Python/MLX graph construction, not Metal encoding or GPU time.
            t = time.perf_counter_ns()
            for _ in range(32):
                fn()
            host[i].append((time.perf_counter_ns() - t) / 32e3)
    old, new = map(mean, total)
    print(f"{name:<30} exact | wall ms {old:.3f} -> {new:.3f} "
          f"({(new / old - 1) * 100:+.1f}%) | host us {mean(host[0]):.1f} -> "
          f"{mean(host[1]):.1f} | samples {total}", flush=True)


def bench(target, refs, ref_tokens, heads, mode, views=False):
    segments = layout(target, refs, ref_tokens)
    prefix, length, _ = segments[-1]
    split = prefix // BKV * BKV
    padded = (length + BKV - 1) // BKV * BKV
    mx.random.seed(length)

    def kv(n):
        return (mx.random.randint(-127, 128, (n, heads, 128)).astype(mx.int8),
                mx.random.uniform(0.005, 0.02, (n // BKV, heads)),
                mx.random.normal((n, heads, 128)).astype(mx.float16))

    tail = kv(padded - split)
    fixed = kv(split) if split else None
    full = tuple(mx.concatenate(pair) for pair in zip(fixed, tail)) if fixed else tail
    q = mx.random.randint(-127, 128, (length, heads, 128)).astype(mx.int8)
    sq = mx.random.uniform(0.005, 0.02, (length, heads))
    ends = segment_ends(segments)
    tq, ts = q[prefix:], sq[prefix:]
    mx.eval(q, sq, tq, ts, ends, full, tail, fixed or ())
    mx.synchronize()
    label = f"N={target} refs={refs} P={prefix}"
    if mode != "prefill" and split:
        def candidate():
            if views:
                k, sk, v = full
                blocks = split // BKV
                return attend(tq, ts, k[split:], sk[blocks:], v[split:], k_len=length,
                              prefix=(k[:split], sk[:blocks], v[:split]))
            return attend(tq, ts, *tail, k_len=length, prefix=fixed)

        compare(f"decode {label}", lambda: attend(tq, ts, *full, k_len=length), candidate)
    elif mode != "prefill":
        print(f"decode {label}: no split; continuous path", flush=True)
    if mode != "decode":
        compare(f"prefill {label}", lambda: sage_segmented(q, sq, *full, segments),
                lambda: attend(q, sq, *full, k_len=length, row_ends=ends))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", nargs="+", type=int, default=[4096])
    parser.add_argument("--refs", nargs="+", type=int, default=[0, 1, 3])
    parser.add_argument("--ref-tokens", type=int, default=4096)
    parser.add_argument("--heads", type=int, default=32)
    parser.add_argument("--views", action="store_true")
    parser.add_argument("--mode", choices=["decode", "prefill", "both"], default="both")
    args = parser.parse_args()
    print(mx.device_info()["device_name"], mx.__version__, vars(args), flush=True)
    for n in args.targets:
        for count in args.refs:
            bench(n, count, args.ref_tokens, args.heads, args.mode, args.views)
