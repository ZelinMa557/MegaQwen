"""Warm end-to-end benchmark: MegaQwen (W8A8) vs mflux 0.24.0 (8-bit).

Models are loaded once per process, then every scenario gets its own full
warmup generation (which also compiles all Metal kernels / mx.compile shapes
for that resolution), followed by `--runs` measured generations. Timing is
wall time around generate()/edit(), ended by mx.eval + mx.synchronize.

Usage:
  PYTHONPATH=.deps:. python3 benchmarks/bench_e2e_warm.py \
      --backend megaqwen --mode all --scenarios t2i1024 edit1x1024 \
      --warmup 1 --runs 2 --out /tmp/e2e_megaqwen.json

  PYTHONPATH=.deps:. python3 benchmarks/bench_e2e_warm.py \
      --backend mflux --mode t2i --scenarios t2i1024 t2i1536 \
      --warmup 1 --runs 2 --out /tmp/e2e_mflux_t2i.json
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

# mflux's scheduler wraps the denoise loop in tqdm; keep the benchmark log readable.
os.environ.setdefault("TQDM_DISABLE", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mlx.core as mx

MEGAQWEN_MODEL = Path(os.environ.get(
    "MEGAQWEN_MODEL_DIR", ROOT / "models" / "megaqwen-2.1-turbo-w8a8"))
MFLUX_MODEL = Path(os.environ.get(
    "MFLUX_MODEL_DIR",
    Path.home() / ".cache/modelscope/hub/models/Qwen/Qwen-Image-2___1-Turbo"))
ASSETS = Path(os.environ.get(
    "REF_ASSETS_DIR", ROOT / "models" / "Qwen-Image-2.1-Turbo" / "assets"))

PROMPT_T2I = "a red apple on a wooden table, studio lighting"
PROMPT_EDIT = "put the apple on a white plate, keep the background simple"

REF1 = [ASSETS / "turbo-figure-input-1.png"]
REF3 = [ASSETS / "turbo-figure-input-1.png",
        ASSETS / "turbo-boat-input.png",
        ASSETS / "turbo-composition-input-grid.png"]

# name -> (kind, pixel size, references, prompt)
SCENARIOS = {
    "smoke256":    ("t2i",  256, [], PROMPT_T2I),
    "smokeedit256": ("edit", 256, REF1, PROMPT_EDIT),
    "t2i1024":     ("t2i", 1024, [], PROMPT_T2I),
    "t2i1536":     ("t2i", 1536, [], PROMPT_T2I),
    "t2i2048":     ("t2i", 2048, [], PROMPT_T2I),
    "edit1x1024":  ("edit", 1024, REF1, PROMPT_EDIT),
    "edit3x1024":  ("edit", 1024, REF3, PROMPT_EDIT),
    "edit1x1536":  ("edit", 1536, REF1, PROMPT_EDIT),
    "edit1x2048":  ("edit", 2048, REF1, PROMPT_EDIT),
    "edit3x2048":  ("edit", 2048, REF3, PROMPT_EDIT),
}


def build_megaqwen():
    from megaqwen.pipeline import MegaQwenPipeline
    p = MegaQwenPipeline.from_pretrained(MEGAQWEN_MODEL, quant="w8a8")

    def run(name):
        kind, size, refs, prompt = SCENARIOS[name]
        if kind == "t2i":
            return p.generate(prompt, height=size, width=size, steps=8, seed=0)
        return p.edit(prompt, refs, height=size, width=size, steps=8,
                      seed=0, output_resolution=1024)

    return run


def build_mflux(mode: str):
    from mflux.models.common.config import ModelConfig
    cfg = ModelConfig.qwen_image_21_turbo()
    if mode == "t2i":
        from mflux.models.qwen21.variants.txt2img.qwen_image_21 import QwenImage21
        model = QwenImage21(quantize=8, model_path=str(MFLUX_MODEL), model_config=cfg)
    elif mode == "edit":
        from mflux.models.qwen21.variants.edit.qwen_image_21_edit import QwenImage21Edit
        model = QwenImage21Edit(quantize=8, model_path=str(MFLUX_MODEL), model_config=cfg)
    else:
        raise ValueError(mode)

    def run(name):
        kind, size, refs, prompt = SCENARIOS[name]
        if kind == "t2i":
            return model.generate_image(seed=0, prompt=prompt,
                                        num_inference_steps=8, height=size, width=size)
        return model.generate_image(seed=0, prompt=prompt,
                                    num_inference_steps=8, height=size, width=size,
                                    image_paths=[str(r) for r in refs],
                                    output_resolution=1024)

    return run


def timed(run, name):
    t0 = time.perf_counter()
    out = run(name)
    if hasattr(out, "image"):
        # mflux GeneratedImage already materializes a PIL image; just sync the stream.
        mx.synchronize()
    else:
        mx.eval(out)
        mx.synchronize()
    return time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["megaqwen", "mflux"], required=True)
    ap.add_argument("--mode", choices=["all", "t2i", "edit"], default="all")
    ap.add_argument("--scenarios", nargs="+", default=["t2i1024"])
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    for name in args.scenarios:
        if name not in SCENARIOS:
            raise SystemExit(f"unknown scenario {name}")
        if args.backend == "mflux" and args.mode != "all" and SCENARIOS[name][0] != args.mode:
            raise SystemExit(f"scenario {name} does not match --mode {args.mode}")

    t0 = time.perf_counter()
    run = build_megaqwen() if args.backend == "megaqwen" else build_mflux(args.mode)
    load_s = time.perf_counter() - t0
    print(f"[{args.backend}/{args.mode}] load {load_s:.2f}s, "
          f"peak {mx.get_peak_memory()/1e9:.2f} GB", flush=True)

    result = {"backend": args.backend, "mode": args.mode, "load_s": load_s,
              "warmup": args.warmup, "runs": args.runs, "scenarios": {}}
    for name in args.scenarios:
        kind, size, refs, _ = SCENARIOS[name]
        print(f"[{args.backend}] === {name} ({kind} {size}px, {len(refs)} refs) ===", flush=True)
        mx.reset_peak_memory()
        warm = []
        for i in range(args.warmup):
            dt = timed(run, name)
            warm.append(dt)
            print(f"  warmup {i+1}: {dt:.2f}s", flush=True)
        times = []
        for i in range(args.runs):
            dt = timed(run, name)
            times.append(dt)
            print(f"  run {i+1}: {dt:.2f}s", flush=True)
        entry = {
            "kind": kind, "size": size, "refs": len(refs),
            "warmup_s": warm, "times": times,
            "mean_s": statistics.mean(times),
            "median_s": statistics.median(times),
            "min_s": min(times),
            "peak_gb": mx.get_peak_memory() / 1e9,
        }
        result["scenarios"][name] = entry
        print(f"  => warm mean {entry['mean_s']:.2f}s  min {entry['min_s']:.2f}s  "
              f"median {entry['median_s']:.2f}s  peak {entry['peak_gb']:.2f} GB", flush=True)
        Path(args.out).write_text(json.dumps(result, indent=2))
    print(f"[{args.backend}] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
