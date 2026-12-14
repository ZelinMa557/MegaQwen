"""Aggregate benchmarks/results/e2e_*.json into a markdown comparison table.

Usage: python3 benchmarks/report_e2e_warm.py
"""

from __future__ import annotations

import json
from pathlib import Path

RESDIR = Path(__file__).resolve().parent / "results"
SC = ["t2i1024", "edit1x1024", "edit3x1024", "t2i2048",
      "edit1x2048", "edit3x2048"]
LABEL = {
    "t2i1024": "T2I 1024²",
    "edit1x1024": "Edit 1024² / 1 ref",
    "edit3x1024": "Edit 1024² / 3 refs",
    "t2i2048": "T2I 2048²",
    "edit1x2048": "Edit 2048² / 1 ref",
    "edit3x2048": "Edit 2048² / 3 refs",
}


def load(backend, sc):
    p = RESDIR / f"e2e_{backend}_{sc}.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())["scenarios"][sc]


def fmt(x):
    return f"{x:.2f} s" if x is not None else "—"


print("| 场景 | mflux warm | MegaQwen warm | 加速 | mflux warmup | MQ warmup | 峰值内存 mflux / MQ |")
print("|---|---:|---:|---:|---:|---:|---:|")
for sc in SC:
    a, b = load("mflux", sc), load("megaqwen", sc)
    if a is None or b is None:
        if a or b:
            x = a or b
            side = "mflux" if a else "MQ"
            print(f"| {LABEL[sc]} | {fmt(a['mean_s'] if a else None)} | "
                  f"{fmt(b['mean_s'] if b else None)} | — | "
                  f"{'/'.join(f'{t:.1f}' for t in x['warmup_s'])} | — | 仅 {side} 完成 |")
        continue
    speed = a["mean_s"] / b["mean_s"]
    print(f"| {LABEL[sc]} | {a['mean_s']:.2f} s | {b['mean_s']:.2f} s | **{speed:.2f}×** | "
          f"{'/'.join(f'{t:.1f}' for t in a['warmup_s'])} | "
          f"{'/'.join(f'{t:.1f}' for t in b['warmup_s'])} | "
          f"{a['peak_gb']:.1f} / {b['peak_gb']:.1f} GB |")

print("\n### 原始样本 (s)")
for sc in SC:
    for be in ("mflux", "megaqwen"):
        e = load(be, sc)
        if e:
            print(f"- {sc} {be}: warmup {[round(t, 2) for t in e['warmup_s']]}, "
                  f"runs {[round(t, 2) for t in e['times']]}, "
                  f"median {e['median_s']:.2f}, min {e['min_s']:.2f}, peak {e['peak_gb']:.1f} GB")
