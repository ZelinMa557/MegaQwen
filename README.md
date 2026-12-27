# MegaQwen

**W8A8 int8 inference for Qwen-Image-2.1-Turbo on Apple Silicon**, built on MLX and Metal.

MegaQwen uses Apple Silicon's int8 tensor cores for computation and fuses operations to avoid materializing intermediate tensors in the DiT.

> **Not an official Qwen project.** The code is Apache-2.0; Qwen-Image-2.1 / Turbo weights and any quantized derivatives remain under the **Qwen Research License** (non-commercial research and evaluation only). No weights are distributed in this repository.

## Update · December 27, 2026

- **macOS 27:** Fixed Metal compilation for int8 GEMM, cross-attention and Sage attention. The macOS 26 code path keeps the original MPP operand types.
- **Image editing:** Fixed how `edit()` packs reference images. Each token now contains all 64 channels at one spatial position. This fixes a layout error that could cause the model to ignore the reference or produce noise with multiple images.
- **Faster multi-image editing:** On a Mac with an Apple M5 Pro (48 GB), the Sage attention optimizations cut warm end-to-end latency by **21.1% (49.40 s → 38.96 s)** with identical output. The three inputs were 1024×1024, 3200×1120 (resized to 1728×608), and 1024×1024. Output: 1024×1024, 8 steps. Both versions used the same C++ extension, with 2 warmups and 2 timed runs each. [Raw timings](benchmarks/results/m5_pro_edit3x1024.json)
- **Simpler installation:** MLX now compiles the fused Q/K and KV-cache kernel at runtime. No separate C++ build or offline Metal compiler is required. The extension-free version averaged **37.75 s** in a separate run of the same edit.

Thanks to [@bharvey42](https://github.com/bharvey42) for reporting both issues in [#1](https://github.com/ZelinMa557/MegaQwen/issues/1) and sharing the `remove_addrspace_t` fix for macOS 27.

---

## Design principles

### 1. int8 is a compute format, not a compression format

Weight-only quantization saves memory but still computes in fp16. MegaQwen instead runs the DiT linear layers as **W8A8**: per-channel symmetric int8 weights × per-row int8 activations, accumulated in int32 on the int8 tensor cores (Neural Accelerators) that the latest M-series chips expose through Metal 4. `megaqwen/kernels/gemm_mpp.py` uses `matmul2d` with `cooperative_tensor` views so dequantization happens **in registers inside the GEMM epilogue** — writing int32 accumulators out would cost 2× the bandwidth. Tile/SIMDgroup configs are selected per shape.

The rest of the model is deliberately mixed: MLX-native W8A16 (bf16) text encoder, fp16 VAE, fp16 residual stream and custom kernels. fp16 and bf16 have identical tensor-core throughput on Apple GPUs; unifying everything to bf16 would only add casts and require rewriting every kernel.

### 2. Fuse the whole hot path

MLX compiles the shaders in `megaqwen/kernels/metal/` on first use. One DiT block looks like this:

| Stage | Fused into |
|---|---|
| LayerNorm + modulation + activation quant | `ln_mod_quant` — modulation is a selector, no `[M,D]` tensors are materialized |
| q/k norm + RoPE + int8 Q/K + KV-cache update | `qk_block_store` returns quantized Q/K, scales and fp16 V as explicit MLX outputs |
| GEMM + dequant + residual / gate | `w8a8_gemm_*` / `mpp_gemm_*` epilogues |
| SwiGLU + output quant | `swiglu_quant`, directly on the fused `gu` tensor (no `split` / `contiguous`) |
| Attention | Sage kernel reads the production `[L,H,D]` cache layout directly — no adapter transpose or copy |

Each layer keeps contiguous `[L,H,D]` K and V tensors. During decode, complete prefix blocks retain their values. If a 64-token K block spans the prefix and target, the kernel recomputes its shared scale. Explicit outputs let MLX order cache updates before attention reads.

### 3. Attack attention where it actually dominates

Sage-style attention uses int8 Q (per token) and K (per 64-token block), fp16 V, **int8 QK + fp16 PV**, and online softmax without threadgroup memory. For large multi-reference prompts, prefill uses one exclusive KV end index per query. Each query tile stops after its last visible KV block, without scanning a dense mask.

---

## Benchmarks

These are **historical results** from the original extension-based release, before the reference-image fix. They measure latency, not edit fidelity, and have not been rerun on the current implementation.

![Original warm end-to-end latency: MegaQwen vs mflux](assets/benchmark_warm.png)

Warm steady-state, Apple M5 / 32 GB / macOS 26 / MLX 0.32.4, Turbo 8 steps, seed 0; **2 full warmups + 2 timed runs** per scenario, timed from `generate()`/`edit()` to `mx.eval` + `mx.synchronize` (no model load, no PNG save). Comparison: mflux 0.24.0 with `quantize=8` (weight-only), same machine and prompts.

| Scenario | mflux | MegaQwen | Speed-up |
|---|---:|---:|---:|
| T2I 1024² | 49.45 s | **34.80 s** | 1.42× |
| Edit 1024² / 1 ref | 90.87 s | **45.62 s** | 1.99× |
| Edit 1024² / 3 refs | 129.57 s | **75.14 s** | 1.72× |
| T2I 2048² | 277.99 s | **205.96 s** | 1.35× |
| Edit 2048² / 1 ref | 381.24 s | **269.06 s** | 1.42× |
| Edit 2048² / 3 refs | 482.96 s | **293.68 s** | 1.64× |

**Caveats:** one machine, 2 timed samples per scenario (±~5%), no end-to-end PSNR / quality alignment, the two sides are **not** the same numerical path (W8A8 + int8 attention vs weight-only q8), mflux caches prompt embeddings for T2I, and peak memory is similar on both sides (1024² ≈ 32–36 GB, 2048² ≈ 45 GB MLX cumulative allocation). First-run Metal kernel compilation is much slower than these numbers. Methodology, limitations and all raw samples: [docs/E2E_WARM_BENCHMARK.md](docs/E2E_WARM_BENCHMARK.md) and `benchmarks/results/*.json`.

```bash
bash benchmarks/run_e2e_warm_matrix.sh     # skips scenarios that already have results
python3 benchmarks/report_e2e_warm.py      # regenerate the table from the JSONs
```

---

## Sample outputs

All images on this page were generated by MegaQwen with the W8A8 checkpoint.

**Complex prompts.** Both prompts are taken verbatim from the examples in the [official Qwen-Image-2.1-Turbo model card](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo): a 7,791-character description of a hand-drawn chemistry study poster, and a 1,418-character yacht-editing description (using the official `turbo-boat-input.png` sketch as the reference image). 8 steps, seeds 42 / 20261009 — long-prompt text rendering and image editing through the int8 path.

<table>
  <tr>
    <td align="center" valign="top" width="310">
      <img src="assets/demo_poster.jpg" width="290" alt="Chemistry study poster"><br>
      <b>Text-to-image · 1024 × 1536</b><br>7,791-char poster prompt
    </td>
    <td align="center" valign="top">
      <img src="assets/demo_yacht_edit.jpg" width="550" alt="Photorealistic motor yacht"><br>
      <b>Image edit · 1728 × 608</b><br>1,418-char yacht prompt + sketch reference
    </td>
  </tr>
</table>

To reproduce, pass the model card's `prompt` / `edit_prompt` strings to `pipe.generate(..., height=1536, width=1024, seed=42)` and `pipe.edit(..., [sketch], output_resolution=1024, seed=20261009)`.

**More samples** (short prompts, 8 steps, seed 0):

<table>
  <tr>
    <td align="center"><img src="assets/native_1024.png" width="170" alt="T2I 1024"><br><b>Text-to-image · 1024²</b><br><i>"a red apple on a wooden table"</i></td>
    <td align="center"><img src="assets/final_native_256.png" width="170" alt="T2I 256"><br><b>Text-to-image · 256²</b></td>
    <td align="center"><img src="assets/final_native_edit.png" width="170" alt="Edit"><br><b>Image edit</b><br><i>"put the apple on a white plate"</i></td>
    <td align="center"><img src="assets/final_native_multi.png" width="170" alt="Multi-reference edit"><br><b>Multi-reference edit</b></td>
  </tr>
</table>

---

## Requirements

| | |
|---|---|
| Hardware | Apple Silicon with int8 tensor cores / Neural Accelerators; **validated on M5** |
| System | macOS 26+ with Metal 4 `matmul2d` support |
| Python / MLX | Python ≥ 3.11, `mlx>=0.32.4,<0.33` |
| Memory | ≥ 32 GB unified memory for 1024²; 64 GB recommended for 2048² / multi-reference |
| Disk | ~16 GB for the quantized weights (~40 GB if you quantize the official BF16 snapshot yourself) |

No CUDA / x86 / CPU fallback.

---

## Install

Run from the repository root:

```bash
# 1. Python environment
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev,text]"

# 2. Download the pre-quantized W8A8 weights (~16 GB)
hf download ZelinMa557/Qwen-Imgae-2.1-Turbo-w8a8-mlx \
  --local-dir models/megaqwen-2.1-turbo-w8a8

# 3. Verify
python3 tools/check_env.py
python3 -m pytest tests/ -q

# 4. Generate
megaqwen generate --model-dir models/megaqwen-2.1-turbo-w8a8 \
  --prompt "a red apple on a wooden table" --size 1024 --steps 8 --out out.png
```

> For troubleshooting, see [docs/INSTALL.md](docs/INSTALL.md). `python3 tools/check_env.py --json` reports a `fix` for each failed check.

Instead of step 2, you can quantize the official checkpoint yourself (requires accepting the Qwen Research License, ~20–33 GB source snapshot):

```bash
hf download Qwen/Qwen-Image-2.1-Turbo --local-dir models/Qwen-Image-2.1-Turbo
python3 tools/quantize.py --src models/Qwen-Image-2.1-Turbo \
  --dst models/megaqwen-2.1-turbo-w8a8
```

`--model-dir` must always point to the **converted** directory (`dit.safetensors` + `quant.json` + `text_encoder/` + `vae/`), never to the original BF16 snapshot.

---

## Usage

**CLI**

```bash
megaqwen generate --model-dir models/megaqwen-2.1-turbo-w8a8 \
  --prompt "a red apple" --size 1024 --steps 8 --seed 0 --out out.png
megaqwen serve --model-dir models/megaqwen-2.1-turbo-w8a8 --port 8189
```

**Python API** — image editing and multi-reference generation live here:

```python
from PIL import Image
from megaqwen.pipeline import MegaQwenPipeline
from megaqwen.image import save_png

pipe = MegaQwenPipeline.from_pretrained(
    "models/megaqwen-2.1-turbo-w8a8", quant="w8a8")
save_png(pipe.generate("a red apple on a wooden table",
                       height=1024, width=1024, steps=8), "out.png")

img = pipe.edit("make the apple green", [Image.open("ref.png")],
                steps=8, seed=0, output_resolution=1024)
save_png(img, "edit.png")
```

`megaqwen serve` exposes a **custom REST API** (`/v1/generate`, `/v1/jobs/<id>`), not the ComfyUI protocol: a single worker with a bounded FIFO queue and cancellation. `comfyui-megaqwen/` is an experimental HTTP-client node for that API, left for the community to finish — **not** a full ComfyUI integration.

Full CLI/API/HTTP reference, troubleshooting table and failure handling: [docs/INSTALL.md](docs/INSTALL.md).

---

## Documentation

| | |
|---|---|
| [docs/INSTALL.md](docs/INSTALL.md) | Complete install, usage, self-check and troubleshooting (detailed, Chinese; agent-friendly) |
| [docs/E2E_WARM_BENCHMARK.md](docs/E2E_WARM_BENCHMARK.md) | Benchmark methodology, limitations, raw-sample provenance |
| [AGENTS.md](AGENTS.md) | Constraints and command cheat-sheet for coding agents |
| `benchmarks/` | Reproducible A/B matrix, micro-benchmarks, `results/*.json` |
| `tests/` | pytest suite |

Key code: `megaqwen/kernels/` (Metal kernels, MPP GEMM, Sage attention), `megaqwen/dit/` (blocks, `[L,H,D]` KV cache, segment attention), `megaqwen/quant/` (offline W8A8 conversion), `tools/quantize.py`, `tools/check_env.py`.

---

## License & scope

Code, Metal shaders, benchmarks and docs: **Apache-2.0** ([LICENSE](LICENSE)). The model weights and their quantized derivatives are **not** part of this repository and are **not** Apache-2.0 — they are governed by the **Qwen RESEARCH LICENSE AGREEMENT** (non-commercial research/evaluation only; commercial use requires a separate agreement with Qwen). See [NOTICE.md](NOTICE.md) for attribution and redistribution requirements. No trademark rights are granted. Built with Qwen; not affiliated with or endorsed by the Qwen team.
