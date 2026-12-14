# NOTICE — MegaQwen

## Scope of licenses

**The code in this repository** (Python, Metal shaders, the optional C++/Metal
extension, benchmarks, tests and documentation) is licensed under the
**Apache License 2.0** — see `LICENSE`.

**The model weights are NOT part of this repository and are NOT licensed under
Apache-2.0.** Qwen-Image-2.1 / Qwen-Image-2.1-Turbo and any quantized or
otherwise derived weights remain subject to the **Qwen RESEARCH LICENSE
AGREEMENT** (Release Date: September 20, 2026), which grants rights for
**non-commercial research or evaluation purposes only**. Commercial use
requires a separate license from the Qwen team
(`model-business@notice.qwencloud.com`). This project is not affiliated with
or endorsed by the Qwen team; no trademark license is granted.

Users generate their own quantized checkpoint with `tools/quantize.py` from the
official weights, or download a separately published checkpoint. If you
redistribute such a (derived) checkpoint, the Qwen Research License §3 requires
that you ship a copy of the agreement, mark modified files prominently, and
include a `Notice` text file containing exactly:

> Qwen is licensed under the Qwen RESEARCH LICENSE AGREEMENT, Copyright (c) 2026 Hangzhou Tongyi Laboratory Technology Co., Ltd. All Rights Reserved.

## Third-party components

MegaQwen builds on the following projects; they are installed as dependencies
(imported, not vendored into this repository) and keep their own licenses:

| Component | Role | License |
|---|---|---|
| [MLX](https://github.com/ml-explore/mlx) (`mlx>=0.32.4,<0.33`) | Core array / Metal runtime; `mx.fast.metal_kernel`, `mlx.extension` build | MIT |
| [mlx-vlm](https://github.com/BLAKE3-3/MLX-VLM) (`mlx-vlm>=0.4`) | Qwen3-VL text/vision encoder, native VAE weights and loaders | MIT (verify against the installed version) |
| [mflux](https://github.com/filipstrand/mflux) (0.24.0, **benchmark only**) | Reference implementation for warm end-to-end A/B | MIT (verify against the installed version) |
| [transformers](https://github.com/huggingface/transformers) / [tokenizers](https://github.com/huggingface/tokenizers) | Prompt template, processor, tokenizer | Apache-2.0 |
| safetensors, NumPy, Pillow, huggingface_hub | I/O and utilities | see each package's metadata |

The int8 GEMM / attention / fusion kernels in `megaqwen/kernels/` and the
`csrc/` extension are original to this project. Architecture of the text
encoder modules in `megaqwen/text_encoder/qwen3vl.py` follows the public
`mlx_vlm.models.qwen3_vl.language` layout; those modules import upstream code
rather than copying it.

## Benchmark attribution

Performance numbers in `docs/E2E_WARM_BENCHMARK.md` compare against mflux
0.24.0 (`--quantize 8`, weight-only) on a single Apple M5 32GB. The comparison
is an engineering benchmark, not a claim about mflux in general; see that
document for methodology, raw samples and limitations.
