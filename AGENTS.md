# AGENTS.md

给在本仓库工作的 AI coding agent 的入口说明。人类用户请先读 [README.md](README.md) 和 [docs/INSTALL.md](docs/INSTALL.md)。

## 这是什么

Qwen-Image-2.1-Turbo 在 **Apple Silicon / MLX / Metal** 上的 W8A8 int8 推理实现：DiT 全 Linear W8A8（Metal 4 `matmul2d` 走 int8 张量核，寄存器内 dequant）、int8-QK / fp16-PV 的 Sage 风格 attention、大量融合 Metal kernel + C++ primitive、原生 mlx-vlm Qwen3-VL text encoder 与 VAE，外加一个单 worker 常驻 HTTP 服务。不是 Qwen 官方项目，不是 PyTorch / Diffusers / CUDA 项目。

**许可边界**：代码 Apache-2.0；`Qwen/Qwen-Image-2.1-Turbo` 权重及其量化衍生权重受 Qwen Research License 约束（仅非商业研究/评估）。不要写 "open-source model"、不要暗示可商用；分发衍生权重需附协议全文与 `NOTICE.md` 的 attribution 原文。

## 环境与命令

| 目的 | 命令 |
|---|---|
| 环境自检 | `python3 tools/check_env.py`（`--json` 供解析，带 `fix` 字段；`--model-dir` 指定权重） |
| 安装 | `python3 -m venv .venv && . .venv/bin/activate && pip install -e ".[dev,text]"` |
| **构建 C++ / Metal 扩展（必做）** | `python3 setup.py build_ext --inplace`（需要 Xcode 命令行工具；缺了会 FAIL） |
| 权重（主路径） | `hf download ZelinMa557/Qwen-Imgae-2.1-Turbo-w8a8-mlx --local-dir models/megaqwen-2.1-turbo-w8a8` |
| 权重（备选：自行量化） | `python3 tools/quantize.py --src models/Qwen-Image-2.1-Turbo --dst models/megaqwen-2.1-turbo-w8a8` |
| 冒烟出图 | `megaqwen generate --model-dir models/megaqwen-2.1-turbo-w8a8 --prompt "a red apple" --size 256 --steps 8 --out /tmp/smoke.png` |
| 测试 | `python3 -m pytest tests/ -q`（本机 60 passed） |
| 常驻服务 | `megaqwen serve --model-dir models/megaqwen-2.1-turbo-w8a8 --port 8189` |
| warm 基准 | `bash benchmarks/run_e2e_warm_matrix.sh` → `python3 benchmarks/report_e2e_warm.py` |

平台硬性要求：macOS + arm64（带 int8 张量核，已在 M5 验证）、Python ≥ 3.11、`mlx>=0.32.4,<0.33`、macOS 26+ / Metal 4 / Xcode 26 才能走 MPP 路径、≥32 GB 统一内存。**没有 CPU / CUDA 回退**。完整步骤和排错表在 `docs/INSTALL.md`，遇到失败先跑自检并按 `fix` 字段处理，不要盲改代码。

> **安装时最容易漏的一步**：`csrc/` 的 C++ / Metal 扩展必须构建。它把 q/k norm + RoPE + int8 Q/K 量化 + KV cache 原地写融合成 `qk_block_store` primitive；不构建时 pipeline 静默回退到慢路径，功能正常但发布的性能数字不适用。`tools/check_env.py --json` 的 `cpp_extension` 未通过即为 FAIL。

## 目录地图

```
megaqwen/
  cli.py, pipeline.py         # CLI 入口 / T2I+edit pipeline
  dit/                        # DiT 模型、layers、attention、block、load、[L,H,D] KV cache
  kernels/                    # 自写 Metal kernel
    metal/*.metal             # 18 个 kernel 源（package-data，必须随包分发）
    fused.py, gemm_mpp.py, sage_attention.py, sage_bridge.py
  server/{http,queue}.py      # 自定义 REST API + 单 worker bounded 队列
  text_encoder/, vae/         # mlx-vlm 原生组件
  quant/                      # 离线转换
csrc/                         # 必建的 C++ / Metal 扩展（原地写 KV cache）
tools/quantize.py, check_env.py
benchmarks/                   # warm 端到端矩阵、DiT/Sage 微基准、results/*.json
tests/                        # pytest
assets/                       # README 样例图与性能对比图
docs/INSTALL.md               # 安装/使用/排错，agent 首选
docs/E2E_WARM_BENCHMARK.md    # 基准方法学、原始样本、局限
comfyui-megaqwen/             # 实验性轻量 HTTP-client ComfyUI 节点（非首发必备）
models/                       # 权重（不随仓库分发，不要删除）
```

## 改动时的硬约束（实测结论，别推翻）

1. **dtype 混合是有意设计**，不是 bug：源模型 BF16；DiT 转 W8A8 int8；顶层/norm 与自写 Metal kernel 硬编码 `half`（FP16）；text encoder W8A16 bf16；VAE fp16。Apple tensor cores 上 f16/bf16 吞吐相同，统一 BF16 无收益且要多付 cast。
2. **Sage attention 不要引入 threadgroup memory**（实测通常为负优化）。已落地的 `sage_attention_lhd.metal` 直接按生产 `[L,H,D]` stride 读写 cache、compact `sk`、无 adapter copy；`SGS=16` 在 non-causal 一律更优；`BQ=32`、两 Q tile per simdgroup、每 tile shuffle/exp/rescale 实测无稳定收益或有因果偏差，**不要接线**。
3. **不要接 `mpp_gemm_swiglu`**（实测负收益）。`swiglu_quant` 已直接吃融合的 `gu` 张量，消除了 `mx.split` / `contiguous`。
4. **C++ 扩展保留且必须构建**：`qk_block_store` 融合 q/k norm + RoPE + int8 量化 + cache 原地写；改纯 Python `metal_kernel` 需重做 stride 传播与 MPP tensor 约束，风险大于收益。
5. **cache 布局是 `[L,H,D]`**；改布局会牵动 C++ 扩展与 LHD Sage kernel，不要"顺手统一成 [B,H,L,D]"。
6. **计时必须 warmup 之后**，且 MLX 惰性求值要在计时前 `mx.eval(...)` + `mx.synchronize()`，交错 A/B，否则测到的是图构建。基准统一 2 次 warmup + 2 次计时。
7. 改 kernel / pipeline 后验证：`python3 -m pytest tests/ -q`，并对 full / prefill / decode、edit 多 segment 做**逐位一致性** A/B（参考实现见 `benchmarks/` 与 `tests/`）。

## 对外口径（写文档/宣传时用）

- 对比对象是 **mflux 0.24 q8**（weight-only 8bit），MegaQwen 是 W8A8 + int8 attention，**不是同精度路径**；1.35–1.99× 是单台 M5 32GB、warm、8 step、每组 2 次计时样本、未做质量/PSNR 对齐的口径。局限必须一起写，见 `docs/E2E_WARM_BENCHMARK.md`。
- `megaqwen serve` 是**自定义 REST API**，不是 ComfyUI 协议。`comfyui-megaqwen/` 只是实验性轻量 HTTP-client 节点（黑盒 T2I 生成器），**未做真实 ComfyUI 联调**，不要说 "ComfyUI-compatible" / "full integration"；该方向欢迎社区接手。
- 旧开发阶段的算子级性能表（fp32 基线口径）与内部规划/宣传文档已不随仓库分发，不要引用；对外数字一律以 `benchmarks/results/*.json` 与 `docs/E2E_WARM_BENCHMARK.md` 为准。

## 文档索引

`README.md`（对外首页）· `docs/INSTALL.md`（安装/使用/排错）· `docs/E2E_WARM_BENCHMARK.md`（基准口径）· `NOTICE.md` · `LICENSE`
