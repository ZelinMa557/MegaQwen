# Warm 端到端对比：MegaQwen vs mflux

> 2026-12-27 更新：[M5 Pro 三图编辑原始计时](../benchmarks/results/m5_pro_edit3x1024.json)包含两次独立的 MegaQwen 内部 A/B。一次固定 C++ 扩展比较 Sage 优化，另一次固定优化后的 Sage 比较缓存实现。两次都使用修正后的参考图排列，不能跨组计算加速比。

> 历史基准：以下数据来自使用 C++ 扩展的初版，早于参考图 latent 排列修复和运行时 Metal 缓存更新。它们只记录当时的延迟，不能用于判断编辑质量或当前版本的性能。

> 2026-12-09 起测、2026-12-11 23:50 全部跑完。M5 32GB / MLX 0.32.4 / mflux 0.24.0。
> 12 个结果文件（6 组两端对比）全在 `benchmarks/results/`，无报错、无 OOM。

## 1. 口径

- 模型常驻，每个场景一个独立进程，串行执行避免 GPU 争用。
- 每场景 **2 次完整 warmup 生成**（8 step，同为最终分辨率/参考图，触发 Metal kernel 编译、`mx.compile` 形状缓存、文本/视觉编码器与 VAE 首次分配），之后 **2 次计时生成**，取均值，同时记录 median / min 和全部原始样本。实测 1 次 warmup 不够（256² 第一次计时 4.26 s、第二次 1.96 s；2 次 warmup 后稳定在 1.95–1.97 s）。
- 计时边界：调用 `generate()` / `generate_image()`（或 `edit()`）到 `mx.eval` + `mx.synchronize`；不含模型加载、不含 PNG 保存。
- T2I 同一 prompt（`a red apple on a wooden table, studio lighting`）、8 step、seed 0；edit 用 `put the apple on a white plate, keep the background simple`，参考图取自 `models/Qwen-Image-2.1-Turbo/assets/`，`output_resolution=1024`（参考图面积预算固定，只变输出分辨率），输出显式指定为方形 `size×size`。
- mflux：`QwenImage21` / `QwenImage21Edit`，`quantize=8`（weight-only 8bit），`ModelConfig.qwen_image_21_turbo()`，本地官方权重；MegaQwen：`MegaQwenPipeline.from_pretrained(..., quant="w8a8")`。两者不是逐 bit 相同的数值路径，属端到端工程对比。
- 已知口径差：mflux T2I 缓存 prompt embedding（`prompt_cache`），warm 下不再付 text encode，MegaQwen 每次重算；edit 两端每次都跑视觉文本编码 + 参考图 VAE encode。mflux `generate_image` 内含 PIL 图像转换，MegaQwen 只返回 `mx.array`。两端默认都启用 KV cache。
- 按用户要求**跳过 1536²**（含 `t2i1536` / `edit1x1536`），改为 2048² 的 T2I、1 张参考图、3 张参考图三组。

复现：

```bash
bash benchmarks/run_e2e_warm_matrix.sh          # 已有结果 JSON 的场景自动跳过
python3 benchmarks/report_e2e_warm.py           # 汇总 benchmarks/results/e2e_*.json
```

## 2. 完整结果（warm，2 次计时生成均值，单位 s）

| 场景 | mflux | MegaQwen | 加速 | 省时 | 峰值内存 mflux / MQ |
|---|---:|---:|---:|---:|---:|
| T2I 1024² | 49.45 | 34.80 | **1.42×** | 14.65 | 36.5 / 32.1 GB |
| Edit 1024² / 1 ref | 90.87 | 45.62 | **1.99×** | 45.25 | 31.7 / 33.0 GB |
| Edit 1024² / 3 refs | 129.57 | 75.14 | **1.72×** | 54.43 | 31.8 / 33.0 GB |
| T2I 2048² | 277.99 | 205.96 | **1.35×** | 72.03 | 44.0 / 45.1 GB |
| Edit 2048² / 1 ref | 381.24 | 269.06 | **1.42×** | 112.18 | 44.7 / 46.0 GB |
| Edit 2048² / 3 refs | 482.96 | 293.68 | **1.64×** | **189.28** | 45.3 / 46.0 GB |

加速区间 **1.35–1.99×**，六组全部为正收益。峰值内存为 MLX 累计分配口径，非同时占用；两端在相同分辨率下接近（1024² 约 32–36 GB，2048² 约 44–46 GB），内存不是差距来源。

### 原始样本（s）

| 场景 | 后端 | warmup 1 / 2 | 计时 1 / 2 |
|---|---|---|---|
| T2I 1024² | mflux | 56.81 / 50.32 | 49.46 / 49.45 |
| T2I 1024² | MegaQwen | 32.50 / 35.43 | 33.78 / 35.82 |
| Edit 1024² / 1 ref | mflux | 83.63 / 113.42 | 89.85 / 91.89 |
| Edit 1024² / 1 ref | MegaQwen | 50.57 / 46.84 | 46.96 / 44.28 |
| Edit 1024² / 3 refs | mflux | 118.48 / 132.23 | 130.57 / 128.58 |
| Edit 1024² / 3 refs | MegaQwen | 75.12 / 79.05 | 77.21 / 73.07 |
| T2I 2048² | mflux | 276.50 / 281.15 | 277.39 / 278.58 |
| T2I 2048² | MegaQwen | 179.32 / 205.64 | 200.30 / 211.62 |
| Edit 2048² / 1 ref | mflux | 356.96 / 384.52 | 380.18 / 382.29 |
| Edit 2048² / 1 ref | MegaQwen | 227.59 / 282.80 | 257.48 / 280.65 |
| Edit 2048² / 3 refs | mflux | 454.25 / 481.92 | 480.78 / 485.14 |
| Edit 2048² / 3 refs | MegaQwen | 271.06 / 293.97 | 294.41 / 292.96 |

## 3. 结论

**1) 编辑 / 多图参考的收益确实最大，但不是随分辨率单调上升。**
峰值在 Edit 1024²/1ref 的 **1.99×**；2048²/1ref 回落到 1.42×，2048² T2I 最低 1.35×。分辨率拉高后 VAE decode、参考图编码、线性层占比上升，稀释了 attention 侧收益。开发阶段记录的 2048² 14.4% 是「Sage vs FP16 attention」**算子级**口径，与这里整条 pipeline 对 mflux 的口径不同，不可混用。

**2) 长 prefix 的边际成本 MegaQwen 明显更低，这是多图参考的核心优势。**
从 1 张参考图加到 3 张：

| 分辨率 | mflux 增量 | MegaQwen 增量 |
|---|---:|---:|
| 1024² | 90.87 → 129.57（**+43%**） | 45.62 → 75.14（+65%） |
| 2048² | 381.24 → 482.96（**+27%**） | 269.06 → 293.68（**+9%**） |

2048² 上 MegaQwen 多两张参考图只多 9% 时间，mflux 多 27%；因此 2048²/3refs 的加速比从单图的 1.42× 回升到 **1.64×**，绝对省时 189 s（全表最大）。与 int8 K cache + strided LHD Sage 对长 prefix 更友好一致。1024² 时 MegaQwen 增量百分比反而更高，是固定参考图编码开销在更短基线里占比更大所致，绝对增量（29.5 s vs 38.7 s）仍是 MegaQwen 更低。

**3) 与开发阶段旧口径对照。** 早期记录里的 1024² T2I warm 39.1–39.8 s、edit 55–59 s；本次为 34.80 s / 45.62 s（约快 11% / 18%），mflux 49.45 s 与旧记 ~52 s 基本吻合，说明本轮 warmup 口径无系统性偏差，MegaQwen 侧的改善与后续融合 + Sage LHD 落地方向一致（注意参考图与输出尺寸口径不完全相同，仅作量级参考）。

**4) 常驻服务视角。** 峰值内存两端接近，但 warm 生成时间差在 14–189 s 区间，多图 / 高分辨率编辑是收益最集中的场景；1024² T2I 这类 attention 占比约 22% 的场景，1.42× 已接近当前架构的天花板，再往上要靠 int8/FP8 PV 等结构性优化。

## 4. 局限

- 每场景只有 2 次计时样本，受热状态影响约 ±5%；原始样本已全部列出。
- 未做生成质量 / PSNR 对齐，两端不是同精度数值路径；mflux `--quantize 8` 为 weight-only，MegaQwen 为 W8A8 + int8 attention。
- mflux T2I 的 prompt embedding 缓存偏向 mflux，PIL 转换偏向 MegaQwen，两个偏差都在数百毫秒到几秒量级，不改变结论。
- 1536² 与 1536² edit 按要求未测。
- 测试期间 Mac 曾自动休眠，wall time 远大于有效 GPU 时间（例如 `mflux/t2i2048` 跨 5h27m，实际 4 次生成约 18.5 分钟）。挂 `caffeinate -i -w <matrix-pid>` 后连续跑完最后 4 个场景。计时用进程内 `perf_counter`，若休眠恰好发生在生成过程中会被计入；从原始样本看两次计时与两次 warmup 量级一致、离散度很小，说明计时生成期间没有被休眠打断，结果可用。
