# 安装与使用（可照着执行的完整步骤）

面向两类读者：人，以及**被要求"帮我把这个项目装好跑起来"的 AI agent**。所有命令都可以在仓库根目录直接复制执行；每一步都有明确的验证点和失败处理。英文精简版见 [README.md](../README.md)，给 coding agent 的项目约束见 [AGENTS.md](../AGENTS.md)。

> `tools/check_env.py` 是环境自检，`--json` 输出带 `fix` 字段。遇到任何失败，先跑 `python3 tools/check_env.py --json`，按 `fix` 字段处理，不要盲改代码。

## 0. 最短路径（TL;DR）

```bash
# 1) Python 环境
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev,text]"

# 2) 构建 C++ / Metal 扩展（必做，不是可选加速项）
xcode-select --install                 # 仅当缺少 Xcode 命令行工具时
python3 setup.py build_ext --inplace

# 3) 下载已量化的 W8A8 权重（约 16 GB）
hf download ZelinMa557/Qwen-Imgae-2.1-Turbo-w8a8-mlx \
  --local-dir models/megaqwen-2.1-turbo-w8a8

# 4) 自检 + 冒烟
python3 tools/check_env.py
python3 -m pytest tests/ -q
megaqwen generate --model-dir models/megaqwen-2.1-turbo-w8a8 \
  --prompt "a red apple on a wooden table" --size 256 --steps 8 --out /tmp/smoke.png
```

如果第 4 步出图，安装就完成了。下面各节是每一步的细节、备选路径和排错。

> **给 agent 的硬要求**：第 2 步的 C++ / Metal 扩展**必须构建**。`csrc/qk_block_store.metal` 把 q/k norm + RoPE + int8 Q/K 量化 + KV cache 原地写融合成一个 MLX primitive；不构建时 pipeline 会**静默回退**到较慢的安全路径，功能不变但 README 的性能数字不再适用。自检里的 `cpp_extension` 未通过就是 FAIL，不是 WARN。

## 1. 平台与资源要求（硬性）

| 项目 | 要求 | 不满足会怎样 |
|---|---|---|
| 系统 / 芯片 | macOS + Apple Silicon（arm64），带 int8 张量核 / Neural Accelerators（已在 M5 验证） | 无 CUDA / 无 x86 / 无 CPU 回退，直接跑不起来 |
| Python | ≥ 3.11（开发验证用 3.13） | pyproject 会拒绝安装 |
| MLX | `>=0.32.4,<0.33` | 自写 Metal kernel 依赖该版本的 stride / `metal_kernel` 行为 |
| macOS / Metal | MPP matmul2d 路径需 **Metal 4 / macOS 26+ / Xcode 26 Metal Toolchain** | 退回非 MPP 路径，明显变慢；不阻止出图 |
| 工具链 | Xcode 命令行工具（`xcode-select --install`），用于构建 C++ 扩展 | 无法构建扩展，无法使用快速路径 |
| 统一内存 | 建议 ≥ 32 GB；2048² / 多参考图建议 64 GB | 1024² 峰值 MLX 累计分配约 33 GB，2048² 约 46 GB |
| 磁盘 | 已量化权重约 16 GB；自行量化建议空闲 ≥ 40 GB | 自行量化需原始 snapshot 20–33 GB + 转换产物 16 GB |

## 2. 安装 Python 依赖

```bash
git clone <repo-url> && cd megaqwen
python3 -m venv .venv
. .venv/bin/activate
pip install -e ".[dev,text]"
```

`pyproject.toml` 的核心依赖：`mlx>=0.32.4,<0.33`、`numpy>=2`、`pillow>=10`、`safetensors>=0.6`、`tokenizers>=0.20`、`transformers>=5.0`、`huggingface_hub>=0.34`；extras：`text` = `mlx-vlm>=0.4`（原生 Qwen3-VL text encoder 与 VAE，编辑/多图参考必需），`dev` = `pytest>=8`。

安装后 `megaqwen --version` 应输出 `0.1.0`。若不想安装到 PATH，也可以全程用 `python3 -m megaqwen.cli ...`（等价入口）。

**验证**：`python3 tools/check_env.py`，`dep:*` 与 `metal_runtime` 全 PASS。

## 3. 构建 C++ / Metal 扩展（必做）

```bash
xcode-select --install                 # 若尚无命令行工具
python3 setup.py build_ext --inplace
# 产物：megaqwen_ext.cpython-3XX-darwin.so、megaqwen_ext.metallib
```

`.so` 的文件名必须与当前 Python 版本匹配（如 `cpython-313` 对应 3.13）；换了 Python 版本要重新构建，否则 import 失败并回退。`tools/check_env.py` 的 `cpp_extension` 项会告诉你当前状态：PASS 表示快速路径已就绪，FAIL 时按 `fix` 字段重跑上面的命令。

编译产物（`.so` / `.metallib`）已被 `.gitignore` 忽略，不随仓库分发，每台机器都要自己构建。

## 4. 获取权重

仓库**不分发权重**。代码是 Apache-2.0；`Qwen/Qwen-Image-2.1-Turbo` 权重及其量化衍生权重受 **Qwen Research License**（`qwen-research`，仅非商业研究/评估）约束，商用需单独向 Qwen 申请。再分发衍生权重时必须附协议全文、标记修改并带 attribution，见 `LICENSE` / `NOTICE.md`。

### 4.1 主路径：下载已量化的 W8A8 checkpoint

```bash
hf download ZelinMa557/Qwen-Imgae-2.1-Turbo-w8a8-mlx \
  --local-dir models/megaqwen-2.1-turbo-w8a8
```

约 16 GB，下载前需同意 Qwen Research License。得到的是**可直接加载的转换产物**，跳过 4.2 的官方权重下载与离线量化。

### 4.2 备选：自行量化官方 BF16 权重

约 20–33 GB 源 snapshot，需接受协议，磁盘建议 ≥ 40 GB：

```bash
# Hugging Face（huggingface_hub 自带 hf 命令）
hf download Qwen/Qwen-Image-2.1-Turbo --local-dir models/Qwen-Image-2.1-Turbo

# 或 ModelScope
pip install modelscope
modelscope download --model Qwen/Qwen-Image-2.1-Turbo --local_dir models/Qwen-Image-2.1-Turbo

# 离线量化转换（产物约 16 GB）
python3 tools/quantize.py \
  --src models/Qwen-Image-2.1-Turbo \
  --dst models/megaqwen-2.1-turbo-w8a8
```

snapshot 根目录应包含 `transformer/`、`text_encoder/`、`vae/`、`processor/`、`scheduler/`、`LICENSE`。**注意**：这是原始 BF16 checkpoint，不是本项目能直接加载的格式，必须转换。

`tools/quantize.py` 可选参数：`--dit-bits 8`（目前仅支持 8）、`--te-bits 8`、`--skip-text-encoder`、`--skip-vae`。脚本做四件事：DiT 融合 W8A8 转换（`dit.safetensors` + `quant.json`）、mlx-vlm 原生 text encoder 8-bit（含 vision tower）、VAE 原样转 MLX 布局、复制 `processor/` / `scheduler/` / `LICENSE`。

> 也可以直接用 CLI 的 `megaqwen convert --src ... --dst ... --dit-bits 8`，但它只做 DiT 部分，不含 text encoder / VAE。

### 4.3 产物目录校验

无论走哪条路径，`--model-dir` 指向的目录必须包含：

```
dit.safetensors  quant.json  transformer_config.json
text_encoder/{config.json,model*.safetensors}
vae/{config.json,model.safetensors}
processor/{tokenizer.json,tokenizer_config.json,...}
LICENSE
```

`--model-dir` 一律指向**这个转换后的目录**；指向原始 snapshot 会直接失败。

## 5. 环境自检

```bash
python3 tools/check_env.py                    # 人读
python3 tools/check_env.py --json             # agent 读（含 fix 字段）
python3 tools/check_env.py --model-dir /path/to/other/model
```

检查 22 项：Python / macOS / Metal 4 / 统一内存、9 个依赖包的版本与可导入性、Metal 运行时、权重目录关键文件、`LICENSE` / `NOTICE.md`、Metal 源码、C++ 扩展、CLI、磁盘、代理变量。有 `FAIL` 时退出码 1 并给出修复命令；`WARN` 不阻止使用。

## 6. 使用

### 6.1 CLI

| 命令 | 主要参数 |
|---|---|
| `megaqwen generate` | `--model-dir`(必填)、`--prompt`、`--size`(默认 1024，正方形且为 16 的倍数)、`--steps`(8)、`--seed`(0)、`--quant`(w8a8 / fp16 / fake-w8a8)、`--out` |
| `megaqwen serve` | `--model-dir`、`--port`(8189)、`--queue-size`(8)、`--quant` |
| `megaqwen convert` | `--src`、`--dst`、`--dit-bits` |

```bash
megaqwen generate --model-dir models/megaqwen-2.1-turbo-w8a8 \
  --prompt "a red apple on a wooden table" --size 1024 --steps 8 --out out.png
```

首次出图包含 Metal kernel 编译，会明显慢于 README 的 warm 数字；同一进程内第二次起才稳定。

### 6.2 Python API（编辑 / 多图参考走这里）

```python
from PIL import Image
from megaqwen.pipeline import MegaQwenPipeline
from megaqwen.image import save_png

pipe = MegaQwenPipeline.from_pretrained(
    "models/megaqwen-2.1-turbo-w8a8", quant="w8a8")

img = pipe.generate("a red apple on a wooden table",
                    height=1024, width=1024, steps=8, seed=0)
save_png(img, "out.png")

# 图像编辑 / 多图参考：images 可传路径或 PIL.Image
img = pipe.edit("make the apple green",
                [Image.open("ref.png")],
                steps=8, seed=0, output_resolution=1024)
save_png(img, "edit.png")
```

`generate` / `edit` 返回 MLX `[H,W,C]` 数组（`[-1,1]`，T2I 为 RGB、edit 为 RGBA），用 `megaqwen.image.save_png` 落盘。`edit` 要求 `text` extra 的原生 mlx-vlm 组件，否则抛 `RuntimeError`。CLI 目前没有 edit 子命令。

### 6.3 常驻服务 / HTTP API

```bash
megaqwen serve --model-dir models/megaqwen-2.1-turbo-w8a8 --port 8189 --queue-size 8
```

自定义 REST API（**不是** ComfyUI 的 `/prompt` + `/ws`）：单 worker 串行、bounded FIFO、可取消，返回 base64 PNG。

```bash
curl -s http://127.0.0.1:8189/health

JOB=$(curl -s -X POST http://127.0.0.1:8189/v1/generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"a red apple","height":256,"width":256,"steps":8,"seed":0}' \
  | python3 -c 'import sys,json; print(json.load(sys.stdin)["id"])')

curl -s http://127.0.0.1:8189/v1/jobs/$JOB | python3 -m json.tool   # state/stage/step/total_steps
curl -s http://127.0.0.1:8189/v1/jobs/$JOB \
  | python3 -c 'import sys,json,base64; open("out.png","wb").write(base64.b64decode(json.load(sys.stdin)["image_b64"]))'
curl -s -X POST http://127.0.0.1:8189/v1/jobs/$JOB/cancel           # 取消 queued/running
```

`POST /v1/generate` 的 body 只允许 `prompt`（必填）+ `height` / `width` / `steps` / `seed` / `use_cache`，多余字段会被透传给 `pipe.generate` 并报错。队列满返回 429；`/v1/models` 尚未实现。

## 7. 验证与基准

```bash
python3 -m pytest tests/ -q                 # 全套（本机 60 passed）
python3 -m pytest tests/test_queue.py -q    # 纯逻辑，最快
python3 comfyui-megaqwen/tests/selftest.py # 可选节点的独立自测（不需要 ComfyUI）
```

复现 warm 端到端对比：`bash benchmarks/run_e2e_warm_matrix.sh` 然后 `python3 benchmarks/report_e2e_warm.py`，口径见 [E2E_WARM_BENCHMARK.md](E2E_WARM_BENCHMARK.md)。矩阵脚本默认把开发机的本地 `.deps/` vendor 目录放在 `PYTHONPATH` 首位；干净环境里可以显式覆盖（`PYTHONPATH=. bash benchmarks/run_e2e_warm_matrix.sh`），并自行 `pip install mflux==0.24.0`。**计时注意**：MLX 是惰性求值，任何计时前都要 `mx.eval(...)` + `mx.synchronize()`，否则只测到图构建。

## 8. 排错速查

| 现象 | 处理 |
|---|---|
| `No module named mlx` / CLI 找不到 | `pip install -e ".[dev,text]"`，或用 `python3 -m megaqwen.cli` |
| MLX 版本不符 | 固定 `mlx>=0.32.4,<0.33`；自写 kernel 与 stride 行为绑定该版本 |
| `cpp_extension` FAIL / 出图明显慢 | 在仓库根运行 `python3 setup.py build_ext --inplace`（需要 Xcode 命令行工具） |
| MPP / `matmul2d_descriptor` 编译失败 | 确认 macOS 26+、Xcode 26 Metal Toolchain；否则用非 MPP 路径 |
| `.so` 导入失败 | Python 版本与 `.so` 的 `cpython-3XX` 后缀要一致，重跑 `setup.py build_ext --inplace` |
| `--model-dir` 加载报错 | 检查是否指向**转换后**目录（有 `dit.safetensors` + `quant.json`），不是原始 BF16 snapshot |
| `RuntimeError: edit requires the native mlx-vlm...` | 装 `.[text]` extra，并确认 `text_encoder/` 与 `vae/` 齐全 |
| localhost 请求返回 502 / connection refused | 环境变量里的 `HTTP_PROXY` / `ALL_PROXY` 会劫持本机请求；curl 加 `--noproxy '*'`，或设 `NO_PROXY=127.0.0.1,localhost` |
| 服务卡住 / 计时突然暴涨 | macOS 休眠会冻结进程；`caffeinate -i -w <serve-pid>` |
| 第一次生成特别慢 | Metal kernel 编译开销，warm 后稳定；基准固定 2 次 warmup + 2 次计时 |
| 2048² / 多图 OOM | 峰值约 46 GB MLX 累计分配；关掉其它占内存进程，或降到 1024² |
| CUDA / Linux / x86 上想跑 | 不支持，没有回退实现 |

## 9. 边界

- 代码 Apache-2.0；权重与量化衍生权重受 Qwen Research License 约束，不要在宣传或产品里暗示可商用、不要说 "open-source model"。
- `models/`、`.deps/`、`build/`、`.clang_cache/`、编译产物（`.so` / `.metallib`）与本地调试数据不随仓库分发（见 `.gitignore`）。
- ComfyUI 节点包 `comfyui-megaqwen/` 是**实验性、非首发必备**的轻量 HTTP client，未做真实 ComfyUI 联调，欢迎社区接手；不要宣称 "ComfyUI-compatible"。
