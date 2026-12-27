# comfyui-megaqwen

> **状态：实验性，非初步开源必备。** 这个方向欢迎社区接手完善；尚未做真实 ComfyUI 进程联调，不要据此宣称 "ComfyUI-compatible"。MegaQwen 安装与使用的主路径见 [`docs/INSTALL.md`](../docs/INSTALL.md)。

最小可用的 ComfyUI 自定义节点：**只做 HTTP client，不加载模型**。MLX / Metal 的权重只在 `megaqwen serve` 进程里常驻一次，ComfyUI 重启不丢模型，多个 workflow 共用一个单 worker 队列。

这是 sidecar 架构（架构 B），不是 ComfyUI 的 `/prompt` + `/ws` 协议，也**不是** "full ComfyUI integration"：节点是一个黑盒生成器，输出 `IMAGE` 后可以接 ComfyUI 的后处理节点，但不能把模型拆成 `MODEL` / `LATENT` 让 LoRA、ControlNet、采样器插进来。

同时提供 V3（`comfy_api.latest` + `comfy_entrypoint`，当前 ComfyUI 推荐）与 V1（`NODE_CLASS_MAPPINGS`，旧版兼容）两套 schema，`__init__.py` 只导出其中一套，不会重复注册。

## 1. 前置条件

- macOS + Apple Silicon，已准备好的 MegaQwen 量化模型目录（`models/megaqwen-2.1-turbo-w8a8`）
- 服务端 Python 环境已安装 `megaqwen`（`pip install -e ".[text]"`），且 MLX / Metal 运行时可用
- ComfyUI（自带 `torch` / `numpy` / `Pillow`，**节点本身不需要额外 pip 依赖**）

## 2. 安装节点

```bash
# 用软链接，改代码后重启 ComfyUI 即可生效
ln -s "$(pwd)/comfyui-megaqwen" /path/to/ComfyUI/custom_nodes/comfyui-megaqwen
```

> 目录名带连字符没关系，ComfyUI 用 importlib 按目录名加载，与自测脚本的加载方式一致。

## 3. 启动（两个进程，顺序很重要）

终端 A —— 常驻服务，先启动：

```bash
megaqwen serve \
  --model-dir models/megaqwen-2.1-turbo-w8a8 \
  --quant w8a8 --port 8189 --queue-size 8
# 看到 "megaqwen listening on http://127.0.0.1:8189"
curl -s http://127.0.0.1:8189/health
```

终端 B —— ComfyUI：

```bash
cd /path/to/ComfyUI
.venv/bin/python main.py --port 8188
```

浏览器打开 `http://127.0.0.1:8188`，把 `example_workflows/megaqwen_t2i.json` 拖进画布（或 Workflow → Open），点 **Queue Prompt**。第一次生成会触发 Metal kernel 编译，比后续慢一些，属正常现象。

也可以不走 UI，用 API 格式验证接线：

```bash
curl -s http://127.0.0.1:8188/prompt -H 'Content-Type: application/json' \
  -d "{\"prompt\": $(python3 -c 'import json;print(json.dumps(json.load(open("example_workflows/megaqwen_t2i_api.json"))))'), \"client_id\": \"selftest\"}"
```

## 4. 节点与参数

在 Add Node 里搜 `MegaQwen`（分类 `MegaQwen`），节点名 **MegaQwen T2I (HTTP)**。

| 输入 | 默认 | 说明 |
|---|---|---|
| `prompt` | 示例文本 | 多行字符串 |
| `width` / `height` | 1024 / 1024 | 必须是 16 的倍数（DiT patch size） |
| `steps` | 8 | Turbo 的 8 step 走专用 schedule |
| `seed` | 0 | 固定 seed 可复现；想每次换图把前端 `control_after_generate` 改成 increment/randomize |
| `server_url` | `http://127.0.0.1:8189` | 服务地址 |
| `poll_interval` | 0.3 | 轮询间隔（秒） |

输出：`IMAGE` `(1,H,W,3)` float32 `[0,1]`。

节点做了这些"跨进程脏活"：`/health` 快速失败、`POST /v1/generate` 提交、轮询 `/v1/jobs/{id}`、`step/total_steps` 映射到 ComfyUI 进度条、Cancel 映射为 `POST /v1/jobs/{id}/cancel`、base64 PNG 解码成 tensor、`IS_CHANGED` / `not_idempotent` 禁止 ComfyUI 缓存住旧图。HTTP client 走 stdlib 并显式禁用代理，避免 `HTTP_PROXY` 把 localhost 请求转发出去。

## 5. 排错

| 现象 | 原因 / 处理 |
|---|---|
| `Cannot reach MegaQwen ... Start the server first` | 终端 A 没起，或端口不对；`curl /health` 验证 |
| `queue is full (429)` | 单 worker 串行，前一个任务还在跑；等一会儿或加大 `--queue-size` |
| 节点显示红色 / 搜不到 | 没重启 ComfyUI，或目录没放在 `custom_nodes/` 下；看 ComfyUI 启动日志里的 import 报错 |
| 改了 widget 但没重新出图 | V1 走 `IS_CHANGED=NaN`、V3 走 `not_idempotent=True`，正常应每次重跑；确认下游还有 `PreviewImage`/`SaveImage` |
| 卡住不动 | 服务进程被 macOS 休眠冻结；`caffeinate -i -w <serve-pid>` |
| 2048² 很慢 | base64 传输 + VAE decode 占比上升，属预期；先用 1024² 试用 |

## 6. 自测（不需要 ComfyUI / torch / MLX）

```bash
python3 comfyui-megaqwen/tests/selftest.py
```

内部起一个真实的 `megaqwen serve`（同进程 HTTP + request queue）配 fake runner，覆盖 submit / poll / 进度映射 / 失败任务 / Cancel 转发 / tensor 格式 / 服务不可达报错，共 12 项检查。

## 7. 现状与边界

- 已实现：T2I 单节点、V1+V3 schema、进度与取消、workflow 示例、自测。
- 未实现：图像编辑 / 多图参考（`megaqwen serve` 目前只接 `pipe.generate`）、`GET /v1/models`、ComfyUI-Manager / Registry 分发、真实 ComfyUI 联调、同 seed 质量对照。
- 因此准确措辞是 **"a lightweight ComfyUI node (HTTP client)"**，不要写成 "ComfyUI compatible / full integration"。
