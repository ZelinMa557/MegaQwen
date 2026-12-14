#!/usr/bin/env python3
"""MegaQwen environment preflight.

Designed for both humans and coding agents: run it BEFORE installing weights or
debugging a failed generation.  It only reads the environment, never installs
or modifies anything.

    python3 tools/check_env.py                       # human-readable
    python3 tools/check_env.py --json                # machine-readable
    python3 tools/check_env.py --model-dir /path/to/w8a8

Exit code 1 if any check FAILs (WARNs alone do not fail).
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import importlib.metadata as md
import io
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# name, import name, minimum version, exclusive upper bound, needed for
DEPS = [
    ("mlx", "mlx.core", "0.32.4", "0.33", "核心"),
    ("numpy", "numpy", "2.0", None, "核心"),
    ("pillow", "PIL", "10.0", None, "核心"),
    ("safetensors", "safetensors", "0.6", None, "核心"),
    ("tokenizers", "tokenizers", "0.20", None, "核心"),
    ("transformers", "transformers", "5.0", None, "核心"),
    ("huggingface_hub", "huggingface_hub", "0.34", None, "核心"),
    ("mlx-vlm", "mlx_vlm", "0.4", None, "text extra（原生 text encoder / VAE）"),
    ("pytest", "pytest", "8.0", None, "dev extra（测试）"),
]

WEIGHT_FILES = [
    "dit.safetensors", "quant.json", "transformer_config.json",
    "text_encoder/config.json", "vae/model.safetensors",
    "processor/tokenizer.json", "LICENSE",
]

results: list[dict[str, str]] = []


def add(name: str, status: str, detail: str, fix: str = "") -> None:
    results.append({"name": name, "status": status, "detail": detail, "fix": fix})


def _ver(v: str) -> tuple[int, ...]:
    parts: list[int] = []
    for p in v.split(".")[:3]:
        digits = "".join(c for c in p if c.isdigit())
        parts.append(int(digits) if digits else 0)
    while len(parts) < 3:
        parts.append(0)
    return tuple(parts)


def check_platform() -> None:
    v = sys.version_info
    ok = (v.major, v.minor) >= (3, 11)
    add("python", "PASS" if ok else "FAIL", f"{platform.python_version()} ({sys.executable})",
        "" if ok else "需要 Python >= 3.11；建议 3.13。")
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        add("apple_silicon", "FAIL", f"{platform.system()} / {platform.machine()}",
            "本项目只支持 macOS + Apple Silicon（MLX / Metal），没有 CUDA 或 CPU 回退。")
        return
    mac = platform.mac_ver()[0]
    major = int(mac.split(".")[0]) if mac and mac.split(".")[0].isdigit() else 0
    add("apple_silicon", "PASS", f"macOS {mac}, {platform.machine()}", "")
    if major and major < 26:
        add("metal4_mpp", "WARN", f"macOS {mac} < 26",
            "MPP matmul2d 需要 Metal 4 / macOS 26+ / Xcode 26 Metal Toolchain；否则走非 MPP 路径，速度较慢。")
    else:
        add("metal4_mpp", "PASS", f"macOS {mac} 满足 MPP 的最低系统要求", "")
    mem = None
    try:
        mem = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip())
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    if mem:
        gb = mem / (1 << 30)
        add("unified_memory", "PASS" if gb >= 32 else "WARN", f"{gb:.0f} GB",
            "" if gb >= 32 else "1024² 峰值约 33 GB、2048² 约 46 GB；建议 >= 32 GB / 64 GB 统一内存。")


def check_deps() -> None:
    for pkg, module, lo, hi, why in DEPS:
        try:
            version = md.version(pkg)
        except md.PackageNotFoundError:
            status = "WARN" if pkg in ("mlx-vlm", "pytest") else "FAIL"
            add(f"dep:{pkg}", status, "未安装", f"pip install -e .[dev,text]  （用途：{why}）")
            continue
        try:
            # transformers etc. print "PyTorch was not found" on import; keep
            # stdout clean so --json stays parseable.
            with contextlib.redirect_stdout(io.StringIO()):
                importlib.import_module(module)
        except Exception as exc:
            add(f"dep:{pkg}", "FAIL", f"{version} 但 import {module} 失败: {type(exc).__name__}: {exc}",
                f"检查 {pkg} 安装是否完整 / 是否有 PYTHONPATH 冲突（{why}）")
            continue
        if _ver(version) < _ver(lo) or (hi and _ver(version) >= _ver(hi)):
            add(f"dep:{pkg}", "FAIL", f"{version}，要求 >={lo}" + (f",<{hi}" if hi else ""),
                f"pip install --upgrade '{pkg}>={lo}" + (f",<{hi}'" if hi else "'"))
        else:
            add(f"dep:{pkg}", "PASS", f"{version}", "")


def check_metal() -> None:
    try:
        import mlx.core as mx
        ok = bool(mx.metal.is_available())
        a = mx.array([1.0, 2.0])
        mx.eval(a + a)
        add("metal_runtime", "PASS" if ok else "FAIL",
            f"mlx.core.metal.is_available()={ok}, eval ok",
            "" if ok else "Metal 不可用；确认在 Apple Silicon 本机运行（不是 SSH/容器/x86 转译）。")
    except Exception as exc:
        add("metal_runtime", "FAIL", f"{type(exc).__name__}: {exc}",
            "先修好 mlx 安装，再检查 Metal 设备；见 docs/INSTALL.md §2。")


def check_weights(model_dir: Path) -> None:
    if not model_dir.is_dir():
        add("weights", "FAIL", f"目录不存在: {model_dir}",
            "下载官方 Qwen-Image-2.1-Turbo 后用 tools/quantize.py 转换；见 docs/INSTALL.md §3。")
        return
    missing = [f for f in WEIGHT_FILES if not (model_dir / f).is_file()]
    if missing:
        add("weights", "FAIL", f"{model_dir} 缺少: {', '.join(missing)}",
            "重跑量化转换，或检查 --model-dir 是否指向转换后的 w8a8 目录（不是原始 BF16 snapshot）。")
    else:
        size = sum((model_dir / f).stat().st_size for f in WEIGHT_FILES) / (1 << 30)
        add("weights", "PASS", f"{model_dir} 关键文件齐全（这些文件合计 {size:.1f} GB）", "")
    for name, path in (("LICENSE", ROOT / "LICENSE"), ("NOTICE", ROOT / "NOTICE.md")):
        add(f"repo:{name}", "PASS" if path.is_file() else "WARN",
            str(path) if path.is_file() else "缺失",
            "" if path.is_file() else "代码 Apache-2.0；权重受 Qwen Research License 约束，分发衍生权重需附协议与 NOTICE。")


def check_repo() -> None:
    metal = list((ROOT / "megaqwen/kernels/metal").glob("*.metal"))
    add("metal_sources", "PASS" if len(metal) > 10 else "FAIL",
        f"{len(metal)} 个 .metal 源文件",
        "" if len(metal) > 10 else "pip install -e . 应包含 package-data；检查仓库是否完整。")
    try:
        import megaqwen_ext  # noqa: F401
        add("cpp_extension", "PASS", "megaqwen_ext 可导入（原地写 KV cache 的快速路径）", "")
    except Exception:
        add("cpp_extension", "FAIL", "未构建 / 不可导入；会回退到慢速安全路径，发布的性能数字不适用",
            "python3 setup.py build_ext --inplace  （需要 Xcode 命令行工具；见 docs/INSTALL.md §3）")
    try:
        out = subprocess.check_output(
            [sys.executable, "-m", "megaqwen.cli", "--version"],
            text=True, timeout=30, cwd=ROOT).strip()
        add("cli_module", "PASS", f"python3 -m megaqwen.cli --version -> {out}", "")
    except Exception as exc:
        add("cli_module", "FAIL", f"模块式 CLI 不可用: {exc}",
            "在仓库根运行 pip install -e .，或设置 PYTHONPATH 指向仓库根。")
    cli = shutil.which("megaqwen")
    if cli:
        add("cli_path", "PASS", str(cli), "")
    else:
        add("cli_path", "WARN", "PATH 中没有 megaqwen 命令（模块式入口仍可用）",
            "想用短命令就 pip install -e .；否则全程用 python3 -m megaqwen.cli ...")
    try:
        free = shutil.disk_usage(ROOT).free / (1 << 30)
        add("disk", "PASS" if free >= 40 else "WARN", f"可用 {free:.0f} GB",
            "" if free >= 40 else "官方权重约 20 GB + 转换产物约 16 GB，建议留出 40 GB 以上。")
    except OSError:
        pass
    proxies = [k for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "all_proxy")
               if os.environ.get(k)]
    if proxies:
        add("proxy", "WARN", f"检测到 {', '.join(proxies)}",
            "localhost HTTP API 请求可能被代理劫持；comfyui-megaqwen/client.py 已显式禁用代理，"
            "自己用 curl/requests 时请加 --noproxy '*' 或 NO_PROXY=127.0.0.1,localhost。")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", default=str(ROOT / "models" / "megaqwen-2.1-turbo-w8a8"),
                    help="转换后的 w8a8 模型目录")
    ap.add_argument("--json", action="store_true", help="输出 JSON（供 agent 解析）")
    args = ap.parse_args()

    check_platform()
    check_deps()
    check_metal()
    check_weights(Path(args.model_dir).expanduser())
    check_repo()

    fails = [r for r in results if r["status"] == "FAIL"]
    warns = [r for r in results if r["status"] == "WARN"]
    if args.json:
        print(json.dumps({"ok": not fails, "fails": len(fails), "warns": len(warns),
                          "checks": results}, ensure_ascii=False, indent=2))
    else:
        for r in results:
            icon = {"PASS": "ok  ", "WARN": "WARN", "FAIL": "FAIL"}[r["status"]]
            print(f"[{icon}] {r['name']:<22} {r['detail']}")
            if r["fix"] and r["status"] != "PASS":
                print(f"       -> {r['fix']}")
        print(f"\n{len(results) - len(fails) - len(warns)} PASS / {len(warns)} WARN / {len(fails)} FAIL")
        if fails:
            print("环境未就绪，按上面 -> 的提示修复后重跑；完整步骤见 docs/INSTALL.md。")
        else:
            print("环境就绪。下一步：python3 -m pytest tests/ -q，然后 megaqwen generate ...")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
