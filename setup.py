"""MLX C++/Metal extension for MegaQwen's in-place KV cache store.

This is a required install step: the w8a8 fast path fuses q/k norm + RoPE +
int8 quantization + cache writes into one primitive. Without it the pipeline
falls back to a slower safe path and the published benchmark numbers do not
apply.

Build (from the repo root, inside the activated venv):
    python3 setup.py build_ext --inplace
"""

from pathlib import Path

from setuptools import setup
from mlx import extension

_ROOT = Path(__file__).resolve().parent
_CACHE = _ROOT / ".clang_cache"
_CACHE.mkdir(exist_ok=True)

setup(
    name="megaqwen_ext",
    ext_modules=[
        extension.MetalExtension(
            "megaqwen_ext",
            sources=[str(_ROOT / "csrc" / "qk_store.cpp"),
                     str(_ROOT / "csrc" / "qk_store.metal"),
                     str(_ROOT / "csrc" / "qk_block_store.metal")],
            extra_compile_args={
                "cxx": ["-O3"],
                "metal": ["-O3", f"-fmodules-cache-path={_CACHE}"],
            },
        )
    ],
    cmdclass={"build_ext": extension.BuildExtension.with_options(generate_stubs=False)},
)
