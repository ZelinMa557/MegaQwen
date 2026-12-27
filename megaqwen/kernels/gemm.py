"""W8A8 int8 GEMM via Metal 4 TensorOps (M5+)."""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx

from ._mpp import MPP_COMPAT

_METAL_DIR = Path(__file__).with_name("metal")
_KERNEL = None
_EPI_KERNEL = None


def _header() -> str:
    return MPP_COMPAT + (_METAL_DIR / "w8a8_gemm_header.metal").read_text()


def _get_kernel():
    global _KERNEL
    if _KERNEL is None:
        _KERNEL = mx.fast.metal_kernel(
            name="megaqwen_w8a8_gemm",
            input_names=["A", "B", "scale_a", "scale_w", "bias", "M", "N", "K"],
            output_names=["C"],
            header=_header(),
            source=(_METAL_DIR / "w8a8_gemm_body.metal").read_text(),
        )
    return _KERNEL


def _get_epi_kernel():
    global _EPI_KERNEL
    if _EPI_KERNEL is None:
        _EPI_KERNEL = mx.fast.metal_kernel(
            name="megaqwen_w8a8_gemm_epi",
            input_names=["A", "B", "scale_a", "scale_w", "bias", "R", "G", "M", "N", "K"],
            output_names=["C"],
            header=_header(),
            source=(_METAL_DIR / "w8a8_gemm_epi_body.metal").read_text(),
        )
    return _EPI_KERNEL


def int8_gemm(
    a: mx.array,
    b: mx.array,
    scale_a: mx.array,
    scale_b: mx.array,
    bias: mx.array | None = None,
    residual: mx.array | None = None,
    gate: mx.array | None = None,
) -> mx.array:
    """Compute ``C = dequant(a) @ dequant(b).T`` with int8 TensorOps.

    With ``residual``/``gate``, the epilogue writes
    ``residual + tanh(gate) * C`` instead of ``C``.
    """
    if a.dtype != mx.int8 or b.dtype != mx.int8:
        raise TypeError("a and b must be int8")
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("a and b must be 2-D")
    M, K = a.shape
    N, K2 = b.shape
    if K != K2:
        raise ValueError(f"K mismatch: a {a.shape}, b {b.shape}")
    if M % 128 or N % 128:
        raise ValueError(f"M and N must be multiples of 128, got {M}, {N}")
    if K % 512:
        raise ValueError(f"K must be a multiple of 512, got {K}")
    if scale_a.shape != (M,) or scale_b.shape != (N,):
        raise ValueError(f"bad scales: {scale_a.shape}, {scale_b.shape}")

    a = mx.contiguous(a)
    b = mx.contiguous(b)
    scale_a = mx.contiguous(scale_a.astype(mx.float32))
    scale_b = mx.contiguous(scale_b.astype(mx.float32))
    bias = mx.zeros((N,), dtype=mx.float16) if bias is None else mx.contiguous(bias.astype(mx.float16))
    if bias.shape != (N,):
        raise ValueError(f"bad bias shape {bias.shape}")

    if residual is None and gate is None:
        kernel = _get_kernel()
        inputs = [
            a, b, scale_a, scale_b, bias,
            mx.array([M], dtype=mx.uint32), mx.array([N], dtype=mx.uint32), mx.array([K], dtype=mx.uint32),
        ]
    else:
        if residual is None or gate is None:
            raise ValueError("residual and gate must be provided together")
        if residual.shape != (M, N) or gate.shape != (M, N):
            raise ValueError(f"bad epilogue shapes: {residual.shape}, {gate.shape}")
        kernel = _get_epi_kernel()
        inputs = [
            a, b, scale_a, scale_b, bias,
            mx.contiguous(residual.astype(mx.float16)), mx.contiguous(gate.astype(mx.float16)),
            mx.array([M], dtype=mx.uint32), mx.array([N], dtype=mx.uint32), mx.array([K], dtype=mx.uint32),
        ]

    return kernel(
        inputs=inputs,
        grid=(M // 128 * N // 128 * 512, 1, 1),
        threadgroup=(512, 1, 1),
        output_shapes=[(M, N)],
        output_dtypes=[mx.float16],
    )[0]
