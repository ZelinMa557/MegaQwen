"""Per-channel int8 weight quantization primitives."""

from __future__ import annotations

import mlx.core as mx

INT8_MIN = -128
INT8_MAX = 127


def quantize_per_channel(w: mx.array, bits: int = 8) -> tuple[mx.array, mx.array]:
    """Symmetric per-output-channel int8 quantization.

    Args:
        w: 2-D weight matrix ``[N, K]`` (out_features, in_features).
        bits: only 8 is supported for now.

    Returns:
        ``(w_int8 [N, K], scale [N])``; scale is float32, one value per output row.
    """
    if bits != 8:
        raise ValueError(f"only bits=8 is supported, got {bits}")
    if w.ndim != 2:
        raise ValueError(f"expected a 2-D weight matrix, got shape {w.shape}")

    wf = w.astype(mx.float32)
    absmax = mx.max(mx.abs(wf), axis=1)
    scale = absmax / float(INT8_MAX)
    # All-zero rows get scale 1.0 so the division below is well defined.
    scale = mx.where(scale == 0, mx.ones_like(scale), scale)
    q = mx.clip(mx.round(wf / scale[:, None]), INT8_MIN, INT8_MAX).astype(mx.int8)
    return q, scale.astype(mx.float32)


def dequantize_per_channel(q: mx.array, scale: mx.array) -> mx.array:
    """Inverse of :func:`quantize_per_channel`, returning float32."""
    if q.ndim != 2 or scale.ndim != 1 or q.shape[0] != scale.shape[0]:
        raise ValueError(f"bad shapes: q={q.shape}, scale={scale.shape}")
    return q.astype(mx.float32) * scale[:, None]


def max_abs_error(w: mx.array, q: mx.array, scale: mx.array) -> float:
    """Convenience helper for tests: max |w - dequant(q)|."""
    err = mx.max(mx.abs(w.astype(mx.float32) - dequantize_per_channel(q, scale)))
    return float(err)


def cosine_similarity(a: mx.array, b: mx.array) -> float:
    """Flattened cosine similarity, for quantization quality checks."""
    af = a.astype(mx.float32).reshape(-1)
    bf = b.astype(mx.float32).reshape(-1)
    num = mx.sum(af * bf)
    den = mx.sqrt(mx.sum(af * af) * mx.sum(bf * bf))
    return float(num / mx.maximum(den, mx.array(1e-12)))
