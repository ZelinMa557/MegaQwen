"""Int8 cross-attention via Metal 4 TensorOps (M5+)."""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx

from ._mpp import MPP_COMPAT

_METAL_DIR = Path(__file__).with_name("metal")
_KERNEL = None


def _get_kernel():
    global _KERNEL
    if _KERNEL is None:
        header = MPP_COMPAT + (_METAL_DIR / "int8_cross_attn_header.metal").read_text()
        body = (_METAL_DIR / "int8_cross_attn_body.metal").read_text()
        _KERNEL = mx.fast.metal_kernel(
            name="megaqwen_int8_cross_attn",
            input_names=["Q", "K", "V", "SQ", "SK", "SV", "MV", "L1a", "L2a", "VLENa", "HQ", "HK"],
            output_names=["Oout"],
            header=header,
            source=body,
        )
    return _KERNEL


def int8_cross_attention(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    sq: mx.array,
    sk: mx.array,
    sv: mx.array,
    mv: mx.array,
) -> mx.array:
    """Maskless cross-attention with int8 Q/K/P/V.

    Args:
        q: int8 ``[Hq, L1, D]`` (head-major).
        k: int8 ``[Hk, L2, D]`` (head-major).
        v: int8 ``[Hk, D, L2]`` (V^T, head-major).
        sq: f32 ``[L1, Hq]``.
        sk: f32 ``[L2, Hk]``.
        sv: f32 ``[Hk, D]``; mv: f32 ``[Hk, D]``.

    Returns:
        f16 ``[L1, Hq, D]``.
    """
    if q.dtype != mx.int8 or k.dtype != mx.int8 or v.dtype != mx.int8:
        raise TypeError("q/k/v must be int8")
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        raise ValueError("q/k/v must be 3-D")
    Hq, L1, D = q.shape
    Hk, L2, D2 = k.shape
    if D != 128 or D2 != 128:
        raise ValueError(f"only head_dim=128 is supported, got {D}, {D2}")
    if v.shape != (Hk, D, L2):
        raise ValueError(f"v must be [Hk,D,L2]={Hk},{D},{L2}, got {v.shape}")
    if sq.shape != (L1, Hq) or sk.shape != (L2, Hk):
        raise ValueError(f"bad q/k scales: {sq.shape}, {sk.shape}")
    if sv.shape != (Hk, D) or mv.shape != (Hk, D):
        raise ValueError(f"bad v scales: {sv.shape}, {mv.shape}")
    if L2 <= L1:
        raise ValueError(f"L2 ({L2}) must be > L1 ({L1})")
    if L1 % 16:
        raise ValueError(f"L1 must be a multiple of 16, got {L1}")
    if Hq % Hk:
        raise ValueError(f"Hq ({Hq}) must be a multiple of Hk ({Hk})")

    # Pad K/V to a multiple of 32 so the kernel can read full tiles.  Invalid
    # keys are masked by VLEN, and their V rows are zero.
    l2_pad = ((L2 + 31) // 32) * 32
    if l2_pad != L2:
        kp = mx.zeros((Hk, l2_pad, D), dtype=mx.int8)
        vp = mx.zeros((Hk, D, l2_pad), dtype=mx.int8)
        kp[:, :L2] = k
        vp[:, :, :L2] = v
        k, v = kp, vp

    kernel = _get_kernel()
    out = kernel(
        inputs=[
            mx.contiguous(q), mx.contiguous(k), mx.contiguous(v),
            mx.contiguous(sq.astype(mx.float32)), mx.contiguous(sk.astype(mx.float32)),
            mx.contiguous(sv.astype(mx.float32)), mx.contiguous(mv.astype(mx.float32)),
            mx.array([L1], dtype=mx.uint32), mx.array([l2_pad], dtype=mx.uint32),
            mx.array([L2], dtype=mx.uint32),
            mx.array([Hq], dtype=mx.uint32), mx.array([Hk], dtype=mx.uint32),
        ],
        grid=(((L1 + 63) // 64) * Hq * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(L1, Hq, D)],
        output_dtypes=[mx.float16],
    )[0]
    return out
