"""Sage-style attention: int8 QK^T, FP16 PV, online softmax.

Q is per-token int8, K is per-64-token-block int8, V is FP16.  Query and KV
lengths may differ (cross-attention); causal mode requires aligned q/k and is
used for the text branch.
"""

from __future__ import annotations

import math
from pathlib import Path

import mlx.core as mx

_METAL = Path(__file__).with_name("metal")
_HEADER = _METAL / "sage_attention_header.metal"
_CACHE = {}
_LHD_CACHE = {}
BQ = 16
BKV = 64


def _kernel(lq: int, lkv: int, lqp: int, lkp: int, causal: bool, sgs: int, q_offset: int):
    key = (lq, lkv, lqp, lkp, causal, sgs, q_offset)
    if key not in _CACHE:
        src = (_METAL / "sage_attention.metal").read_text()
        for name, value in (("__LQ__", lq), ("__LQP__", lqp), ("__LKV__", lkv),
                            ("__LKP__", lkp)):
            src = src.replace(name, str(value))
        src = src.replace("__CAUSAL__", "true" if causal else "false")
        src = src.replace("__QOFF__", str(q_offset))
        header = _HEADER.read_text().replace(
            "constant constexpr int SGS = 16;", f"constant constexpr int SGS = {sgs};")
        _CACHE[key] = mx.fast.metal_kernel(
            name=f"megaqwen_sage_attn_{lq}_{lkv}_{lqp}_{lkp}_{int(causal)}_s{sgs}_o{q_offset}",
            input_names=["Q", "K", "V", "SQ", "SK", "SCALE"],
            output_names=["O"],
            header=header,
            source=src,
        )
    return _CACHE[key]


def sage_attention(q: mx.array, k: mx.array, v: mx.array, sq: mx.array,
                   skb: mx.array, *, causal: bool = False,
                   scale: float | None = None, sgs: int | None = None,
                   q_offset: int = 0, k_len: int | None = None) -> mx.array:
    """``out = softmax(dequant(Q) @ dequant(K)^T * scale) @ V``.

    q: int8 [B,H,Lq,D]; k: int8 [B,H,Lkv,D]; v: f16 [B,H,Lkv,D]
    sq: f32 [B,H,Lq]; skb: f32 [B,H,ceil(Lkv/64)]
    """
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("expected 4-D q/k/v")
    if q.shape[:2] != k.shape[:2] or k.shape != v.shape:
        raise ValueError(f"bad q/k/v shapes: {q.shape}, {k.shape}, {v.shape}")
    if q.dtype != mx.int8 or k.dtype != mx.int8:
        raise TypeError("q/k must be int8")
    if v.dtype != mx.float16:
        raise TypeError("v must be float16")
    B, H, Lq, D = q.shape
    Lkv = k.shape[2] if k_len is None else int(k_len)
    if k_len is not None and k.shape[2] < ((Lkv + BKV - 1) // BKV) * BKV:
        raise ValueError(f"k buffer too short for k_len={k_len}: {k.shape}")
    if D != 128:
        raise ValueError(f"sage_attention requires head_dim=128, got {D}")
    if sq.shape != (B, H, Lq) or sq.dtype != mx.float32:
        raise ValueError(f"bad q scales: {sq.shape} {sq.dtype}")
    blocks = (Lkv + BKV - 1) // BKV
    if skb.shape != (B, H, blocks) or skb.dtype != mx.float32:
        raise ValueError(f"bad k scales: {skb.shape} {skb.dtype}")
    if causal and q_offset + Lq > Lkv:
        raise ValueError("causal q_offset+Lq must be <= Lkv")

    lqp = ((Lq + BQ - 1) // BQ) * BQ
    lkp = ((Lkv + BKV - 1) // BKV) * BKV
    if lqp != Lq:
        q = mx.pad(q, [(0, 0), (0, 0), (0, lqp - Lq), (0, 0)])
        sq = mx.pad(sq, [(0, 0), (0, 0), (0, lqp - Lq)], constant_values=1.0)
    if k.shape[2] < lkp:
        k = mx.pad(k, [(0, 0), (0, 0), (0, lkp - k.shape[2]), (0, 0)])
        v = mx.pad(v, [(0, 0), (0, 0), (0, lkp - v.shape[2]), (0, 0)])
    sk_tokens = mx.repeat(skb, BKV, axis=-1)[..., :lkp]
    if sk_tokens.shape[-1] < lkp:
        sk_tokens = mx.pad(sk_tokens, [(0, 0), (0, 0), (0, lkp - sk_tokens.shape[-1])],
                           constant_values=1.0)
    if scale is None:
        scale = 1.0 / math.sqrt(D)
    scale_arr = mx.array([scale], dtype=mx.float32)

    if sgs is None:
        # Tuned on M5; all variants are bit-identical, this only changes occupancy.
        if Lq <= 1024:
            sgs = 4
        elif Lq <= 4096 and not causal:
            sgs = 16
        else:
            sgs = 8
    if sgs <= 0:
        raise ValueError("sgs must be positive")
    ntiles = (lqp + BQ * sgs - 1) // (BQ * sgs)
    return _kernel(Lq, Lkv, lqp, lkp, causal, sgs, q_offset)(
        inputs=[mx.contiguous(q), mx.contiguous(k), mx.contiguous(v),
                mx.contiguous(sq), mx.contiguous(sk_tokens), scale_arr],
        grid=(ntiles * 32 * sgs, B * H, 1),
        threadgroup=(32 * sgs, 1, 1),
        output_shapes=[(B, H, Lq, D)],
        output_dtypes=[mx.float16],
    )[0]


def _kernel_lhd(lq: int, lkv: int, lkp: int, h: int, causal: bool,
                sgs: int, q_offset: int):
    """Kernel specialization for the strided [L,H,D] cache layout."""
    key = (lq, lkv, lkp, h, causal, sgs, q_offset)
    if key not in _LHD_CACHE:
        src = (_METAL / "sage_attention_lhd.metal").read_text()
        for name, value in (("__LQ__", lq), ("__LKV__", lkv), ("__LKP__", lkp),
                            ("__H__", h), ("__QOFF__", q_offset)):
            src = src.replace(name, str(value))
        src = src.replace("__CAUSAL__", "true" if causal else "false")
        header = _HEADER.read_text().replace(
            "constant constexpr int SGS = 16;", f"constant constexpr int SGS = {sgs};")
        _LHD_CACHE[key] = mx.fast.metal_kernel(
            name=f"megaqwen_sage_lhd_{lq}_{lkv}_{lkp}_{h}_{int(causal)}_s{sgs}_o{q_offset}",
            input_names=["Q", "K", "V", "SQ", "SK", "SCALE"],
            output_names=["O"], header=header, source=src)
    return _LHD_CACHE[key]


def sage_attention_q8_lhd(qi: mx.array, sq: mx.array, ki: mx.array,
                          sk: mx.array, v: mx.array, *, causal: bool = False,
                          q_offset: int = 0, k_len: int | None = None,
                          scale: float | None = None,
                          sgs: int | None = None) -> mx.array:
    """``softmax(dequant(Q) @ dequant(K)^T * scale) @ V`` on cache layout.

    All operands keep the production ``[L,H,D]`` / ``[L,H]`` /
    ``[ceil(Lkv/64),H]`` layout.  The kernel builds strided cooperative
    tensors, so no transpose/contiguous adapter, no expanded per-token K
    scales and no Q padding are needed.  Output is ``[Lq,H,D]`` f16.

    qi: int8 [Lq,H,D]; sq: f32 [Lq,H]; ki: int8 [Lk,H,D];
    sk: f32 [ceil(Lk/64),H] (compact); v: f16 [Lk,H,D]
    """
    if qi.ndim != 3 or ki.ndim != 3 or v.ndim != 3:
        raise ValueError("expected 3-D [L,H,D] q/k/v")
    if qi.shape[1:] != ki.shape[1:] or ki.shape != v.shape:
        raise ValueError(f"bad q/k/v shapes: {qi.shape}, {ki.shape}, {v.shape}")
    if qi.dtype != mx.int8 or ki.dtype != mx.int8 or v.dtype != mx.float16:
        raise TypeError("q/k must be int8 and v must be float16")
    Lq, H, D = qi.shape
    if D != 128:
        raise ValueError(f"sage_attention requires head_dim=128, got {D}")
    if sq.shape != (Lq, H) or sq.dtype != mx.float32:
        raise ValueError(f"bad q scales: {sq.shape} {sq.dtype}")
    Lkv = ki.shape[0] if k_len is None else int(k_len)
    lkp = ((Lkv + BKV - 1) // BKV) * BKV
    if ki.shape[0] < lkp:
        pad = lkp - ki.shape[0]
        ki = mx.pad(ki, [(0, pad), (0, 0), (0, 0)])
        v = mx.pad(v, [(0, pad), (0, 0), (0, 0)])
    blocks = lkp // BKV
    if sk.shape != (blocks, H) and sk.shape[0] >= blocks:
        sk = sk[:blocks]
    elif sk.shape[0] < blocks:
        sk = mx.pad(sk, [(0, blocks - sk.shape[0]), (0, 0)], constant_values=1.0)
    if sk.shape != (blocks, H) or sk.dtype != mx.float32:
        raise ValueError(f"bad k scales: {sk.shape} {sk.dtype}")
    if causal and q_offset + Lq > Lkv:
        raise ValueError("causal q_offset+Lq must be <= Lkv")
    if scale is None:
        scale = 1.0 / math.sqrt(D)

    # Tuned on M5: 16 simdgroups/threadgroup wins across all non-trivial
    # shapes (up to ~10% at L=8192); all SGS values are bit-identical.
    if sgs is None:
        sgs = 16
    if sgs <= 0:
        raise ValueError("sgs must be positive")
    ntiles = (Lq + BQ * sgs - 1) // (BQ * sgs)
    return _kernel_lhd(Lq, Lkv, lkp, H, causal, sgs, q_offset)(
        inputs=[mx.contiguous(qi), mx.contiguous(ki), mx.contiguous(v),
                mx.contiguous(sq), mx.contiguous(sk),
                mx.array([scale], dtype=mx.float32)],
        grid=(ntiles * 32 * sgs, H, 1),
        threadgroup=(32 * sgs, 1, 1),
        output_shapes=[(Lq, H, D)],
        output_dtypes=[mx.float16],
    )[0]
