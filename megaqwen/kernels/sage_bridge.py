"""Adapters from f16 Q/K/V to the Sage-style int8 attention operator."""

from __future__ import annotations

import mlx.core as mx

from .sage_attention import BKV
from .fused import quant_rows


def quantize_q_per_token(x: mx.array) -> tuple[mx.array, mx.array]:
    """x [L,H,D] f16 -> q int8 [L,H,D], scale f32 [L,H]."""
    L, H, D = x.shape
    q, s = quant_rows(x.reshape(L * H, D))
    return q.reshape(L, H, D), s.reshape(L, H)


def quantize_k_per_block(x: mx.array) -> tuple[mx.array, mx.array]:
    """x [L,H,D] f16 -> k int8 [Lp,H,D], block scale f32 [H,ceil(L/64)]."""
    L, H, D = x.shape
    nb = (L + BKV - 1) // BKV
    pad = nb * BKV - L
    xp = mx.pad(x, [(0, pad), (0, 0), (0, 0)]) if pad else x
    xb = xp.reshape(nb, BKV, H, D)
    s = (mx.max(mx.abs(xb), axis=(1, 3)) / 127.0).astype(mx.float32)
    s = mx.where(s == 0, mx.ones_like(s), s)
    k = mx.clip(mx.round(xb / s[:, None, :, None]), -128, 127).astype(mx.int8)
    return k.reshape(nb * BKV, H, D), s.transpose(1, 0)


def sage_attention_q8(qi: mx.array, sq: mx.array, ki: mx.array, sk: mx.array,
                      v: mx.array, *, causal: bool = False,
                      q_offset: int = 0, k_len: int | None = None) -> mx.array:
    """Quantized inputs: qi [L,H,D], sq [L,H], ki [Lkv,H,D], sk [ceil(Lkv/64),H], v f16.

    The strided kernel consumes the production layout directly; the old path
    transposed all five operands into [1,H,L,D] (forcing contiguous copies)
    and transposed the output back.
    """
    from .sage_attention import sage_attention_q8_lhd
    return sage_attention_q8_lhd(qi, sq, ki, sk, v, causal=causal,
                                 q_offset=q_offset, k_len=k_len)


def sage_attention_lhd(q: mx.array, k: mx.array, v: mx.array, *,
                       causal: bool = False) -> mx.array:
    """q/k/v [L,H,D] f16; quantize Q per-token and K per-64-block, V stays f16."""
    L, H, D = q.shape
    if k.shape[0] < L:
        raise ValueError("k must cover all q tokens")
    qi, sq = quantize_q_per_token(q)
    ki, skb = quantize_k_per_block(k)  # skb is [H, blocks]
    if v.shape[0] < ki.shape[0]:
        v = mx.pad(v, [(0, ki.shape[0] - v.shape[0]), (0, 0), (0, 0)])
    return sage_attention_q8(qi, sq, ki, skb.transpose(1, 0), v,
                             causal=causal, k_len=k.shape[0])
