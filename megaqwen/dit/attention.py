"""Joint text/image attention with cached W8A8 Sage and floating-point SDPA paths."""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn

from ..kernels.fused import qk_block_store
from ..kernels.sage_attention import Segments, sage_attention_q8_lhd, sage_segmented
from .cache import KVLayerCache
from .layers import MegaLinear, RMSNorm
from .rope import apply_rope


def _sdpa(q: mx.array, k: mx.array, v: mx.array, *, causal: bool,
         mask: mx.array | None = None) -> mx.array:
    """q/k/v are ``[L, H, D]`` -> ``[L, H, D]``."""
    L, H, D = q.shape
    q = q.transpose(1, 0, 2)[None]
    k = k.transpose(1, 0, 2)[None]
    v = v.transpose(1, 0, 2)[None]
    if mask is not None:
        mask = mask[None, None].astype(q.dtype)
    elif causal:
        mask = mx.triu(mx.full((L, L), -mx.inf, dtype=q.dtype), k=1)[None, None]
    y = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0 / math.sqrt(D), mask=mask)
    return y[0].transpose(1, 0, 2)


def maskless_cross_attention(q: mx.array, k: mx.array, v: mx.array) -> mx.array:
    """Reference implementation of the int8 kernel's target semantics.

    ``q [L1, Hq, D]``, ``k/v [L2, Hk, D]``, with ``L2 >= L1``.  No mask.
    GQA is repeated here so the reference matches the kernel interface.
    """
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        raise ValueError("expected [L, H, D] tensors")
    if q.shape[-1] != k.shape[-1] or k.shape != v.shape:
        raise ValueError(f"bad shapes: q={q.shape}, k={k.shape}, v={v.shape}")
    if k.shape[0] < q.shape[0]:
        raise ValueError("L2 must be >= L1 for cross-attention")
    hq, hk = q.shape[1], k.shape[1]
    if hq % hk:
        raise ValueError(f"Hq {hq} must be a multiple of Hk {hk}")
    if hq != hk:
        rep = hq // hk
        k = mx.repeat(k, rep, axis=1)
        v = mx.repeat(v, rep, axis=1)
    return _sdpa(q, k, v, causal=False)


class Attention(nn.Module):
    use_sage: bool = False

    def __init__(self, hidden: int, heads: int, head_dim: int, *, quant: str = "fp16", eps: float = 1e-6, init: str = "random"):
        super().__init__()
        self.hidden = hidden
        self.heads = heads
        self.head_dim = head_dim
        self.qkv = MegaLinear(hidden, 3 * hidden, quant=quant, init=init)
        self.out = MegaLinear(hidden, hidden, quant=quant, init=init)
        self.q_norm = RMSNorm(head_dim, eps=eps)
        self.k_norm = RMSNorm(head_dim, eps=eps)
        self.quant = quant

    def __call__(self, x: mx.array | None, cos: mx.array, sin: mx.array, text_len: int,
                 qkv_q: mx.array | None = None, qkv_s: mx.array | None = None,
                 out_residual: mx.array | None = None,
                 out_gate: mx.array | None = None,
                 out_gate_selector: int | mx.array | None = None) -> mx.array:
        qkv = self._project_qkv(x, qkv_q, qkv_s)
        q, k, v = self._norm_rope(qkv, cos, sin)
        out = self._text_image(q, k, v, text_len)
        return self._finish(out, out_residual, out_gate, out_gate_selector)

    def _norm_rope(self, qkv: mx.array, cos: mx.array, sin: mx.array):
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        if self.quant == "int8":
            from ..kernels.fused import qk_norm_rope
            q, k = qk_norm_rope(q, k, self.q_norm.weight, self.k_norm.weight, cos, sin)
        else:
            q = apply_rope(self.q_norm(q), cos, sin)
            k = apply_rope(self.k_norm(k), cos, sin)

        return q, k, v

    def _project_qkv(self, x: mx.array | None, qkv_q: mx.array | None = None,
                     qkv_s: mx.array | None = None) -> mx.array:
        if qkv_q is not None:
            qkv = self.qkv.forward_quantized(qkv_q, qkv_s, mpp=True)
        else:
            qkv = self.qkv(x)
        return qkv.reshape(qkv.shape[0], 3, self.heads, self.head_dim)

    def _finish(self, out: mx.array, residual: mx.array | None,
                gate: mx.array | None,
                gate_selector: int | mx.array | None = None) -> mx.array:
        out = out.reshape(out.shape[0], self.hidden)
        if self.quant == "int8":
            from ..kernels.fused import quant_rows
            q, s = quant_rows(out)
            return self.out.forward_quantized(q, s, residual=residual, gate=gate,
                                             mpp=True, gate_selector=gate_selector)
        return self.out(out)

    def _text_image(self, q: mx.array, k: mx.array, v: mx.array, text_len: int) -> mx.array:
        from ..kernels.sage_bridge import sage_attention_lhd
        attend = sage_attention_lhd if self.use_sage else _sdpa
        text_out = (attend(q[:text_len], k[:text_len], v[:text_len],
                           causal=True) if text_len else None)
        img_q = q[text_len:]
        img_out = attend(img_q, k, v, causal=False) if img_q.shape[0] else None
        if text_out is None:
            return img_out
        if img_out is None:
            return text_out
        return mx.concatenate([text_out, img_out], axis=0)

    def cached(self, x: mx.array, cos: mx.array, sin: mx.array, cache: KVLayerCache,
               *, visibility: mx.array | Segments | None = None,
               qkv_q: mx.array | None = None, qkv_s: mx.array | None = None,
               out_residual: mx.array | None = None, out_gate: mx.array | None = None,
               out_gate_selector: int | None = None, mask: mx.array | None = None) -> mx.array:
        """Prefill has a visibility mask; decode overwrites only the target."""
        M = cos.shape[0]
        prefill = visibility is not None
        offset = 0 if prefill else cache.prefix_len
        qkv = self._project_qkv(x, qkv_q, qkv_s)
        if self.use_sage:
            qi, sq, cache.k_i8, cache.k_scale, cache.v = qk_block_store(
                qkv, self.q_norm.weight, self.k_norm.weight, cos, sin,
                offset=offset, previous=(cache.k_i8, cache.k_scale, cache.v) if offset else None)
            args = qi, sq, cache.k_i8, cache.k_scale, cache.v
            if isinstance(visibility, list):
                out = sage_segmented(*args, visibility)
            else:
                out = sage_attention_q8_lhd(*args, row_ends=visibility, k_len=offset + M)
            return self._finish(out, out_residual, out_gate, out_gate_selector)

        q, k, v = self._norm_rope(qkv, cos, sin)
        if prefill:
            cache.k, cache.v = k, v
        else:
            cache.k[offset:offset + M] = k
            cache.v[offset:offset + M] = v

        k, v = cache.k, cache.v
        text_len = cache.prefix_len
        if not prefill:
            out = _sdpa(q, k[:offset + M], v[:offset + M], causal=False)
        elif mask is not None:
            out = _sdpa(q, k, v, causal=False, mask=mask)
        else:
            out = self._text_image(q, k, v, text_len)
        return self._finish(out, out_residual, out_gate, out_gate_selector)
