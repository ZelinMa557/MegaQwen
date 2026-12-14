"""Attention for the T2I path.

Text tokens are causal and only see text.  Image tokens see all text and all
image tokens.  The image branch is the maskless cross-attention that the int8
Metal kernel will implement; for now it runs through MLX SDPA in fp16.
"""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn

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
    # Benchmark switch: direct qk+RoPE cache store via const_cast.
    # Direct const_cast cache store is a benchmark prototype: at 4096 tokens
    # the write is not ordered before SDPA, so production keeps the safe path.
    direct_store: bool = True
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
        M = cos.shape[0]
        if qkv_q is not None:
            qkv = self.qkv.forward_quantized(qkv_q, qkv_s, mpp=True)
        else:
            qkv = self.qkv(x)
        qkv = qkv.reshape(M, 3, self.heads, self.head_dim)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        if self.quant == "int8":
            from ..kernels.fused import qk_norm_rope
            q, k = qk_norm_rope(q, k, self.q_norm.weight, self.k_norm.weight, cos, sin)
        else:
            q = apply_rope(self.q_norm(q), cos, sin)
            k = apply_rope(self.k_norm(k), cos, sin)

        if self.use_sage:
            out = self._sage_text_image(q, k, v, text_len)
        else:
            text_out = _sdpa(q[:text_len], k[:text_len], v[:text_len], causal=True) if text_len else None
            img_q = q[text_len:]
            img_out = _sdpa(img_q, k, v, causal=False) if img_q.shape[0] else None
            if text_out is None:
                out = img_out
            elif img_out is None:
                out = text_out
            else:
                out = mx.concatenate([text_out, img_out], axis=0)
        out = out.reshape(M, self.hidden)
        if self.quant == "int8":
            from ..kernels.fused import quant_rows
            q, s = quant_rows(out)
            return self.out.forward_quantized(
                q, s, residual=out_residual, gate=out_gate, mpp=True,
                gate_selector=out_gate_selector)
        return self.out(out)

    def _project_qkv(self, x: mx.array | None, qkv_q: mx.array | None = None,
                     qkv_s: mx.array | None = None) -> mx.array:
        if qkv_q is not None:
            return self.qkv.forward_quantized(qkv_q, qkv_s, mpp=True)
        return self.qkv(x)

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

    def _sage_text_image(self, q: mx.array, k: mx.array, v: mx.array,
                         text_len: int) -> mx.array:
        from ..kernels.sage_bridge import sage_attention_lhd
        text_out = (sage_attention_lhd(q[:text_len], k[:text_len], v[:text_len],
                                       causal=True) if text_len else None)
        img_q = q[text_len:]
        img_out = sage_attention_lhd(img_q, k, v, causal=False) if img_q.shape[0] else None
        if text_out is None:
            return img_out
        if img_out is None:
            return text_out
        return mx.concatenate([text_out, img_out], axis=0)

    def _sage_cross(self, q: mx.array, k: mx.array, v: mx.array) -> mx.array:
        from ..kernels.sage_bridge import sage_attention_lhd
        return sage_attention_lhd(q, k, v, causal=False)
    def _sage_segments(self, qi: mx.array, sq: mx.array, k_i8: mx.array,
                       sk: mx.array, v: mx.array,
                       segments: list[tuple[int, int, int]]) -> mx.array:
        from ..kernels.sage_bridge import sage_attention_q8
        # All slices below are free views on the [L,H,D] cache layout; the only
        # materialized fine op between segments is the final concatenate.
        if len(segments) == 1:
            start, end, image_id = segments[0]
            nb = (end + 63) // 64
            endp = nb * 64
            return sage_attention_q8(
                qi[start:end], sq[start:end], k_i8[:endp], sk[:nb], v[:endp],
                causal=image_id < 0, q_offset=start, k_len=end)
        outs = []
        for start, end, image_id in segments:
            nb = (end + 63) // 64
            endp = nb * 64
            outs.append(sage_attention_q8(
                qi[start:end], sq[start:end], k_i8[:endp], sk[:nb], v[:endp],
                causal=image_id < 0, q_offset=start, k_len=end))
        return mx.concatenate(outs, axis=0)

    def prefill(self, x: mx.array, cos: mx.array, sin: mx.array, text_len: int,
                *, qkv_q: mx.array | None = None, qkv_s: mx.array | None = None,
                cache_k: mx.array | None = None, cache_v: mx.array | None = None,
                cache_k_i8: mx.array | None = None,
                cache_k_scale: mx.array | None = None,
                cache_k_len: int | None = None,
                segments: list[tuple[int, int, int]] | None = None,
                out_residual: mx.array | None = None,
                out_gate: mx.array | None = None,
                out_gate_selector: int | mx.array | None = None,
                mask: mx.array | None = None) -> tuple[mx.array, mx.array, mx.array]:
        """First denoising step: run the full joint sequence and fill the cache."""
        M = cos.shape[0]
        qkv = self._project_qkv(x, qkv_q, qkv_s).reshape(M, 3, self.heads, self.head_dim)
        if (self.use_sage and cache_k_i8 is not None
                and cache_k_scale is not None
                and (segments is not None or mask is None)):
            try:
                import megaqwen_ext
                from ..kernels.sage_bridge import sage_attention_q8
                qi, sq, cache_k_i8, cache_k_scale, cache_v = megaqwen_ext.qk_block_store(
                    qkv, self.q_norm.weight, self.k_norm.weight, cos, sin,
                    cache_k_i8, cache_k_scale, cache_v, 0)
                if segments:
                    out = self._sage_segments(qi, sq, cache_k_i8, cache_k_scale,
                                              cache_v, segments)
                else:
                    nbt = (text_len + 63) // 64
                    textp = nbt * 64
                    klen = cache_k_len if cache_k_len is not None else cache_k_i8.shape[0]
                    text_out = (sage_attention_q8(qi[:text_len], sq[:text_len],
                                                  cache_k_i8[:textp],
                                                  cache_k_scale[:nbt],
                                                  cache_v[:textp], causal=True,
                                                  k_len=text_len)
                                if text_len else None)
                    img_out = (sage_attention_q8(qi[text_len:], sq[text_len:],
                                                 cache_k_i8, cache_k_scale, cache_v,
                                                 causal=False, k_len=klen)
                               if qi.shape[0] > text_len else None)
                    out = text_out if img_out is None else (
                        img_out if text_out is None else
                        mx.concatenate([text_out, img_out], axis=0))
                return self._finish(out, out_residual, out_gate, out_gate_selector), cache_k, cache_v
            except ImportError:
                pass
        if self.quant == "int8" and self.direct_store and cache_k is not None:
            try:
                import megaqwen_ext
                q, k, v = megaqwen_ext.qk_store(
                    qkv, self.q_norm.weight, self.k_norm.weight,
                    cos, sin, cache_k, cache_v, 0)
            except ImportError:
                from ..kernels.fused import qk_norm_rope
                q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
                q, k = qk_norm_rope(q, k, self.q_norm.weight, self.k_norm.weight, cos, sin)
                cache_k[:] = k
                cache_v[:] = v
        else:
            q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
            if self.quant == "int8":
                from ..kernels.fused import qk_norm_rope
                q, k = qk_norm_rope(q, k, self.q_norm.weight, self.k_norm.weight, cos, sin)
            else:
                q = apply_rope(self.q_norm(q), cos, sin)
                k = apply_rope(self.k_norm(k), cos, sin)
            if cache_k is not None:
                cache_k[:] = k
                cache_v[:] = v

        if mask is not None:
            out = _sdpa(q, k, v, causal=False, mask=mask)
        elif self.use_sage:
            out = self._sage_text_image(q, k, v, text_len)
        else:
            text_out = _sdpa(q[:text_len], k[:text_len], v[:text_len], causal=True) if text_len else None
            img_q = q[text_len:]
            img_out = _sdpa(img_q, k, v, causal=False) if img_q.shape[0] else None
            if text_out is None:
                out = img_out
            elif img_out is None:
                out = text_out
            else:
                out = mx.concatenate([text_out, img_out], axis=0)
        return self._finish(out, out_residual, out_gate, out_gate_selector), k, v

    def decode_target(self, x_img: mx.array, k_cache: mx.array, v_cache: mx.array,
                      prefix_len: int, cos: mx.array, sin: mx.array, *,
                      k_cache_i8: mx.array | None = None,
                      k_cache_scale: mx.array | None = None,
                      k_cache_len: int | None = None,
                      qkv_q: mx.array | None = None, qkv_s: mx.array | None = None,
                      out_residual: mx.array | None = None,
                      out_gate: mx.array | None = None,
                      out_gate_selector: int | mx.array | None = None) -> mx.array:
        """Later steps: compute target Q/K/V, overwrite the target cache slice."""
        M = cos.shape[0]
        qkv = self._project_qkv(x_img, qkv_q, qkv_s).reshape(M, 3, self.heads, self.head_dim)
        if (self.use_sage and k_cache_i8 is not None
                and k_cache_scale is not None):
            try:
                import megaqwen_ext
                from ..kernels.sage_bridge import sage_attention_q8
                qi, sq, k_cache_i8, k_cache_scale, v_cache = megaqwen_ext.qk_block_store(
                    qkv, self.q_norm.weight, self.k_norm.weight, cos, sin,
                    k_cache_i8, k_cache_scale, v_cache, prefix_len)
                klen = k_cache_len if k_cache_len is not None else k_cache_i8.shape[0]
                out = sage_attention_q8(qi, sq, k_cache_i8, k_cache_scale,
                                        v_cache, causal=False, k_len=klen)
                return self._finish(out, out_residual, out_gate, out_gate_selector), k_cache, v_cache
            except ImportError:
                pass
        if self.quant == "int8" and self.direct_store:
            try:
                import megaqwen_ext
                q, k_cache, v_cache = megaqwen_ext.qk_store(
                    qkv, self.q_norm.weight, self.k_norm.weight,
                    cos, sin, k_cache, v_cache, prefix_len)
            except ImportError:
                from ..kernels.fused import qk_norm_rope
                q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
                q, k = qk_norm_rope(q, k, self.q_norm.weight, self.k_norm.weight, cos, sin)
                k_cache[prefix_len:] = k
                v_cache[prefix_len:] = v
        else:
            q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
            if self.quant == "int8":
                from ..kernels.fused import qk_norm_rope
                q, k = qk_norm_rope(q, k, self.q_norm.weight, self.k_norm.weight, cos, sin)
            else:
                q = apply_rope(self.q_norm(q), cos, sin)
                k = apply_rope(self.k_norm(k), cos, sin)
            k_cache[prefix_len:] = k
            v_cache[prefix_len:] = v

        klen = k_cache_len if k_cache_len is not None else k_cache.shape[0]
        out = _sdpa(q, k_cache[:klen], v_cache[:klen], causal=False)
        return self._finish(out, out_residual, out_gate, out_gate_selector), k_cache, v_cache
