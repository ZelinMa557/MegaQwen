"""Single-stream DiT block with the shared modulation tensor."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

from .attention import Attention
from .layers import LayerNormNoAffine, MegaLinear, _silu


def _select_rows(params: mx.array, text_len: int, image_len: int) -> mx.array:
    """``params`` is ``[2, D]``: row 0 = real t, row 1 = t=0 (text/condition)."""
    D = params.shape[-1]
    return mx.concatenate([
        mx.broadcast_to(params[1:2], (text_len, D)),
        mx.broadcast_to(params[0:1], (image_len, D)),
    ], axis=0)


class Block(nn.Module):
    def __init__(self, hidden: int, heads: int, head_dim: int, mlp: int, *, quant: str = "fp16", eps: float = 1e-6, init: str = "random"):
        super().__init__()
        self.quant = quant
        self.norm1 = LayerNormNoAffine(hidden, eps)
        self.attn = Attention(hidden, heads, head_dim, quant=quant, eps=eps, init=init)
        self.norm2 = LayerNormNoAffine(hidden, eps)
        self.mlp_gate_up = MegaLinear(hidden, 2 * mlp, quant=quant, init=init)
        self.mlp_down = MegaLinear(mlp, hidden, quant=quant, init=init)

    def __call__(
        self,
        x: mx.array,
        modulation: mx.array,
        cos: mx.array,
        sin: mx.array,
        text_len: int,
    ) -> mx.array:
        image_len = x.shape[0] - text_len
        mod1, mod2 = mx.split(modulation, 2, axis=-1)
        scale1, gate1 = mx.split(mod1, 2, axis=-1)
        scale2, gate2 = mx.split(mod2, 2, axis=-1)

        if self.quant == "int8":
            from ..kernels.fused import ln_mod_quant, swiglu_quant

            sel = text_len
            q1, sa1 = ln_mod_quant(x, scale1, selector=sel)
            x = self.attn(None, cos, sin, text_len, qkv_q=q1, qkv_s=sa1,
                          out_residual=x, out_gate=gate1,
                          out_gate_selector=sel)

            q2, sa2 = ln_mod_quant(x, scale2, selector=sel)
            gu = self.mlp_gate_up.forward_quantized(q2, sa2, mpp=True)
            q3, sa3 = swiglu_quant(gu)
            x = self.mlp_down.forward_quantized(q3, sa3, residual=x, gate=gate2,
                                               gate_selector=sel, mpp=True)
            return x
        s1 = _select_rows(scale1, text_len, image_len)
        g1 = _select_rows(gate1, text_len, image_len)
        s2 = _select_rows(scale2, text_len, image_len)
        g2 = _select_rows(gate2, text_len, image_len)

        h = self.attn(self.norm1(x) * (1.0 + s1), cos, sin, text_len)
        x = x + mx.tanh(g1) * h

        gu = self.mlp_gate_up(self.norm2(x) * (1.0 + s2))
        gate, up = mx.split(gu, 2, axis=-1)
        x = x + mx.tanh(g2) * self.mlp_down(_silu(gate) * up)
        return x

    def prefill(self, x: mx.array, modulation: mx.array, cos: mx.array,
                sin: mx.array, text_len: int, cache_k: mx.array,
                cache_v: mx.array, mask: mx.array | None = None,
                target_mask: mx.array | None = None,
                cache_k_i8: mx.array | None = None,
                cache_k_scale: mx.array | None = None,
                cache_k_len: int | None = None,
                segments: list[tuple[int, int, int]] | None = None) -> mx.array:
        """First denoising step: full joint pass, write this block's KV cache."""
        image_len = x.shape[0] - text_len
        mod1, mod2 = mx.split(modulation, 2, axis=-1)
        scale1, gate1 = mx.split(mod1, 2, axis=-1)
        scale2, gate2 = mx.split(mod2, 2, axis=-1)
        if self.quant == "int8":
            from ..kernels.fused import ln_mod_quant, swiglu_quant

            sel = ((1 - target_mask.astype(mx.uint8)) if target_mask is not None
                   else text_len)
            q1, sa1 = ln_mod_quant(x, scale1, selector=sel)
            x, ck, cv = self.attn.prefill(
                x, cos, sin, text_len, qkv_q=q1, qkv_s=sa1,
                cache_k=cache_k, cache_v=cache_v,
                cache_k_i8=cache_k_i8, cache_k_scale=cache_k_scale,
                cache_k_len=cache_k_len, segments=segments,
                out_residual=x, out_gate=gate1,
                out_gate_selector=sel, mask=mask)
            q2, sa2 = ln_mod_quant(x, scale2, selector=sel)
            gu = self.mlp_gate_up.forward_quantized(q2, sa2, mpp=True)
            q3, sa3 = swiglu_quant(gu)
            return self.mlp_down.forward_quantized(
                q3, sa3, residual=x, gate=gate2, gate_selector=sel,
                mpp=True), ck, cv

        if target_mask is not None:
            tgt = target_mask[:, None]
            s1 = mx.where(tgt, scale1[0], scale1[1])
            g1 = mx.where(tgt, gate1[0], gate1[1])
            s2 = mx.where(tgt, scale2[0], scale2[1])
            g2 = mx.where(tgt, gate2[0], gate2[1])
        else:
            s1 = _select_rows(scale1, text_len, image_len)
            g1 = _select_rows(gate1, text_len, image_len)
            s2 = _select_rows(scale2, text_len, image_len)
            g2 = _select_rows(gate2, text_len, image_len)

        h, ck, cv = self.attn.prefill(
            self.norm1(x) * (1.0 + s1), cos, sin, text_len,
            cache_k=cache_k, cache_v=cache_v,
            cache_k_i8=cache_k_i8, cache_k_scale=cache_k_scale,
            cache_k_len=cache_k_len, segments=segments, mask=mask)
        x = x + mx.tanh(g1) * h
        gu = self.mlp_gate_up(self.norm2(x) * (1.0 + s2))
        gate, up = mx.split(gu, 2, axis=-1)
        return x + mx.tanh(g2) * self.mlp_down(_silu(gate) * up), ck, cv

    def decode_target(self, x_img: mx.array, modulation: mx.array, cos: mx.array,
                       sin: mx.array, prefix_len: int, cache_k: mx.array,
                       cache_v: mx.array, k_cache_i8: mx.array | None = None,
                       k_cache_scale: mx.array | None = None,
                       k_cache_len: int | None = None) -> mx.array:
        """Later steps: target-only pass, overwrite the target cache slice."""
        image_len = x_img.shape[0]
        mod1, mod2 = mx.split(modulation, 2, axis=-1)
        scale1, gate1 = mx.split(mod1, 2, axis=-1)
        scale2, gate2 = mx.split(mod2, 2, axis=-1)
        if self.quant == "int8":
            from ..kernels.fused import ln_mod_quant, swiglu_quant

            sel = 0
            q1, sa1 = ln_mod_quant(x_img, scale1, selector=sel)
            x_img, ck, cv = self.attn.decode_target(
                x_img, cache_k, cache_v, prefix_len, cos, sin,
                k_cache_i8=k_cache_i8, k_cache_scale=k_cache_scale,
                k_cache_len=k_cache_len,
                qkv_q=q1, qkv_s=sa1, out_residual=x_img, out_gate=gate1,
                out_gate_selector=sel)
            q2, sa2 = ln_mod_quant(x_img, scale2, selector=sel)
            gu = self.mlp_gate_up.forward_quantized(q2, sa2, mpp=True)
            q3, sa3 = swiglu_quant(gu)
            return self.mlp_down.forward_quantized(
                q3, sa3, residual=x_img, gate=gate2, gate_selector=sel,
                mpp=True), ck, cv

        s1 = mx.broadcast_to(scale1[0:1], (image_len, scale1.shape[-1]))
        g1 = mx.broadcast_to(gate1[0:1], (image_len, gate1.shape[-1]))
        s2 = mx.broadcast_to(scale2[0:1], (image_len, scale2.shape[-1]))
        g2 = mx.broadcast_to(gate2[0:1], (image_len, gate2.shape[-1]))

        h, ck, cv = self.attn.decode_target(
            self.norm1(x_img) * (1.0 + s1), cache_k, cache_v, prefix_len, cos, sin,
            k_cache_i8=k_cache_i8, k_cache_scale=k_cache_scale,
            k_cache_len=k_cache_len)
        x_img = x_img + mx.tanh(g1) * h
        gu = self.mlp_gate_up(self.norm2(x_img) * (1.0 + s2))
        gate, up = mx.split(gu, 2, axis=-1)
        return x_img + mx.tanh(g2) * self.mlp_down(_silu(gate) * up), ck, cv
