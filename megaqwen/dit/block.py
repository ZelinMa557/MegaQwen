"""Single-stream DiT block with the shared modulation tensor."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

from ..kernels.sage_attention import Segments
from .attention import Attention
from .cache import KVLayerCache
from .layers import LayerNormNoAffine, MegaLinear, _silu


def _select_rows(params: mx.array, text_len: int, image_len: int) -> mx.array:
    """``params`` is ``[2, D]``: row 0 = real t, row 1 = t=0 (text/condition)."""
    D = params.shape[-1]
    if not text_len:
        return mx.broadcast_to(params[0:1], (image_len, D))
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

    def cached(self, x: mx.array, modulation: mx.array, cos: mx.array,
               sin: mx.array, cache: KVLayerCache, *, visibility: mx.array | Segments | None = None,
               mask: mx.array | None = None) -> mx.array:
        """Prefill includes the conditioning prefix; decode contains only target rows."""
        prefix_len = cache.prefix_len if visibility is not None else 0
        image_len = cache.target_len
        mod1, mod2 = mx.split(modulation, 2, axis=-1)
        scale1, gate1 = mx.split(mod1, 2, axis=-1)
        scale2, gate2 = mx.split(mod2, 2, axis=-1)
        if self.quant == "int8":
            from ..kernels.fused import ln_mod_quant, swiglu_quant

            q1, sa1 = ln_mod_quant(x, scale1, selector=prefix_len)
            x = self.attn.cached(
                x, cos, sin, cache, visibility=visibility, qkv_q=q1, qkv_s=sa1,
                out_residual=x, out_gate=gate1,
                out_gate_selector=prefix_len, mask=mask)
            q2, sa2 = ln_mod_quant(x, scale2, selector=prefix_len)
            gu = self.mlp_gate_up.forward_quantized(q2, sa2, mpp=True)
            q3, sa3 = swiglu_quant(gu)
            return self.mlp_down.forward_quantized(
                q3, sa3, residual=x, gate=gate2, gate_selector=prefix_len, mpp=True)

        s1 = _select_rows(scale1, prefix_len, image_len)
        g1 = _select_rows(gate1, prefix_len, image_len)
        s2 = _select_rows(scale2, prefix_len, image_len)
        g2 = _select_rows(gate2, prefix_len, image_len)

        h = self.attn.cached(self.norm1(x) * (1.0 + s1), cos, sin, cache,
                             visibility=visibility, mask=mask)
        x = x + mx.tanh(g1) * h
        gu = self.mlp_gate_up(self.norm2(x) * (1.0 + s2))
        gate, up = mx.split(gu, 2, axis=-1)
        return x + mx.tanh(g2) * self.mlp_down(_silu(gate) * up)
