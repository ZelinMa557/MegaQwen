"""Core layers for the Qwen-Image-2.1 DiT.

The model is small enough to keep the implementation explicit.  Linear layers
have three modes:

- ``fp16``: ordinary float matmul (baseline / small layers)
- ``fake-int8``: int8 weights + per-token activation quantize-dequantize, using a
  float matmul.  This is for quality evaluation before the Metal kernel exists.
- ``int8``: the real W8A8 Metal TensorOps GEMM (M5+, K multiple of 512).
"""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn

from ..quant.weights import quantize_per_channel


def _silu(x: mx.array) -> mx.array:
    return x * mx.sigmoid(x)


def _gelu_tanh(x: mx.array) -> mx.array:
    return 0.5 * x * (1.0 + mx.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x * x * x)))


class MegaLinear(nn.Module):
    """Linear with optional int8 weights and dynamic per-token activation quant."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        *,
        bias: bool = False,
        quant: str = "fp16",
        weight: mx.array | None = None,
        scale: mx.array | None = None,
        init: str = "random",
    ):
        super().__init__()
        if init not in ("random", "zero"):
            raise ValueError(f"unknown init {init!r}")

        def _default():
            return mx.zeros((out_dim, in_dim)) if init == "zero" else mx.random.normal((out_dim, in_dim)) * 0.02
        if quant not in ("fp16", "fake-int8", "int8"):
            raise ValueError(f"unknown quant mode {quant!r}")
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.quant = quant
        self.use_bias = bias
        self.bias = mx.zeros((out_dim,), dtype=mx.float16) if bias else None

        if quant == "fp16":
            if weight is None:
                weight = _default()
            self.weight = weight.astype(mx.float16)
            self.scale = None
        else:
            if weight is None and init == "zero":
                # avoid materializing a 2x larger fp16 zero matrix for a 7B model
                self.weight = mx.zeros((out_dim, in_dim), dtype=mx.int8)
                self.scale = mx.ones((out_dim,), dtype=mx.float32)
            else:
                if weight is None:
                    weight = _default()
                if weight.dtype == mx.int8:
                    self.weight = weight
                    self.scale = scale.astype(mx.float32) if scale is not None else mx.ones((out_dim,), dtype=mx.float32)
                else:
                    q, s = quantize_per_channel(weight, bits=8)
                    self.weight = q
                    self.scale = s

    def _quant_activation(self, x: mx.array) -> tuple[mx.array, mx.array]:
        xf = x.astype(mx.float32)
        s = mx.max(mx.abs(xf), axis=1) / 127.0
        s = mx.where(s == 0, mx.ones_like(s), s)
        q = mx.clip(mx.round(xf / s[:, None]), -128, 127).astype(mx.int8)
        return q, s.astype(mx.float32)

    def __call__(self, x: mx.array) -> mx.array:
        if self.quant == "fp16":
            y = mx.matmul(x.astype(self.weight.dtype), self.weight.T)
            return y + self.bias if self.use_bias else y

        q, s = self._quant_activation(x)
        if self.quant == "fake-int8":
            xdq = q.astype(mx.float16) * s[:, None].astype(mx.float16)
            wdq = (self.weight.astype(mx.float32) * self.scale[:, None]).astype(mx.float16)
            y = mx.matmul(xdq, wdq.T)
            return y + self.bias if self.use_bias else y

        return self.forward_quantized(q, s, mpp=True)

    def forward_quantized_swiglu(self, q: mx.array, s: mx.array) -> mx.array:
        """Fused int8 gate/up GEMM + silu(gate)*up, interleaved weights."""
        if self.quant != "int8":
            raise ValueError("forward_quantized_swiglu requires quant='int8'")
        if q.shape[1] % 512:
            raise ValueError(f"int8 GEMM needs K % 512 == 0, got {q.shape[1]}")
        from ..kernels.gemm_mpp import mpp_gemm_swiglu
        return mpp_gemm_swiglu(q, self.weight, s, self.scale)

    def forward_quantized(self, q: mx.array, s: mx.array,
                          residual: mx.array | None = None,
                          gate: mx.array | None = None,
                          mpp: bool = False,
                          gate_selector: int | mx.array | None = None) -> mx.array:
        """Run the int8 GEMM on an already-quantized activation.

        With ``residual``/``gate`` the GEMM epilogue writes
        ``residual + tanh(gate) * C`` (both padded to the kernel M tile).
        """
        from ..kernels.gemm import int8_gemm

        if self.quant != "int8":
            raise ValueError("forward_quantized is only valid for quant='int8'")
        M, K = q.shape
        if K % 512:
            raise ValueError(f"int8 GEMM needs K % 512 == 0, got {K}")
        if s.shape != (M,):
            raise ValueError(f"bad activation scale shape {s.shape}")
        if mpp:
            from ..kernels.gemm_mpp import mpp_gemm
            return mpp_gemm(q, self.weight, s, self.scale, self.bias,
                            residual=residual, gate=gate,
                            gate_selector=gate_selector)
        m_pad = ((M + 127) // 128) * 128
        if m_pad != M:
            pad = m_pad - M
            q = mx.concatenate([q, mx.zeros((pad, K), dtype=mx.int8)], axis=0)
            s = mx.concatenate([s, mx.ones((pad,), dtype=mx.float32)], axis=0)
        if residual is not None or gate is not None:
            if residual is None or gate is None:
                raise ValueError("residual and gate must be provided together")
            if gate_selector is not None:
                sel = (mx.arange(M) < gate_selector).astype(mx.uint8) if isinstance(gate_selector, int) else gate_selector
                if isinstance(gate_selector, int):
                    sel = 1 - sel
                gate = mx.take(gate, sel.astype(mx.int32), axis=0)
            if residual.shape != (M, self.out_dim) or gate.shape != (M, self.out_dim):
                raise ValueError(f"bad epilogue shapes: {residual.shape}, {gate.shape}")
            if m_pad != M:
                pad = m_pad - M
                residual = mx.concatenate([residual, mx.zeros((pad, self.out_dim), dtype=mx.float16)], axis=0)
                gate = mx.concatenate([gate, mx.zeros((pad, self.out_dim), dtype=mx.float16)], axis=0)
            y = int8_gemm(q, self.weight, s, self.scale, self.bias,
                          residual=residual, gate=gate)
        else:
            y = int8_gemm(q, self.weight, s, self.scale, self.bias)
        return y[:M]


class LayerNormNoAffine(nn.Module):
    """LayerNorm with fp32 statistics and no learnable affine."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.eps = eps

    def __call__(self, x: mx.array) -> mx.array:
        xf = x.astype(mx.float32)
        mean = mx.mean(xf, axis=-1, keepdims=True)
        var = mx.mean((xf - mean) ** 2, axis=-1, keepdims=True)
        return ((xf - mean) * mx.rsqrt(var + self.eps)).astype(x.dtype)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = mx.ones((dim,), dtype=mx.float32)

    def __call__(self, x: mx.array) -> mx.array:
        xf = x.astype(mx.float32)
        rrms = mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + self.eps)
        return (xf * rrms * self.weight).astype(x.dtype)


class ZeroCenterRMSNorm(nn.Module):
    """Qwen's RMSNorm whose stored weight is ``scale - 1``."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = mx.zeros((dim,), dtype=mx.float32)

    def __call__(self, x: mx.array) -> mx.array:
        xf = x.astype(mx.float32)
        rrms = mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + self.eps)
        return (xf * rrms * (self.weight + 1.0)).astype(x.dtype)
