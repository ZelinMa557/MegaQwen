"""Qwen3-VL text tower, text-only, with optional 8-bit weight-only linears.

The architecture mirrors ``mlx_vlm.models.qwen3_vl.language`` (RMSNorm, GQA,
q/k norm, interleaved M-RoPE).  For text-only prompts the three M-RoPE axes carry
the same position, so the model is a standard causal decoder.  We reuse
mlx-vlm's rotary embedding and multimodal RoPE application, but keep the module
tree local so the weights can be streamed and quantized offline.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from mlx_vlm.models.qwen3_vl.language import (
    Qwen3VLRotaryEmbedding,
    apply_multimodal_rotary_pos_emb,
)


@dataclass
class TextConfig:
    hidden_size: int = 4096
    num_hidden_layers: int = 36
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    intermediate_size: int = 12288
    vocab_size: int = 151936
    rms_norm_eps: float = 1e-6
    rope_theta: float = 5_000_000.0
    max_position_embeddings: int = 262144
    rope_scaling: dict[str, Any] | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TextConfig":
        return cls(
            hidden_size=int(data["hidden_size"]),
            num_hidden_layers=int(data["num_hidden_layers"]),
            num_attention_heads=int(data["num_attention_heads"]),
            num_key_value_heads=int(data["num_key_value_heads"]),
            head_dim=int(data.get("head_dim", data["hidden_size"] // data["num_attention_heads"])),
            intermediate_size=int(data["intermediate_size"]),
            vocab_size=int(data["vocab_size"]),
            rms_norm_eps=float(data.get("rms_norm_eps", 1e-6)),
            rope_theta=float(data.get("rope_theta", 5_000_000.0)),
            max_position_embeddings=int(data.get("max_position_embeddings", 262144)),
            rope_scaling=data.get("rope_scaling"),
        )


def _linear(in_dim: int, out_dim: int, quant: str) -> nn.Module:
    if quant == "8bit":
        return nn.QuantizedLinear(in_dim, out_dim, bias=False, group_size=64, bits=8)
    return nn.Linear(in_dim, out_dim, bias=False)


class MLP(nn.Module):
    def __init__(self, cfg: TextConfig, quant: str):
        super().__init__()
        self.gate_proj = _linear(cfg.hidden_size, cfg.intermediate_size, quant)
        self.up_proj = _linear(cfg.hidden_size, cfg.intermediate_size, quant)
        self.down_proj = _linear(cfg.intermediate_size, cfg.hidden_size, quant)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class Attention(nn.Module):
    def __init__(self, cfg: TextConfig, quant: str):
        super().__init__()
        self.n_heads = cfg.num_attention_heads
        self.n_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.scale = 1.0 / math.sqrt(cfg.head_dim)
        self.q_proj = _linear(cfg.hidden_size, self.n_heads * cfg.head_dim, quant)
        self.k_proj = _linear(cfg.hidden_size, self.n_kv_heads * cfg.head_dim, quant)
        self.v_proj = _linear(cfg.hidden_size, self.n_kv_heads * cfg.head_dim, quant)
        self.o_proj = _linear(self.n_heads * cfg.head_dim, cfg.hidden_size, quant)
        self.q_norm = nn.RMSNorm(cfg.head_dim, eps=cfg.rms_norm_eps)
        self.k_norm = nn.RMSNorm(cfg.head_dim, eps=cfg.rms_norm_eps)
        self.rotary_emb = Qwen3VLRotaryEmbedding(
            cfg.head_dim,
            max_position_embeddings=cfg.max_position_embeddings,
            base=cfg.rope_theta,
            rope_scaling=cfg.rope_scaling,
        )

    def __call__(self, x: mx.array, position_ids: mx.array) -> mx.array:
        B, L, _ = x.shape
        q = self.q_proj(x).reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(B, L, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(B, L, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        q = self.q_norm(q)
        k = self.k_norm(k)
        cos, sin = self.rotary_emb(x, position_ids)
        q, k = apply_multimodal_rotary_pos_emb(q, k, cos, sin)
        mask = mx.triu(mx.full((L, L), -mx.inf, dtype=q.dtype), k=1)[None, None]
        y = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        return self.o_proj(y.transpose(0, 2, 1, 3).reshape(B, L, -1))


class DecoderLayer(nn.Module):
    def __init__(self, cfg: TextConfig, quant: str):
        super().__init__()
        self.self_attn = Attention(cfg, quant)
        self.input_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.mlp = MLP(cfg, quant)

    def __call__(self, x: mx.array, position_ids: mx.array) -> mx.array:
        h = x + self.self_attn(self.input_layernorm(x), position_ids)
        return h + self.mlp(self.post_attention_layernorm(h))


class Qwen3VLTextModel(nn.Module):
    """Text-only Qwen3-VL decoder.  Returns the residual stream before final norm."""

    def __init__(self, cfg: TextConfig, quant: str = "8bit"):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = [DecoderLayer(cfg, quant) for _ in range(cfg.num_hidden_layers)]
        self.norm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)

    def __call__(self, input_ids: mx.array) -> mx.array:
        if input_ids.ndim != 2:
            raise ValueError(f"input_ids must be [B,L], got {input_ids.shape}")
        B, L = input_ids.shape
        h = self.embed_tokens(input_ids)
        pos = mx.broadcast_to(mx.arange(L)[None, None, :], (3, B, L))
        for layer in self.layers:
            h = layer(h, pos)
        return h
