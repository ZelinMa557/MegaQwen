"""Full-length KV cache for the Qwen-Image-2.1 DiT.

The cache layout is intentionally simple: one tensor per block with shape
``[total_len, heads, head_dim]``.  The first denoising step writes the whole
sequence (prompt + condition + target); later steps overwrite only the target
slice.  Text/condition K/V is step-invariant under ``causal_condition=True``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mlx.core as mx


@dataclass
class KVLayerCache:
    k: mx.array  # [total_len, heads, head_dim], f16 producer cache
    v: mx.array  # [total_len, heads, head_dim], f16
    k_i8: mx.array  # [total_len, heads, head_dim], int8 attention cache
    k_scale: mx.array  # [ceil(total_len/64), heads], f32 block scale
    prefix_len: int
    target_len: int


@dataclass
class KVCache:
    layers: list[KVLayerCache] = field(default_factory=list)
    prefix_len: int = 0
    target_len: int = 0
    cos: mx.array | None = None
    sin: mx.array | None = None

    @property
    def total_len(self) -> int:
        return self.prefix_len + self.target_len

    @classmethod
    def empty(cls, num_layers: int, prefix_len: int, target_len: int,
              heads: int, head_dim: int, dtype: mx.Dtype = mx.float16,
              *, pad_to_block: bool = False) -> "KVCache":
        total = prefix_len + target_len
        alloc = ((total + 63) // 64) * 64 if pad_to_block else total
        layers = [
            KVLayerCache(
                k=mx.zeros((alloc, heads, head_dim), dtype=dtype),
                v=mx.zeros((alloc, heads, head_dim), dtype=dtype),
                k_i8=mx.zeros((alloc, heads, head_dim), dtype=mx.int8),
                k_scale=mx.ones(((total + 63) // 64, heads), dtype=mx.float32),
                prefix_len=prefix_len,
                target_len=target_len,
            )
            for _ in range(num_layers)
        ]
        return cls(layers=layers, prefix_len=prefix_len, target_len=target_len)

    def append_layer(self, k: mx.array, v: mx.array) -> None:
        """Prefill helper: fill one layer's full cache (prefix + target)."""
        total = k.shape[0]
        self.layers.append(KVLayerCache(
            k=k, v=v,
            k_i8=mx.zeros(k.shape, dtype=mx.int8),
            k_scale=mx.ones(((total + 63) // 64, k.shape[1]), dtype=mx.float32),
            prefix_len=self.prefix_len, target_len=self.target_len))
