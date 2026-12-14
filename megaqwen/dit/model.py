"""Qwen-Image-2.1 single-stream DiT."""

from __future__ import annotations

import math
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn

from .block import Block
from .layers import LayerNormNoAffine, MegaLinear, ZeroCenterRMSNorm, _gelu_tanh, _silu
from .rope import build_rope_cache, build_rope_cache_layout


@dataclass
class DiTConfig:
    hidden: int = 4096
    heads: int = 32
    head_dim: int = 128
    layers: int = 32
    mlp: int = 12288
    in_channels: int = 64
    out_channels: int = 64
    context_dim: int = 4096
    axes_dims: tuple[int, int, int] = (16, 56, 56)
    rope_theta: float = 10000.0
    eps: float = 1e-6
    quant: str = "fp16"


def _sinusoidal(timestep: mx.array, dim: int = 256, max_period: float = 10000.0,
                time_factor: float = 1000.0) -> mx.array:
    half = dim // 2
    freqs = mx.exp(-math.log(max_period) * mx.arange(half, dtype=mx.float32) / half)
    args = (timestep.astype(mx.float32) * time_factor).reshape(-1, 1) * freqs[None, :]
    return mx.concatenate([mx.cos(args), mx.sin(args)], axis=-1)


class TimestepEmbedding(nn.Module):
    def __init__(self, hidden: int, init: str = "random"):
        super().__init__()
        self.linear_1 = MegaLinear(256, hidden, quant="fp16", init=init)
        self.linear_2 = MegaLinear(hidden, hidden, quant="fp16", init=init)

    def __call__(self, t: mx.array) -> mx.array:
        return self.linear_2(_silu(self.linear_1(_sinusoidal(t))))


class TextProjection(nn.Module):
    def __init__(self, context_dim: int, hidden: int, eps: float, init: str = "random"):
        super().__init__()
        self.text_norm = ZeroCenterRMSNorm(context_dim, eps)
        self.in_layer = MegaLinear(context_dim, hidden, quant="fp16", init=init)
        self.out_layer = MegaLinear(hidden, hidden, quant="fp16", init=init)

    def __call__(self, x: mx.array) -> mx.array:
        return self.out_layer(_gelu_tanh(self.in_layer(self.text_norm(x))))


class QwenImage21DiT(nn.Module):
    def __init__(self, config: DiTConfig | None = None, init: str = "random"):
        super().__init__()
        self.config = config or DiTConfig()
        c = self.config
        if c.hidden != c.heads * c.head_dim:
            raise ValueError(f"hidden {c.hidden} != heads*head_dim {c.heads * c.head_dim}")
        if sum(c.axes_dims) != c.head_dim:
            raise ValueError(f"sum(axes_dims) {sum(c.axes_dims)} != head_dim {c.head_dim}")
        q = c.quant
        self.img_in = MegaLinear(c.in_channels, c.hidden, quant="fp16", init=init)
        self.txt_in = TextProjection(c.context_dim, c.hidden, c.eps, init=init)
        self.time_embed = TimestepEmbedding(c.hidden, init=init)
        self.modulation = MegaLinear(c.hidden, 4 * c.hidden, quant="fp16", init=init)
        self.blocks = [
            Block(c.hidden, c.heads, c.head_dim, c.mlp, quant=q, eps=c.eps, init=init)
            for _ in range(c.layers)
        ]
        self.norm_out = LayerNormNoAffine(c.hidden, c.eps)
        self.norm_out_linear = MegaLinear(c.hidden, c.hidden, quant="fp16", init=init)
        self.proj_out = MegaLinear(c.hidden, c.out_channels, quant="fp16", init=init)

    def __call__(
        self,
        img_tokens: mx.array,
        txt_feats: mx.array,
        timestep: float | mx.array,
        image_h: int,
        image_w: int,
    ) -> mx.array:
        """``img_tokens [N, in_ch]``, ``txt_feats [L, context]`` -> velocity ``[N, out_ch]``."""
        L = txt_feats.shape[0]
        if img_tokens.shape[0] != image_h * image_w:
            raise ValueError(f"image tokens {img_tokens.shape[0]} != {image_h}*{image_w}")

        t = mx.array([timestep], dtype=mx.float32) if not isinstance(timestep, mx.array) else timestep.reshape(-1)
        temb = self.time_embed(t)
        mod = self.modulation(_silu(temb))
        mod_zero = self.modulation(_silu(self.time_embed(mx.zeros_like(t))))
        modulation = mx.concatenate([mod, mod_zero], axis=0)

        txt = self.txt_in(txt_feats)
        img = self.img_in(img_tokens)
        x = mx.concatenate([txt, img], axis=0)
        cos, sin = build_rope_cache(
            L, image_h, image_w, axes_dims=self.config.axes_dims, theta=self.config.rope_theta
        )
        for block in self.blocks:
            x = block(x, modulation, cos, sin, L)

        x_img = x[L:]
        scale = self.norm_out_linear(_silu(temb))
        x_img = self.norm_out(x_img) * (1.0 + scale)
        return self.proj_out(x_img)

    def _joint_edit_inputs(self, target_tokens: mx.array, txt_feats: mx.array,
                           reference_latents: mx.array,
                           reference_image_shapes: list[tuple[int, int, int]],
                           image_pad_mask: mx.array,
                           target_h: int, target_w: int):
        L = txt_feats.shape[0]
        txt = self.txt_in(txt_feats)
        images = self.img_in(mx.concatenate([reference_latents, target_tokens], axis=0))
        slots = image_pad_mask.astype(mx.bool_).reshape(-1).tolist()
        if len(slots) != L:
            raise ValueError(f'image_pad_mask length {len(slots)} != text {L}')
        pieces, image_ids, blocks, segments = [], [], [], []
        cursor = image_cursor = seq_len = 0
        for image_id, (_, h, w) in enumerate(reference_image_shapes):
            count = h * w
            if count % 4:
                raise ValueError('reference image dimensions must be divisible by 32')
            try:
                start = slots.index(True, cursor)
            except ValueError as exc:
                raise ValueError('missing reference image slots') from exc
            end = start + count // 4
            if end > L or not all(slots[start:end]):
                raise ValueError('reference slots do not match image size')
            if start > cursor:
                n = start - cursor
                pieces.append(txt[cursor:start])
                image_ids.extend([-1] * n)
                segments.append((seq_len, seq_len + n, -1))
                seq_len += n
            pieces.append(images[image_cursor:image_cursor + count])
            image_ids.extend([image_id] * count)
            blocks.append((seq_len, h, w))
            segments.append((seq_len, seq_len + count, image_id))
            seq_len += count
            image_cursor += count
            cursor = end
        if cursor < L:
            n = L - cursor
            pieces.append(txt[cursor:])
            image_ids.extend([-1] * n)
            segments.append((seq_len, seq_len + n, -1))
            seq_len += n
        target_len = target_tokens.shape[0]
        pieces.append(images[image_cursor:])
        image_ids.extend([len(reference_image_shapes)] * target_len)
        blocks.append((seq_len, target_h, target_w))
        segments.append((seq_len, seq_len + target_len, len(reference_image_shapes)))
        h_joint = mx.concatenate(pieces, axis=0)
        ids = mx.array(image_ids, dtype=mx.int32)
        target_mask = ids == len(reference_image_shapes)
        return h_joint, ids, blocks, target_mask, segments

    @staticmethod
    def _block_causal_mask(image_ids: mx.array) -> mx.array:
        idx = mx.arange(image_ids.shape[0])
        causal = idx[:, None] >= idx[None, :]
        same = (image_ids[:, None] == image_ids[None, :]) & (image_ids[:, None] >= 0)
        allowed = causal | same
        return mx.where(allowed, 0.0, -1e9).astype(mx.float16)

    def prefill(self, img_tokens: mx.array, txt_feats: mx.array,
                timestep: float | mx.array, image_h: int, image_w: int,
                reference_latents: mx.array | None = None,
                reference_image_shapes: list[tuple[int, int, int]] | None = None,
                image_pad_mask: mx.array | None = None):
        """First denoising step: full joint pass, return (velocity, KVCache)."""
        from .cache import KVCache

        L = txt_feats.shape[0]
        N = img_tokens.shape[0]
        if N != image_h * image_w:
            raise ValueError(f"image tokens {N} != {image_h}*{image_w}")
        t = mx.array([timestep], dtype=mx.float32) if not isinstance(timestep, mx.array) else timestep.reshape(-1)
        temb = self.time_embed(t)
        mod = self.modulation(_silu(temb))
        mod_zero = self.modulation(_silu(self.time_embed(mx.zeros_like(t))))
        modulation = mx.concatenate([mod, mod_zero], axis=0)

        mask = None
        target_mask = None
        segments = None
        if reference_latents is not None:
            if reference_image_shapes is None or image_pad_mask is None:
                raise ValueError("edit prefill needs reference shapes and image_pad_mask")
            x, ids, blocks, target_mask, segments = self._joint_edit_inputs(
                img_tokens, txt_feats, reference_latents, reference_image_shapes, image_pad_mask,
                image_h, image_w)
            cos, sin = build_rope_cache_layout(
                0, blocks, axes_dims=self.config.axes_dims, theta=self.config.rope_theta)
            mask = self._block_causal_mask(ids)
            prefix_len = x.shape[0] - N
            text_len_for_block = x.shape[0]
        else:
            txt = self.txt_in(txt_feats)
            img = self.img_in(img_tokens)
            x = mx.concatenate([txt, img], axis=0)
            cos, sin = build_rope_cache(
                L, image_h, image_w, axes_dims=self.config.axes_dims, theta=self.config.rope_theta
            )
            prefix_len = L
            text_len_for_block = L
            segments = [(0, L, -1), (L, L + N, 0)]

        cache = KVCache.empty(
            len(self.blocks), prefix_len, N, self.config.heads, self.config.head_dim,
            pad_to_block=any(block.attn.use_sage for block in self.blocks))
        cache.cos = cos[-N:]
        cache.sin = sin[-N:]
        for block, layer in zip(self.blocks, cache.layers):
            x, ck, cv = block.prefill(
                x, modulation, cos, sin, text_len_for_block, layer.k, layer.v,
                mask=mask, target_mask=target_mask,
                cache_k_i8=layer.k_i8, cache_k_scale=layer.k_scale,
                cache_k_len=cache.total_len, segments=segments)
            layer.k, layer.v = ck, cv

        x_img = x[-N:]
        scale = self.norm_out_linear(_silu(temb))
        x_img = self.norm_out(x_img) * (1.0 + scale)
        return self.proj_out(x_img), cache

    def decode(self, img_tokens: mx.array, cache, timestep: float | mx.array,
               image_h: int, image_w: int) -> mx.array:
        """Later denoising steps: target-only pass using the full KV cache."""
        N = img_tokens.shape[0]
        if N != cache.target_len:
            raise ValueError(f"target tokens {N} != cache target {cache.target_len}")
        t = mx.array([timestep], dtype=mx.float32) if not isinstance(timestep, mx.array) else timestep.reshape(-1)
        temb = self.time_embed(t)
        mod = self.modulation(_silu(temb))
        mod_zero = self.modulation(_silu(self.time_embed(mx.zeros_like(t))))
        modulation = mx.concatenate([mod, mod_zero], axis=0)

        img = self.img_in(img_tokens)
        if cache.cos is not None:
            cos_img, sin_img = cache.cos, cache.sin
        else:
            cos, sin = build_rope_cache(
                cache.prefix_len, image_h, image_w,
                axes_dims=self.config.axes_dims, theta=self.config.rope_theta)
            cos_img, sin_img = cos[cache.prefix_len:], sin[cache.prefix_len:]
        for block, layer in zip(self.blocks, cache.layers):
            img, ck, cv = block.decode_target(
                img, modulation, cos_img, sin_img, cache.prefix_len, layer.k, layer.v,
                k_cache_i8=layer.k_i8, k_cache_scale=layer.k_scale,
                k_cache_len=cache.total_len)
            layer.k, layer.v = ck, cv

        scale = self.norm_out_linear(_silu(temb))
        img = self.norm_out(img) * (1.0 + scale)
        return self.proj_out(img)
