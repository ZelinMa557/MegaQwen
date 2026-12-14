"""NHWC-native 2-D VAE decoder.

Same modules/weights as ``decoder.py`` but keeps activations in MLX's native
channels-last layout, avoiding a transpose around every convolution.
"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn


class RMSNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.gamma = mx.ones((dim,), dtype=mx.float32)

    def __call__(self, x: mx.array) -> mx.array:
        xf = x.astype(mx.float32)
        n = xf * mx.rsqrt(mx.sum(xf * xf, axis=-1, keepdims=True) + 1e-12)
        return (n * xf.shape[-1] ** 0.5 * self.gamma).astype(x.dtype)


class ResidualBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.norm1 = RMSNorm(in_dim)
        self.conv1 = nn.Conv2d(in_dim, out_dim, 3, padding=1)
        self.norm2 = RMSNorm(out_dim)
        self.conv2 = nn.Conv2d(out_dim, out_dim, 3, padding=1)
        self.conv_shortcut = nn.Conv2d(in_dim, out_dim, 1) if in_dim != out_dim else None

    def __call__(self, x: mx.array) -> mx.array:
        shortcut = self.conv_shortcut(x) if self.conv_shortcut is not None else x
        h = self.conv1(nn.silu(self.norm1(x)))
        h = self.conv2(nn.silu(self.norm2(h)))
        return h + shortcut


class AttentionBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.norm = RMSNorm(dim)
        self.to_qkv = nn.Conv2d(dim, dim * 3, 1)
        self.proj = nn.Conv2d(dim, dim, 1)

    def __call__(self, x: mx.array) -> mx.array:
        b, h, w, c = x.shape
        qkv = self.to_qkv(self.norm(x)).reshape(b, h * w, 3, c)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        y = mx.fast.scaled_dot_product_attention(
            q[:, None], k[:, None], v[:, None], scale=1.0 / (c ** 0.5)
        )[0]
        y = self.proj(y.reshape(b, h, w, c))
        return x + y


class MidBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.resnets = [ResidualBlock(dim, dim), ResidualBlock(dim, dim)]
        self.attentions = [AttentionBlock(dim)]

    def __call__(self, x: mx.array) -> mx.array:
        return self.resnets[1](self.attentions[0](self.resnets[0](x)))


def _nearest2x(x: mx.array) -> mx.array:
    return mx.repeat(mx.repeat(x, 2, axis=1), 2, axis=2)


def _dup_up(x: mx.array, out_channels: int, factor_t: int) -> mx.array:
    b, h, w, c = x.shape
    repeats = out_channels * 4 * factor_t // c
    x = mx.repeat(x, repeats, axis=-1)
    x = x.reshape(b, h, w, out_channels, factor_t, 2, 2)
    x = x.transpose(0, 3, 4, 1, 5, 2, 6)
    x = x.reshape(b, out_channels, factor_t, 2 * h, 2 * w)
    x = x[:, :, factor_t - 1 :, :, :]
    return x.reshape(b, out_channels, 2 * h, 2 * w)


class ResidualUpBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, num_res_blocks: int,
                 factor_t: int, up_flag: bool):
        super().__init__()
        self.factor_t = factor_t
        self.up_flag = up_flag
        self.out_dim = out_dim
        self.resnets = []
        dim = in_dim
        for _ in range(num_res_blocks + 1):
            self.resnets.append(ResidualBlock(dim, out_dim))
            dim = out_dim
        self.upsampler = nn.Conv2d(out_dim, out_dim, 3, padding=1) if up_flag else None

    def __call__(self, x: mx.array) -> mx.array:
        shortcut = _dup_up(x, self.out_dim, self.factor_t) if self.up_flag else None
        h = x
        for resnet in self.resnets:
            h = resnet(h)
        if self.upsampler is not None:
            h = self.upsampler(_nearest2x(h))
        if shortcut is None:
            return h
        # shortcut is [B,out,2H,2W] -> NHWC
        shortcut = shortcut.transpose(0, 2, 3, 1)
        return h + shortcut


class VAEDecoderNHWC(nn.Module):
    def __init__(self, z_dim: int = 64, base_dim: int = 144,
                 dim_mult: tuple[int, ...] = (1, 2, 4, 8, 8),
                 num_res_blocks: int = 2,
                 temperal_upsample: tuple[bool, ...] = (True, True, True, False),
                 out_channels: int = 4):
        super().__init__()
        dims = [base_dim * dim_mult[-1]] + [base_dim * u for u in reversed(dim_mult)]
        self.post_quant_conv = nn.Conv2d(z_dim, z_dim, 1)
        self.conv_in = nn.Conv2d(z_dim, dims[0], 3, padding=1)
        self.mid_block = MidBlock(dims[0])
        self.up_blocks = []
        last = len(dim_mult) - 1
        for i in range(len(dims) - 1):
            up_flag = i != last
            factor_t = 2 if (up_flag and temperal_upsample[i]) else 1
            self.up_blocks.append(
                ResidualUpBlock(dims[i], dims[i + 1], num_res_blocks,
                                factor_t=factor_t, up_flag=up_flag))
        self.norm_out = RMSNorm(dims[-1])
        self.conv_out = nn.Conv2d(dims[-1], out_channels, 3, padding=1)

    def __call__(self, z: mx.array) -> mx.array:
        x = z.transpose(0, 2, 3, 1)
        x = self.post_quant_conv(x)
        x = self.conv_in(x)
        x = self.mid_block(x)
        for block in self.up_blocks:
            x = block(x)
        x = self.conv_out(nn.silu(self.norm_out(x)))
        x = x.transpose(0, 3, 1, 2)
        return mx.clip(x, -1.0, 1.0)


__all__ = ["VAEDecoderNHWC"]
