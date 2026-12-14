"""Single-frame Qwen-Image-2.1 VAE decoder.

The checkpoint's ``QwenImage21CausalConv3d`` is a 2-D convolution specialized to
one frame (it squeezes the temporal axis), so the decoder is a 2-D CNN for our
T2I path.  Temporal upsampling collapses to the spatial/channel rearrange of
``DupUp3D`` with ``first_chunk=True``.
"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn


def _rms_norm(x: mx.array, gamma: mx.array, eps: float = 1e-12) -> mx.array:
    # x [B,C,H,W], gamma [C,1,1]
    xf = x.astype(mx.float32)
    n = xf / mx.sqrt(mx.sum(xf * xf, axis=1, keepdims=True) + eps)
    return (n * xf.shape[1] ** 0.5 * gamma).astype(x.dtype)


class Conv2d(nn.Conv2d):
    """NCHW wrapper around MLX's NHWC Conv2d."""

    def __call__(self, x: mx.array) -> mx.array:
        y = super().__call__(x.transpose(0, 2, 3, 1))
        return y.transpose(0, 3, 1, 2)


class RMSNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.gamma = mx.ones((1, dim, 1, 1), dtype=mx.float32)

    def __call__(self, x: mx.array) -> mx.array:
        return _rms_norm(x, self.gamma)


class ResidualBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.norm1 = RMSNorm(in_dim)
        self.conv1 = Conv2d(in_dim, out_dim, 3, padding=1)
        self.norm2 = RMSNorm(out_dim)
        self.conv2 = Conv2d(out_dim, out_dim, 3, padding=1)
        self.conv_shortcut = Conv2d(in_dim, out_dim, 1) if in_dim != out_dim else None

    def __call__(self, x: mx.array) -> mx.array:
        shortcut = self.conv_shortcut(x) if self.conv_shortcut is not None else x
        h = nn.silu(self.norm1(x))
        h = self.conv1(h)
        h = nn.silu(self.norm2(h))
        h = self.conv2(h)
        return h + shortcut


class AttentionBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.norm = RMSNorm(dim)
        self.to_qkv = Conv2d(dim, dim * 3, 1)
        self.proj = Conv2d(dim, dim, 1)

    def __call__(self, x: mx.array) -> mx.array:
        B, C, H, W = x.shape
        qkv = self.to_qkv(self.norm(x)).reshape(B, 3 * C, H * W).transpose(0, 2, 1)
        q, k, v = mx.split(qkv, 3, axis=-1)
        y = mx.fast.scaled_dot_product_attention(
            q[:, None], k[:, None], v[:, None], scale=1.0 / (C ** 0.5)
        )[0]
        y = self.proj(y.transpose(0, 2, 1).reshape(B, C, H, W))
        return x + y


class MidBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.resnets = [ResidualBlock(dim, dim), ResidualBlock(dim, dim)]
        self.attentions = [AttentionBlock(dim)]

    def __call__(self, x: mx.array) -> mx.array:
        x = self.resnets[0](x)
        x = self.attentions[0](x)
        return self.resnets[1](x)


def _nearest2x(x: mx.array) -> mx.array:
    return mx.repeat(mx.repeat(x, 2, axis=2), 2, axis=3)


def _dup_up(x: mx.array, out_channels: int, factor_t: int) -> mx.array:
    B, C, H, W = x.shape
    repeats = out_channels * 4 * factor_t // C
    x = mx.repeat(x, repeats, axis=1)
    # [B, out, ft, fs, fs, T=1, H, W] -> [B, out, 1, ft, H, fs, W, fs]
    x = x.reshape(B, out_channels, factor_t, 2, 2, 1, H, W)
    x = x.transpose(0, 1, 5, 2, 6, 3, 7, 4)  # [B,out,1,ft,H,2,W,2]
    x = x.reshape(B, out_channels, factor_t, 2 * H, 2 * W)
    x = x[:, :, factor_t - 1 :, :, :]  # first_chunk=True
    return x.reshape(B, out_channels, 2 * H, 2 * W)


class ResidualUpBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, num_res_blocks: int, factor_t: int, up_flag: bool):
        super().__init__()
        self.factor_t = factor_t
        self.up_flag = up_flag
        self.out_dim = out_dim
        self.resnets = []
        dim = in_dim
        for _ in range(num_res_blocks + 1):
            self.resnets.append(ResidualBlock(dim, out_dim))
            dim = out_dim
        self.upsampler = Conv2d(out_dim, out_dim, 3, padding=1) if up_flag else None

    def __call__(self, x: mx.array) -> mx.array:
        shortcut = _dup_up(x, self.out_dim, self.factor_t) if self.up_flag else None
        h = x
        for resnet in self.resnets:
            h = resnet(h)
        if self.upsampler is not None:
            h = self.upsampler(_nearest2x(h))
        return h + shortcut if shortcut is not None else h


class VAEDecoder(nn.Module):
    def __init__(
        self,
        z_dim: int = 64,
        base_dim: int = 144,
        dim_mult: tuple[int, ...] = (1, 2, 4, 8, 8),
        num_res_blocks: int = 2,
        temperal_upsample: tuple[bool, ...] = (True, True, True, False),
        out_channels: int = 4,
    ):
        super().__init__()
        dims = [base_dim * dim_mult[-1]] + [base_dim * u for u in reversed(dim_mult)]
        self.post_quant_conv = Conv2d(z_dim, z_dim, 1)
        self.conv_in = Conv2d(z_dim, dims[0], 3, padding=1)
        self.mid_block = MidBlock(dims[0])
        self.up_blocks = []
        last = len(dim_mult) - 1
        for i in range(len(dims) - 1):
            up_flag = i != last
            factor_t = 2 if (up_flag and temperal_upsample[i]) else 1
            self.up_blocks.append(
                ResidualUpBlock(dims[i], dims[i + 1], num_res_blocks,
                                factor_t=factor_t, up_flag=up_flag)
            )
        self.norm_out = RMSNorm(dims[-1])
        self.conv_out = Conv2d(dims[-1], out_channels, 3, padding=1)

    def __call__(self, z: mx.array) -> mx.array:
        """``z [B,C,H,W]`` latent -> ``[B,out_channels,H*16,W*16]`` in [-1,1]."""
        x = self.post_quant_conv(z)
        x = self.conv_in(x)
        x = self.mid_block(x)
        for block in self.up_blocks:
            x = block(x)
        x = self.conv_out(nn.silu(self.norm_out(x)))
        return mx.clip(x, -1.0, 1.0)
