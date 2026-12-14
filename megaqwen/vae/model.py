"""VAE wrapper: latent un-normalization + decoder."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

from .decoder import VAEDecoder


class QwenImage21VAE(nn.Module):
    def __init__(self, decoder: VAEDecoder, latents_mean: mx.array, latents_std: mx.array):
        super().__init__()
        self.decoder = decoder
        self.latents_mean = latents_mean.reshape(1, -1, 1, 1).astype(mx.float32)
        self.latents_std = latents_std.reshape(1, -1, 1, 1).astype(mx.float32)

    def decode(self, z: mx.array) -> mx.array:
        """``z [B,C,H,W]`` normalized latent -> ``[B,4,H*16,W*16]`` in [-1,1]."""
        return self.decoder(z * self.latents_std + self.latents_mean)
