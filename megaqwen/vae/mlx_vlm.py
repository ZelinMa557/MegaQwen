"""Native MLX VAE wrapper (encoder + decoder) from mlx-vlm."""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx

from mlx_vlm.models.qwen_image.weights import load_vae


class MlxVlmVAE:
    def __init__(self, model_dir: str | Path, decoder: str = "nhwc"):
        self.model_dir = str(Path(model_dir).resolve())
        self.vae = load_vae(self.model_dir)
        from .native_decoder import load_native_decoder, load_native_decoder_nhwc
        self.decoder = (load_native_decoder_nhwc(self.model_dir) if decoder == "nhwc"
                        else load_native_decoder(self.model_dir))
        cfg = __import__("json").loads(
            (Path(self.model_dir) / "vae" / "config.json").read_text()
        )
        self.mean = mx.array(cfg["latents_mean"], dtype=mx.float32).reshape(1, -1, 1, 1, 1)
        self.std = mx.array(cfg["latents_std"], dtype=mx.float32).reshape(1, -1, 1, 1, 1)
        self._decode_compiled = {}

    def encode(self, pixels: mx.array) -> mx.array:
        """pixels [B,C,T,H,W] in [-1,1] -> normalized latent [B,64,1,h,w]."""
        mean, _ = self.vae.encode(pixels)
        return (mean.astype(mx.float32) - self.mean) / self.std

    def decode(self, z: mx.array) -> mx.array:
        """z [B,64,H,W] normalized -> [B,H,W,4] in [-1,1]."""
        key = (tuple(z.shape), str(z.dtype))
        fn = self._decode_compiled.get(key)
        if fn is None:
            try:
                fn = mx.compile(self.decoder.decode)
            except Exception:
                return self.decoder.decode(z)
            self._decode_compiled[key] = fn
        return fn(z)


__all__ = ["MlxVlmVAE"]
