"""Minimal T2I pipeline: text encoder -> DiT Euler loop -> VAE decode."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import mlx.core as mx

from .dit.model import QwenImage21DiT
from .sampler import FlowMatchSchedule, base_schedule, euler_step, turbo_schedule
from .server.queue import Job


class MegaQwenPipeline:
    def __init__(
        self,
        dit: QwenImage21DiT,
        encode_text: Callable[[str], mx.array],
        decode_latents: Callable[[mx.array, int, int], mx.array],
        encode_edit: Callable | None = None,
        vae=None,
        *,
        latent_channels: int = 64,
        patch_size: int = 16,
    ):
        self.dit = dit
        self.encode_text = encode_text
        self.decode_latents = decode_latents
        self.encode_edit = encode_edit
        self.vae = vae
        self.latent_channels = latent_channels
        self.patch_size = patch_size

    @classmethod
    def from_pretrained(cls, model_dir: str | Path, *, quant: str = "w8a8",
                        text_quant: str = "8bit", vae_decoder: str = "nhwc") -> "MegaQwenPipeline":
        from .dit.load import load_dit

        model_dir = Path(model_dir)
        qmap = {"w8a8": "int8", "fp16": "fp16", "fake-w8a8": "fake-int8"}
        if quant not in qmap:
            raise ValueError(f"unknown quant mode {quant!r}")
        dit = load_dit(model_dir, quant=qmap[quant])
        if quant == "w8a8":
            for block in dit.blocks:
                block.attn.use_sage = True
        if (model_dir / "text_encoder" / "config.json").exists():
            from .text_encoder.mlx_vlm import MlxVlmTextEncoder
            text = MlxVlmTextEncoder(model_dir)
        else:
            from .text_encoder.encode import QwenImageTextEncoder
            text = QwenImageTextEncoder.from_pretrained(model_dir, quant=text_quant)
        if (model_dir / "vae" / "model.safetensors").exists():
            from .vae.mlx_vlm import MlxVlmVAE
            vae = MlxVlmVAE(model_dir, decoder=vae_decoder)
        else:
            from .vae.load import load_vae
            vae = load_vae(model_dir)

        def decode(latents: mx.array, height: int, width: int) -> mx.array:
            h, w = height // 16, width // 16
            z = latents.reshape(1, h, w, 64).transpose(0, 3, 1, 2)
            return vae.decode(z)[0].transpose(1, 2, 0)  # [H,W,4] in [-1,1]

        return cls(dit, text.encode, decode, encode_edit=getattr(text, "encode_edit", None), vae=vae)

    def _schedule(self, steps: int, seq_len: int) -> FlowMatchSchedule:
        if steps == 8:
            return turbo_schedule()
        return base_schedule(steps, seq_len)

    def generate(
        self,
        prompt: str,
        *,
        height: int = 1024,
        width: int = 1024,
        steps: int = 8,
        seed: int = 0,
        job: Job | None = None,
        use_cache: bool = True,
    ) -> Any:
        if height % self.patch_size or width % self.patch_size:
            raise ValueError(f"height/width must be multiples of {self.patch_size}")
        image_h = height // self.patch_size
        image_w = width // self.patch_size
        seq_len = image_h * image_w

        txt = self.encode_text(prompt)
        latents = mx.random.normal((seq_len, self.latent_channels), key=mx.random.key(seed))
        schedule = self._schedule(steps, seq_len)

        cache = None
        for i in range(schedule.steps):
            if job is not None:
                job.raise_if_cancelled()
                job.progress("denoise", i + 1, schedule.steps)
            sigma = float(schedule.sigmas[i])
            sigma_next = float(schedule.sigmas[i + 1])
            if use_cache and i == 0:
                velocity, cache = self.dit.prefill(latents, txt, sigma, image_h, image_w)
            elif use_cache:
                velocity = self.dit.decode(latents, cache, sigma, image_h, image_w)
            else:
                velocity = self.dit(latents, txt, sigma, image_h, image_w)
            latents = euler_step(latents, velocity, sigma, sigma_next)

        if job is not None:
            job.progress("decode", schedule.steps, schedule.steps)
        return self.decode_latents(latents, height, width)

    def edit(
        self,
        prompt: str,
        images,
        *,
        height: int | None = None,
        width: int | None = None,
        steps: int = 8,
        seed: int = 0,
        output_resolution: int = 1024,
        job: Job | None = None,
    ) -> Any:
        """Image-conditioned editing with one or more reference images."""
        import numpy as np
        from PIL import Image

        if self.encode_edit is None:
            raise RuntimeError("edit requires the native mlx-vlm text/VAE components")
        refs, shapes, ref_latents = [], [], []
        for image in images:
            if isinstance(image, (str, Path)):
                image = Image.open(image)
            image = image.convert("RGBA")
            ratio = image.width / image.height
            rw = max(32, round((output_resolution * output_resolution * ratio) ** 0.5 / 32) * 32)
            rh = max(32, round((output_resolution * output_resolution / ratio) ** 0.5 / 32) * 32)
            image = image.resize((rw, rh), Image.Resampling.LANCZOS)
            refs.append(image)
            pixels = mx.array(np.asarray(image).astype(np.float32) / 127.5 - 1.0)
            pixels = pixels.transpose(2, 0, 1)[None, :, None].astype(mx.float32)
            z = self.vae.encode(pixels)  # [1,64,1,h,w], already normalized
            h, w = z.shape[-2:]
            shapes.append((1, h, w))
            # One DiT token is the channel vector at one (y, x), in raster order.
            ref_latents.append(z[0, :, 0].reshape(self.latent_channels, h * w).T)
        if height is None:
            height = refs[-1].height
        if width is None:
            width = refs[-1].width
        height = height // 32 * 32
        width = width // 32 * 32
        image_h, image_w = height // 16, width // 16
        seq_len = image_h * image_w
        txt, image_pad_mask = self.encode_edit(prompt, refs)
        reference_latents = mx.concatenate(ref_latents, axis=0)
        latents = mx.random.normal((seq_len, self.latent_channels), key=mx.random.key(seed))
        schedule = self._schedule(steps, seq_len)
        cache = None
        for i in range(schedule.steps):
            if job is not None:
                job.raise_if_cancelled()
                job.progress("denoise", i + 1, schedule.steps)
            sigma = float(schedule.sigmas[i])
            sigma_next = float(schedule.sigmas[i + 1])
            if i == 0:
                velocity, cache = self.dit.prefill(
                    latents, txt, sigma, image_h, image_w,
                    reference_latents=reference_latents,
                    reference_image_shapes=shapes,
                    image_pad_mask=image_pad_mask)
            else:
                velocity = self.dit.decode(latents, cache, sigma, image_h, image_w)
            latents = euler_step(latents, velocity, sigma, sigma_next)
        return self.decode_latents(latents, height, width)
