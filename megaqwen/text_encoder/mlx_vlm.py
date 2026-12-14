"""Qwen3-VL conditioner backed by mlx-vlm's Qwen-Image-2.1 text encoder.

Uses the upstream ``mlx_vlm`` loader and image processor, so the vision tower,
image-conditioned prompt template, and ``image_pad_mask`` match the reference.
"""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx

from mlx_vlm.models.qwen_image.text_encoder import QwenImageTextEncoder as _Encoder
from mlx_vlm.models.qwen_image.weights import load_text_encoder


class MlxVlmTextEncoder:
    def __init__(self, model_dir: str | Path):
        self.model_dir = str(Path(model_dir).resolve())
        self._encoder = _Encoder(
            model=load_text_encoder(self.model_dir), model_path=self.model_dir
        )

    @property
    def model(self):
        return self._encoder

    @property
    def tokenizer(self):
        return self._encoder.tokenizer

    @property
    def drop_idx(self) -> int:
        return self._encoder.drop_idx

    def encode(self, prompt: str) -> mx.array:
        h = self._encoder.encode(prompt)
        return h[0]  # [L, 4096]

    def encode_edit(self, prompt: str, images) -> tuple[mx.array, mx.array]:
        h, mask = self._encoder.encode_edit(prompt, images)
        return h[0], mask[0]

    def __call__(self, prompt: str) -> mx.array:
        return self.encode(prompt)


__all__ = ["MlxVlmTextEncoder"]
