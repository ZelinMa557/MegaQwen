"""Prompt template + tokenizer + text-encoder forward."""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
from transformers import AutoTokenizer

from .qwen3vl import Qwen3VLTextModel

SYS_PROMPT = "Comprehend and analyze the provided prompt."
SYSTEM_PREFIX = f"<|im_start|>system\n{SYS_PROMPT}<|im_end|>\n"
PROMPT_TEMPLATE = SYSTEM_PREFIX + "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
DEFAULT_DROP_IDX = 14
MAX_TEXT_LEN = 1024


class QwenImageTextEncoder:
    def __init__(self, model: Qwen3VLTextModel, tokenizer, drop_idx: int | None = None):
        self.model = model
        self.tokenizer = tokenizer
        self.drop_idx = len(tokenizer(SYSTEM_PREFIX)["input_ids"]) if drop_idx is None else drop_idx

    @classmethod
    def from_pretrained(cls, model_dir: str | Path, *, quant: str = "8bit") -> "QwenImageTextEncoder":
        from .load import load_text_encoder

        model_dir = Path(model_dir)
        model = load_text_encoder(model_dir, quant=quant)
        tokenizer = AutoTokenizer.from_pretrained(str(model_dir / "processor"))
        return cls(model, tokenizer)

    def encode(self, prompt: str) -> mx.array:
        text = PROMPT_TEMPLATE.format(prompt if prompt else " ")
        ids = self.tokenizer(
            text,
            max_length=MAX_TEXT_LEN + self.drop_idx,
            truncation=True,
            return_tensors="np",
        )["input_ids"]
        h = self.model(mx.array(ids, dtype=mx.int32))
        # The released Qwen-Image-2.1 checkpoint consumes the text encoder's
        # final RMSNorm output (mflux's text_mode=True path), not the pre-norm
        # residual stream used by the older Qwen-Image pipeline.
        h = self.model.norm(h)
        return h[0, self.drop_idx :]
