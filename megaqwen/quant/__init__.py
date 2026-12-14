"""Quantization package."""

from .weights import (
    cosine_similarity,
    dequantize_per_channel,
    max_abs_error,
    quantize_per_channel,
)

__all__ = [
    "quantize_per_channel",
    "dequantize_per_channel",
    "max_abs_error",
    "cosine_similarity",
]
