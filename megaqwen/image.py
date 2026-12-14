"""Image conversion helpers for the pipeline / server."""

from __future__ import annotations

import io
from pathlib import Path

import mlx.core as mx
import numpy as np
from PIL import Image


def to_uint8(image: mx.array) -> np.ndarray:
    """``[H,W,C]`` in [-1,1] -> uint8 ``[H,W,C]``."""
    x = mx.clip((image.astype(mx.float32) + 1.0) * 0.5, 0.0, 1.0)
    return np.array((x * 255.0).astype(mx.uint8))


def png_bytes(image: mx.array) -> bytes:
    arr = to_uint8(image)
    mode = "RGBA" if arr.shape[-1] == 4 else "RGB"
    buf = io.BytesIO()
    Image.fromarray(arr, mode=mode).save(buf, format="PNG")
    return buf.getvalue()


def save_png(image: mx.array, path: str | Path) -> None:
    Path(path).write_bytes(png_bytes(image))
