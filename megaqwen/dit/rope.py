"""3-axis interleaved RoPE for Qwen-Image-2.1.

Text token ``i`` uses ``(i, i, i)``.  Image token ``(y, x)`` uses
``(text_len, y - (h - h//2), x - (w - w//2))``.  The three axis embeddings are
concatenated along the head dimension (16 + 56 + 56 = 128), and each pair of
channels is treated as (real, imag).
"""

from __future__ import annotations

import mlx.core as mx


def _axis_freqs(dim: int, theta: float) -> mx.array:
    # dim must be even; returns [dim/2]
    return 1.0 / (theta ** (mx.arange(0, dim, 2, dtype=mx.float32) / dim))


def build_rope_cache(
    text_len: int,
    image_h: int,
    image_w: int,
    *,
    axes_dims: tuple[int, int, int] = (16, 56, 56),
    theta: float = 10000.0,
) -> tuple[mx.array, mx.array]:
    """Return ``(cos, sin)`` each ``[text_len + image_h*image_w, sum(axes)/2]`` fp32."""
    if any(d % 2 for d in axes_dims):
        raise ValueError(f"axes_dims must be even, got {axes_dims}")
    n_img = image_h * image_w
    L = text_len

    frame = mx.concatenate([mx.arange(L, dtype=mx.float32),
                            mx.full((n_img,), float(L), dtype=mx.float32)])
    h_idx = mx.arange(-(image_h - image_h // 2), image_h // 2, dtype=mx.float32)
    w_idx = mx.arange(-(image_w - image_w // 2), image_w // 2, dtype=mx.float32)
    height = mx.concatenate([mx.arange(L, dtype=mx.float32),
                             mx.repeat(h_idx, image_w)])
    width = mx.concatenate([mx.arange(L, dtype=mx.float32),
                            mx.tile(w_idx, image_h)])

    freqs = []
    for idx, dim in zip((frame, height, width), axes_dims):
        freqs.append(mx.outer(idx, _axis_freqs(dim, theta)))
    angles = mx.concatenate(freqs, axis=-1)
    return mx.cos(angles), mx.sin(angles)


def apply_rope(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    """Apply interleaved RoPE to ``x [M, H, D]`` with ``cos/sin [M, D/2]``."""
    if x.shape[-1] % 2:
        raise ValueError(f"head dim must be even, got {x.shape[-1]}")
    if cos.shape[0] != x.shape[0] or cos.shape[-1] * 2 != x.shape[-1]:
        raise ValueError(f"bad rope shapes: x={x.shape}, cos={cos.shape}")
    paired = x.astype(mx.float32).reshape(*x.shape[:-1], -1, 2)
    x0, x1 = paired[..., 0], paired[..., 1]
    c = cos[:, None, :]
    s = sin[:, None, :]
    out = mx.stack([x0 * c - x1 * s, x0 * s + x1 * c], axis=-1)
    return out.reshape(x.shape).astype(x.dtype)


def build_rope_cache_layout(
    text_len: int,
    image_blocks: list[tuple[int, int, int]],
    *,
    axes_dims: tuple[int, int, int] = (16, 56, 56),
    theta: float = 10000.0,
) -> tuple[mx.array, mx.array]:
    """RoPE for an interleaved sequence of text and image blocks.

    ``image_blocks`` are ``(start, height, width)`` with ``start`` the sequence
    position of the first image token.  The last block is the target image.
    Text gaps between image blocks are positioned sequentially; each image block
    uses ``frame = position`` and centered height/width coordinates.
    """
    total = image_blocks[-1][0] + image_blocks[-1][1] * image_blocks[-1][2] if image_blocks else text_len
    frame, height, width = [], [], []
    cursor = position = 0
    for start, h, w in image_blocks:
        gap = start - cursor
        if gap > 0:
            positions = list(range(position, position + gap))
            frame.extend(positions)
            height.extend(positions)
            width.extend(positions)
            position += gap
        count = h * w
        frame.extend([position] * count)
        height.extend(
            y for y in range(-(h - h // 2), h // 2) for _ in range(w)
        )
        width.extend(
            x for _ in range(h) for x in range(-(w - w // 2), w // 2)
        )
        cursor = start + count
        position += max(h, w)
    if cursor < total:
        positions = list(range(position, position + total - cursor))
        frame.extend(positions)
        height.extend(positions)
        width.extend(positions)

    def freqs(index: list[int], dim: int) -> mx.array:
        inv = 1.0 / (theta ** (mx.arange(0, dim, 2, dtype=mx.float32) / dim))
        idx = mx.array(index, dtype=mx.float32)
        return idx[:, None] * inv[None, :]

    angles = mx.concatenate(
        [freqs(frame, axes_dims[0]), freqs(height, axes_dims[1]), freqs(width, axes_dims[2])],
        axis=-1,
    )
    return mx.cos(angles), mx.sin(angles)
