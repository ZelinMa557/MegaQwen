import mlx.core as mx
import pytest

from megaqwen.quant.weights import (
    cosine_similarity,
    dequantize_per_channel,
    max_abs_error,
    quantize_per_channel,
)


def test_per_channel_roundtrip_cosine():
    w = mx.random.normal((128, 512)).astype(mx.float32)
    q, s = quantize_per_channel(w)
    assert q.dtype == mx.int8
    assert q.shape == w.shape
    assert s.dtype == mx.float32
    wq = dequantize_per_channel(q, s)
    assert cosine_similarity(w, wq) > 0.9999
    assert max_abs_error(w, q, s) <= float(mx.max(s)) * 0.5 + 1e-6


def test_zero_row_is_safe():
    w = mx.zeros((8, 64), dtype=mx.float32)
    q, s = quantize_per_channel(w)
    assert float(mx.max(mx.abs(q.astype(mx.float32)))) == 0.0
    assert float(mx.min(s)) == 1.0


def test_rejects_non_2d():
    with pytest.raises(ValueError):
        quantize_per_channel(mx.zeros((2, 3, 4), dtype=mx.float32))
