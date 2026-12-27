import mlx.core as mx
import pytest

from megaqwen.kernels.fused import qk_block_store, qk_norm_rope


def test_qk_cache_matches_norm_rope_and_block_scales():
    mx.random.seed(42)
    m, h, d = 71, 2, 128
    # Strided input must work without writing through an input pointer.
    x = mx.random.normal((m, 4, h, d)).astype(mx.float16)[:, :3]
    w = mx.random.normal((d,))
    theta = mx.random.normal((m, d // 2))
    cos, sin = mx.cos(theta), mx.sin(theta)
    qi, sq, ki, sk, v = qk_block_store(x, w, w, cos, sin)
    q, k = qk_norm_rope(x[:, 0], x[:, 1], w, w, cos, sin)
    assert qi.dtype == ki.dtype == mx.int8
    assert sq.dtype == sk.dtype == mx.float32
    assert mx.array_equal(v[:m], x[:, 2])
    assert mx.all(v[m:] == 0) and mx.all(ki[m:] == 0)
    # Q is quantized before the reference kernel rounds RoPE output to half.
    assert mx.all(mx.abs(qi * sq[..., None] - q) <= sq[..., None] * 0.6)
    padded = mx.pad(k, [(0, 128 - m), (0, 0), (0, 0)]).reshape(2, 64, h, d)
    scales = mx.max(mx.abs(padded.astype(mx.float32)), axis=(1, 3)) / 127
    assert mx.allclose(sk, scales, atol=1e-7)
    assert mx.all(mx.abs(ki[:m] * mx.repeat(sk, 64, axis=0)[:m, :, None] - k)
                  <= mx.repeat(sk, 64, axis=0)[:m, :, None] * 0.501)


@pytest.mark.parametrize("prefix,target", [(0, 65), (64, 64), (83, 4097)])
def test_lazy_decode_preserves_prefix_and_requantizes_shared_block(prefix, target):
    h, d = 2, 128
    w = mx.ones((d,))

    def store(n, value, offset=0, previous=None):
        x = mx.full((n, 3, h, d), value, dtype=mx.float16)
        # A larger target rotation factor forces a scale change at the boundary.
        c = mx.full((n, d // 2), value, dtype=mx.float32)
        return qk_block_store(x, w, w, c, mx.zeros_like(c), offset=offset, previous=previous)

    length = prefix + target
    first = store(length, 1)
    second = store(target, 2, prefix, first[2:])
    third = store(target, 3, prefix, second[2:])
    # No intervening eval/synchronize: dependencies must be visible to MLX.
    mx.eval(third)
    cut = prefix // 64 * 64
    for value, (_, _, k, sk, v) in enumerate((first, second, third), 1):
        assert mx.all(v[:prefix] == 1)
        assert mx.all(v[prefix:length] == value)
        assert mx.all(v[length:] == 0)
        assert mx.all(k[:cut] == 127)
        assert mx.all(k[prefix:length] == 127)
        assert mx.allclose(sk[:cut // 64], mx.ones_like(sk[:cut // 64]) / 127)
        assert mx.allclose(sk[cut // 64:], mx.full(sk[cut // 64:].shape, value / 127))
    if prefix != cut:
        # round(127 / 2) = 64; the next step uses that reconstructed K, not 1.
        assert mx.all(second[2][cut:prefix] == 64)
        assert mx.all(third[2][cut:prefix] == 43)
