import math

import mlx.core as mx
import pytest

from megaqwen.kernels.sage_attention import sage_attention


def _quant_q(x):
    s = (mx.max(mx.abs(x), axis=-1) / 127.0).astype(mx.float32)
    s = mx.where(s == 0, mx.ones_like(s), s)
    return mx.clip(mx.round(x / s[..., None]), -128, 127).astype(mx.int8), s


def _quant_k(x):
    b, h, l, d = x.shape
    nb = (l + 63) // 64
    pad = nb * 64 - l
    xp = mx.pad(x, [(0, 0), (0, 0), (0, pad), (0, 0)])
    xb = xp.reshape(b, h, nb, 64 * d)
    s = (mx.max(mx.abs(xb), axis=-1) / 127.0).astype(mx.float32)
    s = mx.where(s == 0, mx.ones_like(s), s)
    q = mx.clip(mx.round(xb / s[..., None]), -128, 127).astype(mx.int8)
    q = q.reshape(b, h, nb, 64, d).reshape(b, h, -1, d)[:, :, :l]
    return q, s


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("length", [128, 144])
def test_sage_attention_matches_dequant_reference(causal, length):
    mx.random.seed(0)
    b, h, d = 1, 2, 128
    qf = mx.random.normal((b, h, length, d)).astype(mx.float16)
    kf = mx.random.normal((b, h, length, d)).astype(mx.float16)
    v = mx.random.normal((b, h, length, d)).astype(mx.float16)
    q, sq = _quant_q(qf)
    k, skb = _quant_k(kf)
    out = sage_attention(q, k, v, sq, skb, causal=causal)
    mx.eval(out)

    qd = q.astype(mx.float32) * sq[..., None]
    nb = (length + 63) // 64
    kd = k.astype(mx.float32)
    kp = nb * 64 - length
    kd = mx.pad(kd, [(0, 0), (0, 0), (0, kp), (0, 0)])
    kd = (kd.reshape(b, h, nb, 64, d) * skb[..., None, None]).reshape(b, h, nb * 64, d)[:, :, :length]
    scores = mx.matmul(qd, kd.transpose(0, 1, 3, 2)) / math.sqrt(d)
    if causal:
        scores = scores + mx.triu(mx.full((length, length), -1e9), 1)[None, None]
    ref = mx.matmul(mx.softmax(scores, axis=-1), v.astype(mx.float32)).astype(mx.float16)
    mx.eval(ref)
    assert out.shape == ref.shape
    assert float(mx.max(mx.abs(out.astype(mx.float32) - ref.astype(mx.float32)))) < 0.01


def test_sage_causal_q_offset_matches_reference():
    from megaqwen.kernels.sage_bridge import (quantize_q_per_token,
                                               quantize_k_per_block,
                                               sage_attention_q8)

    mx.random.seed(1)
    h, d, lq, lkv, off = 2, 128, 16, 64, 16
    q = mx.random.normal((lq, h, d)).astype(mx.float16)
    k = mx.random.normal((lkv, h, d)).astype(mx.float16)
    v = mx.random.normal((lkv, h, d)).astype(mx.float16)
    qi, sq = quantize_q_per_token(q)
    ki, sk = quantize_k_per_block(k)
    out = sage_attention_q8(qi, sq, ki, sk.T, v, causal=True, q_offset=off)
    mx.eval(out)

    qd = qi.astype(mx.float32) * sq[..., None]
    kd = ki.astype(mx.float32) * sk.T[:, None, :, None]
    kd = kd.reshape(lkv, h, d)
    scores = mx.matmul(qd.transpose(1, 0, 2), kd.transpose(1, 2, 0)) / math.sqrt(d)
    idx = mx.arange(lkv)
    keep = idx[None, :] <= mx.arange(off, off + lq)[:, None]
    scores = mx.where(keep[None], scores, -1e9)
    ref = mx.matmul(mx.softmax(scores, axis=-1), v.transpose(1, 0, 2)).transpose(1, 0, 2)
    mx.eval(ref)
    assert float(mx.max(mx.abs(out.astype(mx.float32) - ref.astype(mx.float32)))) < 0.01


def _adapter_path(qi, sq, ki, sk, v, *, causal=False, q_offset=0, k_len=None):
    """The former [L,H,D] -> [1,H,L,D] transpose/contiguous implementation."""
    L = qi.shape[0]
    out = sage_attention(qi.transpose(1, 0, 2)[None],
                         ki.transpose(1, 0, 2)[None],
                         v.transpose(1, 0, 2)[None],
                         sq.transpose(1, 0)[None], sk.transpose(1, 0)[None],
                         causal=causal, q_offset=q_offset, k_len=k_len)
    return out[0].transpose(1, 0, 2)[:L]


@pytest.mark.parametrize("lq,lkv,causal,off", [
    (144, 192, False, 0), (144, 192, True, 0), (130, 192, True, 32),
    (96, 128, True, 0), (64, 64, False, 0),
])
def test_sage_q8_lhd_is_bit_exact_with_adapter(lq, lkv, causal, off):
    """Strided cache-layout kernel must be a lossless replacement."""
    from megaqwen.kernels.sage_bridge import sage_attention_q8

    mx.random.seed(lq + lkv + off)
    h, d = 2, 128
    qi = mx.random.randint(-127, 127, (lq, h, d)).astype(mx.int8)
    sq = (mx.random.uniform(shape=(lq, h)) * 0.008 + 0.004).astype(mx.float32)
    ki = mx.random.randint(-127, 127, (lkv, h, d)).astype(mx.int8)
    sk = (mx.random.uniform(shape=((lkv + 63) // 64, h)) * 0.008 + 0.004).astype(mx.float32)
    v = mx.random.normal((lkv, h, d)).astype(mx.float16)
    ref = _adapter_path(qi, sq, ki, sk, v, causal=causal, q_offset=off, k_len=lkv)
    out = sage_attention_q8(qi, sq, ki, sk, v, causal=causal,
                            q_offset=off, k_len=lkv)
    mx.eval(ref, out)
    assert out.shape == (lq, h, d)
    assert bool(mx.array_equal(ref, out))


def test_sage_q8_lhd_padded_cache_with_k_len():
    """Cache buffers are allocated to a 64-token boundary; k_len is the true length."""
    from megaqwen.kernels.sage_bridge import sage_attention_q8

    mx.random.seed(5)
    h, d, true_len, alloc = 2, 128, 130, 192
    qi = mx.random.randint(-127, 127, (true_len, h, d)).astype(mx.int8)
    sq = (mx.random.uniform(shape=(true_len, h)) * 0.008 + 0.004).astype(mx.float32)
    ki = mx.random.randint(-127, 127, (alloc, h, d)).astype(mx.int8)
    sk = (mx.random.uniform(shape=(alloc // 64, h)) * 0.008 + 0.004).astype(mx.float32)
    v = mx.random.normal((alloc, h, d)).astype(mx.float16)
    ref = _adapter_path(qi, sq, ki, sk, v, k_len=true_len)
    out = sage_attention_q8(qi, sq, ki, sk, v, k_len=true_len)
    mx.eval(ref, out)
    assert bool(mx.array_equal(ref, out))


def test_sage_attention_accepts_padded_kv_with_true_length():
    from megaqwen.kernels.sage_attention import sage_attention

    mx.random.seed(2)
    q = mx.random.normal((1, 2, 70, 128)).astype(mx.float16)
    k = mx.random.normal((1, 2, 70, 128)).astype(mx.float16)
    v = mx.random.normal((1, 2, 70, 128)).astype(mx.float16)
    qi, sq = _quant_q(q)
    ki, skb = _quant_k(k)

    kp = mx.zeros((1, 2, 128, 128), dtype=mx.int8)
    vp = mx.zeros((1, 2, 128, 128), dtype=mx.float16)
    kp[:, :, :70] = ki
    vp[:, :, :70] = v
    ref = sage_attention(qi, ki, v, sq, skb)
    out = sage_attention(qi, kp, vp, sq, skb, k_len=70)
    mx.eval(ref, out)
    assert float(mx.max(mx.abs(out.astype(mx.float32) - ref.astype(mx.float32)))) < 1e-5
