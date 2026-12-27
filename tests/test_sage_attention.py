import math

import mlx.core as mx
import pytest

from megaqwen.kernels.sage_attention import sage_attention, sage_attention_q8_lhd, segment_ends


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


@pytest.mark.parametrize("prefix,target", [(64, 64), (83, 131), (191, 33)])
def test_split_decode_matches_contiguous(prefix, target):
    mx.random.seed(prefix)
    length = prefix + target
    split = prefix // 64 * 64
    h = 2
    q = mx.random.randint(-100, 100, (target, h, 128)).astype(mx.int8)
    sq = mx.random.uniform(0.01, 0.02, (target, h))
    fixed = (mx.random.randint(-100, 100, (split, h, 128)).astype(mx.int8),
             mx.random.uniform(0.01, 0.02, (split // 64, h)),
             mx.random.normal((split, h, 128)).astype(mx.float16))
    # A partial prefix block is requantized with the target, never split.
    n = length - split
    tail = (mx.random.randint(-100, 100, (n, h, 128)).astype(mx.int8),
            mx.random.uniform(0.01, 0.02, ((n + 63) // 64, h)),
            mx.random.normal((n, h, 128)).astype(mx.float16))
    full = tuple(mx.concatenate(pair) for pair in zip(fixed, tail))
    ref = sage_attention_q8_lhd(q, sq, *full)
    out = sage_attention_q8_lhd(q, sq, *tail, prefix=fixed, k_len=length)
    assert mx.array_equal(out, ref)
    with pytest.raises(ValueError, match="full prefix blocks"):
        sage_attention_q8_lhd(q, sq, *tail, prefix=(fixed[0][1:], *fixed[1:]))


def test_single_prefill_matches_segments_across_tile_boundaries():
    mx.random.seed(22)
    segments = [(0, 3, -1), (3, 67, 0), (67, 72, -1), (72, 152, 1),
                (152, 154, -1), (154, 166, 2), (166, 181, -1), (181, 277, 3)]
    n, h = 277, 2
    q = mx.random.randint(-100, 100, (n, h, 128)).astype(mx.int8)
    k = mx.random.randint(-100, 100, (320, h, 128)).astype(mx.int8)
    sq = mx.random.uniform(0.01, 0.02, (n, h))
    sk = mx.random.uniform(0.01, 0.02, (5, h))
    v = mx.random.normal(k.shape).astype(mx.float16)
    ends = segment_ends(segments)
    assert ends[:5].tolist() == [1, 2, 3, 67, 67]
    out = sage_attention_q8_lhd(q, sq, k, sk, v, k_len=n, row_ends=ends)
    ref = mx.concatenate([
        sage_attention_q8_lhd(q[a:b], sq[a:b], k, sk, v, k_len=b,
                              causal=image_id < 0, q_offset=a)
        for a, b, image_id in segments
    ])
    assert mx.array_equal(out, ref)


def test_finished_row_cannot_see_next_block_with_tiny_scale():
    # The first Q tile mixes text and image. Only the image sees block 2.
    q = mx.zeros((128, 2, 128), mx.int8)
    v = mx.zeros(q.shape, mx.float16)
    v[64:] = 1
    sk = mx.array([[1.0, 1.0], [1e-12, 1e-12]])
    ends = segment_ends([(0, 3, -1), (3, 128, 0)])
    out = sage_attention_q8_lhd(q, mx.ones((128, 2)), q, sk, v, row_ends=ends)
    assert mx.all(out[:3] == 0)
    assert mx.all(out[3:] == 0.5)
