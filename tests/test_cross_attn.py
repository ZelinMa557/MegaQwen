import math

import mlx.core as mx
import pytest

from megaqwen.kernels.attention import int8_cross_attention


def _case(Hq, Hk, L1, L2, D=128, seed=0):
    mx.random.seed(seed)
    qf = mx.random.normal((Hq, L1, D))
    kf = mx.random.normal((Hk, L2, D))
    vf = mx.random.normal((Hk, L2, D))

    sq_h = mx.max(mx.abs(qf), axis=-1) / 127.0
    sq_h = mx.where(sq_h == 0, mx.ones_like(sq_h), sq_h)
    qi = mx.clip(mx.round(qf / sq_h[..., None]), -128, 127).astype(mx.int8)
    sq = sq_h.transpose(1, 0)  # [L1,Hq]

    sk_h = mx.max(mx.abs(kf), axis=-1) / 127.0
    sk_h = mx.where(sk_h == 0, mx.ones_like(sk_h), sk_h)
    ki = mx.clip(mx.round(kf / sk_h[..., None]), -128, 127).astype(mx.int8)
    sk = sk_h.transpose(1, 0)  # [L2,Hk]

    mean = mx.mean(vf, axis=1)  # [Hk,D]
    vc = vf - mean[:, None, :]
    sv = mx.max(mx.abs(vc), axis=1) / 127.0
    sv = mx.where(sv == 0, mx.ones_like(sv), sv)
    vi = mx.clip(mx.round(vc / sv[:, None, :]), -128, 127).astype(mx.int8)
    vt = vi.transpose(0, 2, 1)  # [Hk,D,L2]

    # reference in float32
    qd = qi.astype(mx.float32) * sq_h[..., None]
    kd = ki.astype(mx.float32) * sk_h[..., None]
    vd = vi.astype(mx.float32) * sv[:, None, :] + mean[:, None, :]
    group = Hq // Hk
    outs = []
    for h in range(Hq):
        kh = h // group
        s = mx.matmul(qd[h], kd[kh].T) / math.sqrt(D)
        p = mx.softmax(s, axis=-1)
        outs.append(mx.matmul(p, vd[kh]))
    ref = mx.stack(outs, axis=1)  # [L1,Hq,D]
    return qi, ki, vt, sq, sk, sv, mean, ref


@pytest.mark.parametrize("Hq,Hk,L1,L2", [(1, 1, 16, 32), (2, 1, 32, 48), (2, 2, 32, 64)])
def test_int8_cross_attention_matches_reference(Hq, Hk, L1, L2):
    qi, ki, vt, sq, sk, sv, mv, ref = _case(Hq, Hk, L1, L2, seed=L1 + L2)
    out = int8_cross_attention(qi, ki, vt, sq, sk, sv, mv)
    mx.eval(out, ref)
    assert out.shape == (L1, Hq, 128)
    assert out.dtype == mx.float16

    o = out.astype(mx.float32)
    num = float(mx.sum(o * ref))
    den = float(mx.sqrt(mx.sum(o * o) * mx.sum(ref * ref)))
    cos = num / max(den, 1e-12)
    rel = float(mx.max(mx.abs(o - ref)) / mx.max(mx.abs(ref)))
    print(f"Hq={Hq} Hk={Hk} L1={L1} L2={L2} cos={cos:.6f} rel={rel:.4f}")
    assert cos > 0.999
    assert rel < 0.05


def test_cross_attention_rejects_bad_shapes():
    q = mx.zeros((1, 16, 128), dtype=mx.int8)
    k = mx.zeros((1, 16, 128), dtype=mx.int8)
    v = mx.zeros((1, 128, 16), dtype=mx.int8)
    sq = mx.ones((16, 1), dtype=mx.float32)
    sk = mx.ones((16, 1), dtype=mx.float32)
    sv = mx.ones((1, 128), dtype=mx.float32)
    mv = mx.zeros((1, 128), dtype=mx.float32)
    with pytest.raises(ValueError, match="L2"):
        int8_cross_attention(q, k, v, sq, sk, sv, mv)
