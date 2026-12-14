import mlx.core as mx

from megaqwen.kernels.fused import ln_mod_quant, quant_rows, swiglu_quant


def _qref(x):
    xf = x.astype(mx.float32)
    s = mx.max(mx.abs(xf), axis=1) / 127.0
    s = mx.where(s == 0, mx.ones_like(s), s)
    q = mx.clip(mx.round(xf / s[:, None]), -128, 127).astype(mx.int8)
    return q, s


def test_ln_mod_quant_matches_reference():
    mx.random.seed(0)
    x = mx.random.normal((4, 4096)).astype(mx.float16)
    scale = (mx.random.normal((4, 4096)) * 0.1).astype(mx.float16)
    q, s = ln_mod_quant(x, scale)
    xf = x.astype(mx.float32)
    mu = mx.mean(xf, axis=1, keepdims=True)
    var = mx.mean((xf - mu) ** 2, axis=1, keepdims=True)
    y = (xf - mu) * mx.rsqrt(var + 1e-6) * (1 + scale.astype(mx.float32))
    qr, sr = _qref(y.astype(mx.float16))
    mx.eval(q, s, qr, sr)
    assert q.shape == qr.shape and s.shape == sr.shape
    assert mx.allclose(s, sr, rtol=1e-3, atol=1e-5)
    # int8 rounding may differ by one at a few elements
    diff = mx.mean((q != qr).astype(mx.float32))
    assert float(diff) < 0.01


def test_swiglu_quant_matches_reference():
    mx.random.seed(1)
    g = mx.random.normal((4, 12288)).astype(mx.float16)
    u = mx.random.normal((4, 12288)).astype(mx.float16)
    q, s = swiglu_quant(g, u)
    y = (g.astype(mx.float32) * mx.sigmoid(g.astype(mx.float32))) * u.astype(mx.float32)
    qr, sr = _qref(y.astype(mx.float16))
    mx.eval(q, s, qr, sr)
    assert mx.allclose(s, sr, rtol=1e-3, atol=1e-5)
    assert float(mx.mean((q != qr).astype(mx.float32))) < 0.01


def test_swiglu_quant_fused_input_matches_reference():
    mx.random.seed(11)
    gu = mx.random.normal((4, 2 * 12288)).astype(mx.float16)
    g, u = gu[:, :12288], gu[:, 12288:]
    q, s = swiglu_quant(gu)
    y = (g.astype(mx.float32) * mx.sigmoid(g.astype(mx.float32))) * u.astype(mx.float32)
    qr, sr = _qref(y.astype(mx.float16))
    mx.eval(q, s, qr, sr)
    assert q.shape == qr.shape
    assert mx.allclose(s, sr, rtol=1e-3, atol=1e-5)
    assert float(mx.mean((q != qr).astype(mx.float32))) < 0.01
    # the legacy two-tensor form still agrees
    q2, s2 = swiglu_quant(g, u)
    assert float(mx.mean((q != q2).astype(mx.float32))) < 0.01


def test_ln_mod_quant_selector_matches_full():
    mx.random.seed(12)
    M, D, text_len = 5, 4096, 2
    x = mx.random.normal((M, D)).astype(mx.float16)
    params = (mx.random.normal((2, D)) * 0.1).astype(mx.float16)
    sel = mx.array([1] * text_len + [0] * (M - text_len), dtype=mx.uint8)
    full = mx.take(params, sel.astype(mx.int32), axis=0)
    q0, s0 = ln_mod_quant(x, full)
    q1, s1 = ln_mod_quant(x, params, selector=sel)
    q2, s2 = ln_mod_quant(x, params, selector=text_len)
    mx.eval(q0, s0, q1, s1, q2, s2)
    assert mx.array_equal(q0, q1) and mx.array_equal(q0, q2)
    assert mx.allclose(s0, s1) and mx.allclose(s0, s2)


def test_quant_rows_matches_reference():
    mx.random.seed(2)
    x = mx.random.normal((4, 4096)).astype(mx.float16)
    q, s = quant_rows(x)
    qr, sr = _qref(x)
    mx.eval(q, s, qr, sr)
    assert mx.allclose(s, sr, rtol=1e-3, atol=1e-5)
    assert float(mx.mean((q != qr).astype(mx.float32))) < 0.01


def test_qk_norm_rope_matches_reference():
    from megaqwen.dit.rope import apply_rope
    from megaqwen.kernels.fused import qk_norm_rope

    mx.random.seed(4)
    M, H, D = 8, 4, 128
    q = mx.random.normal((M, H, D)).astype(mx.float16)
    k = mx.random.normal((M, H, D)).astype(mx.float16)
    wq = (1.0 + mx.random.normal((D,)) * 0.1).astype(mx.float32)
    wk = (1.0 + mx.random.normal((D,)) * 0.1).astype(mx.float32)
    cos = mx.random.normal((M, D // 2)).astype(mx.float32)
    sin = mx.random.normal((M, D // 2)).astype(mx.float32)
    oq, ok = qk_norm_rope(q, k, wq, wk, cos, sin)

    def ref(x, w):
        xf = x.astype(mx.float32)
        rrms = mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + 1e-6)
        return apply_rope((xf * rrms * w).astype(mx.float16), cos, sin)

    rq, rk = ref(q, wq), ref(k, wk)
    mx.eval(oq, ok, rq, rk)
    assert float(mx.max(mx.abs(oq.astype(mx.float32) - rq.astype(mx.float32)))) < 0.01
    assert float(mx.max(mx.abs(ok.astype(mx.float32) - rk.astype(mx.float32)))) < 0.01
