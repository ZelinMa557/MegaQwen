import numpy as np
import mlx.core as mx

from megaqwen.kernels.gemm_mpp import mpp_gemm


def _reference(M, N, K, epilogue):
    rng = np.random.default_rng(0)
    a = rng.integers(-8, 8, (M, K), dtype=np.int8)
    b = rng.integers(-8, 8, (N, K), dtype=np.int8)
    sa = rng.uniform(1e-3, 2e-3, M).astype(np.float32)
    sb = rng.uniform(1e-3, 2e-3, N).astype(np.float32)
    bias = rng.normal(0, 0.01, N).astype(np.float16)
    ref = (a.astype(np.int64) @ b.astype(np.int64).T).astype(np.float32)
    ref = ref * sa[:, None] * sb[None, :] + bias.astype(np.float32)
    kw = {}
    if epilogue:
        r = rng.normal(0, 1, (M, N)).astype(np.float16)
        g = rng.normal(0, 1, (M, N)).astype(np.float16)
        ref = r.astype(np.float32) + np.tanh(g.astype(np.float32)) * ref
        kw = dict(residual=mx.array(r), gate=mx.array(g))
    out = mpp_gemm(mx.array(a), mx.array(b), mx.array(sa), mx.array(sb),
                   mx.array(bias), **kw)
    mx.eval(out)
    return np.array(out).astype(np.float32), ref


def test_mpp_gemm_edge_and_scales():
    out, ref = _reference(300, 128, 512, epilogue=False)
    assert out.shape == (300, 128)
    assert float(np.max(np.abs(out - ref))) < 0.02


def test_mpp_gemm_epilogue_down_shape():
    out, ref = _reference(129, 128, 8192, epilogue=True)
    assert out.shape == (129, 128)
    assert float(np.max(np.abs(out - ref))) < 0.03


def test_mpp_gemm_gate_selector():
    rng = np.random.default_rng(3)
    M, N, K, text_len = 7, 128, 512, 3
    a = mx.array(rng.integers(-8, 8, (M, K), dtype=np.int8))
    b = mx.array(rng.integers(-8, 8, (N, K), dtype=np.int8))
    sa = mx.array(rng.uniform(1e-3, 2e-3, M).astype(np.float32))
    sb = mx.array(rng.uniform(1e-3, 2e-3, N).astype(np.float32))
    r = mx.array(rng.normal(0, 1, (M, N)).astype(np.float16))
    params = mx.array(rng.normal(0, 1, (2, N)).astype(np.float16))
    sel = mx.array([1] * text_len + [0] * (M - text_len), dtype=mx.uint8)
    full = mx.take(params, sel.astype(mx.int32), axis=0)
    base = mpp_gemm(a, b, sa, sb, residual=r, gate=full)
    by_text = mpp_gemm(a, b, sa, sb, residual=r, gate=params, gate_selector=text_len)
    by_mask = mpp_gemm(a, b, sa, sb, residual=r, gate=params, gate_selector=sel)
    mx.eval(base, by_text, by_mask)
    assert mx.array_equal(base, by_text)
    assert mx.array_equal(base, by_mask)
