import mlx.core as mx
import pytest

from megaqwen.kernels.gemm import int8_gemm
from megaqwen.quant.weights import cosine_similarity


def _random_case(M, N, K, seed=0):
    mx.random.seed(seed)
    a = mx.random.randint(-127, 128, (M, K)).astype(mx.int8)
    b = mx.random.randint(-127, 128, (N, K)).astype(mx.int8)
    sa = mx.abs(mx.random.normal((M,))) * 0.01 + 1e-3
    sb = mx.abs(mx.random.normal((N,))) * 0.01 + 1e-3
    ref = mx.matmul(a.astype(mx.float32) * sa[:, None],
                    (b.astype(mx.float32) * sb[:, None]).T)
    return a, b, sa, sb, ref


@pytest.mark.parametrize("M,N,K", [(128, 256, 512), (256, 512, 1024)])
def test_int8_gemm_matches_dequant_reference(M, N, K):
    a, b, sa, sb, ref = _random_case(M, N, K)
    out = int8_gemm(a, b, sa, sb)
    mx.eval(out)
    assert out.shape == (M, N)
    assert out.dtype == mx.float16
    assert cosine_similarity(out, ref) > 0.9999
    rel = float(mx.max(mx.abs(out.astype(mx.float32) - ref)) / mx.max(mx.abs(ref)))
    assert rel < 2e-3


def test_rejects_bad_shapes():
    a = mx.zeros((128, 500), dtype=mx.int8)
    b = mx.zeros((256, 500), dtype=mx.int8)
    sa = mx.ones((128,), dtype=mx.float32)
    sb = mx.ones((256,), dtype=mx.float32)
    with pytest.raises(ValueError, match="multiple of 512"):
        int8_gemm(a, b, sa, sb)


def test_int8_gemm_epilogue_residual_gate():
    a, b, sa, sb, ref = _random_case(128, 256, 512, seed=3)
    r = mx.random.normal((128, 256)).astype(mx.float16)
    g = mx.random.normal((128, 256)).astype(mx.float16)
    out = int8_gemm(a, b, sa, sb, residual=r, gate=g)
    expected = r.astype(mx.float32) + mx.tanh(g.astype(mx.float32)) * ref
    mx.eval(out, expected)
    assert out.shape == (128, 256)
    assert float(mx.max(mx.abs(out.astype(mx.float32) - expected))) < 0.25
