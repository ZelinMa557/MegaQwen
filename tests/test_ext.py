import pytest
import mlx.core as mx

pytest.importorskip("megaqwen_ext")


def test_ext_qk_store_matches_kernel():
    import megaqwen_ext
    from megaqwen.kernels.fused import qk_norm_rope

    M, H, D = 6, 2, 128
    qkv = mx.random.normal((M, 3, H, D)).astype(mx.float16)
    wq = mx.ones((D,), dtype=mx.float32)
    wk = mx.ones((D,), dtype=mx.float32)
    cos = mx.random.normal((M, D // 2)).astype(mx.float32)
    sin = mx.random.normal((M, D // 2)).astype(mx.float32)
    ck = mx.zeros((M + 2, H, D), dtype=mx.float16)
    cv = mx.zeros((M + 2, H, D), dtype=mx.float16)
    q, ck2, cv2 = megaqwen_ext.qk_store(qkv, wq, wk, cos, sin, ck, cv, 2)
    qr, kr = qk_norm_rope(qkv[:, 0], qkv[:, 1], wq, wk, cos, sin)
    mx.eval(q, ck2, cv2, qr, kr)
    assert float(mx.max(mx.abs(q - qr))) == 0.0
    assert float(mx.max(mx.abs(ck2[2:] - kr))) == 0.0
    assert float(mx.max(mx.abs(cv2[2:] - qkv[:, 2]))) == 0.0


def test_qk_block_store_outputs_quantized_cache():
    import megaqwen_ext

    m, h, d = 4, 2, 128
    qkv = mx.random.normal((m, 3, h, d)).astype(mx.float16)
    wq = mx.ones((d,), dtype=mx.float32)
    wk = mx.ones((d,), dtype=mx.float32)
    cos = mx.random.normal((m, d // 2)).astype(mx.float32)
    sin = mx.random.normal((m, d // 2)).astype(mx.float32)
    ck = mx.zeros((m, h, d), dtype=mx.int8)
    cks = mx.ones(((m + 63) // 64, h), dtype=mx.float32)
    cv = mx.zeros((m, h, d), dtype=mx.float16)
    qi, sq, ck2, cks2, cv2 = megaqwen_ext.qk_block_store(
        qkv, wq, wk, cos, sin, ck, cks, cv, 0)
    mx.eval(qi, sq, ck2, cks2, cv2)
    assert qi.dtype == mx.int8 and sq.dtype == mx.float32
    assert ck2.dtype == mx.int8 and cks2.shape == (1, h)
    assert float(mx.max(mx.abs(cv2 - qkv[:, 2]))) == 0.0
    assert float(mx.min(cks2)) > 0.0
