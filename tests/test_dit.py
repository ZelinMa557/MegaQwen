import math

import mlx.core as mx

from megaqwen.dit.attention import maskless_cross_attention
from megaqwen.dit.block import Block
from megaqwen.dit.layers import MegaLinear
from megaqwen.dit.model import DiTConfig, QwenImage21DiT
from megaqwen.dit.rope import apply_rope, build_rope_cache


def _tiny_config(**kw):
    base = dict(
        hidden=8, heads=1, head_dim=8, layers=2, mlp=16,
        in_channels=4, out_channels=4, context_dim=8,
        axes_dims=(2, 2, 4), eps=1e-6,
    )
    base.update(kw)
    return DiTConfig(**base)


def test_model_forward_shape_and_finite():
    model = QwenImage21DiT(_tiny_config())
    img = mx.random.normal((4, 4))
    txt = mx.random.normal((3, 8))
    out = model(img, txt, 0.5, image_h=2, image_w=2)
    mx.eval(out)
    assert out.shape == (4, 4)
    assert bool(mx.all(mx.isfinite(out)))


def test_rope_text_zero_and_norm_preserved():
    cos, sin = build_rope_cache(3, 2, 2, axes_dims=(2, 2, 4))
    assert cos.shape == (7, 4) and sin.shape == (7, 4)
    # token 0: all three axes are at position 0 -> angle 0
    assert bool(mx.allclose(cos[0], mx.ones((4,))))
    assert bool(mx.allclose(sin[0], mx.zeros((4,))))

    x = mx.random.normal((7, 2, 8))
    y = apply_rope(x, cos, sin)
    n_x = float(mx.sum(x * x))
    n_y = float(mx.sum(y * y))
    assert abs(n_x - n_y) / max(n_x, 1e-6) < 1e-4


def test_maskless_cross_attention_matches_manual():
    mx.random.seed(0)
    q = mx.random.normal((4, 2, 8))
    k = mx.random.normal((7, 2, 8))
    v = mx.random.normal((7, 2, 8))
    out = maskless_cross_attention(q, k, v)

    # manual [H, L1, L2] softmax
    scores = mx.matmul(q.transpose(1, 0, 2), k.transpose(1, 0, 2).transpose(0, 2, 1)) / math.sqrt(8)
    probs = mx.softmax(scores, axis=-1)
    ref = mx.matmul(probs, v.transpose(1, 0, 2)).transpose(1, 0, 2)
    mx.eval(out, ref)
    assert out.shape == (4, 2, 8)
    assert bool(mx.allclose(out, ref, atol=1e-3))


def test_maskless_cross_attention_gqa():
    mx.random.seed(1)
    q = mx.random.normal((4, 4, 8))
    k = mx.random.normal((7, 2, 8))
    v = mx.random.normal((7, 2, 8))
    out = maskless_cross_attention(q, k, v)

    idx = mx.array([0, 0, 1, 1])
    kk = mx.take(k, idx, axis=1)
    vv = mx.take(v, idx, axis=1)
    ref = maskless_cross_attention(q, kk, vv)
    mx.eval(out, ref)
    assert bool(mx.allclose(out, ref, atol=1e-6))


def test_block_identity_with_zero_weights():
    block = Block(8, 1, 8, 16, quant="fp16")
    for lin in (block.attn.qkv, block.attn.out, block.mlp_gate_up, block.mlp_down):
        lin.weight = mx.zeros_like(lin.weight)

    x = mx.random.normal((7, 8))
    modulation = mx.random.normal((2, 32))
    cos, sin = build_rope_cache(3, 2, 2, axes_dims=(2, 2, 4))
    out = block(x, modulation, cos, sin, text_len=3)
    mx.eval(out)
    assert bool(mx.allclose(out, x, atol=1e-6))


def test_fake_int8_linear_close_to_fp16():
    mx.random.seed(2)
    w = mx.random.normal((16, 8))
    x = mx.random.normal((4, 8))
    fp16 = MegaLinear(8, 16, quant="fp16", weight=w)
    int8 = MegaLinear(8, 16, quant="fake-int8", weight=w)
    a = fp16(x)
    b = int8(x)
    mx.eval(a, b)
    num = float(mx.sum(a * b))
    den = math.sqrt(float(mx.sum(a * a)) * float(mx.sum(b * b)))
    assert num / den > 0.999


def test_kv_cache_prefill_decode_matches_full_forward():
    mx.random.seed(5)
    model = QwenImage21DiT(_tiny_config())
    img = mx.random.normal((4, 4))
    txt = mx.random.normal((3, 8))
    full = model(img, txt, 0.5, image_h=2, image_w=2)
    first, cache = model.prefill(img, txt, 0.5, image_h=2, image_w=2)
    mx.eval(full, first)
    assert first.shape == full.shape
    assert bool(mx.allclose(first, full, atol=1e-5))
    assert len(cache.layers) == 2
    assert cache.total_len == 7 and cache.prefix_len == 3
    assert cache.layers[0].k.shape == (7, 1, 8)

    img2 = mx.random.normal((4, 4))
    full2 = model(img2, txt, 0.7, image_h=2, image_w=2)
    dec = model.decode(img2, cache, 0.7, image_h=2, image_w=2)
    mx.eval(full2, dec)
    assert bool(mx.allclose(dec, full2, atol=1e-5))


def test_edit_prefill_decode_runs_with_reference():
    mx.random.seed(6)
    model = QwenImage21DiT(_tiny_config())
    target = mx.random.normal((4, 4))
    txt = mx.random.normal((5, 8))
    ref = mx.random.normal((4, 4))
    mask = mx.array([False, True, False, False, False])
    first, cache = model.prefill(
        target, txt, 0.5, image_h=2, image_w=2,
        reference_latents=ref,
        reference_image_shapes=[(1, 2, 2)],
        image_pad_mask=mask,
    )
    dec = model.decode(target, cache, 0.7, image_h=2, image_w=2)
    mx.eval(first, dec)
    assert first.shape == (4, 4) and dec.shape == (4, 4)
    assert bool(mx.all(mx.isfinite(first)))
    assert bool(mx.all(mx.isfinite(dec)))
    assert cache.target_len == 4 and cache.prefix_len == 8


def test_w8a8_multi_edit_uses_padded_sage_cache():
    mx.random.seed(7)
    model = QwenImage21DiT(DiTConfig(
        hidden=512, heads=4, layers=1, mlp=1024, context_dim=512, quant="int8",
    ))
    img = mx.random.normal((16, 64))
    txt = mx.random.normal((7, 512))
    refs = mx.random.normal((12, 64))
    mask = mx.array([False, True, False, True, False, True, False])

    model.blocks[0].attn.use_sage = True
    first, cache = model.prefill(
        img, txt, 0.5, 4, 4, reference_latents=refs,
        reference_image_shapes=[(1, 2, 2)] * 3, image_pad_mask=mask,
    )
    assert cache.total_len == 32 and cache.prefix_len == 16
    layer = cache.layers[0]
    assert layer.k_i8.shape == (64, 4, 128)
    initial_v = layer.v
    dec = model.decode(img + 1, cache, 0.3, 4, 4)
    mx.eval(first, dec)
    assert mx.all(mx.isfinite(first)) and mx.all(mx.isfinite(dec))
    assert mx.any(layer.k_i8[:32] != 0)
    assert mx.array_equal(initial_v[:16], layer.v[:16])
    assert not mx.array_equal(initial_v[16:32], layer.v[16:32])
    assert mx.all(layer.v[32:] == 0)
