import json

import mlx.core as mx

from megaqwen.dit.load import load_dit
from megaqwen.dit.model import DiTConfig


def _make_quantized_dir(root):
    root.mkdir()
    cfg = dict(num_layers=1, num_attention_heads=1, attention_head_dim=8, mlp_ratio=2,
               in_channels=4, out_channels=4, context_in_dim=8, axes_dims_rope=(2, 2, 4), eps=1e-6)
    (root / "transformer_config.json").write_text(json.dumps(cfg))
    (root / "quant.json").write_text(json.dumps({"format": "megaqwen.dit.v1", "bits": 8}))

    f16 = lambda shape, seed: mx.random.normal(shape) * 0.02
    q = lambda shape, seed: mx.clip(mx.round(mx.random.normal(shape) * 100), -128, 127).astype(mx.int8)
    s = lambda n: mx.abs(mx.random.normal((n,))) * 0.01 + 1e-3

    arrays = {
        "dit.img_in.weight": f16((8, 4), 0).astype(mx.float16),
        "dit.modulation.1.weight": f16((32, 8), 1).astype(mx.float16),
        "dit.norm_out.linear.weight": f16((8, 8), 2).astype(mx.float16),
        "dit.proj_out.weight": f16((4, 8), 3).astype(mx.float16),
        "dit.time_text_embed.timestep_embedder.linear_1.weight": f16((8, 256), 4).astype(mx.float16),
        "dit.time_text_embed.timestep_embedder.linear_2.weight": f16((8, 8), 5).astype(mx.float16),
        "dit.txt_in.in_layer.weight": f16((8, 8), 6).astype(mx.float16),
        "dit.txt_in.out_layer.weight": f16((8, 8), 7).astype(mx.float16),
        "dit.txt_in.text_norm.weight": f16((8,), 8).astype(mx.float16),
        "dit.blocks.0.qkv.weight": q((24, 8), 9),
        "dit.blocks.0.qkv.scale": s(24),
        "dit.blocks.0.attn_out.weight": q((8, 8), 10),
        "dit.blocks.0.attn_out.scale": s(8),
        "dit.blocks.0.mlp_gate_up.weight": q((32, 8), 11),
        "dit.blocks.0.mlp_gate_up.scale": s(32),
        "dit.blocks.0.mlp_down.weight": q((8, 16), 12),
        "dit.blocks.0.mlp_down.scale": s(8),
        "dit.blocks.0.norm_q.weight": f16((8,), 13).astype(mx.float16),
        "dit.blocks.0.norm_k.weight": f16((8,), 14).astype(mx.float16),
    }
    mx.save_safetensors(str(root / "dit.safetensors"), arrays)
    return cfg


def test_load_int8_assigns_weights(tmp_path):
    root = tmp_path / "model"
    _make_quantized_dir(root)
    cfg = DiTConfig(hidden=8, heads=1, head_dim=8, layers=1, mlp=16,
                    in_channels=4, out_channels=4, context_dim=8, axes_dims=(2, 2, 4))
    model = load_dit(root, quant="int8", config=cfg)
    assert model.blocks[0].attn.qkv.weight.dtype == mx.int8
    assert model.blocks[0].attn.qkv.scale.shape == (24,)


def test_load_fake_int8_and_forward(tmp_path):
    root = tmp_path / "model"
    _make_quantized_dir(root)
    cfg = DiTConfig(hidden=8, heads=1, head_dim=8, layers=1, mlp=16,
                    in_channels=4, out_channels=4, context_dim=8, axes_dims=(2, 2, 4))
    model = load_dit(root, quant="fake-int8", config=cfg)
    img = mx.random.normal((4, 4))
    txt = mx.random.normal((3, 8))
    out = model(img, txt, 0.5, 2, 2)
    mx.eval(out)
    assert out.shape == (4, 4)
    assert bool(mx.all(mx.isfinite(out)))


def test_load_fp16_dequantizes(tmp_path):
    root = tmp_path / "model"
    _make_quantized_dir(root)
    cfg = DiTConfig(hidden=8, heads=1, head_dim=8, layers=1, mlp=16,
                    in_channels=4, out_channels=4, context_dim=8, axes_dims=(2, 2, 4))
    model = load_dit(root, quant="fp16", config=cfg)
    assert model.blocks[0].attn.qkv.weight.dtype == mx.float16
    assert model.blocks[0].attn.qkv.scale is None
