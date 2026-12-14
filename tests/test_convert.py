import json

import mlx.core as mx

from megaqwen.quant.convert import convert_dit
from megaqwen.quant.safetensors_io import SafeTensorsFile
from megaqwen.quant.weights import cosine_similarity, dequantize_per_channel


def _bf16(shape, seed):
    mx.random.seed(seed)
    return mx.random.normal(shape).astype(mx.bfloat16)


def _make_snapshot(root, layers=2, hidden=8, mlp=16, head_dim=4, in_channels=3):
    t = root / "transformer"
    t.mkdir(parents=True)
    config = {
        "num_layers": layers,
        "num_attention_heads": hidden // head_dim,
        "attention_head_dim": head_dim,
        "mlp_ratio": mlp // hidden,
    }
    (t / "config.json").write_text(json.dumps(config))

    arrays = {
        "img_in.weight": _bf16((hidden, in_channels), 0),
        "modulation.1.weight": _bf16((4 * hidden, hidden), 1),
        "norm_out.linear.weight": _bf16((hidden, hidden), 2),
        "proj_out.weight": _bf16((in_channels, hidden), 3),
        "time_text_embed.timestep_embedder.linear_1.weight": _bf16((hidden, 256), 4),
        "time_text_embed.timestep_embedder.linear_2.weight": _bf16((hidden, hidden), 5),
        "txt_in.in_layer.weight": _bf16((hidden, hidden), 6),
        "txt_in.out_layer.weight": _bf16((hidden, hidden), 7),
        "txt_in.text_norm.weight": _bf16((hidden,), 8),
    }
    for i in range(layers):
        p = f"transformer_blocks.{i}"
        arrays.update({
            f"{p}.attn.to_q.weight": _bf16((hidden, hidden), 10 + i),
            f"{p}.attn.to_k.weight": _bf16((hidden, hidden), 20 + i),
            f"{p}.attn.to_v.weight": _bf16((hidden, hidden), 30 + i),
            f"{p}.attn.to_out.0.weight": _bf16((hidden, hidden), 40 + i),
            f"{p}.img_mlp.gate_layer.weight": _bf16((mlp, hidden), 50 + i),
            f"{p}.img_mlp.proj.weight": _bf16((mlp, hidden), 60 + i),
            f"{p}.img_mlp.out.weight": _bf16((hidden, mlp), 70 + i),
            f"{p}.attn.norm_q.weight": _bf16((head_dim,), 80 + i),
            f"{p}.attn.norm_k.weight": _bf16((head_dim,), 90 + i),
        })
    mx.save_safetensors(str(t / "diffusion_pytorch_model.safetensors"), arrays)
    return t, arrays, config


def test_convert_dit_fuses_and_quantizes(tmp_path):
    src, arrays, config = _make_snapshot(tmp_path / "snap")
    manifest = convert_dit(tmp_path / "snap", tmp_path / "out")

    assert manifest["format"] == "megaqwen.dit.v1"
    assert manifest["bits"] == 8
    assert manifest["num_layers"] == 2
    assert (tmp_path / "out" / "quant.json").exists()

    with SafeTensorsFile(tmp_path / "out" / "dit.safetensors") as f:
        keys = set(f.keys())
        assert "dit.blocks.0.qkv.weight" in keys
        assert "dit.blocks.0.mlp_gate_up.weight" in keys
        assert "dit.blocks.0.mlp_down.weight" in keys
        assert "dit.img_in.weight" in keys
        assert "dit.blocks.0.qkv.scale" in keys

        qkv = f.get("dit.blocks.0.qkv.weight")
        qkv_scale = f.get("dit.blocks.0.qkv.scale")
        assert qkv.dtype == mx.int8
        assert qkv.shape == (3 * 8, 8)
        ref = mx.concatenate([
            arrays["transformer_blocks.0.attn.to_q.weight"],
            arrays["transformer_blocks.0.attn.to_k.weight"],
            arrays["transformer_blocks.0.attn.to_v.weight"],
        ], axis=0)
        assert cosine_similarity(dequantize_per_channel(qkv, qkv_scale), ref) > 0.999

        gate_up = f.get("dit.blocks.0.mlp_gate_up.weight")
        assert gate_up.shape == (2 * 16, 8)
        assert f.get("dit.blocks.0.mlp_down.weight").shape == (8, 16)
        assert f.get("dit.img_in.weight").dtype == mx.float16
        assert f.get("dit.img_in.weight").shape == (8, 3)
