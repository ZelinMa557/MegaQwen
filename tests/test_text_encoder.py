import json

import mlx.core as mx
import mlx.nn as nn

from megaqwen.quant.safetensors_io import SafeTensorsFile
from megaqwen.text_encoder.convert import convert_text_encoder
from megaqwen.text_encoder.load import load_text_encoder


def _cfg():
    return {
        "hidden_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 8,
        "num_key_value_heads": 4,
        "head_dim": 8,
        "intermediate_size": 128,
        "vocab_size": 128,
        "rms_norm_eps": 1e-6,
        "rope_theta": 5000000.0,
        "max_position_embeddings": 2048,
        "rope_scaling": {"mrope_interleaved": True, "mrope_section": [2, 1, 1], "rope_type": "default"},
    }


def _make_snapshot(root):
    src = root / "text_encoder"
    src.mkdir(parents=True)
    cfg = _cfg()
    (src / "config.json").write_text(json.dumps({"text_config": cfg, "model_type": "qwen3_vl"}))
    bf = lambda shape, seed: (mx.random.normal(shape) * 0.02).astype(mx.bfloat16)
    prefix = "model.language_model."
    arrays = {
        prefix + "embed_tokens.weight": bf((128, 64), 0),
        prefix + "norm.weight": bf((64,), 1),
    }
    for i in range(2):
        p = f"{prefix}layers.{i}"
        arrays.update({
            p + ".self_attn.q_proj.weight": bf((64, 64), 10 + i),
            p + ".self_attn.k_proj.weight": bf((32, 64), 20 + i),
            p + ".self_attn.v_proj.weight": bf((32, 64), 30 + i),
            p + ".self_attn.o_proj.weight": bf((64, 64), 40 + i),
            p + ".self_attn.q_norm.weight": bf((8,), 50 + i),
            p + ".self_attn.k_norm.weight": bf((8,), 60 + i),
            p + ".input_layernorm.weight": bf((64,), 70 + i),
            p + ".post_attention_layernorm.weight": bf((64,), 80 + i),
            p + ".mlp.gate_proj.weight": bf((128, 64), 90 + i),
            p + ".mlp.up_proj.weight": bf((128, 64), 100 + i),
            p + ".mlp.down_proj.weight": bf((64, 128), 110 + i),
        })
    mx.save_safetensors(str(src / "model.safetensors"), arrays)


def test_convert_and_load_text_encoder(tmp_path):
    _make_snapshot(tmp_path / "snap")
    convert_text_encoder(tmp_path / "snap", tmp_path / "out")

    with SafeTensorsFile(tmp_path / "out" / "text_encoder.safetensors") as f:
        keys = set(f.keys())
        assert "embed_tokens.weight" in keys
        assert "layers.0.self_attn.q_proj.weight" in keys
        assert "layers.0.self_attn.q_proj.scales" in keys
        assert "layers.0.self_attn.q_proj.biases" in keys
        assert "layers.1.mlp.down_proj.weight" in keys

    model = load_text_encoder(tmp_path / "out", quant="8bit")
    assert isinstance(model.layers[0].self_attn.q_proj, nn.QuantizedLinear)
    out = model(mx.array([[1, 2, 3, 4, 5]], dtype=mx.int32))
    mx.eval(out)
    assert out.shape == (1, 5, 64)
    assert bool(mx.all(mx.isfinite(out)))
