"""Load the converted Qwen3-VL text tower."""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx

from ..quant.safetensors_io import SafeTensorsFile
from .qwen3vl import Qwen3VLTextModel, TextConfig

LINEARS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)


def load_text_encoder(model_dir: str | Path, *, quant: str = "8bit") -> Qwen3VLTextModel:
    model_dir = Path(model_dir)
    cfg = TextConfig.from_dict(json.loads((model_dir / "text_config.json").read_text()))
    model = Qwen3VLTextModel(cfg, quant=quant)

    with SafeTensorsFile(model_dir / "text_encoder.safetensors") as f:
        model.embed_tokens.weight = f.get("embed_tokens.weight")
        model.norm.weight = f.get("norm.weight")
        for i, layer in enumerate(model.layers):
            p = f"layers.{i}"
            layer.input_layernorm.weight = f.get(f"{p}.input_layernorm.weight")
            layer.post_attention_layernorm.weight = f.get(f"{p}.post_attention_layernorm.weight")
            layer.self_attn.q_norm.weight = f.get(f"{p}.self_attn.q_norm.weight")
            layer.self_attn.k_norm.weight = f.get(f"{p}.self_attn.k_norm.weight")
            for name in LINEARS:
                module = layer
                for part in name.split("."):
                    module = getattr(module, part)
                if quant == "8bit":
                    module.weight = f.get(f"{p}.{name}.weight")
                    module.scales = f.get(f"{p}.{name}.scales")
                    module.biases = f.get(f"{p}.{name}.biases")
                else:
                    # caller is responsible for dequantizing externally
                    raise ValueError("only 8-bit text encoder loading is implemented")
    return model
