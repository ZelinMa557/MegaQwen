"""Load a quantized DiT produced by :mod:`megaqwen.quant.convert`."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import mlx.core as mx

from ..quant.safetensors_io import SafeTensorsFile
from ..quant.weights import dequantize_per_channel
from .layers import MegaLinear
from .model import DiTConfig, QwenImage21DiT


def config_from_transformer_json(path: str | Path, *, quant: str = "int8") -> DiTConfig:
    data = json.loads(Path(path).read_text())
    heads = int(data["num_attention_heads"])
    head_dim = int(data["attention_head_dim"])
    hidden = heads * head_dim
    return DiTConfig(
        hidden=hidden,
        heads=heads,
        head_dim=head_dim,
        layers=int(data["num_layers"]),
        mlp=hidden * int(data["mlp_ratio"]),
        in_channels=int(data.get("in_channels", 64)),
        out_channels=int(data.get("out_channels", data.get("in_channels", 64))),
        context_dim=int(data.get("context_in_dim", hidden)),
        axes_dims=tuple(data.get("axes_dims_rope", (16, 56, 56))),
        eps=float(data.get("eps", 1e-6)),
        quant=quant,
    )


def _set_quant(module: MegaLinear, q: mx.array, scale: mx.array, quant: str) -> None:
    if quant == "fp16":
        module.weight = dequantize_per_channel(q, scale).astype(mx.float16)
        module.scale = None
        module.quant = "fp16"
    else:
        module.weight = q
        module.scale = scale.astype(mx.float32)
        module.quant = quant


def load_dit(
    model_dir: str | Path,
    *,
    quant: str = "int8",
    config: DiTConfig | None = None,
) -> QwenImage21DiT:
    """Load ``dit.safetensors`` + ``quant.json`` from a converted directory."""
    model_dir = Path(model_dir)
    if config is None:
        config = config_from_transformer_json(model_dir / "transformer_config.json", quant=quant)
    config = replace(config, quant=quant)
    model = QwenImage21DiT(config, init="zero")

    with SafeTensorsFile(model_dir / "dit.safetensors") as f:
        model.img_in.weight = f.get("dit.img_in.weight").astype(mx.float16)
        model.modulation.weight = f.get("dit.modulation.1.weight").astype(mx.float16)
        model.norm_out_linear.weight = f.get("dit.norm_out.linear.weight").astype(mx.float16)
        model.proj_out.weight = f.get("dit.proj_out.weight").astype(mx.float16)
        model.time_embed.linear_1.weight = f.get("dit.time_text_embed.timestep_embedder.linear_1.weight").astype(mx.float16)
        model.time_embed.linear_2.weight = f.get("dit.time_text_embed.timestep_embedder.linear_2.weight").astype(mx.float16)
        model.txt_in.in_layer.weight = f.get("dit.txt_in.in_layer.weight").astype(mx.float16)
        model.txt_in.out_layer.weight = f.get("dit.txt_in.out_layer.weight").astype(mx.float16)
        model.txt_in.text_norm.weight = f.get("dit.txt_in.text_norm.weight").astype(mx.float32)

        for i, block in enumerate(model.blocks):
            p = f"dit.blocks.{i}"
            for key, module in (
                ("qkv", block.attn.qkv),
                ("attn_out", block.attn.out),
                ("mlp_gate_up", block.mlp_gate_up),
                ("mlp_down", block.mlp_down),
            ):
                _set_quant(module, f.get(f"{p}.{key}.weight"), f.get(f"{p}.{key}.scale"), quant)
            block.attn.q_norm.weight = f.get(f"{p}.norm_q.weight").astype(mx.float32)
            block.attn.k_norm.weight = f.get(f"{p}.norm_k.weight").astype(mx.float32)
    return model
