"""Offline 8-bit conversion for the Qwen3-VL text tower."""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx

from ..quant.safetensors_io import SafeTensorsFile

LINEARS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)


def _find_prefix(keys: list[str]) -> str:
    candidates = [
        "model.language_model.model.",
        "model.language_model.",
        "language_model.model.",
        "language_model.",
        "model.",
        "",
    ]
    for prefix in candidates:
        if prefix + "embed_tokens.weight" in keys:
            return prefix
    sample = ", ".join(keys[:8])
    raise KeyError(f"cannot find embed_tokens.weight in text encoder; first keys: {sample}")


def convert_text_encoder(
    src: str | Path,
    dst: str | Path,
    *,
    bits: int = 8,
    group_size: int = 64,
) -> None:
    """Stream ``text_encoder/model.safetensors`` into packed 8-bit weights."""
    src = Path(src)
    if (src / "text_encoder").is_dir():
        src = src / "text_encoder"
    dst = Path(dst)
    dst.mkdir(parents=True, exist_ok=True)

    config = json.loads((src / "config.json").read_text())
    text_config = config["text_config"]
    quant = {"bits": bits, "group_size": group_size, "scheme": "mlx_affine"}

    with SafeTensorsFile(src / "model.safetensors") as f:
        prefix = _find_prefix(list(f.keys()))
        out: dict[str, mx.array] = {}
        out["embed_tokens.weight"] = f.get(prefix + "embed_tokens.weight").astype(mx.bfloat16)
        out["norm.weight"] = f.get(prefix + "norm.weight").astype(mx.bfloat16)

        for i in range(int(text_config["num_hidden_layers"])):
            base = f"layers.{i}"
            p = f"{prefix}{base}"
            for name in LINEARS:
                w = f.get(f"{p}.{name}.weight")
                q, s, b = mx.quantize(w, group_size=group_size, bits=bits)
                out[f"layers.{i}.{name}.weight"] = q
                out[f"layers.{i}.{name}.scales"] = s
                out[f"layers.{i}.{name}.biases"] = b
            for norm in ("self_attn.q_norm", "self_attn.k_norm", "input_layernorm",
                         "post_attention_layernorm"):
                out[f"layers.{i}.{norm}.weight"] = f.get(f"{p}.{norm}.weight").astype(mx.bfloat16)

    mx.save_safetensors(str(dst / "text_encoder.safetensors"), out)
    (dst / "text_config.json").write_text(json.dumps(text_config, indent=2))
    (dst / "quant.json").write_text(json.dumps(quant, indent=2))
