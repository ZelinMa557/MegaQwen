"""Offline DiT quantization: HF/diffusers safetensors -> self-contained int8.

The converter never runs at inference time.  It fuses the projections that share
an activation (q/k/v and gate/up), quantizes each fused weight per output
channel, and writes a single safetensors file plus ``quant.json``.

Layout of the produced file (prefix ``dit.``)::

    dit.blocks.{i}.qkv.weight        int8  [3*H, H]
    dit.blocks.{i}.qkv.scale         f32   [3*H]
    dit.blocks.{i}.attn_out.weight   int8  [H, H]
    dit.blocks.{i}.attn_out.scale    f32   [H]
    dit.blocks.{i}.mlp_gate_up.weight int8 [2*M, H]
    dit.blocks.{i}.mlp_gate_up.scale  f32  [2*M]
    dit.blocks.{i}.mlp_down.weight   int8  [H, M]
    dit.blocks.{i}.mlp_down.scale    f32   [H]
    dit.blocks.{i}.norm_q.weight     f16   [head_dim]
    dit.blocks.{i}.norm_k.weight     f16   [head_dim]
    dit.*                            f16   top-level weights
"""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx

from .safetensors_io import SafeTensorsFile, load_index
from .weights import quantize_per_channel

FORMAT = "megaqwen.dit.v1"

_TOP_LEVEL = (
    "img_in.weight",
    "modulation.1.weight",
    "norm_out.linear.weight",
    "proj_out.weight",
    "time_text_embed.timestep_embedder.linear_1.weight",
    "time_text_embed.timestep_embedder.linear_2.weight",
    "txt_in.in_layer.weight",
    "txt_in.out_layer.weight",
    "txt_in.text_norm.weight",
)


class _Snapshot:
    def __init__(self, transformer_dir: Path):
        self.dir = transformer_dir
        index_path = transformer_dir / "diffusion_pytorch_model.safetensors.index.json"
        if index_path.exists():
            self.weight_map = load_index(index_path)
            self._readers = {
                shard: SafeTensorsFile(transformer_dir / shard)
                for shard in sorted(set(self.weight_map.values()))
            }
        else:
            single = transformer_dir / "diffusion_pytorch_model.safetensors"
            self.weight_map = None
            self._readers = {"": SafeTensorsFile(single)}

    def get(self, name: str) -> mx.array:
        if self.weight_map is None:
            return self._readers[""].get(name)
        shard = self.weight_map[name]
        return self._readers[shard].get(name)

    def close(self) -> None:
        for reader in self._readers.values():
            reader.close()


def _fp16(x: mx.array) -> mx.array:
    return mx.contiguous(x.astype(mx.float16))


def _quantize(name: str, w: mx.array, bits: int) -> dict[str, mx.array]:
    q, s = quantize_per_channel(w, bits=bits)
    return {f"{name}.weight": q, f"{name}.scale": s}


def convert_dit(
    src: str | Path,
    dst: str | Path,
    *,
    bits: int = 8,
) -> dict:
    """Quantize a diffusers Qwen-Image-2.1 transformer directory.

    Args:
        src: model snapshot root (contains ``transformer/``), or the
            ``transformer/`` directory itself.
        dst: output directory; receives ``dit.safetensors`` and ``quant.json``.
        bits: currently only 8.

    Returns:
        The manifest written to ``quant.json``.
    """
    src = Path(src)
    transformer_dir = src / "transformer" if (src / "transformer").is_dir() else src
    dst = Path(dst)
    dst.mkdir(parents=True, exist_ok=True)

    config = json.loads((transformer_dir / "config.json").read_text())
    num_layers = int(config["num_layers"])
    hidden = int(config["num_attention_heads"]) * int(config["attention_head_dim"])
    mlp = hidden * int(config["mlp_ratio"])
    head_dim = int(config["attention_head_dim"])

    snap = _Snapshot(transformer_dir)
    out: dict[str, mx.array] = {}
    try:
        for name in _TOP_LEVEL:
            out[f"dit.{name}"] = _fp16(snap.get(name))

        for i in range(num_layers):
            prefix = f"transformer_blocks.{i}"
            q = snap.get(f"{prefix}.attn.to_q.weight")
            k = snap.get(f"{prefix}.attn.to_k.weight")
            v = snap.get(f"{prefix}.attn.to_v.weight")
            if q.shape != (hidden, hidden) or k.shape != q.shape or v.shape != q.shape:
                raise ValueError(f"block {i}: unexpected qkv shapes {q.shape}, {k.shape}, {v.shape}")
            qkv = mx.concatenate([q, k, v], axis=0)
            out.update(_quantize(f"dit.blocks.{i}.qkv", qkv, bits))

            gate = snap.get(f"{prefix}.img_mlp.gate_layer.weight")
            up = snap.get(f"{prefix}.img_mlp.proj.weight")
            if gate.shape != (mlp, hidden) or up.shape != gate.shape:
                raise ValueError(f"block {i}: unexpected gate/up shapes {gate.shape}, {up.shape}")
            out.update(_quantize(f"dit.blocks.{i}.mlp_gate_up",
                                 mx.concatenate([gate, up], axis=0), bits))

            out.update(_quantize(f"dit.blocks.{i}.attn_out",
                                 snap.get(f"{prefix}.attn.to_out.0.weight"), bits))
            out.update(_quantize(f"dit.blocks.{i}.mlp_down",
                                 snap.get(f"{prefix}.img_mlp.out.weight"), bits))

            for norm in ("norm_q", "norm_k"):
                w = snap.get(f"{prefix}.attn.{norm}.weight")
                if w.shape != (head_dim,):
                    raise ValueError(f"block {i}: bad {norm} shape {w.shape}")
                out[f"dit.blocks.{i}.{norm}.weight"] = _fp16(w)
    finally:
        snap.close()

    mx.save_safetensors(str(dst / "dit.safetensors"), out)
    (dst / "transformer_config.json").write_text(json.dumps(config, indent=2))

    manifest = {
        "format": FORMAT,
        "source": str(src),
        "bits": bits,
        "scheme": "per_channel_symmetric",
        "num_layers": num_layers,
        "hidden": hidden,
        "mlp": mlp,
        "head_dim": head_dim,
        "fused": {
            "qkv": ["attn.to_q", "attn.to_k", "attn.to_v"],
            "gate_up": ["img_mlp.gate_layer", "img_mlp.proj"],
        },
        "tensors": {k: list(v.shape) for k, v in out.items()},
    }
    (dst / "quant.json").write_text(json.dumps(manifest, indent=2))
    return manifest
