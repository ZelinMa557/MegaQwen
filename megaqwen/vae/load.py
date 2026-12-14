"""Load the diffusers Qwen-Image-2.1 VAE decoder into MLX."""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx

from ..quant.safetensors_io import SafeTensorsFile
from .decoder import VAEDecoder
from .model import QwenImage21VAE


def _conv(module, f, prefix: str) -> None:
    module.weight = f.get(f"{prefix}.weight").transpose(0, 2, 3, 1)
    if getattr(module, "bias", None) is not None:
        module.bias = f.get(f"{prefix}.bias")


def _gamma(module, f, prefix: str) -> None:
    g = f.get(f"{prefix}.gamma")
    module.gamma = g.reshape(1, -1, 1, 1)


def _resblock(block, f, prefix: str) -> None:
    _gamma(block.norm1, f, f"{prefix}.norm1")
    _conv(block.conv1, f, f"{prefix}.conv1")
    _gamma(block.norm2, f, f"{prefix}.norm2")
    _conv(block.conv2, f, f"{prefix}.conv2")
    if block.conv_shortcut is not None:
        _conv(block.conv_shortcut, f, f"{prefix}.conv_shortcut")


def load_vae(model_dir: str | Path) -> QwenImage21VAE:
    model_dir = Path(model_dir)
    cfg = json.loads((model_dir / "vae" / "config.json").read_text())
    dim_mult = tuple(int(x) for x in cfg["dim_mult"])
    decoder = VAEDecoder(
        z_dim=int(cfg["z_dim"]),
        base_dim=int(cfg["decoder_base_dim"]),
        dim_mult=dim_mult,
        num_res_blocks=int(cfg["num_res_blocks"]),
        temperal_upsample=tuple(bool(x) for x in reversed(cfg["temperal_downsample"])),
        out_channels=int(cfg["out_channels"]),
    )

    with SafeTensorsFile(model_dir / "vae" / "diffusion_pytorch_model.safetensors") as f:
        _conv(decoder.post_quant_conv, f, "post_quant_conv")
        _conv(decoder.conv_in, f, "decoder.conv_in")
        _resblock(decoder.mid_block.resnets[0], f, "decoder.mid_block.resnets.0")
        _resblock(decoder.mid_block.resnets[1], f, "decoder.mid_block.resnets.1")
        attn = decoder.mid_block.attentions[0]
        _gamma(attn.norm, f, "decoder.mid_block.attentions.0.norm")
        _conv(attn.to_qkv, f, "decoder.mid_block.attentions.0.to_qkv")
        _conv(attn.proj, f, "decoder.mid_block.attentions.0.proj")
        for i, block in enumerate(decoder.up_blocks):
            p = f"decoder.up_blocks.{i}"
            for j, resnet in enumerate(block.resnets):
                _resblock(resnet, f, f"{p}.resnets.{j}")
            if block.upsampler is not None:
                try:
                    _conv(block.upsampler, f, f"{p}.upsampler.resample.1")
                except KeyError:
                    _conv(block.upsampler, f, f"{p}.upsampler")
        _gamma(decoder.norm_out, f, "decoder.norm_out")
        _conv(decoder.conv_out, f, "decoder.conv_out")

    mean = mx.array(cfg["latents_mean"], dtype=mx.float32)
    std = mx.array(cfg["latents_std"], dtype=mx.float32)
    return QwenImage21VAE(decoder, mean, std)
