"""Load the decoder half of an mlx-vlm native VAE into our 2-D decoder.

The native file stores MLX ``OHWI`` convolution weights and 1-D gamma values;
our fast T2I decoder uses the same module names, so this is a direct load
(no PyTorch transposes).
"""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx

from .decoder import VAEDecoder
from .model import QwenImage21VAE


def _conv(module, weights, prefix: str) -> None:
    module.weight = weights[f"{prefix}.weight"]
    if getattr(module, "bias", None) is not None:
        module.bias = weights[f"{prefix}.bias"]


def _gamma(module, weights, prefix: str) -> None:
    module.gamma = weights[f"{prefix}.gamma"].reshape(1, -1, 1, 1)


def _resblock(block, weights, prefix: str) -> None:
    _gamma(block.norm1, weights, f"{prefix}.norm1")
    _conv(block.conv1, weights, f"{prefix}.conv1")
    _gamma(block.norm2, weights, f"{prefix}.norm2")
    _conv(block.conv2, weights, f"{prefix}.conv2")
    if block.conv_shortcut is not None:
        _conv(block.conv_shortcut, weights, f"{prefix}.conv_shortcut")


def load_native_decoder(model_dir: str | Path) -> QwenImage21VAE:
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
    weights = mx.load(str(model_dir / "vae" / "model.safetensors"))
    _conv(decoder.post_quant_conv, weights, "post_quant_conv")
    _conv(decoder.conv_in, weights, "decoder.conv_in")
    _resblock(decoder.mid_block.resnets[0], weights, "decoder.mid_block.resnets.0")
    _resblock(decoder.mid_block.resnets[1], weights, "decoder.mid_block.resnets.1")
    attn = decoder.mid_block.attentions[0]
    _gamma(attn.norm, weights, "decoder.mid_block.attentions.0.norm")
    _conv(attn.to_qkv, weights, "decoder.mid_block.attentions.0.to_qkv")
    _conv(attn.proj, weights, "decoder.mid_block.attentions.0.proj")
    for i, block in enumerate(decoder.up_blocks):
        p = f"decoder.up_blocks.{i}"
        for j, resnet in enumerate(block.resnets):
            _resblock(resnet, weights, f"{p}.resnets.{j}")
        if block.upsampler is not None:
            _conv(block.upsampler, weights, f"{p}.upsampler.resample.1")
    _gamma(decoder.norm_out, weights, "decoder.norm_out")
    _conv(decoder.conv_out, weights, "decoder.conv_out")
    mean = mx.array(cfg["latents_mean"], dtype=mx.float32)
    std = mx.array(cfg["latents_std"], dtype=mx.float32)
    return QwenImage21VAE(decoder, mean, std)


__all__ = ["load_native_decoder"]


def load_native_decoder_nhwc(model_dir: str | Path) -> QwenImage21VAE:
    from .decoder_nhwc import VAEDecoderNHWC

    model_dir = Path(model_dir)
    cfg = json.loads((model_dir / "vae" / "config.json").read_text())
    decoder = VAEDecoderNHWC(
        z_dim=int(cfg["z_dim"]),
        base_dim=int(cfg["decoder_base_dim"]),
        dim_mult=tuple(int(x) for x in cfg["dim_mult"]),
        num_res_blocks=int(cfg["num_res_blocks"]),
        temperal_upsample=tuple(bool(x) for x in reversed(cfg["temperal_downsample"])),
        out_channels=int(cfg["out_channels"]),
    )
    weights = mx.load(str(model_dir / "vae" / "model.safetensors"))

    def conv(module, prefix: str) -> None:
        module.weight = weights[f"{prefix}.weight"]
        if getattr(module, "bias", None) is not None:
            module.bias = weights[f"{prefix}.bias"]

    def gamma(module, prefix: str) -> None:
        module.gamma = weights[f"{prefix}.gamma"]

    def resblock(block, prefix: str) -> None:
        gamma(block.norm1, f"{prefix}.norm1")
        conv(block.conv1, f"{prefix}.conv1")
        gamma(block.norm2, f"{prefix}.norm2")
        conv(block.conv2, f"{prefix}.conv2")
        if block.conv_shortcut is not None:
            conv(block.conv_shortcut, f"{prefix}.conv_shortcut")

    conv(decoder.post_quant_conv, "post_quant_conv")
    conv(decoder.conv_in, "decoder.conv_in")
    resblock(decoder.mid_block.resnets[0], "decoder.mid_block.resnets.0")
    resblock(decoder.mid_block.resnets[1], "decoder.mid_block.resnets.1")
    attn = decoder.mid_block.attentions[0]
    gamma(attn.norm, "decoder.mid_block.attentions.0.norm")
    conv(attn.to_qkv, "decoder.mid_block.attentions.0.to_qkv")
    conv(attn.proj, "decoder.mid_block.attentions.0.proj")
    for i, block in enumerate(decoder.up_blocks):
        p = f"decoder.up_blocks.{i}"
        for j, resnet in enumerate(block.resnets):
            resblock(resnet, f"{p}.resnets.{j}")
        if block.upsampler is not None:
            conv(block.upsampler, f"{p}.upsampler.resample.1")
    gamma(decoder.norm_out, "decoder.norm_out")
    conv(decoder.conv_out, "decoder.conv_out")
    mean = mx.array(cfg["latents_mean"], dtype=mx.float32)
    std = mx.array(cfg["latents_std"], dtype=mx.float32)
    return QwenImage21VAE(decoder, mean, std)
