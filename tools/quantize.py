#!/usr/bin/env python3
"""Offline quantizer for Qwen-Image-2.1.

DiT: MegaQwen W8A8 fused conversion (dit.safetensors + quant.json).
Text encoder: mlx-vlm's Qwen3-VL loader + quantize_model (includes vision tower).
VAE: mlx-vlm's full encoder/decoder, saved unquantized in MLX layout.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
_DEPS = Path(__file__).resolve().parents[1] / ".deps"
if _DEPS.is_dir():
    sys.path.insert(0, str(_DEPS))

from megaqwen.quant.convert import convert_dit


def _save_native_te(src: Path, dst: Path, bits: int) -> None:
    from mlx_vlm.models.qwen_image.weights import load_text_encoder
    from mlx_vlm.quant_utils import quantize_model
    from mlx_vlm.utils import save_weights

    model = load_text_encoder(src)
    model, cfg = quantize_model(model, {}, 64, bits, "affine")
    out = dst / "text_encoder"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    save_weights(out, model, donate_weights=True)
    config = json.loads((src / "text_encoder" / "config.json").read_text())
    config["mlx_format"] = True
    config["quantization"] = cfg["quantization"]
    (out / "config.json").write_text(json.dumps(config, indent=2))


def _save_native_vae(src: Path, dst: Path) -> None:
    from mlx_vlm.models.qwen_image.weights import load_vae
    from mlx_vlm.utils import save_weights

    model = load_vae(src)
    out = dst / "vae"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    save_weights(out, model, donate_weights=True)
    config = json.loads((src / "vae" / "config.json").read_text())
    config["mlx_format"] = True
    (out / "config.json").write_text(json.dumps(config, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", required=True, help="model snapshot root (contains transformer/)")
    parser.add_argument("--dst", required=True, help="output directory")
    parser.add_argument("--dit-bits", type=int, default=8, choices=[8])
    parser.add_argument("--te-bits", type=int, default=8, choices=[8])
    parser.add_argument("--skip-text-encoder", action="store_true")
    parser.add_argument("--skip-vae", action="store_true")
    args = parser.parse_args()

    src, dst = Path(args.src), Path(args.dst)
    manifest = convert_dit(src, dst, bits=args.dit_bits)
    print(json.dumps({k: manifest[k] for k in ("format", "bits", "num_layers", "hidden", "mlp", "head_dim")}, indent=2))
    print(f"wrote {dst / 'dit.safetensors'} ({len(manifest['tensors'])} tensors)")

    if not args.skip_text_encoder and (src / "text_encoder").is_dir():
        _save_native_te(src, dst, args.te_bits)
        print("wrote text_encoder/ (mlx-vlm native, vision tower included)")

    if not args.skip_vae and (src / "vae").is_dir():
        _save_native_vae(src, dst)
        print("wrote vae/ (mlx-vlm native encoder + decoder)")

    for name in ("processor", "scheduler"):
        if (src / name).is_dir():
            shutil.copytree(src / name, dst / name, dirs_exist_ok=True)
    # mlx-vlm's processor wrapper looks for preprocessor_config.json.
    proc = dst / "processor"
    if (proc / "processor_config.json").exists() and not (proc / "preprocessor_config.json").exists():
        shutil.copy2(proc / "processor_config.json", proc / "preprocessor_config.json")
    for name in ("model_index.json", "LICENSE", "README.md"):
        if (src / name).is_file():
            shutil.copy2(src / name, dst / name)


if __name__ == "__main__":
    main()
