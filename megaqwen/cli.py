"""MegaQwen command line entry point."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_DEPS = Path(__file__).resolve().parents[1] / ".deps"
if _DEPS.is_dir() and str(_DEPS) not in sys.path:
    sys.path.insert(0, str(_DEPS))

from . import __version__


def _convert(args: argparse.Namespace) -> int:
    from .quant.convert import convert_dit

    manifest = convert_dit(Path(args.src), Path(args.dst), bits=args.dit_bits)
    print(json.dumps({k: manifest[k] for k in ("format", "bits", "num_layers", "hidden", "mlp", "head_dim")}, indent=2))
    print(f"wrote {Path(args.dst) / 'dit.safetensors'} ({len(manifest['tensors'])} tensors)")
    return 0


def _generate(args: argparse.Namespace) -> int:
    from .image import save_png
    from .pipeline import MegaQwenPipeline

    pipe = MegaQwenPipeline.from_pretrained(args.model_dir, quant=args.quant)
    image = pipe.generate(args.prompt, height=args.size, width=args.size,
                          steps=args.steps, seed=args.seed)
    save_png(image, args.out)
    print(f"wrote {args.out}")
    return 0


def _serve(args: argparse.Namespace) -> int:
    from .image import png_bytes
    from .pipeline import MegaQwenPipeline
    from .server import RequestQueue, serve

    pipe = MegaQwenPipeline.from_pretrained(args.model_dir, quant=args.quant)

    def runner(job):
        params = dict(job.params)
        image = pipe.generate(job.prompt, job=job, **params)
        return png_bytes(image)

    queue = RequestQueue(runner, maxsize=args.queue_size)
    try:
        serve(queue, port=args.port)
    finally:
        queue.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="megaqwen")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    conv = sub.add_parser("convert", help="offline DiT quantization")
    conv.add_argument("--src", required=True, help="snapshot root (contains transformer/)")
    conv.add_argument("--dst", required=True, help="output directory")
    conv.add_argument("--dit-bits", type=int, default=8, choices=[8])
    conv.set_defaults(func=_convert)

    gen = sub.add_parser("generate", help="text-to-image")
    gen.add_argument("--model-dir", required=True, help="converted quantized model directory")
    gen.add_argument("--prompt", required=True)
    gen.add_argument("--size", type=int, default=1024)
    gen.add_argument("--steps", type=int, default=8)
    gen.add_argument("--seed", type=int, default=0)
    gen.add_argument("--quant", default="w8a8", choices=["fp16", "w8a8", "fake-w8a8"])
    gen.add_argument("--out", default="out.png")
    gen.set_defaults(func=_generate)

    serve = sub.add_parser("serve", help="resident server + request queue")
    serve.add_argument("--model-dir", required=True)
    serve.add_argument("--port", type=int, default=8189)
    serve.add_argument("--queue-size", type=int, default=8)
    serve.add_argument("--quant", default="w8a8", choices=["fp16", "w8a8", "fake-w8a8"])
    serve.set_defaults(func=_serve)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
