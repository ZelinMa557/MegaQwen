from unittest.mock import Mock

import mlx.core as mx
import pytest
from PIL import Image

from megaqwen.dit.model import DiTConfig, QwenImage21DiT
from megaqwen.pipeline import MegaQwenPipeline
from megaqwen.server import Job, JobCancelled


def _pipe():
    cfg = DiTConfig(
        hidden=8, heads=1, head_dim=8, layers=1, mlp=16,
        in_channels=4, out_channels=4, context_dim=8,
        axes_dims=(2, 2, 4),
    )
    dit = QwenImage21DiT(cfg)
    return MegaQwenPipeline(
        dit,
        encode_text=lambda prompt: mx.random.normal((3, 8)),
        decode_latents=lambda z, h, w: mx.zeros((h, w, 4), dtype=mx.float32),
        latent_channels=4,
        patch_size=8,
    )


def test_pipeline_generate_shape_and_progress():
    pipe = _pipe()
    job = Job(prompt="x", params={})
    img = pipe.generate("x", height=32, width=32, steps=2, seed=0, job=job)
    mx.eval(img)
    assert img.shape == (32, 32, 4)
    assert job.stage == "decode"
    assert job.step == 2
    assert job.total_steps == 2


def test_pipeline_cancel_between_steps():
    pipe = _pipe()
    job = Job(prompt="x", params={})
    job.cancel_event.set()
    with pytest.raises(JobCancelled):
        pipe.generate("x", height=32, width=32, steps=2, seed=0, job=job)


@pytest.mark.parametrize("grids", [[(4, 4)], [(2, 8), (4, 4), (8, 2)]])
def test_edit_packs_one_channel_vector_per_spatial_position(grids):
    # Each reference, channel and position has a distinct value. A plain
    # CHW -> [h*w, C] reshape has the right shape but mixes spatial positions.
    refs, latents, expected = [], [], []
    for i, (h, w) in enumerate(grids):
        refs.append(Image.new("RGB", (w * 16, h * 16)))
        z = mx.arange(64 * h * w, dtype=mx.float32).reshape(1, 64, 1, h, w) + i * 10000
        latents.append(z)
        expected.extend(z[0, :, 0, y, x] for y in range(h) for x in range(w))

    dit = Mock()
    dit.prefill.return_value = (mx.zeros((16, 64)), None)
    dit.decode.return_value = mx.zeros((16, 64))
    vae = Mock()
    vae.encode.side_effect = latents
    pipe = MegaQwenPipeline(dit, Mock(), lambda z, h, w: z,
                            encode_edit=lambda prompt, images: (None, None), vae=vae)
    pipe.edit("test", refs, output_resolution=64, steps=2)

    kwargs = dit.prefill.call_args.kwargs
    assert kwargs["reference_image_shapes"] == [(1, h, w) for h, w in grids]
    assert mx.array_equal(kwargs["reference_latents"], mx.stack(expected))
