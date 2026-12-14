import mlx.core as mx
import pytest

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
