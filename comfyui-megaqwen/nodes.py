"""MegaQwen ComfyUI node(s).

Architecture: a *thin HTTP client* (sidecar / architecture B). The MLX model
lives only in the ``megaqwen serve`` process; this node never loads weights,
never imports MLX, and only converts the returned PNG into a ComfyUI IMAGE
tensor. Both the V3 (``comfy_api.latest``) and legacy V1 node schemas are
provided; ``__init__.py`` exports exactly one of them so nothing is registered
twice.
"""

from __future__ import annotations

import base64
import io as _io
import time
from typing import Callable

from .client import DEFAULT_SERVER_URL, MegaQwenClient, MegaQwenClientError

DEFAULT_PROMPT = "A calico cat sitting on a sunlit wooden windowsill, soft morning light"


# --------------------------------------------------------------------------
# ComfyUI-independent core (testable without ComfyUI installed)
# --------------------------------------------------------------------------

def _check_interrupted() -> None:
    """Let ComfyUI's Cancel button abort the poll loop.

    The imported function raises InterruptProcessingException; we deliberately
    let that propagate so ``generate_image`` can forward /cancel to the server.
    """
    try:
        from comfy.model_management import throw_exception_if_processing_interrupted
    except ImportError:
        return
    throw_exception_if_processing_interrupted()


def _progress_bar(total: int):
    try:
        from comfy.utils import ProgressBar
    except ImportError:
        return None
    return ProgressBar(total) if total > 0 else None


def _png_to_image_tensor(image_b64: str):
    """base64 PNG -> ComfyUI IMAGE tensor ``(1,H,W,3)`` float32 in [0,1]."""
    import numpy as np
    import torch
    from PIL import Image

    with Image.open(_io.BytesIO(base64.b64decode(image_b64))) as img:
        arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr[None, ...])


def generate_image(
    prompt: str,
    width: int = 1024,
    height: int = 1024,
    steps: int = 8,
    seed: int = 0,
    server_url: str = DEFAULT_SERVER_URL,
    poll_interval: float = 0.3,
    *,
    interrupt_cb: Callable[[], None] | None = None,
    progress_factory: Callable[[int], object] | None = None,
    timeout: float = 10.0,
    max_wait: float = 3600.0,
):
    """Submit a job, poll it, map progress/cancel, return an IMAGE tensor.

    The optional callbacks exist purely so the selftest can run this function
    without ComfyUI being installed.
    """
    if not prompt or not prompt.strip():
        raise ValueError("prompt must not be empty")
    if width % 16 or height % 16:
        raise ValueError("width/height must be multiples of 16")
    check = interrupt_cb or _check_interrupted
    make_bar = progress_factory or _progress_bar

    client = MegaQwenClient(server_url, timeout=timeout)
    client.health()  # fail fast with an actionable message
    job_id = client.submit(
        prompt=prompt, height=int(height), width=int(width),
        steps=int(steps), seed=int(seed),
    )

    bar = None
    last_step = 0
    start = time.monotonic()
    try:
        while True:
            check()
            state = client.status(job_id)
            status = state.get("state")
            total = int(state.get("total_steps") or 0)
            step = int(state.get("step") or 0)
            if total > 0:
                if bar is None:
                    bar = make_bar(total)
                if bar is not None and step > last_step:
                    bar.update(step - last_step)
                    last_step = step
            if status == "succeeded":
                image_b64 = state.get("image_b64")
                if not image_b64:
                    raise MegaQwenClientError("job succeeded but returned no image_b64")
                return _png_to_image_tensor(image_b64)
            if status == "failed":
                raise MegaQwenClientError(f"MegaQwen job {job_id} failed: {state.get('error')}")
            if status == "cancelled":
                raise MegaQwenClientError(f"MegaQwen job {job_id} was cancelled")
            if status not in ("queued", "running", None):
                raise MegaQwenClientError(f"unexpected job state: {status!r}")
            if time.monotonic() - start > max_wait:
                raise MegaQwenClientError(
                    f"job {job_id} did not finish within {max_wait:.0f}s; cancelling it")
            time.sleep(max(0.05, float(poll_interval)))
    except BaseException:
        # ComfyUI Cancel, timeout, or client error: don't leave GPU work behind.
        client.cancel(job_id)
        raise


# --------------------------------------------------------------------------
# V1 schema (legacy, still fully supported)
# --------------------------------------------------------------------------

class MegaQwenT2IV1:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {"multiline": True, "default": DEFAULT_PROMPT}),
                "width": ("INT", {"default": 1024, "min": 256, "max": 4096, "step": 32}),
                "height": ("INT", {"default": 1024, "min": 256, "max": 4096, "step": 32}),
                "steps": ("INT", {"default": 8, "min": 1, "max": 100}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "server_url": ("STRING", {"default": DEFAULT_SERVER_URL}),
                "poll_interval": ("FLOAT", {"default": 0.3, "min": 0.05, "max": 5.0, "step": 0.05}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "generate"
    CATEGORY = "MegaQwen"
    SEARCH_ALIASES = ["megaqwen", "qwen image mlx"]

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        # The result lives in an external service; never let ComfyUI's cache
        # serve a stale image on a repeated Queue Prompt.
        return float("NaN")

    def generate(self, prompt, width, height, steps, seed, server_url, poll_interval):
        return (generate_image(prompt, width, height, steps, seed,
                               server_url, poll_interval),)


NODE_CLASS_MAPPINGS = {"MegaQwenT2I": MegaQwenT2IV1}
NODE_DISPLAY_NAME_MAPPINGS = {"MegaQwenT2I": "MegaQwen T2I (HTTP)"}


# --------------------------------------------------------------------------
# V3 schema (preferred on current ComfyUI)
# --------------------------------------------------------------------------

try:
    from comfy_api.latest import ComfyExtension, io
except ImportError:  # old ComfyUI, or standalone selftest
    ComfyExtension = None
    io = None

if io is not None:

    class MegaQwenT2I(io.ComfyNode):
        @classmethod
        def define_schema(cls):
            return io.Schema(
                node_id="MegaQwenT2I",
                display_name="MegaQwen T2I (HTTP)",
                category="MegaQwen",
                description="Generate with a resident megaqwen serve process (MLX/Metal).",
                inputs=[
                    io.String.Input("prompt", multiline=True, default=DEFAULT_PROMPT),
                    io.Int.Input("width", default=1024, min=256, max=4096, step=32),
                    io.Int.Input("height", default=1024, min=256, max=4096, step=32),
                    io.Int.Input("steps", default=8, min=1, max=100),
                    io.Int.Input("seed", default=0, min=0, max=0xFFFFFFFFFFFFFFFF),
                    io.String.Input("server_url", default=DEFAULT_SERVER_URL),
                    io.Float.Input("poll_interval", default=0.3, min=0.05, max=5.0, step=0.05),
                ],
                outputs=[io.Image.Output("image")],
                not_idempotent=True,
                search_aliases=["megaqwen", "qwen image mlx"],
            )

        @classmethod
        def execute(cls, prompt, width, height, steps, seed, server_url, poll_interval):
            return io.NodeOutput(
                generate_image(prompt, width, height, steps, seed,
                               server_url, poll_interval))

    class MegaQwenExtension(ComfyExtension):
        async def get_node_list(self):
            return [MegaQwenT2I]

    HAS_V3 = True
else:
    HAS_V3 = False

__all__ = [
    "HAS_V3", "NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS",
    "MegaQwenT2IV1", "generate_image",
]
