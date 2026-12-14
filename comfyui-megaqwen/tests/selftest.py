"""Standalone selftest for the MegaQwen ComfyUI node.

Does NOT need ComfyUI or torch or MLX. It starts a fake `megaqwen serve`
(in-process, real HTTP + real request queue) with a stub runner, then exercises
the node's core against it: submit -> poll -> progress -> cancel -> IMAGE tensor.

    python3 comfyui-megaqwen/tests/selftest.py
"""

from __future__ import annotations

import io
import sys
import threading
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # megaqwen.server + the custom_nodes package

import importlib

import numpy as np
from PIL import Image

# Stub the two ComfyUI-only imports so the node module imports cleanly.
if "torch" not in sys.modules:
    try:
        import torch  # noqa: F401
    except ImportError:
        sys.modules["torch"] = types.SimpleNamespace(from_numpy=lambda a: a)

from megaqwen.server import RequestQueue, serve_in_thread  # noqa: E402

# Import exactly the way ComfyUI does (directory name as package name).
_nodes = importlib.import_module("comfyui-megaqwen.nodes")
_client = importlib.import_module("comfyui-megaqwen.client")
MegaQwenClient = _client.MegaQwenClient
MegaQwenClientError = _client.MegaQwenClientError
generate_image = _nodes.generate_image
HAS_V3 = _nodes.HAS_V3
NODE_CLASS_MAPPINGS = _nodes.NODE_CLASS_MAPPINGS

STEPS = 3


def _png_bytes(size: int = 16) -> bytes:
    arr = np.zeros((size, size, 3), dtype=np.uint8)
    arr[..., 0] = np.arange(size, dtype=np.uint8)[None, :] * 8
    arr[..., 1] = 128
    buf = io.BytesIO()
    Image.fromarray(arr, "RGB").save(buf, format="PNG")
    return buf.getvalue()


class FakeBar:
    def __init__(self, total):
        self.total = total
        self.updates = []

    def update(self, delta):
        self.updates.append(delta)


def main() -> int:
    bars: list[FakeBar] = []
    behaviour = {"fail": False, "slow": False}

    def runner(job):
        for i in range(STEPS):
            job.raise_if_cancelled()
            job.progress("denoise", i + 1, STEPS)
            time.sleep(0.12 if behaviour["slow"] else 0.06)
        if behaviour["fail"]:
            raise RuntimeError("fake runner exploded")
        return _png_bytes()

    queue = RequestQueue(runner, maxsize=4)
    server, thread = serve_in_thread(queue, port=0)
    url = f"http://127.0.0.1:{server.server_address[1]}"
    print(f"fake megaqwen serve on {url}")

    def make_bar(total):
        bar = FakeBar(total)
        bars.append(bar)
        return bar

    def gen(**kw):
        opts = dict(server_url=url, poll_interval=0.05, timeout=3.0,
                    progress_factory=make_bar)
        opts.update(kw)
        return generate_image(**opts)

    passed = 0

    def check(name, cond, extra=""):
        nonlocal passed
        if cond:
            passed += 1
            print(f"  PASS  {name} {extra}")
        else:
            raise AssertionError(f"FAIL {name} {extra}")

    try:
        h = MegaQwenClient(url).health()
        check("health", h.get("ok") is True, str(h))

        img = gen(prompt="a cat", width=256, height=256, steps=8, seed=0)
        check("IMAGE shape", tuple(img.shape) == (1, 16, 16, 3), str(img.shape))
        check("IMAGE dtype", img.dtype == np.float32, str(img.dtype))
        check("IMAGE range", 0.0 <= float(img.min()) and float(img.max()) <= 1.0,
              f"[{img.min():.3f},{img.max():.3f}]")
        check("progress mapped", bars and sum(sum(b.updates) for b in bars) == STEPS,
              str([b.updates for b in bars]))

        jid = MegaQwenClient(url).submit(prompt="p", height=256, width=256, steps=8, seed=0)
        # wait for the job so queue state is deterministic
        for _ in range(100):
            if MegaQwenClient(url).status(jid)["state"] in ("succeeded", "failed"):
                break
            time.sleep(0.02)
        check("job status succeeded", MegaQwenClient(url).status(jid)["state"] == "succeeded")

        try:
            gen(prompt="a cat", width=257, height=256)
            check("invalid size rejected", False)
        except ValueError as exc:
            check("invalid size rejected", "multiples of 16" in str(exc))

        try:
            gen(prompt="a cat", width=256, height=256, server_url="http://127.0.0.1:1")
            check("unreachable server", False)
        except MegaQwenClientError as exc:
            check("unreachable server", "megaqwen serve" in str(exc), str(exc)[:100])

        behaviour["fail"] = True
        try:
            gen(prompt="a cat", width=256, height=256)
            check("failed job surfaced", False)
        except MegaQwenClientError as exc:
            check("failed job surfaced", "failed" in str(exc) and "exploded" in str(exc), str(exc)[:110])
        behaviour["fail"] = False

        # interrupt during polling must forward /cancel to the server
        behaviour["slow"] = True
        jobs_before = set()
        calls = {"n": 0}

        def interrupt():
            calls["n"] += 1
            if calls["n"] == 3:
                raise KeyboardInterrupt("comfy cancel")

        try:
            gen(prompt="a cat", width=256, height=256, interrupt_cb=interrupt)
            check("interrupt propagated", False)
        except KeyboardInterrupt:
            check("interrupt propagated", True)
        time.sleep(0.4)
        states = [j.state for j in queue._jobs.values()]
        check("cancel forwarded", any(s in ("cancelled", "failed") for s in states), str(states))
        behaviour["slow"] = False

        check("V1 mapping", NODE_CLASS_MAPPINGS["MegaQwenT2I"].RETURN_TYPES == ("IMAGE",))
        print(f"  INFO  V3 schema available: {HAS_V3} (False is expected outside ComfyUI)")
        print(f"\n{passed} checks passed")
        return 0
    finally:
        server.shutdown()
        server.server_close()
        queue.close()
        thread.join(timeout=2)


if __name__ == "__main__":
    raise SystemExit(main())
