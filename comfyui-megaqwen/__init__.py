"""ComfyUI custom node pack for MegaQwen (thin HTTP client, no model loaded).

Copy/symlink this directory into ``ComfyUI/custom_nodes/``. ``comfy_entrypoint``
(V3) is exported when available; older ComfyUI versions get the V1 mappings.
"""

from .nodes import HAS_V3

if HAS_V3:
    from .nodes import MegaQwenExtension

    async def comfy_entrypoint():
        return MegaQwenExtension()
else:
    from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS  # noqa: F401

__version__ = "0.1.0"
