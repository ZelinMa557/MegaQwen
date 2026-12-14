"""Qwen3-VL text encoder."""

__all__ = ["Qwen3VLTextModel", "TextConfig", "QwenImageTextEncoder"]


def __getattr__(name):
    if name in __all__:
        from .encode import QwenImageTextEncoder
        from .qwen3vl import Qwen3VLTextModel, TextConfig

        return {"Qwen3VLTextModel": Qwen3VLTextModel, "TextConfig": TextConfig,
                "QwenImageTextEncoder": QwenImageTextEncoder}[name]
    raise AttributeError(name)
