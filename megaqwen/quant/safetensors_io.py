"""Minimal streaming safetensors reader.

The official ``safetensors`` Python reader refuses BF16 when the framework is
numpy or mlx.  Qwen checkpoints are BF16, so we parse the header ourselves and
bit-cast BF16 through uint16.  Only one tensor is materialized at a time, which
keeps the quantizer's peak memory close to the largest tensor.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np

# safetensors dtype -> (numpy container dtype, mlx dtype, needs_bf16_view)
_DTYPES: dict[str, tuple[np.dtype, mx.Dtype, bool]] = {
    "F16": (np.dtype(np.float16), mx.float16, False),
    "F32": (np.dtype(np.float32), mx.float32, False),
    "F64": (np.dtype(np.float64), mx.float64, False),
    "BF16": (np.dtype(np.uint16), mx.bfloat16, True),
    "I8": (np.dtype(np.int8), mx.int8, False),
    "U8": (np.dtype(np.uint8), mx.uint8, False),
    "I16": (np.dtype(np.int16), mx.int16, False),
    "U16": (np.dtype(np.uint16), mx.uint16, False),
    "I32": (np.dtype(np.int32), mx.int32, False),
    "U32": (np.dtype(np.uint32), mx.uint32, False),
    "I64": (np.dtype(np.int64), mx.int64, False),
    "U64": (np.dtype(np.uint64), mx.uint64, False),
}


@dataclass(frozen=True)
class TensorInfo:
    name: str
    dtype: str
    shape: tuple[int, ...]
    start: int
    end: int

    @property
    def nbytes(self) -> int:
        return self.end - self.start


class SafeTensorsFile:
    """Read tensors lazily from a single safetensors file."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        with self.path.open("rb") as f:
            header_len = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(header_len))
        self._data_start = 8 + header_len
        self._infos: dict[str, TensorInfo] = {}
        for name, entry in header.items():
            if name == "__metadata__":
                continue
            start, end = entry["data_offsets"]
            self._infos[name] = TensorInfo(
                name=name,
                dtype=entry["dtype"],
                shape=tuple(entry["shape"]),
                start=int(start),
                end=int(end),
            )
        self._mm = np.memmap(self.path, dtype=np.uint8, mode="r")

    def __len__(self) -> int:
        return len(self._infos)

    def keys(self):
        return self._infos.keys()

    def info(self, name: str) -> TensorInfo:
        try:
            return self._infos[name]
        except KeyError as exc:
            raise KeyError(f"{name!r} not in {self.path}") from exc

    def get(self, name: str) -> mx.array:
        info = self.info(name)
        try:
            np_dtype, mx_dtype, is_bf16 = _DTYPES[info.dtype]
        except KeyError as exc:
            raise TypeError(f"unsupported safetensors dtype {info.dtype!r}") from exc

        raw = self._mm[self._data_start + info.start : self._data_start + info.end]
        arr = np.frombuffer(raw, dtype=np_dtype).reshape(info.shape)
        out = mx.array(arr)
        if is_bf16:
            out = out.view(mx_dtype)
        return out

    def close(self) -> None:
        mm = getattr(self, "_mm", None)
        if mm is not None:
            mm._mmap.close()
            self._mm = None

    def __enter__(self) -> "SafeTensorsFile":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def load_index(path: str | Path) -> dict[str, str]:
    """Read a ``*.safetensors.index.json`` weight_map (tensor name -> shard file)."""
    data = json.loads(Path(path).read_text())
    weight_map = data.get("weight_map")
    if not isinstance(weight_map, dict):
        raise ValueError(f"{path} has no weight_map")
    return weight_map
