"""Fused pre-GEMM activation kernels and fused Q/K norm+RoPE."""

from __future__ import annotations

from functools import cache
from pathlib import Path

import mlx.core as mx

_METAL = Path(__file__).with_name("metal")
_CACHE = {}


@cache
def _qk_store_kernel(decode: bool):
    inputs = ["QKV", "WQ", "WK", "COS", "SIN"]
    if decode:
        inputs += ["PREV_K", "PREV_SK", "PREV_V", "OFFSET"]
    return mx.fast.metal_kernel(
        name="megaqwen_qk_store_decode" if decode else "megaqwen_qk_store_prefill",
        input_names=inputs, output_names=["QI", "SQ", "KI", "SK", "V"],
        header=f"#define MQ_DECODE {int(decode)}\n",
        source=(_METAL / "qk_block_store.metal").read_text(),
    )


def qk_block_store(qkv: mx.array, wq: mx.array, wk: mx.array, cos: mx.array,
                   sin: mx.array, *, offset: int = 0,
                   previous: tuple[mx.array, mx.array, mx.array] | None = None):
    """Normalize, rotate and quantize Q/K; return Q, SQ and a new padded K, SK, V."""
    m, projections, h, d = qkv.shape
    if (projections, d) != (3, 128) or qkv.dtype != mx.float16:
        raise ValueError("qkv must be fp16 [M,3,H,128]")
    if wq.shape != (d,) or wk.shape != (d,) or cos.shape != (m, 64) or sin.shape != cos.shape:
        raise ValueError("invalid Q/K norm weights or RoPE tables")
    inputs = [qkv, *(x.astype(mx.float32) for x in (wq, wk, cos, sin))]
    blocks = (offset + m + 63) // 64
    shape = (blocks * 64, h, d)
    if offset:
        if offset < 0 or previous is None:
            raise ValueError("decode requires a positive prefix length and previous cache")
        k, sk, v = previous
        if (k.shape != shape or v.shape != shape or sk.shape != (blocks, h)
                or (k.dtype, sk.dtype, v.dtype) != (mx.int8, mx.float32, mx.float16)):
            raise ValueError("incompatible K, SK, V cache")
        inputs.extend([k, sk, v, mx.array([offset], dtype=mx.uint32)])
    return _qk_store_kernel(bool(offset))(
        inputs=inputs, grid=(blocks * 256, h, 1), threadgroup=(256, 1, 1),
        output_shapes=[(m, h, d), (m, h), shape, (blocks, h), shape],
        output_dtypes=[mx.int8, mx.float32, mx.int8, mx.float32, mx.float16],
    )


def _kernel(name: str, inputs: list[str], outputs: list[str], body_file: str,
            *, source: str | None = None, fast_math: bool = False):
    key = (name, tuple(inputs), tuple(outputs), source, fast_math)
    if key not in _CACHE:
        options = {"compile_options": {"math_mode": "fast"}} if fast_math else {}
        _CACHE[key] = mx.fast.metal_kernel(
            name=name,
            input_names=inputs,
            output_names=outputs,
            header=(_METAL / "fused_header.metal").read_text(),
            source=(_METAL / body_file).read_text() if source is None else source,
            **options,
        )
    return _CACHE[key]


def _check_2d(x: mx.array, name: str) -> tuple[int, int]:
    if x.ndim != 2:
        raise ValueError(f"{name} must be 2-D, got {x.shape}")
    if x.dtype != mx.float16:
        raise TypeError(f"{name} must be float16, got {x.dtype}")
    return x.shape


def ln_mod_quant(x: mx.array, scale: mx.array, eps: float = 1e-6,
                 selector: int | mx.array | None = None) -> tuple[mx.array, mx.array]:
    """``y = LayerNorm(x) * (1 + scale[row])`` then per-row int8 quantize.

    ``scale`` is normally a full ``[M, D]`` tensor.  To avoid materializing
    modulation broadcasts, it can instead be ``[2, D]`` with a ``selector``:
    an ``int`` splits the rows at that text length (row < selector uses row 1),
    or a ``[M]`` uint8/int32 array indexes the two rows per token.
    """
    if eps != 1e-6:
        raise ValueError("fused LN kernel currently hard-codes eps=1e-6")
    M, D = _check_2d(x, "x")
    names = ["X", "SCALE", "DIM"]
    extra = []
    if selector is None:
        if scale.shape != (M, D) or scale.dtype != mx.float16:
            raise ValueError(f"scale must be f16 [{M},{D}], got {scale.shape} {scale.dtype}")
        expr = "SCALE + row * D"
        mode = "full"
    else:
        if scale.shape != (2, D) or scale.dtype != mx.float16:
            raise ValueError(f"scale must be f16 [2,{D}] with a selector, got {scale.shape} {scale.dtype}")
        if isinstance(selector, int):
            mode = "text"
            expr = "SCALE + (row < TLEN[0] ? 1u : 0u) * D"
            names += ["TLEN"]
            extra = [mx.array([selector], dtype=mx.uint32)]
        else:
            if selector.shape != (M,) or selector.dtype not in (mx.uint8, mx.int32):
                raise ValueError(f"selector must be uint8/int32 [{M}], got {selector.shape} {selector.dtype}")
            mode = "mask"
            expr = "SCALE + uint(SEL[row]) * D"
            names += ["SEL"]
            extra = [selector]
    row_ptr = f"const device half *sp = {expr};"
    tg = 128
    if D % (4 * tg) == 0:
        iters = D // (4 * tg)
        src = ((_METAL / "ln_mod_quant.metal").read_text()
               .replace("__SCALE_ROW__", row_ptr)
               .replace("__TG__", str(tg)).replace("__ITERS__", str(iters))
               .replace("__SUMFN__", "tg_sum").replace("__MAXFN__", "tg_max")
               .replace("__ARGS__", ", sh, lid"))
        body = "ln_mod_quant.metal"
    else:
        src = ((_METAL / "ln_mod_quant_generic.metal").read_text()
               .replace("__SCALE_ROW__", row_ptr))
        body = "ln_mod_quant_generic.metal"
        tg = 32
    k = _kernel(f"megaqwen_ln_mod_quant_{mode}_t{tg}_D{D}", names, ["Q", "S"],
                body, source=src)
    q, s = k(
        inputs=[mx.contiguous(x), mx.contiguous(scale), mx.array([D], dtype=mx.uint32)] + extra,
        grid=(M * tg, 1, 1), threadgroup=(tg, 1, 1),
        output_shapes=[(M, D), (M,)],
        output_dtypes=[mx.int8, mx.float32],
    )
    return q, s


def swiglu_quant(gate_up: mx.array, up: mx.array | None = None) -> tuple[mx.array, mx.array]:
    """``silu(gate) * up`` then per-row int8 quantize.

    Preferred form: pass the fused ``[M, 2*D]`` gate/up GEMM output directly.
    The kernel reads the two strided halves in place, so no ``mx.split`` or
    ``mx.contiguous`` copies are needed, and SiLU is computed only once.

    The two-argument ``(gate, up)`` form is kept for compatibility with code
    that already has separate tensors (and for exotic D); it uses the scalar
    fallback kernel.
    """
    if gate_up.ndim != 2 or gate_up.dtype != mx.float16:
        raise ValueError(f"gate_up must be a f16 2-D array, got {gate_up.shape} {gate_up.dtype}")
    if up is not None:
        M, D = gate_up.shape
        if up.shape != (M, D) or up.dtype != mx.float16:
            raise ValueError(f"up must be f16 [{M},{D}], got {up.shape} {up.dtype}")
        k = _kernel("megaqwen_swiglu_quant_split", ["G", "U", "DIM"], ["Q", "S"],
                    "swiglu_quant_split.metal")
        q, s = k(
            inputs=[mx.contiguous(gate_up), mx.contiguous(up), mx.array([D], dtype=mx.uint32)],
            grid=(M * 32, 1, 1), threadgroup=(32, 1, 1),
            output_shapes=[(M, D), (M,)],
            output_dtypes=[mx.int8, mx.float32],
        )
        return q, s
    M, N2 = gate_up.shape
    if N2 % 2:
        raise ValueError(f"gate_up last dim must be even, got {N2}")
    D = N2 // 2
    tg = 128
    if D % (4 * tg) == 0:
        iters = D // (4 * tg)
        src = ((_METAL / "swiglu_quant.metal").read_text()
               .replace("__TG__", str(tg)).replace("__ITERS__", str(iters)))
        k = _kernel(f"megaqwen_swiglu_quant_fused_D{D}", ["GU", "DIM"], ["Q", "S"],
                    "swiglu_quant.metal", source=src, fast_math=True)
        grid, threadgroup = (M * tg, 1, 1), (tg, 1, 1)
    else:
        # Fallback for non-vectorizable widths: slice views are read in place
        # with explicit row stride, still avoiding contiguous copies.
        k = _kernel("megaqwen_swiglu_quant_fused_generic", ["GU", "DIM"], ["Q", "S"],
                    "swiglu_quant_fused_generic.metal")
        grid, threadgroup = (M * 32, 1, 1), (32, 1, 1)
    q, s = k(
        inputs=[gate_up, mx.array([D], dtype=mx.uint32)],
        grid=grid, threadgroup=threadgroup,
        output_shapes=[(M, D), (M,)],
        output_dtypes=[mx.int8, mx.float32],
    )
    return q, s


def quant_rows(x: mx.array) -> tuple[mx.array, mx.array]:
    """Per-row symmetric int8 quantize (vectorized when the row width allows)."""
    M, D = _check_2d(x, "x")
    tg = 128
    if D % (4 * tg) == 0:
        iters = D // (4 * tg)
        src = ((_METAL / "quant_rows.metal").read_text()
               .replace("__TG__", str(tg)).replace("__ITERS__", str(iters))
               .replace("__AMAX_REDUCE__", "tg_max(amax, sh, lid)"))
        body = "quant_rows.metal"
    else:
        src = None
        body = "quant_rows_generic.metal"
        tg = 32
    k = _kernel(f"megaqwen_quant_rows_t{tg}_D{D}", ["X", "DIM"], ["Q", "S"],
                body, source=src)
    q, s = k(
        inputs=[mx.contiguous(x), mx.array([D], dtype=mx.uint32)],
        grid=(M * tg, 1, 1), threadgroup=(tg, 1, 1),
        output_shapes=[(M, D), (M,)],
        output_dtypes=[mx.int8, mx.float32],
    )
    return q, s


def qk_norm_rope(q: mx.array, k: mx.array, wq: mx.array, wk: mx.array,
                 cos: mx.array, sin: mx.array) -> tuple[mx.array, mx.array]:
    """Fused RMSNorm(q/k) + interleaved RoPE, one warp per (token, head).

    Matches ``apply_rope(RMSNorm(x))`` for head_dim=128: the normalized value
    is rounded to f16 before the f32 rotary arithmetic.
    """
    if q.ndim != 3 or k.shape != q.shape:
        raise ValueError(f"bad q/k shapes: {q.shape}, {k.shape}")
    M, H, D = q.shape
    if D != 128:
        raise ValueError(f"qk_norm_rope currently supports head_dim=128, got {D}")
    if q.dtype != mx.float16 or k.dtype != mx.float16:
        raise TypeError("q/k must be float16")
    if wq.shape != (D,) or wk.shape != (D,):
        raise ValueError(f"bad norm weights: {wq.shape}, {wk.shape}")
    if cos.shape != (M, D // 2) or sin.shape != (M, D // 2):
        raise ValueError(f"bad rope tables: {cos.shape}, {sin.shape}")
    kk = _kernel("megaqwen_qk_norm_rope",
                 ["Q", "K", "WQ", "WK", "COS", "SIN", "M_DIM", "H_DIM", "D_DIM"],
                 ["OQ", "OK"], "qk_norm_rope.metal")
    oq, ok = kk(
        inputs=[
            mx.contiguous(q), mx.contiguous(k),
            mx.contiguous(wq.astype(mx.float32)), mx.contiguous(wk.astype(mx.float32)),
            mx.contiguous(cos.astype(mx.float32)), mx.contiguous(sin.astype(mx.float32)),
            mx.array([M], dtype=mx.uint32), mx.array([H], dtype=mx.uint32), mx.array([D], dtype=mx.uint32),
        ],
        grid=(M * H * 32, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(M, H, D), (M, H, D)],
        output_dtypes=[mx.float16, mx.float16],
    )
    return oq, ok
