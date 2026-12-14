"""MPP tensor-view int8 GEMM with a cooperative-tensor f16 epilogue.

This is the high-level ``matmul2d`` path: the MPP operation owns the K loop and
tile loads, while the epilogue applies per-row/per-channel scales, bias and the
optional ``residual + tanh(gate) * C`` in registers before storing f16.
"""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx

_METAL = Path(__file__).with_name("metal")
_HEADER = (_METAL / "mpp_gemm_header.metal")
_CACHE = {}

_SOURCE = r'''
uint gtid = thread_position_in_grid.x;
uint tg_size = __THREADS__;
uint linear_tg = gtid / tg_size;
uint M = M_DIM[0], N = N_DIM[0], K = K_DIM[0];
uint tiles_n = (N + __BN__ - 1) / __BN__;
uint tiles_m = (M + __BM__ - 1) / __BM__;
uint tgx = linear_tg % tiles_n;
uint tgy = linear_tg / tiles_n;
if (tgy >= tiles_m) return;
uint2 tg = uint2(tgx, tgy);

tensor<device int8_t, dextents<int, 2>, tensor_inline> tA(const_cast<device int8_t *>(A), dextents<int, 2>(K, M));
tensor<device int8_t, dextents<int, 2>, tensor_inline> tB(const_cast<device int8_t *>(B), dextents<int, 2>(K, N));
tensor<device half, dextents<int, 2>, tensor_inline> tC(C, dextents<int, 2>(N, M));
constexpr auto desc = matmul2d_descriptor(__BM__, __BN__, static_cast<int>(dynamic_extent), false, true, false);
auto mA = tA.slice(0, int(tg.y) * __BM__);
auto mB = tB.slice(0, int(tg.x) * __BN__);
auto mC = tC.slice(int(tg.x) * __BN__, int(tg.y) * __BM__);

matmul2d<desc, execution_simdgroups<__SG__>> op;
auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
#pragma unroll
for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0;
op.run(mA, mB, cT);

auto cOut = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), half>();
#pragma unroll
for (uint16_t i = 0; i < cOut.get_capacity(); ++i) {
  if (cOut.is_valid_element(i)) {
    auto idx = cOut.get_multidimensional_index(i);
    uint mi = uint(tg.y) * __BM__ + idx[1];
    uint ni = uint(tg.x) * __BN__ + idx[0];
    float val = float(cT[i]) * SA[mi] * SB[ni] + float(BIAS[ni]);
__EPILOGUE__
    cOut[i] = half(val);
  }
}
cOut.store(mC);
'''


def _gate_expr(mode: str) -> str:
    if mode == "full":
        return "G[mi * N + ni]"
    if mode == "text":
        return "G[(mi < TLEN[0] ? 1u : 0u) * N + ni]"
    return "G[uint(SEL[mi]) * N + ni]"


def _source(bm: int, bn: int, sg: int, epilogue: bool, gate_mode: str = "full") -> str:
    epi = (
        f"    val = float(R[mi * N + ni]) + metal::tanh(float({_gate_expr(gate_mode)})) * val;"
        if epilogue else ""
    )
    return (_SOURCE.replace("__BM__", str(bm)).replace("__BN__", str(bn))
            .replace("__SG__", str(sg)).replace("__THREADS__", str(sg * 32))
            .replace("__EPILOGUE__", epi))


def _kernel(bm: int, bn: int, sg: int, epilogue: bool, gate_mode: str = "full"):
    key = (bm, bn, sg, epilogue, gate_mode)
    if key not in _CACHE:
        inputs = ["A", "B", "SA", "SB", "BIAS"]
        if epilogue:
            inputs += ["R", "G"]
        if gate_mode and gate_mode != "full":
            inputs += ["TLEN" if gate_mode == "text" else "SEL"]
        inputs += ["M_DIM", "N_DIM", "K_DIM"]
        _CACHE[key] = mx.fast.metal_kernel(
            name=f"megaqwen_mpp_{bm}_{bn}_{sg}_{'epi' if epilogue else 'plain'}_{gate_mode}",
            input_names=inputs,
            output_names=["C"],
            header=(_METAL / "mpp_gemm_header.metal").read_text(),
            source=_source(bm, bn, sg, epilogue, gate_mode),
        )
    return _CACHE[key]


def mpp_gemm(a: mx.array, b: mx.array, scale_a: mx.array, scale_b: mx.array,
             bias: mx.array | None = None,
             residual: mx.array | None = None,
             gate: mx.array | None = None,
             gate_selector: int | mx.array | None = None) -> mx.array:
    """C = dequant(a) @ dequant(b).T, optionally fused with residual/gate.

    Config selection is shape based: 256x64x8 for qkv/gate-up/out and
    128x128x4 for the K=12288 down projection.

    ``gate`` may be ``[2, N]`` modulation rows with ``gate_selector`` (an int
    text length or a ``[M]`` uint8/int32 row index), which avoids broadcasting
    the two rows into a full ``[M, N]`` tensor.
    """
    if a.dtype != mx.int8 or b.dtype != mx.int8:
        raise TypeError("a and b must be int8")
    M, K = a.shape
    N, K2 = b.shape
    if K != K2:
        raise ValueError(f"K mismatch: {a.shape}, {b.shape}")
    epi = residual is not None or gate is not None
    if epi:
        if residual is None or gate is None:
            raise ValueError("residual and gate must be provided together")
        if residual.shape != (M, N):
            raise ValueError(f"bad residual shape: {residual.shape}, expected {(M, N)}")
        bm, bn, sg = (128, 128, 4) if K >= 8192 else (256, 64, 8)
    else:
        bm, bn, sg = (256, 64, 8)

    extra = []
    if gate_selector is None:
        gate_mode = "full"
        if epi and gate.shape != (M, N):
            raise ValueError(f"bad gate shape: {gate.shape}, expected {(M, N)}")
    elif not epi:
        raise ValueError("gate_selector requires the residual/gate epilogue")
    elif isinstance(gate_selector, int):
        gate_mode = "text"
        extra = [mx.array([gate_selector], dtype=mx.uint32)]
    else:
        gate_mode = "mask"
        if gate_selector.shape != (M,) or gate_selector.dtype not in (mx.uint8, mx.int32):
            raise ValueError(f"bad gate_selector: {gate_selector.shape} {gate_selector.dtype}")
        extra = [gate_selector]
    if gate_mode != "full" and gate.shape != (2, N):
        raise ValueError(f"gate must be f16 [2,{N}] with a selector, got {gate.shape}")

    kernel = _kernel(bm, bn, sg, epi, gate_mode)
    if bias is None:
        bias = mx.zeros((N,), dtype=mx.float16)
    inputs = [
        mx.contiguous(a), mx.contiguous(b),
        mx.contiguous(scale_a.astype(mx.float32)), mx.contiguous(scale_b.astype(mx.float32)),
        mx.contiguous(bias.astype(mx.float16)),
    ]
    if epi:
        inputs += [mx.contiguous(residual.astype(mx.float16)),
                   mx.contiguous(gate.astype(mx.float16))]
    inputs += extra
    inputs += [
        mx.array([M], dtype=mx.uint32), mx.array([N], dtype=mx.uint32),
        mx.array([K], dtype=mx.uint32),
    ]
    return kernel(
        inputs=inputs,
        grid=(((M + bm - 1) // bm) * ((N + bn - 1) // bn) * (sg * 32), 1, 1),
        threadgroup=(sg * 32, 1, 1),
        output_shapes=[(M, N)],
        output_dtypes=[mx.float16],
    )[0]

_SWIGLU_SOURCE = r'''
uint gtid = thread_position_in_grid.x;
uint tg_size = __THREADS__;
uint linear_tg = gtid / tg_size;
uint M = M_DIM[0], Nout = NOUT_DIM[0], K = K_DIM[0];
uint N2 = Nout * 2;
uint tiles_n = (Nout + __BN__ - 1) / __BN__;
uint tiles_m = (M + __BM__ - 1) / __BM__;
uint tgx = linear_tg % tiles_n;
uint tgy = linear_tg / tiles_n;
if (tgy >= tiles_m) return;

tensor<device int8_t, dextents<int, 2>, tensor_inline> tA(const_cast<device int8_t *>(A), dextents<int, 2>(K, M));
tensor<device int8_t, dextents<int, 2>, tensor_inline> tB(const_cast<device int8_t *>(B), dextents<int, 2>(K, N2));
constexpr auto desc = matmul2d_descriptor(__BM__, __BN__ * 2, static_cast<int>(dynamic_extent), false, true, false);
auto mA = tA.slice(0, int(tgy) * __BM__);
auto mB = tB.slice(0, int(tgx) * (__BN__ * 2));
matmul2d<desc, execution_simdgroups<__SG__>> op;
auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
#pragma unroll
for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0;
op.run(mA, mB, cT);

uint n0 = uint(tgx) * __BN__;
#pragma unroll
for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
  if (!cT.is_valid_element(i)) continue;
  auto idx = cT.get_multidimensional_index(i);
  uint col = uint(idx[0]);
  uint mi = uint(tgy) * __BM__ + uint(idx[1]);
  if ((col & 1) || mi >= M || n0 + col / 2 >= Nout) continue;
  int pair = -1;
#pragma unroll
  for (uint16_t j = 0; j < cT.get_capacity(); ++j) {
    if (!cT.is_valid_element(j)) continue;
    auto jdx = cT.get_multidimensional_index(j);
    if (uint(jdx[0]) == col + 1 && uint(jdx[1]) == uint(idx[1])) { pair = int(j); break; }
  }
  if (pair < 0) continue;
  float gate = float(cT[i]) * SA[mi] * SB[2 * n0 + col];
  float up = float(cT[pair]) * SA[mi] * SB[2 * n0 + col + 1];
  float y = (gate / (1.0f + metal::exp(-gate))) * up;
  C[mi * Nout + n0 + col / 2] = half(y);
}
'''

def _swiglu_source(bm: int, bn: int, sg: int) -> str:
    return (_SWIGLU_SOURCE.replace("__BM__", str(bm)).replace("__BN__", str(bn))
            .replace("__SG__", str(sg)).replace("__THREADS__", str(sg * 32)))

def mpp_gemm_swiglu(a: mx.array, b: mx.array, scale_a: mx.array,
                    scale_b: mx.array) -> mx.array:
    """C = silu(gate) * up for interleaved gate/up rows of b.

    b has shape [2*Nout, K], rows interleaved as gate0,up0,gate1,up1,...
    Output is f16 [M, Nout].
    """
    if a.dtype != mx.int8 or b.dtype != mx.int8:
        raise TypeError("a and b must be int8")
    M, K = a.shape
    N2, K2 = b.shape
    if K != K2 or N2 % 2:
        raise ValueError(f"bad shapes: {a.shape}, {b.shape}")
    Nout = N2 // 2
    bm, bn, sg = 256, 32, 8
    key = ("swiglu", bm, bn, sg, M, Nout, K)
    kernel = _CACHE.get(key)
    if kernel is None:
        inputs = ["A", "B", "SA", "SB", "M_DIM", "NOUT_DIM", "K_DIM"]
        kernel = mx.fast.metal_kernel(
            name=f"megaqwen_mpp_swiglu_{bm}_{bn}_{sg}",
            input_names=inputs, output_names=["C"],
            header=(_METAL / "mpp_gemm_header.metal").read_text(),
            source=_swiglu_source(bm, bn, sg),
        )
        _CACHE[key] = kernel
    inputs = [mx.contiguous(a), mx.contiguous(b),
              mx.contiguous(scale_a.astype(mx.float32)),
              mx.contiguous(scale_b.astype(mx.float32)),
              mx.array([M], dtype=mx.uint32),
              mx.array([Nout], dtype=mx.uint32),
              mx.array([K], dtype=mx.uint32)]
    return kernel(
        inputs=inputs,
        grid=(((M + bm - 1) // bm) * ((Nout + bn - 1) // bn) * (sg * 32), 1, 1),
        threadgroup=(sg * 32, 1, 1),
        output_shapes=[(M, Nout)], output_dtypes=[mx.float16],
    )[0]
