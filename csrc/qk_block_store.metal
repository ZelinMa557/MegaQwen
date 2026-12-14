#include <metal_stdlib>
using namespace metal;

kernel void qk_q_store(
    device int8_t* QI8 [[buffer(0)]],
    device float* QS [[buffer(1)]],
    device half* CV [[buffer(2)]],
    device const half* QKV [[buffer(3)]],
    device const float* WQ [[buffer(4)]],
    device const float* COS [[buffer(5)]],
    device const float* SIN [[buffer(6)]],
    constant uint& OFFSET [[buffer(7)]],
    constant uint& M [[buffer(8)]],
    constant uint& H [[buffer(9)]],
    constant uint& D [[buffer(10)]],
    uint gtid [[thread_position_in_grid]]) {
  uint row = gtid / 32;
  uint lane = gtid % 32;
  if (row >= M * H) return;
  uint m = row / H;
  uint h = row % H;
  uint qbase = (m * 3 * H + h) * D;
  uint vbase = qbase + 2 * H * D;
  float qv[4], vv[4];
  float sq = 0.0f;
#pragma unroll
  for (uint j = 0; j < 4; ++j) {
    uint c = lane * 4 + j;
    qv[j] = c < D ? float(QKV[qbase + c]) : 0.0f;
    vv[j] = c < D ? float(QKV[vbase + c]) : 0.0f;
    sq += qv[j] * qv[j];
  }
  float rrq = metal::precise::rsqrt(simd_sum(sq) / float(D) + 1e-6f);
  float qro[4];
#pragma unroll
  for (uint j = 0; j < 4; j += 2) {
    uint c = lane * 4 + j;
    if (c >= D) { qro[j] = qro[j+1] = 0.0f; continue; }
    uint p = c / 2;
    float c0 = COS[m * (D / 2) + p];
    float s0 = SIN[m * (D / 2) + p];
    float nqa = float(half(qv[j] * rrq * WQ[c]));
    float nqb = float(half(qv[j+1] * rrq * WQ[c+1]));
    qro[j] = nqa * c0 - nqb * s0;
    qro[j+1] = nqa * s0 + nqb * c0;
  }
  float qamax = 0.0f;
#pragma unroll
  for (uint j = 0; j < 4; ++j) qamax = max(qamax, metal::abs(qro[j]));
  qamax = simd_max(qamax);
  float qscale = qamax > 0.0f ? qamax / 127.0f : 1.0f;
  if (lane == 0) QS[m * H + h] = qscale;
  uint qout = (m * H + h) * D;
  uint cvbase = (OFFSET + m) * H * D + h * D;
#pragma unroll
  for (uint j = 0; j < 4; ++j) {
    uint c = lane * 4 + j;
    if (c >= D) continue;
    QI8[qout + c] = int8_t(metal::clamp(metal::round(qro[j] / qscale), -128.0f, 127.0f));
    CV[cvbase + c] = half(vv[j]);
  }
}

kernel void qk_k_block_store(
    device int8_t* CKI8 [[buffer(0)]],
    device float* CKS [[buffer(1)]],
    device const half* QKV [[buffer(2)]],
    device const float* WK [[buffer(3)]],
    device const float* COS [[buffer(4)]],
    device const float* SIN [[buffer(5)]],
    constant uint& OFFSET [[buffer(6)]],
    constant uint& TOTAL [[buffer(7)]],
    constant uint& M [[buffer(8)]],
    constant uint& H [[buffer(9)]],
    constant uint& D [[buffer(10)]],
    uint2 pos [[threadgroup_position_in_grid]],
    ushort tidx [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort warp [[simdgroup_index_in_threadgroup]]) {
  uint blk = pos.x;
  uint h = pos.y;
  uint r0 = blk * 64;
  if (r0 + 64 <= OFFSET) return;
  const float old_scale = CKS[blk * H + h];
  threadgroup half ks[64 * 128];

  // 8 warps, each handles 8 tokens of the 64-token block.
  for (uint i = 0; i < 8; ++i) {
    uint r = r0 + warp * 8 + i;
    uint t = r - OFFSET;
    if (r >= TOTAL) break;
    if (r < OFFSET || t >= M) {
      for (uint c = lane; c < D; c += 32)
        ks[(warp * 8 + i) * 128 + c] = half(float(CKI8[(r * H + h) * D + c]) * old_scale);
      continue;
    }
    uint kbase = (t * 3 * H + h) * D + H * D;
    float kv[4];
    float sk = 0.0f;
#pragma unroll
    for (uint j = 0; j < 4; ++j) {
      uint c = lane * 4 + j;
      kv[j] = c < D ? float(QKV[kbase + c]) : 0.0f;
      sk += kv[j] * kv[j];
    }
    float rrk = metal::precise::rsqrt(simd_sum(sk) / float(D) + 1e-6f);
#pragma unroll
    for (uint j = 0; j < 4; j += 2) {
      uint c = lane * 4 + j;
      if (c >= D) continue;
      uint p = c / 2;
      float c0 = COS[t * (D / 2) + p];
      float s0 = SIN[t * (D / 2) + p];
      float nka = float(half(kv[j] * rrk * WK[c]));
      float nkb = float(half(kv[j+1] * rrk * WK[c+1]));
      ks[(warp * 8 + i) * 128 + c] = half(nka * c0 - nkb * s0);
      ks[(warp * 8 + i) * 128 + c + 1] = half(nka * s0 + nkb * c0);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float own = 0.0f;
  for (uint e = tidx; e < 64 * D; e += 256) {
    uint r = r0 + e / D;
    if (r < TOTAL) own = max(own, metal::abs(float(ks[e])));
  }
  own = simd_max(own);
  threadgroup float sg_max[8];
  if (lane == 0) sg_max[warp] = own;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) amax = max(amax, sg_max[i]);
  float s = amax > 0.0f ? amax / 127.0f : 1.0f;
  if (tidx == 0) CKS[blk * H + h] = s;
  float inv = 1.0f / s;
  for (uint e = tidx; e < 64 * D; e += 256) {
    uint r = r0 + e / D;
    uint c = e % D;
    if (r >= TOTAL) continue;
    CKI8[(r * H + h) * D + c] = int8_t(metal::clamp(metal::round(float(ks[e]) * inv), -128.0f, 127.0f));
  }
}
