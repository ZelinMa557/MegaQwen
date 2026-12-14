#include <metal_stdlib>
using namespace metal;

kernel void qk_store(
    device half* Q [[buffer(0)]],
    device half* CK [[buffer(1)]],
    device half* CV [[buffer(2)]],
    device const half* QKV [[buffer(3)]],
    device const float* WQ [[buffer(4)]],
    device const float* WK [[buffer(5)]],
    device const float* COS [[buffer(6)]],
    device const float* SIN [[buffer(7)]],
    constant uint& OFFSET [[buffer(8)]],
    constant uint& M [[buffer(9)]],
    constant uint& H [[buffer(10)]],
    constant uint& D [[buffer(11)]],
    uint gtid [[thread_position_in_grid]]) {
  uint row = gtid / 32;
  uint lane = gtid % 32;
  if (row >= M * H) return;
  uint m = row / H;
  uint h = row % H;
  uint qbase = (m * 3 * H + h) * D;
  uint vbase = qbase + 2 * H * D;
  uint kbase = qbase + H * D;
  float qv[4], kv[4], vv[4];
  float sq = 0.0f, sk = 0.0f;
#pragma unroll
  for (uint j = 0; j < 4; ++j) {
    uint c = lane * 4 + j;
    qv[j] = c < D ? float(QKV[qbase + c]) : 0.0f;
    kv[j] = c < D ? float(QKV[kbase + c]) : 0.0f;
    vv[j] = c < D ? float(QKV[vbase + c]) : 0.0f;
    sq += qv[j] * qv[j];
    sk += kv[j] * kv[j];
  }
  float rrq = metal::precise::rsqrt(simd_sum(sq) / float(D) + 1e-6f);
  float rrk = metal::precise::rsqrt(simd_sum(sk) / float(D) + 1e-6f);
  uint out = (m * H + h) * D;
  uint cbase = (OFFSET + m) * H * D + h * D;
#pragma unroll
  for (uint j = 0; j < 4; j += 2) {
    uint c = lane * 4 + j;
    if (c >= D) continue;
    uint p = c / 2;
    float c0 = COS[m * (D / 2) + p];
    float s0 = SIN[m * (D / 2) + p];
    float nqa = float(half(qv[j] * rrq * WQ[c]));
    float nqb = float(half(qv[j + 1] * rrq * WQ[c + 1]));
    float nka = float(half(kv[j] * rrk * WK[c]));
    float nkb = float(half(kv[j + 1] * rrk * WK[c + 1]));
    Q[out + c] = half(nqa * c0 - nqb * s0);
    Q[out + c + 1] = half(nqa * s0 + nqb * c0);
    CK[cbase + c] = half(nka * c0 - nkb * s0);
    CK[cbase + c + 1] = half(nka * s0 + nkb * c0);
    CV[cbase + c] = half(vv[j]);
    CV[cbase + c + 1] = half(vv[j + 1]);
  }
}
