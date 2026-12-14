uint gtid = thread_position_in_grid.x;
uint row = gtid / 32;
uint lane = gtid % 32;
uint H = H_DIM[0];
uint D = D_DIM[0];
if (row >= M_DIM[0] * H) return;
uint m = row / H;
uint h = row % H;
uint base = (m * H + h) * D;

float qv[4], kv[4];
float sq = 0.0f, sk = 0.0f;
#pragma unroll
for (uint j = 0; j < 4; ++j) {
  uint c = lane * 4 + j;
  qv[j] = c < D ? float(Q[base + c]) : 0.0f;
  kv[j] = c < D ? float(K[base + c]) : 0.0f;
  sq += qv[j] * qv[j];
  sk += kv[j] * kv[j];
}
float rrq = metal::precise::rsqrt(simd_sum(sq) / float(D) + 1e-6f);
float rrk = metal::precise::rsqrt(simd_sum(sk) / float(D) + 1e-6f);

#pragma unroll
for (uint j = 0; j < 4; j += 2) {
  uint c = lane * 4 + j;
  if (c >= D) continue;
  uint p = c / 2;
  float c0 = COS[m * (D / 2) + p];
  float s0 = SIN[m * (D / 2) + p];
  // Match our RMSNorm -> cast f16 -> apply_rope(f32) -> cast f16.
  float nqa = float(half(qv[j] * rrq * WQ[c]));
  float nqb = float(half(qv[j + 1] * rrq * WQ[c + 1]));
  float nka = float(half(kv[j] * rrk * WK[c]));
  float nkb = float(half(kv[j + 1] * rrk * WK[c + 1]));
  OQ[base + c] = half(nqa * c0 - nqb * s0);
  OQ[base + c + 1] = half(nqa * s0 + nqb * c0);
  OK[base + c] = half(nka * c0 - nkb * s0);
  OK[base + c + 1] = half(nka * s0 + nkb * c0);
}
