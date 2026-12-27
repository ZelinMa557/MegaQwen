// One group per (64-token K block, head), eight SIMD groups of 32 lanes.
// QKV is [M,3,H,128]. All writes are explicit MLX outputs, never input aliases.
const uint block = threadgroup_position_in_grid.x;
const uint h = threadgroup_position_in_grid.y;
const uint warp = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint M = QKV_shape[0], H = QKV_shape[2];
const uint start = block * 64;
const uint c = lane * 4;
const uint scale_idx = block * H + h;

#if MQ_DECODE
const uint offset = OFFSET[0];
// Whole prefix blocks keep their original bytes and scales.
if (start + 64 <= offset) {
  for (uint i = warp; i < 64; i += 8) {
    uint base = ((start + i) * H + h) * 128 + c;
    for (uint j = 0; j < 4; ++j) {
      KI[base + j] = PREV_K[base + j];
      V[base + j] = PREV_V[base + j];
    }
  }
  if (warp == 0 && lane == 0) SK[scale_idx] = PREV_SK[scale_idx];
  return;
}
#else
constexpr uint offset = 0;
#endif

half4 keys[8];
float amax = 0.0f;
#pragma unroll
for (uint i = 0; i < 8; ++i) {
  uint r = start + warp + i * 8;
  uint dst = (r * H + h) * 128 + c;
  uint t = r - offset;
  half4 key = half4(0);
#if MQ_DECODE
  if (r < offset) {
    // The prefix/target boundary shares a scale. Reconstruct the prefix
    // using the previous step's scale before requantizing the whole block.
    for (uint j = 0; j < 4; ++j) {
      key[j] = half(float(PREV_K[dst + j]) * PREV_SK[scale_idx]);
      V[dst + j] = PREV_V[dst + j];
    }
  } else
#endif
  if (t < M) {
    uint src = (t * 3 * H + h) * 128 + c;
    uint out = (t * H + h) * 128 + c;
    float4 q, k;
    float qq = 0.0f, kk = 0.0f;
    for (uint j = 0; j < 4; ++j) {
      q[j] = float(QKV[src + j]);
      k[j] = float(QKV[src + H * 128 + j]);
      qq += q[j] * q[j];
      kk += k[j] * k[j];
      V[dst + j] = QKV[src + 2 * H * 128 + j];
    }
    float rq = metal::precise::rsqrt(simd_sum(qq) / 128.0f + 1e-6f);
    float rk = metal::precise::rsqrt(simd_sum(kk) / 128.0f + 1e-6f);
    float qmax = 0.0f;
    for (uint j = 0; j < 4; j += 2) {
      uint p = t * 64 + (c + j) / 2;
      float cs = COS[p], sn = SIN[p];
      float qa = float(half(q[j] * rq * WQ[c+j]));
      float qb = float(half(q[j+1] * rq * WQ[c+j+1]));
      float ka = float(half(k[j] * rk * WK[c+j]));
      float kb = float(half(k[j+1] * rk * WK[c+j+1]));
      q[j] = qa * cs - qb * sn;
      q[j+1] = qa * sn + qb * cs;
      key[j] = half(ka * cs - kb * sn);
      key[j+1] = half(ka * sn + kb * cs);
      qmax = max(qmax, max(abs(q[j]), abs(q[j+1])));
    }
    qmax = simd_max(qmax);
    float qs = qmax > 0.0f ? qmax / 127.0f : 1.0f;
    if (lane == 0) SQ[t * H + h] = qs;
    for (uint j = 0; j < 4; ++j)
      QI[out+j] = int8_t(clamp(round(q[j] / qs), -128.0f, 127.0f));
  } else {
    for (uint j = 0; j < 4; ++j) V[dst+j] = half(0);
  }
  keys[i] = key;
  for (uint j = 0; j < 4; ++j) amax = max(amax, abs(float(key[j])));
}

threadgroup float maxima[8];
amax = simd_max(amax);
if (lane == 0) maxima[warp] = amax;
threadgroup_barrier(mem_flags::mem_threadgroup);
amax = simd_max(lane < 8 ? maxima[lane] : 0.0f);
float scale = amax > 0.0f ? amax / 127.0f : 1.0f;
if (warp == 0 && lane == 0) SK[scale_idx] = scale;
float inv = 1.0f / scale;
#pragma unroll
for (uint i = 0; i < 8; ++i) {
  uint dst = ((start + warp + i * 8) * H + h) * 128 + c;
  for (uint j = 0; j < 4; ++j)
    KI[dst+j] = int8_t(clamp(round(float(keys[i][j]) * inv), -128.0f, 127.0f));
}
