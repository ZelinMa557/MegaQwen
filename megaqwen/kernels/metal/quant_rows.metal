// Vectorized per-row symmetric int8 quantize. __TG__ threads own one row,
// each holding __ITERS__ half4 chunks in registers (one load, one store).
uint gtid = thread_position_in_grid.x;
uint row = gtid / __TG__;
uint lid = gtid % __TG__;
uint D = DIM[0];
threadgroup float sh[9];
const device half4 *xp = (const device half4 *)(X + row * D);
float amax = 0.0f;
half4 xv[__ITERS__];
#pragma unroll
for (uint j = 0; j < __ITERS__; ++j) {
  uint i = lid + j * __TG__;
  half4 x4 = xp[i];
  xv[j] = x4;
  float4 f4 = float4(x4);
  amax = max(amax, max(max(abs(f4.x), abs(f4.y)), max(abs(f4.z), abs(f4.w))));
}
float s = __AMAX_REDUCE__ / 127.0f;
if (s == 0.0f) s = 1.0f;
if (lid == 0) S[row] = s;
float inv = 1.0f / s;
#pragma unroll
for (uint j = 0; j < __ITERS__; ++j) {
  uint i = lid + j * __TG__;
  int4 q4 = int4(clamp(round(float4(xv[j]) * inv), -128.0f, 127.0f));
  device int8_t *o = Q + row * D + i * 4;
  o[0] = int8_t(q4.x); o[1] = int8_t(q4.y);
  o[2] = int8_t(q4.z); o[3] = int8_t(q4.w);
}
