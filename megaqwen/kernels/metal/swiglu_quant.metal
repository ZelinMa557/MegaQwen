// Fused SwiGLU + per-row int8 quantize on the [M, 2*D] gate/up GEMM output.
// __TG__ threads (4 or 8 warps) own one row; each thread holds __ITERS__
// half4 chunks of silu(gate)*up in registers, so SiLU/exp is computed once.
// y is cached as half to cut register pressure; the absmax reduction still
// uses the full-precision f32 y.
uint gtid = thread_position_in_grid.x;
uint row = gtid / __TG__;
uint lid = gtid % __TG__;
uint D = DIM[0];
threadgroup float sh[9];
half4 yv[__ITERS__];
const device half4 *gp = (const device half4 *)(GU + row * 2 * D);
const device half4 *up = (const device half4 *)(GU + row * 2 * D + D);
float amax = 0.0f;
#pragma unroll
for (uint j = 0; j < __ITERS__; ++j) {
  uint i = lid + j * __TG__;
  half4 g4 = gp[i];
  half4 u4 = up[i];
  float4 y4 = float4(g4) / (1.0f + exp(-float4(g4))) * float4(u4);
  yv[j] = half4(y4);
  amax = max(amax, max(max(abs(y4.x), abs(y4.y)), max(abs(y4.z), abs(y4.w))));
}
float s = tg_max(amax, sh, lid) / 127.0f;
if (s == 0.0f) s = 1.0f;
if (lid == 0) S[row] = s;
float inv = 1.0f / s;
#pragma unroll
for (uint j = 0; j < __ITERS__; ++j) {
  uint i = lid + j * __TG__;
  float4 y4 = float4(yv[j]);
  int4 q4 = int4(clamp(round(y4 * inv), -128.0f, 127.0f));
  device int8_t *o = Q + row * D + i * 4;
  o[0] = int8_t(q4.x); o[1] = int8_t(q4.y);
  o[2] = int8_t(q4.z); o[3] = int8_t(q4.w);
}
