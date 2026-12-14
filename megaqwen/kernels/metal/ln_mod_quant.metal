// Vectorized LayerNorm + modulation + per-row int8 quantize.
// __TG__ threads own one row, each holding __ITERS__ half4 chunks of X and of
// the resulting y in registers; f32 statistics and the cross-warp reductions
// are __SUMFN__ / __MAXFN__.
uint gtid = thread_position_in_grid.x;
uint row = gtid / __TG__;
uint lid = gtid % __TG__;
uint D = DIM[0];
threadgroup float sh[9];
__SCALE_ROW__
const device half4 *xp = (const device half4 *)(X + row * D);
const device half4 *scp = (const device half4 *)sp;
float sum = 0.0f, sum2 = 0.0f;
half4 xv[__ITERS__];
#pragma unroll
for (uint j = 0; j < __ITERS__; ++j) {
  uint i = lid + j * __TG__;
  half4 x4 = xp[i];
  xv[j] = x4;
  float4 f4 = float4(x4);
  sum += f4.x + f4.y + f4.z + f4.w;
  sum2 += dot(f4, f4);
}
float mean = __SUMFN__(sum__ARGS__) / float(D);
float var = __SUMFN__(sum2__ARGS__) / float(D) - mean * mean;
float rstd = rsqrt(var + 1e-6f);
float amax = 0.0f;
half4 yv[__ITERS__];
#pragma unroll
for (uint j = 0; j < __ITERS__; ++j) {
  uint i = lid + j * __TG__;
  float4 y4 = (float4(xv[j]) - mean) * rstd * (1.0f + float4(scp[i]));
  yv[j] = half4(y4);
  amax = max(amax, max(max(abs(y4.x), abs(y4.y)), max(abs(y4.z), abs(y4.w))));
}
float s = __MAXFN__(amax__ARGS__) / 127.0f;
if (s == 0.0f) s = 1.0f;
if (lid == 0) S[row] = s;
float inv = 1.0f / s;
#pragma unroll
for (uint j = 0; j < __ITERS__; ++j) {
  uint i = lid + j * __TG__;
  int4 q4 = int4(clamp(round(float4(yv[j]) * inv), -128.0f, 127.0f));
  device int8_t *o = Q + row * D + i * 4;
  o[0] = int8_t(q4.x); o[1] = int8_t(q4.y);
  o[2] = int8_t(q4.z); o[3] = int8_t(q4.w);
}
