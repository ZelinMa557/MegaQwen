// Scalar fallback for row widths that cannot use the vectorized kernel.
uint gtid = thread_position_in_grid.x;
uint row = gtid / 32;
uint lid = gtid % 32;
uint D = DIM[0];

const device half *xp = X + row * D;
__SCALE_ROW__
float sum = 0.0f, sum2 = 0.0f;
for (uint i = lid; i < D; i += 32) {
  float v = float(xp[i]);
  sum += v;
  sum2 += v * v;
}
float mean = simd_sum(sum) / float(D);
float var = simd_sum(sum2) / float(D) - mean * mean;
float rstd = rsqrt(var + 1e-6f);

float amax = 0.0f;
for (uint i = lid; i < D; i += 32) {
  float y = (float(xp[i]) - mean) * rstd * (1.0f + float(sp[i]));
  amax = max(amax, abs(y));
}
float s = simd_max(amax) / 127.0f;
if (s == 0.0f) s = 1.0f;
if (lid == 0) S[row] = s;

for (uint i = lid; i < D; i += 32) {
  float y = (float(xp[i]) - mean) * rstd * (1.0f + float(sp[i]));
  Q[row * D + i] = int8_t(clamp(round(y / s), -128.0f, 127.0f));
}
