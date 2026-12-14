// Scalar fallback for row widths that cannot use the vectorized kernel.
uint gtid = thread_position_in_grid.x;
uint row = gtid / 32;
uint lid = gtid % 32;
uint D = DIM[0];

const device half *xp = X + row * D;
float amax = 0.0f;
for (uint i = lid; i < D; i += 32) amax = max(amax, abs(float(xp[i])));
float s = simd_max(amax) / 127.0f;
if (s == 0.0f) s = 1.0f;
if (lid == 0) S[row] = s;
float inv = 1.0f / s;
for (uint i = lid; i < D; i += 32) {
  Q[row * D + i] = int8_t(clamp(round(float(xp[i]) * inv), -128.0f, 127.0f));
}
