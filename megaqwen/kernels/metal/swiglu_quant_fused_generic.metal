// Fallback for D not divisible by the vectorized kernel's tile. Reads the two
// halves of the [M, 2*D] gate/up GEMM output in place.
uint gtid = thread_position_in_grid.x;
uint row = gtid / 32;
uint lid = gtid % 32;
uint D = DIM[0];
const device half *gp = GU + row * 2 * D;
const device half *up = gp + D;
float amax = 0.0f;
for (uint i = lid; i < D; i += 32) {
  float g = float(gp[i]);
  float y = (g / (1.0f + exp(-g))) * float(up[i]);
  amax = max(amax, abs(y));
}
float s = simd_max(amax) / 127.0f;
if (s == 0.0f) s = 1.0f;
if (lid == 0) S[row] = s;
float inv = 1.0f / s;
for (uint i = lid; i < D; i += 32) {
  float g = float(gp[i]);
  float y = (g / (1.0f + exp(-g))) * float(up[i]);
  Q[row * D + i] = int8_t(clamp(round(y * inv), -128.0f, 127.0f));
}
