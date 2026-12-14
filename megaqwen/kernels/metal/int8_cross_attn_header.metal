// Int8 cross-attention (no mask), Metal 4 TensorOps.
// Q: [Hq, L1, D] int8, sq: [L1, Hq]
// K: [Hk, L2, D] int8, sk: [L2, Hk]
// V: [Hk, D, L2] int8 (V^T), sv/mv: [Hk, D]
// O: [L1, Hq, D] half
//
// One warp per 16 queries.  Key tiles are 32 wide.  The kernel keeps the
// online-softmax state in threadgroup memory, so the per-warp accumulator is
// small and the code stays readable.

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

constant constexpr short kElemsPerFrag = 8;
constant constexpr short kElemCols = 4;
constant constexpr short kElemRowsJump = 8;
constant constexpr int kD = 128;
constant constexpr int kBM = 16;
constant constexpr int kBN = 32;
constant constexpr float kRsqrtD = 0.08838834764831845f; // 1/sqrt(128)

inline short2 nax_get_coord(ushort lid) {
  short qid = short(lid >> 2);
  short fm = ((qid & 4) | ((short(lid) >> 1) & 3));
  short fn = ((qid & 2) | (short(lid) & 1)) * 4;
  return short2{fn, fm};
}

template <typename T>
inline void nax_frag_load(thread T *dst, const device T *src, int ld, short2 sc,
                          short off_m = 0, short off_n = 0) {
  src += (sc.y + off_m) * ld + (sc.x + off_n);
  for (short i = 0; i < 2; i++) {
    for (short j = 0; j < kElemCols; j++) {
      dst[i * kElemCols + j] = src[(i * kElemRowsJump) * ld + j];
    }
  }
}

template <typename T>
inline void nax_frag_load_tg(thread T *dst, const threadgroup T *src, int ld, short2 sc,
                             short off_m = 0, short off_n = 0) {
  src += (sc.y + off_m) * ld + (sc.x + off_n);
  for (short i = 0; i < 2; i++) {
    for (short j = 0; j < kElemCols; j++) {
      dst[i * kElemCols + j] = src[(i * kElemRowsJump) * ld + j];
    }
  }
}
