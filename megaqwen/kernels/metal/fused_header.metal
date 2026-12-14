#include <metal_stdlib>
using namespace metal;

// Two-stage cross-warp reductions. ``sh`` needs 9 floats: slots 0..7 hold the
// per-warp partials and slot 8 holds the result. Fewer than 8 warps are handled
// by initializing every slot before the first write. Using a dedicated result
// slot avoids a read/write race when two reductions are called back to back.
inline float tg_sum(float v, threadgroup float *sh, uint lid) {
  if (lid < 8) sh[lid] = 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float s = simd_sum(v);
  if ((lid & 31) == 0) sh[lid >> 5] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lid < 32) {
    float x = (lid < 8) ? sh[lid] : 0.0f;
    x = simd_sum(x);
    if (lid == 0) sh[8] = x;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return sh[8];
}

inline float tg_max(float v, threadgroup float *sh, uint lid) {
  if (lid < 8) sh[lid] = -INFINITY;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float s = simd_max(v);
  if ((lid & 31) == 0) sh[lid >> 5] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lid < 32) {
    float x = (lid < 8) ? sh[lid] : -INFINITY;
    x = simd_max(x);
    if (lid == 0) sh[8] = x;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return sh[8];
}
