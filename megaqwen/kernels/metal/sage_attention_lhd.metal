// Sage attention over the production [L,H,D] cache layout.
//
// Unlike sage_attention.metal (which needs a [B,H,L,D] contiguous adapter),
// this kernel builds explicitly strided cooperative tensors for Q/K/V and
// writes the output back in [L,H,D].  No transpose/contiguous copies, no
// expanded per-token K scales, and no Q padding: the trailing partial Q tile
// is handled by MPP's sliced tensor extent.
uint3 gid = thread_position_in_grid;
uint tx = gid.x;
uint lane = tx % 32;
uint sgid = (tx % (32 * SGS)) / 32;
uint tgx = tx / (32 * SGS);
uint bh = gid.y;
uint q0 = (tgx * SGS + sgid) * BQ;
if (q0 >= __LQ__) return;

uint H = __H__;
uint iLq = __LQ__, iLkv = __LKV__, iLkp = __LKP__;
const int row_stride = int(H * SAGE_D);

// [L,H,D] with D contiguous: extent (D, L), strides (1, H*D).
device int8_t *Qd = const_cast<device int8_t *>(Q);
device int8_t *Kd = const_cast<device int8_t *>(K);
device half *Vd = const_cast<device half *>(V);
auto gQ = tensor(Qd + (size_t)bh * SAGE_D,
                 dextents<int32_t, 2>(SAGE_D, int(iLq)),
                 array<int32_t, 2>{1, row_stride});
// Use MLX's runtime extent for *both* tensor views and loop bounds.
// Constant extents make the long non-causal loop substantially slower on M5 Pro.
auto gK = tensor(Kd + (size_t)bh * SAGE_D,
                 dextents<int32_t, 2>(SAGE_D, K_shape[0]),
                 array<int32_t, 2>{1, row_stride});
auto gV = tensor(Vd + (size_t)bh * SAGE_D,
                 dextents<int32_t, 2>(SAGE_D, K_shape[0]),
                 array<int32_t, 2>{1, row_stride});
auto sqb = SQ + (size_t)bh;
auto skb = SK + (size_t)bh;

auto tQ = gQ.slice(0, int(q0));
constexpr auto qk_d = matmul2d_descriptor(BQ, BKV, SAGE_D, false, true, true,
                                          matmul2d_descriptor::mode::multiply);
matmul2d<qk_d, metal::execution_simdgroup> qk_op;
auto cS = qk_op.get_destination_cooperative_tensor<MQ_MPP_TYPE(tQ), MQ_MPP_TYPE(gK), int32_t>();

constexpr auto pv_d = matmul2d_descriptor(BQ, 64, BKV, false, false, true,
                                          matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<pv_d, metal::execution_simdgroup> pv_op;
auto cP = pv_op.get_left_input_cooperative_tensor<half, half, float>();
auto cOa = pv_op.get_destination_cooperative_tensor<MQ_MPP_TYPE(cP), MQ_MPP_TYPE(gV), float>();
auto cOb = pv_op.get_destination_cooperative_tensor<MQ_MPP_TYPE(cP), MQ_MPP_TYPE(gV), float>();

const int l = int(lane);
const int rbase = ((l >> 1) & 3) + 4 * ((l >> 4) & 1);
const int cbase = (l & 1) * 4 + ((l >> 3) & 1) * 8;
const float sq0 = sqb[min(int(q0) + rbase, int(iLq) - 1) * H] * SCALE[0];
const float sq1 = sqb[min(int(q0) + rbase + 8, int(iLq) - 1) * H] * SCALE[0];

#pragma unroll
for (ushort i = 0; i < 32; ++i) { cOa[i] = 0.0f; cOb[i] = 0.0f; }

float m0 = -INFINITY, m1 = -INFINITY;
float l0 = 0.0f, l1 = 0.0f;
float a0 = 0.0f, a1 = 0.0f;

int jmax = K_shape[0];
#if MQ_ROW_ENDS
// Exclusive visibility ends are nondecreasing. Even a tile straddling
// a text/image boundary can stop at its last query's final visible block.
const int first = min(int(iLkv), ENDS[q0]);
const int end0 = min(int(iLkv), ENDS[min(int(q0) + rbase, int(iLq) - 1)]);
const int end1 = min(int(iLkv), ENDS[min(int(q0) + rbase + 8, int(iLq) - 1)]);
jmax = min(int(iLkv), ENDS[min(int(q0) + BQ - 1, int(iLq) - 1)]);
#endif
if (__CAUSAL__) {
  int qend = int(q0) + BQ + __QOFF__;
  jmax = min(int(iLkp), ((qend + BKV - 1) / BKV) * BKV);
}

#if MQ_PREFIX
// Switch buffers once, not on every tile. Keep the same online softmax.
#pragma unroll
for (int part = 0; part < 2; ++part) {
  auto kp = part ? Kd : const_cast<device int8_t *>(PK);
  auto vp = part ? Vd : const_cast<device half *>(PV);
  auto skb = (part ? SK : PSK) + (size_t)bh;
  // Runtime extents avoid the slow constant-bound two-loop specialization.
  int jmax = part ? K_shape[0] : PK_shape[0];
  int iLkv = part ? __LKV__ - MQ_PREFIX : MQ_PREFIX;
  auto gK = tensor(kp + (size_t)bh * SAGE_D, dextents<int32_t, 2>(SAGE_D, jmax),
                   array<int32_t, 2>{1, row_stride});
  auto gV = tensor(vp + (size_t)bh * SAGE_D, dextents<int32_t, 2>(SAGE_D, jmax),
                   array<int32_t, 2>{1, row_stride});
#endif
for (int j0 = 0; j0 < jmax; j0 += BKV) {
  auto tK = gK.slice(0, j0);
  auto tVa = gV.slice(0, j0);
  auto tVb = gV.slice(64, j0);
  qk_op.run(tQ, tK, cS);

#if MQ_ROW_ENDS
  bool last = j0 + BKV > first;
#else
  bool last = (j0 + BKV > int(iLkv)) || (__CAUSAL__ && j0 + BKV > int(q0));
#endif
  if (last) {
#pragma unroll
    for (ushort i = 0; i < 32; ++i) {
      int col = cbase + (i & 3) + 16 * (i >> 3);
#if MQ_ROW_ENDS
      bool bad = j0 + col >= (((i >> 2) & 1) ? end1 : end0);
#else
      int row = rbase + 8 * int((i >> 2) & 1);
      bool bad = (j0 + col >= int(iLkv));
      if (__CAUSAL__ && j0 + col > int(q0) + row + __QOFF__) bad = true;
#endif
      if (bad) cS[i] = INT_MIN / 2;
    }
  }

  const float sk = skb[(j0 / BKV) * H];
  float c0 = sq0 * sk, c1 = sq1 * sk;
#if MQ_ROW_ENDS
  // A row can finish earlier than its tile. All its scores in later
  // blocks are negative sentinels: force -inf even for tiny input scales.
  if (j0 >= end0) c0 = INFINITY;
  if (j0 >= end1) c1 = INFINITY;
#endif
  float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
  for (ushort i = 0; i < 32; ++i) {
    float v = float(cS[i]);
    if ((i >> 2) & 1) mx1 = max(mx1, v);
    else mx0 = max(mx0, v);
  }
  float f0 = mx0 * c0, f1 = mx1 * c1;
  f0 = max(f0, simd_shuffle_xor(f0, ushort(1)));
  f0 = max(f0, simd_shuffle_xor(f0, ushort(8)));
  f1 = max(f1, simd_shuffle_xor(f1, ushort(1)));
  f1 = max(f1, simd_shuffle_xor(f1, ushort(8)));

  bool rescale = false;
  float nm0 = max(m0, f0), nm1 = max(m1, f1);
  rescale = rescale || (nm0 > m0) || (nm1 > m1);
  a0 = (m0 == -INFINITY) ? 0.0f : fast::exp(m0 - nm0);
  a1 = (m1 == -INFINITY) ? 0.0f : fast::exp(m1 - nm1);
  m0 = nm0; m1 = nm1;
  rescale = simd_any(rescale);

  float ps0 = 0.0f, ps1 = 0.0f;
#pragma unroll
  for (ushort i = 0; i < 32; ++i) {
    bool g = (i >> 2) & 1;
    float c = (g ? c1 : c0);
    float p = sage_exp(float(cS[i]) * c - (g ? m1 : m0));
    if (g) ps1 += p; else ps0 += p;
    cP[i] = half(p);
  }
  ps0 += simd_shuffle_xor(ps0, ushort(1));
  ps0 += simd_shuffle_xor(ps0, ushort(8));
  ps1 += simd_shuffle_xor(ps1, ushort(1));
  ps1 += simd_shuffle_xor(ps1, ushort(8));
  l0 = l0 * a0 + ps0;
  l1 = l1 * a1 + ps1;

  if (rescale) {
#pragma unroll
    for (ushort i = 0; i < 32; ++i) {
      float a = ((i >> 2) & 1) ? a1 : a0;
      cOa[i] *= a; cOb[i] *= a;
    }
  }

  pv_op.run(cP, tVa, cOa);
  pv_op.run(cP, tVb, cOb);
}
#if MQ_PREFIX
}
#endif

device half *Ob = O;
const float li0 = 1.0f / max(l0, 1e-20f);
const float li1 = 1.0f / max(l1, 1e-20f);
#pragma unroll
for (ushort i = 0; i < 32; ++i) {
  int g = (i >> 2) & 1;
  int col = cbase + (i & 3) + 16 * (i >> 3);
  int row = rbase + 8 * g;
  if (q0 + row >= iLq) continue;
  float inv = g ? li1 : li0;
  size_t idx = ((size_t)(q0 + row) * H + bh) * SAGE_D + col;
  Ob[idx] = half(clamp(cOa[i] * inv, -65504.0f, 65504.0f));
  Ob[idx + 64] = half(clamp(cOb[i] * inv, -65504.0f, 65504.0f));
}
