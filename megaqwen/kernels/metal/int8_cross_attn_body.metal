// CTA = 4 warps (64 queries).  Each warp owns 16 queries; the CTA shares one
// K tile and one V^T tile per key block in threadgroup memory.

uint gtid = thread_position_in_grid.x;
uint lid = gtid % 32;
uint warp_global = gtid / 32;
uint tid = gtid % 128;
uint cta = warp_global / 4;
uint w = warp_global % 4;

uint Hq = HQ[0];
uint Hk = HK[0];
uint L1 = L1a[0];
uint L2 = L2a[0];
uint VLEN = VLENa[0];

uint qb = cta / Hq;
uint qh = cta % Hq;
uint kvh = qh / (Hq / Hk);
uint q_base = qb * 64 + w * 16;
bool active = q_base < L1;
uint q_row = active ? q_base : 0;

short2 sc = nax_get_coord(ushort(lid));
int row0 = sc.y;
int col0 = sc.x;

threadgroup int8_t k_smem[kBN * kD];
threadgroup int8_t v_smem[kD * kBN];
threadgroup float s_smem[4 * kBM * kBN];
threadgroup float p_smem[4 * kBM * kBN];
threadgroup float sv_smem[kD];
threadgroup float mv_smem[kD];
threadgroup float m_smem[4 * kBM];
threadgroup float l_smem[4 * kBM];
threadgroup float sp_smem[4 * kBM];
threadgroup float alpha_smem[4 * kBM];
threadgroup float rs_smem[4 * kBM];

threadgroup float *s_w = s_smem + w * kBM * kBN;
threadgroup float *p_w = p_smem + w * kBM * kBN;
threadgroup float *m_w = m_smem + w * kBM;
threadgroup float *l_w = l_smem + w * kBM;
threadgroup float *sp_w = sp_smem + w * kBM;
threadgroup float *alpha_w = alpha_smem + w * kBM;
threadgroup float *rs_w = rs_smem + w * kBM;

if (lid < kBM) {
  m_w[lid] = -INFINITY;
  l_w[lid] = 0.0f;
}
if (w == 0) {
  for (int d = lid; d < kD; d += 32) {
    sv_smem[d] = SV[kvh * kD + d];
    mv_smem[d] = MV[kvh * kD + d];
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

float o_frag[4][2][8];
for (int nt = 0; nt < 4; nt++)
  for (int t = 0; t < 2; t++)
    for (int i = 0; i < kElemsPerFrag; i++) o_frag[nt][t][i] = 0.0f;

const device int8_t *Qh = Q + (qh * L1 + q_row) * kD;
const device float *sqh = SQ + qh;
const device int8_t *Kh = K + kvh * L2 * kD;
const device float *skh = SK + kvh;
const device int8_t *Vh = V + kvh * kD * L2;

constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    16, 32, 16, false, true, true,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> gemm_op;
auto ct_a = gemm_op.get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
auto ct_b = gemm_op.get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
auto ct_c = gemm_op.get_destination_cooperative_tensor<
    MQ_MPP_TYPE(ct_a), MQ_MPP_TYPE(ct_b), int32_t>();

for (uint j0 = 0; j0 < L2; j0 += kBN) {
  // ---- cooperative load K tile [32,128] and V^T tile [128,32] ----
  const device int8_t *Kt = Kh + j0 * kD;
  for (int idx = int(tid); idx < kBN * kD; idx += 128) k_smem[idx] = Kt[idx];
  const device int8_t *Vt = Vh + j0;
  for (int idx = int(tid); idx < kD * kBN; idx += 128) {
    int d = idx / kBN;
    int c = idx % kBN;
    v_smem[idx] = Vt[d * int(L2) + c];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  int valid = min(kBN, int(VLEN) - int(j0));

  {
    // ---- QK^T ----
    int32_t c_frag[2][8];
    for (int t = 0; t < 2; t++)
      for (int i = 0; i < kElemsPerFrag; i++) c_frag[t][i] = 0;

    for (int kk = 0; kk < kD; kk += 16) {
      int8_t a_frag[8], b0[8], b1[8];
      nax_frag_load(a_frag, Qh, kD, sc, 0, short(kk));
      nax_frag_load_tg(b0, k_smem, kD, sc, 0, short(kk));
      nax_frag_load_tg(b1, k_smem, kD, sc, 16, short(kk));
      for (int i = 0; i < kElemsPerFrag; i++) ct_a[i] = a_frag[i];
      for (int i = 0; i < kElemsPerFrag; i++) {
        ct_b[i] = b0[i];
        ct_b[kElemsPerFrag + i] = b1[i];
      }
      for (int i = 0; i < kElemsPerFrag; i++) {
        ct_c[i] = c_frag[0][i];
        ct_c[kElemsPerFrag + i] = c_frag[1][i];
      }
      gemm_op.run(ct_a, ct_b, ct_c);
      for (int i = 0; i < kElemsPerFrag; i++) {
        c_frag[0][i] = ct_c[i];
        c_frag[1][i] = ct_c[kElemsPerFrag + i];
      }
    }

    float s_val[2][8];
    for (int t = 0; t < 2; t++) {
      int n_off = t * 16;
      for (int i = 0; i < kElemsPerFrag; i++) {
        int r = row0 + (i / 4) * 8;
        int c = n_off + col0 + (i % 4);
        float val = -INFINITY;
        if (c < valid) {
          val = float(c_frag[t][i]) * sqh[(q_row + r) * Hq] * skh[(j0 + c) * Hk] * kRsqrtD;
        }
        s_val[t][i] = val;
        s_w[r * kBN + c] = val;
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (lid < kBM) {
      float mx = -INFINITY;
      for (int c = 0; c < kBN; c++) mx = max(mx, s_w[lid * kBN + c]);
      float mo = m_w[lid];
      float mn = max(mo, mx);
      m_w[lid] = mn;
      alpha_w[lid] = exp(mo - mn);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    float p_val[2][8];
    for (int t = 0; t < 2; t++) {
      int n_off = t * 16;
      for (int i = 0; i < kElemsPerFrag; i++) {
        int r = row0 + (i / 4) * 8;
        int c = n_off + col0 + (i % 4);
        float p = exp(s_val[t][i] - m_w[r]);
        p_val[t][i] = p;
        p_w[r * kBN + c] = p;
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (lid < kBM) {
      float sum = 0.0f, mxp = 0.0f;
      for (int c = 0; c < kBN; c++) {
        float p = p_w[lid * kBN + c];
        sum += p;
        mxp = max(mxp, p);
      }
      float sp = mxp > 0.0f ? mxp / 127.0f : 1.0f;
      sp_w[lid] = sp;
      rs_w[lid] = sum;
      l_w[lid] = alpha_w[lid] * l_w[lid] + sum;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    int8_t p_frag[2][8];
    for (int t = 0; t < 2; t++) {
      for (int i = 0; i < kElemsPerFrag; i++) {
        int r = row0 + (i / 4) * 8;
        float q = round(p_val[t][i] / sp_w[r]);
        q = clamp(q, -128.0f, 127.0f);
        p_frag[t][i] = int8_t(q);
      }
    }

    for (int nt = 0; nt < 4; nt++) {
      int32_t pv_c[2][8];
      for (int t = 0; t < 2; t++)
        for (int i = 0; i < kElemsPerFrag; i++) pv_c[t][i] = 0;

      for (int kk = 0; kk < 2; kk++) {
        int8_t b0[8], b1[8];
        const threadgroup int8_t *vt = v_smem + (nt * 32) * kBN;
        nax_frag_load_tg(b0, vt, kBN, sc, 0, short(kk * 16));
        nax_frag_load_tg(b1, vt, kBN, sc, 16, short(kk * 16));
        for (int i = 0; i < kElemsPerFrag; i++) ct_a[i] = p_frag[kk][i];
        for (int i = 0; i < kElemsPerFrag; i++) {
          ct_b[i] = b0[i];
          ct_b[kElemsPerFrag + i] = b1[i];
        }
        for (int i = 0; i < kElemsPerFrag; i++) {
          ct_c[i] = pv_c[0][i];
          ct_c[kElemsPerFrag + i] = pv_c[1][i];
        }
        gemm_op.run(ct_a, ct_b, ct_c);
        for (int i = 0; i < kElemsPerFrag; i++) {
          pv_c[0][i] = ct_c[i];
          pv_c[1][i] = ct_c[kElemsPerFrag + i];
        }
      }

      for (int t = 0; t < 2; t++) {
        for (int i = 0; i < kElemsPerFrag; i++) {
          int r = row0 + (i / 4) * 8;
          int d = nt * 32 + t * 16 + col0 + (i % 4);
          o_frag[nt][t][i] = alpha_w[r] * o_frag[nt][t][i]
                           + sp_w[r] * sv_smem[d] * float(pv_c[t][i])
                           + mv_smem[d] * rs_w[r];
        }
      }
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
}

if (active) {
  for (int nt = 0; nt < 4; nt++) {
    for (int t = 0; t < 2; t++) {
      for (int i = 0; i < kElemsPerFrag; i++) {
        int r = row0 + (i / 4) * 8;
        int qi = int(q_base) + r;
        if (qi < int(L1)) {
          int d = nt * 32 + t * 16 + col0 + (i % 4);
          Oout[((qi * int(Hq)) + int(qh)) * kD + d] = half(o_frag[nt][t][i] / l_w[r]);
        }
      }
    }
  }
}
