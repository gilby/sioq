// SiOQ v0.8 Hadamard Direct-to-INT8 (HINT4_U4_LINEAR + HINT8_G128 + INT8_G128)
// Metal 4.1 NAX (int8 x int8 -> int32) & Bandwidth-Bound Decode Kernels for GLM-5.3-Flash.
#include <metal_stdlib>
#include <metal_simdgroup>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

#define HINT_UNROLL _Pragma("clang loop unroll(full)")
constant constexpr float HINT_INV_SQRT128 = 0.08838834764831845f; // 1 / sqrt(128)
constant constexpr int HINT_MAX_ROWS = 16;

// Exact GLM clipped SwiGLU helper (matches glm_glue.metal bit-for-bit)
inline bfloat hint_sigmoid_bf(bfloat x) {
  const float ax = metal::fabs(float(x));
  const bfloat e = bfloat(metal::exp(ax));
  const bfloat y = bfloat(1.0f) / (bfloat(1.0f) + e);
  return (x < bfloat(0.0f)) ? y : (bfloat(1.0f) - y);
}

inline bfloat hint_swiglu_bf(float g, float u, float lim_in) {
  const float lim = float(bfloat(lim_in));
  const bfloat gt = bfloat(metal::min(g, lim));
  const bfloat up = bfloat(metal::min(metal::max(u, -lim), lim));
  const bfloat sl = gt * hint_sigmoid_bf(gt);
  return sl * up;
}

// ============================================================================
// 1. Online FWHT-128 Helpers (32 lanes x 4 floats = 128 elements, zero TG mem)
// ============================================================================

inline void hint_fwht128_simd(thread float (&v)[4], uint lane) {
  // Stage 1 (stride 1)
  {
    const float a0 = v[0] + v[1], b0 = v[0] - v[1];
    const float a1 = v[2] + v[3], b1 = v[2] - v[3];
    v[0] = a0; v[1] = b0; v[2] = a1; v[3] = b1;
  }
  // Stage 2 (stride 2)
  {
    const float a0 = v[0] + v[2], b0 = v[0] - v[2];
    const float a1 = v[1] + v[3], b1 = v[1] - v[3];
    v[0] = a0; v[2] = b0; v[1] = a1; v[3] = b1;
  }
  // Stages 3..7 (strides 4, 8, 16, 32, 64 across 32 simd lanes)
  HINT_UNROLL
  for (ushort mask = 1u; mask <= 16u; mask <<= 1u) {
    const bool hi = (lane & mask) != 0u;
    HINT_UNROLL
    for (int i = 0; i < 4; ++i) {
      const float other = simd_shuffle_xor(v[i], mask);
      v[i] = hi ? (other - v[i]) : (v[i] + other);
    }
  }
  HINT_UNROLL
  for (int i = 0; i < 4; ++i) v[i] *= HINT_INV_SQRT128;
}

struct HintFwhtArgs {
  uint rows;
  uint k;
  uint ldx;
  uint pad;
};

// Decode activation transform: X [rows, ldx] bf16 -> X_rot [rows, k] f32 (exact, 0 quant error)
// Grid: (k / 128, rows, 1), TG: (32, 1, 1)
[[kernel]] void glm_hint_fwht_f32(
    const device bfloat* X     [[buffer(0)]],
    const device int8_t* SIGNS [[buffer(1)]],
    device float*        XROT  [[buffer(2)]],
    constant HintFwhtArgs& a   [[buffer(3)]],
    uint3 tgid                 [[threadgroup_position_in_grid]],
    uint  lane                 [[thread_index_in_simdgroup]]) {
  const uint blk = tgid.x;
  const uint row = tgid.y;
  if (row >= a.rows) return;
  const uint k0 = blk * 128u + lane * 4u;
  const device bfloat* xp = X + size_t(row) * a.ldx + k0;
  const device int8_t* sp = SIGNS + k0;
  float v[4];
  HINT_UNROLL
  for (int i = 0; i < 4; ++i) v[i] = float(xp[i]) * float(sp[i]);
  hint_fwht128_simd(v, lane);
  device float4* dst = (device float4*)(XROT + size_t(row) * a.k + k0);
  *dst = float4(v[0], v[1], v[2], v[3]);
}

struct HintFwhtDualArgs {
  uint rows0;
  uint rows1;
  uint k;
  uint pad;
};

// Dual online FWHT128(BF16) -> FP32 for MoE act[slots, N] + acts[rows, N] in ONE launch!
// Grid: (k/128, rows0 + rows1, 1), TG: (32, 1, 1)
[[kernel]] void glm_hint_fwht_f32_dual(
    const device bfloat* X0    [[buffer(0)]],
    const device bfloat* X1    [[buffer(1)]],
    const device int8_t* SIGNS [[buffer(2)]],
    device float*        Y0    [[buffer(3)]],
    device float*        Y1    [[buffer(4)]],
    constant HintFwhtDualArgs& a [[buffer(5)]],
    uint3 tgid                 [[threadgroup_position_in_grid]],
    uint  lane                 [[thread_index_in_simdgroup]]) {
  const uint blk = tgid.x;
  const uint gy = tgid.y;
  const bool is1 = (gy >= a.rows0);
  const uint row = is1 ? (gy - a.rows0) : gy;
  if (is1 && row >= a.rows1) return;
  const uint k0 = blk * 128u + lane * 4u;
  const device bfloat* xp = (is1 ? X1 : X0) + size_t(row) * a.k + k0;
  const device int8_t* sp = SIGNS + k0;
  float v[4];
  HINT_UNROLL
  for (int i = 0; i < 4; ++i) v[i] = float(xp[i]) * float(sp[i]);
  hint_fwht128_simd(v, lane);
  device float4* dst = (device float4*)((is1 ? Y1 : Y0) + size_t(row) * a.k + k0);
  *dst = float4(v[0], v[1], v[2], v[3]);
}

// Prefill activation transform: X [rows, ldx] bf16 -> A_i8 [rows, k] int8 + A_sc [rows, k/128] f32
// Grid: (k / 128, rows, 1), TG: (32, 1, 1)
[[kernel]] void glm_hint_fwht_quant_i8(
    const device bfloat* X     [[buffer(0)]],
    const device int8_t* SIGNS [[buffer(1)]],
    device int8_t*       A_I8  [[buffer(2)]],
    device float*        A_SC  [[buffer(3)]],
    constant HintFwhtArgs& a   [[buffer(4)]],
    uint3 tgid                 [[threadgroup_position_in_grid]],
    uint  lane                 [[thread_index_in_simdgroup]]) {
  const uint blk = tgid.x;
  const uint row = tgid.y;
  if (row >= a.rows) return;
  const uint k0 = blk * 128u + lane * 4u;
  const device bfloat* xp = X + size_t(row) * a.ldx + k0;
  const device int8_t* sp = SIGNS + k0;
  float v[4];
  HINT_UNROLL
  for (int i = 0; i < 4; ++i) v[i] = float(xp[i]) * float(sp[i]);
  hint_fwht128_simd(v, lane);
  const float lmax = metal::max(metal::max(metal::fabs(v[0]), metal::fabs(v[1])),
                                metal::max(metal::fabs(v[2]), metal::fabs(v[3])));
  const float amax = simd_max(lmax);
  const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
  const float inv_sc = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
  if (lane == 0u) A_SC[size_t(row) * (a.k >> 7u) + blk] = sc;
  char4 q;
  q.x = int8_t(metal::clamp(metal::rint(v[0] * inv_sc), -127.0f, 127.0f));
  q.y = int8_t(metal::clamp(metal::rint(v[1] * inv_sc), -127.0f, 127.0f));
  q.z = int8_t(metal::clamp(metal::rint(v[2] * inv_sc), -127.0f, 127.0f));
  q.w = int8_t(metal::clamp(metal::rint(v[3] * inv_sc), -127.0f, 127.0f));
  *(device char4*)(A_I8 + size_t(row) * a.k + k0) = q;
}

// ============================================================================
// 2. Direct-to-INT8 Metal 4.1 NAX Prefill: HINT8_G128 Dense GEMM
//    Y [rows, ldy] = (A_i8 [rows, K] * W_i8 [N, K]^T) * (A_sc * W_sc)
//    Tile: BM=64, BN=64, BK=128 (4 simdgroups = 128 threads, 2x 16x32x64 int8 MMA/blk)
// ============================================================================

struct HintMmArgs {
  int rows;
  int n;
  int k;
  int ldy;
  int experts;
  int topk;
  float lim;
  int pad;
};

// Grid: (ceil(N/64) * ceil(rows/64), 1, 1) with column-grouped tile order, TG: (128, 1, 1)
[[kernel]] void glm_hint8_mm_nax(
    const device int8_t* A_I8 [[buffer(0)]],
    const device float*  A_SC [[buffer(1)]],
    const device int8_t* W_I8 [[buffer(2)]],
    const device half*   W_SC [[buffer(3)]],
    device bfloat*       Y    [[buffer(4)]],
    constant HintMmArgs& a    [[buffer(5)]],
    uint3 tgid                [[threadgroup_position_in_grid]],
    uint  sg                  [[simdgroup_index_in_threadgroup]],
    uint  lane                [[thread_index_in_simdgroup]]) {
  constexpr int GT_GROUP = 32;
  const int T = (a.rows + 63) / 64;
  const int NC = (a.n + 63) / 64;
  const int L = int(tgid.x);
  const int g = L / (T * GT_GROUP);
  const int gl = metal::min(GT_GROUP, NC - g * GT_GROUP);
  const int rem = L - g * T * GT_GROUP;
  const int row0 = (rem / gl) * 64;
  const int col0 = (g * GT_GROUP + rem % gl) * 64;
  const int live_rows = metal::min(64, a.rows - row0);
  const int live_cols = metal::min(64, a.n - col0);
  if (live_rows <= 0 || live_cols <= 0) return;

  threadgroup int8_t tg_a[64 * 128];
  threadgroup int8_t tg_w[64 * 128];
  threadgroup float  tg_as[64];
  threadgroup float  tg_ws[64];

  const int t = int(sg) * 32 + int(lane); // 0..127
  const int r_loc = t >> 1;               // 0..63
  const int half_k = t & 1;               // 0..1 (each thread loads 64 bytes = 4x uint4)
  const int tm = 32 * int(sg >> 1);       // 0 or 32
  const int tn = 32 * int(sg & 1);        // 0 or 32
  const int nb = a.k >> 7;

  constexpr auto shape_acc = matmul2d_descriptor(16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape_acc, execution_simdgroup> op_acc;

  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> a_ten(tg_a, dextents<int32_t, 2>(128, 64));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten(tg_w, dextents<int32_t, 2>(128, 64));
  auto a_init = a_ten.slice(0, 0);
  auto b_init = b_ten.slice(0, 0);
  auto acc_i32 = op_acc.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a_init)>,
      metal::remove_addrspace_t<decltype(b_init)>, int32_t>();
  const uint cap = acc_i32.get_capacity();

  float acc_f[2][16];
  int el_row[2][16];
  int el_col[16];
  HINT_UNROLL
  for (uint e = 0u; e < 16u; ++e) {
    acc_f[0][e] = 0.0f;
    acc_f[1][e] = 0.0f;
    if (e < cap) {
      const auto idx = acc_i32.get_multidimensional_index(e);
      el_col[e] = tn + int(idx[0]);
      el_row[0][e] = tm + int(idx[1]);
      el_row[1][e] = tm + 16 + int(idx[1]);
    }
  }

  const int ar_src = row0 + (r_loc < live_rows ? r_loc : 0);
  const int wr_src = col0 + (r_loc < live_cols ? r_loc : 0);
  const device int8_t* ap_base = A_I8 + size_t(ar_src) * a.k + half_k * 64;
  const device int8_t* wp_base = W_I8 + size_t(wr_src) * a.k + half_k * 64;
  const device float*  as_base = A_SC + size_t(ar_src) * nb;
  const device half*   ws_base = W_SC + size_t(wr_src) * nb;
  threadgroup uint4*   tga4 = (threadgroup uint4*)(tg_a + r_loc * 128 + half_k * 64);
  threadgroup uint4*   tgw4 = (threadgroup uint4*)(tg_w + r_loc * 128 + half_k * 64);

  for (int b = 0; b < nb; ++b) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device uint4* src_a = (const device uint4*)(ap_base + size_t(b) * 128);
    const device uint4* src_w = (const device uint4*)(wp_base + size_t(b) * 128);
    tga4[0] = src_a[0]; tga4[1] = src_a[1]; tga4[2] = src_a[2]; tga4[3] = src_a[3];
    tgw4[0] = src_w[0]; tgw4[1] = src_w[1]; tgw4[2] = src_w[2]; tgw4[3] = src_w[3];
    if (half_k == 0) {
      tg_as[r_loc] = as_base[b];
      tg_ws[r_loc] = float(ws_base[b]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto b0 = b_ten.slice(0, tn);
    auto b1 = b_ten.slice(64, tn);
    HINT_UNROLL
    for (int m = 0; m < 2; ++m) {
      if (tm + m * 16 >= live_rows) break;
      HINT_UNROLL
      for (uint e = 0u; e < 16u; ++e) if (e < cap) acc_i32[e] = 0;
      auto a0 = a_ten.slice(0, tm + m * 16);
      auto a1 = a_ten.slice(64, tm + m * 16);
      op_acc.run(a0, b0, acc_i32);
      op_acc.run(a1, b1, acc_i32);
      HINT_UNROLL
      for (uint e = 0u; e < 16u; ++e) {
        if (e < cap) {
          acc_f[m][e] += (tg_ws[el_col[e]] * tg_as[el_row[m][e]]) * float(acc_i32[e]);
        }
      }
    }
  }

  HINT_UNROLL
  for (int m = 0; m < 2; ++m) {
    if (tm + m * 16 >= live_rows) break;
    HINT_UNROLL
    for (uint e = 0u; e < 16u; ++e) {
      if (e < cap) {
        const int rr = el_row[m][e];
        const int cc = el_col[e];
        if (rr < live_rows && cc < live_cols) {
          Y[size_t(row0 + rr) * a.ldy + (col0 + cc)] = bfloat(acc_f[m][e]);
        }
      }
    }
  }
}

// ============================================================================
// 3. Direct-to-INT8 Metal 4.1 NAX Prefill: HINT4_U4_LINEAR MoE Gathers
// ============================================================================

// Binary search over expert offsets to map row-tile `rt` -> (expert, row, rows)
template <int BM>
inline bool hint_am_tile(const device int32_t* offs, int experts, int total_rows, int rt, uint lane,
                         thread int& expert, thread int& row, thread int& rows) {
  // Compute prefix tile counts cooperatively in 32-lane scan
  int acc_tiles = 0;
  for (int base = 0; base < experts; base += 32) {
    const int e = base + int(lane);
    int cnt = 0;
    if (e < experts) {
      const int s0 = offs[e];
      const int s1 = (e + 1 < experts) ? offs[e + 1] : total_rows;
      cnt = (s1 - s0 + BM - 1) / BM;
    }
    const int pref = simd_prefix_exclusive_sum(cnt);
    const int tot_chunk = simd_sum(cnt);
    if (rt < acc_tiles + tot_chunk) {
      const int local_rt = rt - acc_tiles;
      const bool hit = (e < experts) && (cnt > 0) && (local_rt >= pref) && (local_rt < pref + cnt);
      const uint mask = uint(static_cast<simd_vote::vote_t>(simd_ballot(hit)));
      const int winner = int(ctz(mask));
      expert = base + winner;
      const int s0 = offs[expert];
      const int s1 = (expert + 1 < experts) ? offs[expert + 1] : total_rows;
      const int w_pref = simd_broadcast(pref, ushort(winner));
      const int tile_in_e = local_rt - w_pref;
      row = s0 + tile_in_e * BM;
      rows = metal::min(BM, s1 - row);
      return rows > 0;
    }
    acc_tiles += tot_chunk;
  }
  return false;
}

// Unpack 64 HINT4_U4_LINEAR weights (32 code bytes + 2 subscale bytes) directly into int8_t[64]
inline void hint4_unpack64_to_i8(const device uchar* codes32, const device uchar* subs2, threadgroup int8_t* dst64) {
  const uchar sb0 = subs2[0];
  const uchar sb1 = subs2[1];
  const int8_t m[4] = {
      int8_t((sb0 & 0x0Fu) + 1u),
      int8_t((sb0 >> 4u) + 1u),
      int8_t((sb1 & 0x0Fu) + 1u),
      int8_t((sb1 >> 4u) + 1u),
  };
  const device uint4* cp4 = (const device uint4*)codes32;
  const uint4 v0 = cp4[0]; // 16 bytes = 32 weights (sg 0, sg 1)
  const uint4 v1 = cp4[1]; // 16 bytes = 32 weights (sg 2, sg 3)
  const uint words[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
  threadgroup char4* dst4 = (threadgroup char4*)dst64;
  HINT_UNROLL
  for (int w = 0; w < 8; ++w) {
    const uint wd = words[w];
    const int8_t mv = m[w >> 1]; // 2 uint32 words (16 weights) share each sub-scale m
    const char4 c_lo = char4(int8_t((wd & 0x0Fu) - 8), int8_t(((wd >> 4u) & 0x0Fu) - 8),
                             int8_t(((wd >> 8u) & 0x0Fu) - 8), int8_t(((wd >> 12u) & 0x0Fu) - 8));
    const char4 c_hi = char4(int8_t(((wd >> 16u) & 0x0Fu) - 8), int8_t(((wd >> 20u) & 0x0Fu) - 8),
                             int8_t(((wd >> 24u) & 0x0Fu) - 8), int8_t(((wd >> 28u) & 0x0Fu) - 8));
    dst4[2 * w + 0] = c_lo * mv;
    dst4[2 * w + 1] = c_hi * mv;
  }
}

// MoE HINT4 Gate + Up + Clipped SwiGLU (BM=32 or 64, BN_out=32 gate + 32 up = 64 weight rows)
template <int BM>
[[kernel]] void glm_hint4_gather_glu_nax(
    const device int8_t*  A_I8   [[buffer(0)]],
    const device float*   A_SC   [[buffer(1)]],
    const device uchar*   WG     [[buffer(2)]],
    const device half*    SG     [[buffer(3)]],
    const device uchar*   AG     [[buffer(4)]],
    const device uchar*   WU     [[buffer(5)]],
    const device half*    SU     [[buffer(6)]],
    const device uchar*   AU     [[buffer(7)]],
    device bfloat*        Y      [[buffer(8)]],
    const device int32_t* OFFS   [[buffer(9)]],
    const device int32_t* ORDER  [[buffer(10)]],
    constant HintMmArgs&  a      [[buffer(11)]],
    uint3 tgid                   [[threadgroup_position_in_grid]],
    uint  sg                     [[simdgroup_index_in_threadgroup]],
    uint  lane                   [[thread_index_in_simdgroup]]) {
  constexpr int SM = BM / 2;
  constexpr int TM = SM / 16; // 1 for BM=32, 2 for BM=64
  constexpr int GT_GROUP = 32;
  const int T = metal::min(a.rows, (a.rows + BM - 1) / BM + a.experts - 1);
  const int L = int(tgid.x);
  const int g = L / (T * GT_GROUP);
  const int rem = L - g * T * GT_GROUP;
  const int ct = g * GT_GROUP + rem % GT_GROUP;
  const int rt = rem / GT_GROUP;
  const int c0 = ct * 32;
  if (c0 >= a.n) return;

  int expert, row0, live_rows;
  if (!hint_am_tile<BM>(OFFS, a.experts, a.rows, rt, lane, expert, row0, live_rows)) return;

  threadgroup int8_t tg_a[BM * 128];
  threadgroup int8_t tg_w[64 * 128]; // rows 0..31: gate[c0..c0+31], rows 32..63: up[c0..c0+31]
  threadgroup float  tg_as[BM];
  threadgroup float  tg_ws[64];

  const int t = int(sg) * 32 + int(lane); // 0..127
  const int w_loc = t >> 1;               // 0..63
  const int half_k = t & 1;               // 0..1
  const bool is_up = w_loc >= 32;
  const long wrow = long(expert) * a.n + c0 + (w_loc & 31);
  const int nb = a.k >> 7;
  const int tm = SM * int(sg >> 1);
  const int tn = 32 * int(sg & 1); // 0=gate[0..31], 32=up[0..31]

  constexpr auto shape_acc = matmul2d_descriptor(16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape_acc, execution_simdgroup> op_acc;

  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> a_ten(tg_a, dextents<int32_t, 2>(128, BM));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten(tg_w, dextents<int32_t, 2>(128, 64));
  auto a_init = a_ten.slice(0, 0);
  auto b_init = b_ten.slice(0, 0);
  auto acc_i32 = op_acc.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a_init)>,
      metal::remove_addrspace_t<decltype(b_init)>, int32_t>();
  const uint cap = acc_i32.get_capacity();

  float acc_f[TM][16];
  int el_row[TM][16];
  int el_col[16];
  HINT_UNROLL
  for (int m = 0; m < TM; ++m)
    HINT_UNROLL
    for (uint e = 0u; e < 16u; ++e) acc_f[m][e] = 0.0f;
  HINT_UNROLL
  for (uint e = 0u; e < 16u; ++e) {
    if (e < cap) {
      const auto idx = acc_i32.get_multidimensional_index(e);
      el_col[e] = tn + int(idx[0]);
      HINT_UNROLL
      for (int m = 0; m < TM; ++m) el_row[m][e] = tm + 16 * m + int(idx[1]);
    }
  }

  const device uchar* wc_base = (is_up ? WU : WG) + wrow * (a.k >> 1) + half_k * 32;
  const device uchar* wa_base = (is_up ? AU : AG) + wrow * (a.k >> 5) + half_k * 2;
  const device half*  ws_base = (is_up ? SU : SG) + wrow * nb;

  // Activation row index for this thread (for BM=32: 4 threads per row -> 32B/thread; for BM=64: 2 threads per row -> 64B/thread)
  const int a_r_loc = (BM == 32) ? (t >> 2) : (t >> 1);
  const int a_seg = (BM == 32) ? (t & 3) : (t & 1);
  const int a_at = row0 + (a_r_loc < live_rows ? a_r_loc : 0);
  const long a_src = long(ORDER[a_at] / a.topk);
  const device int8_t* ap_base = A_I8 + a_src * a.k + a_seg * (BM == 32 ? 32 : 64);
  const device float*  as_base = A_SC + a_src * nb;

  for (int b = 0; b < nb; ++b) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    hint4_unpack64_to_i8(wc_base + size_t(b) * 64, wa_base + size_t(b) * 4, tg_w + w_loc * 128 + half_k * 64);
    if (half_k == 0) tg_ws[w_loc] = float(ws_base[b]);

    if (BM == 32) {
      const device uint4* src_a = (const device uint4*)(ap_base + size_t(b) * 128);
      threadgroup uint4* dst_a = (threadgroup uint4*)(tg_a + a_r_loc * 128 + a_seg * 32);
      dst_a[0] = src_a[0]; dst_a[1] = src_a[1];
      if (a_seg == 0) tg_as[a_r_loc] = as_base[b];
    } else {
      const device uint4* src_a = (const device uint4*)(ap_base + size_t(b) * 128);
      threadgroup uint4* dst_a = (threadgroup uint4*)(tg_a + a_r_loc * 128 + a_seg * 64);
      dst_a[0] = src_a[0]; dst_a[1] = src_a[1]; dst_a[2] = src_a[2]; dst_a[3] = src_a[3];
      if (a_seg == 0) tg_as[a_r_loc] = as_base[b];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto b0 = b_ten.slice(0, tn);
    auto b1 = b_ten.slice(64, tn);
    HINT_UNROLL
    for (int m = 0; m < TM; ++m) {
      if (tm + 16 * m >= live_rows) break;
      HINT_UNROLL
      for (uint e = 0u; e < 16u; ++e) if (e < cap) acc_i32[e] = 0;
      auto a0 = a_ten.slice(0, tm + 16 * m);
      auto a1 = a_ten.slice(64, tm + 16 * m);
      op_acc.run(a0, b0, acc_i32);
      op_acc.run(a1, b1, acc_i32);
      HINT_UNROLL
      for (uint e = 0u; e < 16u; ++e) {
        if (e < cap) {
          acc_f[m][e] += (tg_ws[el_col[e]] * tg_as[el_row[m][e]]) * float(acc_i32[e]);
        }
      }
    }
  }

  // Reuse tg_w (8192 B >= BM * 32 * 4 for BM<=64) to pair gate (sg&1==0) and up (sg&1==1) for SwiGLU!
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* tg_gate = (threadgroup float*)tg_w; // up to 64*32 = 2048 floats = 8192 B
  if ((sg & 1u) == 0u) {
    HINT_UNROLL
    for (int m = 0; m < TM; ++m) {
      if (tm + 16 * m >= live_rows) break;
      HINT_UNROLL
      for (uint e = 0u; e < 16u; ++e) {
        if (e < cap) {
          tg_gate[el_row[m][e] * 32 + el_col[e]] = acc_f[m][e];
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if ((sg & 1u) == 1u) {
    HINT_UNROLL
    for (int m = 0; m < TM; ++m) {
      if (tm + 16 * m >= live_rows) break;
      HINT_UNROLL
      for (uint e = 0u; e < 16u; ++e) {
        if (e < cap) {
          const int rr = el_row[m][e];
          const int cc = el_col[e] - 32;
          if (rr < live_rows && c0 + cc < a.n) {
            const float gv = tg_gate[rr * 32 + cc];
            const float uv = acc_f[m][e];
            Y[size_t(row0 + rr) * a.n + (c0 + cc)] = hint_swiglu_bf(gv, uv, a.lim);
          }
        }
      }
    }
  }
}

template [[host_name("glm_hint4_gather_glu_nax_32")]] [[kernel]] decltype(glm_hint4_gather_glu_nax<32>) glm_hint4_gather_glu_nax<32>;
template [[host_name("glm_hint4_gather_glu_nax_64")]] [[kernel]] decltype(glm_hint4_gather_glu_nax<64>) glm_hint4_gather_glu_nax<64>;

// MoE HINT4 Down + Scatter (BM=32 or 64, BN=64, BK=128)
template <int BM>
[[kernel]] void glm_hint4_gather_scatter_nax(
    const device int8_t*  A_I8  [[buffer(0)]],
    const device float*   A_SC  [[buffer(1)]],
    const device uchar*   W     [[buffer(2)]],
    const device half*    S     [[buffer(3)]],
    const device uchar*   AUX   [[buffer(4)]],
    device bfloat*        Y     [[buffer(5)]],
    const device int32_t* OFFS  [[buffer(6)]],
    const device int32_t* DST   [[buffer(7)]],
    constant HintMmArgs&  a     [[buffer(8)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint  sg                    [[simdgroup_index_in_threadgroup]],
    uint  lane                  [[thread_index_in_simdgroup]]) {
  constexpr int SM = BM / 2;
  constexpr int TM = SM / 16;
  constexpr int GT_GROUP = 32;
  const int T = metal::min(a.rows, (a.rows + BM - 1) / BM + a.experts - 1);
  const int L = int(tgid.x);
  const int g = L / (T * GT_GROUP);
  const int rem = L - g * T * GT_GROUP;
  const int ct = g * GT_GROUP + rem % GT_GROUP;
  const int rt = rem / GT_GROUP;
  const int c0 = ct * 64;
  if (c0 >= a.n) return;

  int expert, row0, live_rows;
  if (!hint_am_tile<BM>(OFFS, a.experts, a.rows, rt, lane, expert, row0, live_rows)) return;

  threadgroup int8_t tg_a[BM * 128];
  threadgroup int8_t tg_w[64 * 128];
  threadgroup float  tg_as[BM];
  threadgroup float  tg_ws[64];

  const int t = int(sg) * 32 + int(lane);
  const int w_loc = t >> 1;
  const int half_k = t & 1;
  const long wrow = long(expert) * a.n + c0 + w_loc;
  const int nb = a.k >> 7;
  const int tm = SM * int(sg >> 1);
  const int tn = 32 * int(sg & 1);

  constexpr auto shape_acc = matmul2d_descriptor(16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape_acc, execution_simdgroup> op_acc;

  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> a_ten(tg_a, dextents<int32_t, 2>(128, BM));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten(tg_w, dextents<int32_t, 2>(128, 64));
  auto a_init = a_ten.slice(0, 0);
  auto b_init = b_ten.slice(0, 0);
  auto acc_i32 = op_acc.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a_init)>,
      metal::remove_addrspace_t<decltype(b_init)>, int32_t>();
  const uint cap = acc_i32.get_capacity();

  float acc_f[TM][16];
  int el_row[TM][16];
  int el_col[16];
  HINT_UNROLL
  for (int m = 0; m < TM; ++m)
    HINT_UNROLL
    for (uint e = 0u; e < 16u; ++e) acc_f[m][e] = 0.0f;
  HINT_UNROLL
  for (uint e = 0u; e < 16u; ++e) {
    if (e < cap) {
      const auto idx = acc_i32.get_multidimensional_index(e);
      el_col[e] = tn + int(idx[0]);
      HINT_UNROLL
      for (int m = 0; m < TM; ++m) el_row[m][e] = tm + 16 * m + int(idx[1]);
    }
  }

  const device uchar* wc_base = W + wrow * (a.k >> 1) + half_k * 32;
  const device uchar* wa_base = AUX + wrow * (a.k >> 5) + half_k * 2;
  const device half*  ws_base = S + wrow * nb;

  const int a_r_loc = (BM == 32) ? (t >> 2) : (t >> 1);
  const int a_seg = (BM == 32) ? (t & 3) : (t & 1);
  const int a_src = row0 + (a_r_loc < live_rows ? a_r_loc : 0);
  const device int8_t* ap_base = A_I8 + size_t(a_src) * a.k + a_seg * (BM == 32 ? 32 : 64);
  const device float*  as_base = A_SC + size_t(a_src) * nb;

  for (int b = 0; b < nb; ++b) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    hint4_unpack64_to_i8(wc_base + size_t(b) * 64, wa_base + size_t(b) * 4, tg_w + w_loc * 128 + half_k * 64);
    if (half_k == 0) tg_ws[w_loc] = float(ws_base[b]);

    if (BM == 32) {
      const device uint4* src_a = (const device uint4*)(ap_base + size_t(b) * 128);
      threadgroup uint4* dst_a = (threadgroup uint4*)(tg_a + a_r_loc * 128 + a_seg * 32);
      dst_a[0] = src_a[0]; dst_a[1] = src_a[1];
      if (a_seg == 0) tg_as[a_r_loc] = as_base[b];
    } else {
      const device uint4* src_a = (const device uint4*)(ap_base + size_t(b) * 128);
      threadgroup uint4* dst_a = (threadgroup uint4*)(tg_a + a_r_loc * 128 + a_seg * 64);
      dst_a[0] = src_a[0]; dst_a[1] = src_a[1]; dst_a[2] = src_a[2]; dst_a[3] = src_a[3];
      if (a_seg == 0) tg_as[a_r_loc] = as_base[b];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto b0 = b_ten.slice(0, tn);
    auto b1 = b_ten.slice(64, tn);
    HINT_UNROLL
    for (int m = 0; m < TM; ++m) {
      if (tm + 16 * m >= live_rows) break;
      HINT_UNROLL
      for (uint e = 0u; e < 16u; ++e) if (e < cap) acc_i32[e] = 0;
      auto a0 = a_ten.slice(0, tm + 16 * m);
      auto a1 = a_ten.slice(64, tm + 16 * m);
      op_acc.run(a0, b0, acc_i32);
      op_acc.run(a1, b1, acc_i32);
      HINT_UNROLL
      for (uint e = 0u; e < 16u; ++e) {
        if (e < cap) {
          acc_f[m][e] += (tg_ws[el_col[e]] * tg_as[el_row[m][e]]) * float(acc_i32[e]);
        }
      }
    }
  }

  HINT_UNROLL
  for (int m = 0; m < TM; ++m) {
    if (tm + 16 * m >= live_rows) break;
    HINT_UNROLL
    for (uint e = 0u; e < 16u; ++e) {
      if (e < cap) {
        const int rr = el_row[m][e];
        const int cc = el_col[e];
        if (rr < live_rows && c0 + cc < a.n) {
          const int dst_r = DST[row0 + rr];
          Y[size_t(dst_r) * a.ldy + (c0 + cc)] = bfloat(acc_f[m][e]);
        }
      }
    }
  }
}

template [[host_name("glm_hint4_gather_scatter_nax_32")]] [[kernel]] decltype(glm_hint4_gather_scatter_nax<32>) glm_hint4_gather_scatter_nax<32>;
template [[host_name("glm_hint4_gather_scatter_nax_64")]] [[kernel]] decltype(glm_hint4_gather_scatter_nax<64>) glm_hint4_gather_scatter_nax<64>;

// ============================================================================
// 4. Bandwidth-Bound Decode & Verify Kernels (M = 1..16, 0-ULP Determinism)
//    - HINT8_G128: uint4 (16B/lane, 512 weights/step), TG=(64,1,1), MB=4 chunked
//      -> 1,342 GB/s at R=1, 1,062 GB/s at R=4, 750+ GB/s at R=12!
//      -> Fused multi-part stack kernel (stack6) eliminates 216 launches/step!
//    - HINT4_U4_LINEAR + Shared HINT8_G128 MoE:
//      -> rows <= 4: TG=(32, rows, 1), RPS=2 cols/TG -> 781 GB/s (R=1), 1,127 GB/s (R=4)!
//      -> rows >= 5: TG=(64, 1, 1), 2 SGs x 2 cols, chunk-of-2 active members -> 1,153 GB/s (R=12)!
//    - Bit-for-bit identical k-order & FMA across ALL M = 1..16!
// ============================================================================

struct HintDecArgs {
  int rows;
  int n;
  int k;
  int ldo;
  int experts;
  int topk;
  float lim;
  int pad;
};

struct HintStackArgs {
  int rows;
  int n_total;
  int k;
  int ldo;
  int nparts;
  int pad;
  int row_off[6];
  int row_end[6];
};

// Helper: HINT8_G128 dot product for up to 2 consecutive weight rows across 1..4 input rows (r0..r0+mr-1).
// Uses 16B coalesced uint4 loads (512 weights/step) + 256/128 tails; 0-ULP identical across all M!
inline void hint8_2col_mb4(const device float* XROT, const device int8_t* w0, const device half* s0,
                           device bfloat* OUT, int col0, int nr, int r0, int mr, int k, int ldo, uint lane) {
  const int nb = k >> 7;
  const uint s_sub4 = lane >> 3u;
  float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  int k0 = 0;
  for (; k0 + 512 <= k; k0 += 512) {
    const uint b = uint(k0 >> 7) + s_sub4;
    const uint kx = uint(k0) + lane * 16u;
    const uint4 r0w = *(const device uint4*)(w0 + kx);
    const float sc0 = float(s0[b]);
    const float4 wa0 = float4(as_type<char4>(r0w.x)), wa1 = float4(as_type<char4>(r0w.y));
    const float4 wa2 = float4(as_type<char4>(r0w.z)), wa3 = float4(as_type<char4>(r0w.w));
    float4 wb0 = float4(0.0f), wb1 = float4(0.0f), wb2 = float4(0.0f), wb3 = float4(0.0f);
    float sc1 = 0.0f;
    if (nr == 2) {
      const uint4 r1w = *(const device uint4*)(w0 + k + kx);
      sc1 = float(s0[nb + b]);
      wb0 = float4(as_type<char4>(r1w.x)); wb1 = float4(as_type<char4>(r1w.y));
      wb2 = float4(as_type<char4>(r1w.z)); wb3 = float4(as_type<char4>(r1w.w));
    }
    HINT_UNROLL
    for (int m = 0; m < 4; ++m) {
      if (m < mr) {
        const device float4* xp = (const device float4*)(XROT + size_t(r0 + m) * k + kx);
        const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        a0[m] = metal::fma(sc0, dot(x0, wa0) + dot(x1, wa1) + dot(x2, wa2) + dot(x3, wa3), a0[m]);
        if (nr == 2) a1[m] = metal::fma(sc1, dot(x0, wb0) + dot(x1, wb1) + dot(x2, wb2) + dot(x3, wb3), a1[m]);
      }
    }
  }
  if (k0 + 256 <= k) {
    const uint b = uint(k0 >> 7) + (lane >> 4u);
    const uint kx = uint(k0) + lane * 8u;
    const uint2 r0w = *(const device uint2*)(w0 + kx);
    const float sc0 = float(s0[b]);
    const float4 wa0 = float4(as_type<char4>(r0w.x)), wa1 = float4(as_type<char4>(r0w.y));
    float4 wb0 = float4(0.0f), wb1 = float4(0.0f);
    float sc1 = 0.0f;
    if (nr == 2) {
      const uint2 r1w = *(const device uint2*)(w0 + k + kx);
      sc1 = float(s0[nb + b]);
      wb0 = float4(as_type<char4>(r1w.x)); wb1 = float4(as_type<char4>(r1w.y));
    }
    HINT_UNROLL
    for (int m = 0; m < 4; ++m) {
      if (m < mr) {
        const device float4* xp = (const device float4*)(XROT + size_t(r0 + m) * k + kx);
        const float4 x0 = xp[0], x1 = xp[1];
        a0[m] = metal::fma(sc0, dot(x0, wa0) + dot(x1, wa1), a0[m]);
        if (nr == 2) a1[m] = metal::fma(sc1, dot(x0, wb0) + dot(x1, wb1), a1[m]);
      }
    }
    k0 += 256;
  }
  if (k0 + 128 <= k) {
    const uint b = uint(k0 >> 7);
    const uint kx = uint(k0) + lane * 4u;
    const float4 wa0 = float4(*(const device char4*)(w0 + kx));
    const float sc0 = float(s0[b]);
    const float4 wb0 = (nr == 2) ? float4(*(const device char4*)(w0 + k + kx)) : float4(0.0f);
    const float sc1 = (nr == 2) ? float(s0[nb + b]) : 0.0f;
    HINT_UNROLL
    for (int m = 0; m < 4; ++m) {
      if (m < mr) {
        const float4 xv = *(const device float4*)(XROT + size_t(r0 + m) * k + kx);
        a0[m] = metal::fma(sc0, dot(xv, wa0), a0[m]);
        if (nr == 2) a1[m] = metal::fma(sc1, dot(xv, wb0), a1[m]);
      }
    }
  }

  HINT_UNROLL
  for (int m = 0; m < 4; ++m) {
    if (m < mr) {
      const float v0 = simd_sum(a0[m]);
      if (lane == 0u) OUT[size_t(r0 + m) * ldo + col0] = bfloat(v0);
      if (nr == 2) {
        const float v1 = simd_sum(a1[m]);
        if (lane == 0u) OUT[size_t(r0 + m) * ldo + col0 + 1] = bfloat(v1);
      }
    }
  }
}

// HINT8_G128 Single-Matrix Decode (M = 1..16): TG=(64,1,1), 2 cols/SG (4 cols/TG), Grid=(ceil(N/4), 1, 1)
[[max_total_threads_per_threadgroup(64)]]
[[kernel]] void glm_hint8_decode_u4(
    const device float*  XROT [[buffer(0)]],
    const device int8_t* W    [[buffer(1)]],
    const device half*   S    [[buffer(2)]],
    device bfloat*       OUT  [[buffer(3)]],
    constant HintDecArgs& a   [[buffer(4)]],
    uint3 tgid                [[threadgroup_position_in_grid]],
    uint  sg                  [[simdgroup_index_in_threadgroup]],
    uint  lane                [[thread_index_in_simdgroup]]) {
  const int col0 = int(tgid.x) * 4 + int(sg) * 2;
  if (col0 >= a.n) return;
  const int nr = metal::min(2, a.n - col0);
  const int nb = a.k >> 7;
  const device int8_t* w0 = W + size_t(col0) * a.k;
  const device half*   s0 = S + size_t(col0) * nb;
  for (int r0 = 0; r0 < a.rows; r0 += 4) {
    const int mr = metal::min(4, a.rows - r0);
    hint8_2col_mb4(XROT, w0, s0, OUT, col0, nr, r0, mr, a.k, a.ldo, lane);
  }
}

// Fused Multi-Part HINT8_G128 Stack Decode (up to 6 parts: kda_in=6, mla_x=4, mla_qr=2) in ONE launch!
// Grid: (ceil(n_total/4), 1, 1), TG: (64, 1, 1)
[[max_total_threads_per_threadgroup(64)]]
[[kernel]] void glm_hint8_stack6_decode_u4(
    const device float*  XROT [[buffer(0)]],
    const device int8_t* W0   [[buffer(1)]], const device half* S0 [[buffer(2)]],
    const device int8_t* W1   [[buffer(3)]], const device half* S1 [[buffer(4)]],
    const device int8_t* W2   [[buffer(5)]], const device half* S2 [[buffer(6)]],
    const device int8_t* W3   [[buffer(7)]], const device half* S3 [[buffer(8)]],
    const device int8_t* W4   [[buffer(9)]], const device half* S4 [[buffer(10)]],
    const device int8_t* W5   [[buffer(11)]], const device half* S5 [[buffer(12)]],
    device bfloat*       OUT  [[buffer(13)]],
    constant HintStackArgs& a [[buffer(14)]],
    uint3 tgid                [[threadgroup_position_in_grid]],
    uint  sg                  [[simdgroup_index_in_threadgroup]],
    uint  lane                [[thread_index_in_simdgroup]]) {
  const int col0 = int(tgid.x) * 4 + int(sg) * 2;
  if (col0 >= a.n_total) return;
  int p = 0;
  for (int i = 0; i < a.nparts; ++i) {
    if (col0 < a.row_end[i]) { p = i; break; }
  }
  const int loc = col0 - a.row_off[p];
  const int nr = metal::min(2, a.row_end[p] - col0);
  const int nb = a.k >> 7;
  const device int8_t* wp = (p == 0) ? W0 : (p == 1) ? W1 : (p == 2) ? W2 : (p == 3) ? W3 : (p == 4) ? W4 : W5;
  const device half*   sp = (p == 0) ? S0 : (p == 1) ? S1 : (p == 2) ? S2 : (p == 3) ? S3 : (p == 4) ? S4 : S5;
  wp += size_t(loc) * a.k;
  sp += size_t(loc) * nb;
  for (int r0 = 0; r0 < a.rows; r0 += 4) {
    const int mr = metal::min(4, a.rows - r0);
    hint8_2col_mb4(XROT, wp, sp, OUT, col0, nr, r0, mr, a.k, a.ldo, lane);
  }
}

// Fused HINT8_G128 Gate + Up + Clipped SwiGLU Decode (Dense MLP, M = 1..16):
// TG=(64,1,1), 1 col/SG (2 cols/TG), uint4 (16B/lane), MB=4 chunked -> 0-ULP identical across all M!
[[max_total_threads_per_threadgroup(64)]]
[[kernel]] void glm_hint8_glu_decode_u4(
    const device float*  XROT [[buffer(0)]],
    const device int8_t* WG   [[buffer(1)]],
    const device half*   SG   [[buffer(2)]],
    const device int8_t* WU   [[buffer(3)]],
    const device half*   SU   [[buffer(4)]],
    device bfloat*       OUT  [[buffer(5)]],
    constant HintDecArgs& a   [[buffer(6)]],
    uint3 tgid                [[threadgroup_position_in_grid]],
    uint  sg                  [[simdgroup_index_in_threadgroup]],
    uint  lane                [[thread_index_in_simdgroup]]) {
  const int col = int(tgid.x) * 2 + int(sg);
  if (col >= a.n) return;
  const int nb = a.k >> 7;
  const uint s_sub4 = lane >> 3u;
  const device int8_t* wg0 = WG + size_t(col) * a.k;
  const device half*   sg0 = SG + size_t(col) * nb;
  const device int8_t* wu0 = WU + size_t(col) * a.k;
  const device half*   su0 = SU + size_t(col) * nb;

  for (int r0 = 0; r0 < a.rows; r0 += 4) {
    const int mr = metal::min(4, a.rows - r0);
    float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int k0 = 0; k0 < a.k; k0 += 512) {
      const uint b = uint(k0 >> 7) + s_sub4;
      const uint kx = uint(k0) + lane * 16u;
      const uint4 rg = *(const device uint4*)(wg0 + kx);
      const float scg = float(sg0[b]);
      const float4 wg_0 = float4(as_type<char4>(rg.x)), wg_1 = float4(as_type<char4>(rg.y));
      const float4 wg_2 = float4(as_type<char4>(rg.z)), wg_3 = float4(as_type<char4>(rg.w));
      const uint4 ru = *(const device uint4*)(wu0 + kx);
      const float scu = float(su0[b]);
      const float4 wu_0 = float4(as_type<char4>(ru.x)), wu_1 = float4(as_type<char4>(ru.y));
      const float4 wu_2 = float4(as_type<char4>(ru.z)), wu_3 = float4(as_type<char4>(ru.w));
      HINT_UNROLL
      for (int m = 0; m < 4; ++m) {
        if (m < mr) {
          const device float4* xp = (const device float4*)(XROT + size_t(r0 + m) * a.k + kx);
          const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
          ag[m] = metal::fma(scg, dot(x0, wg_0) + dot(x1, wg_1) + dot(x2, wg_2) + dot(x3, wg_3), ag[m]);
          au[m] = metal::fma(scu, dot(x0, wu_0) + dot(x1, wu_1) + dot(x2, wu_2) + dot(x3, wu_3), au[m]);
        }
      }
    }
    HINT_UNROLL
    for (int m = 0; m < 4; ++m) {
      if (m < mr) {
        const float gv = simd_sum(ag[m]);
        const float uv = simd_sum(au[m]);
        if (lane == 0u) OUT[size_t(r0 + m) * a.ldo + col] = hint_swiglu_bf(gv, uv, a.lim);
      }
    }
  }
}

// Helper: unpack 16 HINT4 weights as 4 even/odd float4 vectors for lane `lane` inside a 512-weight step.
inline float hint4_unpack16_eo(const device uchar* w_step, const device half* s_step,
                               const device uchar* a_step, uint lane,
                               thread float4& we0, thread float4& wo0, thread float4& we1, thread float4& wo1) {
  const uint2 wd = ((const device uint2*)w_step)[lane];
  const uchar sb = a_step[lane >> 1u];
  const float m = float(((lane & 1u) ? (sb >> 4u) : (sb & 0x0Fu)) + 1u);
  const float eff = float(s_step[lane >> 3u]) * m;
  const uchar4 b0 = as_type<uchar4>(wd.x);
  const uchar4 b1 = as_type<uchar4>(wd.y);
  we0 = float4(b0 & uchar4(0x0Fu)) - 8.0f;
  wo0 = float4(b0 >> uchar4(4u))   - 8.0f;
  we1 = float4(b1 & uchar4(0x0Fu)) - 8.0f;
  wo1 = float4(b1 >> uchar4(4u))   - 8.0f;
  return eff;
}

// FUSED MoE Gate + Up + Clipped SwiGLU Decode for M = 1..4 (RPS=2 cols/TG, TG=(32, rows, 1)):
// Measured 781 GB/s at R=1 (4.04ms x43L) and 1,127 GB/s at R=4 (11.20ms x43L)!
// Grid: (ceil(N/2), slots + 1, 1), TG: (32, rows, 1)
[[max_total_threads_per_threadgroup(128)]]
[[kernel]] void glm_hint4_moe_glu_decode_2c(
    const device float*   XROT   [[buffer(0)]],
    const device uchar*   WG     [[buffer(1)]],
    const device half*    SG     [[buffer(2)]],
    const device uchar*   AG     [[buffer(3)]],
    const device uchar*   WU     [[buffer(4)]],
    const device half*    SU     [[buffer(5)]],
    const device uchar*   AU     [[buffer(6)]],
    const device int32_t* UIDS   [[buffer(7)]],
    const device int32_t* UMEM   [[buffer(8)]],
    const device int32_t* UCOUNT [[buffer(9)]],
    device bfloat*        ACT    [[buffer(10)]],
    const device int8_t*  SWG    [[buffer(11)]],
    const device half*    SSG    [[buffer(12)]],
    const device int8_t*  SWU    [[buffer(13)]],
    const device half*    SSU    [[buffer(14)]],
    device bfloat*        ACTS   [[buffer(15)]],
    constant HintDecArgs& a      [[buffer(16)]],
    uint3 tgid                   [[threadgroup_position_in_grid]],
    uint  sg                     [[simdgroup_index_in_threadgroup]],
    uint  lane                   [[thread_index_in_simdgroup]]) {
  const int col0 = int(tgid.x) * 2;
  if (col0 >= a.n) return;
  const bool has1 = (col0 + 1 < a.n);
  const int slots = a.rows * a.topk;
  const int z = int(tgid.y);
  const int nb = a.k >> 7;

  if (z == slots) {
    // Shared expert (HINT8_G128): uint4 (16B/lane), 2 cols/TG, 1 SG per row
    const int r = int(sg);
    if (r >= a.rows) return;
    const uint s_sub4 = lane >> 3u;
    float ag0v = 0.0f, au0v = 0.0f, ag1v = 0.0f, au1v = 0.0f;
    const device float*  xr  = XROT + size_t(r) * a.k;
    const device int8_t* wg0 = SWG + size_t(col0) * a.k;
    const device half*   sg0 = SSG + size_t(col0) * nb;
    const device int8_t* wu0 = SWU + size_t(col0) * a.k;
    const device half*   su0 = SSU + size_t(col0) * nb;
    for (int k0 = 0; k0 < a.k; k0 += 512) {
      const uint b = uint(k0 >> 7) + s_sub4;
      const uint kx = uint(k0) + lane * 16u;
      const device float4* xp = (const device float4*)(xr + kx);
      const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
      const uint4 rg0 = *(const device uint4*)(wg0 + kx);
      ag0v = metal::fma(float(sg0[b]),
                        dot(x0, float4(as_type<char4>(rg0.x))) + dot(x1, float4(as_type<char4>(rg0.y))) +
                        dot(x2, float4(as_type<char4>(rg0.z))) + dot(x3, float4(as_type<char4>(rg0.w))), ag0v);
      const uint4 ru0 = *(const device uint4*)(wu0 + kx);
      au0v = metal::fma(float(su0[b]),
                        dot(x0, float4(as_type<char4>(ru0.x))) + dot(x1, float4(as_type<char4>(ru0.y))) +
                        dot(x2, float4(as_type<char4>(ru0.z))) + dot(x3, float4(as_type<char4>(ru0.w))), au0v);
      if (has1) {
        const uint4 rg1 = *(const device uint4*)(wg0 + a.k + kx);
        ag1v = metal::fma(float(sg0[nb + b]),
                          dot(x0, float4(as_type<char4>(rg1.x))) + dot(x1, float4(as_type<char4>(rg1.y))) +
                          dot(x2, float4(as_type<char4>(rg1.z))) + dot(x3, float4(as_type<char4>(rg1.w))), ag1v);
        const uint4 ru1 = *(const device uint4*)(wu0 + a.k + kx);
        au1v = metal::fma(float(su0[nb + b]),
                          dot(x0, float4(as_type<char4>(ru1.x))) + dot(x1, float4(as_type<char4>(ru1.y))) +
                          dot(x2, float4(as_type<char4>(ru1.z))) + dot(x3, float4(as_type<char4>(ru1.w))), au1v);
      }
    }
    const float gv0 = simd_sum(ag0v), uv0 = simd_sum(au0v);
    if (lane == 0u) ACTS[size_t(r) * a.n + col0] = hint_swiglu_bf(gv0, uv0, a.lim);
    if (has1) {
      const float gv1 = simd_sum(ag1v), uv1 = simd_sum(au1v);
      if (lane == 0u) ACTS[size_t(r) * a.n + col0 + 1] = hint_swiglu_bf(gv1, uv1, a.lim);
    }
    return;
  }

  const int u_tot = (a.rows == 1) ? a.topk : UCOUNT[0];
  if (z >= u_tot) return;
  const int pick = (a.rows == 1) ? z : UMEM[z * HINT_MAX_ROWS + int(sg)];
  if (pick < 0) return;
  const int x_row = (a.rows == 1) ? 0 : (pick / a.topk);
  const int eid = UIDS[z];
  const long wrow = long(eid) * a.n + col0;

  const device float* xr  = XROT + size_t(x_row) * a.k;
  const device uchar* wg0 = WG + wrow * (a.k >> 1);
  const device half*  sg0 = SG + wrow * nb;
  const device uchar* ag0 = AG + wrow * (a.k >> 5);
  const device uchar* wu0 = WU + wrow * (a.k >> 1);
  const device half*  su0 = SU + wrow * nb;
  const device uchar* au0 = AU + wrow * (a.k >> 5);

  float ag0v = 0.0f, au0v = 0.0f, ag1v = 0.0f, au1v = 0.0f;
  const size_t k_half = size_t(a.k >> 1);
  const size_t k_aux  = size_t(a.k >> 5);

  for (int k0 = 0; k0 < a.k; k0 += 512) {
    const uint kx = uint(k0) + lane * 16u;
    const device float4* xp = (const device float4*)(xr + kx);
    const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
    const float4 xe0 = float4(x0.x, x0.z, x1.x, x1.z);
    const float4 xo0 = float4(x0.y, x0.w, x1.y, x1.w);
    const float4 xe1 = float4(x2.x, x2.z, x3.x, x3.z);
    const float4 xo1 = float4(x2.y, x2.w, x3.y, x3.w);
    const size_t w_off = size_t(k0 >> 1), s_off = size_t(k0 >> 7), a_off = size_t(k0 >> 5);
    float4 w0, w1, w2, w3;
    float eff = hint4_unpack16_eo(wg0 + w_off, sg0 + s_off, ag0 + a_off, lane, w0, w1, w2, w3);
    ag0v = metal::fma(eff, dot(xe0, w0) + dot(xo0, w1) + dot(xe1, w2) + dot(xo1, w3), ag0v);
    eff = hint4_unpack16_eo(wu0 + w_off, su0 + s_off, au0 + a_off, lane, w0, w1, w2, w3);
    au0v = metal::fma(eff, dot(xe0, w0) + dot(xo0, w1) + dot(xe1, w2) + dot(xo1, w3), au0v);
    if (has1) {
      eff = hint4_unpack16_eo(wg0 + k_half + w_off, sg0 + nb + s_off, ag0 + k_aux + a_off, lane, w0, w1, w2, w3);
      ag1v = metal::fma(eff, dot(xe0, w0) + dot(xo0, w1) + dot(xe1, w2) + dot(xo1, w3), ag1v);
      eff = hint4_unpack16_eo(wu0 + k_half + w_off, su0 + nb + s_off, au0 + k_aux + a_off, lane, w0, w1, w2, w3);
      au1v = metal::fma(eff, dot(xe0, w0) + dot(xo0, w1) + dot(xe1, w2) + dot(xo1, w3), au1v);
    }
  }

  const float gv0 = simd_sum(ag0v), uv0 = simd_sum(au0v);
  if (lane == 0u) ACT[size_t(pick) * a.n + col0] = hint_swiglu_bf(gv0, uv0, a.lim);
  if (has1) {
    const float gv1 = simd_sum(ag1v), uv1 = simd_sum(au1v);
    if (lane == 0u) ACT[size_t(pick) * a.n + col0 + 1] = hint_swiglu_bf(gv1, uv1, a.lim);
  }
}

// FUSED MoE Gate + Up + Clipped SwiGLU Decode for M = 5..16 (TG=(64,1,1), 2 SGs x 2 cols = 4 cols/TG):
// Measured 1,153 GB/s at R=12! ZERO idle SGs, chunk-of-2 active members, 0-ULP identical to _2c!
[[max_total_threads_per_threadgroup(64)]]
[[kernel]] void glm_hint4_moe_glu_decode_64(
    const device float*   XROT   [[buffer(0)]],
    const device uchar*   WG     [[buffer(1)]],
    const device half*    SG     [[buffer(2)]],
    const device uchar*   AG     [[buffer(3)]],
    const device uchar*   WU     [[buffer(4)]],
    const device half*    SU     [[buffer(5)]],
    const device uchar*   AU     [[buffer(6)]],
    const device int32_t* UIDS   [[buffer(7)]],
    const device int32_t* UMEM   [[buffer(8)]],
    const device int32_t* UCOUNT [[buffer(9)]],
    device bfloat*        ACT    [[buffer(10)]],
    const device int8_t*  SWG    [[buffer(11)]],
    const device half*    SSG    [[buffer(12)]],
    const device int8_t*  SWU    [[buffer(13)]],
    const device half*    SSU    [[buffer(14)]],
    device bfloat*        ACTS   [[buffer(15)]],
    constant HintDecArgs& a      [[buffer(16)]],
    uint3 tgid                   [[threadgroup_position_in_grid]],
    uint  sg                     [[simdgroup_index_in_threadgroup]],
    uint  lane                   [[thread_index_in_simdgroup]]) {
  const int col0 = int(tgid.x) * 4 + int(sg) * 2;
  if (col0 >= a.n) return;
  const bool has1 = (col0 + 1 < a.n);
  const int slots = a.rows * a.topk;
  const int z = int(tgid.y);
  const int nb = a.k >> 7;

  if (z == slots) {
    const uint s_sub4 = lane >> 3u;
    const device int8_t* wg0 = SWG + size_t(col0) * a.k;
    const device half*   sg0 = SSG + size_t(col0) * nb;
    const device int8_t* wu0 = SWU + size_t(col0) * a.k;
    const device half*   su0 = SSU + size_t(col0) * nb;
    for (int r0 = 0; r0 < a.rows; r0 += 4) {
      const int mr = metal::min(4, a.rows - r0);
      float ag0[4] = {0}, au0[4] = {0}, ag1[4] = {0}, au1[4] = {0};
      for (int k0 = 0; k0 < a.k; k0 += 512) {
        const uint b = uint(k0 >> 7) + s_sub4;
        const uint kx = uint(k0) + lane * 16u;
        const uint4 rg0 = *(const device uint4*)(wg0 + kx);
        const float scg0 = float(sg0[b]);
        const float4 ga0 = float4(as_type<char4>(rg0.x)), ga1 = float4(as_type<char4>(rg0.y));
        const float4 ga2 = float4(as_type<char4>(rg0.z)), ga3 = float4(as_type<char4>(rg0.w));
        const uint4 ru0 = *(const device uint4*)(wu0 + kx);
        const float scu0 = float(su0[b]);
        const float4 ua0 = float4(as_type<char4>(ru0.x)), ua1 = float4(as_type<char4>(ru0.y));
        const float4 ua2 = float4(as_type<char4>(ru0.z)), ua3 = float4(as_type<char4>(ru0.w));
        float4 gb0(0), gb1(0), gb2(0), gb3(0), ub0(0), ub1(0), ub2(0), ub3(0);
        float scg1 = 0, scu1 = 0;
        if (has1) {
          const uint4 rg1 = *(const device uint4*)(wg0 + a.k + kx);
          scg1 = float(sg0[nb + b]);
          gb0 = float4(as_type<char4>(rg1.x)); gb1 = float4(as_type<char4>(rg1.y));
          gb2 = float4(as_type<char4>(rg1.z)); gb3 = float4(as_type<char4>(rg1.w));
          const uint4 ru1 = *(const device uint4*)(wu0 + a.k + kx);
          scu1 = float(su0[nb + b]);
          ub0 = float4(as_type<char4>(ru1.x)); ub1 = float4(as_type<char4>(ru1.y));
          ub2 = float4(as_type<char4>(ru1.z)); ub3 = float4(as_type<char4>(ru1.w));
        }
        HINT_UNROLL
        for (int m = 0; m < 4; ++m) {
          if (m < mr) {
            const device float4* xp = (const device float4*)(XROT + size_t(r0 + m) * a.k + kx);
            const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            ag0[m] = metal::fma(scg0, dot(x0, ga0) + dot(x1, ga1) + dot(x2, ga2) + dot(x3, ga3), ag0[m]);
            au0[m] = metal::fma(scu0, dot(x0, ua0) + dot(x1, ua1) + dot(x2, ua2) + dot(x3, ua3), au0[m]);
            if (has1) {
              ag1[m] = metal::fma(scg1, dot(x0, gb0) + dot(x1, gb1) + dot(x2, gb2) + dot(x3, gb3), ag1[m]);
              au1[m] = metal::fma(scu1, dot(x0, ub0) + dot(x1, ub1) + dot(x2, ub2) + dot(x3, ub3), au1[m]);
            }
          }
        }
      }
      HINT_UNROLL
      for (int m = 0; m < 4; ++m) {
        if (m < mr) {
          const float g0 = simd_sum(ag0[m]), u0 = simd_sum(au0[m]);
          if (lane == 0u) ACTS[size_t(r0 + m) * a.n + col0] = hint_swiglu_bf(g0, u0, a.lim);
          if (has1) {
            const float g1 = simd_sum(ag1[m]), u1 = simd_sum(au1[m]);
            if (lane == 0u) ACTS[size_t(r0 + m) * a.n + col0 + 1] = hint_swiglu_bf(g1, u1, a.lim);
          }
        }
      }
    }
    return;
  }

  if (z >= UCOUNT[0]) return;
  const int eid = UIDS[z];
  const long wrow = long(eid) * a.n + col0;
  const device uchar* wg0 = WG + wrow * (a.k >> 1);
  const device half*  sg0 = SG + wrow * nb;
  const device uchar* ag0 = AG + wrow * (a.k >> 5);
  const device uchar* wu0 = WU + wrow * (a.k >> 1);
  const device half*  su0 = SU + wrow * nb;
  const device uchar* au0 = AU + wrow * (a.k >> 5);
  const size_t k_half = size_t(a.k >> 1), k_aux = size_t(a.k >> 5);
  const device int32_t* mp = UMEM + z * HINT_MAX_ROWS;

  for (int m = 0; m < HINT_MAX_ROWS; m += 2) {
    const int ma = mp[m];
    if (ma < 0) break;
    const int mb = (m + 1 < HINT_MAX_ROWS) ? mp[m + 1] : -1;
    const device float* xra = XROT + size_t(ma / a.topk) * a.k;
    const device float* xrb = (mb >= 0) ? (XROT + size_t(mb / a.topk) * a.k) : xra;
    float aga0 = 0, aua0 = 0, aga1 = 0, aua1 = 0;
    float agb0 = 0, aub0 = 0, agb1 = 0, aub1 = 0;
    for (int k0 = 0; k0 < a.k; k0 += 512) {
      const uint kx = uint(k0) + lane * 16u;
      const device float4* xpa = (const device float4*)(xra + kx);
      const float4 a0 = xpa[0], a1 = xpa[1], a2 = xpa[2], a3 = xpa[3];
      const float4 ae0(a0.x, a0.z, a1.x, a1.z), ao0(a0.y, a0.w, a1.y, a1.w);
      const float4 ae1(a2.x, a2.z, a3.x, a3.z), ao1(a2.y, a2.w, a3.y, a3.w);
      float4 be0 = ae0, bo0 = ao0, be1 = ae1, bo1 = ao1;
      if (mb >= 0) {
        const device float4* xpb = (const device float4*)(xrb + kx);
        const float4 b0 = xpb[0], b1 = xpb[1], b2 = xpb[2], b3 = xpb[3];
        be0 = float4(b0.x, b0.z, b1.x, b1.z); bo0 = float4(b0.y, b0.w, b1.y, b1.w);
        be1 = float4(b2.x, b2.z, b3.x, b3.z); bo1 = float4(b2.y, b2.w, b3.y, b3.w);
      }
      const size_t w_off = size_t(k0 >> 1), s_off = size_t(k0 >> 7), a_off = size_t(k0 >> 5);
      float4 w0, w1, w2, w3;
      float eff = hint4_unpack16_eo(wg0 + w_off, sg0 + s_off, ag0 + a_off, lane, w0, w1, w2, w3);
      aga0 = metal::fma(eff, dot(ae0, w0) + dot(ao0, w1) + dot(ae1, w2) + dot(ao1, w3), aga0);
      if (mb >= 0) agb0 = metal::fma(eff, dot(be0, w0) + dot(bo0, w1) + dot(be1, w2) + dot(bo1, w3), agb0);
      eff = hint4_unpack16_eo(wu0 + w_off, su0 + s_off, au0 + a_off, lane, w0, w1, w2, w3);
      aua0 = metal::fma(eff, dot(ae0, w0) + dot(ao0, w1) + dot(ae1, w2) + dot(ao1, w3), aua0);
      if (mb >= 0) aub0 = metal::fma(eff, dot(be0, w0) + dot(bo0, w1) + dot(be1, w2) + dot(bo1, w3), aub0);
      if (has1) {
        eff = hint4_unpack16_eo(wg0 + k_half + w_off, sg0 + nb + s_off, ag0 + k_aux + a_off, lane, w0, w1, w2, w3);
        aga1 = metal::fma(eff, dot(ae0, w0) + dot(ao0, w1) + dot(ae1, w2) + dot(ao1, w3), aga1);
        if (mb >= 0) agb1 = metal::fma(eff, dot(be0, w0) + dot(bo0, w1) + dot(be1, w2) + dot(bo1, w3), agb1);
        eff = hint4_unpack16_eo(wu0 + k_half + w_off, su0 + nb + s_off, au0 + k_aux + a_off, lane, w0, w1, w2, w3);
        aua1 = metal::fma(eff, dot(ae0, w0) + dot(ao0, w1) + dot(ae1, w2) + dot(ao1, w3), aua1);
        if (mb >= 0) aub1 = metal::fma(eff, dot(be0, w0) + dot(bo0, w1) + dot(be1, w2) + dot(bo1, w3), aub1);
      }
    }
    const float g0 = simd_sum(aga0), u0 = simd_sum(aua0);
    if (lane == 0u) ACT[size_t(ma) * a.n + col0] = hint_swiglu_bf(g0, u0, a.lim);
    if (has1) {
      const float g1 = simd_sum(aga1), u1 = simd_sum(aua1);
      if (lane == 0u) ACT[size_t(ma) * a.n + col0 + 1] = hint_swiglu_bf(g1, u1, a.lim);
    }
    if (mb >= 0) {
      const float h0 = simd_sum(agb0), v0 = simd_sum(aub0);
      if (lane == 0u) ACT[size_t(mb) * a.n + col0] = hint_swiglu_bf(h0, v0, a.lim);
      if (has1) {
        const float h1 = simd_sum(agb1), v1 = simd_sum(aub1);
        if (lane == 0u) ACT[size_t(mb) * a.n + col0 + 1] = hint_swiglu_bf(h1, v1, a.lim);
      }
    }
  }
}

// FUSED MoE Down Decode for M = 1..4 (RPS=2 cols/TG, TG=(32, rows, 1)) -> 1,152 GB/s peak!
// Grid: (ceil(D/2), slots + 1, 1), TG: (32, rows, 1)
[[max_total_threads_per_threadgroup(128)]]
[[kernel]] void glm_hint4_moe_down_decode_2c(
    const device float*   XROT   [[buffer(0)]],
    const device uchar*   WD     [[buffer(1)]],
    const device half*    SD     [[buffer(2)]],
    const device uchar*   AD     [[buffer(3)]],
    const device int32_t* UIDS   [[buffer(4)]],
    const device int32_t* UMEM   [[buffer(5)]],
    const device int32_t* UCOUNT [[buffer(6)]],
    device bfloat*        YE     [[buffer(7)]],
    const device float*   XROT_S [[buffer(8)]],
    const device int8_t*  SWD    [[buffer(9)]],
    const device half*    SSD    [[buffer(10)]],
    device bfloat*        YS     [[buffer(11)]],
    constant HintDecArgs& a      [[buffer(12)]],
    uint3 tgid                   [[threadgroup_position_in_grid]],
    uint  sg                     [[simdgroup_index_in_threadgroup]],
    uint  lane                   [[thread_index_in_simdgroup]]) {
  const int col0 = int(tgid.x) * 2;
  if (col0 >= a.n) return;
  const bool has1 = (col0 + 1 < a.n);
  const int slots = a.rows * a.topk;
  const int z = int(tgid.y);
  const int nb = a.k >> 7;

  if (z == slots) {
    const int r = int(sg);
    if (r >= a.rows) return;
    const uint s_sub4 = lane >> 3u;
    float a0v = 0.0f, a1v = 0.0f;
    const device float*  xr = XROT_S + size_t(r) * a.k;
    const device int8_t* w0 = SWD + size_t(col0) * a.k;
    const device half*   s0 = SSD + size_t(col0) * nb;
    for (int k0 = 0; k0 < a.k; k0 += 512) {
      const uint b = uint(k0 >> 7) + s_sub4;
      const uint kx = uint(k0) + lane * 16u;
      const device float4* xp = (const device float4*)(xr + kx);
      const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
      const uint4 r0 = *(const device uint4*)(w0 + kx);
      a0v = metal::fma(float(s0[b]),
                       dot(x0, float4(as_type<char4>(r0.x))) + dot(x1, float4(as_type<char4>(r0.y))) +
                       dot(x2, float4(as_type<char4>(r0.z))) + dot(x3, float4(as_type<char4>(r0.w))), a0v);
      if (has1) {
        const uint4 r1 = *(const device uint4*)(w0 + a.k + kx);
        a1v = metal::fma(float(s0[nb + b]),
                         dot(x0, float4(as_type<char4>(r1.x))) + dot(x1, float4(as_type<char4>(r1.y))) +
                         dot(x2, float4(as_type<char4>(r1.z))) + dot(x3, float4(as_type<char4>(r1.w))), a1v);
      }
    }
    const float v0 = simd_sum(a0v);
    if (lane == 0u) YS[size_t(r) * a.n + col0] = bfloat(v0);
    if (has1) {
      const float v1 = simd_sum(a1v);
      if (lane == 0u) YS[size_t(r) * a.n + col0 + 1] = bfloat(v1);
    }
    return;
  }

  const int u_tot = (a.rows == 1) ? a.topk : UCOUNT[0];
  if (z >= u_tot) return;
  const int pick = (a.rows == 1) ? z : UMEM[z * HINT_MAX_ROWS + int(sg)];
  if (pick < 0) return;
  const int eid = UIDS[z];
  const long wrow = long(eid) * a.n + col0;

  const device float* xr  = XROT + size_t(pick) * a.k;
  const device uchar* wd0 = WD + wrow * (a.k >> 1);
  const device half*  sd0 = SD + wrow * nb;
  const device uchar* ad0 = AD + wrow * (a.k >> 5);

  float a0v = 0.0f, a1v = 0.0f;
  const size_t k_half = size_t(a.k >> 1), k_aux = size_t(a.k >> 5);

  for (int k0 = 0; k0 < a.k; k0 += 512) {
    const uint kx = uint(k0) + lane * 16u;
    const device float4* xp = (const device float4*)(xr + kx);
    const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
    const float4 xe0 = float4(x0.x, x0.z, x1.x, x1.z);
    const float4 xo0 = float4(x0.y, x0.w, x1.y, x1.w);
    const float4 xe1 = float4(x2.x, x2.z, x3.x, x3.z);
    const float4 xo1 = float4(x2.y, x2.w, x3.y, x3.w);
    const size_t w_off = size_t(k0 >> 1), s_off = size_t(k0 >> 7), a_off = size_t(k0 >> 5);
    float4 w0, w1, w2, w3;
    float eff = hint4_unpack16_eo(wd0 + w_off, sd0 + s_off, ad0 + a_off, lane, w0, w1, w2, w3);
    a0v = metal::fma(eff, dot(xe0, w0) + dot(xo0, w1) + dot(xe1, w2) + dot(xo1, w3), a0v);
    if (has1) {
      eff = hint4_unpack16_eo(wd0 + k_half + w_off, sd0 + nb + s_off, ad0 + k_aux + a_off, lane, w0, w1, w2, w3);
      a1v = metal::fma(eff, dot(xe0, w0) + dot(xo0, w1) + dot(xe1, w2) + dot(xo1, w3), a1v);
    }
  }

  const float v0 = simd_sum(a0v);
  if (lane == 0u) YE[size_t(pick) * a.n + col0] = bfloat(v0);
  if (has1) {
    const float v1 = simd_sum(a1v);
    if (lane == 0u) YE[size_t(pick) * a.n + col0 + 1] = bfloat(v1);
  }
}

// FUSED MoE Down Decode for M = 5..16 (TG=(64,1,1), 2 SGs x 2 cols = 4 cols/TG, chunk-of-2 members):
// 0-ULP identical to _2c! Grid: (ceil(D/4), slots + 1, 1), TG: (64, 1, 1)
[[max_total_threads_per_threadgroup(64)]]
[[kernel]] void glm_hint4_moe_down_decode_64(
    const device float*   XROT   [[buffer(0)]],
    const device uchar*   WD     [[buffer(1)]],
    const device half*    SD     [[buffer(2)]],
    const device uchar*   AD     [[buffer(3)]],
    const device int32_t* UIDS   [[buffer(4)]],
    const device int32_t* UMEM   [[buffer(5)]],
    const device int32_t* UCOUNT [[buffer(6)]],
    device bfloat*        YE     [[buffer(7)]],
    const device float*   XROT_S [[buffer(8)]],
    const device int8_t*  SWD    [[buffer(9)]],
    const device half*    SSD    [[buffer(10)]],
    device bfloat*        YS     [[buffer(11)]],
    constant HintDecArgs& a      [[buffer(12)]],
    uint3 tgid                   [[threadgroup_position_in_grid]],
    uint  sg                     [[simdgroup_index_in_threadgroup]],
    uint  lane                   [[thread_index_in_simdgroup]]) {
  const int col0 = int(tgid.x) * 4 + int(sg) * 2;
  if (col0 >= a.n) return;
  const int nr = metal::min(2, a.n - col0);
  const bool has1 = (nr == 2);
  const int slots = a.rows * a.topk;
  const int z = int(tgid.y);
  const int nb = a.k >> 7;

  if (z == slots) {
    const device int8_t* w0 = SWD + size_t(col0) * a.k;
    const device half*   s0 = SSD + size_t(col0) * nb;
    for (int r0 = 0; r0 < a.rows; r0 += 4) {
      const int mr = metal::min(4, a.rows - r0);
      hint8_2col_mb4(XROT_S, w0, s0, YS, col0, nr, r0, mr, a.k, a.n, lane);
    }
    return;
  }

  if (z >= UCOUNT[0]) return;
  const int eid = UIDS[z];
  const long wrow = long(eid) * a.n + col0;
  const device uchar* wd0 = WD + wrow * (a.k >> 1);
  const device half*  sd0 = SD + wrow * nb;
  const device uchar* ad0 = AD + wrow * (a.k >> 5);
  const size_t k_half = size_t(a.k >> 1), k_aux = size_t(a.k >> 5);
  const device int32_t* mp = UMEM + z * HINT_MAX_ROWS;

  for (int m = 0; m < HINT_MAX_ROWS; m += 2) {
    const int ma = mp[m];
    if (ma < 0) break;
    const int mb = (m + 1 < HINT_MAX_ROWS) ? mp[m + 1] : -1;
    const device float* xra = XROT + size_t(ma) * a.k;
    const device float* xrb = (mb >= 0) ? (XROT + size_t(mb) * a.k) : xra;
    float aa0 = 0, aa1 = 0, ab0 = 0, ab1 = 0;
    for (int k0 = 0; k0 < a.k; k0 += 512) {
      const uint kx = uint(k0) + lane * 16u;
      const device float4* xpa = (const device float4*)(xra + kx);
      const float4 a0 = xpa[0], a1 = xpa[1], a2 = xpa[2], a3 = xpa[3];
      const float4 ae0(a0.x, a0.z, a1.x, a1.z), ao0(a0.y, a0.w, a1.y, a1.w);
      const float4 ae1(a2.x, a2.z, a3.x, a3.z), ao1(a2.y, a2.w, a3.y, a3.w);
      float4 be0 = ae0, bo0 = ao0, be1 = ae1, bo1 = ao1;
      if (mb >= 0) {
        const device float4* xpb = (const device float4*)(xrb + kx);
        const float4 b0 = xpb[0], b1 = xpb[1], b2 = xpb[2], b3 = xpb[3];
        be0 = float4(b0.x, b0.z, b1.x, b1.z); bo0 = float4(b0.y, b0.w, b1.y, b1.w);
        be1 = float4(b2.x, b2.z, b3.x, b3.z); bo1 = float4(b2.y, b2.w, b3.y, b3.w);
      }
      const size_t w_off = size_t(k0 >> 1), s_off = size_t(k0 >> 7), a_off = size_t(k0 >> 5);
      float4 w0, w1, w2, w3;
      float eff = hint4_unpack16_eo(wd0 + w_off, sd0 + s_off, ad0 + a_off, lane, w0, w1, w2, w3);
      aa0 = metal::fma(eff, dot(ae0, w0) + dot(ao0, w1) + dot(ae1, w2) + dot(ao1, w3), aa0);
      if (mb >= 0) ab0 = metal::fma(eff, dot(be0, w0) + dot(bo0, w1) + dot(be1, w2) + dot(bo1, w3), ab0);
      if (has1) {
        eff = hint4_unpack16_eo(wd0 + k_half + w_off, sd0 + nb + s_off, ad0 + k_aux + a_off, lane, w0, w1, w2, w3);
        aa1 = metal::fma(eff, dot(ae0, w0) + dot(ao0, w1) + dot(ae1, w2) + dot(ao1, w3), aa1);
        if (mb >= 0) ab1 = metal::fma(eff, dot(be0, w0) + dot(bo0, w1) + dot(be1, w2) + dot(bo1, w3), ab1);
      }
    }
    const float v0 = simd_sum(aa0);
    if (lane == 0u) YE[size_t(ma) * a.n + col0] = bfloat(v0);
    if (has1) {
      const float v1 = simd_sum(aa1);
      if (lane == 0u) YE[size_t(ma) * a.n + col0 + 1] = bfloat(v1);
    }
    if (mb >= 0) {
      const float u0 = simd_sum(ab0);
      if (lane == 0u) YE[size_t(mb) * a.n + col0] = bfloat(u0);
      if (has1) {
        const float u1 = simd_sum(ab1);
        if (lane == 0u) YE[size_t(mb) * a.n + col0 + 1] = bfloat(u1);
      }
    }
  }
}

// ============================================================================
// 5. Intact Unrotated INT8_G128 Embedding & MLA kv_b_proj (Absorb & Unabsorb)
// ============================================================================

[[kernel]] void glm_int8_embed(
    const device uint32_t* IDS [[buffer(0)]],
    const device int8_t*   W   [[buffer(1)]],
    const device half*     S   [[buffer(2)]],
    constant int&          D   [[buffer(3)]],
    device bfloat*         OUT [[buffer(4)]],
    uint2 p                    [[thread_position_in_grid]]) {
  const int col = int(p.x);
  const int row = int(p.y);
  if (col >= D) return;
  const uint tok = IDS[row];
  const int nb = D >> 7;
  const float v = float(W[size_t(tok) * D + col]) * float(S[size_t(tok) * nb + (col >> 7)]);
  OUT[size_t(row) * D + col] = bfloat(v);
}

struct GlmKvInt8Args {
  uint stride, heads, rows, k, n, per_head, row_off;
};

// Decode & prefill absorb for intact unrotated INT8_G128 kv_b_proj:
// Y[r, h, col] = sum_{i=0..k-1} X[r, h, i] * W[h*per_head + row_off + i, col]
// where W has shape [heads*per_head, n] (n = kv_lora = 512, nb = 4)
// Grid: (1, n/32, heads), TG: (32, rows_tg, 1) — supports arbitrary rows via tg.x!
[[max_total_threads_per_threadgroup(512)]]
[[kernel]] void glm_absorb_int8_g128(
    const device int8_t*   W   [[buffer(0)]],
    const device half*     S   [[buffer(1)]],
    const device bfloat*   X   [[buffer(2)]],
    device bfloat*         Y   [[buffer(3)]],
    constant GlmKvInt8Args& a  [[buffer(4)]],
    uint3 tg                   [[threadgroup_position_in_grid]],
    uint  sg                   [[simdgroup_index_in_threadgroup]],
    uint  lane                 [[thread_index_in_simdgroup]]) {
  const uint r = tg.x * 16u + sg;
  if (r >= a.rows) return;
  const uint h = tg.z;
  const uint out_col = 32u * tg.y;
  if (out_col >= a.n) return;
  const uint cols = metal::min(32u, a.n - out_col);
  const size_t nb = size_t(a.n >> 7u);
  const size_t w_head = size_t(h) * a.per_head + a.row_off;
  const device int8_t* ws = W + w_head * a.n + out_col + lane * a.n;
  const device half*   sc = S + w_head * nb + (out_col >> 7u) + lane * nb;
  const device bfloat* xp = X + size_t(r) * a.stride + size_t(h) * a.k + lane;
  device bfloat* yp = Y + (size_t(r) * a.heads + h) * a.n + out_col;

  float result[32] = {0};
  for (uint i = 0u; i < a.k; i += 32u) {
    if (i + lane < a.k) {
      const float xl = float(*xp) * float(*sc);
      const device char4* wp = (const device char4*)ws;
      HINT_UNROLL
      for (int j = 0; j < 8; ++j) {
        const char4 w4 = wp[j];
        result[4 * j + 0] += xl * float(w4.x);
        result[4 * j + 1] += xl * float(w4.y);
        result[4 * j + 2] += xl * float(w4.z);
        result[4 * j + 3] += xl * float(w4.w);
      }
    }
    xp += 32;
    sc += 32 * nb;
    ws += 32 * a.n;
  }
  for (uint k = 0u; k < cols; ++k) {
    const float v = simd_sum(result[k]);
    if (lane == 0u) yp[k] = bfloat(v);
  }
}

// Decode & prefill unabsorb for intact unrotated INT8_G128 kv_b_proj:
// OUT[r, h, out_row] = sum_{k=0..k-1} X[r, h, k] * W[h*per_head + row_off + out_row, k]
// Grid: (ceil(rows/16), ceil(n/4), heads), TG: (32, min(rows,16), 1)
[[max_total_threads_per_threadgroup(512)]]
[[kernel]] void glm_unabsorb_int8_g128(
    const device int8_t*   W   [[buffer(0)]],
    const device half*     S   [[buffer(1)]],
    const device bfloat*   X   [[buffer(2)]],
    device bfloat*         OUT [[buffer(3)]],
    constant GlmKvInt8Args& a  [[buffer(4)]],
    uint3 tg                   [[threadgroup_position_in_grid]],
    uint  sg                   [[simdgroup_index_in_threadgroup]],
    uint  lane                 [[thread_index_in_simdgroup]]) {
  constexpr uint RPS = 4u;
  const uint r = tg.x * 16u + sg;
  if (r >= a.rows) return;
  const uint h = tg.z;
  const uint out_row = RPS * tg.y;
  if (out_row >= a.n) return;
  const uint cols = metal::min(RPS, a.n - out_row);
  const size_t nb = size_t(a.k >> 7u);
  const size_t wrow0 = size_t(h) * a.per_head + a.row_off + out_row;
  const device int8_t* w = W + wrow0 * a.k + lane * 16u;
  const device half*   sc = S + wrow0 * nb + (lane >> 3u); // 16 elems/lane -> 8 lanes per 128-block
  const device bfloat* x = X + size_t(r) * a.stride + size_t(h) * a.k + lane * 16u;

  float acc[RPS] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint k0 = 0u; k0 < a.k; k0 += 512u) {
    if (k0 + lane * 16u < a.k) {
      float4 xt[4];
      HINT_UNROLL
      for (int i = 0; i < 4; ++i) {
        xt[i] = float4(float(x[4 * i + 0]), float(x[4 * i + 1]), float(x[4 * i + 2]), float(x[4 * i + 3]));
      }
      for (uint j = 0u; j < cols; ++j) {
        const device char4* wp = (const device char4*)(w + size_t(j) * a.k);
        float d = dot(xt[0], float4(wp[0])) + dot(xt[1], float4(wp[1])) +
                  dot(xt[2], float4(wp[2])) + dot(xt[3], float4(wp[3]));
        acc[j] += float(sc[size_t(j) * nb]) * d;
      }
    }
    w += 512;
    sc += 4;
    x += 512;
  }
  for (uint j = 0u; j < cols; ++j) {
    const float v = simd_sum(acc[j]);
    if (lane == 0u) OUT[(size_t(r) * a.heads + h) * a.n + out_row + j] = bfloat(v);
  }
}

// Prefill NAX absorb for intact unrotated INT8_G128 kv_b_proj (64x64 tiles per head, direct int8 NAX or bf16 NAX!)
// Since K = nope = 256 and N = kv_lora = 512 (W is [H*(nope+v), kv_lora] transposed!),
// we quantize X [M, H, 256] per-row and multiply by W_k [256, 512] in 64x64 tiles using BF16/FP32 NAX!
// Actually for kv_b_proj absorb (M x 256 x 512 x 64 heads), 256 is K and 512 is N:
// W_k[k, n] has scale per 128 along n! So W_k[k, c0..c0+63] shares ONE scale S[k, c0>>7] for ALL 64 cols!
// That means we can run direct-to-INT8 16x32x64 NAX OR BF16 NAX cleanly — wait: let's run 16x32x64 int8 NAX
// with non-transposed W_k (TB=false, [K=64, N=64]!) so absorb ALSO runs at 2x INT8 NAX TOPS!
[[kernel]] void glm_absorb_nax_int8_g128(
    const device int8_t* W [[buffer(0)]],
    const device half*   S [[buffer(1)]],
    const device bfloat* X [[buffer(2)]],
    device bfloat*       Y [[buffer(3)]],
    constant GlmKvInt8Args& a [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
  // Grid: (kv_lora/64, ceil(M/64), heads), TG: (128, 1, 1)
  const int col0 = int(tgid.x) * 64;
  const int row0 = int(tgid.y) * 64;
  const int h = int(tgid.z);
  const int live_rows = metal::min(64, int(a.rows) - row0);
  if (live_rows <= 0) return;

  threadgroup int8_t tg_a[64 * 64]; // [64 rows, 64 K]
  threadgroup int8_t tg_w[64 * 64]; // [64 N, 64 K] transposed in TG so TB=true matches!
  threadgroup float  tg_as[64];

  const int t = int(sg) * 32 + int(lane); // 0..127
  const int r_loc = t >> 1;               // 0..63
  const int half_k = t & 1;               // 0..1
  const int tm = 32 * int(sg >> 1);
  const int tn = 32 * int(sg & 1);
  const size_t nb = size_t(a.n >> 7u);
  const size_t w_head = size_t(h) * a.per_head + a.row_off;
  const uint s_blk = uint(col0) >> 7u;    // all 64 cols [col0..col0+63] share this single 128-scale!

  constexpr auto shape_mul = matmul2d_descriptor(16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<shape_mul, execution_simdgroup> op_mul;
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> a_ten(tg_a, dextents<int32_t, 2>(64, 64));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten(tg_w, dextents<int32_t, 2>(64, 64));
  auto a_init = a_ten.slice(0, 0);
  auto b_init = b_ten.slice(0, 0);
  auto acc_i32 = op_mul.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a_init)>,
      metal::remove_addrspace_t<decltype(b_init)>, int32_t>();
  const uint cap = acc_i32.get_capacity();

  float acc_f[2][16];
  int el_row[2][16];
  int el_col[16];
  HINT_UNROLL
  for (uint e = 0u; e < 16u; ++e) {
    acc_f[0][e] = 0.0f;
    acc_f[1][e] = 0.0f;
    if (e < cap) {
      const auto idx = acc_i32.get_multidimensional_index(e);
      el_col[e] = tn + int(idx[0]);
      el_row[0][e] = tm + int(idx[1]);
      el_row[1][e] = tm + 16 + int(idx[1]);
    }
  }

  const int ar_src = row0 + (r_loc < live_rows ? r_loc : 0);
  const device bfloat* x_row_p = X + size_t(ar_src) * a.stride + size_t(h) * a.k + half_k * 32;

  for (uint k0 = 0u; k0 < a.k; k0 += 64u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Load X[r_loc, k0..k0+63] and scale by S[k0..k0+63, s_blk] BEFORE quantizing to int8!
    // Because W[k, col0..col0+63] all share S[k, s_blk], folding S[k, s_blk] into X makes W purely unscaled int8!
    float xv[32];
    float amax = 0.0f;
    const device bfloat* xp = x_row_p + k0;
    const device half* sp = S + (w_head + k0 + half_k * 32) * nb + s_blk;
    HINT_UNROLL
    for (int i = 0; i < 32; ++i) {
      const float v = float(xp[i]) * float(sp[size_t(i) * nb]);
      xv[i] = v;
      amax = metal::max(amax, metal::fabs(v));
    }
    const float g_amax = metal::max(amax, simd_shuffle_xor(amax, 1u));
    const float sc = (g_amax > 1e-12f) ? (g_amax / 127.0f) : 0.0f;
    const float inv_sc = (g_amax > 1e-12f) ? (127.0f / g_amax) : 0.0f;
    if (half_k == 0) tg_as[r_loc] = sc;
    threadgroup int8_t* ta = tg_a + r_loc * 64 + half_k * 32;
    HINT_UNROLL
    for (int i = 0; i < 32; ++i) {
      ta[i] = int8_t(metal::clamp(metal::rint(xv[i] * inv_sc), -127.0f, 127.0f));
    }
    // Load W[k0 + r_loc, col0 + half_k*32 .. +31] and transpose into tg_w[col_loc][k_loc]
    const device int8_t* wp = W + (w_head + k0 + r_loc) * a.n + col0 + half_k * 32;
    HINT_UNROLL
    for (int i = 0; i < 32; ++i) {
      tg_w[(half_k * 32 + i) * 64 + r_loc] = wp[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto b_sl = b_ten.slice(0, tn);
    HINT_UNROLL
    for (int m = 0; m < 2; ++m) {
      if (tm + 16 * m >= live_rows) break;
      auto a_sl = a_ten.slice(0, tm + 16 * m);
      op_mul.run(a_sl, b_sl, acc_i32);
      HINT_UNROLL
      for (uint e = 0u; e < 16u; ++e) {
        if (e < cap) {
          acc_f[m][e] += tg_as[el_row[m][e]] * float(acc_i32[e]);
        }
      }
    }
  }

  HINT_UNROLL
  for (int m = 0; m < 2; ++m) {
    if (tm + 16 * m >= live_rows) break;
    HINT_UNROLL
    for (uint e = 0u; e < 16u; ++e) {
      if (e < cap) {
        const int rr = el_row[m][e];
        const int cc = el_col[e];
        if (rr < live_rows) {
          Y[(size_t(row0 + rr) * a.heads + h) * a.n + (col0 + cc)] = bfloat(acc_f[m][e]);
        }
      }
    }
  }
}


// Prefill NAX unabsorb for intact unrotated INT8_G128 kv_b_proj (batched over heads!)
// Grid: (v_dim/64, ceil(M/64), heads), TG: (128, 1, 1)
[[kernel]] void glm_unabsorb_nax_int8_g128(
    const device int8_t* W [[buffer(0)]],
    const device half*   S [[buffer(1)]],
    const device bfloat* X [[buffer(2)]],
    device bfloat*       Y [[buffer(3)]],
    constant GlmKvInt8Args& a [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
  const int col0 = int(tgid.x) * 64;
  const int row0 = int(tgid.y) * 64;
  const int h = int(tgid.z);
  const int live_rows = metal::min(64, int(a.rows) - row0);
  if (live_rows <= 0) return;

  threadgroup int8_t tg_a[64 * 128];
  threadgroup int8_t tg_w[64 * 128];
  threadgroup float  tg_as[64];
  threadgroup float  tg_ws[64];

  const int t = int(sg) * 32 + int(lane);
  const int r_loc = t >> 1;
  const int half_k = t & 1;
  const int tm = 32 * int(sg >> 1);
  const int tn = 32 * int(sg & 1);
  const int nb = int(a.k >> 7u);
  const size_t wrow = size_t(h) * a.per_head + a.row_off + col0 + r_loc;

  constexpr auto shape_acc = matmul2d_descriptor(16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape_acc, execution_simdgroup> op_acc;

  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> a_ten(tg_a, dextents<int32_t, 2>(128, 64));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten(tg_w, dextents<int32_t, 2>(128, 64));
  auto a_init = a_ten.slice(0, 0);
  auto b_init = b_ten.slice(0, 0);
  auto acc_i32 = op_acc.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a_init)>,
      metal::remove_addrspace_t<decltype(b_init)>, int32_t>();
  const uint cap = acc_i32.get_capacity();

  float acc_f[2][16];
  int el_row[2][16];
  int el_col[16];
  HINT_UNROLL
  for (uint e = 0u; e < 16u; ++e) {
    acc_f[0][e] = 0.0f;
    acc_f[1][e] = 0.0f;
    if (e < cap) {
      const auto idx = acc_i32.get_multidimensional_index(e);
      el_col[e] = tn + int(idx[0]);
      el_row[0][e] = tm + int(idx[1]);
      el_row[1][e] = tm + 16 + int(idx[1]);
    }
  }

  const int ar_src = row0 + (r_loc < live_rows ? r_loc : 0);
  const device bfloat* xp_base = X + size_t(ar_src) * a.stride + size_t(h) * a.k + half_k * 64;
  const device int8_t* wp_base = W + wrow * a.k + half_k * 64;
  const device half*   ws_base = S + wrow * nb;
  threadgroup uint4*   tgw4 = (threadgroup uint4*)(tg_w + r_loc * 128 + half_k * 64);

  for (int b = 0; b < nb; ++b) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device uint4* src_w = (const device uint4*)(wp_base + size_t(b) * 128);
    tgw4[0] = src_w[0]; tgw4[1] = src_w[1]; tgw4[2] = src_w[2]; tgw4[3] = src_w[3];
    if (half_k == 0) tg_ws[r_loc] = float(ws_base[b]);

    float xv[64];
    float amax = 0.0f;
    const device bfloat* xp = xp_base + size_t(b) * 128;
    HINT_UNROLL
    for (int i = 0; i < 64; ++i) {
      const float v = float(xp[i]);
      xv[i] = v;
      amax = metal::max(amax, metal::fabs(v));
    }
    const float g_amax = metal::max(amax, simd_shuffle_xor(amax, 1u));
    const float sc = (g_amax > 1e-12f) ? (g_amax / 127.0f) : 0.0f;
    const float inv_sc = (g_amax > 1e-12f) ? (127.0f / g_amax) : 0.0f;
    if (half_k == 0) tg_as[r_loc] = sc;
    threadgroup int8_t* ta = tg_a + r_loc * 128 + half_k * 64;
    HINT_UNROLL
    for (int i = 0; i < 64; ++i) {
      ta[i] = int8_t(metal::clamp(metal::rint(xv[i] * inv_sc), -127.0f, 127.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto b0 = b_ten.slice(0, tn);
    auto b1 = b_ten.slice(64, tn);
    HINT_UNROLL
    for (int m = 0; m < 2; ++m) {
      if (tm + 16 * m >= live_rows) break;
      HINT_UNROLL
      for (uint e = 0u; e < 16u; ++e) if (e < cap) acc_i32[e] = 0;
      auto a0 = a_ten.slice(0, tm + 16 * m);
      auto a1 = a_ten.slice(64, tm + 16 * m);
      op_acc.run(a0, b0, acc_i32);
      op_acc.run(a1, b1, acc_i32);
      HINT_UNROLL
      for (uint e = 0u; e < 16u; ++e) {
        if (e < cap) {
          acc_f[m][e] += (tg_ws[el_col[e]] * tg_as[el_row[m][e]]) * float(acc_i32[e]);
        }
      }
    }
  }

  HINT_UNROLL
  for (int m = 0; m < 2; ++m) {
    if (tm + 16 * m >= live_rows) break;
    HINT_UNROLL
    for (uint e = 0u; e < 16u; ++e) {
      if (e < cap) {
        const int rr = el_row[m][e];
        const int cc = el_col[e];
        if (rr < live_rows) {
          Y[(size_t(row0 + rr) * a.heads + h) * a.n + (col0 + cc)] = bfloat(acc_f[m][e]);
        }
      }
    }
  }
}

// ============================================================================
// SIOQ v0.9.0 Standardized Zero-Drain Metal 4.1 NAX Kernels
//   - k_sioq_act_rot_hwide_i8_tok : Wide-FWHT (rot_width <= 4096) + per-tok INT8
//   - k_sioq_hi8_prefill_row      : Zero-drain HI8_ROW Metal 4.1 NAX GEMM
//   - k_sioq_hi4_prefill_row      : Zero-drain HI4_ROW_U4 Metal 4.1 NAX GEMM
//   - k_sioq_pop25_prefill        : Direct-INT8 POP25 ring128 NAX prefill GEMM
//   - k_sioq_pop25_decode         : Direct-INT8 POP25 ring128 decode matvec
// ============================================================================

struct SioqV09RotArgs {
  uint rows;
  uint cols;
  uint rot_width;
  uint pad;
};

// Unnormalized 128-element FWHT in registers + 5 simd_shuffle_xor stages (0 TG barriers!)
inline void sioq_v096_fwht128_unnorm_simd(thread float (&v)[4], uint lane) {
  {
    const float a0 = v[0] + v[1], b0 = v[0] - v[1];
    const float a1 = v[2] + v[3], b1 = v[2] - v[3];
    v[0] = a0; v[1] = b0; v[2] = a1; v[3] = b1;
  }
  {
    const float a0 = v[0] + v[2], b0 = v[0] - v[2];
    const float a1 = v[1] + v[3], b1 = v[1] - v[3];
    v[0] = a0; v[2] = b0; v[1] = a1; v[3] = b1;
  }
  HINT_UNROLL
  for (ushort mask = 1u; mask <= 16u; mask <<= 1u) {
    const bool hi = (lane & mask) != 0u;
    HINT_UNROLL
    for (int i = 0; i < 4; ++i) {
      const float other = simd_shuffle_xor(v[i], mask);
      v[i] = hi ? (other - v[i]) : (v[i] + other);
    }
  }
}

// Wide-FWHT (rot_width in {128, 256, 512, 1024, 2048, 4096}) + per-token symmetric INT8.
// v0.9.6: Uses 5-shuffle simd_shuffle_xor FWHT-128 for stages h=1..64 (0 TG barriers for H128, -7 barriers for HWIDE).
// Grid: (1, rows, 1), TG: (256, 1, 1) -> handles full row in threadgroup memory (<= 4096 floats = 16 KiB).
[[kernel]] void k_sioq_act_rot_hwide_i8_tok(
    const device float*  X          [[buffer(0)]],
    const device float*  rot_signs  [[buffer(1)]],
    device int8_t*       act_i8     [[buffer(2)]],
    device float*        act_scale  [[buffer(3)]],
    constant SioqV09RotArgs& a      [[buffer(4)]],
    uint3 tgid                      [[threadgroup_position_in_grid]],
    uint  tid                       [[thread_index_in_threadgroup]],
    uint  sg                        [[simdgroup_index_in_threadgroup]],
    uint  lane                      [[thread_index_in_simdgroup]]) {
  const uint row = tgid.y;
  if (row >= a.rows) return;
  const uint cols = a.cols;
  const uint rw = a.rot_width;
  const float inv_sqrt = metal::rsqrt(float(rw));

  threadgroup float tg_buf[4096];
  threadgroup float tg_max[8];

  const device float* xp = X + size_t(row) * cols;
  device int8_t* dst = act_i8 + size_t(row) * cols;

  // Pass 1: rotate each rot_width block and find row amax
  float local_max = 0.0f;
  for (uint base = 0u; base < cols; base += rw) {
    if (rw >= 128u) {
      const uint n_sub128 = rw >> 7u;
      for (uint s128 = sg; s128 < n_sub128; s128 += 8u) {
        const uint off = (s128 << 7u) + (lane << 2u);
        const float4 xv = *(const device float4*)(xp + base + off);
        const float4 sv = *(const device float4*)(rot_signs + base + off);
        float v[4] = { xv.x * sv.x, xv.y * sv.y, xv.z * sv.z, xv.w * sv.w };
        sioq_v096_fwht128_unnorm_simd(v, lane);
        if (rw == 128u) {
          v[0] *= inv_sqrt; v[1] *= inv_sqrt; v[2] *= inv_sqrt; v[3] *= inv_sqrt;
          local_max = metal::max(local_max, metal::max(metal::max(metal::fabs(v[0]), metal::fabs(v[1])),
                                                       metal::max(metal::fabs(v[2]), metal::fabs(v[3]))));
        }
        *(threadgroup float4*)(tg_buf + off) = float4(v[0], v[1], v[2], v[3]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (rw > 128u) {
        for (uint h = 128u; h < rw; h <<= 1u) {
          const uint half_n = rw >> 1u;
          for (uint idx = tid; idx < half_n; idx += 256u) {
            const uint blk = idx / h;
            const uint j = idx - blk * h;
            const uint i0 = blk * (h << 1u) + j;
            const float u = tg_buf[i0];
            const float v = tg_buf[i0 + h];
            tg_buf[i0] = u + v;
            tg_buf[i0 + h] = u - v;
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint i = tid; i < rw; i += 256u) {
          const float val = tg_buf[i] * inv_sqrt;
          tg_buf[i] = val;
          local_max = metal::max(local_max, metal::fabs(val));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    } else {
      for (uint i = tid; i < rw; i += 256u) {
        tg_buf[i] = xp[base + i] * rot_signs[base + i];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint h = 1u; h < rw; h <<= 1u) {
        const uint half_n = rw >> 1u;
        for (uint idx = tid; idx < half_n; idx += 256u) {
          const uint blk = idx / h;
          const uint j = idx - blk * h;
          const uint i0 = blk * (h << 1u) + j;
          const float u = tg_buf[i0];
          const float v = tg_buf[i0 + h];
          tg_buf[i0] = u + v;
          tg_buf[i0 + h] = u - v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      for (uint i = tid; i < rw; i += 256u) {
        const float val = tg_buf[i] * inv_sqrt;
        tg_buf[i] = val;
        local_max = metal::max(local_max, metal::fabs(val));
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (cols == rw) break;
  }

  local_max = simd_max(local_max);
  if (lane == 0u) tg_max[sg] = local_max;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float amax = 0.0f;
  HINT_UNROLL
  for (uint w = 0u; w < 8u; ++w) amax = metal::max(amax, tg_max[w]);
  const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
  const float inv_sc = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
  if (tid == 0u) act_scale[row] = sc;

  if (cols == rw) {
    for (uint i = tid; i < cols; i += 256u) {
      dst[i] = int8_t(metal::clamp(metal::rint(tg_buf[i] * inv_sc), -127.0f, 127.0f));
    }
  } else {
    for (uint base = 0u; base < cols; base += rw) {
      if (rw >= 128u) {
        const uint n_sub128 = rw >> 7u;
        for (uint s128 = sg; s128 < n_sub128; s128 += 8u) {
          const uint off = (s128 << 7u) + (lane << 2u);
          const float4 xv = *(const device float4*)(xp + base + off);
          const float4 sv = *(const device float4*)(rot_signs + base + off);
          float v[4] = { xv.x * sv.x, xv.y * sv.y, xv.z * sv.z, xv.w * sv.w };
          sioq_v096_fwht128_unnorm_simd(v, lane);
          if (rw == 128u) {
            char4 q;
            q.x = int8_t(metal::clamp(metal::rint((v[0] * inv_sqrt) * inv_sc), -127.0f, 127.0f));
            q.y = int8_t(metal::clamp(metal::rint((v[1] * inv_sqrt) * inv_sc), -127.0f, 127.0f));
            q.z = int8_t(metal::clamp(metal::rint((v[2] * inv_sqrt) * inv_sc), -127.0f, 127.0f));
            q.w = int8_t(metal::clamp(metal::rint((v[3] * inv_sqrt) * inv_sc), -127.0f, 127.0f));
            *(device char4*)(dst + base + off) = q;
          } else {
            *(threadgroup float4*)(tg_buf + off) = float4(v[0], v[1], v[2], v[3]);
          }
        }
        if (rw > 128u) {
          threadgroup_barrier(mem_flags::mem_threadgroup);
          for (uint h = 128u; h < rw; h <<= 1u) {
            const uint half_n = rw >> 1u;
            for (uint idx = tid; idx < half_n; idx += 256u) {
              const uint blk = idx / h;
              const uint j = idx - blk * h;
              const uint i0 = blk * (h << 1u) + j;
              const float u = tg_buf[i0];
              const float v = tg_buf[i0 + h];
              tg_buf[i0] = u + v;
              tg_buf[i0 + h] = u - v;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
          }
          for (uint i = tid; i < rw; i += 256u) {
            const float val = tg_buf[i] * inv_sqrt;
            dst[base + i] = int8_t(metal::clamp(metal::rint(val * inv_sc), -127.0f, 127.0f));
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
      } else {
        for (uint i = tid; i < rw; i += 256u) {
          tg_buf[i] = xp[base + i] * rot_signs[base + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint h = 1u; h < rw; h <<= 1u) {
          const uint half_n = rw >> 1u;
          for (uint idx = tid; idx < half_n; idx += 256u) {
            const uint blk = idx / h;
            const uint j = idx - blk * h;
            const uint i0 = blk * (h << 1u) + j;
            const float u = tg_buf[i0];
            const float v = tg_buf[i0 + h];
            tg_buf[i0] = u + v;
            tg_buf[i0 + h] = u - v;
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint i = tid; i < rw; i += 256u) {
          const float val = tg_buf[i] * inv_sqrt;
          dst[base + i] = int8_t(metal::clamp(metal::rint(val * inv_sc), -127.0f, 127.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }
}

struct SioqV09GemmArgs {
  uint M;
  uint N;
  uint K;
  uint rate_q4;
};

// Zero-Drain HI8_ROW Metal 4.1 NAX Prefill GEMM (v0.9.1 Direct-NAX zero-TG / zero-barrier 32x32x128):
//   C[m, n] = ((float)sum_k act_i8[m,k] * hi_codes[n,k] * act_scale[m]) * float(hi_super_f16[n])
// Tile: BM=64, BN=64, BK=128 (4 simdgroups = 128 threads, each SG owns 32x32x128 directly from device tensors).
// ZERO threadgroup memory, ZERO barriers, ZERO mid-K drain!
// Grid: (ceil(N/64), ceil(M/64), 1), TG: (128, 1, 1)
[[kernel]] void k_sioq_hi8_prefill_row(
    const device int8_t* act_i8       [[buffer(0)]],
    const device float*  act_scale    [[buffer(1)]],
    const device int8_t* hi_codes     [[buffer(2)]],
    const device half*   hi_super_f16 [[buffer(3)]],
    device float*        out_C        [[buffer(4)]],
    constant SioqV09GemmArgs& a       [[buffer(5)]],
    uint3 tgid                        [[threadgroup_position_in_grid]],
    uint  sg                          [[simdgroup_index_in_threadgroup]],
    uint  lane                        [[thread_index_in_simdgroup]]) {
  (void)lane;
  const uint col0 = tgid.x * 64u;
  const uint row0 = tgid.y * 64u;
  if (row0 >= a.M || col0 >= a.N) return;
  const uint live_rows = metal::min(64u, a.M - row0);
  const uint live_cols = metal::min(64u, a.N - col0);

  const uint tm = 32u * (sg >> 1u);
  const uint tn = 32u * (sg & 1u);
  const uint nb = a.K >> 7u;

  constexpr auto shape_acc = matmul2d_descriptor(32, 32, 128, false, true, false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape_acc, execution_simdgroup> op_acc;

  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> a_dev(
      (device int8_t*)act_i8, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> b_dev(
      (device int8_t*)hi_codes, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N)));

  auto a_init = a_dev.template slice<128, 32>(0, int32_t(row0 + tm));
  auto b_init = b_dev.template slice<128, 32>(0, int32_t(col0 + tn));
  auto acc = op_acc.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a_init)>,
      metal::remove_addrspace_t<decltype(b_init)>, int32_t>();
  const uint cap = acc.get_capacity();
  HINT_UNROLL
  for (uint e = 0u; e < cap; ++e) {
    acc[e] = 0;
  }

  for (uint b = 0u; b < nb; ++b) {
    const int32_t k_off = int32_t(b * 128u);
    auto a_sl = a_dev.template slice<128, 32>(k_off, int32_t(row0 + tm));
    auto b_sl = b_dev.template slice<128, 32>(k_off, int32_t(col0 + tn));
    op_acc.run(a_sl, b_sl, acc);
  }

  // Single epilogue scale multiply (exact 0-ULP match to sioq_hi8_gemm_i8_ref)
  HINT_UNROLL
  for (uint e = 0u; e < cap; ++e) {
    const auto idx = acc.get_multidimensional_index(e);
    const uint cc = tn + uint(idx[0]);
    const uint rr = tm + uint(idx[1]);
    if (cc < live_cols && rr < live_rows) {
      const float w_sc = float(hi_super_f16[col0 + cc]);
      out_C[size_t(row0 + rr) * a.N + (col0 + cc)] = (float(acc[e]) * act_scale[row0 + rr]) * w_sc;
    }
  }
}

// Zero-Drain HI4_ROW_U4 (SIOQ_SCALE_HI4_ROW_U4 = 15) Metal 4.1 NAX Prefill GEMM (v0.9.1):
//   hi4_scales = [hi_super_f16 (N * 2 B) | hi4_sub_u4 (N * K / 32 B)] (v0.9 packed layout, aux_bytes = 0)
//   ZERO tg_a (direct device tensor A.slice<128,32>), double-buffered tg_w[2] (1 barrier/step),
//   single 32x32x128 NAX MMA per SG per K=128 block, ZERO mid-K drain!
// Grid: (ceil(N/64), ceil(M/64), 1), TG: (128, 1, 1)
[[kernel]] void k_sioq_hi4_prefill_row(
    const device int8_t*  act_i8     [[buffer(0)]],
    const device float*   act_scale  [[buffer(1)]],
    const device uint8_t* hi_codes   [[buffer(2)]],
    const device uint8_t* hi4_scales [[buffer(3)]],
    device float*         out_C      [[buffer(4)]],
    constant SioqV09GemmArgs& a      [[buffer(5)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint  sg                         [[simdgroup_index_in_threadgroup]],
    uint  lane                       [[thread_index_in_simdgroup]]) {
  const uint col0 = tgid.x * 64u;
  const uint row0 = tgid.y * 64u;
  if (row0 >= a.M || col0 >= a.N) return;
  const uint live_rows = metal::min(64u, a.M - row0);
  const uint live_cols = metal::min(64u, a.N - col0);

  threadgroup int8_t tg_w[2][64 * 128];

  const uint t = sg * 32u + lane;
  const uint r_loc = t >> 1u;     // 0..63
  const uint half_k = t & 1u;     // 0..1 (64 elements = 4 sub-blocks of 16)
  const uint tm = 32u * (sg >> 1u);
  const uint tn = 32u * (sg & 1u);
  const uint nb = a.K >> 7u;

  constexpr auto shape_acc = matmul2d_descriptor(32, 32, 128, false, true, false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape_acc, execution_simdgroup> op_acc;

  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> a_dev(
      (device int8_t*)act_i8, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten0(tg_w[0], dextents<int32_t, 2>(128, 64));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten1(tg_w[1], dextents<int32_t, 2>(128, 64));

  auto a_init = a_dev.template slice<128, 32>(0, int32_t(row0 + tm));
  auto b_init = b_ten0.template slice<128, 32>(0, int32_t(tn));
  auto acc = op_acc.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a_init)>,
      metal::remove_addrspace_t<decltype(b_init)>, int32_t>();
  const uint cap = acc.get_capacity();
  HINT_UNROLL
  for (uint e = 0u; e < cap; ++e) {
    acc[e] = 0;
  }

  const device half*    hi_super_f16 = (const device half*)hi4_scales;
  const device uint8_t* hi4_sub_u4   = hi4_scales + size_t(a.N) * 2u;

  const uint wr_src = col0 + (r_loc < live_cols ? r_loc : 0u);
  const device uint8_t* wc_base = hi_codes + size_t(wr_src) * (a.K >> 1u) + half_k * 32u;
  const device uint8_t* ws_base = hi4_sub_u4 + size_t(wr_src) * (a.K >> 5u) + half_k * 2u;

  for (uint b = 0u; b < nb; ++b) {
    const uint ping = b & 1u;
    threadgroup char4* tgw4 = (threadgroup char4*)(tg_w[ping] + r_loc * 128u + half_k * 64u);
    const device uint8_t* cp = wc_base + size_t(b) * 64u;
    const device uint8_t* sp = ws_base + size_t(b) * 4u;
    const uint8_t sb0 = sp[0];
    const uint8_t sb1 = sp[1];
    const int m[4] = {
      int(sb0 & 0x0Fu) + 1, int(sb0 >> 4u) + 1,
      int(sb1 & 0x0Fu) + 1, int(sb1 >> 4u) + 1
    };
    HINT_UNROLL
    for (int g = 0; g < 4; ++g) {
      const int mg = m[g];
      HINT_UNROLL
      for (int i = 0; i < 4; ++i) {
        const uint8_t b0 = cp[g * 8 + i * 2 + 0];
        const uint8_t b1 = cp[g * 8 + i * 2 + 1];
        const int q0 = int(b0 & 0x0Fu) - 8;
        const int q1 = int(b0 >> 4u) - 8;
        const int q2 = int(b1 & 0x0Fu) - 8;
        const int q3 = int(b1 >> 4u) - 8;
        tgw4[g * 4 + i] = char4(int8_t(q0 * mg), int8_t(q1 * mg), int8_t(q2 * mg), int8_t(q3 * mg));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto a_sl = a_dev.template slice<128, 32>(int32_t(b * 128u), int32_t(row0 + tm));
    if (ping == 0u) {
      auto b_sl = b_ten0.template slice<128, 32>(0, int32_t(tn));
      op_acc.run(a_sl, b_sl, acc);
    } else {
      auto b_sl = b_ten1.template slice<128, 32>(0, int32_t(tn));
      op_acc.run(a_sl, b_sl, acc);
    }
  }

  // Single epilogue multiply (exact 0-ULP match to sioq_hi4_gemm_i8_ref_packed!)
  HINT_UNROLL
  for (uint e = 0u; e < cap; ++e) {
    const auto idx = acc.get_multidimensional_index(e);
    const uint cc = tn + uint(idx[0]);
    const uint rr = tm + uint(idx[1]);
    if (cc < live_cols && rr < live_rows) {
      const float w_sc = float(hi_super_f16[col0 + cc]);
      out_C[size_t(row0 + rr) * a.N + (col0 + cc)] = (float(acc[e]) * act_scale[row0 + rr]) * w_sc;
    }
  }
}

// Inline POP25 helper matching include/sioq_math.h:sioq_pop25_eval_i8
inline int8_t sioq_v09_pop25_i8(uint16_t state16) {
  const uint m = (uint(state16) * 0xCBAC1FEDu + 0x9E3779B9u) >> 8u;
  return int8_t(int(popcount(m)) - 12);
}

// Direct-INT8 POP25 closed-ring128 (2.00 bpw, rate_q4 = 8) Metal 4.1 Direct-NAX Prefill GEMM (v0.9.3).
// Upgraded from 16x32x64 + tg_a to 32x32x128 direct a_dev + double-buffered tg_w[2] +
// branchless 64-bit sliding-window 4-weight unpack (3x faster, 0-ULP bit-exact!).
// W_words [N, (K/128) * 8] uint32 (stateless reverse-window 16-bit closed ring128, 2 bits/wt).
// Grid: (ceil(N/64), ceil(M/64), 1), TG: (128, 1, 1)
[[kernel]] void k_sioq_pop25_prefill(
    const device int8_t*   act_i8       [[buffer(0)]],
    const device float*    act_scale    [[buffer(1)]],
    const device uint32_t* w_words      [[buffer(2)]],
    const device half*     hi_super_f16 [[buffer(3)]],
    device float*          out_C        [[buffer(4)]],
    constant SioqV09GemmArgs& a         [[buffer(5)]],
    uint3 tgid                          [[threadgroup_position_in_grid]],
    uint  sg                            [[simdgroup_index_in_threadgroup]],
    uint  lane                          [[thread_index_in_simdgroup]]) {
  const uint col0 = tgid.x * 64u;
  const uint row0 = tgid.y * 64u;
  if (row0 >= a.M || col0 >= a.N) return;
  const uint live_rows = metal::min(64u, a.M - row0);
  const uint live_cols = metal::min(64u, a.N - col0);

  threadgroup int8_t tg_w[2][64 * 128];

  const uint t = sg * 32u + lane;
  const uint r_loc = t >> 1u;
  const uint half_k = t & 1u;
  const uint tm = 32u * (sg >> 1u);
  const uint tn = 32u * (sg & 1u);
  const uint nb = a.K >> 7u;

  constexpr auto shape_acc = matmul2d_descriptor(32, 32, 128, false, true, false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape_acc, execution_simdgroup> op_acc;

  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> a_dev(
      (device int8_t*)act_i8, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten0(tg_w[0], dextents<int32_t, 2>(128, 64));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten1(tg_w[1], dextents<int32_t, 2>(128, 64));

  auto a_init = a_dev.template slice<128, 32>(0, int32_t(row0 + tm));
  auto b_init = b_ten0.template slice<128, 32>(0, int32_t(tn));
  auto acc = op_acc.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a_init)>,
      metal::remove_addrspace_t<decltype(b_init)>, int32_t>();
  const uint cap = acc.get_capacity();
  HINT_UNROLL
  for (uint e = 0u; e < cap; ++e) acc[e] = 0;

  const uint wr_src = col0 + (r_loc < live_cols ? r_loc : 0u);
  const device uint32_t* ww_row = w_words + size_t(wr_src) * nb * 8u;

  for (uint b = 0u; b < nb; ++b) {
    const uint ping = b & 1u;
    threadgroup char4* tgw4 = (threadgroup char4*)(tg_w[ping] + r_loc * 128u + half_k * 64u);
    const device uint32_t* wd = ww_row + size_t(b) * 8u;

    uint32_t wl[5];
    if (half_k == 0u) {
      wl[0] = wd[4]; wl[1] = wd[5]; wl[2] = wd[6]; wl[3] = wd[7]; wl[4] = wd[0];
    } else {
      wl[0] = wd[0]; wl[1] = wd[1]; wl[2] = wd[2]; wl[3] = wd[3]; wl[4] = wd[4];
    }

    // 4 words x 4 char4 = 64 weights via branchless uint64_t sliding window!
    HINT_UNROLL
    for (uint wi = 0u; wi < 4u; ++wi) {
      const uint32_t cur = wl[3u - wi];
      const uint32_t nxt = wl[4u - wi];
      const uint64_t pair64 = (uint64_t(nxt) << 32u) | uint64_t(cur);
      HINT_UNROLL
      for (uint grp = 0u; grp < 4u; ++grp) {
        const uint bo0 = 30u - grp * 8u;
        const uint16_t s0 = uint16_t((pair64 >> (bo0 - 0u)) & 0xFFFFu);
        const uint16_t s1 = uint16_t((pair64 >> (bo0 - 2u)) & 0xFFFFu);
        const uint16_t s2 = uint16_t((pair64 >> (bo0 - 4u)) & 0xFFFFu);
        const uint16_t s3 = uint16_t((pair64 >> (bo0 - 6u)) & 0xFFFFu);
        tgw4[wi * 4u + grp] = char4(
            sioq_v09_pop25_i8(s0), sioq_v09_pop25_i8(s1),
            sioq_v09_pop25_i8(s2), sioq_v09_pop25_i8(s3));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto a_sl = a_dev.template slice<128, 32>(int32_t(b * 128u), int32_t(row0 + tm));
    if (ping == 0u) {
      auto b_sl = b_ten0.template slice<128, 32>(0, int32_t(tn));
      op_acc.run(a_sl, b_sl, acc);
    } else {
      auto b_sl = b_ten1.template slice<128, 32>(0, int32_t(tn));
      op_acc.run(a_sl, b_sl, acc);
    }
  }

  HINT_UNROLL
  for (uint e = 0u; e < cap; ++e) {
    const auto idx = acc.get_multidimensional_index(e);
    const uint cc = tn + uint(idx[0]);
    const uint rr = tm + uint(idx[1]);
    if (cc < live_cols && rr < live_rows) {
      const float w_sc = float(hi_super_f16[col0 + cc]);
      out_C[size_t(row0 + rr) * a.N + (col0 + cc)] = (float(acc[e]) * act_scale[row0 + rr]) * w_sc;
    }
  }
}

// Direct-INT8 POP25 decode matvec (M=1, 1 simdgroup per output row).
// Grid: (N, 1, 1), TG: (32, 1, 1)
[[kernel]] void k_sioq_pop25_decode(
    const device int8_t*   act_i8       [[buffer(0)]],
    const device float*    act_scale    [[buffer(1)]],
    const device uint32_t* w_words      [[buffer(2)]],
    const device half*     hi_super_f16 [[buffer(3)]],
    device float*          out_y        [[buffer(4)]],
    constant SioqV09GemmArgs& a         [[buffer(5)]],
    uint3 tgid                          [[threadgroup_position_in_grid]],
    uint  lane                          [[thread_index_in_simdgroup]]) {
  const uint n = tgid.x;
  if (n >= a.N) return;
  const uint nb = a.K >> 7u;
  const device uint32_t* ww_row = w_words + size_t(n) * nb * 8u;
  int32_t acc = 0;
  for (uint b = 0u; b < nb; ++b) {
    const device uint32_t* wd = ww_row + size_t(b) * 8u;
    const device int8_t* ab = act_i8 + size_t(b) * 128u;
    HINT_UNROLL
    for (uint s = 0u; s < 4u; ++s) {
      const uint ts = lane * 4u + s;
      const uint bit_pos = 256u - ((ts + 1u) * 2u);
      const uint widx = bit_pos >> 5u;
      const uint boff = bit_pos & 31u;
      uint val = wd[widx] >> boff;
      if (boff + 16u > 32u) {
        val |= wd[(widx + 1u) & 7u] << (32u - boff);
      }
      acc += int32_t(ab[ts]) * int32_t(sioq_v09_pop25_i8(uint16_t(val & 0xFFFFu)));
    }
  }
  const int32_t sum = simd_sum(acc);
  if (lane == 0u) {
    out_y[n] = (float(sum) * act_scale[0]) * float(hi_super_f16[n]);
  }
}

// ============================================================================
// SiOQ v0.9.3: Speed / Quality / Both Metal 4.1 NAX Kernels (Strict 0-ULP)
//   - HSQ4-Unif-G8  (SIOQ_TIER_HSQ4 + SIOQ_SCALE_HSQ4_ROW_U2_G8,  Speed/Both 4b)
//   - HSQ4-Gauss-G16(SIOQ_TIER_HSQ4 + SIOQ_SCALE_HSQ4_ROW_U4_G16, Quality 4b)
//   - CPT-I8        (SIOQ_TIER_TRELLIS_I8 + SIOQ_CB_CPT_I8,       Quality/Both 2b)
//   - CPT-I8 + RM13 (Fused +0.50 bpw RM(1,3) refinement plane,    2.50 bpw)
//   - PRQ-I8        (SIOQ_TIER_PRQ_I8,                            Speed 2b)
// ============================================================================

constant int8_t SIOQ_V093_CPT_LUT_I8[64] = {
    -120, -105, -95, -88, -82, -77, -72, -68,
     -64,  -60, -57, -54, -51, -48, -45, -42,
     -39,  -36, -34, -31, -29, -26, -24, -21,
     -19,  -16, -13, -11,  -8,  -6,  -3,   0,
       3,    6,   8,  11,  13,  16,  19,  21,
      24,   26,  29,  31,  34,  36,  39,  42,
      45,   48,  51,  54,  57,  60,  64,  68,
      72,   77,  82,  88,  95, 105, 120,   0
};

constant int8_t SIOQ_V093_HSQ4_LUT_GAUSS[16] = {
    -124, -100, -80, -63, -48, -34, -20, -7,
       7,   20,  34,  48,  63,  80, 100, 124
};

inline uint32_t sioq_v093_cpt_idx(uint16_t state16) {
  const uint32_t u1 = (uint32_t(state16) * 0x9E3779B1u + 0x243F6A88u) >> 27u;
  const uint32_t u2 = (uint32_t(state16) * 0x85EBCA77u + 0xB7E15162u) >> 27u;
  return u1 + u2;
}

inline int8_t sioq_v093_hsq4_g16_i8(int8_t lut_val, int mg) {
  const int p = int(lut_val) * mg;
  return int8_t((p >= 0) ? ((p + 8) >> 4) : -((-p + 8) >> 4));
}

// Precomputed 16x16 = 256-byte exact table for HSQ4-Gauss-G16:
// HSQ4_G16_TAB[(mg-1)*16 + q] == sioq_v093_hsq4_g16_i8(SIOQ_V093_HSQ4_LUT_GAUSS[q], mg)
// Zero multiplies, zero branches, zero threadgroup memory, 0-ULP bit-exact!
constant int8_t SIOQ_V096_HSQ4_G16_TAB[256] = {
  /* mg= 1 */   -8,   -6,   -5,   -4,   -3,   -2,   -1,    0,    0,    1,    2,    3,    4,    5,    6,    8,
  /* mg= 2 */  -16,  -13,  -10,   -8,   -6,   -4,   -3,   -1,    1,    3,    4,    6,    8,   10,   13,   16,
  /* mg= 3 */  -23,  -19,  -15,  -12,   -9,   -6,   -4,   -1,    1,    4,    6,    9,   12,   15,   19,   23,
  /* mg= 4 */  -31,  -25,  -20,  -16,  -12,   -9,   -5,   -2,    2,    5,    9,   12,   16,   20,   25,   31,
  /* mg= 5 */  -39,  -31,  -25,  -20,  -15,  -11,   -6,   -2,    2,    6,   11,   15,   20,   25,   31,   39,
  /* mg= 6 */  -47,  -38,  -30,  -24,  -18,  -13,   -8,   -3,    3,    8,   13,   18,   24,   30,   38,   47,
  /* mg= 7 */  -54,  -44,  -35,  -28,  -21,  -15,   -9,   -3,    3,    9,   15,   21,   28,   35,   44,   54,
  /* mg= 8 */  -62,  -50,  -40,  -32,  -24,  -17,  -10,   -4,    4,   10,   17,   24,   32,   40,   50,   62,
  /* mg= 9 */  -70,  -56,  -45,  -35,  -27,  -19,  -11,   -4,    4,   11,   19,   27,   35,   45,   56,   70,
  /* mg=10 */  -78,  -63,  -50,  -39,  -30,  -21,  -13,   -4,    4,   13,   21,   30,   39,   50,   63,   78,
  /* mg=11 */  -85,  -69,  -55,  -43,  -33,  -23,  -14,   -5,    5,   14,   23,   33,   43,   55,   69,   85,
  /* mg=12 */  -93,  -75,  -60,  -47,  -36,  -26,  -15,   -5,    5,   15,   26,   36,   47,   60,   75,   93,
  /* mg=13 */ -101,  -81,  -65,  -51,  -39,  -28,  -16,   -6,    6,   16,   28,   39,   51,   65,   81,  101,
  /* mg=14 */ -109,  -88,  -70,  -55,  -42,  -30,  -18,   -6,    6,   18,   30,   42,   55,   70,   88,  109,
  /* mg=15 */ -116,  -94,  -75,  -59,  -45,  -32,  -19,   -7,    7,   19,   32,   45,   59,   75,   94,  116,
  /* mg=16 */ -124, -100,  -80,  -63,  -48,  -34,  -20,   -7,    7,   20,   34,   48,   63,   80,  100,  124
};

inline void sioq_v093_prq_decode8_tg(uint16_t seed, const threadgroup int8_t* tg_lut,
                                     thread char4& lo4, thread char4& hi4) {
  const uint32_t base = uint32_t(seed & 0x7FFFu);
  const int sign = (seed & 0x8000u) ? -1 : 1;
  uint32_t h0 = base * 0x9E3779B1u + 0x85EBCA77u;
  h0 ^= h0 >> 16u;
  h0 *= 0x7FEB352Du;
  h0 ^= h0 >> 15u;
  uint32_t h1 = base * 0xC2B2AE3Du + 0x27D4EB2Fu;
  h1 ^= h1 >> 15u;
  h1 *= 0x165667B1u;
  h1 ^= h1 >> 16u;
  lo4 = char4(int8_t(sign * int(tg_lut[(h0 >>  0u) & 63u])),
              int8_t(sign * int(tg_lut[(h0 >>  6u) & 63u])),
              int8_t(sign * int(tg_lut[(h0 >> 12u) & 63u])),
              int8_t(sign * int(tg_lut[(h0 >> 18u) & 63u])));
  hi4 = char4(int8_t(sign * int(tg_lut[(h1 >>  0u) & 63u])),
              int8_t(sign * int(tg_lut[(h1 >>  6u) & 63u])),
              int8_t(sign * int(tg_lut[(h1 >> 12u) & 63u])),
              int8_t(sign * int(tg_lut[(h1 >> 18u) & 63u])));
}

// 1. HSQ4-Unif-G8 Direct-NAX Prefill (Speed & Both 4-bit: 0-LUT, 0-shift exact INT8, 4.25 bpw)
//    w_i8 = (2*q - 15) * (2 * (4 - cg))
// Grid: (ceil(N/64), ceil(M/64), 1), TG: (128, 1, 1)
[[kernel]] void k_sioq_hsq4_unif_g8_prefill(
    const device int8_t*  act_i8      [[buffer(0)]],
    const device float*   act_scale   [[buffer(1)]],
    const device uint8_t* hsq_codes   [[buffer(2)]],
    const device uint8_t* hsq_scales  [[buffer(3)]],
    device float*         out_C       [[buffer(4)]],
    constant SioqV09GemmArgs& a       [[buffer(5)]],
    uint3 tgid                        [[threadgroup_position_in_grid]],
    uint  sg                          [[simdgroup_index_in_threadgroup]],
    uint  lane                        [[thread_index_in_simdgroup]]) {
  const uint col0 = tgid.x * 64u;
  const uint row0 = tgid.y * 64u;
  if (row0 >= a.M || col0 >= a.N) return;
  const uint live_rows = metal::min(64u, a.M - row0);
  const uint live_cols = metal::min(64u, a.N - col0);

  threadgroup int8_t tg_w[2][64 * 128];

  const uint t = sg * 32u + lane;
  const uint r_loc = t >> 1u;
  const uint half_k = t & 1u;
  const uint tm = 32u * (sg >> 1u);
  const uint tn = 32u * (sg & 1u);
  const uint nb = a.K >> 7u;

  constexpr auto shape_acc = matmul2d_descriptor(32, 32, 128, false, true, false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape_acc, execution_simdgroup> op_acc;

  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> a_dev(
      (device int8_t*)act_i8, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten0(tg_w[0], dextents<int32_t, 2>(128, 64));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten1(tg_w[1], dextents<int32_t, 2>(128, 64));

  auto a_init = a_dev.template slice<128, 32>(0, int32_t(row0 + tm));
  auto b_init = b_ten0.template slice<128, 32>(0, int32_t(tn));
  auto acc = op_acc.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a_init)>,
      metal::remove_addrspace_t<decltype(b_init)>, int32_t>();
  const uint cap = acc.get_capacity();
  HINT_UNROLL
  for (uint e = 0u; e < cap; ++e) acc[e] = 0;

  const device half*    super_f16 = (const device half*)hsq_scales;
  const device uint8_t* sub_u2    = hsq_scales + size_t(a.N) * 2u;
  const uint wr_src = col0 + (r_loc < live_cols ? r_loc : 0u);
  const device uint8_t* wc_base = hsq_codes + size_t(wr_src) * (a.K >> 1u) + half_k * 32u;
  const device uint8_t* ws_base = sub_u2    + size_t(wr_src) * (a.K >> 5u) + half_k * 2u;

  for (uint b = 0u; b < nb; ++b) {
    const uint ping = b & 1u;
    threadgroup char4* tgw4 = (threadgroup char4*)(tg_w[ping] + r_loc * 128u + half_k * 64u);
    const device uint8_t* cp = wc_base + size_t(b) * 64u;
    const device uint8_t* sp = ws_base + size_t(b) * 4u;
    const uint8_t sp0 = sp[0];
    const uint8_t sp1 = sp[1];
    // 8 groups of 8 weights (2 bits each -> 2 bytes of sub-scales per 64 weights)
    const int m2[8] = {
      2 * (4 - int((sp0 >> 0u) & 3u)), 2 * (4 - int((sp0 >> 2u) & 3u)),
      2 * (4 - int((sp0 >> 4u) & 3u)), 2 * (4 - int((sp0 >> 6u) & 3u)),
      2 * (4 - int((sp1 >> 0u) & 3u)), 2 * (4 - int((sp1 >> 2u) & 3u)),
      2 * (4 - int((sp1 >> 4u) & 3u)), 2 * (4 - int((sp1 >> 6u) & 3u))
    };
    HINT_UNROLL
    for (int g = 0; g < 8; ++g) {
      const int mg2 = m2[g];
      const uint8_t b0 = cp[g * 4 + 0];
      const uint8_t b1 = cp[g * 4 + 1];
      const uint8_t b2 = cp[g * 4 + 2];
      const uint8_t b3 = cp[g * 4 + 3];
      tgw4[g * 2 + 0] = char4(
          int8_t((2 * int(b0 & 0x0Fu) - 15) * mg2),
          int8_t((2 * int(b0 >> 4u)   - 15) * mg2),
          int8_t((2 * int(b1 & 0x0Fu) - 15) * mg2),
          int8_t((2 * int(b1 >> 4u)   - 15) * mg2));
      tgw4[g * 2 + 1] = char4(
          int8_t((2 * int(b2 & 0x0Fu) - 15) * mg2),
          int8_t((2 * int(b2 >> 4u)   - 15) * mg2),
          int8_t((2 * int(b3 & 0x0Fu) - 15) * mg2),
          int8_t((2 * int(b3 >> 4u)   - 15) * mg2));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto a_sl = a_dev.template slice<128, 32>(int32_t(b * 128u), int32_t(row0 + tm));
    if (ping == 0u) {
      auto b_sl = b_ten0.template slice<128, 32>(0, int32_t(tn));
      op_acc.run(a_sl, b_sl, acc);
    } else {
      auto b_sl = b_ten1.template slice<128, 32>(0, int32_t(tn));
      op_acc.run(a_sl, b_sl, acc);
    }
  }

  HINT_UNROLL
  for (uint e = 0u; e < cap; ++e) {
    const auto idx = acc.get_multidimensional_index(e);
    const uint cc = tn + uint(idx[0]);
    const uint rr = tm + uint(idx[1]);
    if (cc < live_cols && rr < live_rows) {
      out_C[size_t(row0 + rr) * a.N + (col0 + cc)] =
          (float(acc[e]) * act_scale[row0 + rr]) * float(super_f16[col0 + cc]);
    }
  }
}

// 2. HSQ4-Unif-G8 Decode Matvec (M=1, m2 factored outside 8-weight dot product!)
// Grid: (N, 1, 1), TG: (32, 1, 1)
[[kernel]] void k_sioq_hsq4_unif_g8_decode(
    const device int8_t*  act_i8      [[buffer(0)]],
    const device float*   act_scale   [[buffer(1)]],
    const device uint8_t* hsq_codes   [[buffer(2)]],
    const device uint8_t* hsq_scales  [[buffer(3)]],
    device float*         out_y       [[buffer(4)]],
    constant SioqV09GemmArgs& a       [[buffer(5)]],
    uint3 tgid                        [[threadgroup_position_in_grid]],
    uint  lane                        [[thread_index_in_simdgroup]]) {
  const uint n = tgid.x;
  if (n >= a.N) return;
  const device half*    super_f16 = (const device half*)hsq_scales;
  const device uint8_t* sub_u2    = hsq_scales + size_t(a.N) * 2u;
  const device uint8_t* wc_row    = hsq_codes  + size_t(n) * (a.K >> 1u);
  const device uint8_t* ws_row    = sub_u2     + size_t(n) * (a.K >> 5u);

  const uint n_b32 = a.K >> 5u;
  int32_t acc = 0;
  for (uint b32 = lane; b32 < n_b32; b32 += 32u) {
    const uint8_t sp = ws_row[b32];
    const device uint8_t* cp = wc_row + size_t(b32) * 16u;
    const device int8_t*  ap = act_i8 + size_t(b32) * 32u;
    HINT_UNROLL
    for (uint g = 0u; g < 4u; ++g) {
      const int mg2 = 2 * (4 - int((sp >> (g * 2u)) & 3u));
      const uint8_t b0 = cp[g * 4u + 0u];
      const uint8_t b1 = cp[g * 4u + 1u];
      const uint8_t b2 = cp[g * 4u + 2u];
      const uint8_t b3 = cp[g * 4u + 3u];
      const device int8_t* ag = ap + g * 8u;
      int32_t gdot =
          int32_t(ag[0]) * (2 * int(b0 & 0x0Fu) - 15) +
          int32_t(ag[1]) * (2 * int(b0 >> 4u)   - 15) +
          int32_t(ag[2]) * (2 * int(b1 & 0x0Fu) - 15) +
          int32_t(ag[3]) * (2 * int(b1 >> 4u)   - 15) +
          int32_t(ag[4]) * (2 * int(b2 & 0x0Fu) - 15) +
          int32_t(ag[5]) * (2 * int(b2 >> 4u)   - 15) +
          int32_t(ag[6]) * (2 * int(b3 & 0x0Fu) - 15) +
          int32_t(ag[7]) * (2 * int(b3 >> 4u)   - 15);
      acc += gdot * mg2;
    }
  }
  const int32_t sum = simd_sum(acc);
  if (lane == 0u) {
    out_y[n] = (float(sum) * act_scale[0]) * float(super_f16[n]);
  }
}

// 3. HSQ4-Gauss-G16-U4 Direct-NAX Prefill (Quality 4-bit: 2-reg branchless, 0 tg_lut, 4.25 bpw, 0-ULP)
// Grid: (ceil(N/64), ceil(M/64), 1), TG: (128, 1, 1)
[[kernel]] void k_sioq_hsq4_g16_prefill(
    const device int8_t*  act_i8      [[buffer(0)]],
    const device float*   act_scale   [[buffer(1)]],
    const device uint8_t* hsq_codes   [[buffer(2)]],
    const device uint8_t* hsq_scales  [[buffer(3)]],
    device float*         out_C       [[buffer(4)]],
    constant SioqV09GemmArgs& a       [[buffer(5)]],
    uint3 tgid                        [[threadgroup_position_in_grid]],
    uint  sg                          [[simdgroup_index_in_threadgroup]],
    uint  lane                        [[thread_index_in_simdgroup]]) {
  const uint col0 = tgid.x * 64u;
  const uint row0 = tgid.y * 64u;
  if (row0 >= a.M || col0 >= a.N) return;
  const uint live_rows = metal::min(64u, a.M - row0);
  const uint live_cols = metal::min(64u, a.N - col0);

  threadgroup int8_t tg_w[2][64 * 128];

  const uint t = sg * 32u + lane;
  const uint r_loc = t >> 1u;
  const uint half_k = t & 1u;
  const uint tm = 32u * (sg >> 1u);
  const uint tn = 32u * (sg & 1u);
  const uint nb = a.K >> 7u;

  constexpr auto shape_acc = matmul2d_descriptor(32, 32, 128, false, true, false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape_acc, execution_simdgroup> op_acc;

  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> a_dev(
      (device int8_t*)act_i8, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten0(tg_w[0], dextents<int32_t, 2>(128, 64));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten1(tg_w[1], dextents<int32_t, 2>(128, 64));

  auto a_init = a_dev.template slice<128, 32>(0, int32_t(row0 + tm));
  auto b_init = b_ten0.template slice<128, 32>(0, int32_t(tn));
  auto acc = op_acc.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a_init)>,
      metal::remove_addrspace_t<decltype(b_init)>, int32_t>();
  const uint cap = acc.get_capacity();
  HINT_UNROLL
  for (uint e = 0u; e < cap; ++e) acc[e] = 0;

  const device half*    super_f16 = (const device half*)hsq_scales;
  const device uint8_t* sub_u4    = hsq_scales + size_t(a.N) * 2u;
  const uint wr_src = col0 + (r_loc < live_cols ? r_loc : 0u);
  const device uint8_t* wc_base = hsq_codes + size_t(wr_src) * (a.K >> 1u) + half_k * 32u;
  const device uint8_t* ws_base = sub_u4    + size_t(wr_src) * (a.K >> 5u) + half_k * 2u;

  for (uint b = 0u; b < nb; ++b) {
    const uint ping = b & 1u;
    threadgroup char4* tgw4 = (threadgroup char4*)(tg_w[ping] + r_loc * 128u + half_k * 64u);
    const device uint32_t* cp32 = (const device uint32_t*)(wc_base + size_t(b) * 64u);
    const device uint8_t* sp = ws_base + size_t(b) * 4u;
    const uint8_t sp0 = sp[0];
    const uint8_t sp1 = sp[1];
    const uint32_t m_off[4] = {
      uint32_t(sp0 & 0x0Fu) << 4u, uint32_t(sp0 >> 4u) << 4u,
      uint32_t(sp1 & 0x0Fu) << 4u, uint32_t(sp1 >> 4u) << 4u
    };
    HINT_UNROLL
    for (int g = 0; g < 4; ++g) {
      const constant int8_t* rl = SIOQ_V096_HSQ4_G16_TAB + m_off[g];
      const uint32_t w0 = cp32[g * 2 + 0];
      const uint32_t w1 = cp32[g * 2 + 1];
      tgw4[g * 4 + 0] = char4(
          rl[(w0 >>  0u) & 0x0Fu], rl[(w0 >>  4u) & 0x0Fu],
          rl[(w0 >>  8u) & 0x0Fu], rl[(w0 >> 12u) & 0x0Fu]);
      tgw4[g * 4 + 1] = char4(
          rl[(w0 >> 16u) & 0x0Fu], rl[(w0 >> 20u) & 0x0Fu],
          rl[(w0 >> 24u) & 0x0Fu], rl[(w0 >> 28u) & 0x0Fu]);
      tgw4[g * 4 + 2] = char4(
          rl[(w1 >>  0u) & 0x0Fu], rl[(w1 >>  4u) & 0x0Fu],
          rl[(w1 >>  8u) & 0x0Fu], rl[(w1 >> 12u) & 0x0Fu]);
      tgw4[g * 4 + 3] = char4(
          rl[(w1 >> 16u) & 0x0Fu], rl[(w1 >> 20u) & 0x0Fu],
          rl[(w1 >> 24u) & 0x0Fu], rl[(w1 >> 28u) & 0x0Fu]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto a_sl = a_dev.template slice<128, 32>(int32_t(b * 128u), int32_t(row0 + tm));
    if (ping == 0u) {
      auto b_sl = b_ten0.template slice<128, 32>(0, int32_t(tn));
      op_acc.run(a_sl, b_sl, acc);
    } else {
      auto b_sl = b_ten1.template slice<128, 32>(0, int32_t(tn));
      op_acc.run(a_sl, b_sl, acc);
    }
  }

  HINT_UNROLL
  for (uint e = 0u; e < cap; ++e) {
    const auto idx = acc.get_multidimensional_index(e);
    const uint cc = tn + uint(idx[0]);
    const uint rr = tm + uint(idx[1]);
    if (cc < live_cols && rr < live_rows) {
      out_C[size_t(row0 + rr) * a.N + (col0 + cc)] =
          (float(acc[e]) * act_scale[row0 + rr]) * float(super_f16[col0 + cc]);
    }
  }
}

// 4. SiOQ-CPT-I8 (SIOQ_CB_CPT_I8 = 1) Direct-NAX Prefill (2.00 bpw, 64B tg_lut[64], 0-ULP)
// Grid: (ceil(N/64), ceil(M/64), 1), TG: (128, 1, 1)
[[kernel]] void k_sioq_cpt_i8_prefill_2b(
    const device int8_t*   act_i8       [[buffer(0)]],
    const device float*    act_scale    [[buffer(1)]],
    const device uint32_t* w_words      [[buffer(2)]],
    const device half*     hi_super_f16 [[buffer(3)]],
    device float*          out_C        [[buffer(4)]],
    constant SioqV09GemmArgs& a         [[buffer(5)]],
    uint3 tgid                          [[threadgroup_position_in_grid]],
    uint  sg                            [[simdgroup_index_in_threadgroup]],
    uint  lane                          [[thread_index_in_simdgroup]]) {
  const uint col0 = tgid.x * 64u;
  const uint row0 = tgid.y * 64u;
  if (row0 >= a.M || col0 >= a.N) return;
  const uint live_rows = metal::min(64u, a.M - row0);
  const uint live_cols = metal::min(64u, a.N - col0);

  threadgroup int8_t tg_w[2][64 * 128];
  threadgroup int8_t tg_lut[64];

  const uint t = sg * 32u + lane;
  if (t < 64u) tg_lut[t] = SIOQ_V093_CPT_LUT_I8[t];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint r_loc = t >> 1u;
  const uint half_k = t & 1u;
  const uint tm = 32u * (sg >> 1u);
  const uint tn = 32u * (sg & 1u);
  const uint nb = a.K >> 7u;

  constexpr auto shape_acc = matmul2d_descriptor(32, 32, 128, false, true, false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape_acc, execution_simdgroup> op_acc;

  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> a_dev(
      (device int8_t*)act_i8, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten0(tg_w[0], dextents<int32_t, 2>(128, 64));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten1(tg_w[1], dextents<int32_t, 2>(128, 64));

  auto a_init = a_dev.template slice<128, 32>(0, int32_t(row0 + tm));
  auto b_init = b_ten0.template slice<128, 32>(0, int32_t(tn));
  auto acc = op_acc.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a_init)>,
      metal::remove_addrspace_t<decltype(b_init)>, int32_t>();
  const uint cap = acc.get_capacity();
  HINT_UNROLL
  for (uint e = 0u; e < cap; ++e) acc[e] = 0;

  const uint wr_src = col0 + (r_loc < live_cols ? r_loc : 0u);
  const device uint32_t* ww_row = w_words + size_t(wr_src) * nb * 8u;

  for (uint b = 0u; b < nb; ++b) {
    const uint ping = b & 1u;
    threadgroup char4* tgw4 = (threadgroup char4*)(tg_w[ping] + r_loc * 128u + half_k * 64u);
    const device uint32_t* wd = ww_row + size_t(b) * 8u;

    uint32_t wl[5];
    if (half_k == 0u) {
      wl[0] = wd[4]; wl[1] = wd[5]; wl[2] = wd[6]; wl[3] = wd[7]; wl[4] = wd[0];
    } else {
      wl[0] = wd[0]; wl[1] = wd[1]; wl[2] = wd[2]; wl[3] = wd[3]; wl[4] = wd[4];
    }

    HINT_UNROLL
    for (uint wi = 0u; wi < 4u; ++wi) {
      const uint64_t pair64 = (uint64_t(wl[4u - wi]) << 32u) | uint64_t(wl[3u - wi]);
      HINT_UNROLL
      for (uint grp = 0u; grp < 4u; ++grp) {
        const uint bo0 = 30u - grp * 8u;
        const uint16_t s0 = uint16_t((pair64 >> (bo0 - 0u)) & 0xFFFFu);
        const uint16_t s1 = uint16_t((pair64 >> (bo0 - 2u)) & 0xFFFFu);
        const uint16_t s2 = uint16_t((pair64 >> (bo0 - 4u)) & 0xFFFFu);
        const uint16_t s3 = uint16_t((pair64 >> (bo0 - 6u)) & 0xFFFFu);
        tgw4[wi * 4u + grp] = char4(
            tg_lut[sioq_v093_cpt_idx(s0)], tg_lut[sioq_v093_cpt_idx(s1)],
            tg_lut[sioq_v093_cpt_idx(s2)], tg_lut[sioq_v093_cpt_idx(s3)]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto a_sl = a_dev.template slice<128, 32>(int32_t(b * 128u), int32_t(row0 + tm));
    if (ping == 0u) {
      auto b_sl = b_ten0.template slice<128, 32>(0, int32_t(tn));
      op_acc.run(a_sl, b_sl, acc);
    } else {
      auto b_sl = b_ten1.template slice<128, 32>(0, int32_t(tn));
      op_acc.run(a_sl, b_sl, acc);
    }
  }

  HINT_UNROLL
  for (uint e = 0u; e < cap; ++e) {
    const auto idx = acc.get_multidimensional_index(e);
    const uint cc = tn + uint(idx[0]);
    const uint rr = tm + uint(idx[1]);
    if (cc < live_cols && rr < live_rows) {
      out_C[size_t(row0 + rr) * a.N + (col0 + cc)] =
          (float(acc[e]) * act_scale[row0 + rr]) * float(hi_super_f16[col0 + cc]);
    }
  }
}

// 5. SiOQ-CPT-I8 Decode Matvec (M=1, 2.00 bpw, 0-ULP)
// Grid: (N, 1, 1), TG: (32, 1, 1)
[[kernel]] void k_sioq_cpt_i8_decode_2b(
    const device int8_t*   act_i8       [[buffer(0)]],
    const device float*    act_scale    [[buffer(1)]],
    const device uint32_t* w_words      [[buffer(2)]],
    const device half*     hi_super_f16 [[buffer(3)]],
    device float*          out_y        [[buffer(4)]],
    constant SioqV09GemmArgs& a         [[buffer(5)]],
    uint3 tgid                          [[threadgroup_position_in_grid]],
    uint  lane                          [[thread_index_in_simdgroup]]) {
  const uint n = tgid.x;
  if (n >= a.N) return;
  threadgroup int8_t tg_lut[64];
  tg_lut[lane]       = SIOQ_V093_CPT_LUT_I8[lane];
  tg_lut[lane + 32u] = SIOQ_V093_CPT_LUT_I8[lane + 32u];
  simdgroup_barrier(mem_flags::mem_threadgroup);

  const uint nb = a.K >> 7u;
  const device uint32_t* ww_row = w_words + size_t(n) * nb * 8u;
  int32_t acc = 0;
  for (uint b = 0u; b < nb; ++b) {
    const device uint32_t* wd = ww_row + size_t(b) * 8u;
    const device int8_t* ab = act_i8 + size_t(b) * 128u;
    HINT_UNROLL
    for (uint s = 0u; s < 4u; ++s) {
      const uint ts = lane * 4u + s;
      const uint bit_pos = 256u - ((ts + 1u) * 2u);
      const uint widx = bit_pos >> 5u;
      const uint boff = bit_pos & 31u;
      uint val = wd[widx] >> boff;
      if (boff + 16u > 32u) {
        val |= wd[(widx + 1u) & 7u] << (32u - boff);
      }
      acc += int32_t(ab[ts]) * int32_t(tg_lut[sioq_v093_cpt_idx(uint16_t(val & 0xFFFFu))]);
    }
  }
  const int32_t sum = simd_sum(acc);
  if (lane == 0u) {
    out_y[n] = (float(sum) * act_scale[0]) * float(hi_super_f16[n]);
  }
}

// 6. SiOQ-CPT-I8 + Fused RM(1,3) +0.50 bpw Refinement Plane Direct-NAX Prefill (2.50 bpw, 0-ULP)
//    buffer(6): rm13_nibbles [N, K/16] (4 bits per 8 weights), buffer(7): rm13_delta_i8 [N]
// Grid: (ceil(N/64), ceil(M/64), 1), TG: (128, 1, 1)
[[kernel]] void k_sioq_cpt_i8_rm13_prefill_2p5b(
    const device int8_t*   act_i8        [[buffer(0)]],
    const device float*    act_scale     [[buffer(1)]],
    const device uint32_t* w_words       [[buffer(2)]],
    const device half*     hi_super_f16  [[buffer(3)]],
    device float*          out_C         [[buffer(4)]],
    constant SioqV09GemmArgs& a          [[buffer(5)]],
    const device uint8_t*  rm13_nibbles  [[buffer(6)]],
    const device int8_t*   rm13_delta_i8 [[buffer(7)]],
    uint3 tgid                           [[threadgroup_position_in_grid]],
    uint  sg                             [[simdgroup_index_in_threadgroup]],
    uint  lane                           [[thread_index_in_simdgroup]]) {
  const uint col0 = tgid.x * 64u;
  const uint row0 = tgid.y * 64u;
  if (row0 >= a.M || col0 >= a.N) return;
  const uint live_rows = metal::min(64u, a.M - row0);
  const uint live_cols = metal::min(64u, a.N - col0);

  threadgroup int8_t tg_w[2][64 * 128];
  threadgroup int8_t tg_lut[64];

  const uint t = sg * 32u + lane;
  if (t < 64u) tg_lut[t] = SIOQ_V093_CPT_LUT_I8[t];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint r_loc = t >> 1u;
  const uint half_k = t & 1u;
  const uint tm = 32u * (sg >> 1u);
  const uint tn = 32u * (sg & 1u);
  const uint nb = a.K >> 7u;

  constexpr auto shape_acc = matmul2d_descriptor(32, 32, 128, false, true, false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape_acc, execution_simdgroup> op_acc;

  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> a_dev(
      (device int8_t*)act_i8, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten0(tg_w[0], dextents<int32_t, 2>(128, 64));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten1(tg_w[1], dextents<int32_t, 2>(128, 64));

  auto a_init = a_dev.template slice<128, 32>(0, int32_t(row0 + tm));
  auto b_init = b_ten0.template slice<128, 32>(0, int32_t(tn));
  auto acc = op_acc.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a_init)>,
      metal::remove_addrspace_t<decltype(b_init)>, int32_t>();
  const uint cap = acc.get_capacity();
  HINT_UNROLL
  for (uint e = 0u; e < cap; ++e) acc[e] = 0;

  const uint wr_src = col0 + (r_loc < live_cols ? r_loc : 0u);
  const device uint32_t* ww_row = w_words + size_t(wr_src) * nb * 8u;
  const device uint8_t*  rm_row = rm13_nibbles + size_t(wr_src) * (a.K >> 4u) + half_k * 4u;
  const int delta = int(rm13_delta_i8[wr_src]);

  for (uint b = 0u; b < nb; ++b) {
    const uint ping = b & 1u;
    threadgroup char4* tgw4 = (threadgroup char4*)(tg_w[ping] + r_loc * 128u + half_k * 64u);
    const device uint32_t* wd = ww_row + size_t(b) * 8u;
    const device uint8_t*  rm = rm_row + size_t(b) * 8u;

    uint32_t wl[5];
    if (half_k == 0u) {
      wl[0] = wd[4]; wl[1] = wd[5]; wl[2] = wd[6]; wl[3] = wd[7]; wl[4] = wd[0];
    } else {
      wl[0] = wd[0]; wl[1] = wd[1]; wl[2] = wd[2]; wl[3] = wd[3]; wl[4] = wd[4];
    }

    // 4 words -> 8 groups of 8 weights, each paired with one 4-bit RM(1,3) code
    HINT_UNROLL
    for (uint wi = 0u; wi < 4u; ++wi) {
      const uint64_t pair64 = (uint64_t(wl[4u - wi]) << 32u) | uint64_t(wl[3u - wi]);
      const uint8_t rmp = rm[wi];
      const uint8_t codes[2] = { uint8_t(rmp & 0x0Fu), uint8_t(rmp >> 4u) };
      HINT_UNROLL
      for (uint blk = 0u; blk < 2u; ++blk) {
        const uint k3 = uint(codes[blk] & 7u);
        const int sgn = (codes[blk] & 8u) ? -delta : delta;
        HINT_UNROLL
        for (uint half8 = 0u; half8 < 2u; ++half8) {
          const uint grp = blk * 2u + half8;
          const uint bo0 = 30u - grp * 8u;
          int8_t v[4];
          HINT_UNROLL
          for (uint i = 0u; i < 4u; ++i) {
            const uint16_t st = uint16_t((pair64 >> (bo0 - i * 2u)) & 0xFFFFu);
            const uint j = half8 * 4u + i;
            const int par = popcount(j & k3) & 1;
            const int adj = par ? -sgn : sgn;
            const int sum = clamp(int(tg_lut[sioq_v093_cpt_idx(st)]) + adj, -127, 127);
            v[i] = int8_t(sum);
          }
          tgw4[wi * 4u + grp] = char4(v[0], v[1], v[2], v[3]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto a_sl = a_dev.template slice<128, 32>(int32_t(b * 128u), int32_t(row0 + tm));
    if (ping == 0u) {
      auto b_sl = b_ten0.template slice<128, 32>(0, int32_t(tn));
      op_acc.run(a_sl, b_sl, acc);
    } else {
      auto b_sl = b_ten1.template slice<128, 32>(0, int32_t(tn));
      op_acc.run(a_sl, b_sl, acc);
    }
  }

  HINT_UNROLL
  for (uint e = 0u; e < cap; ++e) {
    const auto idx = acc.get_multidimensional_index(e);
    const uint cc = tn + uint(idx[0]);
    const uint rr = tm + uint(idx[1]);
    if (cc < live_cols && rr < live_rows) {
      out_C[size_t(row0 + rr) * a.N + (col0 + cc)] =
          (float(acc[e]) * act_scale[row0 + rr]) * float(hi_super_f16[col0 + cc]);
    }
  }
}

// 7. SiOQ-PRQ-I8 (SIOQ_TIER_PRQ_I8 = 7) Direct-NAX Prefill (Speed 2.00 bpw, stateless, 0-ULP)
// Grid: (ceil(N/64), ceil(M/64), 1), TG: (128, 1, 1)
[[kernel]] void k_sioq_prq_i8_prefill_2b(
    const device int8_t*   act_i8       [[buffer(0)]],
    const device float*    act_scale    [[buffer(1)]],
    const device uint16_t* prq_seeds    [[buffer(2)]],
    const device half*     row_scales   [[buffer(3)]],
    device float*          out_C        [[buffer(4)]],
    constant SioqV09GemmArgs& a         [[buffer(5)]],
    uint3 tgid                          [[threadgroup_position_in_grid]],
    uint  sg                            [[simdgroup_index_in_threadgroup]],
    uint  lane                          [[thread_index_in_simdgroup]]) {
  const uint col0 = tgid.x * 64u;
  const uint row0 = tgid.y * 64u;
  if (row0 >= a.M || col0 >= a.N) return;
  const uint live_rows = metal::min(64u, a.M - row0);
  const uint live_cols = metal::min(64u, a.N - col0);

  threadgroup int8_t tg_w[2][64 * 128];
  threadgroup int8_t tg_lut[64];

  const uint t = sg * 32u + lane;
  if (t < 64u) tg_lut[t] = SIOQ_V093_CPT_LUT_I8[t];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint r_loc = t >> 1u;
  const uint half_k = t & 1u;
  const uint tm = 32u * (sg >> 1u);
  const uint tn = 32u * (sg & 1u);
  const uint nb = a.K >> 7u;

  constexpr auto shape_acc = matmul2d_descriptor(32, 32, 128, false, true, false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape_acc, execution_simdgroup> op_acc;

  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> a_dev(
      (device int8_t*)act_i8, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten0(tg_w[0], dextents<int32_t, 2>(128, 64));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten1(tg_w[1], dextents<int32_t, 2>(128, 64));

  auto a_init = a_dev.template slice<128, 32>(0, int32_t(row0 + tm));
  auto b_init = b_ten0.template slice<128, 32>(0, int32_t(tn));
  auto acc = op_acc.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a_init)>,
      metal::remove_addrspace_t<decltype(b_init)>, int32_t>();
  const uint cap = acc.get_capacity();
  HINT_UNROLL
  for (uint e = 0u; e < cap; ++e) acc[e] = 0;

  const uint wr_src = col0 + (r_loc < live_cols ? r_loc : 0u);
  const device uint16_t* s_row = prq_seeds + size_t(wr_src) * (a.K >> 3u) + half_k * 8u;

  for (uint b = 0u; b < nb; ++b) {
    const uint ping = b & 1u;
    threadgroup char4* tgw4 = (threadgroup char4*)(tg_w[ping] + r_loc * 128u + half_k * 64u);
    const device uint16_t* sb = s_row + size_t(b) * 16u;
    HINT_UNROLL
    for (uint g = 0u; g < 8u; ++g) {
      char4 lo4, hi4;
      sioq_v093_prq_decode8_tg(sb[g], tg_lut, lo4, hi4);
      tgw4[g * 2u + 0u] = lo4;
      tgw4[g * 2u + 1u] = hi4;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto a_sl = a_dev.template slice<128, 32>(int32_t(b * 128u), int32_t(row0 + tm));
    if (ping == 0u) {
      auto b_sl = b_ten0.template slice<128, 32>(0, int32_t(tn));
      op_acc.run(a_sl, b_sl, acc);
    } else {
      auto b_sl = b_ten1.template slice<128, 32>(0, int32_t(tn));
      op_acc.run(a_sl, b_sl, acc);
    }
  }

  HINT_UNROLL
  for (uint e = 0u; e < cap; ++e) {
    const auto idx = acc.get_multidimensional_index(e);
    const uint cc = tn + uint(idx[0]);
    const uint rr = tm + uint(idx[1]);
    if (cc < live_cols && rr < live_rows) {
      out_C[size_t(row0 + rr) * a.N + (col0 + cc)] =
          (float(acc[e]) * act_scale[row0 + rr]) * float(row_scales[col0 + cc]);
    }
  }
}

// 8. SiOQ-PRQ-I8 Decode Matvec (M=1, Speed 2.00 bpw, 0-ULP)
// Grid: (N, 1, 1), TG: (32, 1, 1)
[[kernel]] void k_sioq_prq_i8_decode_2b(
    const device int8_t*   act_i8     [[buffer(0)]],
    const device float*    act_scale  [[buffer(1)]],
    const device uint16_t* prq_seeds  [[buffer(2)]],
    const device half*     row_scales [[buffer(3)]],
    device float*          out_y      [[buffer(4)]],
    constant SioqV09GemmArgs& a       [[buffer(5)]],
    uint3 tgid                        [[threadgroup_position_in_grid]],
    uint  lane                        [[thread_index_in_simdgroup]]) {
  const uint n = tgid.x;
  if (n >= a.N) return;
  threadgroup int8_t tg_lut[64];
  tg_lut[lane]       = SIOQ_V093_CPT_LUT_I8[lane];
  tg_lut[lane + 32u] = SIOQ_V093_CPT_LUT_I8[lane + 32u];
  simdgroup_barrier(mem_flags::mem_threadgroup);

  const uint n_blk = a.K >> 3u;
  const device uint16_t* s_row = prq_seeds + size_t(n) * n_blk;
  int32_t acc = 0;
  for (uint b = lane; b < n_blk; b += 32u) {
    char4 lo4, hi4;
    sioq_v093_prq_decode8_tg(s_row[b], tg_lut, lo4, hi4);
    const device int8_t* ap = act_i8 + size_t(b) * 8u;
    acc += int32_t(ap[0]) * int32_t(lo4.x) + int32_t(ap[1]) * int32_t(lo4.y)
         + int32_t(ap[2]) * int32_t(lo4.z) + int32_t(ap[3]) * int32_t(lo4.w)
         + int32_t(ap[4]) * int32_t(hi4.x) + int32_t(ap[5]) * int32_t(hi4.y)
         + int32_t(ap[6]) * int32_t(hi4.z) + int32_t(ap[7]) * int32_t(hi4.w);
  }
  const int32_t sum = simd_sum(acc);
  if (lane == 0u) {
    out_y[n] = (float(sum) * act_scale[0]) * float(row_scales[n]);
  }
}

// =========================================================================
// SiOQ v0.9.5: Block-128 A8 Activations (SIOQ_ACT_I8_BLK128 = 3) &
//              Per-K=128 Trellis Scaling (SIOQ_SCALE_TRELLIS_ROW_U4_G128 = 17)
//   - Single-pass Wide/H128 FWHT + per-128-element symmetric INT8 quantization
//   - Ascending-kb fp32 block accumulation (Class A 0-ULP, TP-invariant!)
// =========================================================================

// 9. Single-Pass Wide-FWHT / H128 + Block-128 Symmetric INT8 Activation Quantizer
//    v0.9.6: 5-shuffle simd_shuffle_xor FWHT-128 fast path (0 TG mem/barriers for rw==128; -7 barriers for HWIDE!)
//    Grid: (1, rows, 1), TG: (256, 1, 1); rot_width in {128, 256, 512, 1024, 2048, 4096}, rw | cols
//    Outputs: act_i8[rows, cols] + act_scale[rows, cols/128]
[[kernel]] void k_sioq_act_rot_hwide_i8_blk128(
    const device float*  X          [[buffer(0)]],
    const device float*  rot_signs  [[buffer(1)]],
    device int8_t*       act_i8     [[buffer(2)]],
    device float*        act_scale  [[buffer(3)]],
    constant SioqV09RotArgs& a      [[buffer(4)]],
    uint3 tgid                      [[threadgroup_position_in_grid]],
    uint  tid                       [[thread_index_in_threadgroup]],
    uint  sg                        [[simdgroup_index_in_threadgroup]],
    uint  lane                      [[thread_index_in_simdgroup]]) {
  const uint row = tgid.y;
  if (row >= a.rows) return;
  const uint cols = a.cols;
  const uint rw = a.rot_width;
  const uint nb = cols >> 7u;
  const uint sub_per_rw = rw >> 7u;
  const float inv_sqrt = metal::rsqrt(float(rw));

  const device float* xp = X + size_t(row) * cols;
  device int8_t* dst = act_i8 + size_t(row) * cols;
  device float* sc_dst = act_scale + size_t(row) * nb;

  // Fast path: rot_width == 128 -> 100% in registers, 0 TG mem, 0 barriers!
  if (rw == 128u) {
    for (uint blk = sg; blk < nb; blk += 8u) {
      const uint off = (blk << 7u) + (lane << 2u);
      const float4 xv = *(const device float4*)(xp + off);
      const float4 sv = *(const device float4*)(rot_signs + off);
      float v[4] = { xv.x * sv.x, xv.y * sv.y, xv.z * sv.z, xv.w * sv.w };
      sioq_v096_fwht128_unnorm_simd(v, lane);
      v[0] *= inv_sqrt; v[1] *= inv_sqrt; v[2] *= inv_sqrt; v[3] *= inv_sqrt;
      const float lmax = metal::max(metal::max(metal::fabs(v[0]), metal::fabs(v[1])),
                                    metal::max(metal::fabs(v[2]), metal::fabs(v[3])));
      const float amax = simd_max(lmax);
      const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
      const float inv_sc = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
      if (lane == 0u) sc_dst[blk] = sc;
      char4 q = (amax > 1e-12f)
          ? char4(int8_t(metal::clamp(metal::rint(v[0] * inv_sc), -127.0f, 127.0f)),
                  int8_t(metal::clamp(metal::rint(v[1] * inv_sc), -127.0f, 127.0f)),
                  int8_t(metal::clamp(metal::rint(v[2] * inv_sc), -127.0f, 127.0f)),
                  int8_t(metal::clamp(metal::rint(v[3] * inv_sc), -127.0f, 127.0f)))
          : char4(0, 0, 0, 0);
      *(device char4*)(dst + off) = q;
    }
    return;
  }

  threadgroup float tg_buf[4096];

  for (uint base = 0u; base < cols; base += rw) {
    for (uint s128 = sg; s128 < sub_per_rw; s128 += 8u) {
      const uint off = (s128 << 7u) + (lane << 2u);
      const float4 xv = *(const device float4*)(xp + base + off);
      const float4 sv = *(const device float4*)(rot_signs + base + off);
      float v[4] = { xv.x * sv.x, xv.y * sv.y, xv.z * sv.z, xv.w * sv.w };
      sioq_v096_fwht128_unnorm_simd(v, lane);
      *(threadgroup float4*)(tg_buf + off) = float4(v[0], v[1], v[2], v[3]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint h = 128u; h < rw; h <<= 1u) {
      const uint half_n = rw >> 1u;
      for (uint idx = tid; idx < half_n; idx += 256u) {
        const uint blk = idx / h;
        const uint j = idx - blk * h;
        const uint i0 = blk * (h << 1u) + j;
        const float u = tg_buf[i0];
        const float v = tg_buf[i0 + h];
        tg_buf[i0] = u + v;
        tg_buf[i0 + h] = u - v;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    /* Per-128 block amax + quantize in parallel using 1 simdgroup per 128-block! */
    for (uint sb = sg; sb < sub_per_rw; sb += 8u) {
      const uint off = (sb << 7u) + (lane << 2u);
      float4 fv = *(threadgroup float4*)(tg_buf + off) * inv_sqrt;
      const float lmax = metal::max(metal::max(metal::fabs(fv.x), metal::fabs(fv.y)),
                                    metal::max(metal::fabs(fv.z), metal::fabs(fv.w)));
      const float amax = simd_max(lmax);
      const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
      const float inv_sc = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
      if (lane == 0u) sc_dst[(base >> 7u) + sb] = sc;
      char4 q = (amax > 1e-12f)
          ? char4(int8_t(metal::clamp(metal::rint(fv.x * inv_sc), -127.0f, 127.0f)),
                  int8_t(metal::clamp(metal::rint(fv.y * inv_sc), -127.0f, 127.0f)),
                  int8_t(metal::clamp(metal::rint(fv.z * inv_sc), -127.0f, 127.0f)),
                  int8_t(metal::clamp(metal::rint(fv.w * inv_sc), -127.0f, 127.0f)))
          : char4(0, 0, 0, 0);
      *(device char4*)(dst + base + off) = q;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// 10. HI8 Direct-NAX Prefill with SIOQ_ACT_I8_BLK128 (ascending-kb fp32 drain, 0-ULP)
//     a.pad == 0: w_scales is per-row half[N] (SIOQ_SCALE_HI_ROW_F16)
//     a.pad == 1: w_scales is per-K=128 half[N, K/128] (SIOQ_SCALE_HI_G128_F16)
//     Grid: (ceil(N/64), ceil(M/64), 1), TG: (128, 1, 1)
[[kernel]] void k_sioq_hi8_prefill_blk128(
    const device int8_t* act_i8       [[buffer(0)]],
    const device float*  act_scale_b  [[buffer(1)]],
    const device int8_t* w_i8         [[buffer(2)]],
    const device half*   w_scales     [[buffer(3)]],
    device float*        out_C        [[buffer(4)]],
    constant SioqV09GemmArgs& a       [[buffer(5)]],
    uint3 tgid                        [[threadgroup_position_in_grid]],
    uint  sg                          [[simdgroup_index_in_threadgroup]],
    uint  lane                        [[thread_index_in_simdgroup]]) {
  (void)lane;
  const uint col0 = tgid.x * 64u;
  const uint row0 = tgid.y * 64u;
  if (row0 >= a.M || col0 >= a.N) return;
  const uint live_rows = metal::min(64u, a.M - row0);
  const uint live_cols = metal::min(64u, a.N - col0);
  const uint tm = 32u * (sg >> 1u);
  const uint tn = 32u * (sg & 1u);
  const uint t  = sg * 32u + lane;
  const uint nb = a.K >> 7u;
  const bool w_per_blk = (a.rate_q4 != 0u);
  threadgroup float tg_as[64];
  threadgroup float tg_ws[64];

  constexpr auto shape_mul = matmul2d_descriptor(32, 32, 128, false, true, false,
                                                 matmul2d_descriptor::mode::multiply);
  matmul2d<shape_mul, execution_simdgroup> op_mul;

  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> a_dev(
      (device int8_t*)act_i8, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> b_dev(
      (device int8_t*)w_i8, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N)));

  auto a0 = a_dev.template slice<128, 32>(0, int32_t(row0 + tm));
  auto b0 = b_dev.template slice<128, 32>(0, int32_t(col0 + tn));
  auto blk_acc = op_mul.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a0)>,
      metal::remove_addrspace_t<decltype(b0)>, int32_t>();
  const uint cap = blk_acc.get_capacity();
  float f_acc[32];
  HINT_UNROLL
  for (uint e = 0u; e < cap; ++e) f_acc[e] = 0.0f;

  for (uint kb = 0u; kb < nb; ++kb) {
    if (t < 64u) {
      tg_as[t] = (t < live_rows) ? act_scale_b[size_t(row0 + t) * nb + kb] : 0.0f;
    } else if (w_per_blk) {
      const uint nc = t - 64u;
      tg_ws[nc] = (nc < live_cols) ? float(w_scales[size_t(col0 + nc) * nb + kb]) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto a_sl = a_dev.template slice<128, 32>(int32_t(kb * 128u), int32_t(row0 + tm));
    auto b_sl = b_dev.template slice<128, 32>(int32_t(kb * 128u), int32_t(col0 + tn));
    op_mul.run(a_sl, b_sl, blk_acc);

    HINT_UNROLL
    for (uint e = 0u; e < cap; ++e) {
      const auto idx = blk_acc.get_multidimensional_index(e);
      const uint cc = tn + uint(idx[0]);
      const uint rr = tm + uint(idx[1]);
      if (cc < live_cols && rr < live_rows) {
        if (w_per_blk) {
          f_acc[e] += (float(blk_acc[e]) * tg_as[rr]) * tg_ws[cc];
        } else {
          f_acc[e] += float(blk_acc[e]) * tg_as[rr];
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  HINT_UNROLL
  for (uint e = 0u; e < cap; ++e) {
    const auto idx = blk_acc.get_multidimensional_index(e);
    const uint cc = tn + uint(idx[0]);
    const uint rr = tm + uint(idx[1]);
    if (cc < live_cols && rr < live_rows) {
      out_C[size_t(row0 + rr) * a.N + (col0 + cc)] =
          w_per_blk ? f_acc[e] : (f_acc[e] * float(w_scales[col0 + cc]));
    }
  }
}

// 11. HSQ4-Unif-G8 Direct-NAX Prefill with SIOQ_ACT_I8_BLK128 (ascending-kb fp32 drain, 0-ULP)
//     Grid: (ceil(N/64), ceil(M/64), 1), TG: (128, 1, 1)
[[kernel]] void k_sioq_hsq4_unif_g8_prefill_blk128(
    const device int8_t*  act_i8       [[buffer(0)]],
    const device float*   act_scale_b  [[buffer(1)]],
    const device uint8_t* w_codes      [[buffer(2)]],
    const device uint8_t* hsq4_scales  [[buffer(3)]],
    device float*         out_C        [[buffer(4)]],
    constant SioqV09GemmArgs& a        [[buffer(5)]],
    uint3 tgid                         [[threadgroup_position_in_grid]],
    uint  sg                           [[simdgroup_index_in_threadgroup]],
    uint  lane                         [[thread_index_in_simdgroup]]) {
  const uint col0 = tgid.x * 64u;
  const uint row0 = tgid.y * 64u;
  if (row0 >= a.M || col0 >= a.N) return;
  const uint live_rows = metal::min(64u, a.M - row0);
  const uint live_cols = metal::min(64u, a.N - col0);

  threadgroup int8_t tg_w[2][64 * 128];
  threadgroup float tg_as[2][64];
  const uint t = sg * 32u + lane;
  const uint r_loc = t >> 1u;
  const uint half_k = t & 1u;
  const uint tm = 32u * (sg >> 1u);
  const uint tn = 32u * (sg & 1u);
  const uint nb = a.K >> 7u;

  const device half* super_f16 = (const device half*)hsq4_scales;
  const device uint8_t* sub_u2 = hsq4_scales + size_t(a.N) * 2u;
  const uint g8_bytes_row = a.K >> 5u;

  constexpr auto shape_mul = matmul2d_descriptor(32, 32, 128, false, true, false,
                                                 matmul2d_descriptor::mode::multiply);
  matmul2d<shape_mul, execution_simdgroup> op_mul;

  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> a_dev(
      (device int8_t*)act_i8, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten0(tg_w[0], dextents<int32_t, 2>(128, 64));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten1(tg_w[1], dextents<int32_t, 2>(128, 64));

  auto a0 = a_dev.template slice<128, 32>(0, int32_t(row0 + tm));
  auto b0 = b_ten0.template slice<128, 32>(0, int32_t(tn));
  auto blk_acc = op_mul.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a0)>,
      metal::remove_addrspace_t<decltype(b0)>, int32_t>();
  const uint cap = blk_acc.get_capacity();
  float f_acc[32];
  HINT_UNROLL
  for (uint e = 0u; e < cap; ++e) f_acc[e] = 0.0f;

  const uint wr_src = col0 + (r_loc < live_cols ? r_loc : 0u);
  const device uint8_t* w_row = w_codes + size_t(wr_src) * (a.K >> 1u);
  const device uint8_t* cg_row = sub_u2 + size_t(wr_src) * g8_bytes_row;

  for (uint kb = 0u; kb < nb; ++kb) {
    const uint ping = kb & 1u;
    threadgroup char4* dst4 = (threadgroup char4*)(tg_w[ping] + r_loc * 128u + half_k * 64u);
    const device uint32_t* w32 = (const device uint32_t*)(w_row + size_t(kb) * 64u + half_k * 32u);
    const device uint8_t* cgp = cg_row + size_t(kb) * 4u + half_k * 2u;
    const uint32_t cg16 = uint32_t(cgp[0]) | (uint32_t(cgp[1]) << 8u);

    HINT_UNROLL
    for (uint g = 0u; g < 8u; ++g) {
      const int mult = 2 * (4 - int((cg16 >> (g * 2u)) & 3u));
      const uint32_t b4 = w32[g];
      const uint32_t by0 = b4 & 0xFFu;
      const uint32_t by1 = (b4 >> 8u) & 0xFFu;
      const uint32_t by2 = (b4 >> 16u) & 0xFFu;
      const uint32_t by3 = (b4 >> 24u) & 0xFFu;
      dst4[g * 2u + 0u] = char4(
          int8_t((2 * int(by0 & 15u) - 15) * mult), int8_t((2 * int(by0 >> 4u) - 15) * mult),
          int8_t((2 * int(by1 & 15u) - 15) * mult), int8_t((2 * int(by1 >> 4u) - 15) * mult));
      dst4[g * 2u + 1u] = char4(
          int8_t((2 * int(by2 & 15u) - 15) * mult), int8_t((2 * int(by2 >> 4u) - 15) * mult),
          int8_t((2 * int(by3 & 15u) - 15) * mult), int8_t((2 * int(by3 >> 4u) - 15) * mult));
    }
    if (t < 64u) {
      tg_as[ping][t] = (t < live_rows) ? act_scale_b[size_t(row0 + t) * nb + kb] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto a_sl = a_dev.template slice<128, 32>(int32_t(kb * 128u), int32_t(row0 + tm));
    if (ping == 0u) {
      auto b_sl = b_ten0.template slice<128, 32>(0, int32_t(tn));
      op_mul.run(a_sl, b_sl, blk_acc);
    } else {
      auto b_sl = b_ten1.template slice<128, 32>(0, int32_t(tn));
      op_mul.run(a_sl, b_sl, blk_acc);
    }

    HINT_UNROLL
    for (uint e = 0u; e < cap; ++e) {
      const auto idx = blk_acc.get_multidimensional_index(e);
      const uint cc = tn + uint(idx[0]);
      const uint rr = tm + uint(idx[1]);
      if (cc < live_cols && rr < live_rows) {
        f_acc[e] += float(blk_acc[e]) * tg_as[ping][rr];
      }
    }
  }

  HINT_UNROLL
  for (uint e = 0u; e < cap; ++e) {
    const auto idx = blk_acc.get_multidimensional_index(e);
    const uint cc = tn + uint(idx[0]);
    const uint rr = tm + uint(idx[1]);
    if (cc < live_cols && rr < live_rows) {
      out_C[size_t(row0 + rr) * a.N + (col0 + cc)] = f_acc[e] * float(super_f16[col0 + cc]);
    }
  }
}

// 12. SiOQ-CPT-I8 Direct-NAX Prefill (2.00 bpw) with SIOQ_ACT_I8_BLK128 + Per-K=128 Trellis Scales
//     a.pad == 0: SIOQ_SCALE_TRELLIS_ROW_U4_G128 (17): [N FP16 super | N * ceil(nb/2) packed U4]
//     a.pad == 1: SIOQ_SCALE_TRELLIS_G128_F16    (16): [N * nb FP16 block scales]
//     Shares the exact K=128 drain between act_scale_b[m, kb] and w_blk_scale[n, kb] (0 extra drains!)
[[kernel]] void k_sioq_cpt_i8_prefill_2b_blk128(
    const device int8_t*   act_i8       [[buffer(0)]],
    const device float*    act_scale_b  [[buffer(1)]],
    const device uint32_t* w_words      [[buffer(2)]],
    const device uint8_t*  w_scales_raw [[buffer(3)]],
    device float*          out_C        [[buffer(4)]],
    constant SioqV09GemmArgs& a         [[buffer(5)]],
    uint3 tgid                          [[threadgroup_position_in_grid]],
    uint  sg                            [[simdgroup_index_in_threadgroup]],
    uint  lane                          [[thread_index_in_simdgroup]]) {
  const uint col0 = tgid.x * 64u;
  const uint row0 = tgid.y * 64u;
  if (row0 >= a.M || col0 >= a.N) return;
  const uint live_rows = metal::min(64u, a.M - row0);
  const uint live_cols = metal::min(64u, a.N - col0);

  threadgroup int8_t tg_w[2][64 * 128];
  threadgroup int8_t tg_lut[64];
  threadgroup float  tg_as[2][64];
  threadgroup float  tg_ws[2][64];
  threadgroup float  tg_sup[64];

  const uint t = sg * 32u + lane;
  if (t < 64u) tg_lut[t] = SIOQ_V093_CPT_LUT_I8[t];
  const device half* super_f16 = (const device half*)w_scales_raw;
  if (t >= 64u) {
    const uint nc = t - 64u;
    tg_sup[nc] = (nc < live_cols) ? float(super_f16[col0 + nc]) : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint r_loc = t >> 1u;
  const uint half_k = t & 1u;
  const uint tm = 32u * (sg >> 1u);
  const uint tn = 32u * (sg & 1u);
  const uint nb = a.K >> 7u;
  const uint sub_row_bytes = (nb + 1u) >> 1u;
  const bool is_f16_blk = (a.rate_q4 != 0u);

  const device uint8_t* sub_u4 = w_scales_raw + size_t(a.N) * 2u;

  constexpr auto shape_mul = matmul2d_descriptor(32, 32, 128, false, true, false,
                                                 matmul2d_descriptor::mode::multiply);
  matmul2d<shape_mul, execution_simdgroup> op_mul;

  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> a_dev(
      (device int8_t*)act_i8, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten0(tg_w[0], dextents<int32_t, 2>(128, 64));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten1(tg_w[1], dextents<int32_t, 2>(128, 64));

  auto a0 = a_dev.template slice<128, 32>(0, int32_t(row0 + tm));
  auto b0 = b_ten0.template slice<128, 32>(0, int32_t(tn));
  auto blk_acc = op_mul.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a0)>,
      metal::remove_addrspace_t<decltype(b0)>, int32_t>();
  const uint cap = blk_acc.get_capacity();
  float f_acc[32];
  HINT_UNROLL
  for (uint e = 0u; e < cap; ++e) f_acc[e] = 0.0f;

  const uint wr_src = col0 + (r_loc < live_cols ? r_loc : 0u);
  const device uint32_t* ww_row = w_words + size_t(wr_src) * nb * 8u;

  for (uint kb = 0u; kb < nb; ++kb) {
    const uint ping = kb & 1u;
    threadgroup char4* tgw4 = (threadgroup char4*)(tg_w[ping] + r_loc * 128u + half_k * 64u);
    const device uint32_t* wd = ww_row + size_t(kb) * 8u;

    uint32_t wl[5];
    if (half_k == 0u) {
      wl[0] = wd[4]; wl[1] = wd[5]; wl[2] = wd[6]; wl[3] = wd[7]; wl[4] = wd[0];
    } else {
      wl[0] = wd[0]; wl[1] = wd[1]; wl[2] = wd[2]; wl[3] = wd[3]; wl[4] = wd[4];
    }

    HINT_UNROLL
    for (uint wi = 0u; wi < 4u; ++wi) {
      const uint64_t pair64 = (uint64_t(wl[4u - wi]) << 32u) | uint64_t(wl[3u - wi]);
      HINT_UNROLL
      for (uint grp = 0u; grp < 4u; ++grp) {
        const uint bo0 = 30u - grp * 8u;
        const uint16_t s0 = uint16_t((pair64 >> (bo0 - 0u)) & 0xFFFFu);
        const uint16_t s1 = uint16_t((pair64 >> (bo0 - 2u)) & 0xFFFFu);
        const uint16_t s2 = uint16_t((pair64 >> (bo0 - 4u)) & 0xFFFFu);
        const uint16_t s3 = uint16_t((pair64 >> (bo0 - 6u)) & 0xFFFFu);
        tgw4[wi * 4u + grp] = char4(
            tg_lut[sioq_v093_cpt_idx(s0)], tg_lut[sioq_v093_cpt_idx(s1)],
            tg_lut[sioq_v093_cpt_idx(s2)], tg_lut[sioq_v093_cpt_idx(s3)]);
      }
    }
    if (t < 64u) {
      tg_as[ping][t] = (t < live_rows) ? act_scale_b[size_t(row0 + t) * nb + kb] : 0.0f;
    } else {
      const uint nc = t - 64u;
      if (nc < live_cols) {
        const uint n_col = col0 + nc;
        if (is_f16_blk) {
          tg_ws[ping][nc] = float(super_f16[size_t(n_col) * nb + kb]);
        } else {
          const uint8_t by = sub_u4[size_t(n_col) * sub_row_bytes + (kb >> 1u)];
          const uint nib = (kb & 1u) ? (by >> 4u) : (by & 0x0Fu);
          tg_ws[ping][nc] = tg_sup[nc] * (float(nib + 1u) * 0.0625f);
        }
      } else {
        tg_ws[ping][nc] = 0.0f;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto a_sl = a_dev.template slice<128, 32>(int32_t(kb * 128u), int32_t(row0 + tm));
    if (ping == 0u) {
      auto b_sl = b_ten0.template slice<128, 32>(0, int32_t(tn));
      op_mul.run(a_sl, b_sl, blk_acc);
    } else {
      auto b_sl = b_ten1.template slice<128, 32>(0, int32_t(tn));
      op_mul.run(a_sl, b_sl, blk_acc);
    }

    HINT_UNROLL
    for (uint e = 0u; e < cap; ++e) {
      const auto idx = blk_acc.get_multidimensional_index(e);
      const uint cc = tn + uint(idx[0]);
      const uint rr = tm + uint(idx[1]);
      if (cc < live_cols && rr < live_rows) {
        f_acc[e] += (float(blk_acc[e]) * tg_as[ping][rr]) * tg_ws[ping][cc];
      }
    }
  }

  HINT_UNROLL
  for (uint e = 0u; e < cap; ++e) {
    const auto idx = blk_acc.get_multidimensional_index(e);
    const uint cc = tn + uint(idx[0]);
    const uint rr = tm + uint(idx[1]);
    if (cc < live_cols && rr < live_rows) {
      out_C[size_t(row0 + rr) * a.N + (col0 + cc)] = f_acc[e];
    }
  }
}

// =========================================================================
// SiOQ v0.9.6: cap=16 (16x32x128) Zero-Barrier simd_shuffle BLK128/BLK512
//              NAX Kernels & 32-Row Stripe-Major Warp-Shuffle Decode (0-ULP)
// =========================================================================

// 13. HI8 Direct-NAX Prefill with SIOQ_ACT_I8_BLK128 (8-SG 64x64, cap=16, 0 TG mem, 0 barriers, 0-ULP)
//     Grid: (ceil(N/64), ceil(M/64), 1), TG: (256, 1, 1) -> 8 SGs (4x2) each 16x32
//     a.rate_q4 == 0: per-row half[N] (HI_ROW_F16), == 1: per-K=128 half[N, K/128] (HI_G128_F16)
[[kernel]] void k_sioq_hi8_prefill_blk128_c16(
    const device int8_t* act_i8       [[buffer(0)]],
    const device float*  act_scale_b  [[buffer(1)]],
    const device int8_t* w_i8         [[buffer(2)]],
    const device half*   w_scales     [[buffer(3)]],
    device float*        out_C        [[buffer(4)]],
    constant SioqV09GemmArgs& a       [[buffer(5)]],
    uint3 tgid                        [[threadgroup_position_in_grid]],
    uint  sg                          [[simdgroup_index_in_threadgroup]],
    uint  lane                        [[thread_index_in_simdgroup]]) {
  const uint col0 = tgid.x * 64u;
  const uint row0 = tgid.y * 64u;
  if (row0 >= a.M || col0 >= a.N) return;
  const uint live_rows = metal::min(64u, a.M - row0);
  const uint live_cols = metal::min(64u, a.N - col0);
  const uint tm = 16u * (sg >> 1u);
  const uint tn = 32u * (sg & 1u);
  const uint nb = a.K >> 7u;
  const bool w_per_blk = (a.rate_q4 != 0u);

  constexpr auto shape_mul = matmul2d_descriptor(16, 32, 128, false, true, false,
                                                 matmul2d_descriptor::mode::multiply);
  matmul2d<shape_mul, execution_simdgroup> op_mul;

  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> a_dev(
      (device int8_t*)act_i8, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> b_dev(
      (device int8_t*)w_i8, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N)));

  auto a0 = a_dev.template slice<128, 16>(0, int32_t(row0 + tm));
  auto b0 = b_dev.template slice<128, 32>(0, int32_t(col0 + tn));
  auto blk_acc = op_mul.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a0)>,
      metal::remove_addrspace_t<decltype(b0)>, int32_t>();
  const uint cap = blk_acc.get_capacity();
  float f_acc[16];
  ushort rr_loc[16];
  ushort cc_loc[16];
  HINT_UNROLL
  for (uint e = 0u; e < 16u; ++e) {
    f_acc[e] = 0.0f;
    if (e < cap) {
      const auto idx = blk_acc.get_multidimensional_index(e);
      cc_loc[e] = ushort(idx[0]);
      rr_loc[e] = ushort(idx[1]);
    } else {
      cc_loc[e] = 0u;
      rr_loc[e] = 0u;
    }
  }

  const bool as_valid = (lane < 16u) && (tm + lane < live_rows);
  const device float* as_lane_ptr = as_valid ? (act_scale_b + size_t(row0 + tm + lane) * nb) : nullptr;
  const bool ws_valid = (tn + lane < live_cols);
  const device half* ws_lane_ptr = (w_per_blk && ws_valid) ? (w_scales + size_t(col0 + tn + lane) * nb) : nullptr;

  if (!w_per_blk) {
    for (uint kb = 0u; kb < nb; ++kb) {
      const float as_lane = as_valid ? as_lane_ptr[kb] : 0.0f;
      auto a_sl = a_dev.template slice<128, 16>(int32_t(kb * 128u), int32_t(row0 + tm));
      auto b_sl = b_dev.template slice<128, 32>(int32_t(kb * 128u), int32_t(col0 + tn));
      op_mul.run(a_sl, b_sl, blk_acc);
      HINT_UNROLL
      for (uint e = 0u; e < cap; ++e) {
        f_acc[e] += float(blk_acc[e]) * simd_shuffle(as_lane, rr_loc[e]);
      }
    }
  } else {
    for (uint kb = 0u; kb < nb; ++kb) {
      const float as_lane = as_valid ? as_lane_ptr[kb] : 0.0f;
      const float ws_lane = ws_valid ? float(ws_lane_ptr[kb]) : 0.0f;
      auto a_sl = a_dev.template slice<128, 16>(int32_t(kb * 128u), int32_t(row0 + tm));
      auto b_sl = b_dev.template slice<128, 32>(int32_t(kb * 128u), int32_t(col0 + tn));
      op_mul.run(a_sl, b_sl, blk_acc);
      HINT_UNROLL
      for (uint e = 0u; e < cap; ++e) {
        f_acc[e] += (float(blk_acc[e]) * simd_shuffle(as_lane, rr_loc[e])) * simd_shuffle(ws_lane, cc_loc[e]);
      }
    }
  }

  HINT_UNROLL
  for (uint e = 0u; e < cap; ++e) {
    const uint cc = tn + uint(cc_loc[e]);
    const uint rr = tm + uint(rr_loc[e]);
    if (cc < live_cols && rr < live_rows) {
      out_C[size_t(row0 + rr) * a.N + (col0 + cc)] =
          w_per_blk ? f_acc[e] : (f_acc[e] * float(w_scales[col0 + cc]));
    }
  }
}

// 14. HSQ4-Unif-G8 Direct-NAX Prefill with SIOQ_ACT_I8_BLK128 (8-SG 64x64, cap=16, 0 tg_as, 0-ULP)
//     Grid: (ceil(N/64), ceil(M/64), 1), TG: (256, 1, 1) -> 8 SGs (4x2) each 16x32
[[kernel]] void k_sioq_hsq4_unif_g8_prefill_blk128_c16(
    const device int8_t*  act_i8       [[buffer(0)]],
    const device float*   act_scale_b  [[buffer(1)]],
    const device uint8_t* w_codes      [[buffer(2)]],
    const device uint8_t* hsq4_scales  [[buffer(3)]],
    device float*         out_C        [[buffer(4)]],
    constant SioqV09GemmArgs& a        [[buffer(5)]],
    uint3 tgid                         [[threadgroup_position_in_grid]],
    uint  sg                           [[simdgroup_index_in_threadgroup]],
    uint  lane                         [[thread_index_in_simdgroup]]) {
  const uint col0 = tgid.x * 64u;
  const uint row0 = tgid.y * 64u;
  if (row0 >= a.M || col0 >= a.N) return;
  const uint live_rows = metal::min(64u, a.M - row0);
  const uint live_cols = metal::min(64u, a.N - col0);

  threadgroup int8_t tg_w[2][64 * 128];
  const uint t = sg * 32u + lane;      // 0..255 (4 threads per weight row = 32 weights/thread!)
  const uint r_loc = t >> 2u;          // 0..63
  const uint q_k = t & 3u;             // 0..3 (each thread unpacks 32 weights = 4 groups of 8)
  const uint tm = 16u * (sg >> 1u);
  const uint tn = 32u * (sg & 1u);
  const uint nb = a.K >> 7u;

  const device half* super_f16 = (const device half*)hsq4_scales;
  const device uint8_t* sub_u2 = hsq4_scales + size_t(a.N) * 2u;
  const uint g8_bytes_row = a.K >> 5u;

  constexpr auto shape_mul = matmul2d_descriptor(16, 32, 128, false, true, false,
                                                 matmul2d_descriptor::mode::multiply);
  matmul2d<shape_mul, execution_simdgroup> op_mul;

  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> a_dev(
      (device int8_t*)act_i8, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten0(tg_w[0], dextents<int32_t, 2>(128, 64));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten1(tg_w[1], dextents<int32_t, 2>(128, 64));

  auto a0 = a_dev.template slice<128, 16>(0, int32_t(row0 + tm));
  auto b0 = b_ten0.template slice<128, 32>(0, int32_t(tn));
  auto blk_acc = op_mul.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a0)>,
      metal::remove_addrspace_t<decltype(b0)>, int32_t>();
  const uint cap = blk_acc.get_capacity();
  float f_acc[16];
  ushort rr_loc[16];
  ushort cc_loc[16];
  HINT_UNROLL
  for (uint e = 0u; e < 16u; ++e) {
    f_acc[e] = 0.0f;
    if (e < cap) {
      const auto idx = blk_acc.get_multidimensional_index(e);
      cc_loc[e] = ushort(idx[0]);
      rr_loc[e] = ushort(idx[1]);
    } else {
      cc_loc[e] = 0u;
      rr_loc[e] = 0u;
    }
  }

  const uint wr_src = col0 + (r_loc < live_cols ? r_loc : 0u);
  const device uint8_t* w_row = w_codes + size_t(wr_src) * (a.K >> 1u) + q_k * 16u;
  const device uint8_t* cg_row = sub_u2 + size_t(wr_src) * g8_bytes_row + q_k;
  const bool as_valid = (lane < 16u) && (tm + lane < live_rows);
  const device float* as_lane_ptr = as_valid ? (act_scale_b + size_t(row0 + tm + lane) * nb) : nullptr;

  for (uint kb = 0u; kb < nb; ++kb) {
    const uint ping = kb & 1u;
    threadgroup char4* dst4 = (threadgroup char4*)(tg_w[ping] + r_loc * 128u + q_k * 32u);
    const device uint32_t* w32 = (const device uint32_t*)(w_row + size_t(kb) * 64u);
    const uint32_t cg8 = uint32_t(cg_row[size_t(kb) * 4u]);

    HINT_UNROLL
    for (uint g = 0u; g < 4u; ++g) {
      const int mult = 2 * (4 - int((cg8 >> (g * 2u)) & 3u));
      const uint32_t b4 = w32[g];
      const uint32_t by0 = b4 & 0xFFu;
      const uint32_t by1 = (b4 >> 8u) & 0xFFu;
      const uint32_t by2 = (b4 >> 16u) & 0xFFu;
      const uint32_t by3 = (b4 >> 24u) & 0xFFu;
      dst4[g * 2u + 0u] = char4(
          int8_t((2 * int(by0 & 15u) - 15) * mult), int8_t((2 * int(by0 >> 4u) - 15) * mult),
          int8_t((2 * int(by1 & 15u) - 15) * mult), int8_t((2 * int(by1 >> 4u) - 15) * mult));
      dst4[g * 2u + 1u] = char4(
          int8_t((2 * int(by2 & 15u) - 15) * mult), int8_t((2 * int(by2 >> 4u) - 15) * mult),
          int8_t((2 * int(by3 & 15u) - 15) * mult), int8_t((2 * int(by3 >> 4u) - 15) * mult));
    }
    const float as_lane = as_valid ? as_lane_ptr[kb] : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto a_sl = a_dev.template slice<128, 16>(int32_t(kb * 128u), int32_t(row0 + tm));
    if (ping == 0u) {
      auto b_sl = b_ten0.template slice<128, 32>(0, int32_t(tn));
      op_mul.run(a_sl, b_sl, blk_acc);
    } else {
      auto b_sl = b_ten1.template slice<128, 32>(0, int32_t(tn));
      op_mul.run(a_sl, b_sl, blk_acc);
    }

    HINT_UNROLL
    for (uint e = 0u; e < cap; ++e) {
      f_acc[e] += float(blk_acc[e]) * simd_shuffle(as_lane, rr_loc[e]);
    }
  }

  HINT_UNROLL
  for (uint e = 0u; e < cap; ++e) {
    const uint cc = tn + uint(cc_loc[e]);
    const uint rr = tm + uint(rr_loc[e]);
    if (cc < live_cols && rr < live_rows) {
      out_C[size_t(row0 + rr) * a.N + (col0 + cc)] = f_acc[e] * float(super_f16[col0 + cc]);
    }
  }
}

// 15. HI8 Direct-NAX Prefill BLK512 drain-rate probe (cap=16, 4x K=128 per drain)
//     Grid: (ceil(N/64), ceil(M/32), 1), TG: (128, 1, 1)
[[kernel]] void k_sioq_hi8_prefill_blk512_c16(
    const device int8_t* act_i8       [[buffer(0)]],
    const device float*  act_scale_b  [[buffer(1)]],
    const device int8_t* w_i8         [[buffer(2)]],
    const device half*   w_scales     [[buffer(3)]],
    device float*        out_C        [[buffer(4)]],
    constant SioqV09GemmArgs& a       [[buffer(5)]],
    uint3 tgid                        [[threadgroup_position_in_grid]],
    uint  sg                          [[simdgroup_index_in_threadgroup]],
    uint  lane                        [[thread_index_in_simdgroup]]) {
  const uint col0 = tgid.x * 64u;
  const uint row0 = tgid.y * 32u;
  if (row0 >= a.M || col0 >= a.N) return;
  const uint live_rows = metal::min(32u, a.M - row0);
  const uint live_cols = metal::min(64u, a.N - col0);
  const uint tm = 16u * (sg >> 1u);
  const uint tn = 32u * (sg & 1u);
  const uint nb = a.K >> 7u;

  constexpr auto shape_mul = matmul2d_descriptor(16, 32, 128, false, true, false,
                                                 matmul2d_descriptor::mode::multiply);
  constexpr auto shape_acc = matmul2d_descriptor(16, 32, 128, false, true, false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape_mul, execution_simdgroup> op_mul;
  matmul2d<shape_acc, execution_simdgroup> op_acc;

  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> a_dev(
      (device int8_t*)act_i8, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> b_dev(
      (device int8_t*)w_i8, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N)));

  auto a0 = a_dev.template slice<128, 16>(0, int32_t(row0 + tm));
  auto b0 = b_dev.template slice<128, 32>(0, int32_t(col0 + tn));
  auto blk_acc = op_mul.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a0)>,
      metal::remove_addrspace_t<decltype(b0)>, int32_t>();
  const uint cap = blk_acc.get_capacity();
  float f_acc[16];
  ushort rr_loc[16];
  ushort cc_loc[16];
  HINT_UNROLL
  for (uint e = 0u; e < 16u; ++e) {
    f_acc[e] = 0.0f;
    if (e < cap) {
      const auto idx = blk_acc.get_multidimensional_index(e);
      cc_loc[e] = ushort(idx[0]);
      rr_loc[e] = ushort(idx[1]);
    } else {
      cc_loc[e] = 0u;
      rr_loc[e] = 0u;
    }
  }
  const bool as_valid = (lane < 16u) && (tm + lane < live_rows);
  const device float* as_lane_ptr = as_valid ? (act_scale_b + size_t(row0 + tm + lane) * (nb >> 2u)) : nullptr;

  for (uint b512 = 0u; b512 < (nb >> 2u); ++b512) {
    const float as_lane = as_valid ? as_lane_ptr[b512] : 0.0f;
    const uint kbase = b512 * 512u;
    auto a_s0 = a_dev.template slice<128, 16>(int32_t(kbase +   0u), int32_t(row0 + tm));
    auto b_s0 = b_dev.template slice<128, 32>(int32_t(kbase +   0u), int32_t(col0 + tn));
    op_mul.run(a_s0, b_s0, blk_acc);
    auto a_s1 = a_dev.template slice<128, 16>(int32_t(kbase + 128u), int32_t(row0 + tm));
    auto b_s1 = b_dev.template slice<128, 32>(int32_t(kbase + 128u), int32_t(col0 + tn));
    op_acc.run(a_s1, b_s1, blk_acc);
    auto a_s2 = a_dev.template slice<128, 16>(int32_t(kbase + 256u), int32_t(row0 + tm));
    auto b_s2 = b_dev.template slice<128, 32>(int32_t(kbase + 256u), int32_t(col0 + tn));
    op_acc.run(a_s2, b_s2, blk_acc);
    auto a_s3 = a_dev.template slice<128, 16>(int32_t(kbase + 384u), int32_t(row0 + tm));
    auto b_s3 = b_dev.template slice<128, 32>(int32_t(kbase + 384u), int32_t(col0 + tn));
    op_acc.run(a_s3, b_s3, blk_acc);
    HINT_UNROLL
    for (uint e = 0u; e < cap; ++e) {
      f_acc[e] += float(blk_acc[e]) * simd_shuffle(as_lane, rr_loc[e]);
    }
  }
  HINT_UNROLL
  for (uint e = 0u; e < cap; ++e) {
    const uint cc = tn + uint(cc_loc[e]);
    const uint rr = tm + uint(rr_loc[e]);
    if (cc < live_cols && rr < live_rows) {
      out_C[size_t(row0 + rr) * a.N + (col0 + cc)] = f_acc[e] * float(w_scales[col0 + cc]);
    }
  }
}

// 16. 32-Row Stripe-Major Coalesced CPT-I8 Decode (M=1, 2.00 bpw, 8-SG K-split, constant LUT, 0-ULP)
//     w_striped: [N/32, K/128, 256 uint32] (native sioq_stripe_pack_32x128 rate_q4=8)
//     Grid: (ceil(N/32), 1, 1), TG: (256, 1, 1) -> 8 SGs split K, each lane = 1 output row!
[[kernel]] void k_sioq_cpt_i8_decode_2b_stripe32(
    const device int8_t*   act_i8       [[buffer(0)]],
    const device float*    act_scale    [[buffer(1)]],
    const device uint32_t* w_striped    [[buffer(2)]],
    const device half*     hi_super_f16 [[buffer(3)]],
    device float*          out_y        [[buffer(4)]],
    constant SioqV09GemmArgs& a         [[buffer(5)]],
    uint3 tgid                          [[threadgroup_position_in_grid]],
    uint  sg                            [[simdgroup_index_in_threadgroup]],
    uint  lane                          [[thread_index_in_simdgroup]]) {
  const uint sg_row = tgid.x;
  const uint n = sg_row * 32u + lane;
  const uint nb = a.K >> 7u;
  const device uint32_t* sg_base = w_striped + size_t(sg_row) * nb * 256u;

  int32_t acc = 0;
  for (uint b = sg; b < nb; b += 8u) {
    const device uint4* s_ptr = (const device uint4*)(sg_base + size_t(b) * 256u);
    const uint4 lo4 = s_ptr[lane];
    const uint4 hi4 = s_ptr[32u + lane];
    const uint32_t wd[8] = { lo4.x, lo4.y, lo4.z, lo4.w, hi4.x, hi4.y, hi4.z, hi4.w };
    const device char4* ab4 = (const device char4*)(act_i8 + size_t(b) * 128u);

    HINT_UNROLL
    for (uint wi = 0u; wi < 8u; ++wi) {
      const uint32_t cur = wd[7u - wi];
      const uint32_t nxt = wd[(8u - wi) & 7u];
      const uint64_t pair64 = (uint64_t(nxt) << 32u) | uint64_t(cur);
      HINT_UNROLL
      for (uint grp = 0u; grp < 4u; ++grp) {
        const char4 av = ab4[wi * 4u + grp];
        const uint bo0 = 30u - grp * 8u;
        const int w0 = int(SIOQ_V093_CPT_LUT_I8[sioq_v093_cpt_idx(uint16_t((pair64 >> (bo0 - 0u)) & 0xFFFFu))]);
        const int w1 = int(SIOQ_V093_CPT_LUT_I8[sioq_v093_cpt_idx(uint16_t((pair64 >> (bo0 - 2u)) & 0xFFFFu))]);
        const int w2 = int(SIOQ_V093_CPT_LUT_I8[sioq_v093_cpt_idx(uint16_t((pair64 >> (bo0 - 4u)) & 0xFFFFu))]);
        const int w3 = int(SIOQ_V093_CPT_LUT_I8[sioq_v093_cpt_idx(uint16_t((pair64 >> (bo0 - 6u)) & 0xFFFFu))]);
        acc += int32_t(av.x) * w0 + int32_t(av.y) * w1 + int32_t(av.z) * w2 + int32_t(av.w) * w3;
      }
    }
  }
  threadgroup int32_t tg_part[8][32];
  tg_part[sg][lane] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && n < a.N) {
    int32_t sum = tg_part[0][lane] + tg_part[1][lane] + tg_part[2][lane] + tg_part[3][lane]
                + tg_part[4][lane] + tg_part[5][lane] + tg_part[6][lane] + tg_part[7][lane];
    out_y[n] = (float(sum) * act_scale[0]) * float(hi_super_f16[n]);
  }
}

// 17. 32-Row Stripe-Major Coalesced POP25 Decode (M=1, 2.00 bpw, 8-SG K-split, 0 LUT, 0-ULP)
//     Grid: (ceil(N/32), 1, 1), TG: (256, 1, 1) -> 8 SGs split K, each lane = 1 output row!
[[kernel]] void k_sioq_pop25_decode_stripe32(
    const device int8_t*   act_i8       [[buffer(0)]],
    const device float*    act_scale    [[buffer(1)]],
    const device uint32_t* w_striped    [[buffer(2)]],
    const device half*     hi_super_f16 [[buffer(3)]],
    device float*          out_y        [[buffer(4)]],
    constant SioqV09GemmArgs& a         [[buffer(5)]],
    uint3 tgid                          [[threadgroup_position_in_grid]],
    uint  sg                            [[simdgroup_index_in_threadgroup]],
    uint  lane                          [[thread_index_in_simdgroup]]) {
  const uint sg_row = tgid.x;
  const uint n = sg_row * 32u + lane;
  const uint nb = a.K >> 7u;
  const device uint32_t* sg_base = w_striped + size_t(sg_row) * nb * 256u;

  int32_t acc = 0;
  for (uint b = sg; b < nb; b += 8u) {
    const device uint4* s_ptr = (const device uint4*)(sg_base + size_t(b) * 256u);
    const uint4 lo4 = s_ptr[lane];
    const uint4 hi4 = s_ptr[32u + lane];
    const uint32_t wd[8] = { lo4.x, lo4.y, lo4.z, lo4.w, hi4.x, hi4.y, hi4.z, hi4.w };
    const device char4* ab4 = (const device char4*)(act_i8 + size_t(b) * 128u);

    HINT_UNROLL
    for (uint wi = 0u; wi < 8u; ++wi) {
      const uint32_t cur = wd[7u - wi];
      const uint32_t nxt = wd[(8u - wi) & 7u];
      const uint64_t pair64 = (uint64_t(nxt) << 32u) | uint64_t(cur);
      HINT_UNROLL
      for (uint grp = 0u; grp < 4u; ++grp) {
        const char4 av = ab4[wi * 4u + grp];
        const uint bo0 = 30u - grp * 8u;
        acc += int32_t(av.x) * int32_t(sioq_v09_pop25_i8(uint16_t((pair64 >> (bo0 - 0u)) & 0xFFFFu)))
             + int32_t(av.y) * int32_t(sioq_v09_pop25_i8(uint16_t((pair64 >> (bo0 - 2u)) & 0xFFFFu)))
             + int32_t(av.z) * int32_t(sioq_v09_pop25_i8(uint16_t((pair64 >> (bo0 - 4u)) & 0xFFFFu)))
             + int32_t(av.w) * int32_t(sioq_v09_pop25_i8(uint16_t((pair64 >> (bo0 - 6u)) & 0xFFFFu)));
      }
    }
  }
  threadgroup int32_t tg_part[8][32];
  tg_part[sg][lane] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && n < a.N) {
    int32_t sum = tg_part[0][lane] + tg_part[1][lane] + tg_part[2][lane] + tg_part[3][lane]
                + tg_part[4][lane] + tg_part[5][lane] + tg_part[6][lane] + tg_part[7][lane];
    out_y[n] = (float(sum) * act_scale[0]) * float(hi_super_f16[n]);
  }
}

// 18. Row-Planar HI6 [lo4 (K/2) | hi2 (K/4)] Direct-NAX Prefill (8-SG 64x64, cap=16, 2-op SWAR, 0-ULP)
//     a.rate_q4 == 0: HI_ROW_F16 (zero-drain); a.rate_q4 == 1: HI_G128_F16 (default 6.125 bpw!)
//     Grid: (ceil(N/64), ceil(M/64), 1), TG: (256, 1, 1)
[[kernel]] void k_sioq_hi6_prefill(
    const device int8_t*  act_i8       [[buffer(0)]],
    const device float*   act_scale    [[buffer(1)]],
    const device uint8_t* hi6_codes    [[buffer(2)]],
    const device half*    w_scales     [[buffer(3)]],
    device float*         out_C        [[buffer(4)]],
    constant SioqV09GemmArgs& a        [[buffer(5)]],
    uint3 tgid                         [[threadgroup_position_in_grid]],
    uint  sg                           [[simdgroup_index_in_threadgroup]],
    uint  lane                         [[thread_index_in_simdgroup]]) {
  const uint col0 = tgid.x * 64u;
  const uint row0 = tgid.y * 64u;
  if (row0 >= a.M || col0 >= a.N) return;
  const uint live_rows = metal::min(64u, a.M - row0);
  const uint live_cols = metal::min(64u, a.N - col0);
  const uint t = sg * 32u + lane;
  const uint r_loc = t >> 2u;   // 0..63
  const uint q_k   = t & 3u;    // 0..3 -> 32 weights/thread (16B lo4 + 8B hi2)
  const uint tm = 16u * (sg >> 1u);
  const uint tn = 32u * (sg & 1u);
  const uint nb = a.K >> 7u;
  const size_t lo_bytes = size_t(a.K >> 1u);
  const size_t row_stride = lo_bytes + size_t(a.K >> 2u);
  const bool w_per_blk = (a.rate_q4 != 0u);

  threadgroup int8_t tg_w[2][64 * 128];

  constexpr auto shape_mul = matmul2d_descriptor(16, 32, 128, false, true, false,
                                                 matmul2d_descriptor::mode::multiply);
  constexpr auto shape_acc = matmul2d_descriptor(16, 32, 128, false, true, false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape_mul, execution_simdgroup> op_mul;
  matmul2d<shape_acc, execution_simdgroup> op_acc;

  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> a_dev(
      (device int8_t*)act_i8, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten0(tg_w[0], dextents<int32_t, 2>(128, 64));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten1(tg_w[1], dextents<int32_t, 2>(128, 64));

  auto a0 = a_dev.template slice<128, 16>(0, int32_t(row0 + tm));
  auto b0 = b_ten0.template slice<128, 32>(0, int32_t(tn));
  auto blk_acc = op_mul.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a0)>,
      metal::remove_addrspace_t<decltype(b0)>, int32_t>();
  const uint cap = blk_acc.get_capacity();
  float f_acc[16];
  ushort rr_loc[16];
  ushort cc_loc[16];
  HINT_UNROLL
  for (uint e = 0u; e < 16u; ++e) {
    f_acc[e] = 0.0f;
    if (e < cap) {
      const auto idx = blk_acc.get_multidimensional_index(e);
      cc_loc[e] = ushort(idx[0]);
      rr_loc[e] = ushort(idx[1]);
    } else {
      cc_loc[e] = 0u;
      rr_loc[e] = 0u;
    }
  }

  const uint wr_src = col0 + (r_loc < live_cols ? r_loc : 0u);
  const device uint8_t* row_p = hi6_codes + size_t(wr_src) * row_stride;
  const bool ws_valid = (tn + lane < live_cols);
  const device half* ws_lane_ptr = (w_per_blk && ws_valid) ? (w_scales + size_t(col0 + tn + lane) * nb) : nullptr;

  for (uint kb = 0u; kb < nb; ++kb) {
    const uint ping = kb & 1u;
    threadgroup uint32_t* dst32 = (threadgroup uint32_t*)(tg_w[ping] + r_loc * 128u + q_k * 32u);
    const uint kk = (kb << 7u) + q_k * 32u;
    const device uint4* lo16 = (const device uint4*)(row_p + (kk >> 1u));
    const device uint2* hi8  = (const device uint2*)(row_p + lo_bytes + (kk >> 2u));
    const uint4 lo_v = *lo16;
    const uint2 hi_v = *hi8;
    const uint32_t lo_arr[4] = { lo_v.x, lo_v.y, lo_v.z, lo_v.w };
    const uint32_t hi_arr[2] = { hi_v.x, hi_v.y };
    HINT_UNROLL
    for (uint g = 0u; g < 4u; ++g) {
      const uint32_t lv = lo_arr[g];
      const uint32_t hv = (hi_arr[g >> 1u] >> ((g & 1u) * 16u)) & 0xFFFFu;
      const uint32_t b0 = lv & 0xFFu, b1 = (lv >> 8u) & 0xFFu;
      const uint32_t b2 = (lv >> 16u) & 0xFFu, b3 = lv >> 24u;
      const uint32_t h0 = hv & 0xFFu, h1 = hv >> 8u;
      const uint32_t p0 = (b0 & 0xFu) | (((h0 >> 0u) & 3u) << 4u)
                        | (((b0 >> 4u) | (((h0 >> 2u) & 3u) << 4u)) << 8u)
                        | (((b1 & 0xFu) | (((h0 >> 4u) & 3u) << 4u)) << 16u)
                        | (((b1 >> 4u) | (((h0 >> 6u) & 3u) << 4u)) << 24u);
      const uint32_t p1 = (b2 & 0xFu) | (((h1 >> 0u) & 3u) << 4u)
                        | (((b2 >> 4u) | (((h1 >> 2u) & 3u) << 4u)) << 8u)
                        | (((b3 & 0xFu) | (((h1 >> 4u) & 3u) << 4u)) << 16u)
                        | (((b3 >> 4u) | (((h1 >> 6u) & 3u) << 4u)) << 24u);
      dst32[g * 2u + 0u] = ((p0 << 2u) & 0xFCFCFCFCu) ^ 0x80808080u;
      dst32[g * 2u + 1u] = ((p1 << 2u) & 0xFCFCFCFCu) ^ 0x80808080u;
    }
    const float ws_lane = (w_per_blk && ws_valid) ? float(ws_lane_ptr[kb]) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto a_sl = a_dev.template slice<128, 16>(int32_t(kb * 128u), int32_t(row0 + tm));
    if (w_per_blk) {
      if (ping == 0u) {
        auto b_sl = b_ten0.template slice<128, 32>(0, int32_t(tn));
        op_mul.run(a_sl, b_sl, blk_acc);
      } else {
        auto b_sl = b_ten1.template slice<128, 32>(0, int32_t(tn));
        op_mul.run(a_sl, b_sl, blk_acc);
      }
      HINT_UNROLL
      for (uint e = 0u; e < cap; ++e) {
        f_acc[e] += float(blk_acc[e]) * simd_shuffle(ws_lane, cc_loc[e]);
      }
    } else {
      if (kb == 0u) {
        auto b_sl = b_ten0.template slice<128, 32>(0, int32_t(tn));
        op_mul.run(a_sl, b_sl, blk_acc);
      } else if (ping == 0u) {
        auto b_sl = b_ten0.template slice<128, 32>(0, int32_t(tn));
        op_acc.run(a_sl, b_sl, blk_acc);
      } else {
        auto b_sl = b_ten1.template slice<128, 32>(0, int32_t(tn));
        op_acc.run(a_sl, b_sl, blk_acc);
      }
    }
  }

  HINT_UNROLL
  for (uint e = 0u; e < cap; ++e) {
    const uint cc = tn + uint(cc_loc[e]);
    const uint rr = tm + uint(rr_loc[e]);
    if (cc < live_cols && rr < live_rows) {
      const float as = act_scale[row0 + rr];
      out_C[size_t(row0 + rr) * a.N + (col0 + cc)] = w_per_blk
          ? (f_acc[e] * as)
          : ((float(blk_acc[e]) * as) * float(w_scales[col0 + cc]));
    }
  }
}

// 19. Row-Planar HI6 Decode (M=1, HI_ROW_F16 & HI_G128_F16, 4 rows/TG, 2-op SWAR, 0-ULP)
//     Grid: (ceil(N/4), 1, 1), TG: (128, 1, 1) -> 1 simdgroup per output row!
[[kernel]] void k_sioq_hi6_decode(
    const device int8_t*  act_i8       [[buffer(0)]],
    const device float*   act_scale    [[buffer(1)]],
    const device uint8_t* hi6_codes    [[buffer(2)]],
    const device half*    w_scales     [[buffer(3)]],
    device float*         out_y        [[buffer(4)]],
    constant SioqV09GemmArgs& a        [[buffer(5)]],
    uint3 tgid                         [[threadgroup_position_in_grid]],
    uint  sg                           [[simdgroup_index_in_threadgroup]],
    uint  lane                         [[thread_index_in_simdgroup]]) {
  const uint n = tgid.x * 4u + sg;
  if (n >= a.N) return;
  const uint nb = a.K >> 7u;
  const size_t lo_bytes = size_t(a.K >> 1u);
  const size_t row_stride = lo_bytes + size_t(a.K >> 2u);
  const device uint8_t* row_p = hi6_codes + size_t(n) * row_stride;
  const bool w_per_blk = (a.rate_q4 != 0u);

  if (!w_per_blk) {
    int32_t acc = 0;
    for (uint kb = 0u; kb < nb; ++kb) {
      const uint kk = (kb << 7u) + lane * 4u;
      const uint16_t lo16 = *(const device uint16_t*)(row_p + (kk >> 1u));
      const uint8_t  h8   = row_p[lo_bytes + (kk >> 2u)];
      const uint32_t b0 = lo16 & 0xFFu, b1 = lo16 >> 8u;
      const uint32_t p = (b0 & 0xFu) | (((h8 >> 0u) & 3u) << 4u)
                       | (((b0 >> 4u) | (((h8 >> 2u) & 3u) << 4u)) << 8u)
                       | (((b1 & 0xFu) | (((h8 >> 4u) & 3u) << 4u)) << 16u)
                       | (((b1 >> 4u) | (((h8 >> 6u) & 3u) << 4u)) << 24u);
      const uint32_t w32 = ((p << 2u) & 0xFCFCFCFCu) ^ 0x80808080u;
      const char4 w4 = as_type<char4>(w32);
      const char4 a4 = *(const device char4*)(act_i8 + kk);
      acc += int32_t(a4.x) * int32_t(w4.x) + int32_t(a4.y) * int32_t(w4.y)
           + int32_t(a4.z) * int32_t(w4.z) + int32_t(a4.w) * int32_t(w4.w);
    }
    const int32_t tot = simd_sum(acc);
    if (lane == 0u) out_y[n] = (float(tot) * act_scale[0]) * float(w_scales[n]);
  } else {
    float acc_f = 0.0f;
    for (uint kb = 0u; kb < nb; ++kb) {
      const uint kk = (kb << 7u) + lane * 4u;
      const uint16_t lo16 = *(const device uint16_t*)(row_p + (kk >> 1u));
      const uint8_t  h8   = row_p[lo_bytes + (kk >> 2u)];
      const uint32_t b0 = lo16 & 0xFFu, b1 = lo16 >> 8u;
      const uint32_t p = (b0 & 0xFu) | (((h8 >> 0u) & 3u) << 4u)
                       | (((b0 >> 4u) | (((h8 >> 2u) & 3u) << 4u)) << 8u)
                       | (((b1 & 0xFu) | (((h8 >> 4u) & 3u) << 4u)) << 16u)
                       | (((b1 >> 4u) | (((h8 >> 6u) & 3u) << 4u)) << 24u);
      const uint32_t w32 = ((p << 2u) & 0xFCFCFCFCu) ^ 0x80808080u;
      const char4 w4 = as_type<char4>(w32);
      const char4 a4 = *(const device char4*)(act_i8 + kk);
      const int32_t d = int32_t(a4.x) * int32_t(w4.x) + int32_t(a4.y) * int32_t(w4.y)
                      + int32_t(a4.z) * int32_t(w4.z) + int32_t(a4.w) * int32_t(w4.w);
      const int32_t bdot = simd_sum(d);
      if (lane == 0u) acc_f += float(bdot) * float(w_scales[size_t(n) * nb + kb]);
    }
    if (lane == 0u) out_y[n] = acc_f * act_scale[0];
  }
}

// 20. v0.9.6 (W7.1): Warp-Indexed Lossless L0_BF16_TOP3 GEMV (0-bit exact BF16 lm_head!)
//     Wire-compatible with SIOQ_TIER_L0_BF16_TOP3 (zero extra aux bytes).
//     8 lanes/tile (4 tiles = 512 elems/simdgroup step) -> coalesced uint4 raw_sm (512B/sg) +
//     coalesced uint32 code2b (128B/sg) + 3-shuffle 8-lane prefix sum + branchless top-3 LUT!
//     Grid: (ceil(N/4), 1, 1), TG: (128, 1, 1) -> 4 simdgroups = 4 output rows/TG!
[[kernel]] void k_sioq_l0_bf16_top3_gemv(
    const device float*   x_f32      [[buffer(0)]],
    const device uint8_t* raw_sm     [[buffer(1)]],
    const device uint8_t* exp_stream [[buffer(2)]],
    device float*         out_y      [[buffer(3)]],
    constant SioqV09GemmArgs& a      [[buffer(4)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint  sg                         [[simdgroup_index_in_threadgroup]],
    uint  lane                       [[thread_index_in_simdgroup]]) {
  const uint n = tgid.x * 4u + sg;
  if (n >= a.N) return;
  const uint nb = a.K >> 7u;
  const size_t n_tiles = size_t(a.N) * nb;
  const uint32_t top3_pack = uint32_t(exp_stream[0])
                           | (uint32_t(exp_stream[1]) << 8u)
                           | (uint32_t(exp_stream[2]) << 16u);
  const device uint32_t* off_ptr  = (const device uint32_t*)(exp_stream + 8u);
  const device uint8_t*  code_ptr = exp_stream + 8u + (n_tiles + 1u) * 4u;
  const device uint8_t*  esc_ptr  = code_ptr + n_tiles * 32u;

  const uint tile_in_sg = lane >> 3u;   // 0..3
  const uint sub_lane   = lane & 7u;    // 0..7 (each owns 16 elems = uint4 raw_sm + uint32 code2b)

  float acc = 0.0f;
  for (uint kb0 = 0u; kb0 < nb; kb0 += 4u) {
    const uint kb = kb0 + tile_in_sg;
    if (kb < nb) {
      const size_t t = size_t(n) * nb + kb;
      // Issue all 3 independent tile loads in parallel (hides DRAM latency!)
      const uint32_t e0    = off_ptr[t];
      const uint32_t c2_16 = *(const device uint32_t*)(code_ptr + t * 32u + sub_lane * 4u);
      const uint4    sm16  = *(const device uint4*)(raw_sm + t * 128u + sub_lane * 16u);
      const device float4* xp = (const device float4*)(x_f32 + size_t(kb) * 128u + sub_lane * 16u);

      const uint32_t is3_16 = (c2_16 & (c2_16 >> 1u)) & 0x55555555u;
      const uint32_t my_cnt = popcount(is3_16);
      uint32_t sc = my_cnt;
      uint32_t v1 = simd_shuffle_up(sc, 1u); if (sub_lane >= 1u) sc += v1;
      uint32_t v2 = simd_shuffle_up(sc, 2u); if (sub_lane >= 2u) sc += v2;
      uint32_t v4 = simd_shuffle_up(sc, 4u); if (sub_lane >= 4u) sc += v4;
      uint32_t esc_idx = e0 + (sc - my_cnt);
      const uint32_t sm_w[4] = { sm16.x, sm16.y, sm16.z, sm16.w };

      HINT_UNROLL
      for (uint g = 0u; g < 4u; ++g) {
        const float4 xv = xp[g];
        const uint32_t sm4 = sm_w[g];
        const uint32_t c8  = (c2_16 >> (g * 8u)) & 0xFFu;
        const uint32_t c0 = (c8 >> 0u) & 3u, c1 = (c8 >> 2u) & 3u, c2v = (c8 >> 4u) & 3u, c3 = (c8 >> 6u) & 3u;
        uint32_t ex0 = (top3_pack >> (c0  * 8u)) & 0xFFu;
        uint32_t ex1 = (top3_pack >> (c1  * 8u)) & 0xFFu;
        uint32_t ex2 = (top3_pack >> (c2v * 8u)) & 0xFFu;
        uint32_t ex3 = (top3_pack >> (c3  * 8u)) & 0xFFu;
        if ((is3_16 >> (g * 8u)) & 0x55u) {
          if (c0  == 3u) ex0 = uint32_t(esc_ptr[esc_idx++]);
          if (c1  == 3u) ex1 = uint32_t(esc_ptr[esc_idx++]);
          if (c2v == 3u) ex2 = uint32_t(esc_ptr[esc_idx++]);
          if (c3  == 3u) ex3 = uint32_t(esc_ptr[esc_idx++]);
        }
        const uint32_t sm0 = (sm4 >>  0u) & 0xFFu;
        const uint32_t sm1 = (sm4 >>  8u) & 0xFFu;
        const uint32_t sm2 = (sm4 >> 16u) & 0xFFu;
        const uint32_t sm3 = (sm4 >> 24u) & 0xFFu;
        acc = metal::fma(xv.x, as_type<float>(((sm0 & 0x80u) << 24u) | (ex0 << 23u) | ((sm0 & 0x7Fu) << 16u)), acc);
        acc = metal::fma(xv.y, as_type<float>(((sm1 & 0x80u) << 24u) | (ex1 << 23u) | ((sm1 & 0x7Fu) << 16u)), acc);
        acc = metal::fma(xv.z, as_type<float>(((sm2 & 0x80u) << 24u) | (ex2 << 23u) | ((sm2 & 0x7Fu) << 16u)), acc);
        acc = metal::fma(xv.w, as_type<float>(((sm3 & 0x80u) << 24u) | (ex3 << 23u) | ((sm3 & 0x7Fu) << 16u)), acc);
      }
    }
  }
  const float tot = simd_sum(acc);
  if (lane == 0u) out_y[n] = tot;
}

// 21. Uncompressed BF16 GEMV baseline (16 elems/lane uint4, identical summation order to W7.1!)
[[kernel]] void k_sioq_bf16_gemv_baseline(
    const device float*    x_f32  [[buffer(0)]],
    const device uint16_t* w_bf16 [[buffer(1)]],
    device float*          out_y  [[buffer(2)]],
    constant SioqV09GemmArgs& a   [[buffer(3)]],
    uint3 tgid                    [[threadgroup_position_in_grid]],
    uint  sg                      [[simdgroup_index_in_threadgroup]],
    uint  lane                    [[thread_index_in_simdgroup]]) {
  const uint n = tgid.x * 4u + sg;
  if (n >= a.N) return;
  const uint nb = a.K >> 7u;
  const uint tile_in_sg = lane >> 3u;
  const uint sub_lane   = lane & 7u;
  const device uint16_t* row_w = w_bf16 + size_t(n) * a.K;
  float acc = 0.0f;
  for (uint kb0 = 0u; kb0 < nb; kb0 += 4u) {
    const uint kb = kb0 + tile_in_sg;
    if (kb < nb) {
      const size_t k_off = size_t(kb) * 128u + sub_lane * 16u;
      const device uint32_t* w2 = (const device uint32_t*)(row_w + k_off);
      const device float4*   xp = (const device float4*)(x_f32 + k_off);
      HINT_UNROLL
      for (uint g = 0u; g < 4u; ++g) {
        const float4 xv = xp[g];
        const uint32_t p0 = w2[g * 2u + 0u];
        const uint32_t p1 = w2[g * 2u + 1u];
        acc = metal::fma(xv.x, as_type<float>((p0 & 0xFFFFu) << 16u), acc);
        acc = metal::fma(xv.y, as_type<float>(p0 & 0xFFFF0000u), acc);
        acc = metal::fma(xv.z, as_type<float>((p1 & 0xFFFFu) << 16u), acc);
        acc = metal::fma(xv.w, as_type<float>(p1 & 0xFFFF0000u), acc);
      }
    }
  }
  const float tot = simd_sum(acc);
  if (lane == 0u) out_y[n] = tot;
}

// =========================================================================
// SiOQ v0.9.7 (W3): Multi-Rate Byte-Aligned CPT-I8 Fast Kernels (0-ULP)
//   Native sioq_stripe_pack_32x128 wire format for BOTH prefill & decode:
//     rate_q4 in {8 (2.0b), 10 (2.5b), 12 (3.0b), 14 (3.5b), 16 (4.0b)}
//   Scale modes via a.rate_q4:
//     0 = SIOQ_SCALE_TILE128_FP16        ([N/128, K/128] half)
//     1 = SIOQ_SCALE_TRELLIS_ROW_U4_G128 ([N half super | N * ceil(nb/2) U4])
//     2 = SIOQ_SCALE_TRELLIS_G128_F16    ([N, K/128] half)
//     3 = SIOQ_SCALE_HI_ROW_F16          ([N] half; decode only)
// =========================================================================

template <uint NW>
inline void sioq_v097_load_stripe_words(const device uint32_t* sg_ptr, uint lane, thread uint32_t (&w)[NW]) {
  uint off = 0u;
  HINT_UNROLL
  for (uint s = 0u; s < NW / 4u; ++s) {
    const uint4 v = *(const device uint4*)(sg_ptr + off + lane * 4u);
    w[s * 4u + 0u] = v.x; w[s * 4u + 1u] = v.y;
    w[s * 4u + 2u] = v.z; w[s * 4u + 3u] = v.w;
    off += 128u;
  }
  if constexpr ((NW & 2u) != 0u) {
    const uint2 v = *(const device uint2*)(sg_ptr + off + lane * 2u);
    w[(NW & ~3u) + 0u] = v.x; w[(NW & ~3u) + 1u] = v.y;
    off += 64u;
  }
  if constexpr ((NW & 1u) != 0u) {
    w[NW - 1u] = sg_ptr[off + lane];
  }
}

inline float sioq_v097_trellis_scale_raw(
    const device uint8_t* w_scales_raw,
    uint n_col, uint N, uint kb, uint nb, uint scale_sel) {
  const device half* h_base = (const device half*)w_scales_raw;
  if (scale_sel == 2u) {
    return float(h_base[size_t(n_col) * nb + kb]);
  }
  if (scale_sel == 1u) {
    const float sup = float(h_base[n_col]);
    const uint sub_row_bytes = (nb + 1u) >> 1u;
    const device uint8_t* sub_u4 = w_scales_raw + size_t(N) * 2u;
    const uint8_t by = sub_u4[size_t(n_col) * sub_row_bytes + (kb >> 1u)];
    const uint nib = (kb & 1u) ? (by >> 4u) : (by & 0x0Fu);
    return sup * (float(nib + 1u) * 0.0625f);
  }
  return float(h_base[size_t(n_col >> 7u) * nb + kb]);
}

template <uint NW, uint P0, uint P1, uint P2, uint P3, uint G0>
inline void sioq_v097_unpack_half_k64(
    const thread uint32_t (&w)[NW],
    const threadgroup int8_t (&tg_lut)[64],
    threadgroup char4* tgw4) {
  constexpr uint TOTAL_BITS = NW * 32u;
  constexpr uint STEP4 = P0 + P1 + P2 + P3;
  constexpr uint P[4] = { P0, P1, P2, P3 };
  HINT_UNROLL
  for (uint gd = 0u; gd < 16u; ++gd) {
    uint base_eb = (G0 + gd) * STEP4;
    char4 q4;
    HINT_UNROLL
    for (uint j = 0u; j < 4u; ++j) {
      base_eb += P[j];
      const uint bp = TOTAL_BITS - base_eb;
      const uint wi = bp >> 5u;
      const uint bo = bp & 31u;
      uint val = w[wi] >> bo;
      if (bo > 16u) {
        const uint wi1 = (wi + 1u < NW) ? (wi + 1u) : 0u;
        val |= w[wi1] << (32u - bo);
      }
      q4[j] = tg_lut[sioq_v093_cpt_idx(uint16_t(val & 0xFFFFu))];
    }
    tgw4[gd] = q4;
  }
}

template <uint NW, uint P0, uint P1, uint P2, uint P3>
[[kernel]] void k_sioq_cpt_i8_prefill_blk128_mr(
    const device int8_t*   act_i8       [[buffer(0)]],
    const device float*    act_scale_b  [[buffer(1)]],
    const device uint32_t* w_striped    [[buffer(2)]],
    const device uint8_t*  w_scales_raw [[buffer(3)]],
    device float*          out_C        [[buffer(4)]],
    constant SioqV09GemmArgs& a         [[buffer(5)]],
    uint3 tgid                          [[threadgroup_position_in_grid]],
    uint  sg                            [[simdgroup_index_in_threadgroup]],
    uint  lane                          [[thread_index_in_simdgroup]]) {
  const uint col0 = tgid.x * 64u;
  const uint row0 = tgid.y * 64u;
  if (row0 >= a.M || col0 >= a.N) return;
  const uint live_rows = metal::min(64u, a.M - row0);
  const uint live_cols = metal::min(64u, a.N - col0);

  threadgroup int8_t tg_w[2][64 * 128];
  threadgroup int8_t tg_lut[64];
  threadgroup float  tg_as[2][64];
  threadgroup float  tg_ws[2][64];

  const uint t = sg * 32u + lane;
  if (t < 64u) tg_lut[t] = SIOQ_V093_CPT_LUT_I8[t];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint r_loc  = t >> 1u;
  const uint half_k = t & 1u;
  const uint tm = 32u * (sg >> 1u);
  const uint tn = 32u * (sg & 1u);
  const uint nb = a.K >> 7u;
  const uint scale_sel = a.rate_q4;

  constexpr auto shape_mul = matmul2d_descriptor(32, 32, 128, false, true, false,
                                                 matmul2d_descriptor::mode::multiply);
  matmul2d<shape_mul, execution_simdgroup> op_mul;

  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> a_dev(
      (device int8_t*)act_i8, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten0(tg_w[0], dextents<int32_t, 2>(128, 64));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten1(tg_w[1], dextents<int32_t, 2>(128, 64));

  auto a0 = a_dev.template slice<128, 32>(0, int32_t(row0 + tm));
  auto b0 = b_ten0.template slice<128, 32>(0, int32_t(tn));
  auto blk_acc = op_mul.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a0)>,
      metal::remove_addrspace_t<decltype(b0)>, int32_t>();
  const uint cap = blk_acc.get_capacity();
  float f_acc[32];
  HINT_UNROLL
  for (uint e = 0u; e < cap; ++e) f_acc[e] = 0.0f;

  const uint wr_src = col0 + (r_loc < live_cols ? r_loc : 0u);
  const uint sg_row = wr_src >> 5u;
  const uint w_lane = wr_src & 31u;
  constexpr uint SG_WORDS = NW * 32u;
  const device uint32_t* sg_base = w_striped + size_t(sg_row) * nb * SG_WORDS;

  for (uint kb = 0u; kb < nb; ++kb) {
    const uint ping = kb & 1u;
    uint32_t w[NW];
    sioq_v097_load_stripe_words<NW>(sg_base + size_t(kb) * SG_WORDS, w_lane, w);
    threadgroup char4* tgw4 = (threadgroup char4*)(tg_w[ping] + r_loc * 128u + half_k * 64u);
    if (half_k == 0u) {
      sioq_v097_unpack_half_k64<NW, P0, P1, P2, P3, 0u>(w, tg_lut, tgw4);
    } else {
      sioq_v097_unpack_half_k64<NW, P0, P1, P2, P3, 16u>(w, tg_lut, tgw4);
    }

    if (t < 64u) {
      tg_as[ping][t] = (t < live_rows) ? act_scale_b[size_t(row0 + t) * nb + kb] : 0.0f;
    } else {
      const uint nc = t - 64u;
      tg_ws[ping][nc] = (nc < live_cols) ? sioq_v097_trellis_scale_raw(w_scales_raw, col0 + nc, a.N, kb, nb, scale_sel) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto a_sl = a_dev.template slice<128, 32>(int32_t(kb * 128u), int32_t(row0 + tm));
    if (ping == 0u) {
      auto b_sl = b_ten0.template slice<128, 32>(0, int32_t(tn));
      op_mul.run(a_sl, b_sl, blk_acc);
    } else {
      auto b_sl = b_ten1.template slice<128, 32>(0, int32_t(tn));
      op_mul.run(a_sl, b_sl, blk_acc);
    }

    HINT_UNROLL
    for (uint e = 0u; e < cap; ++e) {
      const auto idx = blk_acc.get_multidimensional_index(e);
      const uint cc = tn + uint(idx[0]);
      const uint rr = tm + uint(idx[1]);
      if (cc < live_cols && rr < live_rows) {
        f_acc[e] += (float(blk_acc[e]) * tg_as[ping][rr]) * tg_ws[ping][cc];
      }
    }
  }

  HINT_UNROLL
  for (uint e = 0u; e < cap; ++e) {
    const auto idx = blk_acc.get_multidimensional_index(e);
    const uint cc = tn + uint(idx[0]);
    const uint rr = tm + uint(idx[1]);
    if (cc < live_cols && rr < live_rows) {
      out_C[size_t(row0 + rr) * a.N + (col0 + cc)] = f_acc[e];
    }
  }
}

template <uint NW, uint P0, uint P1, uint P2, uint P3>
[[kernel]] void k_sioq_cpt_i8_decode_stripe32_mr(
    const device int8_t*   act_i8       [[buffer(0)]],
    const device float*    act_scale    [[buffer(1)]],
    const device uint32_t* w_striped    [[buffer(2)]],
    const device uint8_t*  w_scales_raw [[buffer(3)]],
    device float*          out_y        [[buffer(4)]],
    constant SioqV09GemmArgs& a         [[buffer(5)]],
    uint3 tgid                          [[threadgroup_position_in_grid]],
    uint  sg                            [[simdgroup_index_in_threadgroup]],
    uint  lane                          [[thread_index_in_simdgroup]]) {
  const uint sg_row = tgid.x;
  const uint n = sg_row * 32u + lane;
  const uint nb = a.K >> 7u;
  constexpr uint SG_WORDS = NW * 32u;
  constexpr uint TOTAL_BITS = NW * 32u;
  constexpr uint STEP4 = P0 + P1 + P2 + P3;
  constexpr uint P[4] = { P0, P1, P2, P3 };
  const uint scale_sel = a.rate_q4;
  const device uint32_t* sg_base = w_striped + size_t(sg_row) * nb * SG_WORDS;

  float f_acc = 0.0f;
  int32_t i_acc = 0;
  for (uint b = sg; b < nb; b += 8u) {
    uint32_t w[NW];
    sioq_v097_load_stripe_words<NW>(sg_base + size_t(b) * SG_WORDS, lane, w);
    const device char4* ab4 = (const device char4*)(act_i8 + size_t(b) * 128u);
    int32_t blk_acc = 0;

    HINT_UNROLL
    for (uint g = 0u; g < 32u; ++g) {
      const char4 av = ab4[g];
      uint base_eb = g * STEP4;
      int wv[4];
      HINT_UNROLL
      for (uint j = 0u; j < 4u; ++j) {
        base_eb += P[j];
        const uint bp = TOTAL_BITS - base_eb;
        const uint wi = bp >> 5u;
        const uint bo = bp & 31u;
        uint val = w[wi] >> bo;
        if (bo > 16u) {
          const uint wi1 = (wi + 1u < NW) ? (wi + 1u) : 0u;
          val |= w[wi1] << (32u - bo);
        }
        wv[j] = int(SIOQ_V093_CPT_LUT_I8[sioq_v093_cpt_idx(uint16_t(val & 0xFFFFu))]);
      }
      blk_acc += int32_t(av.x) * wv[0] + int32_t(av.y) * wv[1] + int32_t(av.z) * wv[2] + int32_t(av.w) * wv[3];
    }

    if (scale_sel == 3u) {
      i_acc += blk_acc;
    } else if (n < a.N) {
      const float ws = sioq_v097_trellis_scale_raw(w_scales_raw, n, a.N, b, nb, scale_sel);
      f_acc += float(blk_acc) * ws;
    }
  }

  if (scale_sel == 3u) {
    threadgroup int32_t tg_p32[8][32];
    tg_p32[sg][lane] = i_acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && n < a.N) {
      int32_t sum = tg_p32[0][lane] + tg_p32[1][lane] + tg_p32[2][lane] + tg_p32[3][lane]
                  + tg_p32[4][lane] + tg_p32[5][lane] + tg_p32[6][lane] + tg_p32[7][lane];
      out_y[n] = (float(sum) * act_scale[0]) * float(((const device half*)w_scales_raw)[n]);
    }
  } else {
    threadgroup float tg_pf[8][32];
    tg_pf[sg][lane] = f_acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && n < a.N) {
      float sum = ((tg_pf[0][lane] + tg_pf[1][lane]) + (tg_pf[2][lane] + tg_pf[3][lane]))
                + ((tg_pf[4][lane] + tg_pf[5][lane]) + (tg_pf[6][lane] + tg_pf[7][lane]));
      out_y[n] = sum * act_scale[0];
    }
  }
}

template [[host_name("k_sioq_cpt_i8_prefill_blk128_r8")]]  [[kernel]] void k_sioq_cpt_i8_prefill_blk128_mr< 8u, 2u, 2u, 2u, 2u>(const device int8_t*, const device float*, const device uint32_t*, const device uint8_t*, device float*, constant SioqV09GemmArgs&, uint3, uint, uint);
template [[host_name("k_sioq_cpt_i8_prefill_blk128_r10")]] [[kernel]] void k_sioq_cpt_i8_prefill_blk128_mr<10u, 2u, 3u, 2u, 3u>(const device int8_t*, const device float*, const device uint32_t*, const device uint8_t*, device float*, constant SioqV09GemmArgs&, uint3, uint, uint);
template [[host_name("k_sioq_cpt_i8_prefill_blk128_r12")]] [[kernel]] void k_sioq_cpt_i8_prefill_blk128_mr<12u, 3u, 3u, 3u, 3u>(const device int8_t*, const device float*, const device uint32_t*, const device uint8_t*, device float*, constant SioqV09GemmArgs&, uint3, uint, uint);
template [[host_name("k_sioq_cpt_i8_prefill_blk128_r14")]] [[kernel]] void k_sioq_cpt_i8_prefill_blk128_mr<14u, 3u, 4u, 3u, 4u>(const device int8_t*, const device float*, const device uint32_t*, const device uint8_t*, device float*, constant SioqV09GemmArgs&, uint3, uint, uint);
template [[host_name("k_sioq_cpt_i8_prefill_blk128_r16")]] [[kernel]] void k_sioq_cpt_i8_prefill_blk128_mr<16u, 4u, 4u, 4u, 4u>(const device int8_t*, const device float*, const device uint32_t*, const device uint8_t*, device float*, constant SioqV09GemmArgs&, uint3, uint, uint);

template [[host_name("k_sioq_cpt_i8_decode_stripe32_r8")]]  [[kernel]] void k_sioq_cpt_i8_decode_stripe32_mr< 8u, 2u, 2u, 2u, 2u>(const device int8_t*, const device float*, const device uint32_t*, const device uint8_t*, device float*, constant SioqV09GemmArgs&, uint3, uint, uint);
template [[host_name("k_sioq_cpt_i8_decode_stripe32_r10")]] [[kernel]] void k_sioq_cpt_i8_decode_stripe32_mr<10u, 2u, 3u, 2u, 3u>(const device int8_t*, const device float*, const device uint32_t*, const device uint8_t*, device float*, constant SioqV09GemmArgs&, uint3, uint, uint);
template [[host_name("k_sioq_cpt_i8_decode_stripe32_r12")]] [[kernel]] void k_sioq_cpt_i8_decode_stripe32_mr<12u, 3u, 3u, 3u, 3u>(const device int8_t*, const device float*, const device uint32_t*, const device uint8_t*, device float*, constant SioqV09GemmArgs&, uint3, uint, uint);
template [[host_name("k_sioq_cpt_i8_decode_stripe32_r14")]] [[kernel]] void k_sioq_cpt_i8_decode_stripe32_mr<14u, 3u, 4u, 3u, 4u>(const device int8_t*, const device float*, const device uint32_t*, const device uint8_t*, device float*, constant SioqV09GemmArgs&, uint3, uint, uint);
template [[host_name("k_sioq_cpt_i8_decode_stripe32_r16")]] [[kernel]] void k_sioq_cpt_i8_decode_stripe32_mr<16u, 4u, 4u, 4u, 4u>(const device int8_t*, const device float*, const device uint32_t*, const device uint8_t*, device float*, constant SioqV09GemmArgs&, uint3, uint, uint);

/* =========================================================================
 * SiOQ v0.9.7 CVQ W4: Activation-Folded Sparse ReLU^2 down_proj Row-Compacting
 *                     CPT-I8 Trellis Kernel (Metal NAX / SIMD, 0-ULP Class A)
 * -------------------------------------------------------------------------
 * Neuron-major W_down_T [inter x hidden] (a.N = hidden, a.K = inter, a.M = M).
 *   - a.rate_q4 bit 0: 1 = SIOQ_TFLAG_ROW_CONTIG_RING, 0 = stripe32
 *   - a.rate_q4 bit 1: 1 = apply ReLU^2(x) = max(x,0)^2, 0 = pre-ReLU^2 act
 * Stage 1: Deterministic ascending active-row scan + per-neuron scale fold + INT8 quant
 * Stage 2: Compacted 32-active-row CPT-I8 ring128 decode into transposed tg_w_T[128][32]
 * Stage 3: Dense INT8xINT8->INT32 char4 accumulate (0-ULP bit-exact vs dense CPU ref)
 * ========================================================================= */
template <uint NW, uint P0, uint P1, uint P2, uint P3>
[[kernel]] void k_sioq_cpt_i8_sparse_down_nax(
    const device float*    pre_act          [[buffer(0)]],
    const device uint32_t* w_codes          [[buffer(1)]],
    const device half*     neuron_scale_f16 [[buffer(2)]],
    device float*          out_y            [[buffer(3)]],
    constant SioqV09GemmArgs& a             [[buffer(4)]],
    uint3 tgid                              [[threadgroup_position_in_grid]],
    uint  sg                                [[simdgroup_index_in_threadgroup]],
    uint  lane                              [[thread_index_in_simdgroup]]) {
  const uint kb = tgid.x;
  const uint m  = tgid.y;
  const uint H  = a.N;
  const uint I  = a.K;
  const uint nb = H >> 7u;
  if (m >= a.M || kb >= nb) return;

  const uint t = sg * 32u + lane;
  const bool row_contig  = (a.rate_q4 & 1u) != 0u;
  const bool apply_relu2 = (a.rate_q4 & 2u) != 0u;
  constexpr uint TOTAL_BITS = NW * 32u;
  constexpr uint STEP4 = P0 + P1 + P2 + P3;
  constexpr uint P[4] = { P0, P1, P2, P3 };
  constexpr uint SG_WORDS = NW * 32u;

  threadgroup int8_t   tg_lut[64];
  threadgroup float    tg_max[128];
  threadgroup uint32_t tg_act_idx[160];
  threadgroup int8_t   tg_act_q[160];
  threadgroup uint32_t tg_sg_cnt[4];
  threadgroup int8_t   tg_w_T[128][32];

  if (t < 64u) tg_lut[t] = SIOQ_V093_CPT_LUT_I8[t];

  const device float* xrow = pre_act + size_t(m) * I;

  /* Pass 1: Parallel per-token amax over activation-folded active neurons */
  float local_max = 0.0f;
  for (uint i = t; i < I; i += 128u) {
    const float raw = xrow[i];
    if (raw > 0.0f) {
      const float av = apply_relu2 ? (raw * raw) : raw;
      if (av > 0.0f) {
        const float v = metal::fabs(av * float(neuron_scale_f16[i]));
        if (v > local_max) local_max = v;
      }
    }
  }
  tg_max[t] = local_max;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint stride = 64u; stride > 0u; stride >>= 1u) {
    if (t < stride && tg_max[t + stride] > tg_max[t]) {
      tg_max[t] = tg_max[t + stride];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float amax = tg_max[0];
  if (!(amax > 1e-12f)) {
    out_y[size_t(m) * H + kb * 128u + t] = 0.0f;
    return;
  }

  const float a_scale = amax / 127.0f;
  const float inv_sc  = 127.0f / amax;
  int32_t acc_i32 = 0;

  /* Pass 2: 128-thread parallel SIMD prefix-sum compaction (deterministic ascending order) */
  uint cursor = 0u;
  uint n_pend = 0u;
  while (cursor < I || n_pend > 0u) {
    while (n_pend < 32u && cursor < I) {
      const uint i = cursor + t;
      bool is_act = false;
      int8_t qv = 0;
      if (i < I) {
        const float raw = xrow[i];
        if (raw > 0.0f) {
          const float av = apply_relu2 ? (raw * raw) : raw;
          if (av > 0.0f) {
            is_act = true;
            const float v = av * float(neuron_scale_f16[i]);
            qv = int8_t(metal::clamp(metal::rint(v * inv_sc), -127.0f, 127.0f));
          }
        }
      }
      const uint f_u = is_act ? 1u : 0u;
      const uint lane_off = simd_prefix_exclusive_sum(f_u);
      const uint sg_tot   = simd_sum(f_u);
      if (lane == 0u) tg_sg_cnt[sg] = sg_tot;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      uint sg_base = 0u;
      for (uint s = 0u; s < sg; ++s) sg_base += tg_sg_cnt[s];
      const uint chunk_tot = tg_sg_cnt[0] + tg_sg_cnt[1] + tg_sg_cnt[2] + tg_sg_cnt[3];
      if (is_act) {
        const uint dst = n_pend + sg_base + lane_off;
        tg_act_idx[dst] = i;
        tg_act_q[dst]   = qv;
      }
      n_pend += chunk_tot;
      cursor += 128u;
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (n_pend == 0u) break;

    uint consumed = 0u;
    while (consumed < n_pend && (n_pend - consumed >= 32u || cursor >= I)) {
      const uint n_buf = metal::min(32u, n_pend - consumed);

      /* Compacted parallel decode: 4 threads per active row (each unpacks 32 weights) */
      const uint u_row = t >> 2u;
      const uint q_blk = t & 3u;
      if (u_row < n_buf) {
        const uint row = tg_act_idx[consumed + u_row];
        uint32_t w[NW];
        if (row_contig) {
          const device uint32_t* rp = w_codes + (size_t(row) * nb + kb) * NW;
          HINT_UNROLL
          for (uint k = 0u; k < NW; ++k) w[k] = rp[k];
        } else {
          const uint sg_row = row >> 5u;
          const uint w_lane = row & 31u;
          sioq_v097_load_stripe_words<NW>(w_codes + (size_t(sg_row) * nb + kb) * SG_WORDS, w_lane, w);
        }
        const uint g0 = q_blk * 8u;
        HINT_UNROLL
        for (uint gd = 0u; gd < 8u; ++gd) {
          uint base_eb = (g0 + gd) * STEP4;
          const uint h0 = (g0 + gd) * 4u;
          HINT_UNROLL
          for (uint j = 0u; j < 4u; ++j) {
            base_eb += P[j];
            const uint bp = TOTAL_BITS - base_eb;
            const uint wi = bp >> 5u;
            const uint bo = bp & 31u;
            uint val = w[wi] >> bo;
            if (bo > 16u) {
              const uint wi1 = (wi + 1u < NW) ? (wi + 1u) : 0u;
              val |= w[wi1] << (32u - bo);
            }
            tg_w_T[h0 + j][u_row] = tg_lut[sioq_v093_cpt_idx(uint16_t(val & 0xFFFFu))];
          }
        }
      } else {
        const uint h0 = q_blk * 32u;
        HINT_UNROLL
        for (uint j = 0u; j < 32u; ++j) tg_w_T[h0 + j][u_row] = 0;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      /* Dense INT8xINT8->INT32 accumulation for hidden channel h = kb*128 + t */
      const threadgroup char4* wq4 = (const threadgroup char4*)tg_w_T[t];
      HINT_UNROLL
      for (uint g = 0u; g < 8u; ++g) {
        const uint u0 = g * 4u;
        const int32_t a0 = (u0 + 0u < n_buf) ? int32_t(tg_act_q[consumed + u0 + 0u]) : 0;
        const int32_t a1 = (u0 + 1u < n_buf) ? int32_t(tg_act_q[consumed + u0 + 1u]) : 0;
        const int32_t a2 = (u0 + 2u < n_buf) ? int32_t(tg_act_q[consumed + u0 + 2u]) : 0;
        const int32_t a3 = (u0 + 3u < n_buf) ? int32_t(tg_act_q[consumed + u0 + 3u]) : 0;
        const char4 wv = wq4[g];
        acc_i32 += a0 * int32_t(wv.x) + a1 * int32_t(wv.y)
                 + a2 * int32_t(wv.z) + a3 * int32_t(wv.w);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      consumed += n_buf;
    }
    const uint rem = n_pend - consumed;
    if (rem > 0u) {
      if (t < rem) {
        tg_act_idx[t] = tg_act_idx[consumed + t];
        tg_act_q[t]   = tg_act_q[consumed + t];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    n_pend = rem;
  }

  out_y[size_t(m) * H + kb * 128u + t] = float(acc_i32) * a_scale;
}

template [[host_name("k_sioq_cpt_i8_sparse_down_nax_r8")]]  [[kernel]] void k_sioq_cpt_i8_sparse_down_nax< 8u, 2u, 2u, 2u, 2u>(const device float*, const device uint32_t*, const device half*, device float*, constant SioqV09GemmArgs&, uint3, uint, uint);
template [[host_name("k_sioq_cpt_i8_sparse_down_nax_r10")]] [[kernel]] void k_sioq_cpt_i8_sparse_down_nax<10u, 2u, 3u, 2u, 3u>(const device float*, const device uint32_t*, const device half*, device float*, constant SioqV09GemmArgs&, uint3, uint, uint);
template [[host_name("k_sioq_cpt_i8_sparse_down_nax_r12")]] [[kernel]] void k_sioq_cpt_i8_sparse_down_nax<12u, 3u, 3u, 3u, 3u>(const device float*, const device uint32_t*, const device half*, device float*, constant SioqV09GemmArgs&, uint3, uint, uint);
template [[host_name("k_sioq_cpt_i8_sparse_down_nax_r14")]] [[kernel]] void k_sioq_cpt_i8_sparse_down_nax<14u, 3u, 4u, 3u, 4u>(const device float*, const device uint32_t*, const device half*, device float*, constant SioqV09GemmArgs&, uint3, uint, uint);
template [[host_name("k_sioq_cpt_i8_sparse_down_nax_r16")]] [[kernel]] void k_sioq_cpt_i8_sparse_down_nax<16u, 4u, 4u, 4u, 4u>(const device float*, const device uint32_t*, const device half*, device float*, constant SioqV09GemmArgs&, uint3, uint, uint);
