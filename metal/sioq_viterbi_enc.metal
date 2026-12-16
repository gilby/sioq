// ============================================================================
// SIOQ v5 GPU 12-Bit TG-Resident Viterbi Trellis Encoder Pipeline (Metal 4.1)
// ----------------------------------------------------------------------------
// Three composable GPU kernels for full-speed M5 Ultra checkpoint conversion:
//   1. sioq_fwht128_2d_tile_gpu : Exact 2D FWHT-128 (H_128 D_L W D_R H_128) +
//                                 per-128x128 tile RMS scale (fp16 + fp32),
//                                 emitting vectors directly in super-group order.
//   2. sioq_viterbi_encode_12b  : 12-bit TG-resident Viterbi encoder with 4-bit
//                                 nibble-packed backpointers (2x-8x less scratch
//                                 DRAM), per-step min-shift FP16 precision lock,
//                                 unrolled K=4/8/16 paths, and exact interior-
//                                 seam 2-pass closed ring128 (100% closed rings,
//                                 >= 17.0 dB @ 3.00b, >= 22.0 dB @ 4.00b).
//   3. sioq_pack_stripes_gpu    : Interleaves [num_groups, 32, nw] lane words
//                                 into coalesced uint4/uint2/uint 32-lane stripes
//                                 matching sioq_stripe_pack_32x128 bit-for-bit,
//                                 plus optional open_seeds permutation & GPU SNR.
// ============================================================================

#include "sioq_common.h"

// ============================================================================
// Procedural Codebook Helpers (POP25 & CPT-I8)
// ============================================================================

constant char SIOQ_VENC_CPT_LUT_I8[64] = {
    -120, -105, -95, -88, -82, -77, -72, -68,
     -64,  -60, -57, -54, -51, -48, -45, -42,
     -39,  -36, -34, -31, -29, -26, -24, -21,
     -19,  -16, -13, -11,  -8,  -6,  -3,   0,
       3,    6,   8,  11,  13,  16,  19,  21,
      24,   26,  29,  31,  34,  36,  39,  42,
      45,   48,  51,  54,  57,  60,  64,  68,
      72,   77,  82,  88,  95, 105, 120,   0
};

inline char sioq_venc_cpt_eval_i8(ushort state16) {
    const uint u1 = (uint(state16) * 0x9E3779B1u + 0x243F6A88u) >> 27u;
    const uint u2 = (uint(state16) * 0x85EBCA77u + 0xB7E15162u) >> 27u;
    return SIOQ_VENC_CPT_LUT_I8[u1 + u2];
}

inline half sioq_eval_codebook_12b(uint s12, uint codebook) {
    const ushort s16 = ushort(s12 << 4u);
    if (codebook == 1u) return half(float(sioq_venc_cpt_eval_i8(s16)));
    return sioq_pop25_to_half(s16);
}

inline half sioq_eval_codebook_16b(uint s16, uint codebook) {
    if (codebook == 1u) return half(float(sioq_venc_cpt_eval_i8(ushort(s16))));
    return sioq_pop25_to_half(ushort(s16));
}

inline float sioq_eval_codebook_f32(uint st, uint state_bits, uint codebook) {
    const ushort s16 = (state_bits == 16u) ? ushort(st) : ushort(st << 4u);
    if (codebook == 1u) return float(sioq_venc_cpt_eval_i8(s16));
    return float(sioq_pop25_eval_i8(s16));
}

inline uint sioq_read_window_ring(const thread uint* wd, uint nw, uint bit_pos, uint state_bits) {
    const uint widx = bit_pos >> 5u;
    const uint boff = bit_pos & 31u;
    uint val = wd[widx] >> boff;
    if (boff + state_bits > 32u) {
        const uint w1 = wd[(widx + 1u < nw) ? (widx + 1u) : 0u];
        val |= w1 << (32u - boff);
    }
    return val & ((1u << state_bits) - 1u);
}

// ============================================================================
// 1. Exact 2D FWHT-128 + Per-Tile RMS Scale Kernel (1 TG per 128x128 tile)
//    Matches src/core/sioq_math.c:sioq_fwht128_2d_forward() bit-closely!
//    Grid: (cols / 128, rows / 128, 1), Threads/TG: (128, 1, 1)
// ============================================================================

struct SioqFwht2dParams {
    uint  rows;        // Chunk rows (multiple of 128)
    uint  cols;        // Matrix cols (multiple of 128)
    uint  row_offset;  // Global row offset into signs_left (multiple of 128)
    float scale_mult;  // Multiplier applied to tile RMS (e.g. opt_mult / cb_rms)
};

kernel void sioq_fwht128_2d_tile_gpu(
    device const float*       W_in            [[buffer(0)]], // [rows, cols] row-major
    device const float*       signs_left      [[buffer(1)]], // [global_rows]
    device const float*       signs_right     [[buffer(2)]], // [cols]
    device float*             W_rot_vecs      [[buffer(3)]], // [num_groups * 32, 128]
    device ushort*            tile_scales_f16 [[buffer(4)]], // [tr_count * tc_count]
    device float*             vec_scales_f32  [[buffer(5)]], // [num_groups * 32]
    constant SioqFwht2dParams& params         [[buffer(6)]],
    uint2                     tgid            [[threadgroup_position_in_grid]],
    uint                      tid             [[thread_index_in_threadgroup]],
    uint                      sgi             [[simdgroup_index_in_threadgroup]],
    uint                      lane            [[thread_index_in_simdgroup]])
{
    const uint tc = tgid.x;
    const uint tr = tgid.y;
    const uint tc_count = params.cols >> 7u;
    const uint tr_count = params.rows >> 7u;
    if (tc >= tc_count || tr >= tr_count) {
        return;
    }

    // 17.9 KiB TG SRAM (stride 33 eliminates shared-memory bank conflicts on col access)
    threadgroup float tg_strip[128][33];
    threadgroup float tg_sL[128];
    threadgroup float tg_sR[128];
    threadgroup float tg_red[4];

    tg_sL[tid] = signs_left[params.row_offset + tr * 128u + tid];
    tg_sR[tid] = signs_right[tc * 128u + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 1: Row-wise D_R * H_128 across all 128 rows of this tile
    // Stored directly into this tile's 4 super-groups in W_rot_vecs.
    const float4 sr4 = float4(tg_sR[lane * 4u + 0u],
                              tg_sR[lane * 4u + 1u],
                              tg_sR[lane * 4u + 2u],
                              tg_sR[lane * 4u + 3u]);

    for (uint r = sgi; r < 128u; r += 4u) {
        const ulong src_off = ulong(tr * 128u + r) * ulong(params.cols) + ulong(tc * 128u);
        const float4 w4 = ((device const float4*)(W_in + src_off))[lane];
        const float4 rot_r = sioq_simd_fwht128(w4 * sr4, lane);

        const uint sg_idx  = (tr * 4u + (r >> 5u)) * tc_count + tc;
        const uint vec_idx = sg_idx * 32u + (r & 31u);
        ((device float4*)(W_rot_vecs + ulong(vec_idx) * 128ul))[lane] = rot_r;
    }

    // Synchronize this TG's disjoint 128x128 slice of W_rot_vecs before column pass
    threadgroup_barrier(mem_flags::mem_device);

    // Step 2: Column-wise D_L * H_128 in 4 coalesced 128x32 strips + sum-of-squares
    const uint r0 = lane * 4u;
    const float4 sl4 = float4(tg_sL[r0 + 0u],
                              tg_sL[r0 + 1u],
                              tg_sL[r0 + 2u],
                              tg_sL[r0 + 3u]);
    float local_sum_sq = 0.0f;

    for (uint c_blk = 0u; c_blk < 128u; c_blk += 32u) {
        // Coalesced load of 128x32 strip from W_rot_vecs into TG SRAM
        for (uint r = sgi; r < 128u; r += 4u) {
            const uint sg_idx  = (tr * 4u + (r >> 5u)) * tc_count + tc;
            const uint vec_idx = sg_idx * 32u + (r & 31u);
            tg_strip[r][lane] = W_rot_vecs[ulong(vec_idx) * 128ul + ulong(c_blk + lane)];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4 simdgroups transform 32 columns (8 columns per simdgroup)
        for (uint c = sgi; c < 32u; c += 4u) {
            const float4 col4 = float4(tg_strip[r0 + 0u][c],
                                       tg_strip[r0 + 1u][c],
                                       tg_strip[r0 + 2u][c],
                                       tg_strip[r0 + 3u][c]);
            const float4 rot_c = sioq_simd_fwht128(col4 * sl4, lane);
            local_sum_sq += dot(rot_c, rot_c);
            tg_strip[r0 + 0u][c] = rot_c.x;
            tg_strip[r0 + 1u][c] = rot_c.y;
            tg_strip[r0 + 2u][c] = rot_c.z;
            tg_strip[r0 + 3u][c] = rot_c.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Coalesced store of rotated 128x32 strip back to W_rot_vecs
        for (uint r = sgi; r < 128u; r += 4u) {
            const uint sg_idx  = (tr * 4u + (r >> 5u)) * tc_count + tc;
            const uint vec_idx = sg_idx * 32u + (r & 31u);
            W_rot_vecs[ulong(vec_idx) * 128ul + ulong(c_blk + lane)] = tg_strip[r][lane];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Step 3: Compute exact fp16-quantized tile RMS scale and broadcast fp32 value to all 128 vecs
    const float sg_sq = simd_sum(local_sum_sq);
    if (lane == 0u) {
        tg_red[sgi] = sg_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float total_sq = (tg_red[0] + tg_red[1]) + (tg_red[2] + tg_red[3]);
    const float rms = sqrt(total_sq * (1.0f / 16384.0f));
    const half  sc_h = half(rms * params.scale_mult);
    const float sc_f = float(sc_h);

    if (tid == 0u) {
        tile_scales_f16[tr * tc_count + tc] = as_type<ushort>(sc_h);
    }
    const uint out_sg_idx  = (tr * 4u + (tid >> 5u)) * tc_count + tc;
    const uint out_vec_idx = out_sg_idx * 32u + (tid & 31u);
    vec_scales_f32[out_vec_idx] = sc_f;
}

// ============================================================================
// 2. Optimized 12-Bit TG-Resident Viterbi Encoder (Nibble-Packed Backpointers)
//    - 128 threads/TG, 1 TG per 128-weight vector
//    - 4-bit nibble backpointers (2 bases/byte, coalesced 128B writes):
//      bp_stride = 128 B (4.00b), 256 B (3.00-3.50b), 512 B (2.00-2.75b)
//    - Per-step min-shift keeps half DP costs near 0.0 (high precision, 0 overflow)
//    - Unrolled K=8 (rate_q4=12) & K=16 (rate_q4=16) & K=4 (rate_q4=8)
//    - Interior-seam 2-pass closed ring128 (Pass 0: t=64..127,0..63 -> s_at_0;
//      Pass 1: pinned at s_at_0 -> 100% closed rings, full open-chain SNR!)
// ============================================================================

struct SioqViterbiEncParams {
    uint num_vecs;      // Number of 128-weight vectors to encode
    uint rate_q4;       // Quarter-step rate in {8,9,10,11,12,13,14,16}
    uint open_chain;    // 0 = 2-pass exact closed ring128; 1 = 1-pass open_seg
    uint codebook;      // 8 = SIOQ_CB_POP25
};

inline void sioq_viterbi_rate_pat(uint rate_q4, thread uint pat[4]) {
    switch (rate_q4) {
        case  8u: pat[0] = 2u; pat[1] = 2u; pat[2] = 2u; pat[3] = 2u; break;
        case  9u: pat[0] = 2u; pat[1] = 2u; pat[2] = 2u; pat[3] = 3u; break;
        case 10u: pat[0] = 2u; pat[1] = 3u; pat[2] = 2u; pat[3] = 3u; break;
        case 11u: pat[0] = 2u; pat[1] = 3u; pat[2] = 3u; pat[3] = 3u; break;
        case 12u: pat[0] = 3u; pat[1] = 3u; pat[2] = 3u; pat[3] = 3u; break;
        case 13u: pat[0] = 3u; pat[1] = 3u; pat[2] = 3u; pat[3] = 4u; break;
        case 14u: pat[0] = 3u; pat[1] = 4u; pat[2] = 3u; pat[3] = 4u; break;
        default:  pat[0] = 4u; pat[1] = 4u; pat[2] = 4u; pat[3] = 4u; break;
    }
}

// Specialized unrolled Viterbi step for k=2 (K=4, M=1024, 4 pairs/thread),
// k=3 (K=8, M=512, 2 pairs/thread), and k=4 (K=16, M=256, 1 pair/thread).
template <uint K_BITS>
inline float sioq_viterbi_step_unrolled(
    const threadgroup half*  cost_cur,
    threadgroup half*        cost_nxt,
    const threadgroup half*  tg_lut,
    device uchar*            bp_row,
    float                    wn,
    float                    step_shift,
    bool                     write_bp,
    uint                     tid)
{
    constexpr uint K = 1u << K_BITS;
    constexpr uint M = 4096u >> K_BITS;
    constexpr uint M_HALF = M >> 1u;
    constexpr uint PAIRS_PER_T = M_HALF >> 7u; // 4 (k=2), 2 (k=3), 1 (k=4)
    constexpr uint VEC4_PER_BASE = K >> 2u;    // 1 (k=2), 2 (k=3), 4 (k=4)

    const threadgroup half2* cur2 = (const threadgroup half2*)cost_cur;
    const threadgroup half4* lut4 = (const threadgroup half4*)tg_lut;
    threadgroup half4*       nxt4 = (threadgroup half4*)cost_nxt;

    const float4 wn4 = float4(wn);
    float my_min = 60000.0f;

    #pragma unroll
    for (uint p = 0u; p < PAIRS_PER_T; ++p) {
        const uint byte_idx = p * 128u + tid;
        const half2 c0 = cur2[byte_idx];
        float b0 = float(c0.x);
        float b1 = float(c0.y);
        uint hi0 = 0u;
        uint hi1 = 0u;

        #pragma unroll
        for (uint hi = 1u; hi < K; ++hi) {
            const half2 vc = cur2[byte_idx + hi * M_HALF];
            const float v0 = float(vc.x);
            const float v1 = float(vc.y);
            if (v0 < b0) { b0 = v0; hi0 = hi; }
            if (v1 < b1) { b1 = v1; hi1 = hi; }
        }

        if (write_bp) {
            bp_row[byte_idx] = uchar(hi0 | (hi1 << 4u));
        }

        // Shift finite costs down by step_shift so half precision stays tight near 0.0;
        // unreachable sentinel (60000.0h) stays >= 50000.0f so closed rings never leak!
        const bool ok0 = (b0 < 50000.0f);
        const bool ok1 = (b1 < 50000.0f);
        const float bc0 = ok0 ? max(0.0f, b0 - step_shift) : 60000.0f;
        const float bc1 = ok1 ? max(0.0f, b1 - step_shift) : 60000.0f;

        const uint out4_base0 = (byte_idx << 1u) * VEC4_PER_BASE;
        const uint out4_base1 = out4_base0 + VEC4_PER_BASE;

        if (ok0) {
            const float4 vbc0 = float4(bc0);
            #pragma unroll
            for (uint q = 0u; q < VEC4_PER_BASE; ++q) {
                const float4 d = wn4 - float4(lut4[out4_base0 + q]);
                const float4 c = min(float4(49000.0f), fma(d, d, vbc0));
                nxt4[out4_base0 + q] = half4(c);
                my_min = min(my_min, min(min(c.x, c.y), min(c.z, c.w)));
            }
        } else {
            #pragma unroll
            for (uint q = 0u; q < VEC4_PER_BASE; ++q) {
                nxt4[out4_base0 + q] = half4(60000.0h);
            }
        }

        if (ok1) {
            const float4 vbc1 = float4(bc1);
            #pragma unroll
            for (uint q = 0u; q < VEC4_PER_BASE; ++q) {
                const float4 d = wn4 - float4(lut4[out4_base1 + q]);
                const float4 c = min(float4(49000.0f), fma(d, d, vbc1));
                nxt4[out4_base1 + q] = half4(c);
                my_min = min(my_min, min(min(c.x, c.y), min(c.z, c.w)));
            }
        } else {
            #pragma unroll
            for (uint q = 0u; q < VEC4_PER_BASE; ++q) {
                nxt4[out4_base1 + q] = half4(60000.0h);
            }
        }
    }

    return my_min;
}

kernel void sioq_viterbi_encode_12b(
    device const float*          W_in       [[buffer(0)]],  // [num_vecs, 128]
    device const float*          scales     [[buffer(1)]],  // [num_vecs]
    device uint*                 words_out  [[buffer(2)]],  // [num_vecs, rate_q4]
    device ushort*               seeds_out  [[buffer(3)]],  // [num_vecs]
    device uchar*                bp_scratch [[buffer(4)]],  // [num_vecs, 128 * bp_stride]
    constant SioqViterbiEncParams& params   [[buffer(5)]],
    uint                         tgid       [[threadgroup_position_in_grid]],
    uint                         tid        [[thread_index_in_threadgroup]],
    uint                         sgi        [[simdgroup_index_in_threadgroup]],
    uint                         lane       [[thread_index_in_simdgroup]])
{
    if (tgid >= params.num_vecs) {
        return;
    }

    // 25.5 KiB TG SRAM total (fits cleanly under 32 KiB Apple Silicon TG limit)
    threadgroup half  tg_lut[4096];
    threadgroup half  tg_cost[2][4096];
    threadgroup float tg_w[128];
    threadgroup float tg_min_val[128];
    threadgroup uint  tg_min_idx[128];
    threadgroup float tg_sg_min[2][4];
    threadgroup uint  tg_pinned_state;

    // 1. Precompute 12-bit procedural codebook LUT in TG SRAM (32 entries/thread)
    for (uint s = tid; s < 4096u; s += 128u) {
        tg_lut[s] = sioq_eval_codebook_12b(s, params.codebook);
    }

    // 2. Load & normalize 128 target weights into TG SRAM
    const float sc = scales[tgid];
    const float inv_sc = (sc > 1e-30f) ? (1.0f / sc) : 0.0f;
    tg_w[tid] = W_in[ulong(tgid) * 128ul + ulong(tid)] * inv_sc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint pat[4];
    sioq_viterbi_rate_pat(params.rate_q4, pat);
    const uint nw = params.rate_q4;

    // Compact nibble-packed backpointer stride (2 bases/byte):
    //   4.00b (k=4, M=256)      -> 128 B/step (16 KiB/vec, 8x smaller than 128 KiB)
    //   3.00-3.50b (k>=3, M<=512) -> 256 B/step (32 KiB/vec, 4x smaller than 128 KiB)
    //   2.00-2.75b (k>=2, M<=1024)-> 512 B/step (64 KiB/vec, 2x smaller than 128 KiB)
    const uint bp_stride = (nw == 16u) ? 128u : ((nw >= 12u) ? 256u : 512u);
    const ulong bp_vec_base = ulong(tgid) * (128ul * ulong(bp_stride));

    const uint num_passes = (params.open_chain != 0u) ? 1u : 2u;
    uint pinned_state = 0u;

    for (uint pass = 0u; pass < num_passes; ++pass) {
        // Initialize DP costs: uniform 0 on pass 0; pinned at interior seam s_at_0 on pass 1
        for (uint s = tid; s < 4096u; s += 128u) {
            if (pass == 0u) {
                tg_cost[0][s] = half(0.0h);
            } else {
                tg_cost[0][s] = (s == pinned_state) ? half(0.0h) : half(60000.0h);
            }
        }
        if (tid < 4u) {
            tg_sg_min[0][tid] = 0.0f;
            tg_sg_min[1][tid] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint cur = 0u;
        // Closed ring128 pass 0 starts at t=64 (t=64..127, 0..63) so the state s_at_0
        // at step=64 (t=0) has 64 steps past AND 64 steps future context!
        const bool ring_p0 = (params.open_chain == 0u && pass == 0u);

        for (uint step = 0u; step < 128u; ++step) {
            const uint t_eff = ring_p0 ? ((step + 64u) & 127u) : step;
            const uint k = pat[t_eff & 3u];
            const float wn = tg_w[t_eff];
            const uint nxt = 1u - cur;
            // On pass 0 of closed ring128, only step=64..127 (t_eff=0..63) are needed
            // to backtrack from t=63 to s_at_0 (halves pass 0 DRAM writes!).
            const bool write_bp = (pass == num_passes - 1u) || (ring_p0 && step >= 64u);
            const float step_shift = min(min(tg_sg_min[cur][0], tg_sg_min[cur][1]),
                                         min(tg_sg_min[cur][2], tg_sg_min[cur][3]));

            device uchar* bp_row = bp_scratch + bp_vec_base + ulong(t_eff) * ulong(bp_stride);

            float my_min;
            if (k == 3u) {
                my_min = sioq_viterbi_step_unrolled<3u>(
                    tg_cost[cur], tg_cost[nxt], tg_lut, bp_row, wn, step_shift, write_bp, tid);
            } else if (k == 4u) {
                my_min = sioq_viterbi_step_unrolled<4u>(
                    tg_cost[cur], tg_cost[nxt], tg_lut, bp_row, wn, step_shift, write_bp, tid);
            } else {
                my_min = sioq_viterbi_step_unrolled<2u>(
                    tg_cost[cur], tg_cost[nxt], tg_lut, bp_row, wn, step_shift, write_bp, tid);
            }

            const float sg_m = simd_min(my_min);
            if (lane == 0u) {
                tg_sg_min[nxt][sgi] = sg_m;
            }
            cur = nxt;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Ensure all 128 threads' bp_scratch writes to device memory are visible to tid==0
        threadgroup_barrier(mem_flags::mem_device);

        // Parallel argmin across 4096 states on pass 0
        if (pass == 0u) {
            float lmin = 1e30f;
            uint  lidx = 0u;
            for (uint s = tid; s < 4096u; s += 128u) {
                const float v = float(tg_cost[cur][s]);
                if (v < lmin) {
                    lmin = v;
                    lidx = s;
                }
            }
            tg_min_val[tid] = lmin;
            tg_min_idx[tid] = lidx;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint stride = 64u; stride > 0u; stride >>= 1u) {
                if (tid < stride) {
                    if (tg_min_val[tid + stride] < tg_min_val[tid]) {
                        tg_min_val[tid] = tg_min_val[tid + stride];
                        tg_min_idx[tid] = tg_min_idx[tid + stride];
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (ring_p0) {
                // Backtrack 64 steps (t=63 down to t=0) to extract interior seam state s_at_0!
                if (tid == 0u) {
                    uint s = tg_min_idx[0];
                    for (int t = 63; t >= 0; --t) {
                        const uint k = pat[uint(t) & 3u];
                        const uint base = s >> k;
                        const uchar bpb = bp_scratch[bp_vec_base + ulong(t) * ulong(bp_stride) + ulong(base >> 1u)];
                        const uint hi = ((base & 1u) != 0u) ? uint(bpb >> 4u) : uint(bpb & 0x0Fu);
                        s = base | (hi << (12u - k));
                    }
                    tg_pinned_state = s & 0x0FFFu;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                pinned_state = tg_pinned_state;
            } else {
                pinned_state = tg_min_idx[0];
            }
        }
    }

    // Backtrace & pack exact bitstream on thread 0 (matches sioq_trellis.c bit-for-bit!)
    if (tid == 0u) {
        uchar sym[128];
        uint s = pinned_state;
        for (int t = 127; t >= 0; --t) {
            const uint k = pat[uint(t) & 3u];
            const uint mask = (1u << k) - 1u;
            sym[t] = uchar(s & mask);
            const uint base = s >> k;
            const uchar bpb = bp_scratch[bp_vec_base + ulong(t) * ulong(bp_stride) + ulong(base >> 1u)];
            const uint hi = ((base & 1u) != 0u) ? uint(bpb >> 4u) : uint(bpb & 0x0Fu);
            s = base | (hi << (12u - k));
        }
        seeds_out[tgid] = ushort(s & 0x0FFFu);

        uint out_w[16];
        #pragma unroll
        for (uint w = 0u; w < 16u; ++w) out_w[w] = 0u;

        const bool rev_win = (params.open_chain == 0u);
        const uint total_bits = nw * 32u;
        uint end_bit = 0u;
        for (uint t = 0u; t < 128u; ++t) {
            const uint k = pat[t & 3u];
            const uint u = uint(sym[t]) & ((1u << k) - 1u);
            const uint bit_pos = rev_win ? (total_bits - (end_bit + k)) : end_bit;
            const uint widx = bit_pos >> 5u;
            const uint boff = bit_pos & 31u;
            out_w[widx] |= (u << boff);
            if (boff + k > 32u) {
                out_w[widx + 1u] |= (u >> (32u - boff));
            }
            end_bit += k;
        }
        device uint* dst = words_out + ulong(tgid) * ulong(nw);
        for (uint w = 0u; w < nw; ++w) {
            dst[w] = out_w[w];
        }
    }
}

// ============================================================================
// 3. Coalesced 32-Lane Stripe Packer Kernel (+ Open-Seed Reorder & GPU SNR)
//    Interleaves [num_groups, 32, nw] lane words into coalesced uint4/uint2/uint
//    32-lane stripes matching src/core/sioq_math.c:sioq_stripe_pack_32x128()
//    bit-for-bit!
//    Grid: (ceil(num_groups / 4), 1, 1), Threads/TG: (128, 1, 1)
// ============================================================================

struct SioqPackStripesParams {
    uint num_groups;
    uint rate_q4;
    uint tc_count;
    uint open_chain;
    uint codebook;
    uint compute_snr;
    uint state_bits; // 12 or 16 (0 defaults to 12 for ABI compatibility)
    uint pad1;
};

inline uint sioq_read_window_ring12(const thread uint* wd, uint nw, uint bit_pos) {
    return sioq_read_window_ring(wd, nw, bit_pos, 12u);
}

kernel void sioq_pack_stripes_gpu(
    device const uint*            words_in       [[buffer(0)]], // [num_groups, 32, nw]
    device const ushort*          seeds_in       [[buffer(1)]], // [num_groups, 32]
    device uint*                  striped_out    [[buffer(2)]], // [num_groups, 32 * nw]
    device ushort*                open_seeds_out [[buffer(3)]], // [chunk_rows, tc_count] (if open_chain)
    device const float*           W_rot_vecs     [[buffer(4)]], // [num_groups * 32, 128] (if compute_snr)
    device const float*           vec_scales_f32 [[buffer(5)]], // [num_groups * 32] (if compute_snr)
    device float2*                group_snr_out  [[buffer(6)]], // [num_groups] -> (sig, err)
    constant SioqPackStripesParams& params       [[buffer(7)]],
    uint                          tgid           [[threadgroup_position_in_grid]],
    uint                          sgi            [[simdgroup_index_in_threadgroup]],
    uint                          lane           [[thread_index_in_simdgroup]])
{
    const uint gid = tgid * 4u + sgi;
    if (gid >= params.num_groups) {
        return;
    }

    const uint nw = params.rate_q4;
    const uint group_words = 32u * nw;
    const ulong vec_idx = ulong(gid) * 32ul + ulong(lane);
    const device uint* src = words_in + vec_idx * ulong(nw);
    device uint* dst = striped_out + ulong(gid) * ulong(group_words);

    uint wd[16];
    for (uint w = 0u; w < nw; ++w) {
        wd[w] = src[w];
    }

    // Coalesced uint4 / uint2 / uint stripes matching sioq_stripe_pack_32x128() bit-for-bit!
    uint w_off = 0u;
    uint out_off = 0u;

    const uint n_vec4 = nw >> 2u;
    for (uint s = 0u; s < n_vec4; ++s) {
        ((device uint4*)(dst + out_off))[lane] = uint4(wd[w_off + 0u],
                                                       wd[w_off + 1u],
                                                       wd[w_off + 2u],
                                                       wd[w_off + 3u]);
        w_off += 4u;
        out_off += 128u;
    }
    if ((nw & 2u) != 0u) {
        ((device uint2*)(dst + out_off))[lane] = uint2(wd[w_off + 0u], wd[w_off + 1u]);
        w_off += 2u;
        out_off += 64u;
    }
    if ((nw & 1u) != 0u) {
        dst[out_off + lane] = wd[w_off];
    }

    const ushort seed_v = seeds_in[vec_idx];

    // Reorder open_seeds from [n_tile, tc, lane] to [global_r, tc]
    if (params.open_chain != 0u && params.tc_count > 0u) {
        const uint n_tile = gid / params.tc_count;
        const uint tc     = gid % params.tc_count;
        const uint local_r = n_tile * 32u + lane;
        open_seeds_out[ulong(local_r) * ulong(params.tc_count) + ulong(tc)] = seed_v;
    }

    // Optional post-pack decode verification & exact SNR accumulation on GPU
    if (params.compute_snr != 0u) {
        const uint s_bits = (params.state_bits == 16u) ? 16u : 12u;
        const uint s_mask = (1u << s_bits) - 1u;
        uint pat[4];
        sioq_viterbi_rate_pat(nw, pat);
        const float sc = vec_scales_f32[vec_idx];
        const device float* w_ref = W_rot_vecs + vec_idx * 128ul;

        float sig = 0.0f;
        float err = 0.0f;

        if (params.open_chain != 0u) {
            uint st = uint(seed_v) & s_mask;
            uint bp = 0u;
            for (uint t = 0u; t < 128u; ++t) {
                const uint k = pat[t & 3u];
                const uint u = sioq_read_nbits(wd, bp, k);
                st = ((st << k) | u) & s_mask;
                const float w_hat = sioq_eval_codebook_f32(st, s_bits, params.codebook) * sc;
                const float r_val = w_ref[t];
                const float d = r_val - w_hat;
                sig += r_val * r_val;
                err += d * d;
                bp += k;
            }
        } else {
            const uint total_bits = nw * 32u;
            uint end_bit = 0u;
            for (uint t = 0u; t < 128u; ++t) {
                const uint k = pat[t & 3u];
                end_bit += k;
                const uint rev_pos = total_bits - end_bit;
                const uint st = sioq_read_window_ring(wd, nw, rev_pos, s_bits);
                const float w_hat = sioq_eval_codebook_f32(st, s_bits, params.codebook) * sc;
                const float r_val = w_ref[t];
                const float d = r_val - w_hat;
                sig += r_val * r_val;
                err += d * d;
            }
        }

        const float sg_sig = simd_sum(sig);
        const float sg_err = simd_sum(err);
        if (lane == 0u) {
            group_snr_out[gid] = float2(sg_sig, sg_err);
        }
    }
}

// ============================================================================
// 4. Exact Diagonal-Hessian Proximal Gradient Viterbi Kernels (C_50 imatrix)
//    Minimizes exact original-space weighted error:
//      L_H(x) = sum_{j=0..127} h_j * ( (H_128 (x - w_orig))_j )^2
//    via Majorization-Minimization (Proximal Gradient in rotated domain):
//      z = x - H_128( (h_eff / alpha) * H_128(x - w_orig) )
//      x_next = Viterbi(z)
//    followed by monotonic per-vector best selection (L_H never increases!).
// ============================================================================

struct SioqHessianProxParams {
    uint num_vecs;
    uint rate_q4;
    uint tc_count;
    uint cols;
    uint expert_out_dim;
    uint open_chain;
    uint codebook;
    uint is_init; // 1 = store initial best directly; 0 = compare & accept if L_H improved
};

inline float4 sioq_decode_vec4_12b(
    const device uint* words_vec,
    ushort seed_v,
    float sc,
    uint rate_q4,
    uint open_chain,
    uint codebook,
    uint lane)
{
    uint wd[16];
    for (uint w = 0u; w < rate_q4; ++w) {
        wd[w] = words_vec[w];
    }
    uint pat[4];
    sioq_viterbi_rate_pat(rate_q4, pat);

    float out[4];
    const uint t_base = lane * 4u;
    if (open_chain != 0u) {
        // Reconstruct exact 12-bit state from t0 = max(0, t_base - 6): >= 12 bits shifted in!
        const uint t0 = (t_base >= 6u) ? (t_base - 6u) : 0u;
        uint bp = (t0 >> 2u) * rate_q4;
        for (uint m = 0u; m < (t0 & 3u); ++m) {
            bp += pat[m];
        }
        uint st = (t0 == 0u) ? (uint(seed_v) & 0x0FFFu) : 0u;
        for (uint t = t0; t < t_base + 4u; ++t) {
            const uint k = pat[t & 3u];
            const uint u = sioq_read_nbits(wd, bp, k);
            st = ((st << k) | u) & 0x0FFFu;
            bp += k;
            if (t >= t_base) {
                out[t - t_base] = float(sioq_eval_codebook_12b(st, codebook)) * sc;
            }
        }
    } else {
        const uint total_bits = rate_q4 * 32u;
        uint end_bit = (t_base >> 2u) * rate_q4;
        for (uint j = 0u; j < 4u; ++j) {
            const uint k = pat[j];
            end_bit += k;
            const uint rev_pos = total_bits - end_bit;
            const uint st = sioq_read_window_ring12(wd, rate_q4, rev_pos);
            out[j] = float(sioq_eval_codebook_12b(st, codebook)) * sc;
        }
    }
    return float4(out[0], out[1], out[2], out[3]);
}

// Grid: (ceil(num_vecs / 4), 1, 1), Threads/TG: (128, 1, 1) -> 1 simdgroup per 128-vector!
kernel void sioq_hessian_prox_step_gpu(
    device const float*             W_rot_orig     [[buffer(0)]], // [num_vecs, 128]
    device const float*             vec_scales_f32 [[buffer(1)]], // [num_vecs]
    device const float*             h_diag         [[buffer(2)]], // [num_experts_chunk, cols]
    device const uint*              words_cand     [[buffer(3)]], // [num_vecs, rate_q4]
    device const ushort*            seeds_cand     [[buffer(4)]], // [num_vecs]
    device uint*                    words_best     [[buffer(5)]], // [num_vecs, rate_q4]
    device ushort*                  seeds_best     [[buffer(6)]], // [num_vecs]
    device float*                   loss_best      [[buffer(7)]], // [num_vecs]
    device float*                   W_target_out   [[buffer(8)]], // [num_vecs, 128]
    device float2*                  hsig_herr_out  [[buffer(9)]], // [num_vecs] -> (hsig, herr)
    constant SioqHessianProxParams& p              [[buffer(10)]],
    uint                            tgid           [[threadgroup_position_in_grid]],
    uint                            sgi            [[simdgroup_index_in_threadgroup]],
    uint                            lane           [[thread_index_in_simdgroup]])
{
    const uint vec_idx = tgid * 4u + sgi;
    if (vec_idx >= p.num_vecs) return;

    const uint sg_idx    = vec_idx >> 5u;
    const uint r_in_sg   = vec_idx & 31u;
    const uint n_tile    = sg_idx / p.tc_count;
    const uint tc        = sg_idx % p.tc_count;
    const uint row_local = n_tile * 32u + r_in_sg;
    const uint exp_idx   = row_local / p.expert_out_dim;
    const uint col0      = tc * 128u + lane * 4u;

    const float4 h4 = ((device const float4*)(h_diag + ulong(exp_idx) * ulong(p.cols) + ulong(col0)))[0];
    const float4 w_orig4 = ((device const float4*)(W_rot_orig + ulong(vec_idx) * 128ul))[lane];
    const float sc = vec_scales_f32[vec_idx];

    const device uint* wc_ptr = words_cand + ulong(vec_idx) * ulong(p.rate_q4);
    const ushort seed_c = seeds_cand[vec_idx];
    const float4 w_hat_c4 = sioq_decode_vec4_12b(wc_ptr, seed_c, sc, p.rate_q4, p.open_chain, p.codebook, lane);

    // Exact unrotated column-space residual and true Hessian-weighted loss
    const float4 r_unrot_c4 = sioq_simd_fwht128(w_hat_c4 - w_orig4, lane);
    const float4 w_unrot4   = sioq_simd_fwht128(w_orig4, lane);
    const float  herr_c     = simd_sum(dot(h4 * r_unrot_c4, r_unrot_c4));
    const float  hsig_v     = simd_sum(dot(h4 * w_unrot4, w_unrot4));

    bool accept = (p.is_init != 0u);
    if (!accept) {
        accept = (herr_c < loss_best[vec_idx]);
    }

    float4 w_hat_use4 = w_hat_c4;
    float4 r_unrot_use4 = r_unrot_c4;
    float  herr_use = herr_c;

    if (accept) {
        device uint* wb_ptr = words_best + ulong(vec_idx) * ulong(p.rate_q4);
        if (lane < p.rate_q4) {
            wb_ptr[lane] = wc_ptr[lane];
        }
        if (lane == 0u) {
            seeds_best[vec_idx] = seed_c;
            loss_best[vec_idx]  = herr_c;
            hsig_herr_out[vec_idx] = float2(hsig_v, herr_c);
        }
    } else {
        // Keep previous best codeword as the base point for the next proximal step
        const device uint* wb_ptr = words_best + ulong(vec_idx) * ulong(p.rate_q4);
        w_hat_use4   = sioq_decode_vec4_12b(wb_ptr, seeds_best[vec_idx], sc, p.rate_q4, p.open_chain, p.codebook, lane);
        r_unrot_use4 = sioq_simd_fwht128(w_hat_use4 - w_orig4, lane);
        herr_use     = loss_best[vec_idx];
        if (lane == 0u) {
            hsig_herr_out[vec_idx] = float2(hsig_v, herr_use);
        }
    }

    // Sqrt-normalized aggressive proximal Hessian step (guarded by strict monotonic L_H accept!)
    const float h_mean = max(1e-20f, simd_sum(h4.x + h4.y + h4.z + h4.w) * (1.0f / 128.0f));
    const float4 h_step = clamp(sqrt(max(h4 * (1.0f / h_mean), float4(0.0f))) * 1.2f, float4(0.0f), float4(4.0f));

    // Proximal gradient target: z = w_hat - H_128( (h_eff / alpha) * H_128(w_hat - w_orig) )
    const float4 grad4 = sioq_simd_fwht128(h_step * r_unrot_use4, lane);
    const float4 z4    = w_hat_use4 - grad4;
    ((device float4*)(W_target_out + ulong(vec_idx) * 128ul))[lane] = z4;
}

// ============================================================================
// 5. Exact Per-128x128-Tile Closed-Form Least-Squares Scale Refit Kernel
//    Solves alpha* = argmin_alpha ||W_rot_tile - alpha * Q_tile||_F^2
//                  = half( sum(w * q) / sum(q^2) )
//    Strictly monotonic MSE reduction on every tile for both 12b and 16b!
//    Grid: (tc_count, tr_count, 1), Threads/TG: (128, 1, 1)
// ============================================================================

struct SioqLsRefitParams {
    uint tr_count;
    uint tc_count;
    uint rate_q4;
    uint open_chain;
    uint codebook;
    uint state_bits; // 12 or 16
    uint pad0;
    uint pad1;
};

kernel void sioq_tile_ls_refit_gpu(
    device const float*         W_rot_vecs      [[buffer(0)]], // [num_groups * 32, 128]
    device const uint*          words_in        [[buffer(1)]], // [num_groups * 32, rate_q4]
    device const ushort*        seeds_in        [[buffer(2)]], // [num_groups * 32]
    device ushort*              tile_scales_f16 [[buffer(3)]], // [tr_count * tc_count] (in/out)
    device float*               vec_scales_f32  [[buffer(4)]], // [num_groups * 32] (out)
    constant SioqLsRefitParams& params          [[buffer(5)]],
    uint2                       tgid            [[threadgroup_position_in_grid]],
    uint                        tid             [[thread_index_in_threadgroup]],
    uint                        sgi             [[simdgroup_index_in_threadgroup]],
    uint                        lane            [[thread_index_in_simdgroup]])
{
    const uint tc = tgid.x;
    const uint tr = tgid.y;
    if (tc >= params.tc_count || tr >= params.tr_count) {
        return;
    }

    const uint nw = params.rate_q4;
    const uint s_bits = (params.state_bits == 16u) ? 16u : 12u;
    const uint s_mask = (1u << s_bits) - 1u;

    const uint sg_idx  = (tr * 4u + (tid >> 5u)) * params.tc_count + tc;
    const uint vec_idx = sg_idx * 32u + (tid & 31u);

    uint wd[16];
    const device uint* wptr = words_in + ulong(vec_idx) * ulong(nw);
    for (uint w = 0u; w < nw; ++w) {
        wd[w] = wptr[w];
    }

    uint pat[4];
    sioq_viterbi_rate_pat(nw, pat);

    const device float* w_ref = W_rot_vecs + ulong(vec_idx) * 128ul;
    float dot_wq = 0.0f;
    float dot_qq = 0.0f;

    if (params.open_chain != 0u) {
        uint st = uint(seeds_in[vec_idx]) & s_mask;
        uint bp = 0u;
        for (uint t = 0u; t < 128u; ++t) {
            const uint k = pat[t & 3u];
            const uint u = sioq_read_nbits(wd, bp, k);
            st = ((st << k) | u) & s_mask;
            const float qv = sioq_eval_codebook_f32(st, s_bits, params.codebook);
            const float wv = w_ref[t];
            dot_wq = fma(wv, qv, dot_wq);
            dot_qq = fma(qv, qv, dot_qq);
            bp += k;
        }
    } else {
        const uint total_bits = nw * 32u;
        uint end_bit = 0u;
        for (uint t = 0u; t < 128u; ++t) {
            const uint k = pat[t & 3u];
            end_bit += k;
            const uint rev_pos = total_bits - end_bit;
            const uint st = sioq_read_window_ring(wd, nw, rev_pos, s_bits);
            const float qv = sioq_eval_codebook_f32(st, s_bits, params.codebook);
            const float wv = w_ref[t];
            dot_wq = fma(wv, qv, dot_wq);
            dot_qq = fma(qv, qv, dot_qq);
        }
    }

    threadgroup float tg_wq[4];
    threadgroup float tg_qq[4];
    const float sg_wq = simd_sum(dot_wq);
    const float sg_qq = simd_sum(dot_qq);
    if (lane == 0u) {
        tg_wq[sgi] = sg_wq;
        tg_qq[sgi] = sg_qq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float tot_wq = (tg_wq[0] + tg_wq[1]) + (tg_wq[2] + tg_wq[3]);
    const float tot_qq = (tg_qq[0] + tg_qq[1]) + (tg_qq[2] + tg_qq[3]);

    const uint tile_idx = tr * params.tc_count + tc;
    half sc_h = as_type<half>(tile_scales_f16[tile_idx]);
    if (tot_qq > 1e-12f && tot_wq > 0.0f) {
        const float opt_sc = tot_wq / tot_qq;
        if (isfinite(opt_sc) && opt_sc > 0.0f && opt_sc <= 65504.0f) {
            sc_h = half(opt_sc);
        }
    }
    const float sc_f = float(sc_h);
    if (tid == 0u) {
        tile_scales_f16[tile_idx] = as_type<ushort>(sc_h);
    }
    vec_scales_f32[vec_idx] = sc_f;
}

// ============================================================================
// 6. Full 16-Bit (65,536-State) Procedural-POP25 GPU Viterbi Encoder
//    - 256 threads/TG (8 simdgroups), 1 TG per 128-weight vector
//    - Zero codebook LUT reads: POP25 evaluated inline in 2 integer ops!
//    - Nibble-packed backpointers + per-step min-shift FP16 precision lock
//    - Interior-seam 2-pass closed ring128 (100% closed rings, +0.5-0.8 dB over 12b!)
// ============================================================================

template <uint K_BITS>
inline float sioq_viterbi_step_16b_unrolled(
    const device half* cost_cur,
    device half*       cost_nxt,
    device uchar*      bp_row,
    float              wn,
    float              step_shift,
    bool               write_bp,
    uint               tid)
{
    constexpr uint K = 1u << K_BITS;
    constexpr uint M = 65536u >> K_BITS;
    constexpr uint M_HALF = M >> 1u;
    constexpr uint PAIRS_PER_T = M_HALF >> 8u; // 32 (k=2), 16 (k=3), 8 (k=4)
    constexpr uint VEC4_PER_BASE = K >> 2u;    // 1 (k=2), 2 (k=3), 4 (k=4)

    const device half2* cur2 = (const device half2*)cost_cur;
    device half4*       nxt4 = (device half4*)cost_nxt;

    const float4 wn4 = float4(wn);
    float my_min = 60000.0f;

    for (uint p = 0u; p < PAIRS_PER_T; ++p) {
        const uint byte_idx = p * 256u + tid;
        const half2 c0 = cur2[byte_idx];
        float b0 = float(c0.x);
        float b1 = float(c0.y);
        uint hi0 = 0u;
        uint hi1 = 0u;

        #pragma unroll
        for (uint hi = 1u; hi < K; ++hi) {
            const half2 vc = cur2[byte_idx + hi * M_HALF];
            const float v0 = float(vc.x);
            const float v1 = float(vc.y);
            if (v0 < b0) { b0 = v0; hi0 = hi; }
            if (v1 < b1) { b1 = v1; hi1 = hi; }
        }

        if (write_bp) {
            bp_row[byte_idx] = uchar(hi0 | (hi1 << 4u));
        }

        const bool ok0 = (b0 < 50000.0f);
        const bool ok1 = (b1 < 50000.0f);
        const float bc0 = ok0 ? max(0.0f, b0 - step_shift) : 60000.0f;
        const float bc1 = ok1 ? max(0.0f, b1 - step_shift) : 60000.0f;

        const uint base0 = byte_idx << 1u;
        const uint base1 = base0 + 1u;
        const uint out4_base0 = base0 * VEC4_PER_BASE;
        const uint out4_base1 = base1 * VEC4_PER_BASE;

        if (ok0) {
            const float4 vbc0 = float4(bc0);
            const uint s_base0 = base0 << K_BITS;
            #pragma unroll
            for (uint q = 0u; q < VEC4_PER_BASE; ++q) {
                const uint s0 = s_base0 + (q << 2u);
                const float4 lut4 = float4(
                    float(sioq_pop25_eval_i8(ushort(s0 + 0u))),
                    float(sioq_pop25_eval_i8(ushort(s0 + 1u))),
                    float(sioq_pop25_eval_i8(ushort(s0 + 2u))),
                    float(sioq_pop25_eval_i8(ushort(s0 + 3u))));
                const float4 d = wn4 - lut4;
                const float4 c = min(float4(49000.0f), fma(d, d, vbc0));
                nxt4[out4_base0 + q] = half4(c);
                my_min = min(my_min, min(min(c.x, c.y), min(c.z, c.w)));
            }
        } else {
            #pragma unroll
            for (uint q = 0u; q < VEC4_PER_BASE; ++q) {
                nxt4[out4_base0 + q] = half4(60000.0h);
            }
        }

        if (ok1) {
            const float4 vbc1 = float4(bc1);
            const uint s_base1 = base1 << K_BITS;
            #pragma unroll
            for (uint q = 0u; q < VEC4_PER_BASE; ++q) {
                const uint s1 = s_base1 + (q << 2u);
                const float4 lut4 = float4(
                    float(sioq_pop25_eval_i8(ushort(s1 + 0u))),
                    float(sioq_pop25_eval_i8(ushort(s1 + 1u))),
                    float(sioq_pop25_eval_i8(ushort(s1 + 2u))),
                    float(sioq_pop25_eval_i8(ushort(s1 + 3u))));
                const float4 d = wn4 - lut4;
                const float4 c = min(float4(49000.0f), fma(d, d, vbc1));
                nxt4[out4_base1 + q] = half4(c);
                my_min = min(my_min, min(min(c.x, c.y), min(c.z, c.w)));
            }
        } else {
            #pragma unroll
            for (uint q = 0u; q < VEC4_PER_BASE; ++q) {
                nxt4[out4_base1 + q] = half4(60000.0h);
            }
        }
    }

    return my_min;
}

kernel void sioq_viterbi_encode_16b(
    device const float*            W_in         [[buffer(0)]], // [num_vecs, 128]
    device const float*            scales       [[buffer(1)]], // [num_vecs]
    device uint*                   words_out    [[buffer(2)]], // [num_vecs, rate_q4]
    device ushort*                 seeds_out    [[buffer(3)]], // [num_vecs]
    device uchar*                  bp_scratch   [[buffer(4)]], // [num_vecs, 128 * bp_stride_16b]
    device half*                   cost_scratch [[buffer(5)]], // [num_vecs, 2, 65536]
    constant SioqViterbiEncParams& params       [[buffer(6)]],
    uint                           tgid         [[threadgroup_position_in_grid]],
    uint                           tid          [[thread_index_in_threadgroup]],
    uint                           sgi          [[simdgroup_index_in_threadgroup]],
    uint                           lane         [[thread_index_in_simdgroup]])
{
    if (tgid >= params.num_vecs) {
        return;
    }

    threadgroup float tg_w[128];
    threadgroup float tg_min_val[256];
    threadgroup uint  tg_min_idx[256];
    threadgroup float tg_sg_min[2][8];
    threadgroup uint  tg_pinned_state;

    const float sc = scales[tgid];
    const float inv_sc = (sc > 1e-30f) ? (1.0f / sc) : 0.0f;
    if (tid < 128u) {
        tg_w[tid] = W_in[ulong(tgid) * 128ul + ulong(tid)] * inv_sc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint pat[4];
    sioq_viterbi_rate_pat(params.rate_q4, pat);
    const uint nw = params.rate_q4;

    const uint bp_stride = (nw == 16u) ? 2048u : ((nw >= 12u) ? 4096u : 8192u);
    const ulong bp_vec_base = ulong(tgid) * (128ul * ulong(bp_stride));
    device half* cost0 = cost_scratch + ulong(tgid) * 131072ul;
    device half* cost1 = cost0 + 65536ul;

    const uint num_passes = (params.open_chain != 0u) ? 1u : 2u;
    uint pinned_state = 0u;

    for (uint pass = 0u; pass < num_passes; ++pass) {
        for (uint s = tid; s < 65536u; s += 256u) {
            if (pass == 0u) {
                cost0[s] = half(0.0h);
            } else {
                cost0[s] = (s == pinned_state) ? half(0.0h) : half(60000.0h);
            }
        }
        if (tid < 8u) {
            tg_sg_min[0][tid] = 0.0f;
            tg_sg_min[1][tid] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        uint cur = 0u;
        const bool ring_p0 = (params.open_chain == 0u && pass == 0u);

        for (uint step = 0u; step < 128u; ++step) {
            const uint t_eff = ring_p0 ? ((step + 64u) & 127u) : step;
            const uint k = pat[t_eff & 3u];
            const float wn = tg_w[t_eff];
            const uint nxt = 1u - cur;
            const bool write_bp = (pass == num_passes - 1u) || (ring_p0 && step >= 64u);

            const float m0 = min(min(tg_sg_min[cur][0], tg_sg_min[cur][1]),
                                 min(tg_sg_min[cur][2], tg_sg_min[cur][3]));
            const float m1 = min(min(tg_sg_min[cur][4], tg_sg_min[cur][5]),
                                 min(tg_sg_min[cur][6], tg_sg_min[cur][7]));
            const float step_shift = min(m0, m1);

            const device half* c_in  = (cur == 0u) ? cost0 : cost1;
            device half*       c_out = (nxt == 0u) ? cost0 : cost1;
            device uchar*      bp_row = bp_scratch + bp_vec_base + ulong(t_eff) * ulong(bp_stride);

            float my_min;
            if (k == 3u) {
                my_min = sioq_viterbi_step_16b_unrolled<3u>(c_in, c_out, bp_row, wn, step_shift, write_bp, tid);
            } else if (k == 4u) {
                my_min = sioq_viterbi_step_16b_unrolled<4u>(c_in, c_out, bp_row, wn, step_shift, write_bp, tid);
            } else {
                my_min = sioq_viterbi_step_16b_unrolled<2u>(c_in, c_out, bp_row, wn, step_shift, write_bp, tid);
            }

            const float sg_m = simd_min(my_min);
            if (lane == 0u) {
                tg_sg_min[nxt][sgi] = sg_m;
            }
            cur = nxt;
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        }

        if (pass == 0u) {
            const device half* c_final = (cur == 0u) ? cost0 : cost1;
            float lmin = 1e30f;
            uint  lidx = 0u;
            for (uint s = tid; s < 65536u; s += 256u) {
                const float v = float(c_final[s]);
                if (v < lmin) {
                    lmin = v;
                    lidx = s;
                }
            }
            tg_min_val[tid] = lmin;
            tg_min_idx[tid] = lidx;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint stride = 128u; stride > 0u; stride >>= 1u) {
                if (tid < stride) {
                    if (tg_min_val[tid + stride] < tg_min_val[tid]) {
                        tg_min_val[tid] = tg_min_val[tid + stride];
                        tg_min_idx[tid] = tg_min_idx[tid + stride];
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (ring_p0) {
                if (tid == 0u) {
                    uint s = tg_min_idx[0];
                    for (int t = 63; t >= 0; --t) {
                        const uint k = pat[uint(t) & 3u];
                        const uint base = s >> k;
                        const uchar bpb = bp_scratch[bp_vec_base + ulong(t) * ulong(bp_stride) + ulong(base >> 1u)];
                        const uint hi = ((base & 1u) != 0u) ? uint(bpb >> 4u) : uint(bpb & 0x0Fu);
                        s = base | (hi << (16u - k));
                    }
                    tg_pinned_state = s & 0xFFFFu;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                pinned_state = tg_pinned_state;
            } else {
                pinned_state = tg_min_idx[0];
            }
        }
    }

    if (tid == 0u) {
        uchar sym[128];
        uint s = pinned_state;
        for (int t = 127; t >= 0; --t) {
            const uint k = pat[uint(t) & 3u];
            const uint mask = (1u << k) - 1u;
            sym[t] = uchar(s & mask);
            const uint base = s >> k;
            const uchar bpb = bp_scratch[bp_vec_base + ulong(t) * ulong(bp_stride) + ulong(base >> 1u)];
            const uint hi = ((base & 1u) != 0u) ? uint(bpb >> 4u) : uint(bpb & 0x0Fu);
            s = base | (hi << (16u - k));
        }
        seeds_out[tgid] = ushort(s & 0xFFFFu);

        uint out_w[16];
        #pragma unroll
        for (uint w = 0u; w < 16u; ++w) out_w[w] = 0u;

        const bool rev_win = (params.open_chain == 0u);
        const uint total_bits = nw * 32u;
        uint end_bit = 0u;
        for (uint t = 0u; t < 128u; ++t) {
            const uint k = pat[t & 3u];
            const uint u = uint(sym[t]) & ((1u << k) - 1u);
            const uint bit_pos = rev_win ? (total_bits - (end_bit + k)) : end_bit;
            const uint widx = bit_pos >> 5u;
            const uint boff = bit_pos & 31u;
            out_w[widx] |= (u << boff);
            if (boff + k > 32u) {
                out_w[widx + 1u] |= (u >> (32u - boff));
            }
            end_bit += k;
        }
        device uint* dst = words_out + ulong(tgid) * ulong(nw);
        for (uint w = 0u; w < nw; ++w) {
            dst[w] = out_w[w];
        }
    }
}

// ============================================================================
// 5. v0.9.6 Per-K=128 Row-U4 Scale Kernel (SIOQ_SCALE_TRELLIS_ROW_U4_G128 = 17)
//    Grid: (rows, 1, 1), TG: (32, 1, 1) (1 simdgroup per output row)
//    Reads W_rot_vecs written by sioq_fwht128_2d_tile_gpu, computes per-(row, tc)
//    RMS scales, packs [rows FP16 super] + [rows * ceil(tc_count/2) U4], and
//    overwrites vec_scales_f32 with exact effective scales sup * (m / 16).
// ============================================================================

struct SioqRowU4G128Params {
    uint  rows;
    uint  tc_count;
    float scale_mult;
    uint  pad0;
};

kernel void sioq_row_u4_g128_scales_gpu(
    device const float*           W_rot_vecs  [[buffer(0)]],
    device ushort*                out_sup_f16 [[buffer(1)]],
    device uchar*                 out_u4      [[buffer(2)]],
    device float*                 vec_scales  [[buffer(3)]],
    constant SioqRowU4G128Params& params      [[buffer(4)]],
    uint                          r           [[threadgroup_position_in_grid]],
    ushort                        lane        [[thread_index_in_simdgroup]])
{
    if (r >= params.rows) return;
    const uint tc_count = params.tc_count;
    const uint tr = r >> 7u;
    const uint r_in = r & 127u;
    const uint sg_in = r_in >> 5u;
    const uint lane_r = r_in & 31u;
    const uint sg_row_base = (tr * 4u + sg_in) * tc_count;
    const uint sub_rb = (tc_count + 1u) >> 1u;

    threadgroup float tg_sc[256];
    for (uint tc = 0u; tc < tc_count; ++tc) {
        const uint vec_idx = (sg_row_base + tc) * 32u + lane_r;
        const device float4* vp = (const device float4*)(W_rot_vecs + ulong(vec_idx) * 128ul);
        const float4 v = vp[lane];
        const float ss = simd_sum(dot(v, v));
        if (lane == 0u) {
            tg_sc[tc] = sqrt(ss * (1.0f / 128.0f)) * params.scale_mult;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lane == 0u) {
        float max_b = 0.0f;
        for (uint tc = 0u; tc < tc_count; ++tc) {
            if (tg_sc[tc] > max_b) max_b = tg_sc[tc];
        }
        const half sup_h = half(max_b);
        const float sup = float(sup_h);
        out_sup_f16[r] = as_type<ushort>(sup_h);
        device uchar* u4_row = out_u4 + ulong(r) * ulong(sub_rb);
        for (uint tc = 0u; tc < tc_count; tc += 2u) {
            int m0 = (sup > 1e-12f) ? int(rint(16.0f * tg_sc[tc] / sup)) : 1;
            m0 = clamp(m0, 1, 16);
            const uint v0 = (sg_row_base + tc) * 32u + lane_r;
            vec_scales[v0] = sup * (float(m0) * 0.0625f);
            uchar b = uchar(m0 - 1);
            if (tc + 1u < tc_count) {
                int m1 = (sup > 1e-12f) ? int(rint(16.0f * tg_sc[tc + 1u] / sup)) : 1;
                m1 = clamp(m1, 1, 16);
                const uint v1 = (sg_row_base + tc + 1u) * 32u + lane_r;
                vec_scales[v1] = sup * (float(m1) * 0.0625f);
                b |= uchar((m1 - 1) << 4u);
            }
            u4_row[tc >> 1u] = b;
        }
    }
}
