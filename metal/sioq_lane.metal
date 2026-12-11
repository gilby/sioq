// ============================================================================
// SIOQ v5 Tier-T Unified M5 NAX Kernels (ring128 & open_seg)
// ----------------------------------------------------------------------------
// Enforces the SIOQ v5 0-ULP arithmetic contract:
//   - Exactly M=16, N=32, K=64 per matmul2d::run with mode::multiply
//   - 1 simdgroup per 32-col tile (execution_simdgroup)
//   - 4 simdgroups (128 threads/TG) splitting K in fixed contiguous 128-col
//     super-groups; threadgroup memory used ONLY at exit for fixed ascending-K
//     fp32 joins (((s0 + s1) + s2) + s3)
//   - Coalesced 32-lane uint4/uint2/uint stripe loads across all 8 rates:
//     RATE_Q4 in {8, 9, 10, 11, 12, 13, 14, 16} (2.00 .. 4.00 bpw)
//   - Register-decoded right cooperative tensor reused across m = 0 ..< tm
//     (R_tile <= 64 -> tm <= 4)
// ============================================================================

#include "sioq_common.h"

// Decode one K=64 half (half_idx in {0, 1}) of a lane's 128-weight trellis chain
// directly into the 32 half2 slots of the NAX right cooperative tensor.
// Matches src/encoder/sioq_trellis.c:sioq_trellis_decode_128() bit-for-bit:
//   - For closed ring128 (!OPEN_CHAIN): stateless O(1) sliding-window read at
//     compile-time sioq_rate_rev_bit_offset<RATE_Q4>(step) with wd[RATE_Q4] = wd[0]
//     wrap (zero serial dependency across all 64 weights!).
//   - For open_seg (OPEN_CHAIN): sequential shift register seeded from open_seeds[].
inline half2 sioq_codebook_decode_half2(ushort st0, ushort st1, uint cb_mode) {
    if (cb_mode == 3u) {
        return sioq_pop7_to_half2(st0, st1);
    }
    if (cb_mode == 2u) {
        return sioq_stq_subnormal4096_to_half2(st0, st1);
    }
    if (cb_mode == 1u) {
        return half2(sioq_weyl16_to_half(st0), sioq_weyl16_to_half(st1));
    }
    return sioq_hash16_to_half2(st0, st1);
}

template <uint RATE_Q4, bool OPEN_CHAIN, uint HALF_IDX>
inline void sioq_trellis_decode_k64(const thread uint* wd,
                                    thread ushort&     state,
                                    bool               state12,
                                    uint               cb_mode,
                                    thread half2*      b2) {
    constexpr uint base_step = HALF_IDX << 6u;

    if constexpr (!OPEN_CHAIN) {
        if (!state12) {
            #pragma unroll
            for (uint p = 0u; p < 32u; ++p) {
                const uint s0_step = base_step + (p << 1u);
                const ushort st0   = sioq_read_u16_window(wd, sioq_rate_rev_bit_offset<RATE_Q4>(s0_step));
                const ushort st1   = sioq_read_u16_window(wd, sioq_rate_rev_bit_offset<RATE_Q4>(s0_step + 1u));
                b2[p] = sioq_codebook_decode_half2(st0, st1, cb_mode);
            }
        } else {
            #pragma unroll
            for (uint p = 0u; p < 32u; ++p) {
                const uint s0_step = base_step + (p << 1u);
                const ushort st0   = ushort((sioq_read_u16_window(wd, sioq_rate_rev_bit_offset<RATE_Q4>(s0_step)) & 0x0FFFu) << 4u);
                const ushort st1   = ushort((sioq_read_u16_window(wd, sioq_rate_rev_bit_offset<RATE_Q4>(s0_step + 1u)) & 0x0FFFu) << 4u);
                b2[p] = sioq_codebook_decode_half2(st0, st1, cb_mode);
            }
        }
    } else {
        const uint s_mask = state12 ? 0x0FFFu : 0xFFFFu;
        #pragma unroll
        for (uint p = 0u; p < 32u; ++p) {
            const uint s0_step = base_step + (p << 1u);
            const uint k0      = sioq_rate_step_bits<RATE_Q4>(s0_step & 3u);
            const uint bits0   = sioq_read_nbits(wd, sioq_rate_bit_offset<RATE_Q4>(s0_step), k0);
            state = ushort(((uint(state) << k0) | bits0) & s_mask);
            const ushort st0 = state12 ? ushort(state << 4u) : state;

            const uint s1_step = s0_step + 1u;
            const uint k1      = sioq_rate_step_bits<RATE_Q4>(s1_step & 3u);
            const uint bits1   = sioq_read_nbits(wd, sioq_rate_bit_offset<RATE_Q4>(s1_step), k1);
            state = ushort(((uint(state) << k1) | bits1) & s_mask);
            const ushort st1 = state12 ? ushort(state << 4u) : state;

            b2[p] = sioq_codebook_decode_half2(st0, st1, cb_mode);
        }
    }
}

// ============================================================================
// 1. Unified Tier-T Dense GEMM Kernel (ring128 & open_seg, all 8 rates)
//    Grid: (N / 32, ceil(R / R_tile), 1), Threads/TG: (128, 1, 1)
// ============================================================================

template <uint RATE_Q4, bool OPEN_CHAIN>
kernel void sioq_lane_gemm_tmpl(
    device const half*       A          [[buffer(0)]],
    device const uint*       W_striped  [[buffer(1)]],
    device const half*       tile_scale [[buffer(2)]],
    device const ushort*     open_seeds [[buffer(3)]],
    device float*            C_out      [[buffer(4)]],
    constant SioqGemmParams& params     [[buffer(5)]],
    uint3                    tgid       [[threadgroup_position_in_grid]],
    uint                     sgi        [[simdgroup_index_in_threadgroup]],
    uint                     lane       [[thread_index_in_simdgroup]])
{
    // Threadgroup memory used ONLY at exit for fixed ascending-K fp32 joins
    threadgroup float tg_partials[4][16 * 32];

    constexpr auto shape = matmul2d_descriptor(
        16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<shape, execution_simdgroup> op;

    const uint n_tile    = tgid.x;
    const uint n_base    = n_tile << 5u;
    const uint r_tile    = SIOQ_TM << 4u;
    const uint row_base  = params.row_offset + tgid.y * r_tile;
    const uint total_g128 = params.K >> 7u;
    const uint iters     = max(1u, params.iters);
    const bool bench_stream = (params.flags & SIOQ_FLAG_STREAM_BENCH) != 0u;

    // Fixed contiguous K partition across the 4 simdgroups (ascending K order)
    const uint g_start = (total_g128 * sgi) >> 2u;
    const uint g_end   = (total_g128 * (sgi + 1u)) >> 2u;

    tensor<device half, SioqDE2, tensor_inline> a_ten(
        (metal::__tensor_detail::__tensor_data_handle_t<device half>)A,
        SioqDE2(int32_t(bench_stream ? 64u : params.K), int32_t(params.M)));
    auto a0 = a_ten.slice(0, 0);

    auto cb = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto P  = op.template get_destination_cooperative_tensor<
                  metal::remove_addrspace_t<decltype(a0)>,
                  metal::remove_addrspace_t<decltype(cb)>,
                  float>();
    const uint pc = P.get_capacity();
    thread half2* b2 = (thread half2*)&cb[0];

    float C[4][16];
    #pragma unroll
    for (uint m = 0u; m < 4u; ++m) {
        if (m < SIOQ_TM) {
            #pragma unroll
            for (uint j = 0u; j < 16u; ++j) {
                C[m][j] = 0.0f;
            }
        }
    }

    constexpr uint GROUP_WORDS = 32u * RATE_Q4;
    const ulong w_tile_word_base = bench_stream
        ? (ulong(tgid.x * 4u + sgi) * ulong(params.slice_bytes >> 2u))
        : (ulong(n_tile) * ulong(total_g128) * ulong(GROUP_WORDS));
    const bool state12 = (params.flags & SIOQ_FLAG_STATE12) != 0u;
    const uint cb_mode = ((params.flags & SIOQ_FLAG_SUBNORMAL_4096) != 0u) ? 2u
                       : (((params.flags & SIOQ_FLAG_CB_TFQ5_WEYL16) != 0u) ? 1u : 0u);
    const float sub_scale = (cb_mode == 2u) ? 4096.0f : 1.0f;

    if (g_start < g_end) {
        // Software-pipelined prefetch of initial super-group (pipelined across both g and iters)
        uint nxt[RATE_Q4];
        {
            const ulong off0 = bench_stream ? 0ul : (ulong(g_start) * ulong(GROUP_WORDS));
            sioq_load_stripe_32x128<RATE_Q4>(W_striped + w_tile_word_base + off0, lane, nxt);
        }

        for (uint it = 0u; it < iters; ++it) {
            for (uint g = g_start; g < g_end; ++g) {
                uint wd[RATE_Q4 + 1u];
                #pragma unroll
                for (uint w = 0u; w < RATE_Q4; ++w) {
                    wd[w] = nxt[w];
                }
                wd[RATE_Q4] = wd[0]; // Closed circular ring seam wrap

                // Issue next super-group's coalesced loads before decoding current group
                const bool has_next_g = (g + 1u < g_end);
                if (has_next_g || (it + 1u < iters)) {
                    const uint gn = has_next_g ? (g + 1u) : g_start;
                    const ulong offn = bench_stream
                        ? (ulong(gn - g_start) * ulong(GROUP_WORDS))
                        : (ulong(gn) * ulong(GROUP_WORDS));
                    sioq_load_stripe_32x128<RATE_Q4>(W_striped + w_tile_word_base + offn, lane, nxt);
                }

                const float sc = bench_stream
                    ? (0x1p-6f * sub_scale)
                    : (float(tile_scale[(n_base >> 7u) * total_g128 + g]) * sub_scale);

                ushort open_st = 0u;
                if constexpr (OPEN_CHAIN) {
                    open_st = bench_stream
                        ? ushort(lane * 17u + g)
                        : open_seeds[(n_base + lane) * total_g128 + g];
                }

                // Two K=64 NAX halves in strictly ascending K order (explicitly unrolled so wd[] stays 100% in registers)
                {
                    sioq_trellis_decode_k64<RATE_Q4, OPEN_CHAIN, 0u>(wd, open_st, state12, cb_mode, b2);
                    const int k_col0 = bench_stream ? 0 : int(g << 7u);
                    #pragma unroll
                    for (uint m = 0u; m < 4u; ++m) {
                        if (m < SIOQ_TM) {
                            auto x = a_ten.slice(k_col0, int(row_base + (m << 4u)));
                            op.run(x, cb, P);
                            #pragma unroll
                            for (uint j = 0u; j < pc; ++j) {
                                C[m][j] = fma(sc, P[j], C[m][j]);
                            }
                        }
                    }
                }
                {
                    sioq_trellis_decode_k64<RATE_Q4, OPEN_CHAIN, 1u>(wd, open_st, state12, cb_mode, b2);
                    const int k_col1 = bench_stream ? 0 : int((g << 7u) + 64u);
                    #pragma unroll
                    for (uint m = 0u; m < 4u; ++m) {
                        if (m < SIOQ_TM) {
                            auto x = a_ten.slice(k_col1, int(row_base + (m << 4u)));
                            op.run(x, cb, P);
                            #pragma unroll
                            for (uint j = 0u; j < pc; ++j) {
                                C[m][j] = fma(sc, P[j], C[m][j]);
                            }
                        }
                    }
                }
            }
        }
    }

    // Exit join in fixed ascending-K order across the 4 simdgroups
    #pragma unroll
    for (uint m = 0u; m < 4u; ++m) {
        if (m >= SIOQ_TM) break;
        #pragma unroll
        for (uint j = 0u; j < pc; ++j) {
            const auto idx = P.get_multidimensional_index(j);
            tg_partials[sgi][uint(idx[1]) * 32u + uint(idx[0])] = C[m][j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgi == 0u) {
            // Each of the 32 lanes reduces 16 rows for column `lane` in ascending SG order
            const uint col_local  = lane;
            const uint col_global = n_base + col_local;
            for (uint r_loc = 0u; r_loc < 16u; ++r_loc) {
                const uint elem = r_loc * 32u + col_local;
                float acc = tg_partials[0][elem];
                acc += tg_partials[1][elem];
                acc += tg_partials[2][elem];
                acc += tg_partials[3][elem];

                if (bench_stream) {
                    if (r_loc == 0u && m == 0u) {
                        C_out[tgid.x * 32u + col_local] = acc;
                    }
                } else {
                    const uint r_global = row_base + (m << 4u) + r_loc;
                    if (r_global < params.M && col_global < params.N) {
                        C_out[ulong(r_global) * ulong(params.N) + ulong(col_global)] = acc;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Instantiate all 8 quarter-step rates for closed ring128 and open_seg
#define SIOQ_INSTANTIATE_LANE(NAME, RQ4, OPEN_F)                                \
    template [[host_name("sioq_lane_" #NAME)]]                                  \
    kernel void sioq_lane_gemm_tmpl<RQ4, OPEN_F>(                               \
        device const half*, device const uint*, device const half*,             \
        device const ushort*, device float*, constant SioqGemmParams&,          \
        uint3, uint, uint);

SIOQ_INSTANTIATE_LANE(ring128_200,  8u, false)
SIOQ_INSTANTIATE_LANE(ring128_225,  9u, false)
SIOQ_INSTANTIATE_LANE(ring128_250, 10u, false)
SIOQ_INSTANTIATE_LANE(ring128_275, 11u, false)
SIOQ_INSTANTIATE_LANE(ring128_300, 12u, false)
SIOQ_INSTANTIATE_LANE(ring128_325, 13u, false)
SIOQ_INSTANTIATE_LANE(ring128_350, 14u, false)
SIOQ_INSTANTIATE_LANE(ring128_400, 16u, false)

SIOQ_INSTANTIATE_LANE(open_200,  8u, true)
SIOQ_INSTANTIATE_LANE(open_225,  9u, true)
SIOQ_INSTANTIATE_LANE(open_250, 10u, true)
SIOQ_INSTANTIATE_LANE(open_275, 11u, true)
SIOQ_INSTANTIATE_LANE(open_300, 12u, true)
SIOQ_INSTANTIATE_LANE(open_325, 13u, true)
SIOQ_INSTANTIATE_LANE(open_350, 14u, true)
SIOQ_INSTANTIATE_LANE(open_400, 16u, true)

// ============================================================================
// 2. Paired w1 (Gate) + w3 (Up) SwiGLU Input-Reuse Kernel: silu(gate) * up
//    Reads A once per K=64 half for both gate and up projections.
// ============================================================================

template <uint RATE_Q4, bool OPEN_CHAIN>
inline void sioq_lane_paired_gate_up_impl(
    device const half*       A,
    device const uint*       W_gate,
    device const half*       scale_gate,
    device const uint*       W_up,
    device const half*       scale_up,
    device float*            C_out,
    constant SioqGemmParams& params,
    threadgroup float*       tg_gate,
    threadgroup float*       tg_up,
    uint3                    tgid,
    uint                     sgi,
    uint                     lane)
{
    constexpr auto shape = matmul2d_descriptor(
        16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<shape, execution_simdgroup> op;

    const uint n_tile     = tgid.x;
    const uint n_base     = n_tile << 5u;
    const uint r_tile     = SIOQ_TM << 4u;
    const uint row_base   = params.row_offset + tgid.y * r_tile;
    const uint total_g128 = params.K >> 7u;
    const uint iters      = max(1u, params.iters);
    const bool bench_stream = (params.flags & SIOQ_FLAG_STREAM_BENCH) != 0u;

    const uint g_start = (total_g128 * sgi) >> 2u;
    const uint g_end   = (total_g128 * (sgi + 1u)) >> 2u;

    tensor<device half, SioqDE2, tensor_inline> a_ten(
        (metal::__tensor_detail::__tensor_data_handle_t<device half>)A,
        SioqDE2(int32_t(bench_stream ? 64u : params.K), int32_t(params.M)));
    auto a0 = a_ten.slice(0, 0);

    auto cb = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto P  = op.template get_destination_cooperative_tensor<
                  metal::remove_addrspace_t<decltype(a0)>,
                  metal::remove_addrspace_t<decltype(cb)>,
                  float>();
    const uint pc = P.get_capacity();
    thread half2* b2 = (thread half2*)&cb[0];

    float C_gate[4][16];
    float C_up[4][16];
    #pragma unroll
    for (uint m = 0u; m < 4u; ++m) {
        if (m < SIOQ_TM) {
            #pragma unroll
            for (uint j = 0u; j < 16u; ++j) {
                C_gate[m][j] = 0.0f;
                C_up[m][j]   = 0.0f;
            }
        }
    }

    constexpr uint GROUP_WORDS = 32u * RATE_Q4;
    const ulong w_tile_base = bench_stream
        ? (ulong(tgid.x * 4u + sgi) * ulong(params.slice_bytes >> 2u))
        : (ulong(n_tile) * ulong(total_g128) * ulong(GROUP_WORDS));
    const bool state12 = (params.flags & SIOQ_FLAG_STATE12) != 0u;
    const uint cb_mode = ((params.flags & SIOQ_FLAG_SUBNORMAL_4096) != 0u) ? 2u
                       : (((params.flags & SIOQ_FLAG_CB_TFQ5_WEYL16) != 0u) ? 1u : 0u);
    const float sub_scale = (cb_mode == 2u) ? 4096.0f : 1.0f;

    for (uint it = 0u; it < iters; ++it) {
        for (uint g = g_start; g < g_end; ++g) {
            const ulong goff = bench_stream
                ? (ulong(g - g_start) * ulong(GROUP_WORDS))
                : (ulong(g) * ulong(GROUP_WORDS));
            const float sc_g = (bench_stream ? 0x1p-6f : float(scale_gate[(n_base >> 7u) * total_g128 + g])) * sub_scale;
            const float sc_u = (bench_stream ? 0x1p-6f : float(scale_up[(n_base >> 7u) * total_g128 + g])) * sub_scale;
            ushort dummy_st_g = 0u;
            ushort dummy_st_u = 0u;

            // Load & run Gate (w1) across both K=64 halves, then reuse L1-hot A for Up (w3)
            // Keeping only one wd[RATE_Q4+1] live halves register pressure and doubles occupancy.
            {
                uint wd_g[RATE_Q4 + 1u];
                sioq_load_stripe_32x128<RATE_Q4>(W_gate + w_tile_base + goff, lane, wd_g);
                wd_g[RATE_Q4] = wd_g[0];
                const int k0 = bench_stream ? 0 : int(g << 7u);
                sioq_trellis_decode_k64<RATE_Q4, OPEN_CHAIN, 0u>(wd_g, dummy_st_g, state12, cb_mode, b2);
                #pragma unroll
                for (uint m = 0u; m < 4u; ++m) {
                    if (m < SIOQ_TM) {
                        auto x = a_ten.slice(k0, int(row_base + (m << 4u)));
                        op.run(x, cb, P);
                        #pragma unroll
                        for (uint j = 0u; j < pc; ++j) {
                            C_gate[m][j] = fma(sc_g, P[j], C_gate[m][j]);
                        }
                    }
                }
                const int k1 = bench_stream ? 0 : int((g << 7u) + 64u);
                sioq_trellis_decode_k64<RATE_Q4, OPEN_CHAIN, 1u>(wd_g, dummy_st_g, state12, cb_mode, b2);
                #pragma unroll
                for (uint m = 0u; m < 4u; ++m) {
                    if (m < SIOQ_TM) {
                        auto x = a_ten.slice(k1, int(row_base + (m << 4u)));
                        op.run(x, cb, P);
                        #pragma unroll
                        for (uint j = 0u; j < pc; ++j) {
                            C_gate[m][j] = fma(sc_g, P[j], C_gate[m][j]);
                        }
                    }
                }
            }
            {
                uint wd_u[RATE_Q4 + 1u];
                sioq_load_stripe_32x128<RATE_Q4>(W_up + w_tile_base + goff, lane, wd_u);
                wd_u[RATE_Q4] = wd_u[0];
                const int k0 = bench_stream ? 0 : int(g << 7u);
                sioq_trellis_decode_k64<RATE_Q4, OPEN_CHAIN, 0u>(wd_u, dummy_st_u, state12, cb_mode, b2);
                #pragma unroll
                for (uint m = 0u; m < 4u; ++m) {
                    if (m < SIOQ_TM) {
                        auto x = a_ten.slice(k0, int(row_base + (m << 4u)));
                        op.run(x, cb, P);
                        #pragma unroll
                        for (uint j = 0u; j < pc; ++j) {
                            C_up[m][j] = fma(sc_u, P[j], C_up[m][j]);
                        }
                    }
                }
                const int k1 = bench_stream ? 0 : int((g << 7u) + 64u);
                sioq_trellis_decode_k64<RATE_Q4, OPEN_CHAIN, 1u>(wd_u, dummy_st_u, state12, cb_mode, b2);
                #pragma unroll
                for (uint m = 0u; m < 4u; ++m) {
                    if (m < SIOQ_TM) {
                        auto x = a_ten.slice(k1, int(row_base + (m << 4u)));
                        op.run(x, cb, P);
                        #pragma unroll
                        for (uint j = 0u; j < pc; ++j) {
                            C_up[m][j] = fma(sc_u, P[j], C_up[m][j]);
                        }
                    }
                }
            }
        }
    }

    #pragma unroll
    for (uint m = 0u; m < 4u; ++m) {
        if (m >= SIOQ_TM) break;
        #pragma unroll
        for (uint j = 0u; j < pc; ++j) {
            const auto idx = P.get_multidimensional_index(j);
            const uint elem = uint(idx[1]) * 32u + uint(idx[0]);
            tg_gate[sgi * 512u + elem] = C_gate[m][j];
            tg_up[sgi * 512u + elem]   = C_up[m][j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgi == 0u) {
            const uint col_local  = lane;
            const uint col_global = n_base + col_local;
            for (uint r_loc = 0u; r_loc < 16u; ++r_loc) {
                const uint elem = r_loc * 32u + col_local;
                float g_val = tg_gate[0u * 512u + elem];
                g_val += tg_gate[1u * 512u + elem];
                g_val += tg_gate[2u * 512u + elem];
                g_val += tg_gate[3u * 512u + elem];

                float u_val = tg_up[0u * 512u + elem];
                u_val += tg_up[1u * 512u + elem];
                u_val += tg_up[2u * 512u + elem];
                u_val += tg_up[3u * 512u + elem];

                // Exact fp32 SwiGLU: silu(gate) * up (guard -Inf overflow in exp)
                const float silu_g = (g_val <= -88.72f) ? 0.0f : (g_val / (1.0f + exp(-g_val)));
                const float swiglu = silu_g * u_val;

                if (bench_stream) {
                    if (r_loc == 0u && m == 0u) {
                        C_out[tgid.x * 32u + col_local] = swiglu;
                    }
                } else {
                    const uint r_global = row_base + (m << 4u) + r_loc;
                    if (r_global < params.M && col_global < params.N) {
                        C_out[ulong(r_global) * ulong(params.N) + ulong(col_global)] = swiglu;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void sioq_lane_paired_gate_up(
    device const half*       A          [[buffer(0)]],
    device const uint*       W_gate     [[buffer(1)]],
    device const half*       scale_gate [[buffer(2)]],
    device const uint*       W_up       [[buffer(3)]],
    device const half*       scale_up   [[buffer(4)]],
    device float*            C_out      [[buffer(5)]],
    constant SioqGemmParams& params     [[buffer(6)]],
    uint3                    tgid       [[threadgroup_position_in_grid]],
    uint                     sgi        [[simdgroup_index_in_threadgroup]],
    uint                     lane       [[thread_index_in_simdgroup]])
{
    threadgroup float tg_gate[4 * 512];
    threadgroup float tg_up[4 * 512];
    switch (params.rate_q4) {
        case  8u: sioq_lane_paired_gate_up_impl< 8u, false>(A, W_gate, scale_gate, W_up, scale_up, C_out, params, tg_gate, tg_up, tgid, sgi, lane); break;
        case  9u: sioq_lane_paired_gate_up_impl< 9u, false>(A, W_gate, scale_gate, W_up, scale_up, C_out, params, tg_gate, tg_up, tgid, sgi, lane); break;
        case 10u: sioq_lane_paired_gate_up_impl<10u, false>(A, W_gate, scale_gate, W_up, scale_up, C_out, params, tg_gate, tg_up, tgid, sgi, lane); break;
        case 11u: sioq_lane_paired_gate_up_impl<11u, false>(A, W_gate, scale_gate, W_up, scale_up, C_out, params, tg_gate, tg_up, tgid, sgi, lane); break;
        case 13u: sioq_lane_paired_gate_up_impl<13u, false>(A, W_gate, scale_gate, W_up, scale_up, C_out, params, tg_gate, tg_up, tgid, sgi, lane); break;
        case 14u: sioq_lane_paired_gate_up_impl<14u, false>(A, W_gate, scale_gate, W_up, scale_up, C_out, params, tg_gate, tg_up, tgid, sgi, lane); break;
        case 16u: sioq_lane_paired_gate_up_impl<16u, false>(A, W_gate, scale_gate, W_up, scale_up, C_out, params, tg_gate, tg_up, tgid, sgi, lane); break;
        default:  sioq_lane_paired_gate_up_impl<12u, false>(A, W_gate, scale_gate, W_up, scale_up, C_out, params, tg_gate, tg_up, tgid, sgi, lane); break;
    }
}

// ============================================================================
// 3. Single M=16 NAX Grouped MoE Indirect Kernel (Decode & Prefill)
//    Consumes address-sorted SioqMoeJob[] + grouped_rows[] + grouped_weights[].
//    Grid: (N / 32, num_jobs, 1), Threads/TG: (128, 1, 1)
// ============================================================================

template <uint RATE_Q4>
inline void sioq_lane_moe_m16_indirect_impl(
    device const half*       A,
    device const uint*       W_bank,
    device const half*       tile_scales_bank,
    device const SioqMoeJob* jobs,
    device const uint*       grouped_rows,
    device const float*      grouped_weights,
    device float*            C_out,
    constant SioqGemmParams& params,
    threadgroup half*        tg_a_all,
    threadgroup float*       tg_partials,
    uint3                    tgid,
    uint                     sgi,
    uint                     lane)
{
    const uint job_idx = tgid.y;
    if (job_idx >= params.num_jobs) {
        return;
    }

    const SioqMoeJob job = jobs[job_idx];
    const uint n_tile     = tgid.x;
    const uint n_base     = n_tile << 5u;
    const uint total_g128 = params.K >> 7u;
    const uint g_start    = (total_g128 * sgi) >> 2u;
    const uint g_end      = (total_g128 * (sgi + 1u)) >> 2u;

    constexpr auto shape = matmul2d_descriptor(
        16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<shape, execution_simdgroup> op;

    // Per-SG 16x64 threadgroup tile (2 KiB) preserves exact K=64 NAX 0-ULP contract
    threadgroup half* tg_a = tg_a_all + sgi * (16u * 64u);
    tensor<threadgroup half, SioqDE2, tensor_inline> a_tg(
        (metal::__tensor_detail::__tensor_data_handle_t<threadgroup half>)tg_a,
        SioqDE2(64, 16));
    auto cb = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto P  = op.template get_destination_cooperative_tensor<
                  metal::remove_addrspace_t<decltype(a_tg)>,
                  metal::remove_addrspace_t<decltype(cb)>,
                  float>();
    const uint pc     = P.get_capacity();
    thread half2* b2  = (thread half2*)&cb[0];

    constexpr uint GROUP_WORDS = 32u * RATE_Q4;
    const ulong expert_word_base = ulong(job.expert_id) * ulong(params.stride_expert >> 2u);
    const ulong tile_word_base   = expert_word_base + ulong(n_tile) * ulong(total_g128) * ulong(GROUP_WORDS);
    const ulong expert_scale_base = ulong(job.expert_id) * ulong(max(1u, (params.N + 127u) >> 7u)) * ulong(total_g128);
    const uint cb_mode = ((params.flags & SIOQ_FLAG_SUBNORMAL_4096) != 0u) ? 2u
                       : (((params.flags & SIOQ_FLAG_CB_TFQ5_WEYL16) != 0u) ? 1u : 0u);
    const float sub_scale = (cb_mode == 2u) ? 4096.0f : 1.0f;

    for (uint mt = 0u; mt < job.m_tiles; ++mt) {
        const uint tok_base = mt << 4u;
        const uint rem_toks = (tok_base < job.token_count)
                            ? min(16u, job.token_count - tok_base)
                            : 0u;

        // Pre-resolve the 16 source row indices for this M=16 tile
        uint src_rows[16];
        #pragma unroll
        for (uint r = 0u; r < 16u; ++r) {
            src_rows[r] = (r < rem_toks) ? grouped_rows[job.token_offset + tok_base + r] : 0u;
        }

        float C[16];
        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            C[j] = 0.0f;
        }

        for (uint g = g_start; g < g_end; ++g) {
            uint wd[RATE_Q4 + 1u];
            sioq_load_stripe_32x128<RATE_Q4>(
                W_bank + tile_word_base + ulong(g) * ulong(GROUP_WORDS), lane, wd);
            wd[RATE_Q4] = wd[0];

            const float sc = float(tile_scales_bank[expert_scale_base + (n_base >> 7u) * total_g128 + g]) * sub_scale;
            ushort dummy_st = 0u;

            const bool state12 = (params.flags & SIOQ_FLAG_STATE12) != 0u;
            // Half 0 (k = 0..63)
            {
                sioq_trellis_decode_k64<RATE_Q4, false, 0u>(wd, dummy_st, state12, cb_mode, b2);
                const uint k_col = (g << 7u);
                #pragma unroll
                for (uint r_loc = 0u; r_loc < 16u; ++r_loc) {
                    const uint k_off = lane << 1u;
                    const half2 v = (r_loc < rem_toks)
                        ? ((const device half2*)(A + ulong(src_rows[r_loc]) * ulong(params.K) + ulong(k_col)))[lane]
                        : half2(0.0h);
                    tg_a[r_loc * 64u + k_off + 0u] = v.x;
                    tg_a[r_loc * 64u + k_off + 1u] = v.y;
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                op.run(a_tg, cb, P);
                #pragma unroll
                for (uint j = 0u; j < pc; ++j) {
                    C[j] = fma(sc, P[j], C[j]);
                }
            }
            // Half 1 (k = 64..127)
            {
                sioq_trellis_decode_k64<RATE_Q4, false, 1u>(wd, dummy_st, state12, cb_mode, b2);
                const uint k_col = (g << 7u) + 64u;
                #pragma unroll
                for (uint r_loc = 0u; r_loc < 16u; ++r_loc) {
                    const uint k_off = lane << 1u;
                    const half2 v = (r_loc < rem_toks)
                        ? ((const device half2*)(A + ulong(src_rows[r_loc]) * ulong(params.K) + ulong(k_col)))[lane]
                        : half2(0.0h);
                    tg_a[r_loc * 64u + k_off + 0u] = v.x;
                    tg_a[r_loc * 64u + k_off + 1u] = v.y;
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                op.run(a_tg, cb, P);
                #pragma unroll
                for (uint j = 0u; j < pc; ++j) {
                    C[j] = fma(sc, P[j], C[j]);
                }
            }
        }

        // Fixed ascending-K fp32 join at exit of this M=16 MoE tile
        #pragma unroll
        for (uint j = 0u; j < pc; ++j) {
            const auto idx = P.get_multidimensional_index(j);
            tg_partials[sgi * 512u + uint(idx[1]) * 32u + uint(idx[0])] = C[j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgi == 0u) {
            const uint col_local  = lane;
            const uint col_global = n_base + col_local;
            if (col_global < params.N) {
                for (uint r_loc = 0u; r_loc < rem_toks; ++r_loc) {
                    const uint elem = r_loc * 32u + col_local;
                    float acc = tg_partials[0u * 512u + elem];
                    acc += tg_partials[1u * 512u + elem];
                    acc += tg_partials[2u * 512u + elem];
                    acc += tg_partials[3u * 512u + elem];
                    const uint assign_idx = job.token_offset + tok_base + r_loc;
                    const float gw = grouped_weights[assign_idx];
                    C_out[ulong(assign_idx) * ulong(params.N) + ulong(col_global)] = acc * gw;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void sioq_lane_moe_m16_indirect(
    device const half*       A                [[buffer(0)]],
    device const uint*       W_bank           [[buffer(1)]],
    device const half*       tile_scales_bank [[buffer(2)]],
    device const SioqMoeJob* jobs             [[buffer(3)]],
    device const uint*       grouped_rows     [[buffer(4)]],
    device const float*      grouped_weights  [[buffer(5)]],
    device float*            C_out            [[buffer(6)]],
    constant SioqGemmParams& params           [[buffer(7)]],
    uint3                    tgid             [[threadgroup_position_in_grid]],
    uint                     sgi              [[simdgroup_index_in_threadgroup]],
    uint                     lane             [[thread_index_in_simdgroup]])
{
    threadgroup half  tg_a[4 * 16 * 64];
    threadgroup float tg_partials[4 * 512];
    switch (params.rate_q4) {
        case  8u: sioq_lane_moe_m16_indirect_impl< 8u>(A, W_bank, tile_scales_bank, jobs, grouped_rows, grouped_weights, C_out, params, tg_a, tg_partials, tgid, sgi, lane); break;
        case  9u: sioq_lane_moe_m16_indirect_impl< 9u>(A, W_bank, tile_scales_bank, jobs, grouped_rows, grouped_weights, C_out, params, tg_a, tg_partials, tgid, sgi, lane); break;
        case 10u: sioq_lane_moe_m16_indirect_impl<10u>(A, W_bank, tile_scales_bank, jobs, grouped_rows, grouped_weights, C_out, params, tg_a, tg_partials, tgid, sgi, lane); break;
        case 11u: sioq_lane_moe_m16_indirect_impl<11u>(A, W_bank, tile_scales_bank, jobs, grouped_rows, grouped_weights, C_out, params, tg_a, tg_partials, tgid, sgi, lane); break;
        case 13u: sioq_lane_moe_m16_indirect_impl<13u>(A, W_bank, tile_scales_bank, jobs, grouped_rows, grouped_weights, C_out, params, tg_a, tg_partials, tgid, sgi, lane); break;
        case 14u: sioq_lane_moe_m16_indirect_impl<14u>(A, W_bank, tile_scales_bank, jobs, grouped_rows, grouped_weights, C_out, params, tg_a, tg_partials, tgid, sgi, lane); break;
        case 16u: sioq_lane_moe_m16_indirect_impl<16u>(A, W_bank, tile_scales_bank, jobs, grouped_rows, grouped_weights, C_out, params, tg_a, tg_partials, tgid, sgi, lane); break;
        default:  sioq_lane_moe_m16_indirect_impl<12u>(A, W_bank, tile_scales_bank, jobs, grouped_rows, grouped_weights, C_out, params, tg_a, tg_partials, tgid, sgi, lane); break;
    }
}

// ============================================================================
// 4. Hardware Right Cooperative Tensor Layout Probe (32 lanes x 64 half slots)
//    Writes packed (n_loc << 8 | k_loc) for each (lane, slot) so CPU encoder
//    parity tests align 100% with the exact live M5 NAX hardware lane layout.
// ============================================================================

kernel void sioq_probe_cb_layout(
    device ushort* out_nk [[buffer(0)]],
    uint           lane   [[thread_index_in_simdgroup]])
{
    constexpr auto shape = matmul2d_descriptor(
        16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<shape, execution_simdgroup> op;
    auto cb = op.template get_right_input_cooperative_tensor<half, half, float>();
    const uint cap = cb.get_capacity();
    for (uint i = 0u; i < cap; ++i) {
        const auto idx = cb.get_multidimensional_index(i);
        out_nk[lane * 64u + i] = ushort((uint(idx[1]) << 8u) | uint(idx[0]));
    }
}

// ============================================================================
// 5. SIOQ v6.1 Fused sv * FWHT-128 Epilogue Lane Kernel (TFQ5-style)
//    - Grid: (N / 128, ceil(R / R_tile), 1), Threads/TG: (128, 1, 1)
//    - 4 simdgroups each own 32 consecutive output cols of one 128-col block
//      and run the full K-loop 100% in register-operand `cb` (0 TG barriers!).
//    - Exit scatters 16x128 float tile into 8 KiB union TG SRAM, then runs
//      in-register 32-lane Sylvester FWHT-128 + D_L sign multiply (`sv_signs`)
//      before storing unrotated outputs directly (eliminates separate unrot!).
// ============================================================================

inline void sioq_fwht128_simd4(thread float4& v, uint lane) {
    #pragma unroll
    for (ushort d = 1u; d <= 16u; d <<= 1u) {
        const float ox = simd_shuffle_xor(v.x, d);
        const float oy = simd_shuffle_xor(v.y, d);
        const float oz = simd_shuffle_xor(v.z, d);
        const float ow = simd_shuffle_xor(v.w, d);
        const bool lo = (lane & d) == 0u;
        v.x = lo ? (v.x + ox) : (ox - v.x);
        v.y = lo ? (v.y + oy) : (oy - v.y);
        v.z = lo ? (v.z + oz) : (oz - v.z);
        v.w = lo ? (v.w + ow) : (ow - v.w);
    }
    const float a0 = v.x + v.y, b0 = v.x - v.y;
    const float a1 = v.z + v.w, b1 = v.z - v.w;
    constexpr float inv = 0.08838834764831845f; // 1 / sqrt(128)
    v = float4((a0 + a1) * inv, (b0 + b1) * inv, (a0 - a1) * inv, (b0 - b1) * inv);
}

template <uint RATE_Q4, bool OPEN_CHAIN>
kernel void sioq_lane_gemm_sv_tmpl(
    device const half*       A          [[buffer(0)]],
    device const uint*       W_striped  [[buffer(1)]],
    device const half*       tile_scale [[buffer(2)]],
    device const ushort*     open_seeds [[buffer(3)]],
    device const half*       sv_signs   [[buffer(4)]], // [N] left FWHT-128 signs (+1/-1)
    device float*            C_out      [[buffer(5)]],
    constant SioqGemmParams& params     [[buffer(6)]],
    uint3                    tgid       [[threadgroup_position_in_grid]],
    uint                     sgi        [[simdgroup_index_in_threadgroup]],
    uint                     lane       [[thread_index_in_simdgroup]])
{
    threadgroup float tg_out[16u * 128u]; // 8 KiB union epilogue buffer

    constexpr auto shape = matmul2d_descriptor(
        16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<shape, execution_simdgroup> op;

    const uint blk128     = tgid.x;
    const uint n_blk_base = blk128 << 7u;
    const uint n_tile_idx = (blk128 << 2u) + sgi;
    const uint n_base     = n_tile_idx << 5u;
    const uint row_base   = params.row_offset + tgid.y * (SIOQ_TM << 4u);
    const uint total_g128 = params.K >> 7u;
    constexpr uint GROUP_WORDS = 32u * RATE_Q4;
    const bool state12    = (params.flags & SIOQ_FLAG_STATE12) != 0u;
    const bool apply_sv   = (params.flags & SIOQ_FLAG_FUSED_SV_FWHT) != 0u;
    const uint cb_mode    = ((params.flags & SIOQ_FLAG_SUBNORMAL_4096) != 0u) ? 2u
                          : (((params.flags & SIOQ_FLAG_CB_TFQ5_WEYL16) != 0u) ? 1u : 0u);
    const float sub_scale = (cb_mode == 2u) ? 4096.0f : 1.0f;

    tensor<device half, SioqDE2, tensor_inline> a_ten(
        (metal::__tensor_detail::__tensor_data_handle_t<device half>)A,
        SioqDE2(int32_t(params.K), int32_t(params.M)));
    auto a0 = a_ten.slice(0, 0);

    auto cb = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto P  = op.template get_destination_cooperative_tensor<
                  metal::remove_addrspace_t<decltype(a0)>,
                  metal::remove_addrspace_t<decltype(cb)>,
                  float>();
    const uint pc = P.get_capacity();
    thread half2* b2 = (thread half2*)&cb[0];

    float C[4][16];
    #pragma unroll
    for (uint m = 0u; m < 4u; ++m) {
        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) C[m][j] = 0.0f;
    }

    const ulong w_tile_word_base = ulong(n_tile_idx) * ulong(total_g128) * ulong(GROUP_WORDS);
    uint wd[RATE_Q4 + 1u];

    for (uint g = 0u; g < total_g128; ++g) {
        sioq_load_stripe_32x128<RATE_Q4>(
            W_striped + w_tile_word_base + ulong(g) * ulong(GROUP_WORDS), lane, wd);
        wd[RATE_Q4] = wd[0];

        const float sc = float(tile_scale[blk128 * total_g128 + g]) * sub_scale;
        ushort open_st = 0u;
        if constexpr (OPEN_CHAIN) {
            open_st = open_seeds[(n_base + lane) * total_g128 + g];
        }

        // Half 0 (k = 0..63)
        {
            sioq_trellis_decode_k64<RATE_Q4, OPEN_CHAIN, 0u>(wd, open_st, state12, cb_mode, b2);
            const int k_col0 = int(g << 7u);
            #pragma unroll
            for (uint m = 0u; m < 4u; ++m) {
                if (m < SIOQ_TM) {
                    auto x = a_ten.slice(k_col0, int(row_base + (m << 4u)));
                    op.run(x, cb, P);
                    #pragma unroll
                    for (uint j = 0u; j < pc; ++j) {
                        C[m][j] = fma(sc, P[j], C[m][j]);
                    }
                }
            }
        }
        // Half 1 (k = 64..127)
        {
            sioq_trellis_decode_k64<RATE_Q4, OPEN_CHAIN, 1u>(wd, open_st, state12, cb_mode, b2);
            const int k_col1 = int((g << 7u) + 64u);
            #pragma unroll
            for (uint m = 0u; m < 4u; ++m) {
                if (m < SIOQ_TM) {
                    auto x = a_ten.slice(k_col1, int(row_base + (m << 4u)));
                    op.run(x, cb, P);
                    #pragma unroll
                    for (uint j = 0u; j < pc; ++j) {
                        C[m][j] = fma(sc, P[j], C[m][j]);
                    }
                }
            }
        }
    }

    // Fused epilogue: scatter 4 x (16x32) -> 16x128 TG tile, apply FWHT-128 + sv_signs, store!
    const uint sv_col = n_blk_base + (lane << 2u);
    const float4 sv4 = (apply_sv && (sv_col + 3u) < params.N)
        ? float4(*reinterpret_cast<const device half4*>(sv_signs + sv_col))
        : float4(1.0f);

    #pragma unroll
    for (uint m = 0u; m < 4u; ++m) {
        if (m >= SIOQ_TM) break;
        #pragma unroll
        for (uint j = 0u; j < pc; ++j) {
            const auto idx = P.get_multidimensional_index(j);
            tg_out[uint(idx[1]) * 128u + (sgi << 5u) + uint(idx[0])] = C[m][j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            const uint r_loc = sgi + (k << 2u);
            const uint r_global = row_base + (m << 4u) + r_loc;
            if (r_global < params.M && (n_blk_base + (lane << 2u) + 3u) < params.N) {
                float4 v = *reinterpret_cast<const threadgroup float4*>(tg_out + r_loc * 128u + (lane << 2u));
                if (apply_sv) {
                    sioq_fwht128_simd4(v, lane);
                    v *= sv4;
                }
                *reinterpret_cast<device float4*>(C_out + ulong(r_global) * ulong(params.N) + ulong(n_blk_base + (lane << 2u))) = v;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define SIOQ_INSTANTIATE_LANE_SV(NAME, RQ4, OPEN_F)                             \
    template [[host_name("sioq_lane_" #NAME "_sv")]]                            \
    kernel void sioq_lane_gemm_sv_tmpl<RQ4, OPEN_F>(                            \
        device const half*, device const uint*, device const half*,             \
        device const ushort*, device const half*, device float*,                \
        constant SioqGemmParams&, uint3, uint, uint);

SIOQ_INSTANTIATE_LANE_SV(ring128_200,  8u, false)
SIOQ_INSTANTIATE_LANE_SV(ring128_250, 10u, false)
SIOQ_INSTANTIATE_LANE_SV(ring128_300, 12u, false)
SIOQ_INSTANTIATE_LANE_SV(ring128_400, 16u, false)
SIOQ_INSTANTIATE_LANE_SV(open_250,    10u, true)
SIOQ_INSTANTIATE_LANE_SV(open_300,    12u, true)
SIOQ_INSTANTIATE_LANE_SV(open_400,    16u, true)

// ============================================================================
// 5. SIOQ v6.2 STQ PAIR1 NAX GEMM with Post-MMA * 4096.0f Epilogue Fold &
//    Branchless uint3 Funnel Readers (N4 / ddalcu/mlx-serve#1369)
//    Supports all 21 PAIR1 rates (RATE_N in 24..64 bits per 16-weight pair block,
//    i.e. 1.50..4.00 bpw) with zero per-pair * half2(4096.0h) in the MMA loop.
// ============================================================================
template <uint RATE_N>
kernel void sioq_lane_stq_pair1_gemm_tmpl(
    device const half*       A          [[buffer(0)]],
    device const uint*       W_pair1    [[buffer(1)]],
    device const half*       tile_scale [[buffer(2)]],
    device float*            C_out      [[buffer(3)]],
    constant SioqGemmParams& params     [[buffer(4)]],
    uint3                    tgid       [[threadgroup_position_in_grid]],
    uint                     sgi        [[simdgroup_index_in_threadgroup]],
    uint                     lane       [[thread_index_in_simdgroup]])
{
    threadgroup float tg_partials[4][16 * 32];

    constexpr auto shape = matmul2d_descriptor(
        16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<shape, execution_simdgroup> op;

    const uint n_tile     = tgid.x;
    const uint n_base     = n_tile << 5u;
    const uint r_tile     = SIOQ_TM << 4u;
    const uint row_base   = params.row_offset + tgid.y * r_tile;
    const uint total_g128 = params.K >> 7u;
    const uint g_start    = (total_g128 * sgi) >> 2u;
    const uint g_end      = (total_g128 * (sgi + 1u)) >> 2u;

    tensor<device half, SioqDE2, tensor_inline> a_ten(
        (metal::__tensor_detail::__tensor_data_handle_t<device half>)A,
        SioqDE2(int32_t(params.K), int32_t(params.M)));
    auto a0 = a_ten.slice(0, 0);

    auto cb = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto P  = op.template get_destination_cooperative_tensor<
                  metal::remove_addrspace_t<decltype(a0)>,
                  metal::remove_addrspace_t<decltype(cb)>,
                  float>();
    const uint pc = P.get_capacity();
    thread half2* b2 = (thread half2*)&cb[0];

    float C[4][16];
    #pragma unroll
    for (uint m = 0u; m < 4u; ++m) {
        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) C[m][j] = 0.0f;
    }

    // Each 32-lane x 128-col super-group stores 8 blocks of RATE_N bits per lane in
    // coalesced 32-lane stripes (RATE_Q4 = RATE_N / 4 words per lane = 2 * words_per_half).
    // For each 16-weight block, RATE_N <= 64 bits + 16-bit state window <= 80 bits fits
    // cleanly inside a 96-bit uint3 register funnel with zero wraparound.
    // NOTE: Requires MTLMathModeSafe (no FP16 subnormal FTZ) when compiling pipelines.
    constexpr uint RATE_Q4        = RATE_N >> 2u;
    constexpr uint words_per_half = (4u * RATE_N + 31u) >> 5u;
    static_assert(words_per_half * 2u == RATE_Q4, "PAIR1 RATE_N must be a multiple of 8");
    constexpr uint GROUP_WORDS    = 32u * RATE_Q4;
    constexpr uint TOTAL_BITS     = 32u * RATE_Q4;
    const ulong w_tile_word_base  = ulong(n_tile) * ulong(total_g128) * ulong(GROUP_WORDS);

    for (uint g = g_start; g < g_end; ++g) {
        uint wd[RATE_Q4 + 2u];
        sioq_load_stripe_32x128<RATE_Q4>(
            W_pair1 + w_tile_word_base + ulong(g) * ulong(GROUP_WORDS), lane, wd);
        wd[RATE_Q4]      = wd[0]; // Closed circular ring seam wrap
        wd[RATE_Q4 + 1u] = wd[1];

        const float sc = float(tile_scale[(n_base >> 7u) * total_g128 + g]) * 4096.0f;
        #pragma unroll
        for (uint half_idx = 0u; half_idx < 2u; ++half_idx) {
            #pragma unroll
            for (uint blk = 0u; blk < 4u; ++blk) {
                const uint blk16   = (half_idx << 2u) + blk;
                const uint rev_lo  = TOTAL_BITS - (blk16 + 1u) * RATE_N;
                const uint base_wi = rev_lo >> 5u;
                const uint base_bi = base_wi << 5u;
                const uint3 w3 = uint3(wd[base_wi], wd[base_wi + 1u], wd[base_wi + 2u]);
                #pragma unroll
                for (uint p = 0u; p < 8u; ++p) {
                    const uint step0 = (blk16 << 4u) + (p << 1u);
                    const uint bo0   = sioq_rate_rev_bit_offset<RATE_Q4>(step0) - base_bi;
                    const uint bo1   = sioq_rate_rev_bit_offset<RATE_Q4>(step0 + 1u) - base_bi;
                    const ushort s0  = sioq_funnel_read_u16_u3(w3, bo0);
                    const ushort s1  = sioq_funnel_read_u16_u3(w3, bo1);
                    b2[(blk << 3u) + p] = sioq_stq_subnormal4096_to_half2(s0, s1);
                }
            }
            const int k_col = int((g << 7u) + (half_idx << 6u));
            #pragma unroll
            for (uint m = 0u; m < 4u; ++m) {
                if (m < SIOQ_TM) {
                    auto x = a_ten.slice(k_col, int(row_base + (m << 4u)));
                    op.run(x, cb, P);
                    #pragma unroll
                    for (uint j = 0u; j < pc; ++j) {
                        C[m][j] = fma(sc, P[j], C[m][j]);
                    }
                }
            }
        }
    }

    #pragma unroll
    for (uint m = 0u; m < 4u; ++m) {
        if (m >= SIOQ_TM) break;
        #pragma unroll
        for (uint j = 0u; j < pc; ++j) {
            const auto idx = P.get_multidimensional_index(j);
            tg_partials[sgi][uint(idx[1]) * 32u + uint(idx[0])] = C[m][j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgi == 0u) {
            #pragma unroll
            for (uint r = 0u; r < 16u; ++r) {
                const uint gr = row_base + (m << 4u) + r;
                const uint gc = n_base + lane;
                if (gr < params.M && gc < params.N) {
                    const uint o = r * 32u + lane;
                    const float sum = ((tg_partials[0][o] + tg_partials[1][o])
                                     + tg_partials[2][o]) + tg_partials[3][o];
                    C_out[ulong(gr) * ulong(params.N) + ulong(gc)] = sum;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define SIOQ_INSTANTIATE_STQ_PAIR1(NAME, RN)                                    \
    template [[host_name("sioq_lane_stq_pair1_" #NAME)]]                        \
    kernel void sioq_lane_stq_pair1_gemm_tmpl<RN>(                              \
        device const half*, device const uint*, device const half*,             \
        device float*, constant SioqGemmParams&, uint3, uint, uint);

SIOQ_INSTANTIATE_STQ_PAIR1(n24, 24u)
SIOQ_INSTANTIATE_STQ_PAIR1(n32, 32u)
SIOQ_INSTANTIATE_STQ_PAIR1(n40, 40u)
SIOQ_INSTANTIATE_STQ_PAIR1(n48, 48u)
SIOQ_INSTANTIATE_STQ_PAIR1(n56, 56u)
SIOQ_INSTANTIATE_STQ_PAIR1(n64, 64u)
