// ============================================================================
// SIOQ v5 Profile P3 (Uniform-4b SWAR INT8) & Fused RotAddNorm Kernels
// ----------------------------------------------------------------------------
// 1. sioq_p3_uniform4_int8         : Exact row-major Uniform-4b SWAR INT8
//                                    (int8_t x reg int8_t -> int32_t, K=64/call,
//                                     2-op SWAR, K <= 131,008 exact, 0-ULP vs CPU)
// 2. sioq_p3_uniform4_int8_striped : Zero-TG-mem striped SWAR INT8 (217 TOPS peak)
// 3. sioq_fused_rot_add_norm       : One-dispatch residual += x; RMSNorm; D_R * H_128
//                                    via sioq_simd_fwht128 + optional P3 INT8 quant
// ============================================================================

#include "sioq_common.h"

struct SioqRotAddNormParams {
    uint  num_rows;
    uint  hidden_dim;  // Multiple of 128
    float eps;         // RMSNorm epsilon (e.g. 1e-6f)
    uint  emit_int8;   // 1 = also write row-local INT8 + fp32 row_scales for P3
};

// ============================================================================
// 1. Profile P3 Uniform-4b SWAR INT8 GEMM (Portable 0-ULP Exact)
//    Weight layout: [N, K/2] row-major packed u4 (matching sioq_quantize_p3_uniform4)
//    Grid: (N / 32, ceil(R / R_tile), 1), Threads/TG: (128, 1, 1)
// ============================================================================

kernel void sioq_p3_uniform4_int8(
    device const int8_t*     A_i8           [[buffer(0)]],
    device const uchar*      W_u4           [[buffer(1)]],
    device const float*      act_row_scales [[buffer(2)]],
    device const float*      w_row_scales   [[buffer(3)]],
    device float*            C_out          [[buffer(4)]],
    constant SioqGemmParams& params         [[buffer(5)]],
    uint3                    tgid           [[threadgroup_position_in_grid]],
    uint                     sgi            [[simdgroup_index_in_threadgroup]],
    uint                     lane           [[thread_index_in_simdgroup]])
{
    // Exact int32 overflow safety guard (max |dot| <= 131008 * 128 * 8 << INT32_MAX)
    if (params.K > SIOQ_INT8_K_MAX_CONST) {
        return;
    }

    // Per-SG 2 KiB weight unpack scratch (8 KiB total) + 8 KiB exit join buffer = 16 KiB TG
    threadgroup int8_t  tg_w[4][32 * 64];
    threadgroup int32_t tg_partials_i32[4][16 * 32];

    constexpr auto shape = matmul2d_descriptor(
        16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<shape, execution_simdgroup> op;

    const uint n_tile    = tgid.x;
    const uint n_base    = n_tile << 5u;
    const uint r_tile    = SIOQ_TM << 4u;
    const uint row_base  = params.row_offset + tgid.y * r_tile;
    const uint total_g64 = params.K >> 6u;
    const uint iters     = max(1u, params.iters);
    const bool bench_stream = (params.flags & SIOQ_FLAG_STREAM_BENCH) != 0u;

    const uint g_start = (total_g64 * sgi) >> 2u;
    const uint g_end   = (total_g64 * (sgi + 1u)) >> 2u;

    tensor<device int8_t, SioqDE2, tensor_inline> a_ten(
        (metal::__tensor_detail::__tensor_data_handle_t<device int8_t>)A_i8,
        SioqDE2(int32_t(bench_stream ? 64u : params.K), int32_t(params.M)));
    auto a0 = a_ten.slice(0, 0);

    auto cb = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto P  = op.template get_destination_cooperative_tensor<
                  metal::remove_addrspace_t<decltype(a0)>,
                  metal::remove_addrspace_t<decltype(cb)>,
                  int32_t>();
    const uint cb_cap = cb.get_capacity();
    const uint pc     = P.get_capacity();
    thread uint* bw   = (thread uint*)&cb[0];

    int32_t C[4][16];
    #pragma unroll
    for (uint m = 0u; m < 4u; ++m) {
        if (m < SIOQ_TM) {
            #pragma unroll
            for (uint j = 0u; j < 16u; ++j) {
                C[m][j] = 0;
            }
        }
    }

    const ulong row_bytes = ulong(params.K >> 1u);
    constexpr ulong BLK_BYTES = 32ul * 64ul / 2ul; // 1024 B
    const ulong stream_base = ulong(tgid.x * 4u + sgi) * ulong(params.slice_bytes);

    for (uint it = 0u; it < iters; ++it) {
        if (it > 0u) {
            #pragma unroll
            for (uint m = 0u; m < 4u; ++m) {
                if (m < SIOQ_TM) {
                    #pragma unroll
                    for (uint j = 0u; j < 16u; ++j) {
                        C[m][j] = 0;
                    }
                }
            }
        }
        for (uint g = g_start; g < g_end; ++g) {
            if (bench_stream) {
                // Direct register SWAR unpack (matches stage3 VAR=3 LTI=1)
                const device uint4* wp4 = (const device uint4*)(W_u4 + stream_base + ulong(g - g_start) * BLK_BYTES);
                const uint4 v0 = wp4[lane];
                const uint4 v1 = wp4[32u + lane];
                const uint wd[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
                #pragma unroll
                for (uint w = 0u; w < 8u; ++w) {
                    const uint lo = wd[w] & 0x0F0F0F0Fu;
                    const uint hi = (wd[w] >> 4u) & 0x0F0F0F0Fu;
                    bw[2u * w + 0u] = sioq_swar_u4_to_i8x4(lo);
                    bw[2u * w + 1u] = sioq_swar_u4_to_i8x4(hi);
                }
            } else {
                // Row-major exact parity unpack via 2-op SWAR into per-SG scratch
                const uint row_n = n_base + lane;
                if (row_n < params.N) {
                    const device uint* src_w = (const device uint*)(W_u4 + ulong(row_n) * row_bytes + ulong(g) * 32ul);
                    threadgroup int8_t* dst_row = &tg_w[sgi][lane * 64u];
                    #pragma unroll
                    for (uint w = 0u; w < 8u; ++w) {
                        const uint word  = src_w[w];
                        const uint lo_i8 = sioq_swar_u4_to_i8x4(word & 0x0F0F0F0Fu);
                        const uint hi_i8 = sioq_swar_u4_to_i8x4((word >> 4u) & 0x0F0F0F0Fu);
                        const uint base_k = w << 3u;
                        #pragma unroll
                        for (uint b = 0u; b < 4u; ++b) {
                            dst_row[base_k + (b << 1u) + 0u] = int8_t((lo_i8 >> (8u * b)) & 0xFFu);
                            dst_row[base_k + (b << 1u) + 1u] = int8_t((hi_i8 >> (8u * b)) & 0xFFu);
                        }
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);

                #pragma unroll
                for (uint i = 0u; i < cb_cap; ++i) {
                    const auto idx = cb.get_multidimensional_index(i);
                    cb[i] = tg_w[sgi][uint(idx[1]) * 64u + uint(idx[0])];
                }
            }

            const int k_col = bench_stream ? 0 : int(g << 6u);
            #pragma unroll
            for (uint m = 0u; m < 4u; ++m) {
                if (m < SIOQ_TM) {
                    auto x = a_ten.slice(k_col, int(row_base + (m << 4u)));
                    op.run(x, cb, P);
                    #pragma unroll
                    for (uint j = 0u; j < pc; ++j) {
                        C[m][j] += P[j];
                    }
                }
            }
        }
    }

    // Exact int32 join across the 4 simdgroups + fp32 row-scale epilogue
    #pragma unroll
    for (uint m = 0u; m < 4u; ++m) {
        if (m >= SIOQ_TM) break;
        #pragma unroll
        for (uint j = 0u; j < pc; ++j) {
            const auto idx = P.get_multidimensional_index(j);
            tg_partials_i32[sgi][uint(idx[1]) * 32u + uint(idx[0])] = C[m][j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgi == 0u) {
            const uint col_local  = lane;
            const uint col_global = n_base + col_local;
            const float w_sc = (!bench_stream && col_global < params.N) ? w_row_scales[col_global] : 1.0f;

            for (uint r_loc = 0u; r_loc < 16u; ++r_loc) {
                const uint elem = r_loc * 32u + col_local;
                int32_t acc = tg_partials_i32[0][elem];
                acc += tg_partials_i32[1][elem];
                acc += tg_partials_i32[2][elem];
                acc += tg_partials_i32[3][elem];

                if (bench_stream) {
                    if (r_loc == 0u && m == 0u) {
                        C_out[tgid.x * 32u + col_local] = float(acc);
                    }
                } else {
                    const uint r_global = row_base + (m << 4u) + r_loc;
                    if (r_global < params.M && col_global < params.N) {
                        // Deterministic order matching CPU reference for 0-ULP parity
                        const float a_sc = act_row_scales[r_global];
                        C_out[ulong(r_global) * ulong(params.N) + ulong(col_global)] =
                            (float(acc) * a_sc) * w_sc;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 2. Profile P3 Pre-Striped SWAR INT8 Peak Kernel (Zero TG mem inside K-loop)
// ============================================================================

kernel void sioq_p3_uniform4_int8_striped(
    device const int8_t*     A_i8           [[buffer(0)]],
    device const uint*       W_u4_striped   [[buffer(1)]],
    device const float*      act_row_scales [[buffer(2)]],
    device const float*      w_row_scales   [[buffer(3)]],
    device float*            C_out          [[buffer(4)]],
    constant SioqGemmParams& params         [[buffer(5)]],
    uint3                    tgid           [[threadgroup_position_in_grid]],
    uint                     sgi            [[simdgroup_index_in_threadgroup]],
    uint                     lane           [[thread_index_in_simdgroup]])
{
    if (params.K > SIOQ_INT8_K_MAX_CONST) {
        return;
    }

    threadgroup int32_t tg_partials_i32[4][16 * 32];

    constexpr auto shape = matmul2d_descriptor(
        16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<shape, execution_simdgroup> op;

    const uint n_tile    = tgid.x;
    const uint n_base    = n_tile << 5u;
    const uint r_tile    = SIOQ_TM << 4u;
    const uint row_base  = params.row_offset + tgid.y * r_tile;
    const uint total_g64 = params.K >> 6u;
    const uint iters     = max(1u, params.iters);
    const bool bench_stream = (params.flags & SIOQ_FLAG_STREAM_BENCH) != 0u;

    const uint g_start = (total_g64 * sgi) >> 2u;
    const uint g_end   = (total_g64 * (sgi + 1u)) >> 2u;

    tensor<device int8_t, SioqDE2, tensor_inline> a_ten(
        (metal::__tensor_detail::__tensor_data_handle_t<device int8_t>)A_i8,
        SioqDE2(int32_t(bench_stream ? 64u : params.K), int32_t(params.M)));
    auto a0 = a_ten.slice(0, 0);

    auto cb = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto P  = op.template get_destination_cooperative_tensor<
                  metal::remove_addrspace_t<decltype(a0)>,
                  metal::remove_addrspace_t<decltype(cb)>,
                  int32_t>();
    const uint pc   = P.get_capacity();
    thread uint* bw = (thread uint*)&cb[0];

    int32_t C[4][16];
    #pragma unroll
    for (uint m = 0u; m < 4u; ++m) {
        if (m < SIOQ_TM) {
            #pragma unroll
            for (uint j = 0u; j < 16u; ++j) {
                C[m][j] = 0;
            }
        }
    }

    constexpr ulong BLK_WORDS = 32ul * 8ul; // 256 uint32 words = 1024 B
    const ulong tile_word_base = bench_stream
        ? (ulong(tgid.x * 4u + sgi) * ulong(params.slice_bytes >> 2u))
        : (ulong(n_tile) * ulong(total_g64) * BLK_WORDS);

    if (g_start < g_end) {
        const ulong woff0 = bench_stream ? 0ul : (ulong(g_start) * BLK_WORDS);
        const device uint4* wp0 = (const device uint4*)(W_u4_striped + tile_word_base + woff0);
        uint4 nxt0 = wp0[lane];
        uint4 nxt1 = wp0[32u + lane];

        for (uint it = 0u; it < iters; ++it) {
            if (it > 0u) {
                #pragma unroll
                for (uint m = 0u; m < 4u; ++m) {
                    if (m < SIOQ_TM) {
                        #pragma unroll
                        for (uint j = 0u; j < 16u; ++j) {
                            C[m][j] = 0;
                        }
                    }
                }
            }
            for (uint g = g_start; g < g_end; ++g) {
                const uint4 v0 = nxt0;
                const uint4 v1 = nxt1;
                const bool has_next_g = (g + 1u < g_end);
                if (has_next_g || (it + 1u < iters)) {
                    const uint gn = has_next_g ? (g + 1u) : g_start;
                    const ulong woffn = bench_stream
                        ? (ulong(gn - g_start) * BLK_WORDS)
                        : (ulong(gn) * BLK_WORDS);
                    const device uint4* wpn = (const device uint4*)(W_u4_striped + tile_word_base + woffn);
                    nxt0 = wpn[lane];
                    nxt1 = wpn[32u + lane];
                }
                const uint wd[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};

                #pragma unroll
                for (uint w = 0u; w < 8u; ++w) {
                    const uint lo = wd[w] & 0x0F0F0F0Fu;
                    const uint hi = (wd[w] >> 4u) & 0x0F0F0F0Fu;
                    bw[2u * w + 0u] = sioq_swar_u4_to_i8x4(lo);
                    bw[2u * w + 1u] = sioq_swar_u4_to_i8x4(hi);
                }

                const int k_col = bench_stream ? 0 : int(g << 6u);
                #pragma unroll
                for (uint m = 0u; m < 4u; ++m) {
                    if (m < SIOQ_TM) {
                        auto x = a_ten.slice(k_col, int(row_base + (m << 4u)));
                        op.run(x, cb, P);
                        #pragma unroll
                        for (uint j = 0u; j < pc; ++j) {
                            C[m][j] += P[j];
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
            tg_partials_i32[sgi][uint(idx[1]) * 32u + uint(idx[0])] = C[m][j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgi == 0u) {
            const uint col_local  = lane;
            const uint col_global = n_base + col_local;
            const float w_sc = (!bench_stream && col_global < params.N) ? w_row_scales[col_global] : 1.0f;

            for (uint r_loc = 0u; r_loc < 16u; ++r_loc) {
                const uint elem = r_loc * 32u + col_local;
                int32_t acc = tg_partials_i32[0][elem];
                acc += tg_partials_i32[1][elem];
                acc += tg_partials_i32[2][elem];
                acc += tg_partials_i32[3][elem];

                if (bench_stream) {
                    if (r_loc == 0u && m == 0u) {
                        C_out[tgid.x * 32u + col_local] = float(acc);
                    }
                } else {
                    const uint r_global = row_base + (m << 4u) + r_loc;
                    if (r_global < params.M && col_global < params.N) {
                        const float a_sc = act_row_scales[r_global];
                        C_out[ulong(r_global) * ulong(params.N) + ulong(col_global)] =
                            (float(acc) * a_sc) * w_sc;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 3. Fused RotAddNorm Kernel (1 Dispatch):
//    residual += x; RMSNorm; D_R * H_128 via sioq_simd_fwht128
//    + optional row-local INT8 quantization output for Profile P3.
//    Grid: (num_rows, 1, 1), Threads/TG: (128, 1, 1) (4 simdgroups x 32 lanes)
// ============================================================================

kernel void sioq_fused_rot_add_norm(
    device half*                 residual       [[buffer(0)]],
    device const half*           x_in           [[buffer(1)]],
    device const half*           norm_weight    [[buffer(2)]],
    device const float*          signs_right    [[buffer(3)]],
    device half*                 out_half       [[buffer(4)]],
    device int8_t*               out_int8       [[buffer(5)]],
    device float*                out_row_scales [[buffer(6)]],
    constant SioqRotAddNormParams& params       [[buffer(7)]],
    uint                         row            [[threadgroup_position_in_grid]],
    uint                         sgi            [[simdgroup_index_in_threadgroup]],
    uint                         lane           [[thread_index_in_simdgroup]])
{
    if (row >= params.num_rows) {
        return;
    }

    threadgroup float tg_ss[4];
    threadgroup float tg_amax[4];

    const uint D       = params.hidden_dim;
    const uint n_blk   = D >> 7u; // D / 128
    const ulong base   = ulong(row) * ulong(D);

    device half4*        res4 = (device half4*)(residual + base);
    device const half4*  x4   = (device const half4*)(x_in + base);
    device const half4*  w4   = (device const half4*)norm_weight;
    device const float4* s4   = (device const float4*)signs_right;
    device half4*        oh4  = (device half4*)(out_half + base);

    // Pass 1: In-place residual += x and sum-of-squares accumulation
    float local_ss = 0.0f;
    for (uint blk = sgi; blk < n_blk; blk += 4u) {
        const uint idx4 = (blk << 5u) + lane; // blk * 32 + lane
        const float4 h  = float4(res4[idx4]) + float4(x4[idx4]);
        res4[idx4] = half4(h);
        local_ss += dot(h, h);
    }

    const float sg_ss = simd_sum(local_ss);
    if (lane == 0u) {
        tg_ss[sgi] = sg_ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float total_ss = ((tg_ss[0] + tg_ss[1]) + tg_ss[2]) + tg_ss[3];
    const float inv_rms  = rsqrt(total_ss / float(D) + params.eps);

    // Pass 2: RMSNorm * D_R -> in-register 1D FWHT-128 -> out_half (+ amax if P3 INT8)
    float local_amax = 0.0f;
    for (uint blk = sgi; blk < n_blk; blk += 4u) {
        const uint idx4 = (blk << 5u) + lane;
        const float4 h  = float4(res4[idx4]);
        const float4 nw = float4(w4[idx4]);
        const float4 sg = s4[idx4];
        const float4 v  = (h * inv_rms) * nw * sg;
        const float4 yr = sioq_simd_fwht128(v, lane);
        oh4[idx4] = half4(clamp(yr, float4(-65504.0f), float4(65504.0f)));

        if (params.emit_int8 != 0u) {
            const float4 ay = abs(yr);
            local_amax = max(local_amax, max(max(ay.x, ay.y), max(ay.z, ay.w)));
        }
    }

    // Pass 3 (optional): Row-local symmetric INT8 quantization for Profile P3
    if (params.emit_int8 != 0u) {
        const float sg_amax = simd_max(local_amax);
        if (lane == 0u) {
            tg_amax[sgi] = sg_amax;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float row_amax  = max(max(tg_amax[0], tg_amax[1]), max(tg_amax[2], tg_amax[3]));
        const float row_scale = (row_amax > 0.0f) ? (row_amax / 127.0f) : 1.0f;
        const float inv_scale = 1.0f / row_scale;

        if (sgi == 0u && lane == 0u) {
            out_row_scales[row] = row_scale;
        }

        device char4* oi4 = (device char4*)(out_int8 + base);
        for (uint blk = sgi; blk < n_blk; blk += 4u) {
            const uint idx4 = (blk << 5u) + lane;
            float4 yr_val;
            if (row_amax > 65504.0f) {
                const float4 h  = float4(res4[idx4]);
                const float4 nw = float4(w4[idx4]);
                const float4 sg = s4[idx4];
                yr_val = sioq_simd_fwht128((h * inv_rms) * nw * sg, lane);
            } else {
                yr_val = float4(oh4[idx4]);
            }
            const float4 qf = clamp(rint(yr_val * inv_scale),
                                    float4(-127.0f), float4(127.0f));
            oi4[idx4] = char4(int8_t(qf.x), int8_t(qf.y), int8_t(qf.z), int8_t(qf.w));
        }
    }
}

// ============================================================================
// 4. SIOQ v6.3 Direct-INT8 Trellis Exact NAX GEMM (16x16 canonical tiles)
//    Supports all 7 FITQ-inspired codes: t2, t2p5, t3 (SyAv), t3p5 (Q2),
//    t4, t5, t6 (Q3) with exact 0-ULP parity vs sioq_u8_trellis_gemm_a8_ref().
//    Grid: (N / 32, ceil(R / R_tile), 1), Threads/TG: (128, 1, 1)
// ============================================================================

template <uint CODE_ID>
inline uint sioq_v63_decode_tile_step_i8x4(device const uint* tw, uint step) {
    uint q4 = 0u;
    if constexpr (CODE_ID == 1u) {          // t2:   WC=16, KS=8,  L=32
        q4 = sioq_syav_word_u8(sioq_u8_ring_window_dev<16u, 8u, 32u>(tw, step), step);
    } else if constexpr (CODE_ID == 2u) {   // t2p5: WC=20, KS=10, L=32
        q4 = sioq_syav_word_u8(sioq_u8_ring_window_dev<20u, 10u, 32u>(tw, step), step);
    } else if constexpr (CODE_ID == 3u) {   // t3:   WC=24, KS=12, L=32
        q4 = sioq_syav_word_u8(sioq_u8_ring_window_dev<24u, 12u, 32u>(tw, step), step);
    } else if constexpr (CODE_ID == 4u) {   // t3p5: WC=12, KS_C=6, L=24, f=2, sc=1, delta=4
        const uint cv = sioq_split_q2_coarse_u8(sioq_u8_ring_window_dev<12u, 6u, 24u>(tw, step), step);
        const uint fv = sioq_u8_fine_word_dev<2u>(tw + 12u, step);
        q4 = cv + 4u * fv;
    } else if constexpr (CODE_ID == 5u) {   // t4:   WC=16, KS_C=8, L=32, f=2, sc=1, delta=4
        const uint cv = sioq_split_q3_coarse_u8(sioq_u8_ring_window_dev<16u, 8u, 32u>(tw, step), step);
        const uint fv = sioq_u8_fine_word_dev<2u>(tw + 16u, step);
        q4 = cv + 4u * fv;
    } else if constexpr (CODE_ID == 6u) {   // t5:   WC=16, KS_C=8, L=32, f=3, sc=4, delta=7
        const uint cv = sioq_split_q3_coarse_u8(sioq_u8_ring_window_dev<16u, 8u, 32u>(tw, step), step);
        const uint fv = sioq_u8_fine_word_dev<3u>(tw + 16u, step);
        q4 = 4u * cv + 7u * fv;
    } else if constexpr (CODE_ID == 7u) {   // t6:   WC=16, KS_C=8, L=32, f=4, sc=4, delta=3
        const uint cv = sioq_split_q3_coarse_u8(sioq_u8_ring_window_dev<16u, 8u, 32u>(tw, step), step);
        const uint fv = sioq_u8_fine_word_dev<4u>(tw + 16u, step);
        q4 = 4u * cv + 3u * fv;
    }
    return q4 ^ 0x80808080u; // exact uint8 [0..255] -> signed int8 [-128..+127]
}

template <uint CODE_ID, uint TILE_W, int C256>
kernel void sioq_v63_u8_trellis_int8_exact_tmpl(
    device const int8_t*     A_i8           [[buffer(0)]],
    device const uint*       W_tiles        [[buffer(1)]],
    device const float*      act_row_scales [[buffer(2)]],
    device const int32_t*    act_row_sums   [[buffer(3)]],
    device const half*       w_row_scales   [[buffer(4)]],
    device float*            C_out          [[buffer(5)]],
    constant SioqGemmParams& params         [[buffer(6)]],
    uint3                    tgid           [[threadgroup_position_in_grid]],
    uint                     sgi            [[simdgroup_index_in_threadgroup]],
    uint                     lane           [[thread_index_in_simdgroup]])
{
    if (params.K > SIOQ_INT8_K_MAX_CONST) return;

    threadgroup int8_t  tg_w[4][32 * 64];
    threadgroup int32_t tg_partials_i32[4][16 * 32];

    constexpr auto shape = matmul2d_descriptor(
        16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<shape, execution_simdgroup> op;

    const uint n_tile    = tgid.x;
    const uint n_base    = n_tile << 5u;
    const uint r_tile    = SIOQ_TM << 4u;
    const uint row_base  = params.row_offset + tgid.y * r_tile;
    const uint total_g64 = params.K >> 6u;
    const uint n_tiles_k = params.K >> 4u;

    const uint g_start = (total_g64 * sgi) >> 2u;
    const uint g_end   = (total_g64 * (sgi + 1u)) >> 2u;

    tensor<device int8_t, SioqDE2, tensor_inline> a_ten(
        (metal::__tensor_detail::__tensor_data_handle_t<device int8_t>)A_i8,
        SioqDE2(int32_t(params.K), int32_t(params.M)));
    auto a0 = a_ten.slice(0, 0);

    auto cb = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto P  = op.template get_destination_cooperative_tensor<
                  metal::remove_addrspace_t<decltype(a0)>,
                  metal::remove_addrspace_t<decltype(cb)>,
                  int32_t>();
    const uint cb_cap = cb.get_capacity();
    const uint pc     = P.get_capacity();

    int32_t C[4][16];
    #pragma unroll
    for (uint m = 0u; m < 4u; ++m) {
        if (m < SIOQ_TM) {
            #pragma unroll
            for (uint j = 0u; j < 16u; ++j) C[m][j] = 0;
        }
    }

    // 32 lanes each decode 1 row (16 steps = 64 weights across 4 consecutive 16x16 tiles)
    const uint tile_n_idx = (n_base + lane) >> 4u;
    const uint sub_row    = lane & 15u;

    for (uint g = g_start; g < g_end; ++g) {
        const uint k_tile_base = g << 2u;
        threadgroup uint* dst_row_u32 = (threadgroup uint*)&tg_w[sgi][lane * 64u];
        #pragma unroll
        for (uint kt = 0u; kt < 4u; ++kt) {
            device const uint* tw = W_tiles + (ulong(tile_n_idx) * ulong(n_tiles_k) + ulong(k_tile_base + kt)) * ulong(TILE_W);
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                dst_row_u32[kt * 4u + s] = sioq_v63_decode_tile_step_i8x4<CODE_ID>(tw, sub_row * 4u + s);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint i = 0u; i < cb_cap; ++i) {
            const auto idx = cb.get_multidimensional_index(i);
            cb[i] = tg_w[sgi][uint(idx[1]) * 64u + uint(idx[0])];
        }

        const int k_col = int(g << 6u);
        #pragma unroll
        for (uint m = 0u; m < 4u; ++m) {
            if (m < SIOQ_TM) {
                auto x = a_ten.slice(k_col, int(row_base + (m << 4u)));
                op.run(x, cb, P);
                #pragma unroll
                for (uint j = 0u; j < pc; ++j) C[m][j] += P[j];
            }
        }
    }

    const float c_shift = float(32768 - C256) * (1.0f / 256.0f);
    const float unit    = params.global_scale;

    #pragma unroll
    for (uint m = 0u; m < 4u; ++m) {
        if (m >= SIOQ_TM) break;
        #pragma unroll
        for (uint j = 0u; j < pc; ++j) {
            const auto idx = P.get_multidimensional_index(j);
            tg_partials_i32[sgi][uint(idx[1]) * 32u + uint(idx[0])] = C[m][j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgi == 0u) {
            const uint col_local  = lane;
            const uint col_global = n_base + col_local;
            const float w_sc = (col_global < params.N) ? float(w_row_scales[col_global]) : 1.0f;

            for (uint r_loc = 0u; r_loc < 16u; ++r_loc) {
                const uint elem = r_loc * 32u + col_local;
                int32_t acc_s = tg_partials_i32[0][elem];
                acc_s += tg_partials_i32[1][elem];
                acc_s += tg_partials_i32[2][elem];
                acc_s += tg_partials_i32[3][elem];

                const uint r_global = row_base + (m << 4u) + r_loc;
                if (r_global < params.M && col_global < params.N) {
                    const float a_sc     = act_row_scales[r_global];
                    const float sum_a    = float(act_row_sums[r_global]);
                    const float centered = float(acc_s) + c_shift * sum_a;
                    C_out[ulong(r_global) * ulong(params.N) + ulong(col_global)] =
                        ((centered * a_sc) * unit) * w_sc;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define SIOQ_V63_INST_EXACT(NAME, CID, TW, C256) \
    template [[host_name("sioq_v63_" #NAME "_int8_exact")]] kernel void \
    sioq_v63_u8_trellis_int8_exact_tmpl<CID, TW, C256>( \
        device const int8_t*, device const uint*, device const float*, device const int32_t*, \
        device const half*, device float*, constant SioqGemmParams&, uint3, uint, uint)

SIOQ_V63_INST_EXACT(t2,   1u, 16u, 32347);
SIOQ_V63_INST_EXACT(t2p5, 2u, 20u, 32347);
SIOQ_V63_INST_EXACT(t3,   3u, 24u, 32347);
SIOQ_V63_INST_EXACT(t3p5, 4u, 28u,  5376);
SIOQ_V63_INST_EXACT(t4,   5u, 32u,  7296);
SIOQ_V63_INST_EXACT(t5,   6u, 40u, 29312);
SIOQ_V63_INST_EXACT(t6,   7u, 48u, 28800);

// ============================================================================
// 5. SIOQ v6.3 Zero-TG-Memory Register-Direct Striped M5 NAX INT8 Peak Kernels
//    - sioq_v63_syav_t3_int8_striped  (3.0 bpw: 6 uint32/lane = 768 B / 32x64)
//    - sioq_v63_split_t4_int8_striped (4.0 bpw: 8 uint32/lane = 1024 B / 32x64)
//    Decodes directly into cooperative-tensor registers bw[0..15] with ZERO
//    threadgroup scratch inside the K-loop -> 2x compute ceiling vs FP16 trellis!
// ============================================================================

template <bool IS_T4>
kernel void sioq_v63_u8_trellis_int8_striped_tmpl(
    device const int8_t*     A_i8           [[buffer(0)]],
    device const uint*       W_striped      [[buffer(1)]],
    device const float*      act_row_scales [[buffer(2)]],
    device const int32_t*    act_row_sums   [[buffer(3)]],
    device const half*       w_row_scales   [[buffer(4)]],
    device float*            C_out          [[buffer(5)]],
    constant SioqGemmParams& params         [[buffer(6)]],
    uint3                    tgid           [[threadgroup_position_in_grid]],
    uint                     sgi            [[simdgroup_index_in_threadgroup]],
    uint                     lane           [[thread_index_in_simdgroup]])
{
    if (params.K > SIOQ_INT8_K_MAX_CONST) return;

    threadgroup int32_t tg_partials_i32[4][16 * 32];

    constexpr auto shape = matmul2d_descriptor(
        16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<shape, execution_simdgroup> op;

    const uint n_tile    = tgid.x;
    const uint n_base    = n_tile << 5u;
    const uint r_tile    = SIOQ_TM << 4u;
    const uint row_base  = params.row_offset + tgid.y * r_tile;
    const uint total_g64 = params.K >> 6u;
    const uint iters     = max(1u, params.iters);
    const bool bench_stream = (params.flags & SIOQ_FLAG_STREAM_BENCH) != 0u;

    const uint g_start = (total_g64 * sgi) >> 2u;
    const uint g_end   = (total_g64 * (sgi + 1u)) >> 2u;

    tensor<device int8_t, SioqDE2, tensor_inline> a_ten(
        (metal::__tensor_detail::__tensor_data_handle_t<device int8_t>)A_i8,
        SioqDE2(int32_t(bench_stream ? 64u : params.K), int32_t(params.M)));
    auto a0 = a_ten.slice(0, 0);

    auto cb = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto P  = op.template get_destination_cooperative_tensor<
                  metal::remove_addrspace_t<decltype(a0)>,
                  metal::remove_addrspace_t<decltype(cb)>,
                  int32_t>();
    const uint pc   = P.get_capacity();
    thread uint* bw = (thread uint*)&cb[0];

    int32_t C[4][16];
    #pragma unroll
    for (uint m = 0u; m < 4u; ++m) {
        if (m < SIOQ_TM) {
            #pragma unroll
            for (uint j = 0u; j < 16u; ++j) C[m][j] = 0;
        }
    }

    constexpr ulong BLK_WORDS = IS_T4 ? (32ul * 8ul) : (32ul * 6ul);
    const ulong tile_word_base = bench_stream
        ? (ulong(tgid.x * 4u + sgi) * ulong(params.slice_bytes >> 2u))
        : (ulong(n_tile) * ulong(total_g64) * BLK_WORDS);

    if (g_start < g_end) {
        const ulong woff0 = bench_stream ? 0ul : (ulong(g_start) * BLK_WORDS);
        device const uint* wp0 = W_striped + tile_word_base + woff0;
        uint4 nxt0 = ((device const uint4*)wp0)[lane];
        uint4 nxt1 = uint4(0u);
        if constexpr (IS_T4) {
            nxt1 = ((device const uint4*)wp0)[32u + lane];
        } else {
            const uint2 tail = ((device const uint2*)(wp0 + 128u))[lane];
            nxt1 = uint4(tail.x, tail.y, 0u, 0u);
        }

        for (uint it = 0u; it < iters; ++it) {
            if (it > 0u) {
                #pragma unroll
                for (uint m = 0u; m < 4u; ++m) {
                    if (m < SIOQ_TM) {
                        #pragma unroll
                        for (uint j = 0u; j < 16u; ++j) C[m][j] = 0;
                    }
                }
            }
            for (uint g = g_start; g < g_end; ++g) {
                const uint4 v0 = nxt0;
                const uint4 v1 = nxt1;
                const bool has_next_g = (g + 1u < g_end);
                if (has_next_g || (it + 1u < iters)) {
                    const uint gn = has_next_g ? (g + 1u) : g_start;
                    const ulong woffn = bench_stream
                        ? (ulong(gn - g_start) * BLK_WORDS)
                        : (ulong(gn) * BLK_WORDS);
                    device const uint* wpn = W_striped + tile_word_base + woffn;
                    nxt0 = ((device const uint4*)wpn)[lane];
                    if constexpr (IS_T4) {
                        nxt1 = ((device const uint4*)wpn)[32u + lane];
                    } else {
                        const uint2 tail = ((device const uint2*)(wpn + 128u))[lane];
                        nxt1 = uint4(tail.x, tail.y, 0u, 0u);
                    }
                }

                if constexpr (!IS_T4) {
                    // 3.0 bpw SyAv pure-register unpack: 192-bit ring (v0.xyzw, v1.xy) -> 16 uint32s (64 int8)
                    // Zero local arrays, zero branches, compile-time shift immediates!
                    const uint a0 = v0.x, a1 = v0.y, a2 = v0.z, a3 = v0.w, a4 = v1.x, a5 = v1.y;
                    bw[ 0] = sioq_syav_word_u8((a5 << 12u) | (a0 >> 20u), 0u) ^ 0x80808080u;
                    bw[ 1] = sioq_syav_word_u8((a5 << 24u) | (a0 >>  8u), 1u) ^ 0x80808080u;
                    bw[ 2] = sioq_syav_word_u8((a0 <<  4u) | (a1 >> 28u), 2u) ^ 0x80808080u;
                    bw[ 3] = sioq_syav_word_u8((a0 << 16u) | (a1 >> 16u), 3u) ^ 0x80808080u;
                    bw[ 4] = sioq_syav_word_u8((a0 << 28u) | (a1 >>  4u), 0u) ^ 0x80808080u;
                    bw[ 5] = sioq_syav_word_u8((a1 <<  8u) | (a2 >> 24u), 1u) ^ 0x80808080u;
                    bw[ 6] = sioq_syav_word_u8((a1 << 20u) | (a2 >> 12u), 2u) ^ 0x80808080u;
                    bw[ 7] = sioq_syav_word_u8( a2,                       3u) ^ 0x80808080u;
                    bw[ 8] = sioq_syav_word_u8((a2 << 12u) | (a3 >> 20u), 0u) ^ 0x80808080u;
                    bw[ 9] = sioq_syav_word_u8((a2 << 24u) | (a3 >>  8u), 1u) ^ 0x80808080u;
                    bw[10] = sioq_syav_word_u8((a3 <<  4u) | (a4 >> 28u), 2u) ^ 0x80808080u;
                    bw[11] = sioq_syav_word_u8((a3 << 16u) | (a4 >> 16u), 3u) ^ 0x80808080u;
                    bw[12] = sioq_syav_word_u8((a3 << 28u) | (a4 >>  4u), 0u) ^ 0x80808080u;
                    bw[13] = sioq_syav_word_u8((a4 <<  8u) | (a5 >> 24u), 1u) ^ 0x80808080u;
                    bw[14] = sioq_syav_word_u8((a4 << 20u) | (a5 >> 12u), 2u) ^ 0x80808080u;
                    bw[15] = sioq_syav_word_u8( a5,                       3u) ^ 0x80808080u;
                } else {
                    // 4.0 bpw Split-Trellis Q3+f2 pure-register unpack: 4 coarse + 4 fine uint32s -> 16 uint32s
                    const uint c0 = v0.x, c1 = v0.y, c2 = v0.z, c3 = v0.w;
                    const uint f0 = v1.x, f1 = v1.y, f2 = v1.z, f3 = v1.w;
                    bw[ 0] = (sioq_split_q3_coarse_u8((c3 <<  8u) | (c0 >> 24u), 0u) + 4u * ( f0        & 0x03030303u)) ^ 0x80808080u;
                    bw[ 1] = (sioq_split_q3_coarse_u8((c3 << 16u) | (c0 >> 16u), 1u) + 4u * ((f0 >> 2u) & 0x03030303u)) ^ 0x80808080u;
                    bw[ 2] = (sioq_split_q3_coarse_u8((c3 << 24u) | (c0 >>  8u), 2u) + 4u * ((f0 >> 4u) & 0x03030303u)) ^ 0x80808080u;
                    bw[ 3] = (sioq_split_q3_coarse_u8( c0,                       3u) + 4u * ((f0 >> 6u) & 0x03030303u)) ^ 0x80808080u;
                    bw[ 4] = (sioq_split_q3_coarse_u8((c0 <<  8u) | (c1 >> 24u), 0u) + 4u * ( f1        & 0x03030303u)) ^ 0x80808080u;
                    bw[ 5] = (sioq_split_q3_coarse_u8((c0 << 16u) | (c1 >> 16u), 1u) + 4u * ((f1 >> 2u) & 0x03030303u)) ^ 0x80808080u;
                    bw[ 6] = (sioq_split_q3_coarse_u8((c0 << 24u) | (c1 >>  8u), 2u) + 4u * ((f1 >> 4u) & 0x03030303u)) ^ 0x80808080u;
                    bw[ 7] = (sioq_split_q3_coarse_u8( c1,                       3u) + 4u * ((f1 >> 6u) & 0x03030303u)) ^ 0x80808080u;
                    bw[ 8] = (sioq_split_q3_coarse_u8((c1 <<  8u) | (c2 >> 24u), 0u) + 4u * ( f2        & 0x03030303u)) ^ 0x80808080u;
                    bw[ 9] = (sioq_split_q3_coarse_u8((c1 << 16u) | (c2 >> 16u), 1u) + 4u * ((f2 >> 2u) & 0x03030303u)) ^ 0x80808080u;
                    bw[10] = (sioq_split_q3_coarse_u8((c1 << 24u) | (c2 >>  8u), 2u) + 4u * ((f2 >> 4u) & 0x03030303u)) ^ 0x80808080u;
                    bw[11] = (sioq_split_q3_coarse_u8( c2,                       3u) + 4u * ((f2 >> 6u) & 0x03030303u)) ^ 0x80808080u;
                    bw[12] = (sioq_split_q3_coarse_u8((c2 <<  8u) | (c3 >> 24u), 0u) + 4u * ( f3        & 0x03030303u)) ^ 0x80808080u;
                    bw[13] = (sioq_split_q3_coarse_u8((c2 << 16u) | (c3 >> 16u), 1u) + 4u * ((f3 >> 2u) & 0x03030303u)) ^ 0x80808080u;
                    bw[14] = (sioq_split_q3_coarse_u8((c2 << 24u) | (c3 >>  8u), 2u) + 4u * ((f3 >> 4u) & 0x03030303u)) ^ 0x80808080u;
                    bw[15] = (sioq_split_q3_coarse_u8( c3,                       3u) + 4u * ((f3 >> 6u) & 0x03030303u)) ^ 0x80808080u;
                }

                const int k_col = bench_stream ? 0 : int(g << 6u);
                #pragma unroll
                for (uint m = 0u; m < 4u; ++m) {
                    if (m < SIOQ_TM) {
                        auto x = a_ten.slice(k_col, int(row_base + (m << 4u)));
                        op.run(x, cb, P);
                        #pragma unroll
                        for (uint j = 0u; j < pc; ++j) C[m][j] += P[j];
                    }
                }
            }
        }
    }

    constexpr int C256 = IS_T4 ? 7296 : 32347;
    const float c_shift = float(32768 - C256) * (1.0f / 256.0f);
    const float unit    = params.global_scale;

    #pragma unroll
    for (uint m = 0u; m < 4u; ++m) {
        if (m >= SIOQ_TM) break;
        #pragma unroll
        for (uint j = 0u; j < pc; ++j) {
            const auto idx = P.get_multidimensional_index(j);
            tg_partials_i32[sgi][uint(idx[1]) * 32u + uint(idx[0])] = C[m][j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgi == 0u) {
            const uint col_local  = lane;
            const uint col_global = n_base + col_local;
            const float w_sc = (!bench_stream && col_global < params.N) ? float(w_row_scales[col_global]) : 1.0f;

            for (uint r_loc = 0u; r_loc < 16u; ++r_loc) {
                const uint elem = r_loc * 32u + col_local;
                int32_t acc_s = tg_partials_i32[0][elem];
                acc_s += tg_partials_i32[1][elem];
                acc_s += tg_partials_i32[2][elem];
                acc_s += tg_partials_i32[3][elem];

                if (bench_stream) {
                    if (r_loc == 0u && m == 0u) {
                        C_out[tgid.x * 32u + col_local] = float(acc_s);
                    }
                } else {
                    const uint r_global = row_base + (m << 4u) + r_loc;
                    if (r_global < params.M && col_global < params.N) {
                        const float a_sc     = act_row_scales[r_global];
                        const float sum_a    = float(act_row_sums[r_global]);
                        const float centered = float(acc_s) + c_shift * sum_a;
                        C_out[ulong(r_global) * ulong(params.N) + ulong(col_global)] =
                            ((centered * a_sc) * unit) * w_sc;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template [[host_name("sioq_v63_syav_t3_int8_striped")]] kernel void
sioq_v63_u8_trellis_int8_striped_tmpl<false>(
    device const int8_t*, device const uint*, device const float*, device const int32_t*,
    device const half*, device float*, constant SioqGemmParams&, uint3, uint, uint);

template [[host_name("sioq_v63_split_t4_int8_striped")]] kernel void
sioq_v63_u8_trellis_int8_striped_tmpl<true>(
    device const int8_t*, device const uint*, device const float*, device const int32_t*,
    device const half*, device float*, constant SioqGemmParams&, uint3, uint, uint);
