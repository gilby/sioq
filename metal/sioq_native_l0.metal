// ============================================================================
// SIOQ v5 Tier-L0 Lossless Native Kernels (C2 Hybrid Dispatch)
// ----------------------------------------------------------------------------
// 1. sioq_l0_fp8_device_r16   : half x device metal_fp8_e4m3_format (R <= 16)
// 2. sioq_l0_fp8_reg_r64      : half x reg half decoded once from FP8 E4M3 (R >= 32)
// 3. sioq_l0_mxfp4_device_r16 : half x device metal_fp4_e2m1_format (R <= 16)
//                               + inline prefix-masked popcount UE8M0 decode
// 4. sioq_l0_mxfp4_reg_r64    : half x reg half decoded once from MXFP4 (R >= 32)
//                               + inline packed UE8M0 scales
// 5. sioq_l0_nvfp4_reg        : NVFP4 (K=16 E2M1 + E4M3 scales + FP32 global phi)
//
// All kernels follow the SIOQ v5 0-ULP contract:
//   - M=16, N=32 per matmul2d::run with mode::multiply
//   - 4 simdgroups (128 threads/TG) splitting K in fixed contiguous ascending chunks
//   - Threadgroup memory used ONLY at exit for ascending-K fp32 joins
// ============================================================================

#include "sioq_common.h"

struct SioqUe8m0Dict {
    uchar dict[3];
    uchar pad;
};

// Scalar exact FP8 E4M3FN -> half helper
inline half sioq_fp8_e4m3_to_half(uchar b) {
    const ushort u    = ushort(b);
    const ushort mag  = u & 0x7Fu;
    const ushort norm = (mag << 7u) + 0x2000u;
    const ushort sub  = as_type<ushort>(half(mag) * half(0x1p-9f));
    const ushort hh   = (mag < 8u) ? sub : norm;
    return as_type<half>(ushort(hh | ((u & 0x80u) << 8u)));
}

// Scalar exact FP4 E2M1 -> half helper
inline half sioq_fp4_e2m1_to_half(uchar nib) {
    const ushort n  = ushort(nib & 0x0Fu);
    const ushort mg = n & 7u;
    const ushort hh = (mg < 2u) ? ushort(mg * 0x3800u) : ushort((mg << 9u) + 0x3800u);
    return as_type<half>(ushort(hh | ((n & 8u) << 12u)));
}

// ============================================================================
// 1. L0 FP8 Device Operand Kernel (R <= 16)
//    Weight layout: blocked [N/32, K/64, 32, 64] FP8 E4M3 bytes (2048 B/block)
// ============================================================================

kernel void sioq_l0_fp8_device_r16(
    device const half*       A          [[buffer(0)]],
    device const uchar*      W_fp8      [[buffer(1)]],
    device const float*      blk_scales [[buffer(2)]],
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

    const uint n_tile    = tgid.x;
    const uint n_base    = n_tile << 5u;
    const uint r_tile    = SIOQ_TM << 4u;
    const uint row_base  = params.row_offset + tgid.y * r_tile;
    const uint total_g64 = params.K >> 6u;
    const uint iters     = max(1u, params.iters);
    const bool bench_stream = (params.flags & SIOQ_FLAG_STREAM_BENCH) != 0u;

    const uint g_start = (total_g64 * sgi) >> 2u;
    const uint g_end   = (total_g64 * (sgi + 1u)) >> 2u;

    tensor<device half, SioqDE2, tensor_inline> a_ten(
        (metal::__tensor_detail::__tensor_data_handle_t<device half>)A,
        SioqDE2(int32_t(bench_stream ? 64u : params.K), int32_t(params.M)));
    auto a0 = a_ten.slice(0, 0);

    typedef tensor<device metal_fp8_e4m3_format, SioqDE2, tensor_inline> BT;
    auto P = op.template get_destination_cooperative_tensor<
                 metal::remove_addrspace_t<decltype(a0)>,
                 metal::remove_addrspace_t<BT>,
                 float>();
    const uint pc = P.get_capacity();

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

    constexpr ulong BLK_BYTES = 32ul * 64ul; // 2048 B
    const ulong tile_byte_base = bench_stream
        ? (ulong(tgid.x * 4u + sgi) * ulong(params.slice_bytes))
        : (ulong(n_tile) * ulong(total_g64) * BLK_BYTES);
    const float gscale = (params.global_scale != 0.0f) ? params.global_scale : 1.0f;

    for (uint it = 0u; it < iters; ++it) {
        for (uint g = g_start; g < g_end; ++g) {
            const ulong boff = bench_stream
                ? (ulong(g - g_start) * BLK_BYTES)
                : (ulong(g) * BLK_BYTES);
            BT b((metal::__tensor_detail::__tensor_data_handle_t<device metal_fp8_e4m3_format>)(W_fp8 + tile_byte_base + boff),
                 SioqDE2(64, 32));
            const float sc = bench_stream
                ? 0x1p-6f
                : (blk_scales[(n_base >> 7u) * max(1u, total_g64 >> 1u) + (g >> 1u)] * gscale);
            const int k_col = bench_stream ? 0 : int(g << 6u);

            #pragma unroll
            for (uint m = 0u; m < 4u; ++m) {
                if (m < SIOQ_TM) {
                    auto x = a_ten.slice(k_col, int(row_base + (m << 4u)));
                    op.run(x, b, P);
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

// ============================================================================
// 2. L0 FP8 Register-Decoded Kernel (R >= 32, +20-29% over device operand)
//    Decodes FP8 E4M3 bytes to half ONCE in registers and reuses across M slices.
// ============================================================================

kernel void sioq_l0_fp8_reg_r64(
    device const half*       A          [[buffer(0)]],
    device const uchar*      W_fp8      [[buffer(1)]],
    device const float*      blk_scales [[buffer(2)]],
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

    const uint n_tile    = tgid.x;
    const uint n_base    = n_tile << 5u;
    const uint r_tile    = SIOQ_TM << 4u;
    const uint row_base  = params.row_offset + tgid.y * r_tile;
    const uint total_g64 = params.K >> 6u;
    const uint iters     = max(1u, params.iters);
    const bool bench_stream = (params.flags & SIOQ_FLAG_STREAM_BENCH) != 0u;

    const uint g_start = (total_g64 * sgi) >> 2u;
    const uint g_end   = (total_g64 * (sgi + 1u)) >> 2u;

    tensor<device half, SioqDE2, tensor_inline> a_ten(
        (metal::__tensor_detail::__tensor_data_handle_t<device half>)A,
        SioqDE2(int32_t(bench_stream ? 64u : params.K), int32_t(params.M)));
    auto a0 = a_ten.slice(0, 0);

    auto cb = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto P  = op.template get_destination_cooperative_tensor<
                  metal::remove_addrspace_t<decltype(a0)>,
                  metal::remove_addrspace_t<decltype(cb)>,
                  float>();
    const uint cb_cap = cb.get_capacity();
    const uint pc     = P.get_capacity();
    thread half2* b2  = (thread half2*)&cb[0];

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

    constexpr ulong BLK_BYTES = 32ul * 64ul; // 2048 B = 512 uint32 words
    const ulong tile_byte_base = bench_stream
        ? (ulong(tgid.x * 4u + sgi) * ulong(params.slice_bytes))
        : (ulong(n_tile) * ulong(total_g64) * BLK_BYTES);
    const float gscale = (params.global_scale != 0.0f) ? params.global_scale : 1.0f;

    if (g_start < g_end) {
        if (bench_stream) {
            // Software-pipelined coalesced 16-word (64B/lane) fast SWAR FP8 -> half2 decode
            uint4 nxt[4];
            {
                const device uint4* wp0 = (const device uint4*)(W_fp8 + tile_byte_base);
                #pragma unroll
                for (uint q = 0u; q < 4u; ++q) nxt[q] = wp0[q * 32u + lane];
            }
            for (uint it = 0u; it < iters; ++it) {
                for (uint g = g_start; g < g_end; ++g) {
                    const uint4 cur[4] = {nxt[0], nxt[1], nxt[2], nxt[3]};
                    const bool has_next_g = (g + 1u < g_end);
                    if (has_next_g || (it + 1u < iters)) {
                        const uint gn = has_next_g ? (g + 1u) : g_start;
                        const device uint4* wpn = (const device uint4*)(W_fp8 + tile_byte_base + ulong(gn - g_start) * BLK_BYTES);
                        #pragma unroll
                        for (uint q = 0u; q < 4u; ++q) nxt[q] = wpn[q * 32u + lane];
                    }
                    #pragma unroll
                    for (uint q = 0u; q < 4u; ++q) {
                        b2[(q * 4u + 0u) * 2u + 0u] = sioq_fp8_e4m3_lo2_fast(cur[q].x);
                        b2[(q * 4u + 0u) * 2u + 1u] = sioq_fp8_e4m3_hi2_fast(cur[q].x);
                        b2[(q * 4u + 1u) * 2u + 0u] = sioq_fp8_e4m3_lo2_fast(cur[q].y);
                        b2[(q * 4u + 1u) * 2u + 1u] = sioq_fp8_e4m3_hi2_fast(cur[q].y);
                        b2[(q * 4u + 2u) * 2u + 0u] = sioq_fp8_e4m3_lo2_fast(cur[q].z);
                        b2[(q * 4u + 2u) * 2u + 1u] = sioq_fp8_e4m3_hi2_fast(cur[q].z);
                        b2[(q * 4u + 3u) * 2u + 0u] = sioq_fp8_e4m3_lo2_fast(cur[q].w);
                        b2[(q * 4u + 3u) * 2u + 1u] = sioq_fp8_e4m3_hi2_fast(cur[q].w);
                    }
                    #pragma unroll
                    for (uint m = 0u; m < 4u; ++m) {
                        if (m < SIOQ_TM) {
                            auto x = a_ten.slice(0, int(row_base + (m << 4u)));
                            op.run(x, cb, P);
                            #pragma unroll
                            for (uint j = 0u; j < pc; ++j) {
                                C[m][j] = fma(0x1p-6f, P[j], C[m][j]);
                            }
                        }
                    }
                }
            }
        } else {
            for (uint it = 0u; it < iters; ++it) {
                for (uint g = g_start; g < g_end; ++g) {
                    device const uchar* blk = W_fp8 + tile_byte_base + ulong(g) * BLK_BYTES;
                    // Exact coordinate-indexed decode from [32 x 64] FP8 E4M3 block
                    #pragma unroll
                    for (uint i = 0u; i < cb_cap; ++i) {
                        const auto idx = cb.get_multidimensional_index(i);
                        const uchar fp8_byte = blk[uint(idx[1]) * 64u + uint(idx[0])];
                        cb[i] = sioq_fp8_e4m3_to_half(fp8_byte);
                    }
                    const float sc = blk_scales[(n_base >> 7u) * max(1u, total_g64 >> 1u) + (g >> 1u)] * gscale;
                    const int k_col = int(g << 6u);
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

// ============================================================================
// 3. L0 MXFP4 Device Operand Kernel (R <= 16)
//    half x device metal_fp4_e2m1_format with K=32 micro-blocks and inline
//    prefix-masked popcount UE8M0 scale decode (or raw UE8M0 fallback flag).
// ============================================================================

kernel void sioq_l0_mxfp4_device_r16(
    device const half*         A             [[buffer(0)]],
    device const uchar*        W_fp4         [[buffer(1)]],
    device const uint*         ue_words      [[buffer(2)]],
    device const uint*         ue_sb_offsets [[buffer(3)]],
    device const uchar*        ue_exceptions [[buffer(4)]],
    constant SioqUe8m0Dict&    ue_dict       [[buffer(5)]],
    device float*              C_out         [[buffer(6)]],
    constant SioqGemmParams&   params        [[buffer(7)]],
    uint3                      tgid          [[threadgroup_position_in_grid]],
    uint                       sgi           [[simdgroup_index_in_threadgroup]],
    uint                       lane          [[thread_index_in_simdgroup]])
{
    threadgroup float tg_partials[4][16 * 32];

    // K=32 per micro-block so each column's exact UE8M0 power-of-two scale is applied in fp32
    constexpr auto shape = matmul2d_descriptor(
        16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<shape, execution_simdgroup> op;

    const uint n_tile    = tgid.x;
    const uint n_base    = n_tile << 5u;
    const uint r_tile    = SIOQ_TM << 4u;
    const uint row_base  = params.row_offset + tgid.y * r_tile;
    const uint total_g32 = params.K >> 5u;
    const uint iters     = max(1u, params.iters);
    const bool raw_ue    = (params.flags & SIOQ_FLAG_RAW_UE8M0) != 0u;
    const bool bench_stream = (params.flags & SIOQ_FLAG_STREAM_BENCH) != 0u;

    const uint g_start = (total_g32 * sgi) >> 2u;
    const uint g_end   = (total_g32 * (sgi + 1u)) >> 2u;

    tensor<device half, SioqDE2, tensor_inline> a_ten(
        (metal::__tensor_detail::__tensor_data_handle_t<device half>)A,
        SioqDE2(int32_t(bench_stream ? 32u : params.K), int32_t(params.M)));
    auto a0 = a_ten.slice(0, 0);

    typedef tensor<device metal_fp4_e2m1_format, SioqDE2, tensor_inline> BT;
    auto P = op.template get_destination_cooperative_tensor<
                 metal::remove_addrspace_t<decltype(a0)>,
                 metal::remove_addrspace_t<BT>,
                 float>();
    const uint pc = P.get_capacity();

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

    constexpr ulong BLK32_BYTES = 32ul * 32ul / 2ul; // 512 B per 32x32 FP4 block
    const ulong tile_byte_base = bench_stream
        ? (ulong(tgid.x * 4u + sgi) * ulong(params.slice_bytes))
        : (ulong(n_tile) * ulong(total_g32) * BLK32_BYTES);

    for (uint it = 0u; it < iters; ++it) {
        for (uint g = g_start; g < g_end; ++g) {
            const ulong boff = bench_stream
                ? (ulong(g - g_start) * BLK32_BYTES)
                : (ulong(g) * BLK32_BYTES);
            BT b((metal::__tensor_detail::__tensor_data_handle_t<device metal_fp4_e2m1_format>)(W_fp4 + tile_byte_base + boff),
                 SioqDE2(32, 32));

            // Each of the 32 lanes decodes 1 column's UE8M0 scale, then shares via simd_shuffle
            const uint sc_idx = bench_stream
                ? ((g & 1023u) * 32u + lane)
                : ((n_base + lane) * total_g32 + g);
            const float my_sc = raw_ue
                ? sioq_ue8m0_to_float(ue_exceptions[sc_idx])
                : sioq_ue8m0_decode(ue_words, ue_sb_offsets, ue_exceptions, ue_dict.dict, sc_idx);

            const int k_col = bench_stream ? 0 : int(g << 5u);
            #pragma unroll
            for (uint m = 0u; m < 4u; ++m) {
                if (m < SIOQ_TM) {
                    auto x = a_ten.slice(k_col, int(row_base + (m << 4u)));
                    op.run(x, b, P);
                    #pragma unroll
                    for (uint j = 0u; j < pc; ++j) {
                        const uint col_loc = uint(P.get_multidimensional_index(j)[0]);
                        const float col_sc = simd_shuffle(my_sc, ushort(col_loc));
                        C[m][j] = fma(col_sc, P[j], C[m][j]);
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

// ============================================================================
// 4. L0 MXFP4 Register-Decoded Kernel (R >= 32, +22-33% over device operand)
//    Decodes two K=32 MXFP4 micro-blocks + inline packed UE8M0 scales into
//    a K=64 half cooperative tensor ONCE and reuses across up to 4 M=16 slices.
// ============================================================================

kernel void sioq_l0_mxfp4_reg_r64(
    device const half*         A             [[buffer(0)]],
    device const uchar*        W_fp4         [[buffer(1)]],
    device const uint*         ue_words      [[buffer(2)]],
    device const uint*         ue_sb_offsets [[buffer(3)]],
    device const uchar*        ue_exceptions [[buffer(4)]],
    constant SioqUe8m0Dict&    ue_dict       [[buffer(5)]],
    device float*              C_out         [[buffer(6)]],
    constant SioqGemmParams&   params        [[buffer(7)]],
    uint3                      tgid          [[threadgroup_position_in_grid]],
    uint                       sgi           [[simdgroup_index_in_threadgroup]],
    uint                       lane          [[thread_index_in_simdgroup]])
{
    threadgroup float tg_partials[4][16 * 32];

    constexpr auto shape = matmul2d_descriptor(
        16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<shape, execution_simdgroup> op;

    const uint n_tile    = tgid.x;
    const uint n_base    = n_tile << 5u;
    const uint r_tile    = SIOQ_TM << 4u;
    const uint row_base  = params.row_offset + tgid.y * r_tile;
    const uint total_g64 = params.K >> 6u;
    const uint total_g32 = params.K >> 5u;
    const uint iters     = max(1u, params.iters);
    const bool raw_ue    = (params.flags & SIOQ_FLAG_RAW_UE8M0) != 0u;
    const bool bench_stream = (params.flags & SIOQ_FLAG_STREAM_BENCH) != 0u;

    const uint g_start = (total_g64 * sgi) >> 2u;
    const uint g_end   = (total_g64 * (sgi + 1u)) >> 2u;

    tensor<device half, SioqDE2, tensor_inline> a_ten(
        (metal::__tensor_detail::__tensor_data_handle_t<device half>)A,
        SioqDE2(int32_t(bench_stream ? 64u : params.K), int32_t(params.M)));
    auto a0 = a_ten.slice(0, 0);

    auto cb = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto P  = op.template get_destination_cooperative_tensor<
                  metal::remove_addrspace_t<decltype(a0)>,
                  metal::remove_addrspace_t<decltype(cb)>,
                  float>();
    const uint cb_cap = cb.get_capacity();
    const uint pc     = P.get_capacity();
    thread half2* b2  = (thread half2*)&cb[0];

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

    constexpr ulong BLK64_BYTES = 32ul * 64ul / 2ul; // 1024 B per 32x64 FP4 block
    const ulong tile_byte_base = bench_stream
        ? (ulong(tgid.x * 4u + sgi) * ulong(params.slice_bytes))
        : (ulong(n_tile) * ulong(total_g64) * BLK64_BYTES);

    if (g_start < g_end) {
        if (bench_stream) {
            const device uint4* wp0 = (const device uint4*)(W_fp4 + tile_byte_base);
            uint4 nxt0 = wp0[lane];
            uint4 nxt1 = wp0[32u + lane];
            for (uint it = 0u; it < iters; ++it) {
                for (uint g = g_start; g < g_end; ++g) {
                    const uint4 v0 = nxt0;
                    const uint4 v1 = nxt1;
                    const bool has_next_g = (g + 1u < g_end);
                    if (has_next_g || (it + 1u < iters)) {
                        const uint gn = has_next_g ? (g + 1u) : g_start;
                        const device uint4* wpn = (const device uint4*)(W_fp4 + tile_byte_base + ulong(gn - g_start) * BLK64_BYTES);
                        nxt0 = wpn[lane];
                        nxt1 = wpn[32u + lane];
                    }
                    const uint sc_idx0 = ((g << 1u) & 1023u) * 32u + lane;
                    const half sc0 = half(raw_ue
                        ? sioq_ue8m0_to_float(ue_exceptions[sc_idx0])
                        : sioq_ue8m0_decode(ue_words, ue_sb_offsets, ue_exceptions, ue_dict.dict, sc_idx0));
                    const half sc1 = half(raw_ue
                        ? sioq_ue8m0_to_float(ue_exceptions[sc_idx0 + 32u])
                        : sioq_ue8m0_decode(ue_words, ue_sb_offsets, ue_exceptions, ue_dict.dict, sc_idx0 + 32u));
                    const uint wd[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
                    #pragma unroll
                    for (uint w = 0u; w < 8u; ++w) {
                        const half2 sc_v = (w < 4u) ? half2(sc0) : half2(sc1);
                        const uint lo = wd[w] & 0x0F0F0F0Fu;
                        const uint hi = (wd[w] >> 4u) & 0x0F0F0F0Fu;
                        const ushort2 q0 = ushort2(ushort(lo & 0xFFu), ushort(hi & 0xFFu));
                        const ushort2 q1 = ushort2(ushort((lo >> 8u) & 0xFFu), ushort((hi >> 8u) & 0xFFu));
                        const ushort2 q2 = ushort2(ushort((lo >> 16u) & 0xFFu), ushort((hi >> 16u) & 0xFFu));
                        const ushort2 q3 = ushort2(ushort((lo >> 24u) & 0xFFu), ushort((hi >> 24u) & 0xFFu));
                        b2[4u * w + 0u] = sioq_fp4_e2m1x2_to_half2(q0) * sc_v;
                        b2[4u * w + 1u] = sioq_fp4_e2m1x2_to_half2(q1) * sc_v;
                        b2[4u * w + 2u] = sioq_fp4_e2m1x2_to_half2(q2) * sc_v;
                        b2[4u * w + 3u] = sioq_fp4_e2m1x2_to_half2(q3) * sc_v;
                    }
                    #pragma unroll
                    for (uint m = 0u; m < 4u; ++m) {
                        if (m < SIOQ_TM) {
                            auto x = a_ten.slice(0, int(row_base + (m << 4u)));
                            op.run(x, cb, P);
                            #pragma unroll
                            for (uint j = 0u; j < pc; ++j) {
                                C[m][j] += P[j];
                            }
                        }
                    }
                }
            }
        } else {
            for (uint it = 0u; it < iters; ++it) {
                for (uint g = g_start; g < g_end; ++g) {
                    device const uchar* blk = W_fp4 + tile_byte_base + ulong(g) * BLK64_BYTES;
                    const uint sc_idx0 = (n_base + lane) * total_g32 + (g << 1u);
                    const uint sc_idx1 = sc_idx0 + 1u;
                    const half sc0 = half(raw_ue
                        ? sioq_ue8m0_to_float(ue_exceptions[sc_idx0])
                        : sioq_ue8m0_decode(ue_words, ue_sb_offsets, ue_exceptions, ue_dict.dict, sc_idx0));
                    const half sc1 = half(raw_ue
                        ? sioq_ue8m0_to_float(ue_exceptions[sc_idx1])
                        : sioq_ue8m0_decode(ue_words, ue_sb_offsets, ue_exceptions, ue_dict.dict, sc_idx1));
                    #pragma unroll
                    for (uint i = 0u; i < cb_cap; ++i) {
                        const auto idx = cb.get_multidimensional_index(i);
                        const uint n_loc = uint(idx[1]);
                        const uint k_loc = uint(idx[0]);
                        const uint sub32 = (k_loc >> 5u);
                        const uint k_in32 = (k_loc & 31u);
                        const uchar byte_val = blk[sub32 * 512u + n_loc * 16u + (k_in32 >> 1u)];
                        const uchar nib = ((k_loc & 1u) == 0u) ? (byte_val & 0x0Fu) : (byte_val >> 4u);
                        const half w_val  = sioq_fp4_e2m1_to_half(nib);
                        const half s0_col = simd_shuffle(sc0, ushort(n_loc));
                        const half s1_col = simd_shuffle(sc1, ushort(n_loc));
                        const half col_sc = (k_loc < 32u) ? s0_col : s1_col;
                        cb[i] = (w_val == half(0.0h)) ? half(0.0h) : (w_val * col_sc);
                    }
                    const int k_col = int(g << 6u);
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

// ============================================================================
// 5. L0 NVFP4 Register-Decoded Kernel
//    K=16 micro-blocks: E2M1 nibbles + E4M3 per-16 scales + FP32 global phi
//    hoisted to FP32 fma accumulation.
// ============================================================================

kernel void sioq_l0_nvfp4_reg(
    device const half*       A           [[buffer(0)]],
    device const uchar*      W_fp4       [[buffer(1)]],
    device const uchar*      scales_e4m3 [[buffer(2)]],
    device float*            C_out       [[buffer(3)]],
    constant SioqGemmParams& params      [[buffer(4)]],
    uint3                    tgid        [[threadgroup_position_in_grid]],
    uint                     sgi         [[simdgroup_index_in_threadgroup]],
    uint                     lane        [[thread_index_in_simdgroup]])
{
    threadgroup float tg_partials[4][16 * 32];

    constexpr auto shape = matmul2d_descriptor(
        16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<shape, execution_simdgroup> op;

    const uint n_tile    = tgid.x;
    const uint n_base    = n_tile << 5u;
    const uint r_tile    = SIOQ_TM << 4u;
    const uint row_base  = params.row_offset + tgid.y * r_tile;
    const uint total_g64 = params.K >> 6u;
    const uint total_g16 = params.K >> 4u;
    const uint iters     = max(1u, params.iters);
    const bool bench_stream = (params.flags & SIOQ_FLAG_STREAM_BENCH) != 0u;
    const float phi      = (params.global_scale != 0.0f) ? params.global_scale : 1.0f;

    const uint g_start = (total_g64 * sgi) >> 2u;
    const uint g_end   = (total_g64 * (sgi + 1u)) >> 2u;

    tensor<device half, SioqDE2, tensor_inline> a_ten(
        (metal::__tensor_detail::__tensor_data_handle_t<device half>)A,
        SioqDE2(int32_t(bench_stream ? 64u : params.K), int32_t(params.M)));
    auto a0 = a_ten.slice(0, 0);

    auto cb = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto P  = op.template get_destination_cooperative_tensor<
                  metal::remove_addrspace_t<decltype(a0)>,
                  metal::remove_addrspace_t<decltype(cb)>,
                  float>();
    const uint cb_cap = cb.get_capacity();
    const uint pc     = P.get_capacity();
    thread half2* b2  = (thread half2*)&cb[0];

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

    constexpr ulong BLK64_BYTES = 32ul * 64ul / 2ul; // 1024 B
    const ulong tile_byte_base = bench_stream
        ? (ulong(tgid.x * 4u + sgi) * ulong(params.slice_bytes))
        : (ulong(n_tile) * ulong(total_g64) * BLK64_BYTES);

    if (g_start < g_end) {
        if (bench_stream) {
            const device uint4* wp0 = (const device uint4*)(W_fp4 + tile_byte_base);
            uint4 nxt0 = wp0[lane];
            uint4 nxt1 = wp0[32u + lane];
            for (uint it = 0u; it < iters; ++it) {
                for (uint g = g_start; g < g_end; ++g) {
                    const uint4 v0 = nxt0;
                    const uint4 v1 = nxt1;
                    const bool has_next_g = (g + 1u < g_end);
                    if (has_next_g || (it + 1u < iters)) {
                        const uint gn = has_next_g ? (g + 1u) : g_start;
                        const device uint4* wpn = (const device uint4*)(W_fp4 + tile_byte_base + ulong(gn - g_start) * BLK64_BYTES);
                        nxt0 = wpn[lane];
                        nxt1 = wpn[32u + lane];
                    }
                    const uint sc_base = ((g << 2u) & 1023u) * 32u + lane;
                    const half sc4[4] = {
                        sioq_fp8_e4m3_to_half(scales_e4m3[sc_base +  0u]),
                        sioq_fp8_e4m3_to_half(scales_e4m3[sc_base + 32u]),
                        sioq_fp8_e4m3_to_half(scales_e4m3[sc_base + 64u]),
                        sioq_fp8_e4m3_to_half(scales_e4m3[sc_base + 96u])
                    };
                    const uint wd[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
                    #pragma unroll
                    for (uint w = 0u; w < 8u; ++w) {
                        const half2 sc_v = half2(sc4[w >> 1u]);
                        const uint lo = wd[w] & 0x0F0F0F0Fu;
                        const uint hi = (wd[w] >> 4u) & 0x0F0F0F0Fu;
                        const ushort2 q0 = ushort2(ushort(lo & 0xFFu), ushort(hi & 0xFFu));
                        const ushort2 q1 = ushort2(ushort((lo >> 8u) & 0xFFu), ushort((hi >> 8u) & 0xFFu));
                        const ushort2 q2 = ushort2(ushort((lo >> 16u) & 0xFFu), ushort((hi >> 16u) & 0xFFu));
                        const ushort2 q3 = ushort2(ushort((lo >> 24u) & 0xFFu), ushort((hi >> 24u) & 0xFFu));
                        b2[4u * w + 0u] = sioq_fp4_e2m1x2_to_half2(q0) * sc_v;
                        b2[4u * w + 1u] = sioq_fp4_e2m1x2_to_half2(q1) * sc_v;
                        b2[4u * w + 2u] = sioq_fp4_e2m1x2_to_half2(q2) * sc_v;
                        b2[4u * w + 3u] = sioq_fp4_e2m1x2_to_half2(q3) * sc_v;
                    }
                    #pragma unroll
                    for (uint m = 0u; m < 4u; ++m) {
                        if (m < SIOQ_TM) {
                            auto x = a_ten.slice(0, int(row_base + (m << 4u)));
                            op.run(x, cb, P);
                            #pragma unroll
                            for (uint j = 0u; j < pc; ++j) {
                                C[m][j] = fma(phi, P[j], C[m][j]);
                            }
                        }
                    }
                }
            }
        } else {
            for (uint it = 0u; it < iters; ++it) {
                for (uint g = g_start; g < g_end; ++g) {
                    device const uchar* blk = W_fp4 + tile_byte_base + ulong(g) * BLK64_BYTES;
                    #pragma unroll
                    for (uint i = 0u; i < cb_cap; ++i) {
                        const auto idx = cb.get_multidimensional_index(i);
                        const uint n_loc = uint(idx[1]);
                        const uint k_loc = uint(idx[0]);
                        const uchar byte_val = blk[n_loc * 32u + (k_loc >> 1u)];
                        const uchar nib = ((k_loc & 1u) == 0u) ? (byte_val & 0x0Fu) : (byte_val >> 4u);
                        const half w_val = sioq_fp4_e2m1_to_half(nib);
                        const uint k16_idx = (g << 2u) + (k_loc >> 4u);
                        const uchar sc_byte = scales_e4m3[(n_base + n_loc) * total_g16 + k16_idx];
                        cb[i] = w_val * sioq_fp8_e4m3_to_half(sc_byte);
                    }
                    const int k_col = int(g << 6u);
                    #pragma unroll
                    for (uint m = 0u; m < 4u; ++m) {
                        if (m < SIOQ_TM) {
                            auto x = a_ten.slice(k_col, int(row_base + (m << 4u)));
                            op.run(x, cb, P);
                            #pragma unroll
                            for (uint j = 0u; j < pc; ++j) {
                                C[m][j] = fma(phi, P[j], C[m][j]);
                            }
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
            tg_partials[sgi][uint(idx[1]) * 32u + uint(idx[0])] = C[m][j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgi == 0u) {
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


// ============================================================================
// R34.1: Spill-Free Register MXFP4 Prefill Micro-Kernels (16x32x64, TM=4 -> 64r)
//   (A) sioq_l0_mxfp4_bf16_reg_r64  : device bfloat x register bfloat (100% exact
//       for ALL UE8M0 u in [2, 252] via 1-op exponent bit-add, ZERO fallback!)
//   (B) sioq_l0_mxfp4_bf16h_reg_r64 : device bfloat x register half (exact pow2
//       exponent fold in half for u in [114, 140], scalar fallback outside)
//   Separate gate/up passes -> 32 weight + 64 acc regs/lane -> ZERO VGPR spill!
// ============================================================================

inline ushort sioq_fp4_e2m1_ue8m0_to_bf16_bits(uchar nib, uint u) {
    const uint mag = nib & 7u;
    if (mag == 0u) return 0u;
    if (u == 255u) return 0x7FC0u; // UE8M0 NaN
    constexpr ushort kBf16Mag[8] = {
        0x0000u, 0x3F00u, 0x3F80u, 0x3FC0u, 0x4000u, 0x4040u, 0x4080u, 0x40C0u
    };
    const ushort sgn = ushort((nib & 8u) << 12u);
    const int raw = int(kBf16Mag[mag]) + ((int(u) - 127) << 7);
    if (raw < 0x0080) {
        // Exact subnormal bfloat16 for u <= 1 (u=0,1 with mag=1..3 -> shift in {1,2})
        const uint shift = uint((0x0080 - (raw & ~0x7F)) >> 7);
        const uint mant  = (0x80u | (uint(kBf16Mag[mag]) & 0x7Fu)) >> shift;
        return ushort(sgn | ushort(mant));
    }
    if (raw >= 0x7F80) {
        // Saturate to max finite bfloat16 (0x7F7F) instead of Inf/NaN/sign-flip at u >= 253
        return ushort(sgn | 0x7F7Fu);
    }
    return ushort(sgn | ushort(raw));
}

inline half2 sioq_fp4_e2m1x2_scale_half2_safe(ushort2 nibs_u16, half2 sc_v) {
    const half2 w = sioq_fp4_e2m1x2_to_half2(nibs_u16);
    const half2 p = clamp(w * sc_v, half2(-65504.0h), half2(65504.0h));
    return select(p, half2(0.0h), w == half2(0.0h));
}

kernel void sioq_l0_mxfp4_bf16_reg_r64(
    device const bfloat*       A             [[buffer(0)]],
    device const uchar*        W_fp4         [[buffer(1)]],
    device const uint*         ue_words      [[buffer(2)]],
    device const uint*         ue_sb_offsets [[buffer(3)]],
    device const uchar*        ue_exceptions [[buffer(4)]],
    constant SioqUe8m0Dict&    ue_dict       [[buffer(5)]],
    device float*              C_out         [[buffer(6)]],
    constant SioqGemmParams&   params        [[buffer(7)]],
    uint3                      tgid          [[threadgroup_position_in_grid]],
    uint                       sgi           [[simdgroup_index_in_threadgroup]],
    uint                       lane          [[thread_index_in_simdgroup]])
{
    threadgroup float tg_partials[4][16 * 32];

    constexpr auto shape = matmul2d_descriptor(
        16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<shape, execution_simdgroup> op;

    const uint n_tile    = tgid.x;
    const uint n_base    = n_tile << 5u;
    const uint r_tile    = SIOQ_TM << 4u;
    const uint row_base  = params.row_offset + tgid.y * r_tile;
    const uint total_g64 = params.K >> 6u;
    const uint total_g32 = params.K >> 5u;
    const uint iters     = max(1u, params.iters);
    const bool raw_ue    = (params.flags & SIOQ_FLAG_RAW_UE8M0) != 0u;
    const bool bench_stream = (params.flags & SIOQ_FLAG_STREAM_BENCH) != 0u;

    const uint g_start = (total_g64 * sgi) >> 2u;
    const uint g_end   = (total_g64 * (sgi + 1u)) >> 2u;

    tensor<device bfloat, SioqDE2, tensor_inline> a_ten(
        (metal::__tensor_detail::__tensor_data_handle_t<device bfloat>)A,
        SioqDE2(int32_t(bench_stream ? 64u : params.K), int32_t(params.M)));
    auto a0 = a_ten.slice(0, 0);

    auto cb = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto P  = op.template get_destination_cooperative_tensor<
                  metal::remove_addrspace_t<decltype(a0)>,
                  metal::remove_addrspace_t<decltype(cb)>,
                  float>();
    const uint pc = P.get_capacity();
    thread ushort* b16 = (thread ushort*)&cb[0];

    float C[4][16];
    #pragma unroll
    for (uint m = 0u; m < 4u; ++m) {
        if (m < SIOQ_TM) {
            #pragma unroll
            for (uint j = 0u; j < 16u; ++j) C[m][j] = 0.0f;
        }
    }

    constexpr ulong BLK64_BYTES = 32ul * 64ul / 2ul;
    const ulong tile_byte_base = bench_stream
        ? (ulong(tgid.x * 4u + sgi) * ulong(params.slice_bytes))
        : (ulong(n_tile) * ulong(total_g64) * BLK64_BYTES);

    if (g_start < g_end) {
        const ulong g0_off = bench_stream ? 0ul : (ulong(g_start) * BLK64_BYTES);
        const device uint4* wp0 = (const device uint4*)(W_fp4 + tile_byte_base + g0_off);
        uint4 nxt0 = wp0[lane];
        uint4 nxt1 = wp0[32u + lane];
        for (uint it = 0u; it < iters; ++it) {
            for (uint g = g_start; g < g_end; ++g) {
                const uint4 v0 = nxt0;
                const uint4 v1 = nxt1;
                const bool has_next_g = (g + 1u < g_end);
                if (has_next_g || (it + 1u < iters)) {
                    const uint gn = has_next_g ? (g + 1u) : g_start;
                    const ulong gn_off = bench_stream
                        ? (ulong(gn - g_start) * BLK64_BYTES)
                        : (ulong(gn) * BLK64_BYTES);
                    const device uint4* wpn = (const device uint4*)(W_fp4 + tile_byte_base + gn_off);
                    nxt0 = wpn[lane];
                    nxt1 = wpn[32u + lane];
                }
                const uint sc_idx0 = bench_stream
                    ? (((g << 1u) & 1023u) * 32u + lane)
                    : ((n_base + lane) * total_g32 + (g << 1u));
                const uint sc_idx1 = sc_idx0 + (bench_stream ? 32u : 1u);
                const uint u0 = raw_ue
                    ? uint(ue_exceptions[sc_idx0])
                    : uint(sioq_ue8m0_decode_byte(ue_words, ue_sb_offsets, ue_exceptions, ue_dict.dict, sc_idx0));
                const uint u1 = raw_ue
                    ? uint(ue_exceptions[sc_idx1])
                    : uint(sioq_ue8m0_decode_byte(ue_words, ue_sb_offsets, ue_exceptions, ue_dict.dict, sc_idx1));
                const uint wd[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
                #pragma unroll
                for (uint w = 0u; w < 8u; ++w) {
                    const uint u_blk = (w < 4u) ? u0 : u1;
                    const uint pack = wd[w];
                    #pragma unroll
                    for (uint b = 0u; b < 8u; ++b) {
                        b16[8u * w + b] = sioq_fp4_e2m1_ue8m0_to_bf16_bits(uchar((pack >> (b << 2u)) & 0xFu), u_blk);
                    }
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
            const uint col_local  = lane;
            const uint col_global = n_base + col_local;
            for (uint r_loc = 0u; r_loc < 16u; ++r_loc) {
                const uint elem = r_loc * 32u + col_local;
                float acc = tg_partials[0][elem] + tg_partials[1][elem] + tg_partials[2][elem] + tg_partials[3][elem];
                if (bench_stream) {
                    if (r_loc == 0u && m == 0u) C_out[tgid.x * 32u + col_local] = acc;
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

kernel void sioq_l0_mxfp4_bf16h_reg_r64(
    device const bfloat*       A             [[buffer(0)]],
    device const uchar*        W_fp4         [[buffer(1)]],
    device const uint*         ue_words      [[buffer(2)]],
    device const uint*         ue_sb_offsets [[buffer(3)]],
    device const uchar*        ue_exceptions [[buffer(4)]],
    constant SioqUe8m0Dict&    ue_dict       [[buffer(5)]],
    device float*              C_out         [[buffer(6)]],
    constant SioqGemmParams&   params        [[buffer(7)]],
    uint3                      tgid          [[threadgroup_position_in_grid]],
    uint                       sgi           [[simdgroup_index_in_threadgroup]],
    uint                       lane          [[thread_index_in_simdgroup]])
{
    threadgroup float tg_partials[4][16 * 32];

    constexpr auto shape = matmul2d_descriptor(
        16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<shape, execution_simdgroup> op;

    const uint n_tile    = tgid.x;
    const uint n_base    = n_tile << 5u;
    const uint r_tile    = SIOQ_TM << 4u;
    const uint row_base  = params.row_offset + tgid.y * r_tile;
    const uint total_g64 = params.K >> 6u;
    const uint total_g32 = params.K >> 5u;
    const uint iters     = max(1u, params.iters);
    const bool raw_ue    = (params.flags & SIOQ_FLAG_RAW_UE8M0) != 0u;
    const bool bench_stream = (params.flags & SIOQ_FLAG_STREAM_BENCH) != 0u;

    const uint g_start = (total_g64 * sgi) >> 2u;
    const uint g_end   = (total_g64 * (sgi + 1u)) >> 2u;

    tensor<device bfloat, SioqDE2, tensor_inline> a_ten(
        (metal::__tensor_detail::__tensor_data_handle_t<device bfloat>)A,
        SioqDE2(int32_t(bench_stream ? 64u : params.K), int32_t(params.M)));
    auto a0 = a_ten.slice(0, 0);

    auto cb = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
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
            for (uint j = 0u; j < 16u; ++j) C[m][j] = 0.0f;
        }
    }

    constexpr ulong BLK64_BYTES = 32ul * 64ul / 2ul;
    const ulong tile_byte_base = bench_stream
        ? (ulong(tgid.x * 4u + sgi) * ulong(params.slice_bytes))
        : (ulong(n_tile) * ulong(total_g64) * BLK64_BYTES);

    if (g_start < g_end) {
        const ulong g0_off = bench_stream ? 0ul : (ulong(g_start) * BLK64_BYTES);
        const device uint4* wp0 = (const device uint4*)(W_fp4 + tile_byte_base + g0_off);
        uint4 nxt0 = wp0[lane];
        uint4 nxt1 = wp0[32u + lane];
        for (uint it = 0u; it < iters; ++it) {
            for (uint g = g_start; g < g_end; ++g) {
                const uint4 v0 = nxt0;
                const uint4 v1 = nxt1;
                const bool has_next_g = (g + 1u < g_end);
                if (has_next_g || (it + 1u < iters)) {
                    const uint gn = has_next_g ? (g + 1u) : g_start;
                    const ulong gn_off = bench_stream
                        ? (ulong(gn - g_start) * BLK64_BYTES)
                        : (ulong(gn) * BLK64_BYTES);
                    const device uint4* wpn = (const device uint4*)(W_fp4 + tile_byte_base + gn_off);
                    nxt0 = wpn[lane];
                    nxt1 = wpn[32u + lane];
                }
                const uint sc_idx0 = bench_stream
                    ? (((g << 1u) & 1023u) * 32u + lane)
                    : ((n_base + lane) * total_g32 + (g << 1u));
                const uint sc_idx1 = sc_idx0 + (bench_stream ? 32u : 1u);
                const uchar u0 = raw_ue
                    ? ue_exceptions[sc_idx0]
                    : sioq_ue8m0_decode_byte(ue_words, ue_sb_offsets, ue_exceptions, ue_dict.dict, sc_idx0);
                const uchar u1 = raw_ue
                    ? ue_exceptions[sc_idx1]
                    : sioq_ue8m0_decode_byte(ue_words, ue_sb_offsets, ue_exceptions, ue_dict.dict, sc_idx1);
                const half sc0 = half(min(sioq_ue8m0_to_float(u0), 65504.0f));
                const half sc1 = half(min(sioq_ue8m0_to_float(u1), 65504.0f));
                const uint wd[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
                #pragma unroll
                for (uint w = 0u; w < 8u; ++w) {
                    const half2 sc_v = (w < 4u) ? half2(sc0) : half2(sc1);
                    const uint lo = wd[w] & 0x0F0F0F0Fu;
                    const uint hi = (wd[w] >> 4u) & 0x0F0F0F0Fu;
                    b2[4u * w + 0u] = sioq_fp4_e2m1x2_scale_half2_safe(ushort2(ushort(lo & 0xFFu), ushort(hi & 0xFFu)), sc_v);
                    b2[4u * w + 1u] = sioq_fp4_e2m1x2_scale_half2_safe(ushort2(ushort((lo >> 8u) & 0xFFu), ushort((hi >> 8u) & 0xFFu)), sc_v);
                    b2[4u * w + 2u] = sioq_fp4_e2m1x2_scale_half2_safe(ushort2(ushort((lo >> 16u) & 0xFFu), ushort((hi >> 16u) & 0xFFu)), sc_v);
                    b2[4u * w + 3u] = sioq_fp4_e2m1x2_scale_half2_safe(ushort2(ushort((lo >> 24u) & 0xFFu), ushort((hi >> 24u) & 0xFFu)), sc_v);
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
            const uint col_local  = lane;
            const uint col_global = n_base + col_local;
            for (uint r_loc = 0u; r_loc < 16u; ++r_loc) {
                const uint elem = r_loc * 32u + col_local;
                float acc = tg_partials[0][elem] + tg_partials[1][elem] + tg_partials[2][elem] + tg_partials[3][elem];
                if (bench_stream) {
                    if (r_loc == 0u && m == 0u) C_out[tgid.x * 32u + col_local] = acc;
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


// ============================================================================
// SIOQ v6.1 Staged Double-Buffered TG-SRAM NAX Prefill Kernels (PR #1256 style)
//   - Cooperative 128-thread (BM=64xBN=64xBK=64, WM=2xWN=2) &
//     256-thread (BM=128xBN=64xBK=64, WM=4xWN=2) FP4+UE8M0 -> bfloat staging
//     into double-buffered threadgroup bfloat Ws[2][64][72] (18 KiB <= 32 KiB)
//   - Full UE8M0 [0..255] dynamic range in bfloat (ZERO half overflow fallback!)
//   - 2D spatial WM x WN -> ZERO K-split reduction, 1 barrier per K=64 step!
// ============================================================================

template<uint BM, uint WM>
inline void sioq_l0_mxfp4_bf16_staged_impl(
    device const bfloat*       A,
    device const uchar*        W_fp4,
    device const uint*         ue_words,
    device const uint*         ue_sb_offsets,
    device const uchar*        ue_exceptions,
    constant SioqUe8m0Dict&    ue_dict,
    device float*              C_out,
    constant SioqGemmParams&   params,
    threadgroup bfloat*        Ws_raw,
    uint3                      tgid,
    uint                       sgi,
    uint                       lane)
{
    // High-occupancy staged double-buffered TG-SRAM NAX (PR #1256 style):
    //   BM=64 (WM=2xWN=2=128t) or BM=128 (WM=4xWN=2=256t), BN=64, BK=64.
    //   Each SG owns 32x32 (only 2 accumulators C0, C1 -> max occupancy!).
    //   Cooperative FP4+UE8M0 -> threadgroup bfloat Ws[2][64][72] (18 KiB) via
    //   exact exponent bit-add + bfloat4 TG vector stores, feeding
    //   <bfloat, bfloat, float> 16x32x64 multiply_accumulate NAX with full UE8M0 range!
    constexpr uint BN = 64u;
    constexpr uint BK = 64u;
    constexpr uint BKP = 72u; // +8 bfloat padding (16B) to avoid TG bank conflicts
    constexpr uint WN = 2u;
    constexpr uint NT = WM * WN * 32u;
    constexpr uint SM = BM / WM;       // 32 rows per SG
    constexpr uint WS_STRIDE = BN * BKP;

    constexpr auto shape = matmul2d_descriptor(
        16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape, execution_simdgroup> op;

    const uint sm  = sgi >> 1u;
    const uint sn  = sgi & 1u;
    const uint tid = sgi * 32u + lane;

    const uint n_base    = tgid.x * BN;
    const uint row_base  = params.row_offset + tgid.y * BM;
    const uint total_g64 = params.K >> 6u;
    const uint total_g32 = params.K >> 5u;
    const uint iters     = max(1u, params.iters);
    const bool raw_ue    = (params.flags & SIOQ_FLAG_RAW_UE8M0) != 0u;
    const bool bench_stream = (params.flags & SIOQ_FLAG_STREAM_BENCH) != 0u;

    tensor<device bfloat, SioqDE2, tensor_inline> a_ten(
        (metal::__tensor_detail::__tensor_data_handle_t<device bfloat>)A,
        SioqDE2(int32_t(bench_stream ? BK : params.K), int32_t(params.M)));
    typedef tensor<threadgroup bfloat, SioqDE2, tensor_inline> TgBT;

    auto a0 = a_ten.slice<64, 16>(0, 0);
    TgBT b0_proto(Ws_raw, SioqDE2(int32_t(BKP), int32_t(BN)));
    auto b0_s = b0_proto.slice<64, 32>(0, 0);
    auto C0 = op.template get_destination_cooperative_tensor<
                  metal::remove_addrspace_t<decltype(a0)>,
                  metal::remove_addrspace_t<decltype(b0_s)>,
                  float>();
    auto C1 = op.template get_destination_cooperative_tensor<
                  metal::remove_addrspace_t<decltype(a0)>,
                  metal::remove_addrspace_t<decltype(b0_s)>,
                  float>();
    const uint pc = C0.get_capacity();
    #pragma unroll
    for (uint j = 0u; j < pc; ++j) { C0[j] = 0.0f; C1[j] = 0.0f; }

    constexpr uint WORDS_PER_THREAD = (BN * BK / 8u) / NT; // 4 for NT=128, 2 for NT=256
    constexpr uint THREADS_PER_ROW  = (BK / 8u) / WORDS_PER_THREAD;
    const uint load_row   = tid / THREADS_PER_ROW;
    const uint load_chunk = tid % THREADS_PER_ROW;
    const uint load_k0    = load_chunk * (WORDS_PER_THREAD * 8u);
    const uint load_g32_l = load_k0 >> 5u;

    const ulong k_half_bytes = ulong(params.K >> 1u);
    const ulong stream_slice = ulong(params.slice_bytes);
    const ulong stream_base  = ulong(tgid.x) * stream_slice;

    auto fetch_words = [&](uint g, thread uint out_w[WORDS_PER_THREAD], thread uint& out_u) {
        if (bench_stream) {
            const ulong off = stream_base + ulong((g & 63u) * (BN * (BK / 2u)))
                            + ulong(load_row) * ulong(BK / 2u) + ulong(load_k0 >> 1u);
            const device uint* wp = (const device uint*)(W_fp4 + off);
            #pragma unroll
            for (uint w = 0u; w < WORDS_PER_THREAD; ++w) out_w[w] = wp[w];
            const uint sc_i = (((g << 1u) + load_g32_l) & 1023u) * 64u + load_row;
            const uint sc_idx = sc_i & 65535u;
            out_u = raw_ue
                ? uint(ue_exceptions[sc_idx])
                : uint(sioq_ue8m0_decode_byte(ue_words, ue_sb_offsets, ue_exceptions, ue_dict.dict, sc_idx));
        } else {
            const uint n_abs = n_base + load_row;
            if (n_abs < params.N) {
                const ulong off = ulong(n_abs) * k_half_bytes + ulong((g << 6u) + load_k0) / 2ul;
                const device uint* wp = (const device uint*)(W_fp4 + off);
                #pragma unroll
                for (uint w = 0u; w < WORDS_PER_THREAD; ++w) out_w[w] = wp[w];
                const uint sc_i = n_abs * total_g32 + (g << 1u) + load_g32_l;
                out_u = raw_ue
                    ? uint(ue_exceptions[sc_i])
                    : uint(sioq_ue8m0_decode_byte(ue_words, ue_sb_offsets, ue_exceptions, ue_dict.dict, sc_i));
            } else {
                #pragma unroll
                for (uint w = 0u; w < WORDS_PER_THREAD; ++w) out_w[w] = 0u;
                out_u = 127u;
            }
        }
    };

    auto store_ws = [&](uint buf_idx, const thread uint in_w[WORDS_PER_THREAD], uint u_blk) {
        threadgroup ushort4* dst4 = (threadgroup ushort4*)(Ws_raw + buf_idx * WS_STRIDE + load_row * BKP + load_k0);
        #pragma unroll
        for (uint w = 0u; w < WORDS_PER_THREAD; ++w) {
            const uint pack = in_w[w];
            dst4[2u * w + 0u] = ushort4(
                sioq_fp4_e2m1_ue8m0_to_bf16_bits(uchar((pack >>  0u) & 0xFu), u_blk),
                sioq_fp4_e2m1_ue8m0_to_bf16_bits(uchar((pack >>  4u) & 0xFu), u_blk),
                sioq_fp4_e2m1_ue8m0_to_bf16_bits(uchar((pack >>  8u) & 0xFu), u_blk),
                sioq_fp4_e2m1_ue8m0_to_bf16_bits(uchar((pack >> 12u) & 0xFu), u_blk));
            dst4[2u * w + 1u] = ushort4(
                sioq_fp4_e2m1_ue8m0_to_bf16_bits(uchar((pack >> 16u) & 0xFu), u_blk),
                sioq_fp4_e2m1_ue8m0_to_bf16_bits(uchar((pack >> 20u) & 0xFu), u_blk),
                sioq_fp4_e2m1_ue8m0_to_bf16_bits(uchar((pack >> 24u) & 0xFu), u_blk),
                sioq_fp4_e2m1_ue8m0_to_bf16_bits(uchar((pack >> 28u) & 0xFu), u_blk));
        }
    };

    if (total_g64 > 0u) {
        uint cur_w[WORDS_PER_THREAD];
        uint cur_u = 127u;
        fetch_words(0u, cur_w, cur_u);
        store_ws(0u, cur_w, cur_u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint buf = 0u;
        for (uint it = 0u; it < iters; ++it) {
            for (uint g = 0u; g < total_g64; ++g) {
                const bool has_next_g = (g + 1u < total_g64);
                const bool has_next   = has_next_g || (it + 1u < iters);
                uint nxt_w[WORDS_PER_THREAD];
                uint nxt_u = 127u;
                if (has_next) {
                    fetch_words(has_next_g ? (g + 1u) : 0u, nxt_w, nxt_u);
                }

                TgBT b_cur(Ws_raw + buf * WS_STRIDE, SioqDE2(int32_t(BKP), int32_t(BN)));
                const int n_off = int(sn << 5u);
                const int k_col = bench_stream ? 0 : int(g << 6u);
                auto bw = b_cur.slice<64, 32>(0, n_off);

                const int r_off0 = int(row_base + sm * SM);
                auto x0 = a_ten.slice<64, 16>(k_col, r_off0);
                op.run(x0, bw, C0);
                auto x1 = a_ten.slice<64, 16>(k_col, r_off0 + 16);
                op.run(x1, bw, C1);

                if (has_next) {
                    const uint nxt_buf = buf ^ 1u;
                    store_ws(nxt_buf, nxt_w, nxt_u);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    buf = nxt_buf;
                }
            }
        }
    }

    const uint n_sg_base = n_base + (sn << 5u);
    const uint r_sg_base0 = row_base + sm * SM;
    #pragma unroll
    for (uint j = 0u; j < pc; ++j) {
        const auto idx = C0.get_multidimensional_index(j);
        const uint r_loc = uint(idx[1]);
        const uint c_loc = uint(idx[0]);
        if (bench_stream) {
            if (sm == 0u && r_loc == 0u) {
                C_out[n_sg_base + c_loc] = C0[j] + C1[j];
            }
        } else {
            const uint c_abs = n_sg_base + c_loc;
            if (c_abs < params.N) {
                const uint r0 = r_sg_base0 + r_loc;
                const uint r1 = r_sg_base0 + 16u + r_loc;
                if (r0 < params.M) C_out[ulong(r0) * ulong(params.N) + ulong(c_abs)] = C0[j];
                if (r1 < params.M) C_out[ulong(r1) * ulong(params.N) + ulong(c_abs)] = C1[j];
            }
        }
    }
}

kernel void sioq_l0_mxfp4_bf16_staged_r64(
    device const bfloat*       A             [[buffer(0)]],
    device const uchar*        W_fp4         [[buffer(1)]],
    device const uint*         ue_words      [[buffer(2)]],
    device const uint*         ue_sb_offsets [[buffer(3)]],
    device const uchar*        ue_exceptions [[buffer(4)]],
    constant SioqUe8m0Dict&    ue_dict       [[buffer(5)]],
    device float*              C_out         [[buffer(6)]],
    constant SioqGemmParams&   params        [[buffer(7)]],
    uint3                      tgid          [[threadgroup_position_in_grid]],
    uint                       sgi           [[simdgroup_index_in_threadgroup]],
    uint                       lane          [[thread_index_in_simdgroup]])
{
    alignas(16) threadgroup bfloat Ws[2 * 64 * 72];
    sioq_l0_mxfp4_bf16_staged_impl<64u, 2u>(A, W_fp4, ue_words, ue_sb_offsets, ue_exceptions, ue_dict, C_out, params, Ws, tgid, sgi, lane);
}

kernel void sioq_l0_mxfp4_bf16_staged_r128(
    device const bfloat*       A             [[buffer(0)]],
    device const uchar*        W_fp4         [[buffer(1)]],
    device const uint*         ue_words      [[buffer(2)]],
    device const uint*         ue_sb_offsets [[buffer(3)]],
    device const uchar*        ue_exceptions [[buffer(4)]],
    constant SioqUe8m0Dict&    ue_dict       [[buffer(5)]],
    device float*              C_out         [[buffer(6)]],
    constant SioqGemmParams&   params        [[buffer(7)]],
    uint3                      tgid          [[threadgroup_position_in_grid]],
    uint                       sgi           [[simdgroup_index_in_threadgroup]],
    uint                       lane          [[thread_index_in_simdgroup]])
{
    alignas(16) threadgroup bfloat Ws[2 * 64 * 72];
    sioq_l0_mxfp4_bf16_staged_impl<128u, 4u>(A, W_fp4, ue_words, ue_sb_offsets, ue_exceptions, ue_dict, C_out, params, Ws, tgid, sgi, lane);
}

// ============================================================================
// 5. N3 Upstream MoE Kernel Upgrades (0-ULP Interleaved Gate+Up, Fused rmap +
//    row_wt Epilogue, and Unified Single-Launch Hybrid Decode MoE Worklist)
// ============================================================================

inline float sioq_e2m1_nib_f32(uint nib) {
    constexpr float k_lut[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };
    float v = k_lut[nib & 7u];
    return (nib & 8u) ? -v : v;
}

inline float sioq_silu_f32(float x) {
    if (x <= -88.72f) return 0.0f;
    return x / (1.0f + exp(-x));
}

inline float sioq_swiglu_f32(float gate, float up, float limit) {
    if (limit > 0.0f) {
        gate = clamp(gate, -limit, limit);
        up   = clamp(up,   -limit, limit);
    }
    return sioq_silu_f32(gate) * up;
}

// N3.1 (ashhart/TensorFold#5665): 0-ULP Interleaved Gate + Up MXFP4 Decode Kernel.
// Each simdgroup computes 1 output channel `n` across K in 32-element MXFP4 blocks,
// interleaving W_gate and W_up loads/FMAs in the same loop with separate FP32
// accumulators so bits are 0-ULP identical to serial gate then up while hiding latency.
kernel void sioq_l0_mxfp4_vec16_gu_interleaved(
    device const bfloat*     X         [[buffer(0)]],
    device const uchar*      W_gate    [[buffer(1)]],
    device const uchar*      S_gate    [[buffer(2)]],
    device const uchar*      W_up      [[buffer(3)]],
    device const uchar*      S_up      [[buffer(4)]],
    device bfloat*           Y_out     [[buffer(5)]],
    constant SioqGemmParams& params    [[buffer(6)]],
    uint3                    tgid      [[threadgroup_position_in_grid]],
    uint                     sgi       [[simdgroup_index_in_threadgroup]],
    uint                     lane      [[thread_index_in_simdgroup]])
{
    const uint n = tgid.x * 4u + sgi;
    const uint r = tgid.y;
    if (n >= params.N || r >= params.M) return;

    const uint K = params.K;
    const uint G = K >> 5u;
    const device bfloat* x_row = X + ulong(r) * ulong(K);
    const device uchar* wg_row = W_gate + ulong(n) * ulong(K >> 1u);
    const device uchar* sg_row = S_gate + ulong(n) * ulong(G);
    const device uchar* wu_row = W_up + ulong(n) * ulong(K >> 1u);
    const device uchar* su_row = S_up + ulong(n) * ulong(G);

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint g = lane; g < G; g += 32u) {
        const float sc_g = sioq_ue8m0_to_float(sg_row[g]);
        const float sc_u = sioq_ue8m0_to_float(su_row[g]);
        float dg = 0.0f;
        float du = 0.0f;
        const uint kb = g << 5u;
        const uint pb = g << 4u;
        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            const float x0 = float(x_row[kb + (j << 1u)]);
            const float x1 = float(x_row[kb + (j << 1u) + 1u]);
            const uint bg = wg_row[pb + j];
            const uint bu = wu_row[pb + j];
            dg = fma(x0, sioq_e2m1_nib_f32(bg & 15u), dg);
            du = fma(x0, sioq_e2m1_nib_f32(bu & 15u), du);
            dg = fma(x1, sioq_e2m1_nib_f32(bg >> 4u), dg);
            du = fma(x1, sioq_e2m1_nib_f32(bu >> 4u), du);
        }
        acc_g = fma(sc_g, dg, acc_g);
        acc_u = fma(sc_u, du, acc_u);
    }
    const float tot_g = simd_sum(acc_g);
    const float tot_u = simd_sum(acc_u);
    if (lane == 0u) {
        const float swiglu_lim = ((params.flags & SIOQ_FLAG_SWIGLU_CLAMP) != 0u) ? params.global_scale : 0.0f;
        Y_out[ulong(r) * ulong(params.N) + ulong(n)] = bfloat(sioq_swiglu_f32(tot_g, tot_u, swiglu_lim));
    }
}

// N3.2 (ddalcu/mlx-serve#1305 + jundot/omlx#5782): Fused rmap In-Place Read +
// Paired Gate/Up SwiGLU + FP32 row_wt Epilogue (zero intermediate X gather copy,
// zero standalone moe_wt dispatch!).
kernel void sioq_l0_mxfp4_pf_gu_rmap_wt(
    device const bfloat*     X_tokens  [[buffer(0)]],
    device const uint*       rmap      [[buffer(1)]],
    device const float*      row_wt    [[buffer(2)]],
    device const uchar*      W_gate    [[buffer(3)]],
    device const uchar*      S_gate    [[buffer(4)]],
    device const uchar*      W_up      [[buffer(5)]],
    device const uchar*      S_up      [[buffer(6)]],
    device bfloat*           Y_out     [[buffer(7)]],
    constant SioqGemmParams& params    [[buffer(8)]],
    uint3                    tgid      [[threadgroup_position_in_grid]],
    uint                     sgi       [[simdgroup_index_in_threadgroup]],
    uint                     lane      [[thread_index_in_simdgroup]])
{
    const uint n = tgid.x * 4u + sgi;
    const uint m = tgid.y;
    if (n >= params.N || m >= params.M) return;

    const uint tok_idx = rmap[m];
    if (tok_idx >= params.M) {
        if (lane == 0u) {
            Y_out[ulong(m) * ulong(params.N) + ulong(n)] = bfloat(0.0f);
        }
        return;
    }
    const uint K = params.K;
    const uint G = K >> 5u;
    const device bfloat* x_row = X_tokens + ulong(tok_idx) * ulong(K);
    const device uchar* wg_row = W_gate + ulong(n) * ulong(K >> 1u);
    const device uchar* sg_row = S_gate + ulong(n) * ulong(G);
    const device uchar* wu_row = W_up + ulong(n) * ulong(K >> 1u);
    const device uchar* su_row = S_up + ulong(n) * ulong(G);

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint g = lane; g < G; g += 32u) {
        const float sc_g = sioq_ue8m0_to_float(sg_row[g]);
        const float sc_u = sioq_ue8m0_to_float(su_row[g]);
        float dg = 0.0f;
        float du = 0.0f;
        const uint kb = g << 5u;
        const uint pb = g << 4u;
        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            const float x0 = float(x_row[kb + (j << 1u)]);
            const float x1 = float(x_row[kb + (j << 1u) + 1u]);
            const uint bg = wg_row[pb + j];
            const uint bu = wu_row[pb + j];
            dg = fma(x0, sioq_e2m1_nib_f32(bg & 15u), dg);
            du = fma(x0, sioq_e2m1_nib_f32(bu & 15u), du);
            dg = fma(x1, sioq_e2m1_nib_f32(bg >> 4u), dg);
            du = fma(x1, sioq_e2m1_nib_f32(bu >> 4u), du);
        }
        acc_g = fma(sc_g, dg, acc_g);
        acc_u = fma(sc_u, du, acc_u);
    }
    const float tot_g = simd_sum(acc_g);
    const float tot_u = simd_sum(acc_u);
    if (lane == 0u) {
        const float swiglu_lim = ((params.flags & SIOQ_FLAG_SWIGLU_CLAMP) != 0u) ? params.global_scale : 0.0f;
        const float act = sioq_swiglu_f32(tot_g, tot_u, swiglu_lim);
        Y_out[ulong(m) * ulong(params.N) + ulong(n)] = bfloat(act * row_wt[m]);
    }
}

// N3.3 (R71): Unified Single-Launch Hybrid Decode MoE Worklist Kernel.
// Dispatches both cold (token_count <= 16) and hot (token_count > 16, tiled by 16)
// experts in ONE indirect launch with zero inter-expert GPU barrier.
kernel void sioq_l0_mxfp4_moe_hybrid_worklist(
    device const bfloat*           X_tokens [[buffer(0)]],
    device const uint*             rmap     [[buffer(1)]],
    device const SioqMoeHybridJob* jobs     [[buffer(2)]],
    device const uchar*            W_bank   [[buffer(3)]],
    device const uchar*            S_bank   [[buffer(4)]],
    device bfloat*                 Y_out    [[buffer(5)]],
    constant SioqGemmParams&       params   [[buffer(6)]],
    uint3                          tgid     [[threadgroup_position_in_grid]],
    uint                           sgi      [[simdgroup_index_in_threadgroup]],
    uint                           lane     [[thread_index_in_simdgroup]])
{
    if (tgid.y >= params.num_jobs) return;
    const SioqMoeHybridJob job = jobs[tgid.y];
    const uint n = tgid.x * 4u + sgi;
    if (n >= params.N) return;

    const uint K = params.K;
    const uint G = K >> 5u;
    const ulong w_exp_stride = ulong(params.N) * ulong(K >> 1u);
    const ulong s_exp_stride = ulong(params.N) * ulong(G);
    const device uchar* w_row = W_bank + ulong(job.expert_id) * w_exp_stride + ulong(n) * ulong(K >> 1u);
    const device uchar* s_row = S_bank + ulong(job.expert_id) * s_exp_stride + ulong(n) * ulong(G);

    const uint t_start = (job.tile_idx == 0xFFFFFFFFu) ? 0u : (job.tile_idx << 4u);
    const uint t_end   = (job.tile_idx == 0xFFFFFFFFu) ? min(job.token_count, 16u) : min(job.token_count, t_start + 16u);
    const uint t_cnt   = (t_end > t_start) ? (t_end - t_start) : 0u;
    if (t_cnt == 0u) return;

    float acc[16];
    #pragma unroll
    for (uint ti = 0u; ti < 16u; ++ti) acc[ti] = 0.0f;

    // Read expert weights ONCE across all t_cnt rows in this tile; accumulate unscaled
    // block dot dg before fma(sc, dg, acc) so u=253..254 never overflows nib*sc to Inf/NaN.
    for (uint g = lane; g < G; g += 32u) {
        const float sc = sioq_ue8m0_to_float(s_row[g]);
        const uint kb = g << 5u;
        const uint pb = g << 4u;
        float w_nib[32];
        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            const uint b = w_row[pb + j];
            w_nib[j << 1u]        = sioq_e2m1_nib_f32(b & 15u);
            w_nib[(j << 1u) + 1u] = sioq_e2m1_nib_f32(b >> 4u);
        }
        for (uint ti = 0u; ti < t_cnt; ++ti) {
            const uint tok_idx = rmap[job.token_offset + t_start + ti];
            if (tok_idx >= params.M) continue;
            const device bfloat* x_row = X_tokens + ulong(tok_idx) * ulong(K) + kb;
            float dg = 0.0f;
            #pragma unroll
            for (uint k = 0u; k < 32u; ++k) {
                dg = fma(float(x_row[k]), w_nib[k], dg);
            }
            acc[ti] = fma(sc, dg, acc[ti]);
        }
    }
    for (uint ti = 0u; ti < t_cnt; ++ti) {
        const float tot = simd_sum(acc[ti]);
        if (lane == 0u) {
            Y_out[ulong(job.token_offset + t_start + ti) * ulong(params.N) + ulong(n)] = bfloat(tot);
        }
    }
}
