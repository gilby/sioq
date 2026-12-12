#ifndef SIOQ_METAL_COMMON_H
#define SIOQ_METAL_COMMON_H

#include <metal_stdlib>
#include <metal_simdgroup>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

using SioqDE2 = dextents<int32_t, 2>;

// ============================================================================
// SIOQ v6 Shared Constants & Flags (matching include/sioq_format.h)
// ============================================================================

constant uint SIOQ_INT8_K_MAX_CONST       = 131008u; // Exact int32 overflow safety guard
constant uint SIOQ_FLAG_OPEN_CHAIN        = (1u << 0u);
constant uint SIOQ_FLAG_RAW_UE8M0         = (1u << 1u);
constant uint SIOQ_FLAG_CB_EXLR8_E4M3     = (1u << 2u);
constant uint SIOQ_FLAG_STREAM_BENCH      = (1u << 3u);
constant uint SIOQ_FLAG_STATE12           = (1u << 4u);
constant uint SIOQ_FLAG_DIRECT_ROWS       = (1u << 5u);
constant uint SIOQ_FLAG_ROW_MAJOR_FP4     = (1u << 6u); // Row-major MXFP4 expert layout
constant uint SIOQ_FLAG_CB_TFQ5_WEYL16    = (1u << 7u); // Weyl Golden-Angle 16b codebook
constant uint SIOQ_FLAG_SUBNORMAL_4096    = (1u << 8u); // Subnormal *4096.0f epilogue fold
constant uint SIOQ_FLAG_PAIR_MAJOR        = (1u << 9u); // [OT/2][IT][2][n] pair-major tiles
constant uint SIOQ_FLAG_PER_EXPERT_TIER   = (1u << 10u); // Heterogeneous mixed-tier MoE bank
constant uint SIOQ_FLAG_FUSED_SV_FWHT     = (1u << 11u); // v6.1: fused sv * FWHT-128 epilogue
constant uint SIOQ_FLAG_PER_ROWBLK_RATE   = (1u << 12u); // v6.1: per-128-row-block mixed rates
constant uint SIOQ_FLAG_SWIGLU_CLAMP      = (1u << 13u); // v6.2: clamp SwiGLU gate/up to +/-params.global_scale
constant uint SIOQ_FLAG_CB_POP7_I8        = (1u << 14u); // v0.8: Septenary POP7 popcount6 binomial codebook (-3..+3)
constant uint SIOQ_FLAG_CB_POP25          = (1u << 15u); // v0.9: Universal 25-level POP25 popcount24 binomial codebook (-12..+12)

// Matches include/sioq_format.h / sioq_format.zig: Tier enum values
constant ushort SIOQ_TIER_NATIVE_MXFP4     = 4u;
constant ushort SIOQ_TIER_TRELLIS_RING128  = 6u;
constant ushort SIOQ_TIER_TRELLIS_OPEN_SEG = 7u;

// Matches include/sioq_format.h: sioq_expert_tier_entry_t (32 bytes)
struct SioqExpertTierEntry {
    uint   expert_id;
    ushort sub_tier;
    ushort rate_q4;
    ushort codebook;
    ushort flags;
    uint   data_bytes;
    ulong  data_rel_off;
    uint   scale_rel_off;
    uint   scale_bytes;
};

// Matches include/sioq_scheduler.h: sioq_moe_job_t (16 bytes)
struct SioqMoeJob {
    uint expert_id;     // Sorted ascending for contiguous weight DRAM access
    uint token_offset;  // Start index into grouped_rows[]
    uint token_count;   // Active rows routed to this expert (1..R)
    uint m_tiles;       // ceil(token_count / 16) NAX M=16 tiles
};

// Shared GEMM parameter block (48 bytes, 4-byte aligned)
struct SioqGemmParams {
    uint  M;              // Total rows in activation matrix A
    uint  N;              // Output channels (multiple of 32)
    uint  K;              // Input channels (multiple of 128 for trellis, 64 for L0/P3)
    uint  R_tile;         // Rows per threadgroup M-tile (<= 64, e.g. 16, 32, 64)
    uint  row_offset;     // Row offset into A (for c8w row-slot invariance tests)
    uint  rate_q4;        // Quarter-step trellis rate in {8,9,10,11,12,13,14,16}
    uint  flags;          // SIOQ_FLAG_* bitmask
    uint  stride_expert;  // Byte stride between stacked MoE experts
    uint  num_jobs;       // Active SioqMoeJob count (for MoE indirect)
    float global_scale;   // Global FP32 tensor scale (e.g. NVFP4 phi, default 1.0f)
    uint  iters;          // Compute-bench loop iterations (default 1)
    uint  slice_bytes;    // Per-simdgroup weight slice bytes in stream-bench mode
};

// Compile-time M-tile count (1=16r, 2=32r, 4=64r) bound via MTLFunctionConstantValues(0)
// so register accumulators C[SIOQ_TM][16] never spill to thread-local stack memory.
constant uint SIOQ_TM [[function_constant(0)]];

// ============================================================================
// 1. Procedural 16-bit Hash -> FP16 Codebook (4-op, 1-multiply half2 sum)
//    Matches src/core/sioq_math.c:sioq_codebook_eval() bit-for-bit!
// ============================================================================

inline half sioq_hash16_to_half(ushort state16) {
    uint x = uint(state16) * 0xCBAC1FEDu;
    x = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
    const half2 h = as_type<half2>(x);
    return h.x + h.y;
}

inline half2 sioq_hash16_to_half2(ushort s0, ushort s1) {
    return half2(sioq_hash16_to_half(s0), sioq_hash16_to_half(s1));
}

// SIOQ v6 Weyl Golden-Angle 16-bit Gaussian codebook (matches sioq_math.c:SIOQ_CB_TFQ5_WEYL16)
inline half sioq_weyl16_to_half(ushort state16) {
    uint x = (uint(state16 ^ 0x5A5Au) * 0x61C88647u) + 0x9E3779B9u;
    x = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
    const half2 h = as_type<half2>(x);
    return h.x + h.y;
}

// SIOQ v0.8 Septenary POP7 popcount6 binomial codebook (matches sioq_math.h:sioq_pop7_eval_i8)
// Decodes directly to signed int8 in {-3..+3} (0-ULP exact in half/fp32 and direct-INT8 NAX).
inline char sioq_pop7_eval_i8(ushort state16) {
    uint m = (uint(state16) * 0xCBAC1FEDu + 0x9E3779B9u) >> 26u;
    return char(int(popcount(m)) - 3);
}

inline half sioq_pop7_to_half(ushort state16) {
    return half(sioq_pop7_eval_i8(state16));
}

inline half2 sioq_pop7_to_half2(ushort s0, ushort s1) {
    return half2(sioq_pop7_to_half(s0), sioq_pop7_to_half(s1));
}

// SIOQ v0.9 Universal 25-level POP25 popcount24 binomial codebook (matches sioq_math.h:sioq_pop25_eval_i8)
// Decodes directly to signed int8 in {-12..+12} (RMS = sqrt(6), zero extra ops vs POP7).
inline char sioq_pop25_eval_i8(ushort state16) {
    uint m = (uint(state16) * 0xCBAC1FEDu + 0x9E3779B9u) >> 8u;
    return char(int(popcount(m)) - 12);
}

inline half sioq_pop25_to_half(ushort state16) {
    return half(sioq_pop25_eval_i8(state16));
}

inline half2 sioq_pop25_to_half2(ushort s0, ushort s1) {
    return half2(sioq_pop25_to_half(s0), sioq_pop25_to_half(s1));
}

// ============================================================================
// 2. Verified 2-op SWAR Uniform 4-bit [0..15] -> Signed INT8 [-8..+7]
//    Matches include/sioq_math.h:sioq_swar_u4_to_i8x4() bit-for-bit!
// ============================================================================

inline uint sioq_swar_u4_to_i8x4(uint nib) {
    return (nib + 0x78787878u) ^ 0x80808080u;
}

// ============================================================================
// 3. Pre-M5 Lane Remap Permutation S(l)
//    Matches include/sioq_math.h:sioq_lane_remap_m1_m4() bit-for-bit!
// ============================================================================

inline uint sioq_lane_remap_m1_m4(uint lane) {
    return (lane & ~9u) | ((lane >> 3u) & 1u) | ((lane & 1u) << 3u);
}

// ============================================================================
// 4. Branchless Prefix-Masked Popcount UE8M0 Scale Decoder
//    Matches include/sioq_packers.h: 16 scales/uint32, 128 scales/superblock
// ============================================================================

inline uchar sioq_ue8m0_decode_byte(device const uint*  words,
                                    device const uint*  sb_offsets,
                                    device const uchar* exceptions,
                                    constant uchar      dict[3],
                                    uint                idx) {
    const uint w_idx = idx >> 4u;
    const uint b     = idx & 15u;
    const uint w     = words[w_idx];
    const uint code2 = (w >> (2u * b)) & 3u;
    if (code2 < 3u) {
        return dict[code2];
    }
    const uint sb      = idx >> 7u;
    const uint w_base  = sb << 3u;
    const uint w_in_sb = w_idx & 7u;
    uint rank = sb_offsets[sb];
    for (uint k = 0u; k < w_in_sb; ++k) {
        const uint pw = words[w_base + k];
        rank += popcount((pw & (pw >> 1u)) & 0x55555555u);
    }
    const uint esc_bits = (w & (w >> 1u)) & 0x55555555u;
    const uint mask     = (1u << (2u * b)) - 1u;
    rank += popcount(esc_bits & mask);
    return exceptions[rank];
}

// Bounds-checked variant of sioq_ue8m0_decode_byte for untrusted/validated streams.
inline uchar sioq_ue8m0_decode_byte_checked(device const uint*  words,
                                            device const uint*  sb_offsets,
                                            device const uchar* exceptions,
                                            uint                num_exceptions,
                                            constant uchar      dict[3],
                                            uint                idx) {
    const uint w_idx = idx >> 4u;
    const uint b     = idx & 15u;
    const uint w     = words[w_idx];
    const uint code2 = (w >> (2u * b)) & 3u;
    if (code2 < 3u) {
        return dict[code2];
    }
    if (num_exceptions == 0u) {
        return dict[0];
    }
    const uint sb      = idx >> 7u;
    const uint w_base  = sb << 3u;
    const uint w_in_sb = w_idx & 7u;
    uint rank = sb_offsets[sb];
    for (uint k = 0u; k < w_in_sb; ++k) {
        const uint pw = words[w_base + k];
        rank += popcount((pw & (pw >> 1u)) & 0x55555555u);
    }
    const uint esc_bits = (w & (w >> 1u)) & 0x55555555u;
    const uint mask     = (1u << (2u * b)) - 1u;
    rank += popcount(esc_bits & mask);
    return exceptions[min(rank, num_exceptions - 1u)];
}

inline float sioq_ue8m0_to_float(uchar code) {
    if (code == 0u)   return 0x1p-127f;
    if (code == 255u) return NAN;
    return as_type<float>(uint(code) << 23u);
}

inline float sioq_ue8m0_decode(device const uint*  words,
                               device const uint*  sb_offsets,
                               device const uchar* exceptions,
                               constant uchar      dict[3],
                               uint                idx) {
    const uchar code = sioq_ue8m0_decode_byte(words, sb_offsets, exceptions, dict, idx);
    return sioq_ue8m0_to_float(code);
}

// ============================================================================
// 5. Coalesced 32-Lane Stripe Loader for 32x128 Super-Groups
//    Matches src/core/sioq_math.c:sioq_stripe_pack_32x128() bit-for-bit!
// ============================================================================

template <uint RATE_Q4>
inline void sioq_load_stripe_32x128(const device uint* group_base,
                                    uint               lane,
                                    thread uint        out_words[RATE_Q4]) {
    uint w_off  = 0u;
    uint in_off = 0u;

    // 1. Full uint4 stripes (4 words/lane = 512 B/stripe across 32 lanes)
    constexpr uint n_vec4 = RATE_Q4 >> 2u;
    #pragma unroll
    for (uint s = 0u; s < n_vec4; ++s) {
        const uint4 v = ((const device uint4*)(group_base + in_off))[lane];
        out_words[w_off + 0u] = v.x;
        out_words[w_off + 1u] = v.y;
        out_words[w_off + 2u] = v.z;
        out_words[w_off + 3u] = v.w;
        w_off  += 4u;
        in_off += 128u;
    }

    // 2. Optional uint2 stripe (2 words/lane = 256 B across 32 lanes)
    if constexpr ((RATE_Q4 & 2u) != 0u) {
        const uint2 v = ((const device uint2*)(group_base + in_off))[lane];
        out_words[w_off + 0u] = v.x;
        out_words[w_off + 1u] = v.y;
        w_off  += 2u;
        in_off += 64u;
    }

    // 3. Optional uint stripe (1 word/lane = 128 B across 32 lanes)
    if constexpr ((RATE_Q4 & 1u) != 0u) {
        out_words[w_off] = group_base[in_off + lane];
    }
}

// ============================================================================
// 6. Quarter-Step Trellis Rate Helpers & Sliding-Window Bit Extraction
//    Patterns match include/sioq_format.h & include/sioq_trellis.h:
//      6:{1,2,1,2}  7:{1,2,2,2}  8:{2,2,2,2}  9:{2,2,2,3} 10:{2,3,2,3}
//     11:{2,3,3,3} 12:{3,3,3,3} 13:{3,3,3,4} 14:{3,4,3,4} 16:{4,4,4,4} 20:{5,5,5,5}
// ============================================================================

template <uint RATE_Q4>
inline constexpr uint sioq_rate_step_bits(uint sub) {
    constexpr uint k0 = (RATE_Q4 == 20u) ? 5u : ((RATE_Q4 >= 16u) ? 4u : ((RATE_Q4 >= 12u) ? 3u : ((RATE_Q4 >= 8u) ? 2u : 1u)));
    constexpr uint k1 = (RATE_Q4 == 20u) ? 5u : ((RATE_Q4 >= 16u) ? 4u : ((RATE_Q4 == 14u) ? 4u : ((RATE_Q4 >= 10u) ? 3u : 2u)));
    constexpr uint k2 = (RATE_Q4 == 20u) ? 5u : ((RATE_Q4 >= 16u) ? 4u : ((RATE_Q4 >= 11u) ? 3u : ((RATE_Q4 >= 7u) ? 2u : 1u)));
    constexpr uint k3 = RATE_Q4 - k0 - k1 - k2;
    return (sub == 0u) ? k0 : ((sub == 1u) ? k1 : ((sub == 2u) ? k2 : k3));
}

template <uint RATE_Q4>
inline constexpr uint sioq_rate_bit_offset(uint step) {
    constexpr uint k0 = sioq_rate_step_bits<RATE_Q4>(0u);
    constexpr uint k1 = sioq_rate_step_bits<RATE_Q4>(1u);
    constexpr uint k2 = sioq_rate_step_bits<RATE_Q4>(2u);
    const uint grp  = step >> 2u;
    const uint sub  = step & 3u;
    const uint pref = (sub == 0u) ? 0u
                    : (sub == 1u) ? k0
                    : (sub == 2u) ? (k0 + k1)
                                  : (k0 + k1 + k2);
    return grp * RATE_Q4 + pref;
}

// Reverse sliding-window bit offset for closed ring128 (matches sioq_trellis.c).
// Every step's 16-bit state is a stateless contiguous window starting at rev_pos!
template <uint RATE_Q4>
inline constexpr uint sioq_rate_rev_bit_offset(uint step) {
    return (RATE_Q4 * 32u) - (sioq_rate_bit_offset<RATE_Q4>(step) + sioq_rate_step_bits<RATE_Q4>(step & 3u));
}

inline ushort sioq_read_u16_window(const thread uint* wd, uint bit_pos) {
    const uint q  = bit_pos >> 5u;
    const uint sh = bit_pos & 31u;
    const uint w  = (sh == 0u)  ? wd[q]
                  : (sh <= 16u) ? (wd[q] >> sh)
                                : ((wd[q] >> sh) | (wd[q + 1u] << (32u - sh)));
    return ushort(w & 0xFFFFu);
}

inline uint sioq_read_nbits(const thread uint* wd, uint bit_pos, uint nbits) {
    const uint q  = bit_pos >> 5u;
    const uint sh = bit_pos & 31u;
    const uint w  = (sh + nbits <= 32u) ? (wd[q] >> sh)
                                        : ((wd[q] >> sh) | (wd[q + 1u] << (32u - sh)));
    return w & ((1u << nbits) - 1u);
}

// ============================================================================
// 7. Exact In-Register 1D Orthonormal FWHT-128 across 32 Simdgroup Lanes
//    Each lane holds 4 contiguous floats [4*lane .. 4*lane + 3].
//    Matches src/core/sioq_math.c:sioq_fwht128_1d() stage-for-stage!
// ============================================================================

inline float4 sioq_simd_fwht128(float4 v, uint lane) {
    // Local butterfly stage h = 1
    const float a0 = v.x + v.y;
    const float a1 = v.x - v.y;
    const float a2 = v.z + v.w;
    const float a3 = v.z - v.w;
    // Local butterfly stage h = 2
    float4 x = float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
    // 5 inter-lane stages h = 4, 8, 16, 32, 64 via simd_shuffle_xor
    #pragma unroll
    for (uint mask = 1u; mask <= 16u; mask <<= 1u) {
        const float4 peer = simd_shuffle_xor(x, ushort(mask));
        x = ((lane & mask) == 0u) ? (x + peer) : (peer - x);
    }
    return x * 0.088388347648318443f;
}

// Exact O(1) SplitMix64 sign generator matching sioq_gen_signs / sioq_format.genSigns bit-for-bit.
inline ulong sioq_splitmix64_word(ulong seed, ulong word_idx) {
    ulong z = seed + (word_idx + 1ul) * 0x9E3779B97F4A7C15ul;
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ul;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBul;
    return z ^ (z >> 31u);
}

// Four +/-1.0f signs for 128-block `blk` and SIMD lane `lane` (elements blk*128 + lane*4 + {0,1,2,3}).
inline float4 sioq_sign_block_f4(ulong seed, uint blk, uint lane) {
    const ulong word_idx = (ulong(blk) << 1ul) + ulong(lane >> 4u);
    const ulong bits     = sioq_splitmix64_word(seed, word_idx);
    const uint  shift    = (lane & 15u) << 2u;
    const uint  nib      = uint((bits >> shift) & 0xFul);
    return float4(
        ((nib & 1u) != 0u) ? 1.0f : -1.0f,
        ((nib & 2u) != 0u) ? 1.0f : -1.0f,
        ((nib & 4u) != 0u) ? 1.0f : -1.0f,
        ((nib & 8u) != 0u) ? 1.0f : -1.0f);
}

// ============================================================================
// 8. Exact FP8 E4M3FN & FP4 E2M1 -> FP16 Bit Decoders (for L0 Register Kernels)
// ============================================================================

inline half2 sioq_fp8_e4m3x2_to_half2(ushort2 bytes_u16) {
    const ushort2 mag  = bytes_u16 & ushort2(0x7Fu);
    const ushort2 norm = (mag << ushort2(7u)) + ushort2(0x2000u);
    const ushort2 sub  = as_type<ushort2>(half2(mag) * half2(half(0x1p-9f)));
    const ushort2 hh   = select(norm, sub, mag < ushort2(8u));
    const ushort2 bits = hh | ((bytes_u16 & ushort2(0x80u)) << ushort2(8u));
    return as_type<half2>(bits);
}

// Branchless 3-op bitwise SWAR FP8 E4M3 (normal range) -> half2 for peak register bench
inline half2 sioq_fp8_e4m3_lo2_fast(uint v) {
    const uint u  = (v & 0x000000FFu) | ((v & 0x0000FF00u) << 8u);
    const uint hh = (((u & 0x007F007Fu) << 7u) + 0x20002000u) | ((u & 0x00800080u) << 8u);
    return as_type<half2>(hh);
}

inline half2 sioq_fp8_e4m3_hi2_fast(uint v) {
    const uint u  = ((v >> 16u) & 0x000000FFu) | ((v >> 8u) & 0x00FF0000u);
    const uint hh = (((u & 0x007F007Fu) << 7u) + 0x20002000u) | ((u & 0x00800080u) << 8u);
    return as_type<half2>(hh);
}

inline half2 sioq_fp4_e2m1x2_to_half2(ushort2 nibs_u16) {
    const ushort2 mg   = nibs_u16 & ushort2(7u);
    const ushort2 hh   = select((mg << ushort2(9u)) + ushort2(0x3800u),
                                mg * ushort2(0x3800u),
                                mg < ushort2(2u));
    const ushort2 bits = hh | ((nibs_u16 & ushort2(8u)) << ushort2(12u));
    return as_type<half2>(bits);
}

// ============================================================================
// 9. SIOQ v6.2 STQ Subnormal-4096 Codebook & Branchless uint3 Funnel Readers
//    (N4: mirrors ddalcu/mlx-serve#1369 / beamivalice/sushi PAIR1 + *4096 fold)
// ============================================================================

// Decodes a pair of 16-bit trellis states into subnormal half2 values scaled by 2^-12
// (1/4096) WITHOUT per-pair `* half2(4096.0h)` inside the MMA inner loop; caller
// multiplies the fp32 MMA accumulator ONCE by `4096.0f` in the epilogue (NAX only).
// Matches src/core/sioq_math.c:sioq_codebook_eval(..., SIOQ_CB_STQ_SUBNORMAL4096) / 4096.0f
// bit-for-bit (0-ULP).
// NOTE: Requires MTLMathModeSafe (no FP16 subnormal FTZ) when compiling pipelines.
inline half2 sioq_stq_subnormal4096_to_half2(ushort s0, ushort s1) {
    const uint x0 = (uint(s0) * 0xCBAC1FEDu) & 0x83FF83FFu; // subnormal mantissa/sign (2^-24..2^-14)
    const uint x1 = (uint(s1) * 0xCBAC1FEDu) & 0x83FF83FFu;
    const half2 h0 = as_type<half2>(x0);
    const half2 h1 = as_type<half2>(x1);
    return half2(h0.x + h0.y, h1.x + h1.y);
}

// Branchless 16-bit window read across a 96-bit uint3 register lane (supports all
// PAIR1 rates n=24..64 and K2/K4/K5/K6/K8 funnels with zero divergent branches).
// bit_off must be in [0, 80]; avoids shift-by-32 UB when bi == 0 via (hi << 1) << (31 - bi).
inline ushort sioq_funnel_read_u16_u3(uint3 w, uint bit_off) {
    const uint wi = bit_off >> 5u;
    const uint bi = bit_off & 31u;
    const uint lo = (wi == 0u) ? w.x : ((wi == 1u) ? w.y : w.z);
    const uint hi = (wi == 0u) ? w.y : ((wi == 1u) ? w.z : 0u);
    const uint sh = (bi == 0u) ? lo : ((lo >> bi) | ((hi << 1u) << (31u - bi)));
    return ushort(sh & 0xFFFFu);
}

// Unified single-launch hybrid decode MoE worklist job (N3 / R71: cold <=16 & hot >16)
struct SioqMoeHybridJob {
    uint expert_id;
    uint token_offset;
    uint token_count;
    uint tile_idx;      // 0..ceil(token_count/16)-1 for hot NAX tiles; 0xFFFFFFFF for cold vec16
};

// ============================================================================
// 10. SIOQ v6.3 Direct-INT8 Trellis Helpers (SyAv t2..t3 & Split Q2/Q3 t3p5..t6)
//     - 4 packed uint8 weights per step in pure 32-bit integer arithmetic
//     - XOR 0x80808080u converts uint8 [0..255] -> signed int8 [-128..+127] for
//       native M5 Metal 4.1 int8_t x int8_t -> int32_t NAX matmul2d (217 TOPS)
//     - Exact integer epilogue: acc_u - (c256/256)*sum_a == acc_s + ((32768-c256)/256)*sum_a
// ============================================================================

constant uint SIOQ_SYAV_K[4]  = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
constant uint SIOQ_FITQ_K0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
constant uint SIOQ_FITQ_K1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

inline uint sioq_syav_word_u8(uint x, uint phase) {
    const uint p  = phase & 3u;
    const uint k  = (p == 0u) ? 0x229C08B7u :
                    (p == 1u) ? 0x1721C301u :
                    (p == 2u) ? 0x1CBE79B1u : 0xEF93FDEDu;
    const uint r1 = x * k;
    const uint m  = r1 & 0x87878787u;
    return (m + (m << 4u)) + r1; // exact == m * 0x11u + r1, eliminates 2nd 32-bit imul!
}

inline uint sioq_split_q2_coarse_u8(uint x, uint phase) {
    const uint p  = phase & 3u;
    const uint k0 = (p == 0u) ? 0xA4B0A0D3u :
                    (p == 1u) ? 0x56A38BFBu :
                    (p == 2u) ? 0x67BC822Du : 0xED744423u;
    const uint A = x * k0;
    return (A & 0x0F0F0F0Fu) + ((A >> 4u) & 0x0F0F0F0Fu);
}

inline uint sioq_split_q3_coarse_u8(uint x, uint phase) {
    const uint p  = phase & 3u;
    const uint k0 = (p == 0u) ? 0xA4B0A0D3u :
                    (p == 1u) ? 0x56A38BFBu :
                    (p == 2u) ? 0x67BC822Du : 0xED744423u;
    const uint k1 = (p == 0u) ? 0xCA260199u :
                    (p == 1u) ? 0xE0A3BAE7u :
                    (p == 2u) ? 0x30541CA5u : 0x6764AA37u;
    const uint A = x * k0;
    const uint B = x * k1;
    return (A & 0x0F0F0F0Fu) + ((A >> 4u) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
}

// Fast MSB-first circular L-bit window read from a ring of WC uint32 words (B_C = 32 * WC)
template <uint WC, uint KS, uint L>
inline uint sioq_u8_ring_window_dev(device const uint* w, uint step) {
    constexpr uint B_C = WC * 32u;
    int s0 = int((step + 1u) * KS) - int(L);
    if (s0 < 0) s0 += int(B_C);
    const uint j   = uint(s0) >> 5u;
    const uint off = uint(s0) & 31u;
    const uint w0  = w[j];
    const uint w1  = w[(j + 1u == WC) ? 0u : (j + 1u)];
    const ulong comb = (ulong(w0) << 32ul) | ulong(w1);
    const uint sh = 64u - off - L;
    if constexpr (L == 32u) {
        return uint(comb >> sh);
    } else {
        return uint((comb >> sh) & ((1ul << L) - 1ul));
    }
}

template <uint F_BITS>
inline uint sioq_u8_fine_word_dev(device const uint* wf, uint t) {
    if constexpr (F_BITS == 2u) {
        return (wf[t >> 2u] >> (2u * (t & 3u))) & 0x03030303u;
    } else if constexpr (F_BITS == 3u) {
        const uint g = t >> 3u;
        const uint s = t & 7u;
        const uint u0 = wf[3u * g + 0u];
        const uint u1 = wf[3u * g + 1u];
        const uint u2 = wf[3u * g + 2u];
        if (s == 0u) return u0 & 0x07070707u;
        if (s == 1u) return (u0 >> 3u) & 0x07070707u;
        if (s == 2u) return u1 & 0x07070707u;
        if (s == 3u) return (u1 >> 3u) & 0x07070707u;
        if (s == 4u) return u2 & 0x07070707u;
        if (s == 5u) return (u2 >> 3u) & 0x07070707u;
        if (s == 6u) return ((u0 >> 6u) & 0x03030303u) | ((u1 >> 4u) & 0x04040404u);
        return ((u1 >> 7u) & 0x01010101u) | ((u2 >> 5u) & 0x06060606u);
    } else if constexpr (F_BITS == 4u) {
        const uint u = wf[t >> 1u];
        return ((t & 1u) != 0u) ? ((u >> 4u) & 0x0F0F0F0Fu) : (u & 0x0F0F0F0Fu);
    }
    return 0u;
}

#endif // SIOQ_METAL_COMMON_H
