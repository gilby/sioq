#include "sioq_gfx115x.h"

#include <hip/hip_fp16.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * Zero-Copy mmap + hipHostRegisterMapped Reader (layout_abi = 4, 4096 B)
 * ========================================================================= */

struct sioq_gfx115x_reader {
    sioq_reader_t *core;
    uint32_t       shard_count;
    void          *host_bases[SIOQ_MAX_SHARDS];
    void          *dev_bases[SIOQ_MAX_SHARDS];
    uint64_t       shard_sizes[SIOQ_MAX_SHARDS];
    bool           registered[SIOQ_MAX_SHARDS];
};

sioq_status_t sioq_gfx115x_reader_open(const char *dir_path, sioq_gfx115x_reader_t **out_reader) {
    if (!dir_path || !out_reader) return SIOQ_ERR_INVALID_ARG;
    *out_reader = NULL;

    sioq_reader_t *core = NULL;
    sioq_status_t st = sioq_reader_open(dir_path, &core);
    if (st != SIOQ_OK) return st;

    const uint32_t align_b = sioq_reader_payload_align(core);
    if (align_b < 4096u || (align_b & 4095u) != 0u) {
        sioq_reader_close(core);
        return SIOQ_ERR_INVALID_ARG;
    }

    sioq_gfx115x_reader_t *r = (sioq_gfx115x_reader_t *)calloc(1u, sizeof(sioq_gfx115x_reader_t));
    if (!r) {
        sioq_reader_close(core);
        return SIOQ_ERR_OOM;
    }
    r->core = core;
    r->shard_count = sioq_reader_shard_count(core);

    for (uint32_t s = 0u; s < r->shard_count; ++s) {
        const void *base = NULL;
        uint64_t sz = 0ULL;
        st = sioq_reader_shard_mapping(core, s, &base, &sz);
        if (st != SIOQ_OK || !base || sz == 0ULL) {
            sioq_gfx115x_reader_close(r);
            return SIOQ_ERR_IO;
        }
        r->host_bases[s] = (void *)base;
        r->shard_sizes[s] = sz;

        hipError_t he = hipHostRegister((void *)base, (size_t)sz,
                                        hipHostRegisterMapped | hipHostRegisterReadOnly);
        if (he != hipSuccess) {
            (void)hipGetLastError();
            he = hipHostRegister((void *)base, (size_t)sz, hipHostRegisterMapped);
        }
        if (he != hipSuccess) {
            sioq_gfx115x_reader_close(r);
            return SIOQ_ERR_IO;
        }
        r->registered[s] = true;

        void *dptr = NULL;
        he = hipHostGetDevicePointer(&dptr, (void *)base, 0);
        if (he != hipSuccess || !dptr) {
            sioq_gfx115x_reader_close(r);
            return SIOQ_ERR_IO;
        }
        r->dev_bases[s] = dptr;
    }

    *out_reader = r;
    return SIOQ_OK;
}

void sioq_gfx115x_reader_close(sioq_gfx115x_reader_t *r) {
    if (!r) return;
    for (uint32_t s = 0u; s < r->shard_count; ++s) {
        if (r->registered[s] && r->host_bases[s]) {
            (void)hipHostUnregister(r->host_bases[s]);
            r->registered[s] = false;
        }
    }
    if (r->core) {
        sioq_reader_close(r->core);
        r->core = NULL;
    }
    free(r);
}

const sioq_reader_t *sioq_gfx115x_reader_core(const sioq_gfx115x_reader_t *r) {
    return r ? r->core : NULL;
}

sioq_status_t sioq_gfx115x_tensor_dev_views(const sioq_gfx115x_reader_t *r,
                                           const sioq_tensor_desc_t *desc,
                                           const void **out_dev_data,
                                           const void **out_dev_scales,
                                           const void **out_dev_aux) {
    if (!r || !desc || desc->shard_index >= r->shard_count) {
        return SIOQ_ERR_INVALID_ARG;
    }
    const uint8_t *dbase = (const uint8_t *)r->dev_bases[desc->shard_index];
    if (out_dev_data) {
        *out_dev_data = (desc->data_bytes > 0ULL) ? (const void *)(dbase + desc->data_offset) : NULL;
    }
    if (out_dev_scales) {
        *out_dev_scales = (desc->scale_bytes > 0ULL) ? (const void *)(dbase + desc->scale_offset) : NULL;
    }
    if (out_dev_aux) {
        *out_dev_aux = (desc->aux_bytes > 0ULL) ? (const void *)(dbase + desc->aux_offset) : NULL;
    }
    return SIOQ_OK;
}

/* =========================================================================
 * RDNA 3.5 (gfx1151) Wave32 WMMA Types & Bit-Exact Unpack Helpers
 * ========================================================================= */

typedef __bf16 bf16x16 __attribute__((ext_vector_type(16)));
typedef float  f32x8   __attribute__((ext_vector_type(8)));
typedef int    i32x4   __attribute__((ext_vector_type(4)));
typedef int    i32x8   __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float d_f16_bits_to_f32(uint16_t h) {
    __half hv;
    memcpy(&hv, &h, 2);
    return __half2float(hv);
}

__device__ __forceinline__ __bf16 d_f32_to_bf16(float f) {
    /* Branchless RNE FP32 -> BF16 (masks -0.0 -> +0.0 for gfx1151 v_dot2 safety) */
    uint32_t u = __float_as_uint(f);
    uint32_t is_zero = ((u & 0x7FFFFFFFu) == 0u);
    uint32_t lsb = (u >> 16u) & 1u;
    uint16_t b = is_zero ? 0u : (uint16_t)((u + 0x7FFFu + lsb) >> 16u);
    __bf16 out;
    memcpy(&out, &b, 2);
    return out;
}

/* Exact 0x6400 magic pk_fma unpack for two 4-bit unsigned nibbles -> float2 (q0, q1)
 * 0x6400 in FP16 == 1024.0h (1 ULP == 1.0h); __hfma2((0x6400|q), 1.0h, -1024.0h) == exact q! */
__device__ __forceinline__ float2 d_unpack_q4_pair_0x6400(uint8_t byte_val) {
    uint32_t q0 = (uint32_t)(byte_val & 0xFu);
    uint32_t q1 = (uint32_t)(byte_val >> 4u);
    uint32_t raw = (0x6400u | q0) | ((0x6400u | q1) << 16u);
    __half2 h_bias;
    memcpy(&h_bias, &raw, 4);
    const __half2 ones = __float2half2_rn(1.0f);
    const __half2 neg1024 = __float2half2_rn(-1024.0f);
    __half2 q_h2 = __hfma2(h_bias, ones, neg1024);
    return __half22float2(q_h2);
}

__device__ __forceinline__ float d_e2m1_f32(uint32_t nib) {
    static constexpr float kLut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kLut[nib & 0xFu];
}

__device__ __forceinline__ float d_e4m3fn_to_f32(uint8_t b) {
    uint32_t sign = (uint32_t)(b >> 7u) << 31u;
    uint32_t exp  = (b >> 3u) & 0xFu;
    uint32_t man  = b & 0x7u;
    if (exp == 0u) {
        float v = (float)man * (1.0f / 512.0f);
        return sign ? -v : v;
    }
    if (exp == 15u && man == 7u) return 0.0f;
    uint32_t bits = sign | ((exp + 120u) << 23u) | (man << 20u);
    return __uint_as_float(bits);
}

/* =========================================================================
 * KERNEL 1: sioq_gfx115x_q4_aff_g64
 * Wave32 Decode GEMV (0x6400 pk_fma, 0-ULP) + Wave32 BF16 WMMA Prefill
 * ========================================================================= */

template <int MAX_M>
__global__ void __launch_bounds__(128) k_q4_aff_g64_decode(
    const float    *__restrict__ X_f32,
    const uint8_t  *__restrict__ W_codes,
    const uint32_t *__restrict__ W_sb,
    float          *__restrict__ Out,
    uint32_t M, uint32_t N, uint32_t K) {
    const uint32_t wave_id = threadIdx.x >> 5u; /* 0..3 (Wave32) */
    const uint32_t lane    = threadIdx.x & 31u; /* 0..31 */
    const uint32_t n       = blockIdx.x * 4u + wave_id;
    if (n >= N) return;

    const uint32_t n_groups = K >> 6u; /* K / 64 */
    const uint8_t  *w_row = W_codes + (size_t)n * (K >> 1u);
    const uint32_t *s_row = W_sb + (size_t)n * n_groups;

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (uint32_t g0 = 0u; g0 < n_groups; g0 += 32u) {
        const uint32_t grp = g0 + lane;
        if (grp < n_groups) {
            const uint32_t sb = s_row[grp];
            const float sc = d_f16_bits_to_f32((uint16_t)(sb & 0xFFFFu));
            const float bi = d_f16_bits_to_f32((uint16_t)(sb >> 16u));
            const uint8_t *gp = w_row + (size_t)grp * 32u;

            float q64[64];
            #pragma unroll
            for (int i = 0; i < 32; ++i) {
                float2 qp = d_unpack_q4_pair_0x6400(gp[i]);
                q64[2 * i + 0] = qp.x;
                q64[2 * i + 1] = qp.y;
            }

            const uint32_t k_off = grp << 6u;
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if ((uint32_t)m < M) {
                    const float4 *xp = (const float4 *)(X_f32 + (size_t)m * K + k_off);
                    float sum_q = 0.0f;
                    float sum_x = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        float4 xv = xp[i];
                        sum_q = fmaf(xv.x, q64[4 * i + 0], sum_q);
                        sum_q = fmaf(xv.y, q64[4 * i + 1], sum_q);
                        sum_q = fmaf(xv.z, q64[4 * i + 2], sum_q);
                        sum_q = fmaf(xv.w, q64[4 * i + 3], sum_q);
                        sum_x += (xv.x + xv.y) + (xv.z + xv.w);
                    }
                    acc[m] += fmaf(sc, sum_q, bi * sum_x);
                }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if ((uint32_t)m < M) {
            float v = acc[m];
            v += __shfl_down(v, 16, 32);
            v += __shfl_down(v, 8, 32);
            v += __shfl_down(v, 4, 32);
            v += __shfl_down(v, 2, 32);
            v += __shfl_down(v, 1, 32);
            if (lane == 0u) Out[(size_t)m * N + n] = v;
        }
    }
}

/* Prefill Q4 Affine g64 GEMM (M > 16): BM=64 x BN=64 x BK=64 using Wave32 BF16 WMMA!
 * Unpacks K=64 integer q in [0..15] (100% exact in BF16 via 0x6400 pk_fma!) into LDS ONCE,
 * runs 4 v_wmma_f32_16x16x16_bf16_w32 instructions per group, then applies (sc * sum_q + bi * sum_x)
 * in FP32 ONCE per 64-element group -> zero per-element bias folds AND exact BF16-act parity! */
__global__ void __launch_bounds__(128) k_q4_aff_g64_prefill_wmma(
    const float    *__restrict__ X_f32,
    const uint8_t  *__restrict__ W_codes,
    const uint32_t *__restrict__ W_sb,
    float          *__restrict__ Out,
    uint32_t M, uint32_t N, uint32_t K) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 64;

    const uint32_t bm = blockIdx.y * BM;
    const uint32_t bn = blockIdx.x * BN;
    const uint32_t tid = threadIdx.x; /* 0..127 (4 Wave32s) */
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const uint32_t lane16  = lane & 15u;
    const uint32_t half_w  = lane >> 4u; /* 0 or 1 */
    const uint32_t wave_m  = (wave_id >> 1u) * 32u;
    const uint32_t wave_n  = (wave_id & 1u) * 32u;

    __shared__ __bf16 smA[BM][BK];
    __shared__ __bf16 smW[BN][BK];
    __shared__ float  smSumX[BM];
    __shared__ float  smSc[BN];
    __shared__ float  smBi[BN];

    f32x8 acc[2][2];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni)
            acc[mi][ni] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const uint32_t n_groups = K >> 6u;

    for (uint32_t g = 0u; g < n_groups; ++g) {
        const uint32_t k0 = g << 6u;

        /* 1. Load A [64][64] -> BF16 + compute row sum_x per M row (2 threads per row -> 128 threads) */
        {
            const uint32_t r = tid >> 1u;         /* 0..63 */
            const uint32_t half_c = (tid & 1u) * 32u; /* 0 or 32 */
            float part_sum = 0.0f;
            if (bm + r < M) {
                const float4 *xp = (const float4 *)(X_f32 + (size_t)(bm + r) * K + k0 + half_c);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float4 xv = xp[i];
                    smA[r][half_c + 4 * i + 0] = d_f32_to_bf16(xv.x);
                    smA[r][half_c + 4 * i + 1] = d_f32_to_bf16(xv.y);
                    smA[r][half_c + 4 * i + 2] = d_f32_to_bf16(xv.z);
                    smA[r][half_c + 4 * i + 3] = d_f32_to_bf16(xv.w);
                    part_sum += (xv.x + xv.y) + (xv.z + xv.w);
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 32; ++i) smA[r][half_c + i] = d_f32_to_bf16(0.0f);
            }
            /* Pair-reduce adjacent lanes (tid ^ 1) for full 64-element row sum */
            float other = __shfl_xor(part_sum, 1, 32);
            if ((tid & 1u) == 0u) smSumX[r] = part_sum + other;
        }

        /* 2. Load W_sb [64] (first 64 threads) */
        if (tid < BN) {
            const uint32_t gr = bn + tid;
            if (gr < N) {
                uint32_t sb = W_sb[(size_t)gr * n_groups + g];
                smSc[tid] = d_f16_bits_to_f32((uint16_t)(sb & 0xFFFFu));
                smBi[tid] = d_f16_bits_to_f32((uint16_t)(sb >> 16u));
            } else {
                smSc[tid] = 0.0f;
                smBi[tid] = 0.0f;
            }
        }

        /* 3. Unpack W_codes [64][32 B] -> smW [64][64 bf16] ONCE per K=64 stage via 0x6400 pk_fma! */
        {
            const uint32_t r = tid >> 1u;             /* 0..63 */
            const uint32_t half_b = (tid & 1u) * 16u; /* 0 or 16 bytes -> 32 weights */
            const uint32_t gr = bn + r;
            if (gr < N) {
                const uint8_t *gp = W_codes + (size_t)gr * (K >> 1u) + (k0 >> 1u) + half_b;
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    float2 qp = d_unpack_q4_pair_0x6400(gp[i]);
                    smW[r][half_b * 2u + 2 * i + 0] = d_f32_to_bf16(qp.x);
                    smW[r][half_b * 2u + 2 * i + 1] = d_f32_to_bf16(qp.y);
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 32; ++i) smW[r][half_b * 2u + i] = d_f32_to_bf16(0.0f);
            }
        }
        __syncthreads();

        /* 4. 2x2 WMMA tiles per wave across 4 K=16 stages -> accumulate sum_q, then fold sc/bi ONCE! */
        f32x8 grp_q[2][2];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni)
                grp_q[mi][ni] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const uint32_t k_sub = ks * 16u;
            bf16x16 a_frag[2], b_frag[2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint32_t m_row = wave_m + mi * 16u + lane16;
                a_frag[mi] = *(const bf16x16 *)&smA[m_row][k_sub];
            }
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const uint32_t n_row = wave_n + ni * 16u + lane16;
                b_frag[ni] = *(const bf16x16 *)&smW[n_row][k_sub];
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    grp_q[mi][ni] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                        a_frag[mi], b_frag[ni], grp_q[mi][ni]);
                }
            }
        }

        /* Apply group scale & bias once in FP32!
         * In Wave32 WMMA, lane holds column n = wave_n + ni*16 + lane16, rows m = wave_m + mi*16 + 2*i + half_w */
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const uint32_t n_local = wave_n + ni * 16u + lane16;
            const float sc = smSc[n_local];
            const float bi = smBi[n_local];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t m_local = wave_m + mi * 16u + (uint32_t)(2 * i) + half_w;
                    acc[mi][ni][i] += fmaf(sc, grp_q[mi][ni][i], bi * smSumX[m_local]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const uint32_t col = bn + wave_n + ni * 16u + lane16;
        if (col >= N) continue;
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t row = bm + wave_m + mi * 16u + (uint32_t)(2 * i) + half_w;
                if (row < M) {
                    Out[(size_t)row * N + col] = acc[mi][ni][i];
                }
            }
        }
    }
}

hipError_t sioq_gfx115x_q4_aff_g64(
    const float    *X_f32,
    const uint8_t  *W_codes,
    const uint32_t *W_sb_f16x2,
    float          *Out,
    uint32_t        M,
    uint32_t        N,
    uint32_t        K,
    hipStream_t     stream) {
    if (!X_f32 || !W_codes || !W_sb_f16x2 || !Out || M == 0u || N == 0u || (K & 63u) != 0u) {
        return hipErrorInvalidValue;
    }
    if (M == 1u) {
        dim3 grid((N + 3u) / 4u);
        hipLaunchKernelGGL(k_q4_aff_g64_decode<1>, grid, 128, 0, stream, X_f32, W_codes, W_sb_f16x2, Out, M, N, K);
    } else if (M <= 8u) {
        dim3 grid((N + 3u) / 4u);
        hipLaunchKernelGGL(k_q4_aff_g64_decode<8>, grid, 128, 0, stream, X_f32, W_codes, W_sb_f16x2, Out, M, N, K);
    } else if (M <= 16u) {
        dim3 grid((N + 3u) / 4u);
        hipLaunchKernelGGL(k_q4_aff_g64_decode<16>, grid, 128, 0, stream, X_f32, W_codes, W_sb_f16x2, Out, M, N, K);
    } else {
        dim3 grid((N + 63u) / 64u, (M + 63u) / 64u);
        hipLaunchKernelGGL(k_q4_aff_g64_prefill_wmma, grid, 128, 0, stream, X_f32, W_codes, W_sb_f16x2, Out, M, N, K);
    }
    return hipGetLastError();
}

/* =========================================================================
 * KERNEL 2: sioq_gfx115x_q6_aff_g64
 * Wave32 Q6 Affine g64 (6.50 bpw: 3B/4w + per-64 fp16 (scale, bias))
 * ========================================================================= */

template <int MAX_M>
__global__ void __launch_bounds__(128) k_q6_aff_g64_decode(
    const float    *__restrict__ X_f32,
    const uint8_t  *__restrict__ W_codes,
    const uint32_t *__restrict__ W_sb,
    float          *__restrict__ Out,
    uint32_t M, uint32_t N, uint32_t K) {
    const uint32_t wave_id = threadIdx.x >> 5u;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t n       = blockIdx.x * 4u + wave_id;
    if (n >= N) return;

    const uint32_t n_groups = K >> 6u;
    const size_t row_code_bytes = (size_t)(K >> 2u) * 3u;
    const uint8_t  *w_row = W_codes + (size_t)n * row_code_bytes;
    const uint32_t *s_row = W_sb + (size_t)n * n_groups;

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (uint32_t g0 = 0u; g0 < n_groups; g0 += 32u) {
        const uint32_t grp = g0 + lane;
        if (grp < n_groups) {
            const uint32_t sb = s_row[grp];
            const float sc = d_f16_bits_to_f32((uint16_t)(sb & 0xFFFFu));
            const float bi = d_f16_bits_to_f32((uint16_t)(sb >> 16u));
            const uint8_t *gp = w_row + (size_t)grp * 48u; /* 64 * 6 / 8 = 48 B */

            float q64[64];
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                uint32_t bits24 = (uint32_t)gp[3 * i + 0] |
                                  ((uint32_t)gp[3 * i + 1] << 8u) |
                                  ((uint32_t)gp[3 * i + 2] << 16u);
                q64[4 * i + 0] = (float)(bits24 & 0x3Fu);
                q64[4 * i + 1] = (float)((bits24 >> 6u) & 0x3Fu);
                q64[4 * i + 2] = (float)((bits24 >> 12u) & 0x3Fu);
                q64[4 * i + 3] = (float)((bits24 >> 18u) & 0x3Fu);
            }

            const uint32_t k_off = grp << 6u;
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if ((uint32_t)m < M) {
                    const float4 *xp = (const float4 *)(X_f32 + (size_t)m * K + k_off);
                    float sum_q = 0.0f;
                    float sum_x = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        float4 xv = xp[i];
                        sum_q = fmaf(xv.x, q64[4 * i + 0], sum_q);
                        sum_q = fmaf(xv.y, q64[4 * i + 1], sum_q);
                        sum_q = fmaf(xv.z, q64[4 * i + 2], sum_q);
                        sum_q = fmaf(xv.w, q64[4 * i + 3], sum_q);
                        sum_x += (xv.x + xv.y) + (xv.z + xv.w);
                    }
                    acc[m] += fmaf(sc, sum_q, bi * sum_x);
                }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if ((uint32_t)m < M) {
            float v = acc[m];
            v += __shfl_down(v, 16, 32);
            v += __shfl_down(v, 8, 32);
            v += __shfl_down(v, 4, 32);
            v += __shfl_down(v, 2, 32);
            v += __shfl_down(v, 1, 32);
            if (lane == 0u) Out[(size_t)m * N + n] = v;
        }
    }
}

__global__ void __launch_bounds__(128) k_q6_aff_g64_prefill_wmma(
    const float    *__restrict__ X_f32,
    const uint8_t  *__restrict__ W_codes,
    const uint32_t *__restrict__ W_sb,
    float          *__restrict__ Out,
    uint32_t M, uint32_t N, uint32_t K) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 64;

    const uint32_t bm = blockIdx.y * BM;
    const uint32_t bn = blockIdx.x * BN;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const uint32_t lane16  = lane & 15u;
    const uint32_t half_w  = lane >> 4u;
    const uint32_t wave_m  = (wave_id >> 1u) * 32u;
    const uint32_t wave_n  = (wave_id & 1u) * 32u;

    __shared__ __bf16 smA[BM][BK];
    __shared__ __bf16 smW[BN][BK];
    __shared__ float  smSumX[BM];
    __shared__ float  smSc[BN];
    __shared__ float  smBi[BN];

    f32x8 acc[2][2];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni)
            acc[mi][ni] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const uint32_t n_groups = K >> 6u;
    const size_t row_code_bytes = (size_t)(K >> 2u) * 3u;

    for (uint32_t g = 0u; g < n_groups; ++g) {
        const uint32_t k0 = g << 6u;

        {
            const uint32_t r = tid >> 1u;
            const uint32_t half_c = (tid & 1u) * 32u;
            float part_sum = 0.0f;
            if (bm + r < M) {
                const float4 *xp = (const float4 *)(X_f32 + (size_t)(bm + r) * K + k0 + half_c);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float4 xv = xp[i];
                    smA[r][half_c + 4 * i + 0] = d_f32_to_bf16(xv.x);
                    smA[r][half_c + 4 * i + 1] = d_f32_to_bf16(xv.y);
                    smA[r][half_c + 4 * i + 2] = d_f32_to_bf16(xv.z);
                    smA[r][half_c + 4 * i + 3] = d_f32_to_bf16(xv.w);
                    part_sum += (xv.x + xv.y) + (xv.z + xv.w);
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 32; ++i) smA[r][half_c + i] = d_f32_to_bf16(0.0f);
            }
            float other = __shfl_xor(part_sum, 1, 32);
            if ((tid & 1u) == 0u) smSumX[r] = part_sum + other;
        }

        if (tid < BN) {
            const uint32_t gr = bn + tid;
            if (gr < N) {
                uint32_t sb = W_sb[(size_t)gr * n_groups + g];
                smSc[tid] = d_f16_bits_to_f32((uint16_t)(sb & 0xFFFFu));
                smBi[tid] = d_f16_bits_to_f32((uint16_t)(sb >> 16u));
            } else {
                smSc[tid] = 0.0f;
                smBi[tid] = 0.0f;
            }
        }

        /* Unpack 6-bit integer q in [0..63] (100% exact in BF16!) into smW [64][64] */
        {
            const uint32_t r = tid >> 1u;
            const uint32_t half_q = (tid & 1u) * 8u; /* 8 chunks of 4 weights (24 bytes) */
            const uint32_t gr = bn + r;
            if (gr < N) {
                const uint8_t *gp = W_codes + (size_t)gr * row_code_bytes + (size_t)g * 48u + half_q * 3u;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    uint32_t bits24 = (uint32_t)gp[3 * i + 0] |
                                      ((uint32_t)gp[3 * i + 1] << 8u) |
                                      ((uint32_t)gp[3 * i + 2] << 16u);
                    const uint32_t c0 = half_q * 4u + (uint32_t)i * 4u;
                    smW[r][c0 + 0] = d_f32_to_bf16((float)(bits24 & 0x3Fu));
                    smW[r][c0 + 1] = d_f32_to_bf16((float)((bits24 >> 6u) & 0x3Fu));
                    smW[r][c0 + 2] = d_f32_to_bf16((float)((bits24 >> 12u) & 0x3Fu));
                    smW[r][c0 + 3] = d_f32_to_bf16((float)((bits24 >> 18u) & 0x3Fu));
                }
            } else {
                const uint32_t c0 = half_q * 4u;
                #pragma unroll
                for (int i = 0; i < 32; ++i) smW[r][c0 + i] = d_f32_to_bf16(0.0f);
            }
        }
        __syncthreads();

        f32x8 grp_q[2][2];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni)
                grp_q[mi][ni] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const uint32_t k_sub = ks * 16u;
            bf16x16 a_frag[2], b_frag[2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint32_t m_row = wave_m + mi * 16u + lane16;
                a_frag[mi] = *(const bf16x16 *)&smA[m_row][k_sub];
            }
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const uint32_t n_row = wave_n + ni * 16u + lane16;
                b_frag[ni] = *(const bf16x16 *)&smW[n_row][k_sub];
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni)
                    grp_q[mi][ni] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                        a_frag[mi], b_frag[ni], grp_q[mi][ni]);
        }

        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const uint32_t n_local = wave_n + ni * 16u + lane16;
            const float sc = smSc[n_local];
            const float bi = smBi[n_local];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t m_local = wave_m + mi * 16u + (uint32_t)(2 * i) + half_w;
                    acc[mi][ni][i] += fmaf(sc, grp_q[mi][ni][i], bi * smSumX[m_local]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const uint32_t col = bn + wave_n + ni * 16u + lane16;
        if (col >= N) continue;
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t row = bm + wave_m + mi * 16u + (uint32_t)(2 * i) + half_w;
                if (row < M) Out[(size_t)row * N + col] = acc[mi][ni][i];
            }
        }
    }
}

hipError_t sioq_gfx115x_q6_aff_g64(
    const float    *X_f32,
    const uint8_t  *W_codes,
    const uint32_t *W_sb_f16x2,
    float          *Out,
    uint32_t        M,
    uint32_t        N,
    uint32_t        K,
    hipStream_t     stream) {
    if (!X_f32 || !W_codes || !W_sb_f16x2 || !Out || M == 0u || N == 0u || (K & 63u) != 0u) {
        return hipErrorInvalidValue;
    }
    if (M == 1u) {
        dim3 grid((N + 3u) / 4u);
        hipLaunchKernelGGL(k_q6_aff_g64_decode<1>, grid, 128, 0, stream, X_f32, W_codes, W_sb_f16x2, Out, M, N, K);
    } else if (M <= 8u) {
        dim3 grid((N + 3u) / 4u);
        hipLaunchKernelGGL(k_q6_aff_g64_decode<8>, grid, 128, 0, stream, X_f32, W_codes, W_sb_f16x2, Out, M, N, K);
    } else if (M <= 16u) {
        dim3 grid((N + 3u) / 4u);
        hipLaunchKernelGGL(k_q6_aff_g64_decode<16>, grid, 128, 0, stream, X_f32, W_codes, W_sb_f16x2, Out, M, N, K);
    } else {
        dim3 grid((N + 63u) / 64u, (M + 63u) / 64u);
        hipLaunchKernelGGL(k_q6_aff_g64_prefill_wmma, grid, 128, 0, stream, X_f32, W_codes, W_sb_f16x2, Out, M, N, K);
    }
    return hipGetLastError();
}

__device__ __forceinline__ int32_t d_sdot4(uint32_t a4, uint32_t b4, int32_t acc) {
    /* RDNA 3 / 3.5 (gfx1151) native v_dot4_i32_iu8 (signed x signed) */
    return __builtin_amdgcn_sudot4(true, (int)a4, true, (int)b4, acc, false);
}

/* =========================================================================
 * KERNEL 3: sioq_gfx115x_nvfp4_swar
 * Wave32 Lossless NVFP4 (E2M1 + per-16 E4M3FN + tensor scale)
 * ========================================================================= */

template <int MAX_M>
__global__ void __launch_bounds__(128) k_nvfp4_swar_decode(
    const float   *__restrict__ X_f32,
    const uint8_t *__restrict__ W_codes,
    const uint8_t *__restrict__ W_scales_e4m3,
    float          tensor_scale,
    float         *__restrict__ Out,
    uint32_t M, uint32_t N, uint32_t K) {
    const uint32_t wave_id = threadIdx.x >> 5u;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t n       = blockIdx.x * 4u + wave_id;
    if (n >= N) return;

    const uint32_t n_blocks16 = K >> 4u;
    const uint8_t *w_row = W_codes + (size_t)n * (K >> 1u);
    const uint8_t *s_row = W_scales_e4m3 + (size_t)n * n_blocks16;

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (uint32_t b0 = 0u; b0 < n_blocks16; b0 += 32u) {
        const uint32_t blk = b0 + lane;
        if (blk < n_blocks16) {
            const float sc = d_e4m3fn_to_f32(s_row[blk]);
            const uint2 packed = *(const uint2 *)(w_row + (size_t)blk * 8u);
            float w16[16];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t by = (packed.x >> (i * 8)) & 0xFFu;
                w16[2 * i + 0] = d_e2m1_f32(by & 0xFu);
                w16[2 * i + 1] = d_e2m1_f32(by >> 4u);
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t by = (packed.y >> (i * 8)) & 0xFFu;
                w16[8 + 2 * i + 0] = d_e2m1_f32(by & 0xFu);
                w16[8 + 2 * i + 1] = d_e2m1_f32(by >> 4u);
            }

            const uint32_t k_off = blk << 4u;
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if ((uint32_t)m < M) {
                    const float4 *xp = (const float4 *)(X_f32 + (size_t)m * K + k_off);
                    float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                    float dot = 0.0f;
                    dot = fmaf(x0.x, w16[0], dot);
                    dot = fmaf(x0.y, w16[1], dot);
                    dot = fmaf(x0.z, w16[2], dot);
                    dot = fmaf(x0.w, w16[3], dot);
                    dot = fmaf(x1.x, w16[4], dot);
                    dot = fmaf(x1.y, w16[5], dot);
                    dot = fmaf(x1.z, w16[6], dot);
                    dot = fmaf(x1.w, w16[7], dot);
                    dot = fmaf(x2.x, w16[8], dot);
                    dot = fmaf(x2.y, w16[9], dot);
                    dot = fmaf(x2.z, w16[10], dot);
                    dot = fmaf(x2.w, w16[11], dot);
                    dot = fmaf(x3.x, w16[12], dot);
                    dot = fmaf(x3.y, w16[13], dot);
                    dot = fmaf(x3.z, w16[14], dot);
                    dot = fmaf(x3.w, w16[15], dot);
                    acc[m] = fmaf(dot, sc, acc[m]);
                }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if ((uint32_t)m < M) {
            float v = acc[m];
            v += __shfl_down(v, 16, 32);
            v += __shfl_down(v, 8, 32);
            v += __shfl_down(v, 4, 32);
            v += __shfl_down(v, 2, 32);
            v += __shfl_down(v, 1, 32);
            if (lane == 0u) Out[(size_t)m * N + n] = v * tensor_scale;
        }
    }
}

__global__ void __launch_bounds__(128) k_nvfp4_swar_prefill_wmma(
    const float   *__restrict__ X_f32,
    const uint8_t *__restrict__ W_codes,
    const uint8_t *__restrict__ W_scales_e4m3,
    float          tensor_scale,
    float         *__restrict__ Out,
    uint32_t M, uint32_t N, uint32_t K) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 64; /* 4 NVFP4 blocks of 16 */

    const uint32_t bm = blockIdx.y * BM;
    const uint32_t bn = blockIdx.x * BN;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const uint32_t lane16  = lane & 15u;
    const uint32_t half_w  = lane >> 4u;
    const uint32_t wave_m  = (wave_id >> 1u) * 32u;
    const uint32_t wave_n  = (wave_id & 1u) * 32u;

    __shared__ __bf16 smA[BM][BK];
    __shared__ __bf16 smW[BN][BK];
    __shared__ float  smS[BN][4];

    f32x8 acc[2][2];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni)
            acc[mi][ni] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const uint32_t n_blocks16 = K >> 4u;

    for (uint32_t k0 = 0u; k0 < K; k0 += BK) {
        const uint32_t b0 = k0 >> 4u;

        {
            const uint32_t r = tid >> 1u;
            const uint32_t half_c = (tid & 1u) * 32u;
            if (bm + r < M) {
                const float4 *xp = (const float4 *)(X_f32 + (size_t)(bm + r) * K + k0 + half_c);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float4 xv = xp[i];
                    smA[r][half_c + 4 * i + 0] = d_f32_to_bf16(xv.x);
                    smA[r][half_c + 4 * i + 1] = d_f32_to_bf16(xv.y);
                    smA[r][half_c + 4 * i + 2] = d_f32_to_bf16(xv.z);
                    smA[r][half_c + 4 * i + 3] = d_f32_to_bf16(xv.w);
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 32; ++i) smA[r][half_c + i] = d_f32_to_bf16(0.0f);
            }
        }

        if (tid < BN) {
            const uint32_t gr = bn + tid;
            if (gr < N) {
                uint32_t s4 = *(const uint32_t *)(W_scales_e4m3 + (size_t)gr * n_blocks16 + b0);
                smS[tid][0] = d_e4m3fn_to_f32((uint8_t)(s4 & 0xFFu));
                smS[tid][1] = d_e4m3fn_to_f32((uint8_t)((s4 >> 8u) & 0xFFu));
                smS[tid][2] = d_e4m3fn_to_f32((uint8_t)((s4 >> 16u) & 0xFFu));
                smS[tid][3] = d_e4m3fn_to_f32((uint8_t)((s4 >> 24u) & 0xFFu));
            } else {
                smS[tid][0] = smS[tid][1] = smS[tid][2] = smS[tid][3] = 0.0f;
            }
        }

        {
            const uint32_t r = tid >> 1u;
            const uint32_t half_b = (tid & 1u) * 16u;
            const uint32_t gr = bn + r;
            if (gr < N) {
                const uint8_t *gp = W_codes + (size_t)gr * (K >> 1u) + (k0 >> 1u) + half_b;
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    uint8_t by = gp[i];
                    smW[r][half_b * 2u + 2 * i + 0] = d_f32_to_bf16(d_e2m1_f32(by & 0xFu));
                    smW[r][half_b * 2u + 2 * i + 1] = d_f32_to_bf16(d_e2m1_f32(by >> 4u));
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 32; ++i) smW[r][half_b * 2u + i] = d_f32_to_bf16(0.0f);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const uint32_t k_sub = ks * 16u;
            bf16x16 a_frag[2], b_frag[2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint32_t m_row = wave_m + mi * 16u + lane16;
                a_frag[mi] = *(const bf16x16 *)&smA[m_row][k_sub];
            }
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const uint32_t n_row = wave_n + ni * 16u + lane16;
                b_frag[ni] = *(const bf16x16 *)&smW[n_row][k_sub];
            }
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const float sc = smS[wave_n + ni * 16u + lane16][ks];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    f32x8 z = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                    f32x8 d = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_frag[mi], b_frag[ni], z);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) acc[mi][ni][i] = fmaf(d[i], sc, acc[mi][ni][i]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const uint32_t col = bn + wave_n + ni * 16u + lane16;
        if (col >= N) continue;
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t row = bm + wave_m + mi * 16u + (uint32_t)(2 * i) + half_w;
                if (row < M) Out[(size_t)row * N + col] = acc[mi][ni][i] * tensor_scale;
            }
        }
    }
}

hipError_t sioq_gfx115x_nvfp4_swar(
    const float   *X_f32,
    const uint8_t *W_codes,
    const uint8_t *W_scales_e4m3,
    float          tensor_scale,
    float         *Out,
    uint32_t       M,
    uint32_t       N,
    uint32_t       K,
    hipStream_t    stream) {
    if (!X_f32 || !W_codes || !W_scales_e4m3 || !Out || M == 0u || N == 0u || (K & 63u) != 0u) {
        return hipErrorInvalidValue;
    }
    if (M == 1u) {
        dim3 grid((N + 3u) / 4u);
        hipLaunchKernelGGL(k_nvfp4_swar_decode<1>, grid, 128, 0, stream,
                           X_f32, W_codes, W_scales_e4m3, tensor_scale, Out, M, N, K);
    } else if (M <= 8u) {
        dim3 grid((N + 3u) / 4u);
        hipLaunchKernelGGL(k_nvfp4_swar_decode<8>, grid, 128, 0, stream,
                           X_f32, W_codes, W_scales_e4m3, tensor_scale, Out, M, N, K);
    } else if (M <= 16u) {
        dim3 grid((N + 3u) / 4u);
        hipLaunchKernelGGL(k_nvfp4_swar_decode<16>, grid, 128, 0, stream,
                           X_f32, W_codes, W_scales_e4m3, tensor_scale, Out, M, N, K);
    } else {
        dim3 grid((N + 63u) / 64u, (M + 63u) / 64u);
        hipLaunchKernelGGL(k_nvfp4_swar_prefill_wmma, grid, 128, 0, stream,
                           X_f32, W_codes, W_scales_e4m3, tensor_scale, Out, M, N, K);
    }
    return hipGetLastError();
}

/* =========================================================================
 * KERNEL 5: Fused GPU FWHT-128 + INT8 Quantization (Wave32)
 * ========================================================================= */

__global__ void k_gfx_fwht128_quant_i8(
    const float *__restrict__ X_in,
    const float *__restrict__ signs_in,
    int8_t      *__restrict__ A_i8,
    float       *__restrict__ act_row_scales,
    int32_t     *__restrict__ act_row_sums,
    uint32_t M, uint32_t K) {
    const uint32_t row = blockIdx.x;
    if (row >= M) return;

    extern __shared__ float smRow[];
    const uint32_t tid = threadIdx.x; /* 0..127 (4 Wave32s) */
    const uint32_t n_blocks = K >> 7u;
    const float inv_sqrt128 = 0.08838834764831844f;

    float local_max = 0.0f;
    for (uint32_t b = 0u; b < n_blocks; ++b) {
        const uint32_t k_base = b << 7u;
        float v = X_in[(size_t)row * K + k_base + tid] * (signs_in ? signs_in[k_base + tid] : 1.0f);
        #pragma unroll
        for (int mask = 1; mask < 32; mask <<= 1) {
            float o = __shfl_xor(v, mask, 32);
            v = (tid & mask) ? (o - v) : (v + o);
        }
        smRow[k_base + tid] = v;
        __syncthreads();
        {
            float o = smRow[k_base + (tid ^ 32u)];
            v = (tid & 32u) ? (o - v) : (v + o);
        }
        __syncthreads();
        smRow[k_base + tid] = v;
        __syncthreads();
        {
            float o = smRow[k_base + (tid ^ 64u)];
            v = ((tid & 64u) ? (o - v) : (v + o)) * inv_sqrt128;
        }
        __syncthreads();
        smRow[k_base + tid] = v;
        local_max = fmaxf(local_max, fabsf(v));
    }

    __shared__ float smMax[4];
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_down(local_max, off, 32));
    }
    if ((tid & 31u) == 0u) smMax[tid >> 5u] = local_max;
    __syncthreads();
    if (tid == 0u) {
        float rmax = fmaxf(fmaxf(smMax[0], smMax[1]), fmaxf(smMax[2], smMax[3]));
        smMax[0] = (rmax > 1e-12f) ? (rmax / 127.0f) : 1.0f;
        act_row_scales[row] = smMax[0];
    }
    __syncthreads();
    const float inv_sc = 1.0f / smMax[0];

    int32_t local_sum = 0;
    for (uint32_t k = tid; k < K; k += 128u) {
        int32_t q = (int32_t)rintf(smRow[k] * inv_sc);
        q = max(-127, min(127, q));
        A_i8[(size_t)row * K + k] = (int8_t)q;
        local_sum += q;
    }

    __shared__ int32_t smSum[4];
    for (int off = 16; off > 0; off >>= 1) {
        local_sum += __shfl_down(local_sum, off, 32);
    }
    if ((tid & 31u) == 0u) smSum[tid >> 5u] = local_sum;
    __syncthreads();
    if (tid == 0u) {
        act_row_sums[row] = smSum[0] + smSum[1] + smSum[2] + smSum[3];
    }
}

hipError_t sioq_gfx115x_fwht128_quant_i8(
    const float *X_in,
    const float *signs_in,
    int8_t      *A_i8,
    float       *act_row_scales,
    int32_t     *act_row_sums,
    uint32_t     M,
    uint32_t     K,
    hipStream_t  stream) {
    if (!X_in || !A_i8 || !act_row_scales || !act_row_sums || M == 0u || (K & 127u) != 0u) {
        return hipErrorInvalidValue;
    }
    hipLaunchKernelGGL(k_gfx_fwht128_quant_i8, M, 128, (size_t)K * sizeof(float), stream,
                       X_in, signs_in, A_i8, act_row_scales, act_row_sums, M, K);
    return hipGetLastError();
}

/* =========================================================================
 * SiOQ v0.9.0 Standardized Zero-Drain RDNA 3.5 iu8 WMMA & POP25 Kernels
 * ========================================================================= */

__device__ __forceinline__ int8_t d_sioq_pop25_eval_i8(uint16_t state16) {
    const uint32_t m = ((uint32_t)state16 * 0xCBAC1FEDu + 0x9E3779B9u) >> 8u;
    return (int8_t)((int)__popc(m) - 12);
}

/* v0.9.6: Exact 16x16=256B constant table for HSQ4-Gauss-G16 (0 multiplies, 0 branches, 0-ULP!) */
static __device__ constexpr int8_t d_hsq4_g16_tab[256] = {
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

/* v0.9.6: Wave32 5-shuffle FWHT-128 (4 floats/lane x 32 lanes = 128 elements, 0 LDS barriers!) */
__device__ __forceinline__ void d_fwht128_wave32_4x(float &v0, float &v1, float &v2, float &v3, uint32_t lane) {
    { float a = v0, b = v1; v0 = a + b; v1 = a - b; }
    { float a = v2, b = v3; v2 = a + b; v3 = a - b; }
    { float a = v0, b = v2; v0 = a + b; v2 = a - b; }
    { float a = v1, b = v3; v1 = a + b; v3 = a - b; }
    #pragma unroll
    for (uint32_t m = 1u; m <= 16u; m <<= 1u) {
        const bool hi = (lane & m) != 0u;
        float p0 = __shfl_xor(v0, m, 32);
        float p1 = __shfl_xor(v1, m, 32);
        float p2 = __shfl_xor(v2, m, 32);
        float p3 = __shfl_xor(v3, m, 32);
        v0 = hi ? (p0 - v0) : (v0 + p0);
        v1 = hi ? (p1 - v1) : (v1 + p1);
        v2 = hi ? (p2 - v2) : (v2 + p2);
        v3 = hi ? (p3 - v3) : (v3 + p3);
    }
}

__global__ void __launch_bounds__(256) k_sioq_act_rot_hwide_i8_tok(
    const float *__restrict__ X,
    const float *__restrict__ rot_signs,
    int8_t      *__restrict__ act_i8,
    float       *__restrict__ act_scale,
    uint32_t M, uint32_t K, uint32_t rot_width) {
    const uint32_t row = blockIdx.x;
    if (row >= M) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const float inv_sqrt = rsqrtf((float)rot_width);

    __shared__ float smBuf[4096];
    __shared__ float smMax[8];

    const float *xp = X + (size_t)row * K;
    int8_t *dst = act_i8 + (size_t)row * K;

    auto run_fwht_chunk = [&](uint32_t base, float &lmax) {
        if (rot_width >= 128u) {
            const uint32_t n_sub128 = rot_width >> 7u;
            for (uint32_t s128 = wave_id; s128 < n_sub128; s128 += 8u) {
                const uint32_t off = (s128 << 7u) + (lane << 2u);
                float4 xv = *(const float4 *)(xp + base + off);
                float4 sv = *(const float4 *)(rot_signs + base + off);
                float v0 = xv.x * sv.x, v1 = xv.y * sv.y, v2 = xv.z * sv.z, v3 = xv.w * sv.w;
                d_fwht128_wave32_4x(v0, v1, v2, v3, lane);
                if (rot_width == 128u) {
                    v0 *= inv_sqrt; v1 *= inv_sqrt; v2 *= inv_sqrt; v3 *= inv_sqrt;
                    lmax = fmaxf(lmax, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
                }
                *(float4 *)(smBuf + off) = make_float4(v0, v1, v2, v3);
            }
            __syncthreads();
            if (rot_width > 128u) {
                for (uint32_t h = 128u; h < rot_width; h <<= 1u) {
                    const uint32_t half_n = rot_width >> 1u;
                    for (uint32_t idx = tid; idx < half_n; idx += 256u) {
                        const uint32_t blk = idx / h;
                        const uint32_t j = idx - blk * h;
                        const uint32_t i0 = blk * (h << 1u) + j;
                        const float u = smBuf[i0];
                        const float v = smBuf[i0 + h];
                        smBuf[i0] = u + v;
                        smBuf[i0 + h] = u - v;
                    }
                    __syncthreads();
                }
                for (uint32_t i = tid; i < rot_width; i += 256u) {
                    const float val = smBuf[i] * inv_sqrt;
                    smBuf[i] = val;
                    lmax = fmaxf(lmax, fabsf(val));
                }
                __syncthreads();
            }
        } else {
            for (uint32_t i = tid; i < rot_width; i += 256u) smBuf[i] = xp[base + i] * rot_signs[base + i];
            __syncthreads();
            for (uint32_t h = 1u; h < rot_width; h <<= 1u) {
                const uint32_t half_n = rot_width >> 1u;
                for (uint32_t idx = tid; idx < half_n; idx += 256u) {
                    const uint32_t blk = idx / h;
                    const uint32_t j = idx - blk * h;
                    const uint32_t i0 = blk * (h << 1u) + j;
                    const float u = smBuf[i0];
                    const float v = smBuf[i0 + h];
                    smBuf[i0] = u + v;
                    smBuf[i0 + h] = u - v;
                }
                __syncthreads();
            }
            for (uint32_t i = tid; i < rot_width; i += 256u) {
                const float val = smBuf[i] * inv_sqrt;
                smBuf[i] = val;
                lmax = fmaxf(lmax, fabsf(val));
            }
            __syncthreads();
        }
    };

    float local_max = 0.0f;
    for (uint32_t base = 0u; base < K; base += rot_width) {
        run_fwht_chunk(base, local_max);
        if (K == rot_width) break;
    }

    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_down(local_max, off, 32));
    }
    if (lane == 0u) smMax[wave_id] = local_max;
    __syncthreads();
    if (tid == 0u) {
        float amax = 0.0f;
        for (int w = 0; w < 8; ++w) amax = fmaxf(amax, smMax[w]);
        smMax[0] = amax;
        act_scale[row] = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
    }
    __syncthreads();
    const float amax = smMax[0];
    const float inv_sc = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;

    if (K == rot_width) {
        for (uint32_t i = tid; i < K; i += 256u) {
            int q = (int)rintf(smBuf[i] * inv_sc);
            q = max(-127, min(127, q));
            dst[i] = (int8_t)q;
        }
    } else {
        float dummy = 0.0f;
        for (uint32_t base = 0u; base < K; base += rot_width) {
            run_fwht_chunk(base, dummy);
            for (uint32_t i = tid; i < rot_width; i += 256u) {
                int q = (int)rintf(smBuf[i] * inv_sc);
                q = max(-127, min(127, q));
                dst[base + i] = (int8_t)q;
            }
            __syncthreads();
        }
    }
}

hipError_t sioq_gfx115x_act_rot_hwide_i8_tok(
    const float *X_in,
    const float *rot_signs,
    int8_t      *act_i8,
    float       *act_scale,
    uint32_t     M,
    uint32_t     K,
    uint32_t     rot_width,
    hipStream_t  stream) {
    if (!X_in || !rot_signs || !act_i8 || !act_scale || M == 0u || K == 0u ||
        rot_width == 0u || rot_width > 4096u || (K % rot_width) != 0u) {
        return hipErrorInvalidValue;
    }
    hipLaunchKernelGGL(k_sioq_act_rot_hwide_i8_tok, M, 256, 0, stream,
                       X_in, rot_signs, act_i8, act_scale, M, K, rot_width);
    return hipGetLastError();
}

/* Zero-Drain HI8_ROW RDNA 3.5 iu8 WMMA Prefill (v0.9.6: 2-stage double-buffered LDS, 1 barrier/K, 0 VGPR spills!) */
__global__ void __launch_bounds__(256, 1) k_sioq_hi8_prefill_row(
    const int8_t   *__restrict__ act_i8,
    const float    *__restrict__ act_scale,
    const int8_t   *__restrict__ hi_codes,
    const uint16_t *__restrict__ hi_super_f16,
    float          *__restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    constexpr int BM = 128, BN = 128, BK = 64, LDS_STRIDE = 80, GM = 8;
    const uint32_t grid_n = (N + BN - 1u) / BN;
    const uint32_t grid_m = (M + BM - 1u) / BM;
    const uint32_t pid = blockIdx.x;
    const uint32_t num_pid_in_group = GM * grid_n;
    const uint32_t group_id = pid / num_pid_in_group;
    const uint32_t first_pid_m = group_id * GM;
    const uint32_t group_size_m = min((uint32_t)GM, grid_m - first_pid_m);
    const uint32_t pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m);
    const uint32_t pid_n = (pid % num_pid_in_group) / group_size_m;
    const uint32_t bm = pid_m * BM;
    const uint32_t bn = pid_n * BN;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const uint32_t lane16  = lane & 15u;
    const uint32_t half_w  = lane >> 4u;
    const uint32_t wave_m  = (wave_id >> 1u) * 32u;
    const uint32_t wave_n  = (wave_id & 1u) * 64u;

    __shared__ int8_t smA[2][BM][LDS_STRIDE];
    __shared__ int8_t smW[2][BN][LDS_STRIDE];

    i32x8 iacc[2][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            iacc[mi][ni] = {0, 0, 0, 0, 0, 0, 0, 0};

    const uint32_t r64 = tid >> 2u;
    const uint32_t c16 = (tid & 3u) * 16u;
    const uint32_t n_stages = K >> 6u;

    *(uint4 *)&smA[0][r64][c16]       = (bm + r64 < M) ? *(const uint4 *)(act_i8 + (size_t)(bm + r64) * K + c16) : make_uint4(0, 0, 0, 0);
    *(uint4 *)&smA[0][r64 + 64u][c16] = (bm + r64 + 64u < M) ? *(const uint4 *)(act_i8 + (size_t)(bm + r64 + 64u) * K + c16) : make_uint4(0, 0, 0, 0);
    *(uint4 *)&smW[0][r64][c16]       = (bn + r64 < N) ? *(const uint4 *)(hi_codes + (size_t)(bn + r64) * K + c16) : make_uint4(0, 0, 0, 0);
    *(uint4 *)&smW[0][r64 + 64u][c16] = (bn + r64 + 64u < N) ? *(const uint4 *)(hi_codes + (size_t)(bn + r64 + 64u) * K + c16) : make_uint4(0, 0, 0, 0);
    __syncthreads();

    for (uint32_t s = 0u; s < n_stages; ++s) {
        const uint32_t cur = s & 1u;
        const uint32_t nxt = cur ^ 1u;
        uint4 ga0 = make_uint4(0, 0, 0, 0), ga1 = make_uint4(0, 0, 0, 0);
        uint4 gw0 = make_uint4(0, 0, 0, 0), gw1 = make_uint4(0, 0, 0, 0);
        if (s + 1u < n_stages) {
            const uint32_t kn = ((s + 1u) << 6u) + c16;
            if (bm + r64 < M)       ga0 = *(const uint4 *)(act_i8 + (size_t)(bm + r64) * K + kn);
            if (bm + r64 + 64u < M) ga1 = *(const uint4 *)(act_i8 + (size_t)(bm + r64 + 64u) * K + kn);
            if (bn + r64 < N)       gw0 = *(const uint4 *)(hi_codes + (size_t)(bn + r64) * K + kn);
            if (bn + r64 + 64u < N) gw1 = *(const uint4 *)(hi_codes + (size_t)(bn + r64 + 64u) * K + kn);
        }

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const uint32_t k_sub = ks * 16u;
            i32x4 a_frag[2], b_frag[4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint4 v = *(const uint4 *)&smA[cur][wave_m + mi * 16u + lane16][k_sub];
                a_frag[mi] = {(int)v.x, (int)v.y, (int)v.z, (int)v.w};
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint4 v = *(const uint4 *)&smW[cur][wave_n + ni * 16u + lane16][k_sub];
                b_frag[ni] = {(int)v.x, (int)v.y, (int)v.z, (int)v.w};
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni)
                    iacc[mi][ni] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                        true, a_frag[mi], true, b_frag[ni], iacc[mi][ni], false);
        }
        if (s + 1u < n_stages) {
            *(uint4 *)&smA[nxt][r64][c16]       = ga0;
            *(uint4 *)&smA[nxt][r64 + 64u][c16] = ga1;
            *(uint4 *)&smW[nxt][r64][c16]       = gw0;
            *(uint4 *)&smW[nxt][r64 + 64u][c16] = gw1;
            __syncthreads();
        }
    }

    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const uint32_t col = bn + wave_n + ni * 16u + lane16;
        if (col >= N) continue;
        const float w_sc = d_f16_bits_to_f32(hi_super_f16[col]);
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t row = bm + wave_m + mi * 16u + (uint32_t)(2 * i) + half_w;
                if (row < M) {
                    out_C[(size_t)row * N + col] = ((float)iacc[mi][ni][i] * act_scale[row]) * w_sc;
                }
            }
        }
    }
}

hipError_t sioq_gfx115x_hi8_prefill_row(
    const int8_t   *act_i8,
    const float    *act_scale,
    const int8_t   *hi_codes,
    const uint16_t *hi_super_f16,
    float          *out_C,
    uint32_t        M,
    uint32_t        N,
    uint32_t        K,
    hipStream_t     stream) {
    if (!act_i8 || !act_scale || !hi_codes || !hi_super_f16 || !out_C || M == 0u || N == 0u || (K & 63u) != 0u) {
        return hipErrorInvalidValue;
    }
    const uint32_t blocks = ((N + 127u) / 128u) * ((M + 127u) / 128u);
    hipLaunchKernelGGL(k_sioq_hi8_prefill_row, dim3(blocks), 256, 0, stream,
                       act_i8, act_scale, hi_codes, hi_super_f16, out_C, M, N, K);
    return hipGetLastError();
}

static __device__ __forceinline__ uint32_t d_hi4_pack4(uint16_t two_bytes, int mg) {
    const uint32_t b0 = (uint32_t)((uint8_t)(((int)(two_bytes & 0x0Fu) - 8) * mg));
    const uint32_t b1 = (uint32_t)((uint8_t)(((int)((two_bytes >> 4u) & 0x0Fu) - 8) * mg));
    const uint32_t b2 = (uint32_t)((uint8_t)(((int)((two_bytes >> 8u) & 0x0Fu) - 8) * mg));
    const uint32_t b3 = (uint32_t)((uint8_t)(((int)((two_bytes >> 12u) & 0x0Fu) - 8) * mg));
    return b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
}

/* Zero-Drain HI4_ROW_U4 RDNA 3.5 iu8 WMMA Prefill (v0.9.6: 2-stage double-buffered LDS, 1 barrier/K, 0 VGPR spills!) */
__global__ void __launch_bounds__(256, 1) k_sioq_hi4_prefill_row(
    const int8_t  *__restrict__ act_i8,
    const float   *__restrict__ act_scale,
    const uint8_t *__restrict__ hi_codes,
    const uint8_t *__restrict__ hi4_scales,
    float         *__restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    constexpr int BM = 128, BN = 128, BK = 64, LDS_STRIDE = 80, GM = 8;
    const uint32_t grid_n = (N + BN - 1u) / BN;
    const uint32_t grid_m = (M + BM - 1u) / BM;
    const uint32_t pid = blockIdx.x;
    const uint32_t num_pid_in_group = GM * grid_n;
    const uint32_t group_id = pid / num_pid_in_group;
    const uint32_t first_pid_m = group_id * GM;
    const uint32_t group_size_m = min((uint32_t)GM, grid_m - first_pid_m);
    const uint32_t pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m);
    const uint32_t pid_n = (pid % num_pid_in_group) / group_size_m;
    const uint32_t bm = pid_m * BM;
    const uint32_t bn = pid_n * BN;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const uint32_t lane16  = lane & 15u;
    const uint32_t half_w  = lane >> 4u;
    const uint32_t wave_m  = (wave_id >> 1u) * 32u;
    const uint32_t wave_n  = (wave_id & 1u) * 64u;

    __shared__ int8_t smA[2][BM][LDS_STRIDE];
    __shared__ int8_t smW[2][BN][LDS_STRIDE];

    i32x8 iacc[2][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            iacc[mi][ni] = {0, 0, 0, 0, 0, 0, 0, 0};

    const uint16_t *hi_super_f16 = (const uint16_t *)hi4_scales;
    const uint8_t  *hi4_sub_u4   = hi4_scales + (size_t)N * 2u;
    const uint32_t r64 = tid >> 2u;
    const uint32_t c16 = (tid & 3u) * 16u;
    const uint32_t w_row = tid >> 1u;
    const uint32_t w_half = tid & 1u;
    const uint32_t n_stages = K >> 6u;

    auto store_w = [&](uint32_t st, uint4 gpk, uint8_t gsb) {
        if (bn + w_row < N) {
            const int mg0 = (int)(gsb & 0x0Fu) + 1;
            const int mg1 = (int)(gsb >> 4u) + 1;
            *(uint4 *)&smW[st][w_row][w_half * 32u]       = make_uint4(
                d_hi4_pack4((uint16_t)(gpk.x & 0xFFFFu), mg0),
                d_hi4_pack4((uint16_t)(gpk.x >> 16u),    mg0),
                d_hi4_pack4((uint16_t)(gpk.y & 0xFFFFu), mg0),
                d_hi4_pack4((uint16_t)(gpk.y >> 16u),    mg0));
            *(uint4 *)&smW[st][w_row][w_half * 32u + 16u] = make_uint4(
                d_hi4_pack4((uint16_t)(gpk.z & 0xFFFFu), mg1),
                d_hi4_pack4((uint16_t)(gpk.z >> 16u),    mg1),
                d_hi4_pack4((uint16_t)(gpk.w & 0xFFFFu), mg1),
                d_hi4_pack4((uint16_t)(gpk.w >> 16u),    mg1));
        } else {
            *(uint4 *)&smW[st][w_row][w_half * 32u]       = make_uint4(0, 0, 0, 0);
            *(uint4 *)&smW[st][w_row][w_half * 32u + 16u] = make_uint4(0, 0, 0, 0);
        }
    };

    *(uint4 *)&smA[0][r64][c16]       = (bm + r64 < M) ? *(const uint4 *)(act_i8 + (size_t)(bm + r64) * K + c16) : make_uint4(0, 0, 0, 0);
    *(uint4 *)&smA[0][r64 + 64u][c16] = (bm + r64 + 64u < M) ? *(const uint4 *)(act_i8 + (size_t)(bm + r64 + 64u) * K + c16) : make_uint4(0, 0, 0, 0);
    {
        uint4 gpk0 = (bn + w_row < N) ? *(const uint4 *)(hi_codes + (size_t)(bn + w_row) * (K >> 1u) + w_half * 16u) : make_uint4(0, 0, 0, 0);
        uint8_t gsb0 = (bn + w_row < N) ? hi4_sub_u4[(size_t)(bn + w_row) * (K >> 5u) + w_half] : 0u;
        store_w(0u, gpk0, gsb0);
    }
    __syncthreads();

    for (uint32_t s = 0u; s < n_stages; ++s) {
        const uint32_t cur = s & 1u;
        const uint32_t nxt = cur ^ 1u;
        uint4 ga0 = make_uint4(0, 0, 0, 0), ga1 = make_uint4(0, 0, 0, 0), gpk = make_uint4(0, 0, 0, 0);
        uint8_t gsb = 0u;
        if (s + 1u < n_stages) {
            const uint32_t kn = (s + 1u) << 6u;
            if (bm + r64 < M)       ga0 = *(const uint4 *)(act_i8 + (size_t)(bm + r64) * K + kn + c16);
            if (bm + r64 + 64u < M) ga1 = *(const uint4 *)(act_i8 + (size_t)(bm + r64 + 64u) * K + kn + c16);
            if (bn + w_row < N) {
                gpk = *(const uint4 *)(hi_codes + (size_t)(bn + w_row) * (K >> 1u) + (kn >> 1u) + w_half * 16u);
                gsb = hi4_sub_u4[(size_t)(bn + w_row) * (K >> 5u) + (kn >> 5u) + w_half];
            }
        }

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const uint32_t k_sub = ks * 16u;
            i32x4 a_frag[2], b_frag[4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint4 v = *(const uint4 *)&smA[cur][wave_m + mi * 16u + lane16][k_sub];
                a_frag[mi] = {(int)v.x, (int)v.y, (int)v.z, (int)v.w};
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint4 v = *(const uint4 *)&smW[cur][wave_n + ni * 16u + lane16][k_sub];
                b_frag[ni] = {(int)v.x, (int)v.y, (int)v.z, (int)v.w};
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni)
                    iacc[mi][ni] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                        true, a_frag[mi], true, b_frag[ni], iacc[mi][ni], false);
        }
        if (s + 1u < n_stages) {
            *(uint4 *)&smA[nxt][r64][c16]       = ga0;
            *(uint4 *)&smA[nxt][r64 + 64u][c16] = ga1;
            store_w(nxt, gpk, gsb);
            __syncthreads();
        }
    }

    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const uint32_t col = bn + wave_n + ni * 16u + lane16;
        if (col >= N) continue;
        const float w_sc = d_f16_bits_to_f32(hi_super_f16[col]);
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t row = bm + wave_m + mi * 16u + (uint32_t)(2 * i) + half_w;
                if (row < M) {
                    out_C[(size_t)row * N + col] = ((float)iacc[mi][ni][i] * act_scale[row]) * w_sc;
                }
            }
        }
    }
}

hipError_t sioq_gfx115x_hi4_prefill_row(
    const int8_t  *act_i8,
    const float   *act_scale,
    const uint8_t *hi_codes,
    const uint8_t *hi4_scales,
    float         *out_C,
    uint32_t       M,
    uint32_t       N,
    uint32_t       K,
    hipStream_t    stream) {
    if (!act_i8 || !act_scale || !hi_codes || !hi4_scales || !out_C || M == 0u || N == 0u || (K & 63u) != 0u) {
        return hipErrorInvalidValue;
    }
    const uint32_t blocks = ((N + 127u) / 128u) * ((M + 127u) / 128u);
    hipLaunchKernelGGL(k_sioq_hi4_prefill_row, dim3(blocks), 256, 0, stream,
                       act_i8, act_scale, hi_codes, hi4_scales, out_C, M, N, K);
    return hipGetLastError();
}

/* Direct-INT8 POP25 2.0b closed-ring128 RDNA 3.5 iu8 WMMA Prefill (v0.9.6: BM=128, BN=128, BK=64, 2-stage LDS, pair64!) */
__global__ void __launch_bounds__(256, 1) k_sioq_pop25_prefill(
    const int8_t   *__restrict__ act_i8,
    const float    *__restrict__ act_scale,
    const uint32_t *__restrict__ w_words,
    const uint16_t *__restrict__ hi_super_f16,
    float          *__restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    constexpr int BM = 128, BN = 128, BK = 64, LDS_STRIDE = 80, GM = 8;
    const uint32_t grid_n = (N + BN - 1u) / BN;
    const uint32_t grid_m = (M + BM - 1u) / BM;
    const uint32_t pid = blockIdx.x;
    const uint32_t num_pid_in_group = GM * grid_n;
    const uint32_t group_id = pid / num_pid_in_group;
    const uint32_t first_pid_m = group_id * GM;
    const uint32_t group_size_m = min((uint32_t)GM, grid_m - first_pid_m);
    const uint32_t pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m);
    const uint32_t pid_n = (pid % num_pid_in_group) / group_size_m;
    const uint32_t bm = pid_m * BM;
    const uint32_t bn = pid_n * BN;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const uint32_t lane16  = lane & 15u;
    const uint32_t half_w  = lane >> 4u;
    const uint32_t wave_m  = (wave_id >> 1u) * 32u;
    const uint32_t wave_n  = (wave_id & 1u) * 64u;
    const uint32_t nb = K >> 7u;
    const uint32_t n_stages = K >> 6u;

    __shared__ int8_t smA[2][BM][LDS_STRIDE];
    __shared__ int8_t smW[2][BN][LDS_STRIDE];

    i32x8 iacc[2][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            iacc[mi][ni] = {0, 0, 0, 0, 0, 0, 0, 0};

    const uint32_t r64 = tid >> 2u;
    const uint32_t c16 = (tid & 3u) * 16u;
    const uint32_t w_row = tid >> 1u;  /* 0..127 */
    const uint32_t w_q   = tid & 1u;   /* 0 or 1 -> 32 weights = 2 words per half-ring! */

    auto unpack_w = [&](uint32_t st, uint32_t s) {
        const uint32_t b = s >> 1u;
        const uint32_t kh = s & 1u; /* 0: ts 0..63 (wi=0..3), 1: ts 64..127 (wi=4..7) */
        uint32_t *dst32 = (uint32_t *)&smW[st][w_row][w_q * 32u];
        if (bn + w_row < N) {
            const uint32_t *wd = w_words + ((size_t)(bn + w_row) * nb + b) * 8u;
            const uint32_t wi_base = kh * 4u + w_q * 2u;
            #pragma unroll
            for (uint32_t u = 0u; u < 2u; ++u) {
                const uint32_t wi = wi_base + u;
                const uint32_t cur_w = wd[7u - wi];
                const uint32_t nxt_w = wd[(8u - wi) & 7u];
                const uint64_t pair64 = ((uint64_t)nxt_w << 32u) | (uint64_t)cur_w;
                #pragma unroll
                for (uint32_t grp = 0u; grp < 4u; ++grp) {
                    const uint32_t bo0 = 30u - grp * 8u;
                    const uint32_t q0 = (uint8_t)d_sioq_pop25_eval_i8((uint16_t)((pair64 >> (bo0 - 0u)) & 0xFFFFu));
                    const uint32_t q1 = (uint8_t)d_sioq_pop25_eval_i8((uint16_t)((pair64 >> (bo0 - 2u)) & 0xFFFFu));
                    const uint32_t q2 = (uint8_t)d_sioq_pop25_eval_i8((uint16_t)((pair64 >> (bo0 - 4u)) & 0xFFFFu));
                    const uint32_t q3 = (uint8_t)d_sioq_pop25_eval_i8((uint16_t)((pair64 >> (bo0 - 6u)) & 0xFFFFu));
                    dst32[u * 4u + grp] = q0 | (q1 << 8u) | (q2 << 16u) | (q3 << 24u);
                }
            }
        } else {
            uint4 *dw4 = (uint4 *)dst32;
            dw4[0] = dw4[1] = make_uint4(0, 0, 0, 0);
        }
    };

    *(uint4 *)&smA[0][r64][c16]       = (bm + r64 < M) ? *(const uint4 *)(act_i8 + (size_t)(bm + r64) * K + c16) : make_uint4(0, 0, 0, 0);
    *(uint4 *)&smA[0][r64 + 64u][c16] = (bm + r64 + 64u < M) ? *(const uint4 *)(act_i8 + (size_t)(bm + r64 + 64u) * K + c16) : make_uint4(0, 0, 0, 0);
    unpack_w(0u, 0u);
    __syncthreads();

    for (uint32_t s = 0u; s < n_stages; ++s) {
        const uint32_t cur = s & 1u;
        const uint32_t nxt = cur ^ 1u;
        uint4 ga0 = make_uint4(0, 0, 0, 0), ga1 = make_uint4(0, 0, 0, 0);
        if (s + 1u < n_stages) {
            const uint32_t kn = ((s + 1u) << 6u) + c16;
            if (bm + r64 < M)       ga0 = *(const uint4 *)(act_i8 + (size_t)(bm + r64) * K + kn);
            if (bm + r64 + 64u < M) ga1 = *(const uint4 *)(act_i8 + (size_t)(bm + r64 + 64u) * K + kn);
        }

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const uint32_t k_sub = ks * 16u;
            i32x4 a_frag[2], b_frag[4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint4 v = *(const uint4 *)&smA[cur][wave_m + mi * 16u + lane16][k_sub];
                a_frag[mi] = {(int)v.x, (int)v.y, (int)v.z, (int)v.w};
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint4 v = *(const uint4 *)&smW[cur][wave_n + ni * 16u + lane16][k_sub];
                b_frag[ni] = {(int)v.x, (int)v.y, (int)v.z, (int)v.w};
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni)
                    iacc[mi][ni] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                        true, a_frag[mi], true, b_frag[ni], iacc[mi][ni], false);
        }
        if (s + 1u < n_stages) {
            *(uint4 *)&smA[nxt][r64][c16]       = ga0;
            *(uint4 *)&smA[nxt][r64 + 64u][c16] = ga1;
            unpack_w(nxt, s + 1u);
            __syncthreads();
        }
    }

    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const uint32_t col = bn + wave_n + ni * 16u + lane16;
        if (col >= N) continue;
        const float w_sc = d_f16_bits_to_f32(hi_super_f16[col]);
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t row = bm + wave_m + mi * 16u + (uint32_t)(2 * i) + half_w;
                if (row < M) {
                    out_C[(size_t)row * N + col] = ((float)iacc[mi][ni][i] * act_scale[row]) * w_sc;
                }
            }
        }
    }
}

__global__ void __launch_bounds__(128) k_sioq_pop25_decode(
    const int8_t   *__restrict__ act_i8,
    const float    *__restrict__ act_scale,
    const uint32_t *__restrict__ w_words,
    const uint16_t *__restrict__ hi_super_f16,
    float          *__restrict__ out_y,
    uint32_t N, uint32_t K) {
    const uint32_t wave_id = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n = blockIdx.x * 4u + wave_id;
    if (n >= N) return;
    const uint32_t nb = K >> 7u;
    int32_t acc = 0;
    for (uint32_t b = 0u; b < nb; ++b) {
        const uint32_t *wd = w_words + ((size_t)n * nb + b) * 8u;
        const int8_t *ab = act_i8 + (size_t)b * 128u;
        uint32_t w4 = 0u;
        #pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint32_t ts = lane * 4u + s;
            const uint32_t bp = 256u - ((ts + 1u) * 2u);
            const uint32_t wi = bp >> 5u;
            const uint32_t bo = bp & 31u;
            uint32_t val = wd[wi] >> bo;
            if (bo + 16u > 32u) val |= wd[(wi + 1u) & 7u] << (32u - bo);
            const uint8_t q = (uint8_t)d_sioq_pop25_eval_i8((uint16_t)(val & 0xFFFFu));
            w4 |= ((uint32_t)q << (s * 8u));
        }
        const uint32_t a4 = *(const uint32_t *)(ab + lane * 4u);
        acc = d_sdot4(a4, w4, acc);
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down(acc, off, 32);
    }
    if (lane == 0u) {
        out_y[n] = ((float)acc * act_scale[0]) * d_f16_bits_to_f32(hi_super_f16[n]);
    }
}

hipError_t sioq_gfx115x_pop25_prefill(
    const int8_t   *act_i8,
    const float    *act_scale,
    const uint32_t *w_words,
    const uint16_t *hi_super_f16,
    float          *out_C,
    uint32_t        M,
    uint32_t        N,
    uint32_t        K,
    hipStream_t     stream) {
    if (!act_i8 || !act_scale || !w_words || !hi_super_f16 || !out_C || M == 0u || N == 0u || (K & 127u) != 0u) {
        return hipErrorInvalidValue;
    }
    const uint32_t blocks = ((N + 127u) / 128u) * ((M + 127u) / 128u);
    hipLaunchKernelGGL(k_sioq_pop25_prefill, dim3(blocks), 256, 0, stream,
                       act_i8, act_scale, w_words, hi_super_f16, out_C, M, N, K);
    return hipGetLastError();
}

hipError_t sioq_gfx115x_pop25_decode(
    const int8_t   *act_i8,
    const float    *act_scale,
    const uint32_t *w_words,
    const uint16_t *hi_super_f16,
    float          *out_y,
    uint32_t        N,
    uint32_t        K,
    hipStream_t     stream) {
    if (!act_i8 || !act_scale || !w_words || !hi_super_f16 || !out_y || N == 0u || (K & 127u) != 0u) {
        return hipErrorInvalidValue;
    }
    dim3 grid((N + 3u) / 4u);
    hipLaunchKernelGGL(k_sioq_pop25_decode, grid, 128, 0, stream,
                       act_i8, act_scale, w_words, hi_super_f16, out_y, N, K);
    return hipGetLastError();
}

/* =========================================================================
 * SiOQ v0.9.4 Native RDNA 3.5 HSQ4-Unif-G8 (iu8 WMMA) & W4A4 (iu4 WMMA)
 * ========================================================================= */

typedef int i32x2 __attribute__((ext_vector_type(2)));

/* Zero-Drain HSQ4-Unif-G8 (SIOQ_SCALE_HSQ4_ROW_U2_G8 = 14) iu8 WMMA Prefill (0-ULP):
 *   w_i8 = (2*q - 15) * (2*(4 - cg2)) in [-120..+120], scales = [f16 super[N] | packed 2b cg2] */
static __device__ __forceinline__ uint32_t d_hsq4_pack4(uint16_t two_bytes, int mult) {
    const uint32_t b0 = (uint32_t)((uint8_t)((2 * (int)(two_bytes & 0x0Fu) - 15) * mult));
    const uint32_t b1 = (uint32_t)((uint8_t)((2 * (int)((two_bytes >> 4u) & 0x0Fu) - 15) * mult));
    const uint32_t b2 = (uint32_t)((uint8_t)((2 * (int)((two_bytes >> 8u) & 0x0Fu) - 15) * mult));
    const uint32_t b3 = (uint32_t)((uint8_t)((2 * (int)((two_bytes >> 12u) & 0x0Fu) - 15) * mult));
    return b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
}

/* Zero-LUT HSQ4-Unif-G8 Prefill GEMM using RDNA 3.5 iu8 WMMA (v0.9.6: 2-stage LDS, 1 barrier/K, 0 VGPR spills!) */
__global__ void __launch_bounds__(256, 1) k_sioq_hsq4_unif_g8_prefill(
    const int8_t  *__restrict__ act_i8,
    const float   *__restrict__ act_scale,
    const uint8_t *__restrict__ w_codes,
    const uint8_t *__restrict__ hsq4_scales,
    float         *__restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    constexpr int BM = 128, BN = 128, BK = 64, LDS_STRIDE = 80, GM = 8;
    const uint32_t grid_n = (N + BN - 1u) / BN;
    const uint32_t grid_m = (M + BM - 1u) / BM;
    const uint32_t pid = blockIdx.x;
    const uint32_t num_pid_in_group = GM * grid_n;
    const uint32_t group_id = pid / num_pid_in_group;
    const uint32_t first_pid_m = group_id * GM;
    const uint32_t group_size_m = min((uint32_t)GM, grid_m - first_pid_m);
    const uint32_t pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m);
    const uint32_t pid_n = (pid % num_pid_in_group) / group_size_m;
    const uint32_t bm = pid_m * BM;
    const uint32_t bn = pid_n * BN;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const uint32_t lane16  = lane & 15u;
    const uint32_t half_w  = lane >> 4u;
    const uint32_t wave_m  = (wave_id >> 1u) * 32u;
    const uint32_t wave_n  = (wave_id & 1u) * 64u;

    __shared__ int8_t smA[2][BM][LDS_STRIDE];
    __shared__ int8_t smW[2][BN][LDS_STRIDE];

    i32x8 iacc[2][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            iacc[mi][ni] = {0, 0, 0, 0, 0, 0, 0, 0};

    const uint16_t *super_f16 = (const uint16_t *)hsq4_scales;
    const uint8_t  *sub_u2    = hsq4_scales + (size_t)N * 2u;
    const uint32_t r64 = tid >> 2u;
    const uint32_t c16 = (tid & 3u) * 16u;
    const uint32_t w_row = tid >> 1u;
    const uint32_t w_half = tid & 1u;
    const uint32_t n_stages = K >> 6u;

    auto store_w = [&](uint32_t st, uint4 gpk, uint8_t gcg) {
        if (bn + w_row < N) {
            const int m0 = 2 * (4 - (int)(gcg & 3u));
            const int m1 = 2 * (4 - (int)((gcg >> 2u) & 3u));
            const int m2 = 2 * (4 - (int)((gcg >> 4u) & 3u));
            const int m3 = 2 * (4 - (int)((gcg >> 6u) & 3u));
            *(uint4 *)&smW[st][w_row][w_half * 32u]       = make_uint4(
                d_hsq4_pack4((uint16_t)(gpk.x & 0xFFFFu), m0),
                d_hsq4_pack4((uint16_t)(gpk.x >> 16u),    m0),
                d_hsq4_pack4((uint16_t)(gpk.y & 0xFFFFu), m1),
                d_hsq4_pack4((uint16_t)(gpk.y >> 16u),    m1));
            *(uint4 *)&smW[st][w_row][w_half * 32u + 16u] = make_uint4(
                d_hsq4_pack4((uint16_t)(gpk.z & 0xFFFFu), m2),
                d_hsq4_pack4((uint16_t)(gpk.z >> 16u),    m2),
                d_hsq4_pack4((uint16_t)(gpk.w & 0xFFFFu), m3),
                d_hsq4_pack4((uint16_t)(gpk.w >> 16u),    m3));
        } else {
            *(uint4 *)&smW[st][w_row][w_half * 32u]       = make_uint4(0, 0, 0, 0);
            *(uint4 *)&smW[st][w_row][w_half * 32u + 16u] = make_uint4(0, 0, 0, 0);
        }
    };

    *(uint4 *)&smA[0][r64][c16]       = (bm + r64 < M) ? *(const uint4 *)(act_i8 + (size_t)(bm + r64) * K + c16) : make_uint4(0, 0, 0, 0);
    *(uint4 *)&smA[0][r64 + 64u][c16] = (bm + r64 + 64u < M) ? *(const uint4 *)(act_i8 + (size_t)(bm + r64 + 64u) * K + c16) : make_uint4(0, 0, 0, 0);
    {
        uint4 gpk0 = (bn + w_row < N) ? *(const uint4 *)(w_codes + (size_t)(bn + w_row) * (K >> 1u) + w_half * 16u) : make_uint4(0, 0, 0, 0);
        uint8_t gcg0 = (bn + w_row < N) ? sub_u2[(size_t)(bn + w_row) * (K >> 5u) + w_half] : 0u;
        store_w(0u, gpk0, gcg0);
    }
    __syncthreads();

    for (uint32_t s = 0u; s < n_stages; ++s) {
        const uint32_t cur = s & 1u;
        const uint32_t nxt = cur ^ 1u;
        uint4 ga0 = make_uint4(0, 0, 0, 0), ga1 = make_uint4(0, 0, 0, 0), gpk = make_uint4(0, 0, 0, 0);
        uint8_t gcg = 0u;
        if (s + 1u < n_stages) {
            const uint32_t kn = (s + 1u) << 6u;
            if (bm + r64 < M)       ga0 = *(const uint4 *)(act_i8 + (size_t)(bm + r64) * K + kn + c16);
            if (bm + r64 + 64u < M) ga1 = *(const uint4 *)(act_i8 + (size_t)(bm + r64 + 64u) * K + kn + c16);
            if (bn + w_row < N) {
                gpk = *(const uint4 *)(w_codes + (size_t)(bn + w_row) * (K >> 1u) + (kn >> 1u) + w_half * 16u);
                gcg = sub_u2[(size_t)(bn + w_row) * (K >> 5u) + (kn >> 5u) + w_half];
            }
        }

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const uint32_t k_sub = ks * 16u;
            i32x4 a_frag[2], b_frag[4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint4 v = *(const uint4 *)&smA[cur][wave_m + mi * 16u + lane16][k_sub];
                a_frag[mi] = {(int)v.x, (int)v.y, (int)v.z, (int)v.w};
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint4 v = *(const uint4 *)&smW[cur][wave_n + ni * 16u + lane16][k_sub];
                b_frag[ni] = {(int)v.x, (int)v.y, (int)v.z, (int)v.w};
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni)
                    iacc[mi][ni] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                        true, a_frag[mi], true, b_frag[ni], iacc[mi][ni], false);
        }
        if (s + 1u < n_stages) {
            *(uint4 *)&smA[nxt][r64][c16]       = ga0;
            *(uint4 *)&smA[nxt][r64 + 64u][c16] = ga1;
            store_w(nxt, gpk, gcg);
            __syncthreads();
        }
    }

    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const uint32_t col = bn + wave_n + ni * 16u + lane16;
        if (col >= N) continue;
        const float w_sc = d_f16_bits_to_f32(super_f16[col]);
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t row = bm + wave_m + mi * 16u + (uint32_t)(2 * i) + half_w;
                if (row < M) {
                    out_C[(size_t)row * N + col] = ((float)iacc[mi][ni][i] * act_scale[row]) * w_sc;
                }
            }
        }
    }
}

/* Native RDNA 3.5 W4A4 Zero-Drain iu4 WMMA Prefill GEMM (v_wmma_i32_16x16x16_iu4_w32, 0-ULP):
 *   BM=128, BN=128, BK=128 (64 packed bytes/row in LDS, +16 padded -> 20 KiB total LDS, 2 WG/CU),
 *   8 waves (256 threads), 2x4 wave tiles (64 iu4 WMMAs per K-tile), GROUP_M=4 swizzle, reg-prefetch! */
__global__ void __launch_bounds__(256, 2) k_sioq_w4a4_iu4_wmma_prefill(
    const uint8_t  *__restrict__ act_s4,
    const float    *__restrict__ act_scale,
    const uint8_t  *__restrict__ w_s4,
    const uint16_t *__restrict__ w_scale_f16,
    float          *__restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    constexpr int BM = 128, BN = 128, BK = 128, BK_BYTES = 64, LDS_STRIDE = 80, GM = 4;
    const uint32_t grid_n = (N + BN - 1u) / BN;
    const uint32_t grid_m = (M + BM - 1u) / BM;
    const uint32_t pid = blockIdx.x;
    const uint32_t num_pid_in_group = GM * grid_n;
    const uint32_t group_id = pid / num_pid_in_group;
    const uint32_t first_pid_m = group_id * GM;
    const uint32_t group_size_m = min((uint32_t)GM, grid_m - first_pid_m);
    const uint32_t pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m);
    const uint32_t pid_n = (pid % num_pid_in_group) / group_size_m;
    const uint32_t bm = pid_m * BM;
    const uint32_t bn = pid_n * BN;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const uint32_t lane16  = lane & 15u;
    const uint32_t half_w  = lane >> 4u;
    const uint32_t wave_m  = (wave_id >> 1u) * 32u;
    const uint32_t wave_n  = (wave_id & 1u) * 64u;
    const uint32_t K_bytes = K >> 1u;

    __shared__ uint8_t smA[BM][LDS_STRIDE];
    __shared__ uint8_t smW[BN][LDS_STRIDE];

    i32x8 iacc[2][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            iacc[mi][ni] = {0, 0, 0, 0, 0, 0, 0, 0};

    const uint32_t r64 = tid >> 2u;          /* 0..63 */
    const uint32_t c16 = (tid & 3u) * 16u;   /* 0, 16, 32, 48 packed bytes (BK_BYTES=64) */

    uint4 ga0 = (bm + r64 < M) ? *(const uint4 *)(act_s4 + (size_t)(bm + r64) * K_bytes + c16) : make_uint4(0, 0, 0, 0);
    uint4 ga1 = (bm + r64 + 64u < M) ? *(const uint4 *)(act_s4 + (size_t)(bm + r64 + 64u) * K_bytes + c16) : make_uint4(0, 0, 0, 0);
    uint4 gw0 = (bn + r64 < N) ? *(const uint4 *)(w_s4 + (size_t)(bn + r64) * K_bytes + c16) : make_uint4(0, 0, 0, 0);
    uint4 gw1 = (bn + r64 + 64u < N) ? *(const uint4 *)(w_s4 + (size_t)(bn + r64 + 64u) * K_bytes + c16) : make_uint4(0, 0, 0, 0);

    for (uint32_t kb = 0u; kb < K; kb += BK) {
        *(uint4 *)&smA[r64][c16]       = ga0;
        *(uint4 *)&smA[r64 + 64u][c16] = ga1;
        *(uint4 *)&smW[r64][c16]       = gw0;
        *(uint4 *)&smW[r64 + 64u][c16] = gw1;
        __syncthreads();

        if (kb + BK < K) {
            const uint32_t kn_b = ((kb + BK) >> 1u) + c16;
            ga0 = (bm + r64 < M) ? *(const uint4 *)(act_s4 + (size_t)(bm + r64) * K_bytes + kn_b) : make_uint4(0, 0, 0, 0);
            ga1 = (bm + r64 + 64u < M) ? *(const uint4 *)(act_s4 + (size_t)(bm + r64 + 64u) * K_bytes + kn_b) : make_uint4(0, 0, 0, 0);
            gw0 = (bn + r64 < N) ? *(const uint4 *)(w_s4 + (size_t)(bn + r64) * K_bytes + kn_b) : make_uint4(0, 0, 0, 0);
            gw1 = (bn + r64 + 64u < N) ? *(const uint4 *)(w_s4 + (size_t)(bn + r64 + 64u) * K_bytes + kn_b) : make_uint4(0, 0, 0, 0);
        }

        /* 128 int4 = 8 steps of K=16 (8 packed bytes = 2 uint32 = i32x2 per step) */
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const uint32_t k_sub_b = (uint32_t)ks * 8u;
            i32x2 a_frag[2], b_frag[4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint2 v = *(const uint2 *)&smA[wave_m + mi * 16u + lane16][k_sub_b];
                a_frag[mi] = {(int)v.x, (int)v.y};
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint2 v = *(const uint2 *)&smW[wave_n + ni * 16u + lane16][k_sub_b];
                b_frag[ni] = {(int)v.x, (int)v.y};
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni)
                    iacc[mi][ni] = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(
                        true, a_frag[mi], true, b_frag[ni], iacc[mi][ni], false);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const uint32_t col = bn + wave_n + ni * 16u + lane16;
        if (col >= N) continue;
        const float w_sc = d_f16_bits_to_f32(w_scale_f16[col]);
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t row = bm + wave_m + mi * 16u + (uint32_t)(2 * i) + half_w;
                if (row < M) {
                    out_C[(size_t)row * N + col] = ((float)iacc[mi][ni][i] * act_scale[row]) * w_sc;
                }
            }
        }
    }
}

hipError_t sioq_gfx115x_hsq4_unif_g8_prefill(
    const int8_t  *act_i8,
    const float   *act_scale,
    const uint8_t *w_codes,
    const uint8_t *hsq4_scales,
    float         *out_C,
    uint32_t       M,
    uint32_t       N,
    uint32_t       K,
    hipStream_t    stream) {
    if (!act_i8 || !act_scale || !w_codes || !hsq4_scales || !out_C || M == 0u || N == 0u || (K & 63u) != 0u) {
        return hipErrorInvalidValue;
    }
    const uint32_t blocks = ((N + 127u) / 128u) * ((M + 127u) / 128u);
    hipLaunchKernelGGL(k_sioq_hsq4_unif_g8_prefill, dim3(blocks), 256, 0, stream,
                       act_i8, act_scale, w_codes, hsq4_scales, out_C, M, N, K);
    return hipGetLastError();
}

hipError_t sioq_gfx115x_w4a4_iu4_prefill(
    const uint8_t  *act_s4,
    const float    *act_scale,
    const uint8_t  *w_s4,
    const uint16_t *w_scale_f16,
    float          *out_C,
    uint32_t        M,
    uint32_t        N,
    uint32_t        K,
    hipStream_t     stream) {
    if (!act_s4 || !act_scale || !w_s4 || !w_scale_f16 || !out_C || M == 0u || N == 0u || (K & 127u) != 0u) {
        return hipErrorInvalidValue;
    }
    const uint32_t blocks = ((N + 127u) / 128u) * ((M + 127u) / 128u);
    hipLaunchKernelGGL(k_sioq_w4a4_iu4_wmma_prefill, dim3(blocks), 256, 0, stream,
                       act_s4, act_scale, w_s4, w_scale_f16, out_C, M, N, K);
    return hipGetLastError();
}

/* =========================================================================
 * SiOQ v0.9.5: Block-128 A8 Activation Quantizer & Ascending-kb WMMA (0-ULP)
 * ========================================================================= */

/* =========================================================================
 * SiOQ v0.9.5 Block-128 A8 Activation Quantization & Prefill GEMM (0-ULP)
 *   - Exact IEEE-754 non-contracted ascending-kb accumulation (FP_CONTRACT OFF)
 *   - 20.5 KiB LDS (BK=64 x 2 halves per K=128 block + smAs[128] cache) -> 2 WG/CU!
 * ========================================================================= */

#pragma clang fp contract(off)

__global__ void __launch_bounds__(256) k_sioq_act_rot_hwide_i8_blk128(
    const float *__restrict__ X,
    const float *__restrict__ rot_signs,
    int8_t      *__restrict__ act_i8,
    float       *__restrict__ act_scale_b,
    uint32_t M, uint32_t K, uint32_t rot_width) {
    const uint32_t row = blockIdx.x;
    if (row >= M) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t nb = K >> 7u;
    const uint32_t sub_per_rw = rot_width >> 7u;
    const float inv_sqrt = rsqrtf((float)rot_width);

    __shared__ float smBuf[4096];
    __shared__ float smBMax[32];

    const float *xp = X + (size_t)row * K;
    int8_t *dst = act_i8 + (size_t)row * K;
    float *sc_dst = act_scale_b + (size_t)row * nb;

    for (uint32_t base = 0u; base < K; base += rot_width) {
        for (uint32_t i = tid; i < rot_width; i += 256u) {
            smBuf[i] = xp[base + i] * rot_signs[base + i];
        }
        __syncthreads();
        for (uint32_t h = 1u; h < rot_width; h <<= 1u) {
            const uint32_t half_n = rot_width >> 1u;
            for (uint32_t idx = tid; idx < half_n; idx += 256u) {
                const uint32_t blk = idx / h;
                const uint32_t j = idx - blk * h;
                const uint32_t i0 = blk * (h << 1u) + j;
                const float u = smBuf[i0];
                const float v = smBuf[i0 + h];
                smBuf[i0] = u + v;
                smBuf[i0 + h] = u - v;
            }
            __syncthreads();
        }
        for (uint32_t i = tid; i < rot_width; i += 256u) {
            smBuf[i] *= inv_sqrt;
        }
        __syncthreads();

        for (uint32_t sb = tid; sb < sub_per_rw; sb += 256u) {
            float mx = 0.0f;
            const uint32_t off = sb * 128u;
            #pragma unroll
            for (uint32_t j = 0u; j < 128u; ++j) mx = fmaxf(mx, fabsf(smBuf[off + j]));
            smBMax[sb] = mx;
            sc_dst[(base >> 7u) + sb] = (mx > 1e-12f) ? (mx / 127.0f) : 0.0f;
        }
        __syncthreads();

        for (uint32_t i = tid; i < rot_width; i += 256u) {
            const float amax = smBMax[i >> 7u];
            const float inv_sc = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
            int q = (amax > 1e-12f) ? (int)rintf(smBuf[i] * inv_sc) : 0;
            q = (q > 127) ? 127 : ((q < -127) ? -127 : q);
            dst[base + i] = (int8_t)q;
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 1) k_sioq_hi8_prefill_blk128(
    const int8_t   *__restrict__ act_i8,
    const float    *__restrict__ act_scale_b,
    const int8_t   *__restrict__ hi_codes,
    const uint16_t *__restrict__ w_scales_f16,
    bool                         w_per_blk128,
    float          *__restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    #pragma clang fp contract(off)
    constexpr int BM = 128, BN = 128, LDS_STRIDE = 80, GM = 8;
    const uint32_t grid_n = (N + BN - 1u) / BN;
    const uint32_t grid_m = (M + BM - 1u) / BM;
    const uint32_t pid = blockIdx.x;
    const uint32_t num_pid_in_group = GM * grid_n;
    const uint32_t group_id = pid / num_pid_in_group;
    const uint32_t first_pid_m = group_id * GM;
    const uint32_t group_size_m = min((uint32_t)GM, grid_m - first_pid_m);
    const uint32_t pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m);
    const uint32_t pid_n = (pid % num_pid_in_group) / group_size_m;
    const uint32_t bm = pid_m * BM;
    const uint32_t bn = pid_n * BN;
    const uint32_t nb = K >> 7u;
    const uint32_t n_stages = K >> 6u;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const uint32_t lane16  = lane & 15u;
    const uint32_t half_w  = lane >> 4u;
    const uint32_t wave_m  = (wave_id >> 1u) * 32u;
    const uint32_t wave_n  = (wave_id & 1u) * 64u;

    __shared__ int8_t smA[2][BM][LDS_STRIDE];
    __shared__ int8_t smW[2][BN][LDS_STRIDE];
    __shared__ float  smAs[BM];

    float facc[2][4][8];
    i32x8 iacc[2][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            iacc[mi][ni] = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int i = 0; i < 8; ++i) facc[mi][ni][i] = 0.0f;
        }

    const uint32_t r64 = tid >> 2u;
    const uint32_t c16 = (tid & 3u) * 16u;

    *(uint4 *)&smA[0][r64][c16]       = (bm + r64 < M) ? *(const uint4 *)(act_i8 + (size_t)(bm + r64) * K + c16) : make_uint4(0, 0, 0, 0);
    *(uint4 *)&smA[0][r64 + 64u][c16] = (bm + r64 + 64u < M) ? *(const uint4 *)(act_i8 + (size_t)(bm + r64 + 64u) * K + c16) : make_uint4(0, 0, 0, 0);
    *(uint4 *)&smW[0][r64][c16]       = (bn + r64 < N) ? *(const uint4 *)(hi_codes + (size_t)(bn + r64) * K + c16) : make_uint4(0, 0, 0, 0);
    *(uint4 *)&smW[0][r64 + 64u][c16] = (bn + r64 + 64u < N) ? *(const uint4 *)(hi_codes + (size_t)(bn + r64 + 64u) * K + c16) : make_uint4(0, 0, 0, 0);
    if (tid < BM) smAs[tid] = (bm + tid < M) ? act_scale_b[(size_t)(bm + tid) * nb] : 0.0f;
    __syncthreads();

    for (uint32_t s = 0u; s < n_stages; ++s) {
        const uint32_t cur = s & 1u;
        const uint32_t nxt = cur ^ 1u;
        uint4 ga0 = make_uint4(0, 0, 0, 0), ga1 = make_uint4(0, 0, 0, 0);
        uint4 gw0 = make_uint4(0, 0, 0, 0), gw1 = make_uint4(0, 0, 0, 0);
        if (s + 1u < n_stages) {
            const uint32_t kn = ((s + 1u) << 6u) + c16;
            if (bm + r64 < M)       ga0 = *(const uint4 *)(act_i8 + (size_t)(bm + r64) * K + kn);
            if (bm + r64 + 64u < M) ga1 = *(const uint4 *)(act_i8 + (size_t)(bm + r64 + 64u) * K + kn);
            if (bn + r64 < N)       gw0 = *(const uint4 *)(hi_codes + (size_t)(bn + r64) * K + kn);
            if (bn + r64 + 64u < N) gw1 = *(const uint4 *)(hi_codes + (size_t)(bn + r64 + 64u) * K + kn);
        }

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const uint32_t k_sub = (uint32_t)ks * 16u;
            i32x4 a_frag[2], b_frag[4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint4 v = *(const uint4 *)&smA[cur][wave_m + mi * 16u + lane16][k_sub];
                a_frag[mi] = {(int)v.x, (int)v.y, (int)v.z, (int)v.w};
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint4 v = *(const uint4 *)&smW[cur][wave_n + ni * 16u + lane16][k_sub];
                b_frag[ni] = {(int)v.x, (int)v.y, (int)v.z, (int)v.w};
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni)
                    iacc[mi][ni] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                        true, a_frag[mi], true, b_frag[ni], iacc[mi][ni], false);
        }

        if ((s & 1u) == 1u) {
            const uint32_t kb = s >> 1u;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint32_t col = bn + wave_n + ni * 16u + lane16;
                const float ws = (w_per_blk128 && col < N)
                    ? d_f16_bits_to_f32(w_scales_f16[(size_t)col * nb + kb])
                    : 1.0f;
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const uint32_t r_loc = wave_m + mi * 16u + (uint32_t)(2 * i) + half_w;
                        if (bm + r_loc < M && col < N) {
                            const float prod = (float)iacc[mi][ni][i] * smAs[r_loc];
                            const float term = w_per_blk128 ? (prod * ws) : prod;
                            facc[mi][ni][i] = facc[mi][ni][i] + term;
                        }
                    }
                    iacc[mi][ni] = {0, 0, 0, 0, 0, 0, 0, 0};
                }
            }
        }
        if (s + 1u < n_stages) {
            *(uint4 *)&smA[nxt][r64][c16]       = ga0;
            *(uint4 *)&smA[nxt][r64 + 64u][c16] = ga1;
            *(uint4 *)&smW[nxt][r64][c16]       = gw0;
            *(uint4 *)&smW[nxt][r64 + 64u][c16] = gw1;
            if (((s + 1u) & 1u) == 0u && tid < BM) {
                smAs[tid] = (bm + tid < M) ? act_scale_b[(size_t)(bm + tid) * nb + ((s + 1u) >> 1u)] : 0.0f;
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const uint32_t col = bn + wave_n + ni * 16u + lane16;
        if (col >= N) continue;
        const float w_sc = w_per_blk128 ? 1.0f : d_f16_bits_to_f32(w_scales_f16[col]);
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t row = bm + wave_m + mi * 16u + (uint32_t)(2 * i) + half_w;
                if (row < M) {
                    out_C[(size_t)row * N + col] = facc[mi][ni][i] * w_sc;
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 1) k_sioq_hsq4_unif_g8_prefill_blk128(
    const int8_t  *__restrict__ act_i8,
    const float   *__restrict__ act_scale_b,
    const uint8_t *__restrict__ w_codes,
    const uint8_t *__restrict__ hsq4_scales,
    float         *__restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    #pragma clang fp contract(off)
    constexpr int BM = 128, BN = 128, LDS_STRIDE = 80, GM = 4;
    const uint32_t grid_n = (N + BN - 1u) / BN;
    const uint32_t grid_m = (M + BM - 1u) / BM;
    const uint32_t pid = blockIdx.x;
    const uint32_t num_pid_in_group = GM * grid_n;
    const uint32_t group_id = pid / num_pid_in_group;
    const uint32_t first_pid_m = group_id * GM;
    const uint32_t group_size_m = min((uint32_t)GM, grid_m - first_pid_m);
    const uint32_t pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m);
    const uint32_t pid_n = (pid % num_pid_in_group) / group_size_m;
    const uint32_t bm = pid_m * BM;
    const uint32_t bn = pid_n * BN;
    const uint32_t nb = K >> 7u;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const uint32_t lane16  = lane & 15u;
    const uint32_t half_w  = lane >> 4u;
    const uint32_t wave_m  = (wave_id >> 1u) * 32u;
    const uint32_t wave_n  = (wave_id & 1u) * 64u;

    __shared__ int8_t smA[BM][LDS_STRIDE];
    __shared__ int8_t smW[BN][LDS_STRIDE];
    __shared__ float  smAs[BM];

    float facc[2][4][8];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int i = 0; i < 8; ++i) facc[mi][ni][i] = 0.0f;

    const uint16_t *super_f16 = (const uint16_t *)hsq4_scales;
    const uint8_t  *sub_u2    = hsq4_scales + (size_t)N * 2u;
    const uint32_t r64 = tid >> 2u;
    const uint32_t c16 = (tid & 3u) * 16u;
    const uint32_t w_row = tid >> 1u;
    const uint32_t w_half = tid & 1u;

    for (uint32_t kb = 0u; kb < nb; ++kb) {
        if (tid < BM) {
            smAs[tid] = (bm + tid < M) ? act_scale_b[(size_t)(bm + tid) * nb + kb] : 0.0f;
        }
        i32x8 iacc[2][4];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni)
                iacc[mi][ni] = {0, 0, 0, 0, 0, 0, 0, 0};

        #pragma unroll
        for (uint32_t kh = 0u; kh < 2u; ++kh) {
            const uint32_t k0 = kb * 128u + kh * 64u;
            *(uint4 *)&smA[r64][c16] = (bm + r64 < M)
                ? *(const uint4 *)(act_i8 + (size_t)(bm + r64) * K + k0 + c16)
                : make_uint4(0, 0, 0, 0);
            *(uint4 *)&smA[r64 + 64u][c16] = (bm + r64 + 64u < M)
                ? *(const uint4 *)(act_i8 + (size_t)(bm + r64 + 64u) * K + k0 + c16)
                : make_uint4(0, 0, 0, 0);
            if (bn + w_row < N) {
                const uint4 gpk = *(const uint4 *)(w_codes + (size_t)(bn + w_row) * (K >> 1u) + (k0 >> 1u) + w_half * 16u);
                const uint8_t gcg = sub_u2[(size_t)(bn + w_row) * (K >> 5u) + (k0 >> 5u) + w_half];
                const int m0 = 2 * (4 - (int)(gcg & 3u));
                const int m1 = 2 * (4 - (int)((gcg >> 2u) & 3u));
                const int m2 = 2 * (4 - (int)((gcg >> 4u) & 3u));
                const int m3 = 2 * (4 - (int)((gcg >> 6u) & 3u));
                *(uint4 *)&smW[w_row][w_half * 32u]       = make_uint4(
                    d_hsq4_pack4((uint16_t)(gpk.x & 0xFFFFu), m0),
                    d_hsq4_pack4((uint16_t)(gpk.x >> 16u),    m0),
                    d_hsq4_pack4((uint16_t)(gpk.y & 0xFFFFu), m1),
                    d_hsq4_pack4((uint16_t)(gpk.y >> 16u),    m1));
                *(uint4 *)&smW[w_row][w_half * 32u + 16u] = make_uint4(
                    d_hsq4_pack4((uint16_t)(gpk.z & 0xFFFFu), m2),
                    d_hsq4_pack4((uint16_t)(gpk.z >> 16u),    m2),
                    d_hsq4_pack4((uint16_t)(gpk.w & 0xFFFFu), m3),
                    d_hsq4_pack4((uint16_t)(gpk.w >> 16u),    m3));
            } else {
                *(uint4 *)&smW[w_row][w_half * 32u]       = make_uint4(0, 0, 0, 0);
                *(uint4 *)&smW[w_row][w_half * 32u + 16u] = make_uint4(0, 0, 0, 0);
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const uint32_t k_sub = (uint32_t)ks * 16u;
                i32x4 a_frag[2], b_frag[4];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    const uint4 v = *(const uint4 *)&smA[wave_m + mi * 16u + lane16][k_sub];
                    a_frag[mi] = {(int)v.x, (int)v.y, (int)v.z, (int)v.w};
                }
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const uint4 v = *(const uint4 *)&smW[wave_n + ni * 16u + lane16][k_sub];
                    b_frag[ni] = {(int)v.x, (int)v.y, (int)v.z, (int)v.w};
                }
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi)
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni)
                        iacc[mi][ni] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                            true, a_frag[mi], true, b_frag[ni], iacc[mi][ni], false);
            }
            __syncthreads();
        }

        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint32_t col = bn + wave_n + ni * 16u + lane16;
            if (col >= N) continue;
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t r_loc = wave_m + mi * 16u + (uint32_t)(2 * i) + half_w;
                    if (bm + r_loc < M) {
                        const float prod = (float)iacc[mi][ni][i] * smAs[r_loc];
                        facc[mi][ni][i] = facc[mi][ni][i] + prod;
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const uint32_t col = bn + wave_n + ni * 16u + lane16;
        if (col >= N) continue;
        const float w_sc = d_f16_bits_to_f32(super_f16[col]);
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t row = bm + wave_m + mi * 16u + (uint32_t)(2 * i) + half_w;
                if (row < M) {
                    out_C[(size_t)row * N + col] = facc[mi][ni][i] * w_sc;
                }
            }
        }
    }
}

hipError_t sioq_gfx115x_act_rot_i8_blk128(
    const float *X_f32,
    const float *rot_signs,
    int8_t      *act_i8,
    float       *act_scales_blk128,
    uint32_t     M,
    uint32_t     K,
    uint32_t     rot_width,
    hipStream_t  stream) {
    if (!X_f32 || !rot_signs || !act_i8 || !act_scales_blk128 || M == 0u || K == 0u ||
        (K & 127u) != 0u || rot_width < 128u || rot_width > 4096u ||
        (rot_width & (rot_width - 1u)) != 0u || (K % rot_width) != 0u) {
        return hipErrorInvalidValue;
    }
    hipLaunchKernelGGL(k_sioq_act_rot_hwide_i8_blk128, dim3(M), 256, 0, stream,
                       X_f32, rot_signs, act_i8, act_scales_blk128, M, K, rot_width);
    return hipGetLastError();
}

hipError_t sioq_gfx115x_hi8_prefill_blk128(
    const int8_t   *act_i8,
    const float    *act_scales_blk128,
    const int8_t   *hi_codes,
    const uint16_t *w_scales_f16,
    bool            w_per_blk128,
    float          *out_C,
    uint32_t        M,
    uint32_t        N,
    uint32_t        K,
    hipStream_t     stream) {
    if (!act_i8 || !act_scales_blk128 || !hi_codes || !w_scales_f16 || !out_C ||
        M == 0u || N == 0u || (K & 127u) != 0u) {
        return hipErrorInvalidValue;
    }
    const uint32_t blocks = ((N + 127u) / 128u) * ((M + 127u) / 128u);
    hipLaunchKernelGGL(k_sioq_hi8_prefill_blk128, dim3(blocks), 256, 0, stream,
                       act_i8, act_scales_blk128, hi_codes, w_scales_f16, w_per_blk128, out_C, M, N, K);
    return hipGetLastError();
}

hipError_t sioq_gfx115x_hsq4_unif_g8_prefill_blk128(
    const int8_t  *act_i8,
    const float   *act_scales_blk128,
    const uint8_t *w_codes,
    const uint8_t *hsq4_scales,
    float         *out_C,
    uint32_t       M,
    uint32_t       N,
    uint32_t       K,
    hipStream_t    stream) {
    if (!act_i8 || !act_scales_blk128 || !w_codes || !hsq4_scales || !out_C ||
        M == 0u || N == 0u || (K & 127u) != 0u) {
        return hipErrorInvalidValue;
    }
    const uint32_t blocks = ((N + 127u) / 128u) * ((M + 127u) / 128u);
    hipLaunchKernelGGL(k_sioq_hsq4_unif_g8_prefill_blk128, dim3(blocks), 256, 0, stream,
                       act_i8, act_scales_blk128, w_codes, hsq4_scales, out_C, M, N, K);
    return hipGetLastError();
}

/* =========================================================================
 * SiOQ v0.9.6: HSQ4-Gauss-G16 (256B LUT), Row-Planar HI6 (ROW + G128),
 *              & Missing Wave32 M=1 Decode Kernels (HI8, HSQ4-G8, HI6; 0-ULP)
 * ========================================================================= */

static __device__ __forceinline__ uint32_t d_hsq4_g16_pack4(uint16_t two_bytes, uint32_t base16) {
    const uint32_t b0 = (uint32_t)(uint8_t)d_hsq4_g16_tab[base16 | (two_bytes & 0x0Fu)];
    const uint32_t b1 = (uint32_t)(uint8_t)d_hsq4_g16_tab[base16 | ((two_bytes >> 4u) & 0x0Fu)];
    const uint32_t b2 = (uint32_t)(uint8_t)d_hsq4_g16_tab[base16 | ((two_bytes >> 8u) & 0x0Fu)];
    const uint32_t b3 = (uint32_t)(uint8_t)d_hsq4_g16_tab[base16 | ((two_bytes >> 12u) & 0x0Fu)];
    return b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
}

__global__ void __launch_bounds__(256, 1) k_sioq_hsq4_g16_prefill(
    const int8_t  *__restrict__ act_i8,
    const float   *__restrict__ act_scale,
    const uint8_t *__restrict__ w_codes,
    const uint8_t *__restrict__ hsq4_scales,
    float         *__restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    constexpr int BM = 128, BN = 128, BK = 64, LDS_STRIDE = 80, GM = 8;
    const uint32_t grid_n = (N + BN - 1u) / BN;
    const uint32_t grid_m = (M + BM - 1u) / BM;
    const uint32_t pid = blockIdx.x;
    const uint32_t num_pid_in_group = GM * grid_n;
    const uint32_t group_id = pid / num_pid_in_group;
    const uint32_t first_pid_m = group_id * GM;
    const uint32_t group_size_m = min((uint32_t)GM, grid_m - first_pid_m);
    const uint32_t pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m);
    const uint32_t pid_n = (pid % num_pid_in_group) / group_size_m;
    const uint32_t bm = pid_m * BM;
    const uint32_t bn = pid_n * BN;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const uint32_t lane16  = lane & 15u;
    const uint32_t half_w  = lane >> 4u;
    const uint32_t wave_m  = (wave_id >> 1u) * 32u;
    const uint32_t wave_n  = (wave_id & 1u) * 64u;

    __shared__ int8_t smA[2][BM][LDS_STRIDE];
    __shared__ int8_t smW[2][BN][LDS_STRIDE];

    i32x8 iacc[2][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            iacc[mi][ni] = {0, 0, 0, 0, 0, 0, 0, 0};

    const uint16_t *super_f16 = (const uint16_t *)hsq4_scales;
    const uint8_t  *sub_u4    = hsq4_scales + (size_t)N * 2u;
    const uint32_t r64 = tid >> 2u;
    const uint32_t c16 = (tid & 3u) * 16u;
    const uint32_t w_row = tid >> 1u;
    const uint32_t w_half = tid & 1u;
    const uint32_t n_stages = K >> 6u;

    auto store_w = [&](uint32_t st, uint4 gpk, uint8_t gsb) {
        if (bn + w_row < N) {
            const uint32_t b0 = (uint32_t)(gsb & 0x0Fu) << 4u;
            const uint32_t b1 = (uint32_t)(gsb >> 4u)   << 4u;
            *(uint4 *)&smW[st][w_row][w_half * 32u]       = make_uint4(
                d_hsq4_g16_pack4((uint16_t)(gpk.x & 0xFFFFu), b0),
                d_hsq4_g16_pack4((uint16_t)(gpk.x >> 16u),    b0),
                d_hsq4_g16_pack4((uint16_t)(gpk.y & 0xFFFFu), b0),
                d_hsq4_g16_pack4((uint16_t)(gpk.y >> 16u),    b0));
            *(uint4 *)&smW[st][w_row][w_half * 32u + 16u] = make_uint4(
                d_hsq4_g16_pack4((uint16_t)(gpk.z & 0xFFFFu), b1),
                d_hsq4_g16_pack4((uint16_t)(gpk.z >> 16u),    b1),
                d_hsq4_g16_pack4((uint16_t)(gpk.w & 0xFFFFu), b1),
                d_hsq4_g16_pack4((uint16_t)(gpk.w >> 16u),    b1));
        } else {
            *(uint4 *)&smW[st][w_row][w_half * 32u]       = make_uint4(0, 0, 0, 0);
            *(uint4 *)&smW[st][w_row][w_half * 32u + 16u] = make_uint4(0, 0, 0, 0);
        }
    };

    *(uint4 *)&smA[0][r64][c16]       = (bm + r64 < M) ? *(const uint4 *)(act_i8 + (size_t)(bm + r64) * K + c16) : make_uint4(0, 0, 0, 0);
    *(uint4 *)&smA[0][r64 + 64u][c16] = (bm + r64 + 64u < M) ? *(const uint4 *)(act_i8 + (size_t)(bm + r64 + 64u) * K + c16) : make_uint4(0, 0, 0, 0);
    {
        uint4 gpk0 = (bn + w_row < N) ? *(const uint4 *)(w_codes + (size_t)(bn + w_row) * (K >> 1u) + w_half * 16u) : make_uint4(0, 0, 0, 0);
        uint8_t gsb0 = (bn + w_row < N) ? sub_u4[(size_t)(bn + w_row) * (K >> 5u) + w_half] : 0u;
        store_w(0u, gpk0, gsb0);
    }
    __syncthreads();

    for (uint32_t s = 0u; s < n_stages; ++s) {
        const uint32_t cur = s & 1u;
        const uint32_t nxt = cur ^ 1u;
        uint4 ga0 = make_uint4(0, 0, 0, 0), ga1 = make_uint4(0, 0, 0, 0), gpk = make_uint4(0, 0, 0, 0);
        uint8_t gsb = 0u;
        if (s + 1u < n_stages) {
            const uint32_t kn = (s + 1u) << 6u;
            if (bm + r64 < M)       ga0 = *(const uint4 *)(act_i8 + (size_t)(bm + r64) * K + kn + c16);
            if (bm + r64 + 64u < M) ga1 = *(const uint4 *)(act_i8 + (size_t)(bm + r64 + 64u) * K + kn + c16);
            if (bn + w_row < N) {
                gpk = *(const uint4 *)(w_codes + (size_t)(bn + w_row) * (K >> 1u) + (kn >> 1u) + w_half * 16u);
                gsb = sub_u4[(size_t)(bn + w_row) * (K >> 5u) + (kn >> 5u) + w_half];
            }
        }
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const uint32_t k_sub = ks * 16u;
            i32x4 a_frag[2], b_frag[4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint4 v = *(const uint4 *)&smA[cur][wave_m + mi * 16u + lane16][k_sub];
                a_frag[mi] = {(int)v.x, (int)v.y, (int)v.z, (int)v.w};
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint4 v = *(const uint4 *)&smW[cur][wave_n + ni * 16u + lane16][k_sub];
                b_frag[ni] = {(int)v.x, (int)v.y, (int)v.z, (int)v.w};
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni)
                    iacc[mi][ni] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                        true, a_frag[mi], true, b_frag[ni], iacc[mi][ni], false);
        }
        if (s + 1u < n_stages) {
            *(uint4 *)&smA[nxt][r64][c16]       = ga0;
            *(uint4 *)&smA[nxt][r64 + 64u][c16] = ga1;
            store_w(nxt, gpk, gsb);
            __syncthreads();
        }
    }

    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const uint32_t col = bn + wave_n + ni * 16u + lane16;
        if (col >= N) continue;
        const float w_sc = d_f16_bits_to_f32(super_f16[col]);
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t row = bm + wave_m + mi * 16u + (uint32_t)(2 * i) + half_w;
                if (row < M) {
                    out_C[(size_t)row * N + col] = ((float)iacc[mi][ni][i] * act_scale[row]) * w_sc;
                }
            }
        }
    }
}

static __device__ __forceinline__ uint32_t d_hi6_unpack4(uint32_t lo16, uint32_t h8) {
    const uint32_t b0 = lo16 & 0xFFu, b1 = (lo16 >> 8u) & 0xFFu;
    const uint32_t u0 = (b0 & 0x0Fu) | (((h8 >> 0u) & 3u) << 4u);
    const uint32_t u1 = (b0 >> 4u)   | (((h8 >> 2u) & 3u) << 4u);
    const uint32_t u2 = (b1 & 0x0Fu) | (((h8 >> 4u) & 3u) << 4u);
    const uint32_t u3 = (b1 >> 4u)   | (((h8 >> 6u) & 3u) << 4u);
    const uint32_t p = u0 | (u1 << 8u) | (u2 << 16u) | (u3 << 24u);
    return ((p << 2u) & 0xFCFCFCFCu) ^ 0x80808080u;
}

template <bool W_PER_BLK128>
__global__ void __launch_bounds__(256, 1) k_sioq_hi6_prefill_t(
    const int8_t   *__restrict__ act_i8,
    const float    *__restrict__ act_scale,
    const uint8_t  *__restrict__ hi6_codes,
    const uint16_t *__restrict__ w_scales_f16,
    float          *__restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    #pragma clang fp contract(off)
    constexpr int BM = 128, BN = 128, BK = 64, LDS_STRIDE = 80, GM = 8;
    const uint32_t grid_n = (N + BN - 1u) / BN;
    const uint32_t grid_m = (M + BM - 1u) / BM;
    const uint32_t pid = blockIdx.x;
    const uint32_t num_pid_in_group = GM * grid_n;
    const uint32_t group_id = pid / num_pid_in_group;
    const uint32_t first_pid_m = group_id * GM;
    const uint32_t group_size_m = min((uint32_t)GM, grid_m - first_pid_m);
    const uint32_t pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m);
    const uint32_t pid_n = (pid % num_pid_in_group) / group_size_m;
    const uint32_t bm = pid_m * BM;
    const uint32_t bn = pid_n * BN;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const uint32_t lane16  = lane & 15u;
    const uint32_t half_w  = lane >> 4u;
    const uint32_t wave_m  = (wave_id >> 1u) * 32u;
    const uint32_t wave_n  = (wave_id & 1u) * 64u;
    const uint32_t nb = K >> 7u;
    const uint32_t n_stages = K >> 6u;
    const size_t lo_bytes = (size_t)(K >> 1u);
    const size_t row_stride = lo_bytes + (size_t)(K >> 2u);

    __shared__ int8_t smA[2][BM][LDS_STRIDE];
    __shared__ int8_t smW[2][BN][LDS_STRIDE];

    i32x8 iacc[2][4];
    float facc[2][4][8];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            iacc[mi][ni] = {0, 0, 0, 0, 0, 0, 0, 0};
            if (W_PER_BLK128) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) facc[mi][ni][i] = 0.0f;
            }
        }

    const uint32_t r64 = tid >> 2u;
    const uint32_t c16 = (tid & 3u) * 16u;
    const uint32_t w_row = tid >> 1u;
    const uint32_t w_half = tid & 1u; /* 32 weights = 16B lo4 + 8B hi2 */

    auto store_w = [&](uint32_t st, uint4 lo16, uint2 hi8) {
        if (bn + w_row < N) {
            *(uint4 *)&smW[st][w_row][w_half * 32u]       = make_uint4(
                d_hi6_unpack4(lo16.x & 0xFFFFu, (hi8.x >>  0u) & 0xFFu),
                d_hi6_unpack4(lo16.x >> 16u,    (hi8.x >>  8u) & 0xFFu),
                d_hi6_unpack4(lo16.y & 0xFFFFu, (hi8.x >> 16u) & 0xFFu),
                d_hi6_unpack4(lo16.y >> 16u,    (hi8.x >> 24u) & 0xFFu));
            *(uint4 *)&smW[st][w_row][w_half * 32u + 16u] = make_uint4(
                d_hi6_unpack4(lo16.z & 0xFFFFu, (hi8.y >>  0u) & 0xFFu),
                d_hi6_unpack4(lo16.z >> 16u,    (hi8.y >>  8u) & 0xFFu),
                d_hi6_unpack4(lo16.w & 0xFFFFu, (hi8.y >> 16u) & 0xFFu),
                d_hi6_unpack4(lo16.w >> 16u,    (hi8.y >> 24u) & 0xFFu));
        } else {
            *(uint4 *)&smW[st][w_row][w_half * 32u]       = make_uint4(0, 0, 0, 0);
            *(uint4 *)&smW[st][w_row][w_half * 32u + 16u] = make_uint4(0, 0, 0, 0);
        }
    };

    *(uint4 *)&smA[0][r64][c16]       = (bm + r64 < M) ? *(const uint4 *)(act_i8 + (size_t)(bm + r64) * K + c16) : make_uint4(0, 0, 0, 0);
    *(uint4 *)&smA[0][r64 + 64u][c16] = (bm + r64 + 64u < M) ? *(const uint4 *)(act_i8 + (size_t)(bm + r64 + 64u) * K + c16) : make_uint4(0, 0, 0, 0);
    {
        uint4 lo0 = make_uint4(0, 0, 0, 0); uint2 hi0 = make_uint2(0, 0);
        if (bn + w_row < N) {
            const uint8_t *rp = hi6_codes + (size_t)(bn + w_row) * row_stride;
            lo0 = *(const uint4 *)(rp + w_half * 16u);
            hi0 = *(const uint2 *)(rp + lo_bytes + w_half * 8u);
        }
        store_w(0u, lo0, hi0);
    }
    __syncthreads();

    for (uint32_t s = 0u; s < n_stages; ++s) {
        const uint32_t cur = s & 1u;
        const uint32_t nxt = cur ^ 1u;
        uint4 ga0 = make_uint4(0, 0, 0, 0), ga1 = make_uint4(0, 0, 0, 0), glo = make_uint4(0, 0, 0, 0);
        uint2 ghi = make_uint2(0, 0);
        if (s + 1u < n_stages) {
            const uint32_t kn = (s + 1u) << 6u;
            if (bm + r64 < M)       ga0 = *(const uint4 *)(act_i8 + (size_t)(bm + r64) * K + kn + c16);
            if (bm + r64 + 64u < M) ga1 = *(const uint4 *)(act_i8 + (size_t)(bm + r64 + 64u) * K + kn + c16);
            if (bn + w_row < N) {
                const uint8_t *rp = hi6_codes + (size_t)(bn + w_row) * row_stride;
                glo = *(const uint4 *)(rp + (kn >> 1u) + w_half * 16u);
                ghi = *(const uint2 *)(rp + lo_bytes + (kn >> 2u) + w_half * 8u);
            }
        }
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const uint32_t k_sub = ks * 16u;
            i32x4 a_frag[2], b_frag[4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint4 v = *(const uint4 *)&smA[cur][wave_m + mi * 16u + lane16][k_sub];
                a_frag[mi] = {(int)v.x, (int)v.y, (int)v.z, (int)v.w};
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint4 v = *(const uint4 *)&smW[cur][wave_n + ni * 16u + lane16][k_sub];
                b_frag[ni] = {(int)v.x, (int)v.y, (int)v.z, (int)v.w};
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni)
                    iacc[mi][ni] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                        true, a_frag[mi], true, b_frag[ni], iacc[mi][ni], false);
        }
        if (W_PER_BLK128 && ((s & 1u) == 1u)) {
            const uint32_t kb = s >> 1u;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint32_t col = bn + wave_n + ni * 16u + lane16;
                const float ws = (col < N) ? d_f16_bits_to_f32(w_scales_f16[(size_t)col * nb + kb]) : 0.0f;
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        facc[mi][ni][i] = facc[mi][ni][i] + ((float)iacc[mi][ni][i] * ws);
                    }
                    iacc[mi][ni] = {0, 0, 0, 0, 0, 0, 0, 0};
                }
            }
        }
        if (s + 1u < n_stages) {
            *(uint4 *)&smA[nxt][r64][c16]       = ga0;
            *(uint4 *)&smA[nxt][r64 + 64u][c16] = ga1;
            store_w(nxt, glo, ghi);
            __syncthreads();
        }
    }

    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const uint32_t col = bn + wave_n + ni * 16u + lane16;
        if (col >= N) continue;
        const float w_sc = W_PER_BLK128 ? 1.0f : d_f16_bits_to_f32(w_scales_f16[col]);
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t row = bm + wave_m + mi * 16u + (uint32_t)(2 * i) + half_w;
                if (row < M) {
                    out_C[(size_t)row * N + col] = W_PER_BLK128
                        ? (facc[mi][ni][i] * act_scale[row])
                        : (((float)iacc[mi][ni][i] * act_scale[row]) * w_sc);
                }
            }
        }
    }
}

/* Wave32 HI8 Decode (M=1, 4 rows/WG, uint4 16B vectorized loads + sdot4, 0-ULP!) */
__global__ void __launch_bounds__(128) k_sioq_hi8_decode(
    const int8_t   *__restrict__ act_i8,
    const float    *__restrict__ act_scale,
    const int8_t   *__restrict__ hi_codes,
    const uint16_t *__restrict__ hi_super_f16,
    float          *__restrict__ out_y,
    uint32_t N, uint32_t K) {
    const uint32_t wave_id = threadIdx.x >> 5u;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t n = blockIdx.x * 4u + wave_id;
    if (n >= N) return;
    const int8_t *wrow = hi_codes + (size_t)n * K;
    int32_t acc = 0;
    for (uint32_t k0 = 0u; k0 < K; k0 += 512u) {
        const uint32_t kk = k0 + lane * 16u;
        if (kk < K) {
            const uint4 a4 = *(const uint4 *)(act_i8 + kk);
            const uint4 w4 = *(const uint4 *)(wrow + kk);
            acc = d_sdot4(a4.x, w4.x, acc);
            acc = d_sdot4(a4.y, w4.y, acc);
            acc = d_sdot4(a4.z, w4.z, acc);
            acc = d_sdot4(a4.w, w4.w, acc);
        }
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down(acc, off, 32);
    if (lane == 0u) out_y[n] = ((float)acc * act_scale[0]) * d_f16_bits_to_f32(hi_super_f16[n]);
}

/* Wave32 HSQ4-Unif-G8 Decode (M=1, 4 rows/WG, 8 weights/lane/step + sdot4, 0-ULP!) */
__global__ void __launch_bounds__(128) k_sioq_hsq4_unif_g8_decode(
    const int8_t  *__restrict__ act_i8,
    const float   *__restrict__ act_scale,
    const uint8_t *__restrict__ w_codes,
    const uint8_t *__restrict__ hsq4_scales,
    float         *__restrict__ out_y,
    uint32_t N, uint32_t K) {
    const uint32_t wave_id = threadIdx.x >> 5u;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t n = blockIdx.x * 4u + wave_id;
    if (n >= N) return;
    const uint16_t *super_f16 = (const uint16_t *)hsq4_scales;
    const uint8_t  *sub_u2    = hsq4_scales + (size_t)N * 2u + (size_t)n * (K >> 5u);
    const uint8_t  *wrow      = w_codes + (size_t)n * (K >> 1u);
    int32_t acc = 0;
    for (uint32_t k0 = 0u; k0 < K; k0 += 256u) {
        const uint32_t kk = k0 + lane * 8u;
        if (kk < K) {
            const uint32_t g = kk >> 3u;
            const uint8_t cg = (sub_u2[g >> 2u] >> ((g & 3u) * 2u)) & 3u;
            const int mult = 2 * (4 - (int)cg);
            const uint32_t pk = *(const uint32_t *)(wrow + (kk >> 1u));
            const uint2 a2 = *(const uint2 *)(act_i8 + kk);
            acc = d_sdot4(a2.x, d_hsq4_pack4((uint16_t)(pk & 0xFFFFu), mult), acc);
            acc = d_sdot4(a2.y, d_hsq4_pack4((uint16_t)(pk >> 16u),    mult), acc);
        }
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down(acc, off, 32);
    if (lane == 0u) out_y[n] = ((float)acc * act_scale[0]) * d_f16_bits_to_f32(super_f16[n]);
}

/* Wave32 Row-Planar HI6 Decode (M=1, ROW & G128, 4 rows/WG, 2-op SWAR + sdot4, 0-ULP!) */
template <bool W_PER_BLK128>
__global__ void __launch_bounds__(128) k_sioq_hi6_decode_t(
    const int8_t   *__restrict__ act_i8,
    const float    *__restrict__ act_scale,
    const uint8_t  *__restrict__ hi6_codes,
    const uint16_t *__restrict__ w_scales_f16,
    float          *__restrict__ out_y,
    uint32_t N, uint32_t K) {
    #pragma clang fp contract(off)
    const uint32_t wave_id = threadIdx.x >> 5u;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t n = blockIdx.x * 4u + wave_id;
    if (n >= N) return;
    const uint32_t nb = K >> 7u;
    const size_t lo_bytes = (size_t)(K >> 1u);
    const size_t row_stride = lo_bytes + (size_t)(K >> 2u);
    const uint8_t *rp = hi6_codes + (size_t)n * row_stride;

    if (!W_PER_BLK128) {
        int32_t acc = 0;
        for (uint32_t kb = 0u; kb < nb; ++kb) {
            const uint32_t kk = (kb << 7u) + lane * 4u;
            const uint16_t lo16 = *(const uint16_t *)(rp + (kk >> 1u));
            const uint8_t  h8   = rp[lo_bytes + (kk >> 2u)];
            const uint32_t w4   = d_hi6_unpack4(lo16, h8);
            const uint32_t a4   = *(const uint32_t *)(act_i8 + kk);
            acc = d_sdot4(a4, w4, acc);
        }
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down(acc, off, 32);
        if (lane == 0u) out_y[n] = ((float)acc * act_scale[0]) * d_f16_bits_to_f32(w_scales_f16[n]);
    } else {
        float acc_f = 0.0f;
        for (uint32_t kb = 0u; kb < nb; ++kb) {
            const uint32_t kk = (kb << 7u) + lane * 4u;
            const uint16_t lo16 = *(const uint16_t *)(rp + (kk >> 1u));
            const uint8_t  h8   = rp[lo_bytes + (kk >> 2u)];
            const uint32_t w4   = d_hi6_unpack4(lo16, h8);
            const uint32_t a4   = *(const uint32_t *)(act_i8 + kk);
            int32_t d = d_sdot4(a4, w4, 0);
            for (int off = 16; off > 0; off >>= 1) d += __shfl_down(d, off, 32);
            if (lane == 0u) acc_f = acc_f + ((float)d * d_f16_bits_to_f32(w_scales_f16[(size_t)n * nb + kb]));
        }
        if (lane == 0u) out_y[n] = acc_f * act_scale[0];
    }
}

hipError_t sioq_gfx115x_hsq4_g16_prefill(
    const int8_t *act_i8, const float *act_scale, const uint8_t *w_codes, const uint8_t *hsq4_scales,
    float *out_C, uint32_t M, uint32_t N, uint32_t K, hipStream_t stream) {
    if (!act_i8 || !act_scale || !w_codes || !hsq4_scales || !out_C || M == 0u || N == 0u || (K & 63u) != 0u)
        return hipErrorInvalidValue;
    const uint32_t blocks = ((N + 127u) / 128u) * ((M + 127u) / 128u);
    hipLaunchKernelGGL(k_sioq_hsq4_g16_prefill, dim3(blocks), 256, 0, stream,
                       act_i8, act_scale, w_codes, hsq4_scales, out_C, M, N, K);
    return hipGetLastError();
}

hipError_t sioq_gfx115x_hi6_prefill(
    const int8_t *act_i8, const float *act_scale, const uint8_t *hi6_codes, const uint16_t *w_scales_f16,
    bool w_per_blk128, float *out_C, uint32_t M, uint32_t N, uint32_t K, hipStream_t stream) {
    if (!act_i8 || !act_scale || !hi6_codes || !w_scales_f16 || !out_C || M == 0u || N == 0u || (K & 127u) != 0u)
        return hipErrorInvalidValue;
    const uint32_t blocks = ((N + 127u) / 128u) * ((M + 127u) / 128u);
    if (w_per_blk128) {
        hipLaunchKernelGGL(k_sioq_hi6_prefill_t<true>, dim3(blocks), 256, 0, stream,
                           act_i8, act_scale, hi6_codes, w_scales_f16, out_C, M, N, K);
    } else {
        hipLaunchKernelGGL(k_sioq_hi6_prefill_t<false>, dim3(blocks), 256, 0, stream,
                           act_i8, act_scale, hi6_codes, w_scales_f16, out_C, M, N, K);
    }
    return hipGetLastError();
}

hipError_t sioq_gfx115x_hi8_decode(
    const int8_t *act_i8, const float *act_scale, const int8_t *hi_codes, const uint16_t *hi_super_f16,
    float *out_y, uint32_t N, uint32_t K, hipStream_t stream) {
    if (!act_i8 || !act_scale || !hi_codes || !hi_super_f16 || !out_y || N == 0u || (K & 15u) != 0u)
        return hipErrorInvalidValue;
    hipLaunchKernelGGL(k_sioq_hi8_decode, dim3((N + 3u) / 4u), 128, 0, stream,
                       act_i8, act_scale, hi_codes, hi_super_f16, out_y, N, K);
    return hipGetLastError();
}

hipError_t sioq_gfx115x_hsq4_unif_g8_decode(
    const int8_t *act_i8, const float *act_scale, const uint8_t *w_codes, const uint8_t *hsq4_scales,
    float *out_y, uint32_t N, uint32_t K, hipStream_t stream) {
    if (!act_i8 || !act_scale || !w_codes || !hsq4_scales || !out_y || N == 0u || (K & 31u) != 0u)
        return hipErrorInvalidValue;
    hipLaunchKernelGGL(k_sioq_hsq4_unif_g8_decode, dim3((N + 3u) / 4u), 128, 0, stream,
                       act_i8, act_scale, w_codes, hsq4_scales, out_y, N, K);
    return hipGetLastError();
}

hipError_t sioq_gfx115x_hi6_decode(
    const int8_t *act_i8, const float *act_scale, const uint8_t *hi6_codes, const uint16_t *w_scales_f16,
    bool w_per_blk128, float *out_y, uint32_t N, uint32_t K, hipStream_t stream) {
    if (!act_i8 || !act_scale || !hi6_codes || !w_scales_f16 || !out_y || N == 0u || (K & 127u) != 0u)
        return hipErrorInvalidValue;
    if (w_per_blk128) {
        hipLaunchKernelGGL(k_sioq_hi6_decode_t<true>, dim3((N + 3u) / 4u), 128, 0, stream,
                           act_i8, act_scale, hi6_codes, w_scales_f16, out_y, N, K);
    } else {
        hipLaunchKernelGGL(k_sioq_hi6_decode_t<false>, dim3((N + 3u) / 4u), 128, 0, stream,
                           act_i8, act_scale, hi6_codes, w_scales_f16, out_y, N, K);
    }
    return hipGetLastError();
}

/* =========================================================================
 * SiOQ v0.9.6 (W6): Sub-4-Bit Capacity-Tier Coalesced Decode (0-ULP)
 *   - 32-Row Stripe-Major POP25 & CPT-I8 (native sioq_stripe_pack_32x128)
 *   - Optional SIOQ_SCALE_TRELLIS_ROW_U4_G128 zero-drain per-128 U4 sub-scale
 *   - Stateless Register-Only PRQ-I8 (2.00 bpw, 16-bit seed -> 8 int8)
 * ========================================================================= */

static __device__ constexpr int8_t d_cpt_lut_i8[64] = {
    -120, -105, -95, -88, -82, -77, -72, -68,
     -64,  -60, -57, -54, -51, -48, -45, -42,
     -39,  -36, -34, -31, -29, -26, -24, -21,
     -19,  -16, -13, -11,  -8,  -6,  -3,   0,
       3,    6,   8,  11,  13,  16,  19,  21,
      24,   26,  29,  31,  34,  36,  39,  42,
      45,   48,  51,  54,  57,  60,  64,  68,
      72,   77,  82,  88,  95, 105, 120,   0
};

__device__ __forceinline__ int8_t d_sioq_cpt_eval_i8(uint16_t state16) {
    const uint32_t u1 = ((uint32_t)state16 * 0x9E3779B1u + 0x243F6A88u) >> 27u;
    const uint32_t u2 = ((uint32_t)state16 * 0x85EBCA77u + 0xB7E15162u) >> 27u;
    return d_cpt_lut_i8[u1 + u2];
}

template <bool USE_CPT, bool HAS_U4_G128>
__global__ void __launch_bounds__(256) k_sioq_trellis_decode_2b_stripe32_t(
    const int8_t   *__restrict__ act_i8,
    const float    *__restrict__ act_scale,
    const uint32_t *__restrict__ w_striped,
    const uint16_t *__restrict__ hi_super_f16,
    const uint8_t  *__restrict__ sub_u4_g128,
    float          *__restrict__ out_y,
    uint32_t N, uint32_t K) {
    const uint32_t sg_row = blockIdx.x;
    const uint32_t wave_id = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n = sg_row * 32u + lane;
    const uint32_t nb = K >> 7u;
    const size_t sub_row_bytes = (size_t)((nb + 1u) >> 1u);
    const uint32_t *sg_base = w_striped + (size_t)sg_row * nb * 256u;

    int64_t acc64 = 0;
    int32_t acc32 = 0;
    for (uint32_t b = wave_id; b < nb; b += 8u) {
        const uint4 *s_ptr = (const uint4 *)(sg_base + (size_t)b * 256u);
        const uint4 lo4 = s_ptr[lane];
        const uint4 hi4 = s_ptr[32u + lane];
        const uint32_t wd[8] = { lo4.x, lo4.y, lo4.z, lo4.w, hi4.x, hi4.y, hi4.z, hi4.w };
        const uint32_t *ab4 = (const uint32_t *)(act_i8 + (size_t)b * 128u);

        int32_t blk_acc = 0;
        #pragma unroll
        for (uint32_t wi = 0u; wi < 8u; ++wi) {
            const uint32_t cur = wd[7u - wi];
            const uint32_t nxt = wd[(8u - wi) & 7u];
            const uint64_t pair64 = ((uint64_t)nxt << 32u) | (uint64_t)cur;
            #pragma unroll
            for (uint32_t grp = 0u; grp < 4u; ++grp) {
                const uint32_t a4 = ab4[wi * 4u + grp];
                const uint32_t bo0 = 30u - grp * 8u;
                const uint16_t s0 = (uint16_t)((pair64 >> (bo0 - 0u)) & 0xFFFFu);
                const uint16_t s1 = (uint16_t)((pair64 >> (bo0 - 2u)) & 0xFFFFu);
                const uint16_t s2 = (uint16_t)((pair64 >> (bo0 - 4u)) & 0xFFFFu);
                const uint16_t s3 = (uint16_t)((pair64 >> (bo0 - 6u)) & 0xFFFFu);
                const uint32_t w0 = (uint8_t)(USE_CPT ? d_sioq_cpt_eval_i8(s0) : d_sioq_pop25_eval_i8(s0));
                const uint32_t w1 = (uint8_t)(USE_CPT ? d_sioq_cpt_eval_i8(s1) : d_sioq_pop25_eval_i8(s1));
                const uint32_t w2 = (uint8_t)(USE_CPT ? d_sioq_cpt_eval_i8(s2) : d_sioq_pop25_eval_i8(s2));
                const uint32_t w3 = (uint8_t)(USE_CPT ? d_sioq_cpt_eval_i8(s3) : d_sioq_pop25_eval_i8(s3));
                const uint32_t w4 = w0 | (w1 << 8u) | (w2 << 16u) | (w3 << 24u);
                blk_acc = d_sdot4(a4, w4, blk_acc);
            }
        }
        if constexpr (HAS_U4_G128) {
            if (n < N) {
                const uint8_t by = sub_u4_g128[(size_t)n * sub_row_bytes + (b >> 1u)];
                const uint32_t nib = (b & 1u) ? (by >> 4u) : (by & 0x0Fu);
                acc64 += (int64_t)blk_acc * (int64_t)(nib + 1u);
            }
        } else {
            acc32 += blk_acc;
        }
    }

    if constexpr (HAS_U4_G128) {
        __shared__ int64_t lds_part64[8][32];
        lds_part64[wave_id][lane] = acc64;
        __syncthreads();
        if (wave_id == 0u && n < N) {
            int64_t sum = lds_part64[0][lane] + lds_part64[1][lane] + lds_part64[2][lane] + lds_part64[3][lane]
                        + lds_part64[4][lane] + lds_part64[5][lane] + lds_part64[6][lane] + lds_part64[7][lane];
            out_y[n] = ((float)sum * act_scale[0]) * (d_f16_bits_to_f32(hi_super_f16[n]) * 0.0625f);
        }
    } else {
        __shared__ int32_t lds_part32[8][32];
        lds_part32[wave_id][lane] = acc32;
        __syncthreads();
        if (wave_id == 0u && n < N) {
            int32_t sum = lds_part32[0][lane] + lds_part32[1][lane] + lds_part32[2][lane] + lds_part32[3][lane]
                        + lds_part32[4][lane] + lds_part32[5][lane] + lds_part32[6][lane] + lds_part32[7][lane];
            out_y[n] = ((float)sum * act_scale[0]) * d_f16_bits_to_f32(hi_super_f16[n]);
        }
    }
}

__device__ __forceinline__ void d_sioq_prq_decode_8_i8_packed(uint16_t seed, uint32_t &w0_4, uint32_t &w1_4) {
    const uint32_t base = (uint32_t)(seed & 0x7FFFu);
    const int sign = (seed & 0x8000u) ? -1 : 1;
    uint32_t h0 = base * 0x9E3779B1u + 0x85EBCA77u;
    h0 ^= h0 >> 16u; h0 *= 0x7FEB352Du; h0 ^= h0 >> 15u;
    uint32_t h1 = base * 0xC2B2AE3Du + 0x27D4EB2Fu;
    h1 ^= h1 >> 15u; h1 *= 0x165667B1u; h1 ^= h1 >> 16u;
    const uint32_t b0 = (uint8_t)(int8_t)(sign * (int)d_cpt_lut_i8[(h0 >>  0u) & 63u]);
    const uint32_t b1 = (uint8_t)(int8_t)(sign * (int)d_cpt_lut_i8[(h0 >>  6u) & 63u]);
    const uint32_t b2 = (uint8_t)(int8_t)(sign * (int)d_cpt_lut_i8[(h0 >> 12u) & 63u]);
    const uint32_t b3 = (uint8_t)(int8_t)(sign * (int)d_cpt_lut_i8[(h0 >> 18u) & 63u]);
    const uint32_t b4 = (uint8_t)(int8_t)(sign * (int)d_cpt_lut_i8[(h1 >>  0u) & 63u]);
    const uint32_t b5 = (uint8_t)(int8_t)(sign * (int)d_cpt_lut_i8[(h1 >>  6u) & 63u]);
    const uint32_t b6 = (uint8_t)(int8_t)(sign * (int)d_cpt_lut_i8[(h1 >> 12u) & 63u]);
    const uint32_t b7 = (uint8_t)(int8_t)(sign * (int)d_cpt_lut_i8[(h1 >> 18u) & 63u]);
    w0_4 = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
    w1_4 = b4 | (b5 << 8u) | (b6 << 16u) | (b7 << 24u);
}

__global__ void __launch_bounds__(128) k_sioq_prq_i8_decode(
    const int8_t   *__restrict__ act_i8,
    const float    *__restrict__ act_scale,
    const uint16_t *__restrict__ w_seeds,
    const uint16_t *__restrict__ row_scales_f16,
    float          *__restrict__ out_y,
    uint32_t N, uint32_t K) {
    const uint32_t wave_id = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n = blockIdx.x * 4u + wave_id;
    if (n >= N) return;
    const uint32_t n_seeds = K >> 3u;
    const uint32_t *srow2 = (const uint32_t *)(w_seeds + (size_t)n * n_seeds);
    const uint4 *act16 = (const uint4 *)act_i8;
    const uint32_t n_pairs = n_seeds >> 1u;

    int32_t acc = 0;
    for (uint32_t p = lane; p < n_pairs; p += 32u) {
        const uint32_t pair = srow2[p];
        const uint4 av = act16[p];
        uint32_t w0, w1, w2, w3;
        d_sioq_prq_decode_8_i8_packed((uint16_t)(pair & 0xFFFFu), w0, w1);
        d_sioq_prq_decode_8_i8_packed((uint16_t)(pair >> 16u),    w2, w3);
        acc = d_sdot4(av.x, w0, acc);
        acc = d_sdot4(av.y, w1, acc);
        acc = d_sdot4(av.z, w2, acc);
        acc = d_sdot4(av.w, w3, acc);
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down(acc, off, 32);
    }
    if (lane == 0u) {
        out_y[n] = ((float)acc * act_scale[0]) * d_f16_bits_to_f32(row_scales_f16[n]);
    }
}

hipError_t sioq_gfx115x_pop25_decode_stripe32(
    const int8_t *act_i8, const float *act_scale, const uint32_t *w_striped,
    const uint16_t *hi_super_f16, const uint8_t *sub_u4_g128,
    float *out_y, uint32_t N, uint32_t K, hipStream_t stream) {
    if (!act_i8 || !act_scale || !w_striped || !hi_super_f16 || !out_y || N == 0u || (K & 127u) != 0u)
        return hipErrorInvalidValue;
    dim3 grid((N + 31u) / 32u);
    if (sub_u4_g128) {
        hipLaunchKernelGGL((k_sioq_trellis_decode_2b_stripe32_t<false, true>), grid, 256, 0, stream,
                           act_i8, act_scale, w_striped, hi_super_f16, sub_u4_g128, out_y, N, K);
    } else {
        hipLaunchKernelGGL((k_sioq_trellis_decode_2b_stripe32_t<false, false>), grid, 256, 0, stream,
                           act_i8, act_scale, w_striped, hi_super_f16, NULL, out_y, N, K);
    }
    return hipGetLastError();
}

hipError_t sioq_gfx115x_cpt_i8_decode_2b_stripe32(
    const int8_t *act_i8, const float *act_scale, const uint32_t *w_striped,
    const uint16_t *hi_super_f16, const uint8_t *sub_u4_g128,
    float *out_y, uint32_t N, uint32_t K, hipStream_t stream) {
    if (!act_i8 || !act_scale || !w_striped || !hi_super_f16 || !out_y || N == 0u || (K & 127u) != 0u)
        return hipErrorInvalidValue;
    dim3 grid((N + 31u) / 32u);
    if (sub_u4_g128) {
        hipLaunchKernelGGL((k_sioq_trellis_decode_2b_stripe32_t<true, true>), grid, 256, 0, stream,
                           act_i8, act_scale, w_striped, hi_super_f16, sub_u4_g128, out_y, N, K);
    } else {
        hipLaunchKernelGGL((k_sioq_trellis_decode_2b_stripe32_t<true, false>), grid, 256, 0, stream,
                           act_i8, act_scale, w_striped, hi_super_f16, NULL, out_y, N, K);
    }
    return hipGetLastError();
}

hipError_t sioq_gfx115x_prq_i8_decode(
    const int8_t *act_i8, const float *act_scale, const uint16_t *w_seeds,
    const uint16_t *row_scales_f16, float *out_y, uint32_t N, uint32_t K, hipStream_t stream) {
    if (!act_i8 || !act_scale || !w_seeds || !row_scales_f16 || !out_y || N == 0u || (K & 15u) != 0u)
        return hipErrorInvalidValue;
    dim3 grid((N + 3u) / 4u);
    hipLaunchKernelGGL(k_sioq_prq_i8_decode, grid, 128, 0, stream,
                       act_i8, act_scale, w_seeds, row_scales_f16, out_y, N, K);
    return hipGetLastError();
}

/* =========================================================================
 * SiOQ v0.9.6 (W7.1): Wave32 Warp-Indexed Lossless L0_BF16_TOP3 GEMV (0-bit BF16)
 * ========================================================================= */

__global__ void __launch_bounds__(128) k_sioq_l0_bf16_top3_gemv(
    const float   *__restrict__ x_f32,
    const uint8_t *__restrict__ raw_sm,
    const uint8_t *__restrict__ exp_stream,
    float         *__restrict__ out_y,
    uint32_t N, uint32_t K) {
    const uint32_t wave_id = threadIdx.x >> 5u;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t n = blockIdx.x * 4u + wave_id;
    if (n >= N) return;
    const uint32_t nb = K >> 7u;
    const size_t n_tiles = (size_t)N * nb;
    const uint32_t top3_pack = (uint32_t)exp_stream[0]
                             | ((uint32_t)exp_stream[1] << 8u)
                             | ((uint32_t)exp_stream[2] << 16u);
    const uint32_t *off_ptr  = (const uint32_t *)(exp_stream + 8u);
    const uint8_t  *code_ptr = exp_stream + 8u + (n_tiles + 1u) * 4u;
    const uint8_t  *esc_ptr  = code_ptr + n_tiles * 32u;

    const uint32_t tile_in_w = lane >> 3u;
    const uint32_t sub_lane  = lane & 7u;

    float acc = 0.0f;
    for (uint32_t kb0 = 0u; kb0 < nb; kb0 += 4u) {
        const uint32_t kb = kb0 + tile_in_w;
        uint32_t my_cnt = 0u;
        uint32_t e0 = 0u, c2_16 = 0u, is3_16 = 0u;
        uint4 sm16 = make_uint4(0u, 0u, 0u, 0u);
        if (kb < nb) {
            const size_t t = (size_t)n * nb + kb;
            e0    = off_ptr[t];
            c2_16 = *(const uint32_t *)(code_ptr + t * 32u + sub_lane * 4u);
            sm16  = *(const uint4 *)(raw_sm + t * 128u + sub_lane * 16u);
            is3_16 = (c2_16 & (c2_16 >> 1u)) & 0x55555555u;
            my_cnt = (uint32_t)__popc(is3_16);
        }
        uint32_t sc = my_cnt;
        uint32_t v1 = __shfl_up(sc, 1, 32); if (sub_lane >= 1u) sc += v1;
        uint32_t v2 = __shfl_up(sc, 2, 32); if (sub_lane >= 2u) sc += v2;
        uint32_t v4 = __shfl_up(sc, 4, 32); if (sub_lane >= 4u) sc += v4;
        if (kb < nb) {
            uint32_t esc_idx = e0 + (sc - my_cnt);
            const float4 *xp = (const float4 *)(x_f32 + (size_t)kb * 128u + sub_lane * 16u);
            const uint32_t sm_w[4] = { sm16.x, sm16.y, sm16.z, sm16.w };
            #pragma unroll
            for (uint32_t g = 0u; g < 4u; ++g) {
                const float4 xv = xp[g];
                const uint32_t sm4 = sm_w[g];
                const uint32_t c8  = (c2_16 >> (g * 8u)) & 0xFFu;
                const uint32_t c0 = (c8 >> 0u) & 3u, c1 = (c8 >> 2u) & 3u, c2v = (c8 >> 4u) & 3u, c3 = (c8 >> 6u) & 3u;
                uint32_t ex0 = (top3_pack >> (c0  * 8u)) & 0xFFu;
                uint32_t ex1 = (top3_pack >> (c1  * 8u)) & 0xFFu;
                uint32_t ex2 = (top3_pack >> (c2v * 8u)) & 0xFFu;
                uint32_t ex3 = (top3_pack >> (c3  * 8u)) & 0xFFu;
                if ((is3_16 >> (g * 8u)) & 0x55u) {
                    if (c0  == 3u) ex0 = (uint32_t)esc_ptr[esc_idx++];
                    if (c1  == 3u) ex1 = (uint32_t)esc_ptr[esc_idx++];
                    if (c2v == 3u) ex2 = (uint32_t)esc_ptr[esc_idx++];
                    if (c3  == 3u) ex3 = (uint32_t)esc_ptr[esc_idx++];
                }
                const uint32_t sm0 = (sm4 >>  0u) & 0xFFu;
                const uint32_t sm1 = (sm4 >>  8u) & 0xFFu;
                const uint32_t sm2 = (sm4 >> 16u) & 0xFFu;
                const uint32_t sm3 = (sm4 >> 24u) & 0xFFu;
                acc = fmaf(xv.x, __uint_as_float(((sm0 & 0x80u) << 24u) | (ex0 << 23u) | ((sm0 & 0x7Fu) << 16u)), acc);
                acc = fmaf(xv.y, __uint_as_float(((sm1 & 0x80u) << 24u) | (ex1 << 23u) | ((sm1 & 0x7Fu) << 16u)), acc);
                acc = fmaf(xv.z, __uint_as_float(((sm2 & 0x80u) << 24u) | (ex2 << 23u) | ((sm2 & 0x7Fu) << 16u)), acc);
                acc = fmaf(xv.w, __uint_as_float(((sm3 & 0x80u) << 24u) | (ex3 << 23u) | ((sm3 & 0x7Fu) << 16u)), acc);
            }
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down(acc, off, 32);
    }
    if (lane == 0u) out_y[n] = acc;
}

hipError_t sioq_gfx115x_l0_bf16_top3_gemv(
    const float *x_f32, const uint8_t *raw_sm, const uint8_t *exp_stream,
    float *out_y, uint32_t N, uint32_t K, hipStream_t stream) {
    if (!x_f32 || !raw_sm || !exp_stream || !out_y || N == 0u || (K & 127u) != 0u)
        return hipErrorInvalidValue;
    dim3 grid((N + 3u) / 4u);
    hipLaunchKernelGGL(k_sioq_l0_bf16_top3_gemv, grid, 128, 0, stream,
                       x_f32, raw_sm, exp_stream, out_y, N, K);
    return hipGetLastError();
}

/* =========================================================================
 * v0.9.7 (W3): Multi-Rate Byte-Aligned CPT-I8 Stripe32 Decode (0-ULP)
 *   Native sioq_stripe_pack_32x128 for rate_q4 in {8,9,10,11,12,13,14,16}.
 *   scale_mode: 1=TILE128_FP16, 11=HI_ROW_F16, 16=G128_F16, 17=ROW_U4_G128.
 * ========================================================================= */
template <uint32_t NW>
__device__ __forceinline__ void d_sioq_hip_load_stripe_words(
    const uint32_t *__restrict__ sg_ptr, uint32_t lane, uint32_t (&w)[NW]) {
    uint32_t off = 0u;
    #pragma unroll
    for (uint32_t s = 0u; s < NW / 4u; ++s) {
        const uint4 v = *(const uint4 *)(sg_ptr + off + lane * 4u);
        w[s * 4u + 0u] = v.x; w[s * 4u + 1u] = v.y;
        w[s * 4u + 2u] = v.z; w[s * 4u + 3u] = v.w;
        off += 128u;
    }
    if constexpr ((NW & 2u) != 0u) {
        const uint2 v = *(const uint2 *)(sg_ptr + off + lane * 2u);
        w[(NW & ~3u) + 0u] = v.x; w[(NW & ~3u) + 1u] = v.y;
        off += 64u;
    }
    if constexpr ((NW & 1u) != 0u) {
        w[NW - 1u] = sg_ptr[off + lane];
    }
}

template <uint32_t NW, uint32_t P0, uint32_t P1, uint32_t P2, uint32_t P3>
__global__ void __launch_bounds__(256) k_sioq_cpt_i8_decode_stripe32_mr(
    const int8_t   *__restrict__ act_i8,
    const float    *__restrict__ act_scale,
    const uint32_t *__restrict__ w_striped,
    const uint8_t  *__restrict__ w_scales_raw,
    float          *__restrict__ out_y,
    uint32_t N, uint32_t K, uint32_t scale_mode) {
    const uint32_t sg_row = blockIdx.x;
    const uint32_t wave_id = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n = sg_row * 32u + lane;
    const uint32_t nb = K >> 7u;
    constexpr uint32_t SG_WORDS = NW * 32u;
    constexpr uint32_t TOTAL_BITS = NW * 32u;
    constexpr uint32_t STEP4 = P0 + P1 + P2 + P3;
    constexpr uint32_t P[4] = { P0, P1, P2, P3 };
    const uint32_t *sg_base = w_striped + (size_t)sg_row * nb * SG_WORDS;
    const uint16_t *h_base = (const uint16_t *)w_scales_raw;
    const uint8_t  *sub_u4 = w_scales_raw + (size_t)N * 2u;
    const size_t sub_row_bytes = (size_t)((nb + 1u) >> 1u);

    int32_t i_acc = 0;
    int64_t u4_acc = 0;
    float   f_acc = 0.0f;

    for (uint32_t b = wave_id; b < nb; b += 8u) {
        uint32_t w[NW];
        d_sioq_hip_load_stripe_words<NW>(sg_base + (size_t)b * SG_WORDS, lane, w);
        const uint32_t *ab4 = (const uint32_t *)(act_i8 + (size_t)b * 128u);
        int32_t blk_acc = 0;

        #pragma unroll
        for (uint32_t g = 0u; g < 32u; ++g) {
            const uint32_t a4 = ab4[g];
            uint32_t base_eb = g * STEP4;
            uint32_t w4 = 0u;
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                base_eb += P[j];
                const uint32_t bp = TOTAL_BITS - base_eb;
                const uint32_t wi = bp >> 5u;
                const uint32_t bo = bp & 31u;
                uint32_t val = w[wi] >> bo;
                if (bo > 16u) {
                    const uint32_t wi1 = (wi + 1u < NW) ? (wi + 1u) : 0u;
                    val |= w[wi1] << (32u - bo);
                }
                const uint32_t wb = (uint8_t)d_sioq_cpt_eval_i8((uint16_t)(val & 0xFFFFu));
                w4 |= wb << (j * 8u);
            }
            blk_acc = d_sdot4(a4, w4, blk_acc);
        }

        if (scale_mode == 11u) {
            i_acc += blk_acc;
        } else if (scale_mode == 17u) {
            if (n < N) {
                const uint8_t by = sub_u4[(size_t)n * sub_row_bytes + (b >> 1u)];
                const uint32_t nib = (b & 1u) ? (by >> 4u) : (by & 0x0Fu);
                u4_acc += (int64_t)blk_acc * (int64_t)(nib + 1u);
            }
        } else if (n < N) {
            const uint16_t sh = (scale_mode == 16u)
                ? h_base[(size_t)n * nb + b]
                : h_base[(size_t)(n >> 7u) * nb + b];
            f_acc += (float)blk_acc * d_f16_bits_to_f32(sh);
        }
    }

    if (scale_mode == 11u) {
        __shared__ int32_t lds32[8][32];
        lds32[wave_id][lane] = i_acc;
        __syncthreads();
        if (wave_id == 0u && n < N) {
            int32_t s = lds32[0][lane] + lds32[1][lane] + lds32[2][lane] + lds32[3][lane]
                      + lds32[4][lane] + lds32[5][lane] + lds32[6][lane] + lds32[7][lane];
            out_y[n] = ((float)s * act_scale[0]) * d_f16_bits_to_f32(h_base[n]);
        }
    } else if (scale_mode == 17u) {
        __shared__ int64_t lds64[8][32];
        lds64[wave_id][lane] = u4_acc;
        __syncthreads();
        if (wave_id == 0u && n < N) {
            int64_t s = lds64[0][lane] + lds64[1][lane] + lds64[2][lane] + lds64[3][lane]
                      + lds64[4][lane] + lds64[5][lane] + lds64[6][lane] + lds64[7][lane];
            out_y[n] = ((float)s * act_scale[0]) * (d_f16_bits_to_f32(h_base[n]) * 0.0625f);
        }
    } else {
        __shared__ float ldsf[8][32];
        ldsf[wave_id][lane] = f_acc;
        __syncthreads();
        if (wave_id == 0u && n < N) {
            float s = ((ldsf[0][lane] + ldsf[1][lane]) + (ldsf[2][lane] + ldsf[3][lane]))
                    + ((ldsf[4][lane] + ldsf[5][lane]) + (ldsf[6][lane] + ldsf[7][lane]));
            out_y[n] = s * act_scale[0];
        }
    }
}

hipError_t sioq_gfx115x_cpt_i8_decode_stripe32_rate(
    const int8_t *act_i8, const float *act_scale, const uint32_t *w_striped,
    const uint8_t *w_scales_raw, float *out_y, uint32_t N, uint32_t K,
    uint32_t rate_q4, uint32_t scale_mode, hipStream_t stream) {
    if (!act_i8 || !act_scale || !w_striped || !w_scales_raw || !out_y || N == 0u || (K & 127u) != 0u)
        return hipErrorInvalidValue;
    dim3 grid((N + 31u) / 32u);
    switch (rate_q4) {
        case  8u: hipLaunchKernelGGL((k_sioq_cpt_i8_decode_stripe32_mr< 8u, 2u, 2u, 2u, 2u>), grid, 256, 0, stream, act_i8, act_scale, w_striped, w_scales_raw, out_y, N, K, scale_mode); break;
        case  9u: hipLaunchKernelGGL((k_sioq_cpt_i8_decode_stripe32_mr< 9u, 2u, 2u, 2u, 3u>), grid, 256, 0, stream, act_i8, act_scale, w_striped, w_scales_raw, out_y, N, K, scale_mode); break;
        case 10u: hipLaunchKernelGGL((k_sioq_cpt_i8_decode_stripe32_mr<10u, 2u, 3u, 2u, 3u>), grid, 256, 0, stream, act_i8, act_scale, w_striped, w_scales_raw, out_y, N, K, scale_mode); break;
        case 11u: hipLaunchKernelGGL((k_sioq_cpt_i8_decode_stripe32_mr<11u, 2u, 3u, 3u, 3u>), grid, 256, 0, stream, act_i8, act_scale, w_striped, w_scales_raw, out_y, N, K, scale_mode); break;
        case 12u: hipLaunchKernelGGL((k_sioq_cpt_i8_decode_stripe32_mr<12u, 3u, 3u, 3u, 3u>), grid, 256, 0, stream, act_i8, act_scale, w_striped, w_scales_raw, out_y, N, K, scale_mode); break;
        case 13u: hipLaunchKernelGGL((k_sioq_cpt_i8_decode_stripe32_mr<13u, 3u, 3u, 3u, 4u>), grid, 256, 0, stream, act_i8, act_scale, w_striped, w_scales_raw, out_y, N, K, scale_mode); break;
        case 14u: hipLaunchKernelGGL((k_sioq_cpt_i8_decode_stripe32_mr<14u, 3u, 4u, 3u, 4u>), grid, 256, 0, stream, act_i8, act_scale, w_striped, w_scales_raw, out_y, N, K, scale_mode); break;
        case 16u: hipLaunchKernelGGL((k_sioq_cpt_i8_decode_stripe32_mr<16u, 4u, 4u, 4u, 4u>), grid, 256, 0, stream, act_i8, act_scale, w_striped, w_scales_raw, out_y, N, K, scale_mode); break;
        default: return hipErrorInvalidValue;
    }
    return hipGetLastError();
}

/* =========================================================================
 * SiOQ v0.9.7 CVQ W4: Activation-Folded Sparse ReLU^2 down_proj Row-Compacting
 *                     CPT-I8 Trellis Kernel (HIP gfx115x, d_sdot4, 0-ULP)
 * ========================================================================= */
template <uint32_t NW, uint32_t P0, uint32_t P1, uint32_t P2, uint32_t P3>
__global__ void __launch_bounds__(128) k_sioq_cpt_i8_sparse_down_gfx115x(
    const float    *__restrict__ pre_act,
    const uint32_t *__restrict__ w_codes,
    const uint16_t *__restrict__ neuron_scale_f16,
    float          *__restrict__ out_y,
    uint32_t M, uint32_t inter, uint32_t hidden, uint32_t flags) {
    const uint32_t kb = blockIdx.x;
    const uint32_t m  = blockIdx.y;
    const uint32_t nb = hidden >> 7u;
    if (m >= M || kb >= nb) return;

    const uint32_t t = threadIdx.x;
    const bool row_contig  = (flags & 1u) != 0u;
    const bool apply_relu2 = (flags & 2u) != 0u;
    constexpr uint32_t TOTAL_BITS = NW * 32u;
    constexpr uint32_t STEP4 = P0 + P1 + P2 + P3;
    constexpr uint32_t P[4] = { P0, P1, P2, P3 };
    constexpr uint32_t SG_WORDS = NW * 32u;

    __shared__ float    lds_max[128];
    __shared__ uint32_t lds_act_idx[160];
    __shared__ int8_t   lds_act_q[160];
    __shared__ uint32_t lds_w_cnt[4];
    __shared__ int8_t   lds_w_T[128][32];
    __shared__ int8_t   lds_aq_tile[32];

    const float *xrow = pre_act + (size_t)m * inter;

    float local_max = 0.0f;
    for (uint32_t i = t; i < inter; i += 128u) {
        const float raw = xrow[i];
        if (raw > 0.0f) {
            const float av = apply_relu2 ? (raw * raw) : raw;
            if (av > 0.0f) {
                const float v = fabsf(av * d_f16_bits_to_f32(neuron_scale_f16[i]));
                if (v > local_max) local_max = v;
            }
        }
    }
    lds_max[t] = local_max;
    __syncthreads();
    for (uint32_t stride = 64u; stride > 0u; stride >>= 1u) {
        if (t < stride && lds_max[t + stride] > lds_max[t]) {
            lds_max[t] = lds_max[t + stride];
        }
        __syncthreads();
    }
    const float amax = lds_max[0];
    if (!(amax > 1e-12f)) {
        out_y[(size_t)m * hidden + kb * 128u + t] = 0.0f;
        return;
    }

    const float a_scale = amax / 127.0f;
    const float inv_sc  = 127.0f / amax;
    int32_t acc_i32 = 0;

    /* 128-thread parallel wave-ballot prefix-sum compaction (deterministic ascending order) */
    const uint32_t w_sz   = (uint32_t)warpSize;
    const uint32_t w_id   = t / w_sz;
    const uint32_t w_lane = t % w_sz;
    const uint32_t n_w    = 128u / w_sz;
    uint32_t cursor = 0u;
    uint32_t n_pend = 0u;
    while (cursor < inter || n_pend > 0u) {
        while (n_pend < 32u && cursor < inter) {
            const uint32_t i = cursor + t;
            bool is_act = false;
            int8_t qv = 0;
            if (i < inter) {
                const float raw = xrow[i];
                if (raw > 0.0f) {
                    const float av = apply_relu2 ? (raw * raw) : raw;
                    if (av > 0.0f) {
                        is_act = true;
                        const float v = av * d_f16_bits_to_f32(neuron_scale_f16[i]);
                        int q = (int)rintf(v * inv_sc);
                        if (q > 127) q = 127;
                        if (q < -127) q = -127;
                        qv = (int8_t)q;
                    }
                }
            }
            const uint64_t mask = __ballot(is_act);
            const uint64_t lower = (w_lane == 0u) ? 0ULL : ((1ULL << w_lane) - 1ULL);
            const uint32_t lane_off = (uint32_t)__popcll(mask & lower);
            const uint32_t w_tot    = (uint32_t)__popcll(mask);
            if (w_lane == 0u) lds_w_cnt[w_id] = w_tot;
            __syncthreads();
            uint32_t w_base = 0u;
            uint32_t chunk_tot = 0u;
            for (uint32_t w = 0u; w < n_w; ++w) {
                if (w < w_id) w_base += lds_w_cnt[w];
                chunk_tot += lds_w_cnt[w];
            }
            if (is_act) {
                const uint32_t dst = n_pend + w_base + lane_off;
                lds_act_idx[dst] = i;
                lds_act_q[dst]   = qv;
            }
            n_pend += chunk_tot;
            cursor += 128u;
            __syncthreads();
        }
        if (n_pend == 0u) break;

        uint32_t consumed = 0u;
        while (consumed < n_pend && (n_pend - consumed >= 32u || cursor >= inter)) {
            const uint32_t n_buf = ((n_pend - consumed) < 32u) ? (n_pend - consumed) : 32u;
            if (t < 32u) lds_aq_tile[t] = (t < n_buf) ? lds_act_q[consumed + t] : 0;

            const uint32_t u_row = t >> 2u;
            const uint32_t q_blk = t & 3u;
            if (u_row < n_buf) {
                const uint32_t row = lds_act_idx[consumed + u_row];
                uint32_t w[NW];
                if (row_contig) {
                    const uint32_t *rp = w_codes + ((size_t)row * nb + kb) * NW;
                    #pragma unroll
                    for (uint32_t k = 0u; k < NW; ++k) w[k] = rp[k];
                } else {
                    const uint32_t sg_row = row >> 5u;
                    const uint32_t st_lane = row & 31u;
                    d_sioq_hip_load_stripe_words<NW>(w_codes + ((size_t)sg_row * nb + kb) * SG_WORDS, st_lane, w);
                }
                const uint32_t g0 = q_blk * 8u;
                #pragma unroll
                for (uint32_t gd = 0u; gd < 8u; ++gd) {
                    uint32_t base_eb = (g0 + gd) * STEP4;
                    const uint32_t h0 = (g0 + gd) * 4u;
                    #pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        base_eb += P[j];
                        const uint32_t bp = TOTAL_BITS - base_eb;
                        const uint32_t wi = bp >> 5u;
                        const uint32_t bo = bp & 31u;
                        uint32_t val = w[wi] >> bo;
                        if (bo > 16u) {
                            const uint32_t wi1 = (wi + 1u < NW) ? (wi + 1u) : 0u;
                            val |= w[wi1] << (32u - bo);
                        }
                        lds_w_T[h0 + j][u_row] = d_sioq_cpt_eval_i8((uint16_t)(val & 0xFFFFu));
                    }
                }
            } else {
                const uint32_t h0 = q_blk * 32u;
                #pragma unroll
                for (uint32_t j = 0u; j < 32u; ++j) lds_w_T[h0 + j][u_row] = 0;
            }
            __syncthreads();

            const uint32_t *aq4 = (const uint32_t *)lds_aq_tile;
            const uint32_t *wq4 = (const uint32_t *)lds_w_T[t];
            #pragma unroll
            for (uint32_t g = 0u; g < 8u; ++g) {
                acc_i32 = d_sdot4(aq4[g], wq4[g], acc_i32);
            }
            __syncthreads();
            consumed += n_buf;
        }
        const uint32_t rem = n_pend - consumed;
        if (rem > 0u) {
            if (t < rem) {
                lds_act_idx[t] = lds_act_idx[consumed + t];
                lds_act_q[t]   = lds_act_q[consumed + t];
            }
            __syncthreads();
        }
        n_pend = rem;
    }

    out_y[(size_t)m * hidden + kb * 128u + t] = (float)acc_i32 * a_scale;
}

hipError_t sioq_gfx115x_cpt_i8_sparse_down(
    const float *pre_act, const uint32_t *w_codes, const uint16_t *neuron_scale_f16,
    float *out_y, uint32_t M, uint32_t inter, uint32_t hidden,
    uint32_t rate_q4, uint32_t flags, hipStream_t stream) {
    if (!pre_act || !w_codes || !neuron_scale_f16 || !out_y || M == 0u || inter == 0u || (hidden & 127u) != 0u)
        return hipErrorInvalidValue;
    if ((flags & 1u) == 0u && (inter & 31u) != 0u)
        return hipErrorInvalidValue;
    dim3 grid(hidden >> 7u, M);
    switch (rate_q4) {
        case  8u: hipLaunchKernelGGL((k_sioq_cpt_i8_sparse_down_gfx115x< 8u, 2u, 2u, 2u, 2u>), grid, 128, 0, stream, pre_act, w_codes, neuron_scale_f16, out_y, M, inter, hidden, flags); break;
        case  9u: hipLaunchKernelGGL((k_sioq_cpt_i8_sparse_down_gfx115x< 9u, 2u, 2u, 2u, 3u>), grid, 128, 0, stream, pre_act, w_codes, neuron_scale_f16, out_y, M, inter, hidden, flags); break;
        case 10u: hipLaunchKernelGGL((k_sioq_cpt_i8_sparse_down_gfx115x<10u, 2u, 3u, 2u, 3u>), grid, 128, 0, stream, pre_act, w_codes, neuron_scale_f16, out_y, M, inter, hidden, flags); break;
        case 11u: hipLaunchKernelGGL((k_sioq_cpt_i8_sparse_down_gfx115x<11u, 2u, 3u, 3u, 3u>), grid, 128, 0, stream, pre_act, w_codes, neuron_scale_f16, out_y, M, inter, hidden, flags); break;
        case 12u: hipLaunchKernelGGL((k_sioq_cpt_i8_sparse_down_gfx115x<12u, 3u, 3u, 3u, 3u>), grid, 128, 0, stream, pre_act, w_codes, neuron_scale_f16, out_y, M, inter, hidden, flags); break;
        case 13u: hipLaunchKernelGGL((k_sioq_cpt_i8_sparse_down_gfx115x<13u, 3u, 3u, 3u, 4u>), grid, 128, 0, stream, pre_act, w_codes, neuron_scale_f16, out_y, M, inter, hidden, flags); break;
        case 14u: hipLaunchKernelGGL((k_sioq_cpt_i8_sparse_down_gfx115x<14u, 3u, 4u, 3u, 4u>), grid, 128, 0, stream, pre_act, w_codes, neuron_scale_f16, out_y, M, inter, hidden, flags); break;
        case 16u: hipLaunchKernelGGL((k_sioq_cpt_i8_sparse_down_gfx115x<16u, 4u, 4u, 4u, 4u>), grid, 128, 0, stream, pre_act, w_codes, neuron_scale_f16, out_y, M, inter, hidden, flags); break;
        default: return hipErrorInvalidValue;
    }
    return hipGetLastError();
}
