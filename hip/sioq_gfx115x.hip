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

/* =========================================================================
 * KERNEL 3: sioq_gfx115x_syav_iu8_wmma
 * Direct-INT8 SyAv t3 (3.0 bpw, 16x16 tiles) -> sdot4 decode & iu8 WMMA prefill
 * Exact 0-ULP parity vs sioq_u8_trellis_gemm_a8_ref(SIOQ_U8_CODE_T3, ...)!
 * ========================================================================= */

__device__ __forceinline__ uint32_t d_syav_t3_step_i8x4(const uint32_t *tw, uint32_t step) {
    static constexpr uint32_t kSyAv[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
    const uint32_t end_bit = (step + 1u) * 12u;
    const uint32_t start   = (end_bit + 768u - 32u) % 768u;
    const uint32_t w0      = start >> 5u;
    const uint32_t boff    = start & 31u;
    const uint32_t w1      = (w0 + 1u == 24u) ? 0u : (w0 + 1u);
    const uint32_t x       = (boff == 0u) ? tw[w0] : ((tw[w0] << boff) | (tw[w1] >> (32u - boff)));
    const uint32_t r1      = x * kSyAv[step & 3u];
    const uint32_t m       = r1 & 0x87878787u;
    const uint32_t q4      = (m + (m << 4u)) + r1;
    return q4 ^ 0x80808080u;
}

__device__ __forceinline__ int32_t d_sdot4(uint32_t a4, uint32_t b4, int32_t acc) {
    /* RDNA 3 / 3.5 (gfx1151) native v_dot4_i32_iu8 (signed x signed) */
    return __builtin_amdgcn_sudot4(true, (int)a4, true, (int)b4, acc, false);
}

template <int MAX_M>
__global__ void __launch_bounds__(64) k_syav_t3_decode_sdot4(
    const int8_t   *__restrict__ A_i8,
    const float    *__restrict__ act_row_scales,
    const int32_t  *__restrict__ act_row_sums,
    const uint32_t *__restrict__ W_tiles,
    const uint16_t *__restrict__ w_row_scales_f16,
    float           unit,
    float          *__restrict__ Out,
    uint32_t M, uint32_t N, uint32_t K) {
    const uint32_t ti = blockIdx.x;
    const uint32_t tid = threadIdx.x; /* 0..63 -> 2 Wave32s */
    const uint32_t rr = tid >> 2u;    /* 0..15 */
    const uint32_t cg = tid & 3u;     /* 0..3 */
    const uint32_t n  = ti * 16u + rr;
    if (ti * 16u >= N) return;

    const uint32_t n_tiles_k = K >> 4u;
    const uint32_t *tile_row_base = W_tiles + (size_t)ti * n_tiles_k * 24u;

    __shared__ uint32_t smTW[24];

    int32_t acc_s[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc_s[m] = 0;

    for (uint32_t tj = 0u; tj < n_tiles_k; ++tj) {
        if (tid < 24u) smTW[tid] = tile_row_base[(size_t)tj * 24u + tid];
        __syncthreads();

        const uint32_t qs4 = d_syav_t3_step_i8x4(smTW, tid);
        const uint32_t k_off = tj * 16u + cg * 4u;
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if ((uint32_t)m < M) {
                const uint32_t a4 = *(const uint32_t *)(A_i8 + (size_t)m * K + k_off);
                acc_s[m] = d_sdot4(a4, qs4, acc_s[m]);
            }
        }
        __syncthreads();
    }

    const float c_shift = (float)(32768 - 32347) * (1.0f / 256.0f);
    const float w_sc = (n < N) ? d_f16_bits_to_f32(w_row_scales_f16[n]) : 0.0f;

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if ((uint32_t)m < M) {
            int32_t s = acc_s[m];
            s += __shfl_down(s, 2, 32);
            s += __shfl_down(s, 1, 32);
            if (cg == 0u && n < N) {
                const float centered = (float)s + c_shift * (float)act_row_sums[m];
                Out[(size_t)m * N + n] = ((centered * act_row_scales[m]) * unit) * w_sc;
            }
        }
    }
}

/* Prefill SyAv t3 GEMM (M > 16): BM=64 x BN=64 x BK=64 feeding native RDNA 3.5
 * v_wmma_i32_16x16x16_iu8_w32! Exact int32 accumulation -> 0-ULP parity vs CPU ref! */
__global__ void __launch_bounds__(128) k_syav_t3_prefill_iu8_wmma(
    const int8_t   *__restrict__ A_i8,
    const float    *__restrict__ act_row_scales,
    const int32_t  *__restrict__ act_row_sums,
    const uint32_t *__restrict__ W_tiles,
    const uint16_t *__restrict__ w_row_scales_f16,
    float           unit,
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

    __shared__ int8_t   smA[BM][BK];
    __shared__ int8_t   smW[BN][BK];
    __shared__ uint32_t smTW[16][24];

    i32x8 iacc[2][2];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni)
            iacc[mi][ni] = {0, 0, 0, 0, 0, 0, 0, 0};

    const uint32_t n_tiles_k = K >> 4u;
    const uint32_t ti_base   = bn >> 4u;

    for (uint32_t k0 = 0u; k0 < K; k0 += BK) {
        const uint32_t tj_base = k0 >> 4u;

        /* 1. Cooperative load A [64][64] (2 x uint4 per thread) */
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t idx16 = tid + i * 128u;
            const uint32_t r = idx16 >> 2u;
            const uint32_t c = (idx16 & 3u) << 4u;
            if (bm + r < M) {
                *(uint4 *)&smA[r][c] = *(const uint4 *)(A_i8 + (size_t)(bm + r) * K + k0 + c);
            } else {
                *(uint4 *)&smA[r][c] = make_uint4(0, 0, 0, 0);
            }
        }

        /* 2. Cooperative load 16 SyAv tiles (384 uint32 = 3 per thread) */
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            const uint32_t widx = tid + i * 128u;
            const uint32_t t_local = widx / 24u;
            const uint32_t w_in_t  = widx % 24u;
            const uint32_t ti = ti_base + (t_local >> 2u);
            const uint32_t tj = tj_base + (t_local & 3u);
            if (ti * 16u < N) {
                smTW[t_local][w_in_t] = W_tiles[((size_t)ti * n_tiles_k + tj) * 24u + w_in_t];
            } else {
                smTW[t_local][w_in_t] = 0u;
            }
        }
        __syncthreads();

        /* 3. Decode all 16 SyAv tiles -> smW [64][64] signed int8 */
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t sidx    = tid + i * 128u;
            const uint32_t t_local = sidx >> 6u;
            const uint32_t step    = sidx & 63u;
            const uint32_t r = (t_local >> 2u) * 16u + (step >> 2u);
            const uint32_t c = (t_local & 3u) * 16u + (step & 3u) * 4u;
            *(uint32_t *)&smW[r][c] = d_syav_t3_step_i8x4(smTW[t_local], step);
        }
        __syncthreads();

        /* 4. 4 K=16 stages of native v_wmma_i32_16x16x16_iu8_w32! */
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const uint32_t k_sub = ks * 16u;
            i32x4 a_frag[2], b_frag[2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint32_t m_row = wave_m + mi * 16u + lane16;
                const uint4 v = *(const uint4 *)&smA[m_row][k_sub];
                a_frag[mi] = {(int)v.x, (int)v.y, (int)v.z, (int)v.w};
            }
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const uint32_t n_row = wave_n + ni * 16u + lane16;
                const uint4 v = *(const uint4 *)&smW[n_row][k_sub];
                b_frag[ni] = {(int)v.x, (int)v.y, (int)v.z, (int)v.w};
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    iacc[mi][ni] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                        true, a_frag[mi], true, b_frag[ni], iacc[mi][ni], false);
                }
            }
        }
        __syncthreads();
    }

    const float c_shift = (float)(32768 - 32347) * (1.0f / 256.0f);
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const uint32_t col = bn + wave_n + ni * 16u + lane16;
        if (col >= N) continue;
        const float w_sc = d_f16_bits_to_f32(w_row_scales_f16[col]);
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t row = bm + wave_m + mi * 16u + (uint32_t)(2 * i) + half_w;
                if (row < M) {
                    const float centered = (float)iacc[mi][ni][i] + c_shift * (float)act_row_sums[row];
                    Out[(size_t)row * N + col] = ((centered * act_row_scales[row]) * unit) * w_sc;
                }
            }
        }
    }
}

hipError_t sioq_gfx115x_syav_iu8_wmma(
    const int8_t   *A_i8,
    const float    *act_row_scales,
    const int32_t  *act_row_sums,
    const uint32_t *W_tiles,
    const uint16_t *w_row_scales_f16,
    float           unit,
    float          *Out,
    uint32_t        M,
    uint32_t        N,
    uint32_t        K,
    hipStream_t     stream) {
    if (!A_i8 || !act_row_scales || !act_row_sums || !W_tiles || !w_row_scales_f16 || !Out ||
        M == 0u || (N & 15u) != 0u || (K & 15u) != 0u) {
        return hipErrorInvalidValue;
    }
    if (M == 1u) {
        dim3 grid(N >> 4u);
        hipLaunchKernelGGL(k_syav_t3_decode_sdot4<1>, grid, 64, 0, stream,
                           A_i8, act_row_scales, act_row_sums, W_tiles, w_row_scales_f16, unit, Out, M, N, K);
    } else if (M <= 8u) {
        dim3 grid(N >> 4u);
        hipLaunchKernelGGL(k_syav_t3_decode_sdot4<8>, grid, 64, 0, stream,
                           A_i8, act_row_scales, act_row_sums, W_tiles, w_row_scales_f16, unit, Out, M, N, K);
    } else if (M <= 16u) {
        dim3 grid(N >> 4u);
        hipLaunchKernelGGL(k_syav_t3_decode_sdot4<16>, grid, 64, 0, stream,
                           A_i8, act_row_scales, act_row_sums, W_tiles, w_row_scales_f16, unit, Out, M, N, K);
    } else {
        if ((K & 63u) != 0u) return hipErrorInvalidValue;
        dim3 grid((N + 63u) / 64u, (M + 63u) / 64u);
        hipLaunchKernelGGL(k_syav_t3_prefill_iu8_wmma, grid, 128, 0, stream,
                           A_i8, act_row_scales, act_row_sums, W_tiles, w_row_scales_f16, unit, Out, M, N, K);
    }
    return hipGetLastError();
}

/* =========================================================================
 * KERNEL 4: sioq_gfx115x_nvfp4_swar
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

__global__ void __launch_bounds__(256) k_sioq_act_rot_hwide_i8_tok(
    const float *__restrict__ X,
    const float *__restrict__ rot_signs,
    int8_t      *__restrict__ act_i8,
    float       *__restrict__ act_scale,
    uint32_t M, uint32_t K, uint32_t rot_width) {
    const uint32_t row = blockIdx.x;
    if (row >= M) return;
    const uint32_t tid = threadIdx.x;
    const float inv_sqrt = rsqrtf((float)rot_width);

    __shared__ float smBuf[4096];
    __shared__ float smMax[8];

    const float *xp = X + (size_t)row * K;
    int8_t *dst = act_i8 + (size_t)row * K;

    float local_max = 0.0f;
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
            const float val = smBuf[i] * inv_sqrt;
            smBuf[i] = val;
            local_max = fmaxf(local_max, fabsf(val));
        }
        __syncthreads();
        if (K == rot_width) break;
    }

    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_down(local_max, off, 32));
    }
    if ((tid & 31u) == 0u) smMax[tid >> 5u] = local_max;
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
                int q = (int)rintf((smBuf[i] * inv_sqrt) * inv_sc);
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

/* Zero-Drain HI8_ROW RDNA 3.5 iu8 WMMA Prefill (BM=64, BN=64, BK=128, 4 waves, 0 mid-K drain!) */
__global__ void __launch_bounds__(128) k_sioq_hi8_prefill_row(
    const int8_t   *__restrict__ act_i8,
    const float    *__restrict__ act_scale,
    const int8_t   *__restrict__ hi_codes,
    const uint16_t *__restrict__ hi_super_f16,
    float          *__restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    constexpr int BM = 64, BN = 64, BK = 128;
    const uint32_t bm = blockIdx.y * BM;
    const uint32_t bn = blockIdx.x * BN;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const uint32_t lane16  = lane & 15u;
    const uint32_t half_w  = lane >> 4u;
    const uint32_t wave_m  = (wave_id >> 1u) * 32u;
    const uint32_t wave_n  = (wave_id & 1u) * 32u;

    __shared__ int8_t smA[BM][BK];
    __shared__ int8_t smW[BN][BK];

    i32x8 iacc[2][2];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni)
            iacc[mi][ni] = {0, 0, 0, 0, 0, 0, 0, 0};

    const uint32_t r_loc = tid >> 1u;
    const uint32_t half_k = tid & 1u;

    for (uint32_t k0 = 0u; k0 < K; k0 += BK) {
        const uint4 *src_a = (const uint4 *)(act_i8 + (size_t)(bm + r_loc) * K + k0 + half_k * 64u);
        const uint4 *src_w = (const uint4 *)(hi_codes + (size_t)(bn + r_loc) * K + k0 + half_k * 64u);
        uint4 *dst_a = (uint4 *)&smA[r_loc][half_k * 64u];
        uint4 *dst_w = (uint4 *)&smW[r_loc][half_k * 64u];
        if (bm + r_loc < M) {
            dst_a[0] = src_a[0]; dst_a[1] = src_a[1]; dst_a[2] = src_a[2]; dst_a[3] = src_a[3];
        } else {
            dst_a[0] = dst_a[1] = dst_a[2] = dst_a[3] = make_uint4(0, 0, 0, 0);
        }
        if (bn + r_loc < N) {
            dst_w[0] = src_w[0]; dst_w[1] = src_w[1]; dst_w[2] = src_w[2]; dst_w[3] = src_w[3];
        } else {
            dst_w[0] = dst_w[1] = dst_w[2] = dst_w[3] = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const uint32_t k_sub = ks * 16u;
            i32x4 a_frag[2], b_frag[2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint4 v = *(const uint4 *)&smA[wave_m + mi * 16u + lane16][k_sub];
                a_frag[mi] = {(int)v.x, (int)v.y, (int)v.z, (int)v.w};
            }
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const uint4 v = *(const uint4 *)&smW[wave_n + ni * 16u + lane16][k_sub];
                b_frag[ni] = {(int)v.x, (int)v.y, (int)v.z, (int)v.w};
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni)
                    iacc[mi][ni] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                        true, a_frag[mi], true, b_frag[ni], iacc[mi][ni], false);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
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
    if (!act_i8 || !act_scale || !hi_codes || !hi_super_f16 || !out_C || M == 0u || N == 0u || (K & 127u) != 0u) {
        return hipErrorInvalidValue;
    }
    dim3 grid((N + 63u) / 64u, (M + 63u) / 64u);
    hipLaunchKernelGGL(k_sioq_hi8_prefill_row, grid, 128, 0, stream,
                       act_i8, act_scale, hi_codes, hi_super_f16, out_C, M, N, K);
    return hipGetLastError();
}

/* Zero-Drain HI4_ROW_U4 RDNA 3.5 iu8 WMMA Prefill (BM=64, BN=64, BK=128, 0 mid-K drain!) */
__global__ void __launch_bounds__(128) k_sioq_hi4_prefill_row(
    const int8_t  *__restrict__ act_i8,
    const float   *__restrict__ act_scale,
    const uint8_t *__restrict__ hi_codes,
    const uint8_t *__restrict__ hi4_scales,
    float         *__restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    constexpr int BM = 64, BN = 64, BK = 128;
    const uint32_t bm = blockIdx.y * BM;
    const uint32_t bn = blockIdx.x * BN;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const uint32_t lane16  = lane & 15u;
    const uint32_t half_w  = lane >> 4u;
    const uint32_t wave_m  = (wave_id >> 1u) * 32u;
    const uint32_t wave_n  = (wave_id & 1u) * 32u;

    __shared__ int8_t smA[BM][BK];
    __shared__ int8_t smW[BN][BK];

    i32x8 iacc[2][2];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni)
            iacc[mi][ni] = {0, 0, 0, 0, 0, 0, 0, 0};

    const uint16_t *hi_super_f16 = (const uint16_t *)hi4_scales;
    const uint8_t  *hi4_sub_u4   = hi4_scales + (size_t)N * 2u;
    const uint32_t r_loc = tid >> 1u;
    const uint32_t half_k = tid & 1u;

    for (uint32_t k0 = 0u; k0 < K; k0 += BK) {
        const uint4 *src_a = (const uint4 *)(act_i8 + (size_t)(bm + r_loc) * K + k0 + half_k * 64u);
        uint4 *dst_a = (uint4 *)&smA[r_loc][half_k * 64u];
        if (bm + r_loc < M) {
            dst_a[0] = src_a[0]; dst_a[1] = src_a[1]; dst_a[2] = src_a[2]; dst_a[3] = src_a[3];
        } else {
            dst_a[0] = dst_a[1] = dst_a[2] = dst_a[3] = make_uint4(0, 0, 0, 0);
        }

        int8_t *dst_w = &smW[r_loc][half_k * 64u];
        if (bn + r_loc < N) {
            const uint8_t *cp = hi_codes + (size_t)(bn + r_loc) * (K >> 1u) + (k0 >> 1u) + half_k * 32u;
            const uint8_t *sp = hi4_sub_u4 + (size_t)(bn + r_loc) * (K >> 5u) + (k0 >> 5u) + half_k * 2u;
            const int m4[4] = {
                (int)(sp[0] & 0x0Fu) + 1, (int)(sp[0] >> 4u) + 1,
                (int)(sp[1] & 0x0Fu) + 1, (int)(sp[1] >> 4u) + 1
            };
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const int mg = m4[g];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint8_t by = cp[g * 8 + i];
                    dst_w[g * 16 + i * 2 + 0] = (int8_t)(((int)(by & 0x0Fu) - 8) * mg);
                    dst_w[g * 16 + i * 2 + 1] = (int8_t)(((int)(by >> 4u) - 8) * mg);
                }
            }
        } else {
            uint4 *dw4 = (uint4 *)dst_w;
            dw4[0] = dw4[1] = dw4[2] = dw4[3] = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const uint32_t k_sub = ks * 16u;
            i32x4 a_frag[2], b_frag[2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint4 v = *(const uint4 *)&smA[wave_m + mi * 16u + lane16][k_sub];
                a_frag[mi] = {(int)v.x, (int)v.y, (int)v.z, (int)v.w};
            }
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const uint4 v = *(const uint4 *)&smW[wave_n + ni * 16u + lane16][k_sub];
                b_frag[ni] = {(int)v.x, (int)v.y, (int)v.z, (int)v.w};
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni)
                    iacc[mi][ni] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                        true, a_frag[mi], true, b_frag[ni], iacc[mi][ni], false);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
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
    if (!act_i8 || !act_scale || !hi_codes || !hi4_scales || !out_C || M == 0u || N == 0u || (K & 127u) != 0u) {
        return hipErrorInvalidValue;
    }
    dim3 grid((N + 63u) / 64u, (M + 63u) / 64u);
    hipLaunchKernelGGL(k_sioq_hi4_prefill_row, grid, 128, 0, stream,
                       act_i8, act_scale, hi_codes, hi4_scales, out_C, M, N, K);
    return hipGetLastError();
}

/* Direct-INT8 POP25 2.0b closed-ring128 RDNA 3.5 iu8 WMMA Prefill & sudot4 Decode (0-ULP!) */
__global__ void __launch_bounds__(128) k_sioq_pop25_prefill(
    const int8_t   *__restrict__ act_i8,
    const float    *__restrict__ act_scale,
    const uint32_t *__restrict__ w_words,
    const uint16_t *__restrict__ hi_super_f16,
    float          *__restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    constexpr int BM = 64, BN = 64, BK = 128;
    const uint32_t bm = blockIdx.y * BM;
    const uint32_t bn = blockIdx.x * BN;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const uint32_t lane16  = lane & 15u;
    const uint32_t half_w  = lane >> 4u;
    const uint32_t wave_m  = (wave_id >> 1u) * 32u;
    const uint32_t wave_n  = (wave_id & 1u) * 32u;
    const uint32_t nb = K >> 7u;

    __shared__ int8_t smA[BM][BK];
    __shared__ int8_t smW[BN][BK];

    i32x8 iacc[2][2];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni)
            iacc[mi][ni] = {0, 0, 0, 0, 0, 0, 0, 0};

    const uint32_t r_loc = tid >> 1u;
    const uint32_t half_k = tid & 1u;

    for (uint32_t b = 0u; b < nb; ++b) {
        const uint32_t k0 = b << 7u;
        const uint4 *src_a = (const uint4 *)(act_i8 + (size_t)(bm + r_loc) * K + k0 + half_k * 64u);
        uint4 *dst_a = (uint4 *)&smA[r_loc][half_k * 64u];
        if (bm + r_loc < M) {
            dst_a[0] = src_a[0]; dst_a[1] = src_a[1]; dst_a[2] = src_a[2]; dst_a[3] = src_a[3];
        } else {
            dst_a[0] = dst_a[1] = dst_a[2] = dst_a[3] = make_uint4(0, 0, 0, 0);
        }

        int8_t *dst_w = &smW[r_loc][half_k * 64u];
        if (bn + r_loc < N) {
            const uint32_t *wd = w_words + ((size_t)(bn + r_loc) * nb + b) * 8u;
            const uint32_t t0 = half_k * 64u;
            for (uint32_t i = 0u; i < 64u; ++i) {
                const uint32_t ts = t0 + i;
                const uint32_t bp = 256u - ((ts + 1u) * 2u);
                const uint32_t wi = bp >> 5u;
                const uint32_t bo = bp & 31u;
                uint32_t val = wd[wi] >> bo;
                if (bo + 16u > 32u) val |= wd[(wi + 1u) & 7u] << (32u - bo);
                dst_w[i] = d_sioq_pop25_eval_i8((uint16_t)(val & 0xFFFFu));
            }
        } else {
            uint4 *dw4 = (uint4 *)dst_w;
            dw4[0] = dw4[1] = dw4[2] = dw4[3] = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const uint32_t k_sub = ks * 16u;
            i32x4 a_frag[2], b_frag[2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint4 v = *(const uint4 *)&smA[wave_m + mi * 16u + lane16][k_sub];
                a_frag[mi] = {(int)v.x, (int)v.y, (int)v.z, (int)v.w};
            }
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const uint4 v = *(const uint4 *)&smW[wave_n + ni * 16u + lane16][k_sub];
                b_frag[ni] = {(int)v.x, (int)v.y, (int)v.z, (int)v.w};
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni)
                    iacc[mi][ni] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                        true, a_frag[mi], true, b_frag[ni], iacc[mi][ni], false);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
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
    dim3 grid((N + 63u) / 64u, (M + 63u) / 64u);
    hipLaunchKernelGGL(k_sioq_pop25_prefill, grid, 128, 0, stream,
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
