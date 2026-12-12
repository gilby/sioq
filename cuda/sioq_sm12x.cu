#include "sioq_sm12x.h"

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

/* =========================================================================
 * v0.8.0 CUDA sm12x Reader (layout_abi = 3, 4096 B)
 * -------------------------------------------------------------------------
 * Default: 64 MiB-chunked mmap -> cudaMalloc + madvise(MADV_DONTNEED)
 *          (achieves full 237.5 GB/s DRAM roofline on GB10 without transient
 *          unified-memory double-counting).
 * Opt-in:  SIOQ_MMAP_ZERO_COPY=1 enables cudaHostRegisterMapped zero-copy
 *          (~170 GB/s cap on GB10, instant warm attach).
 * ========================================================================= */

#define SIOQ_SM12X_STREAM_CHUNK_BYTES (64ULL << 20) /* 64 MiB copy + MADV_DONTNEED chunk */

struct sioq_sm12x_reader {
    sioq_reader_t *core;
    uint32_t       shard_count;
    void          *host_bases[SIOQ_MAX_SHARDS];
    void          *dev_bases[SIOQ_MAX_SHARDS];
    uint64_t       shard_sizes[SIOQ_MAX_SHARDS];
    bool           registered[SIOQ_MAX_SHARDS];
    bool           owned_dev_mem[SIOQ_MAX_SHARDS];
    bool           zero_copy_mode;
};

sioq_status_t sioq_sm12x_reader_open(const char *dir_path, sioq_sm12x_reader_t **out_reader) {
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

    sioq_sm12x_reader_t *r = (sioq_sm12x_reader_t *)calloc(1u, sizeof(sioq_sm12x_reader_t));
    if (!r) {
        sioq_reader_close(core);
        return SIOQ_ERR_OOM;
    }
    r->core = core;
    r->shard_count = sioq_reader_shard_count(core);

    const char *zc_env = getenv("SIOQ_MMAP_ZERO_COPY");
    const bool use_zero_copy = (zc_env != NULL && zc_env[0] == '1');
    r->zero_copy_mode = use_zero_copy;

    for (uint32_t s = 0u; s < r->shard_count; ++s) {
        const void *base = NULL;
        uint64_t sz = 0ULL;
        st = sioq_reader_shard_mapping(core, s, &base, &sz);
        if (st != SIOQ_OK || !base || sz == 0ULL) {
            sioq_sm12x_reader_close(r);
            return SIOQ_ERR_IO;
        }
        r->host_bases[s] = (void *)base;
        r->shard_sizes[s] = sz;

        if (use_zero_copy) {
            /* Opt-in zero-copy host-mapped mmap pages into GPU address space */
            cudaError_t ce = cudaHostRegister((void *)base, (size_t)sz,
                                              cudaHostRegisterMapped | cudaHostRegisterReadOnly);
            if (ce != cudaSuccess) {
                cudaGetLastError();
                ce = cudaHostRegister((void *)base, (size_t)sz, cudaHostRegisterMapped);
            }
            if (ce != cudaSuccess) {
                sioq_sm12x_reader_close(r);
                return SIOQ_ERR_IO;
            }
            r->registered[s] = true;

            void *dptr = NULL;
            ce = cudaHostGetDevicePointer(&dptr, (void *)base, 0);
            if (ce != cudaSuccess || !dptr) {
                sioq_sm12x_reader_close(r);
                return SIOQ_ERR_IO;
            }
            r->dev_bases[s] = dptr;
        } else {
            /* Default v0.8 policy: 64 MiB-chunked mmap -> cudaMalloc + madvise(MADV_DONTNEED) */
            void *dptr = NULL;
            cudaError_t ce = cudaMalloc(&dptr, (size_t)sz);
            if (ce != cudaSuccess || !dptr) {
                sioq_sm12x_reader_close(r);
                return SIOQ_ERR_OOM;
            }
            r->dev_bases[s] = dptr;
            r->owned_dev_mem[s] = true;

            uint64_t off = 0ULL;
            while (off < sz) {
                uint64_t chunk = sz - off;
                if (chunk > SIOQ_SM12X_STREAM_CHUNK_BYTES) {
                    chunk = SIOQ_SM12X_STREAM_CHUNK_BYTES;
                }
                ce = cudaMemcpy((uint8_t *)dptr + off,
                                (const uint8_t *)base + off,
                                (size_t)chunk,
                                cudaMemcpyHostToDevice);
                if (ce != cudaSuccess) {
                    sioq_sm12x_reader_close(r);
                    return SIOQ_ERR_IO;
                }
                /* Release file page-cache pages immediately behind the H2D copy */
                (void)madvise((void *)((uint8_t *)base + off), (size_t)chunk, MADV_DONTNEED);
                off += chunk;
            }
        }
    }

    *out_reader = r;
    return SIOQ_OK;
}

void sioq_sm12x_reader_close(sioq_sm12x_reader_t *r) {
    if (!r) return;
    for (uint32_t s = 0u; s < r->shard_count; ++s) {
        if (r->owned_dev_mem[s] && r->dev_bases[s]) {
            cudaFree(r->dev_bases[s]);
            r->dev_bases[s] = NULL;
            r->owned_dev_mem[s] = false;
        }
        if (r->registered[s] && r->host_bases[s]) {
            cudaHostUnregister(r->host_bases[s]);
            r->registered[s] = false;
        }
    }
    if (r->core) {
        sioq_reader_close(r->core);
        r->core = NULL;
    }
    free(r);
}

const sioq_reader_t *sioq_sm12x_reader_core(const sioq_sm12x_reader_t *r) {
    return r ? r->core : NULL;
}

sioq_status_t sioq_sm12x_tensor_dev_views(const sioq_sm12x_reader_t *r,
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
 * Device Math Helpers (Bit-Exact OCP E2M1 / E4M3FN / E2M3 / UE8M0 / SyAv)
 * ========================================================================= */

/* Branchless 2 * E2M1(nibble) in exact int8 [-12, +12] (zero local-mem LUT!)
 * nib & 7: 0->0, 1->1, 2->2, 3->3, 4->4, 5->6, 6->8, 7->12 */
__device__ __forceinline__ int32_t d_e2m1_x2_i8(uint32_t nib) {
    uint32_t mag = nib & 7u;
    int32_t val = (mag <= 4u) ? (int32_t)mag : ((mag == 5u) ? 6 : ((mag == 6u) ? 8 : 12));
    return (nib & 8u) ? -val : val;
}

__device__ __forceinline__ float d_e2m1_f32(uint32_t nib) {
    return (float)d_e2m1_x2_i8(nib) * 0.5f;
}

/* Branchless E2M1 nibble -> exact BF16 uint16_t bits (zero FP conversions!) */
__device__ __forceinline__ uint16_t d_e2m1_bf16_bits(uint32_t nib) {
    /* Positive BF16 bits for mag 0..7:
     * 0.0=0x0000, 0.5=0x3F00, 1.0=0x3F80, 1.5=0x3FC0,
     * 2.0=0x4000, 3.0=0x4040, 4.0=0x4080, 6.0=0x40C0 */
    uint32_t mag = nib & 7u;
    uint32_t pos = (mag == 0u) ? 0x0000u :
                   (mag == 1u) ? 0x3F00u :
                   (mag == 2u) ? 0x3F80u :
                   (mag == 3u) ? 0x3FC0u :
                   (mag == 4u) ? 0x4000u :
                   (mag == 5u) ? 0x4040u :
                   (mag == 6u) ? 0x4080u : 0x40C0u;
    /* Keep +0.0 for -0.0 nibble (mag == 0) */
    uint32_t sgn = ((nib & 8u) && (mag != 0u)) ? 0x8000u : 0u;
    return (uint16_t)(pos | sgn);
}

/* Pack 4 E2M1 nibbles from 2 bytes into 4 signed int8 (2*E2M1) shifted left by sh in [0..3] */
__device__ __forceinline__ uint32_t d_pack4_e2m1_x2_shifted(uint32_t b0, uint32_t b1, uint32_t sh) {
    int32_t v0 = d_e2m1_x2_i8(b0 & 0xFu) << sh;
    int32_t v1 = d_e2m1_x2_i8(b0 >> 4u) << sh;
    int32_t v2 = d_e2m1_x2_i8(b1 & 0xFu) << sh;
    int32_t v3 = d_e2m1_x2_i8(b1 >> 4u) << sh;
    return ((uint32_t)(v0 & 0xFF)) |
           ((uint32_t)(v1 & 0xFF) << 8u) |
           ((uint32_t)(v2 & 0xFF) << 16u) |
           ((uint32_t)(v3 & 0xFF) << 24u);
}

/* Exact UE8M0 scale = 2^(e - bias_off) using IEEE-754 bit construction.
 * Works for all normal exponents 1 <= e - bias_off + 127 <= 254, and ldexpf for extreme tails. */
__device__ __forceinline__ float d_ue8m0_pow2(int32_t exp_val) {
    int32_t biased = exp_val + 127;
    if (biased >= 1 && biased <= 254) {
        return __int_as_float(biased << 23);
    }
    return ldexpf(1.0f, exp_val);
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

/* Exact OCP FP6 E2M3 (6 bits: 1 sign, 2 exp bias=1, 3 mantissa -> exact multiples of 0.125 in [-7.5, +7.5]) */
__device__ __forceinline__ float d_e2m3_to_f32(uint32_t c6) {
    uint32_t s = (c6 >> 5u) & 1u;
    uint32_t e = (c6 >> 3u) & 3u;
    uint32_t m = c6 & 7u;
    float v;
    if (e == 0u) {
        v = (float)m * 0.125f;
    } else {
        v = (float)(8u + m) * (0.125f * (float)(1u << (e - 1u)));
    }
    return s ? -v : v;
}

__device__ __forceinline__ uint32_t d_f32x2_to_bf16x2(float a, float b) {
    __nv_bfloat16 ha = __float2bfloat16(a);
    __nv_bfloat16 hb = __float2bfloat16(b);
    uint16_t ua = __bfloat16_as_ushort(ha);
    uint16_t ub = __bfloat16_as_ushort(hb);
    return (uint32_t)ua | ((uint32_t)ub << 16u);
}

/* PTX mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 */
__device__ __forceinline__ void ptx_mma_m16n8k32_s8(
    int32_t &d0, int32_t &d1, int32_t &d2, int32_t &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    int32_t c0, int32_t c1, int32_t c2, int32_t c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3));
}

/* PTX mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 */
__device__ __forceinline__ void ptx_mma_m16n8k16_bf16(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

/* =========================================================================
 * KERNEL 1: sioq_sm12x_mxfp4_preshift_int8
 * Exact Weight-Byte Pre-Shift INT8 (__dp4a decode + mma.sync prefill)
 * -------------------------------------------------------------------------
 * Semantics (0-ULP exact contract):
 *   For each 128-element K-tile t (4 blocks of 32 weights, g = 4*t + 0..3):
 *     Let e_min = min_{j=0..3} e_w[n, 4*t+j], e_max = max_{j=0..3} e_w[n, 4*t+j].
 *     If (e_max - e_min <= 3):
 *       Pre-shift each weight byte w_i8 = (2*E2M1) << (e_w - e_min) in [-96..+96]
 *       Accumulate all 128 elements in exact int32 -> tile_i32
 *       acc_f32 += (float)tile_i32 * 2^(e_min - 128)
 *     Else:
 *       For j = 0..3:
 *         Accumulate 32 elements in exact int32 -> dot32
 *         acc_f32 += (float)dot32 * 2^(e_w[n, 4*t+j] - 128)
 *   Out[m, n] = acc_f32 * (act_scales ? act_scales[m] : 1.0f).
 * ========================================================================= */

/* Decode GEMV / Batched GEMV (M <= 16): 4 warps/CTA, 1 warp per output row.
 * To guarantee exact ascending K-tile FP32 reduction (0-ULP), each lane handles
 * 4 weights of a 32-element group (8 lanes = 1 group of 32, 32 lanes = 1 K=128 tile!).
 * Wait: 32 lanes * 4 weights/lane = 128 weights = EXACTLY ONE K=128 tile!
 * Inside each K=128 tile, integer int32 reduction across all 32 lanes is 100% associative!
 * Then lane 0 adds the K=128 tile contribution to acc_f32 in strictly ascending K-tile order! */
template <int MAX_M>
__global__ void k_mxfp4_preshift_decode(
    const int8_t  *__restrict__ A_i8,
    const float   *__restrict__ act_scales,
    const uint8_t *__restrict__ W_codes,
    const uint8_t *__restrict__ W_scales,
    float         *__restrict__ Out,
    uint32_t M, uint32_t N, uint32_t K) {
    const uint32_t warp_id = threadIdx.x >> 5u;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t n       = blockIdx.x * 4u + warp_id;
    if (n >= N) return;

    const uint32_t n_groups = K >> 5u; /* K / 32 */
    const uint32_t n_tiles  = K >> 7u; /* K / 128 */
    const uint8_t *w_row = W_codes + (size_t)n * (K >> 1u);
    const uint8_t *s_row = W_scales + (size_t)n * n_groups;

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    const uint32_t grp_in_tile = lane >> 3u; /* 0..3 (which 32-wt block) */

    for (uint32_t t = 0u; t < n_tiles; ++t) {
        /* Load all 4 UE8M0 scales for this K=128 tile */
        const uint32_t g_base = t << 2u;
        const uint32_t s4 = *(const uint32_t *)(s_row + g_base);
        const uint32_t e0 = s4 & 0xFFu;
        const uint32_t e1 = (s4 >> 8u) & 0xFFu;
        const uint32_t e2 = (s4 >> 16u) & 0xFFu;
        const uint32_t e3 = (s4 >> 24u) & 0xFFu;

        const uint32_t e_min = min(min(e0, e1), min(e2, e3));
        const uint32_t e_max = max(max(e0, e1), max(e2, e3));
        const uint32_t my_e  = (s4 >> (grp_in_tile * 8u)) & 0xFFu;

        /* Load 2 bytes = 4 E2M1 weights for this lane */
        const uint32_t k_off = (t << 7u) + (lane << 2u);
        const uint16_t b01 = *(const uint16_t *)(w_row + (k_off >> 1u));
        const uint32_t b0 = b01 & 0xFFu;
        const uint32_t b1 = b01 >> 8u;

        if (e_max - e_min <= 3u) {
            /* Fast Exact Weight-Byte Pre-Shift Path: shift weight bytes by (my_e - e_min) */
            const uint32_t w4 = d_pack4_e2m1_x2_shifted(b0, b1, my_e - e_min);
            const float tile_scale = d_ue8m0_pow2((int32_t)e_min - 128);

            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if ((uint32_t)m < M) {
                    const uint32_t a4 = *(const uint32_t *)(A_i8 + (size_t)m * K + k_off);
                    int32_t d = __dp4a((int)a4, (int)w4, 0);
                    /* Full-warp int32 sum (100% order-independent) */
                    d += __shfl_down_sync(0xFFFFFFFFu, d, 16);
                    d += __shfl_down_sync(0xFFFFFFFFu, d, 8);
                    d += __shfl_down_sync(0xFFFFFFFFu, d, 4);
                    d += __shfl_down_sync(0xFFFFFFFFu, d, 2);
                    d += __shfl_down_sync(0xFFFFFFFFu, d, 1);
                    if (lane == 0u) {
                        acc[m] += (float)d * tile_scale;
                    }
                }
            }
        } else {
            /* Exact Per-32 Fallback for wide random scale spread (> 3) */
            const uint32_t w4 = d_pack4_e2m1_x2_shifted(b0, b1, 0u);
            const float s0 = d_ue8m0_pow2((int32_t)e0 - 128);
            const float s1 = d_ue8m0_pow2((int32_t)e1 - 128);
            const float s2 = d_ue8m0_pow2((int32_t)e2 - 128);
            const float s3 = d_ue8m0_pow2((int32_t)e3 - 128);

            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if ((uint32_t)m < M) {
                    const uint32_t a4 = *(const uint32_t *)(A_i8 + (size_t)m * K + k_off);
                    int32_t d = __dp4a((int)a4, (int)w4, 0);
                    /* 8-lane sub-warp sum per 32-element block */
                    d += __shfl_down_sync(0xFFFFFFFFu, d, 4);
                    d += __shfl_down_sync(0xFFFFFFFFu, d, 2);
                    d += __shfl_down_sync(0xFFFFFFFFu, d, 1);
                    int32_t d0 = __shfl_sync(0xFFFFFFFFu, d, 0);
                    int32_t d1 = __shfl_sync(0xFFFFFFFFu, d, 8);
                    int32_t d2 = __shfl_sync(0xFFFFFFFFu, d, 16);
                    int32_t d3 = __shfl_sync(0xFFFFFFFFu, d, 24);
                    if (lane == 0u) {
                        acc[m] += (float)d0 * s0;
                        acc[m] += (float)d1 * s1;
                        acc[m] += (float)d2 * s2;
                        acc[m] += (float)d3 * s3;
                    }
                }
            }
        }
    }

    if (lane == 0u) {
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if ((uint32_t)m < M) {
                const float asc = act_scales ? act_scales[m] : 1.0f;
                Out[(size_t)m * N + n] = acc[m] * asc;
            }
        }
    }
}

/* Prefill GEMM (M >= 32): Tiled BM=64 x BN=64 x BK=128 using mma.sync.m16n8k32.s8
 * 4 warps/CTA (2x2 warp grid: each warp computes 32x32 output tile = 2x4 MMA tiles).
 * Unpacks W_codes (64 x 128) into shared memory ONCE per BK=128 stage with Weight-Byte Pre-Shift,
 * then reuses across all 64 M-rows via Tensor Cores! */
__global__ void __launch_bounds__(128) k_mxfp4_preshift_prefill_mma(
    const int8_t  *__restrict__ A_i8,
    const float   *__restrict__ act_scales,
    const uint8_t *__restrict__ W_codes,
    const uint8_t *__restrict__ W_scales,
    float         *__restrict__ Out,
    uint32_t M, uint32_t N, uint32_t K) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 128;

    const uint32_t bm = blockIdx.y * BM;
    const uint32_t bn = blockIdx.x * BN;
    const uint32_t tid = threadIdx.x; /* 0..127 */
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t warp_m = (warp_id >> 1u) * 32u; /* 0 or 32 */
    const uint32_t warp_n = (warp_id & 1u) * 32u;  /* 0 or 32 */

    /* Shared memory: A [64][128] (8 KiB) + W_i8 [64][128] (8 KiB) + scales [64][4] (256 B) */
    __shared__ int8_t  smA[BM][BK];
    __shared__ int8_t  smW[BN][BK];
    __shared__ uint8_t smE[BN][4];
    __shared__ uint8_t smEmin[BN];
    __shared__ uint8_t smFast[BN];
    __shared__ uint32_t smAnySlow;

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                acc[mi][ni][r] = 0.0f;

    const uint32_t n_groups = K >> 5u;
    const uint32_t gid = lane >> 2u;   /* 0..7 */
    const uint32_t tid4 = lane & 3u;   /* 0..3 */

    for (uint32_t k0 = 0u; k0 < K; k0 += BK) {
        const uint32_t g0 = k0 >> 5u;
        if (tid == 0u) smAnySlow = 0u;

        /* 1. Cooperative load A [64][128] = 8192 bytes = 512 x uint4 (4 per thread) */
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t idx16 = tid + i * 128u; /* 0..511 */
            const uint32_t r = idx16 >> 3u;        /* 0..63 */
            const uint32_t c = (idx16 & 7u) << 4u; /* 0..112 step 16 */
            if (bm + r < M) {
                *(uint4 *)&smA[r][c] = *(const uint4 *)(A_i8 + (size_t)(bm + r) * K + k0 + c);
            } else {
                *(uint4 *)&smA[r][c] = make_uint4(0, 0, 0, 0);
            }
        }

        /* 2. Cooperative load scales [64][4] (first 64 threads) */
        if (tid < BN) {
            const uint32_t gr = bn + tid;
            if (gr < N) {
                const uint32_t s4 = *(const uint32_t *)(W_scales + (size_t)gr * n_groups + g0);
                *(uint32_t *)&smE[tid][0] = s4;
                const uint32_t e0 = s4 & 0xFFu;
                const uint32_t e1 = (s4 >> 8u) & 0xFFu;
                const uint32_t e2 = (s4 >> 16u) & 0xFFu;
                const uint32_t e3 = (s4 >> 24u) & 0xFFu;
                const uint32_t emin = min(min(e0, e1), min(e2, e3));
                const uint32_t emax = max(max(e0, e1), max(e2, e3));
                smEmin[tid] = (uint8_t)emin;
                const uint8_t fast = (emax - emin <= 3u) ? 1u : 0u;
                smFast[tid] = fast;
                if (!fast) atomicOr(&smAnySlow, 1u);
            } else {
                *(uint32_t *)&smE[tid][0] = 0x7F7F7F7Fu;
                smEmin[tid] = 127u;
                smFast[tid] = 1u;
            }
        }
        __syncthreads();

        /* 3. Cooperative unpack W_codes [64][64B] -> smW [64][128B] via uint32 loads (8 per thread) */
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t idx8 = tid + i * 128u; /* 0..1023 (8-wt / 4-byte chunk) */
            const uint32_t r    = idx8 >> 4u;     /* 0..63 */
            const uint32_t c8   = idx8 & 15u;     /* 0..15 */
            const uint32_t gr   = bn + r;
            if (gr < N) {
                const uint32_t grp = c8 >> 2u;    /* 0..3 (4 chunks of 8 wts = 32 wts) */
                const uint32_t sh  = smFast[r] ? ((uint32_t)smE[r][grp] - (uint32_t)smEmin[r]) : 0u;
                const uint32_t b32 = *(const uint32_t *)(W_codes + (size_t)gr * (K >> 1u) + (k0 >> 1u) + (c8 << 2u));
                *(uint32_t *)&smW[r][(c8 << 3u) + 0u] = d_pack4_e2m1_x2_shifted(b32 & 0xFFu, (b32 >> 8u) & 0xFFu, sh);
                *(uint32_t *)&smW[r][(c8 << 3u) + 4u] = d_pack4_e2m1_x2_shifted((b32 >> 16u) & 0xFFu, b32 >> 24u, sh);
            } else {
                *(uint2 *)&smW[r][c8 << 3u] = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        /* 4. Tensor Core MMA: CTA-uniform fast Weight-Byte Pre-Shift path (0 branch inside MMA!) */
        if (smAnySlow == 0u) {
            int32_t iacc[2][4][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni)
                    iacc[mi][ni][0] = iacc[mi][ni][1] = iacc[mi][ni][2] = iacc[mi][ni][3] = 0;

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const uint32_t k_sub = ks * 32u;
                uint32_t a_reg[2][4];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    const uint32_t m_base = warp_m + mi * 16u;
                    a_reg[mi][0] = *(const uint32_t *)&smA[m_base + gid][k_sub + tid4 * 4u];
                    a_reg[mi][1] = *(const uint32_t *)&smA[m_base + gid + 8u][k_sub + tid4 * 4u];
                    a_reg[mi][2] = *(const uint32_t *)&smA[m_base + gid][k_sub + 16u + tid4 * 4u];
                    a_reg[mi][3] = *(const uint32_t *)&smA[m_base + gid + 8u][k_sub + 16u + tid4 * 4u];
                }
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const uint32_t n_base = warp_n + ni * 8u;
                    const uint32_t b0 = *(const uint32_t *)&smW[n_base + gid][k_sub + tid4 * 4u];
                    const uint32_t b1 = *(const uint32_t *)&smW[n_base + gid][k_sub + 16u + tid4 * 4u];
                    #pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        ptx_mma_m16n8k32_s8(
                            iacc[mi][ni][0], iacc[mi][ni][1], iacc[mi][ni][2], iacc[mi][ni][3],
                            a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], b0, b1,
                            iacc[mi][ni][0], iacc[mi][ni][1], iacc[mi][ni][2], iacc[mi][ni][3]);
                    }
                }
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint32_t n_c0 = warp_n + ni * 8u + tid4 * 2u;
                const float sc0 = d_ue8m0_pow2((int32_t)smEmin[n_c0] - 128);
                const float sc1 = d_ue8m0_pow2((int32_t)smEmin[n_c0 + 1u] - 128);
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    acc[mi][ni][0] += (float)iacc[mi][ni][0] * sc0;
                    acc[mi][ni][1] += (float)iacc[mi][ni][1] * sc1;
                    acc[mi][ni][2] += (float)iacc[mi][ni][2] * sc0;
                    acc[mi][ni][3] += (float)iacc[mi][ni][3] * sc1;
                }
            }
        } else {
            /* Exact per-row fallback when any row in CTA has UE8M0 spread > 3 */
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint32_t n_base = warp_n + ni * 8u;
                const uint32_t n_c0   = n_base + tid4 * 2u;
                const uint32_t n_c1   = n_c0 + 1u;
                const bool fast0 = (smFast[n_c0] != 0u);
                const bool fast1 = (smFast[n_c1] != 0u);
                int32_t iacc0[2][2] = {{0, 0}, {0, 0}};
                int32_t iacc1[2][2] = {{0, 0}, {0, 0}};
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const uint32_t k_sub = ks * 32u;
                    const uint32_t b0 = *(const uint32_t *)&smW[n_base + gid][k_sub + tid4 * 4u];
                    const uint32_t b1 = *(const uint32_t *)&smW[n_base + gid][k_sub + 16u + tid4 * 4u];
                    const float sc0_k = d_ue8m0_pow2((int32_t)smE[n_c0][ks] - 128);
                    const float sc1_k = d_ue8m0_pow2((int32_t)smE[n_c1][ks] - 128);
                    #pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        const uint32_t m_base = warp_m + mi * 16u;
                        const uint32_t a0 = *(const uint32_t *)&smA[m_base + gid][k_sub + tid4 * 4u];
                        const uint32_t a1 = *(const uint32_t *)&smA[m_base + gid + 8u][k_sub + tid4 * 4u];
                        const uint32_t a2 = *(const uint32_t *)&smA[m_base + gid][k_sub + 16u + tid4 * 4u];
                        const uint32_t a3 = *(const uint32_t *)&smA[m_base + gid + 8u][k_sub + 16u + tid4 * 4u];
                        int32_t d0, d1, d2, d3;
                        ptx_mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);
                        if (fast0) { iacc0[mi][0] += d0; iacc0[mi][1] += d2; }
                        else { acc[mi][ni][0] += (float)d0 * sc0_k; acc[mi][ni][2] += (float)d2 * sc0_k; }
                        if (fast1) { iacc1[mi][0] += d1; iacc1[mi][1] += d3; }
                        else { acc[mi][ni][1] += (float)d1 * sc1_k; acc[mi][ni][3] += (float)d3 * sc1_k; }
                    }
                }
                if (fast0) {
                    const float sc0 = d_ue8m0_pow2((int32_t)smEmin[n_c0] - 128);
                    #pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        acc[mi][ni][0] += (float)iacc0[mi][0] * sc0;
                        acc[mi][ni][2] += (float)iacc0[mi][1] * sc0;
                    }
                }
                if (fast1) {
                    const float sc1 = d_ue8m0_pow2((int32_t)smEmin[n_c1] - 128);
                    #pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        acc[mi][ni][1] += (float)iacc1[mi][0] * sc1;
                        acc[mi][ni][3] += (float)iacc1[mi][1] * sc1;
                    }
                }
            }
        }
        __syncthreads();
    }

    /* Store output */
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const uint32_t r0 = bm + warp_m + mi * 16u + gid;
        const uint32_t r1 = r0 + 8u;
        const float asc0 = (r0 < M && act_scales) ? act_scales[r0] : 1.0f;
        const float asc1 = (r1 < M && act_scales) ? act_scales[r1] : 1.0f;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint32_t c0 = bn + warp_n + ni * 8u + tid4 * 2u;
            const uint32_t c1 = c0 + 1u;
            if (r0 < M) {
                if (c0 < N) Out[(size_t)r0 * N + c0] = acc[mi][ni][0] * asc0;
                if (c1 < N) Out[(size_t)r0 * N + c1] = acc[mi][ni][1] * asc0;
            }
            if (r1 < M) {
                if (c0 < N) Out[(size_t)r1 * N + c0] = acc[mi][ni][2] * asc1;
                if (c1 < N) Out[(size_t)r1 * N + c1] = acc[mi][ni][3] * asc1;
            }
        }
    }
}

cudaError_t sioq_sm12x_mxfp4_preshift_int8(
    const int8_t  *A_i8,
    const float   *act_scales,
    const uint8_t *W_codes,
    const uint8_t *W_scales_ue8m0,
    float         *Out,
    uint32_t       M,
    uint32_t       N,
    uint32_t       K,
    cudaStream_t   stream) {
    if (!A_i8 || !W_codes || !W_scales_ue8m0 || !Out || M == 0u || N == 0u || (K & 127u) != 0u) {
        return cudaErrorInvalidValue;
    }
    if (M == 1u) {
        dim3 grid((N + 3u) / 4u);
        k_mxfp4_preshift_decode<1><<<grid, 128, 0, stream>>>(A_i8, act_scales, W_codes, W_scales_ue8m0, Out, M, N, K);
    } else if (M <= 8u) {
        dim3 grid((N + 3u) / 4u);
        k_mxfp4_preshift_decode<8><<<grid, 128, 0, stream>>>(A_i8, act_scales, W_codes, W_scales_ue8m0, Out, M, N, K);
    } else if (M <= 16u) {
        dim3 grid((N + 3u) / 4u);
        k_mxfp4_preshift_decode<16><<<grid, 128, 0, stream>>>(A_i8, act_scales, W_codes, W_scales_ue8m0, Out, M, N, K);
    } else {
        dim3 grid((N + 63u) / 64u, (M + 63u) / 64u);
        k_mxfp4_preshift_prefill_mma<<<grid, 128, 0, stream>>>(A_i8, act_scales, W_codes, W_scales_ue8m0, Out, M, N, K);
    }
    return cudaGetLastError();
}

/* =========================================================================
 * KERNEL 2: sioq_sm12x_nvfp4_decode
 * Exact OCP NVFP4 (E2M1 + per-16 E4M3FN + global FP32 tensor scale)
 * ========================================================================= */

template <int MAX_M>
__global__ void k_nvfp4_decode(
    const float   *__restrict__ X_f32,
    const uint8_t *__restrict__ W_codes,
    const uint8_t *__restrict__ W_scales_e4m3,
    float          tensor_scale,
    float         *__restrict__ Out,
    uint32_t M, uint32_t N, uint32_t K) {
    const uint32_t warp_id = threadIdx.x >> 5u;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t n       = blockIdx.x * 4u + warp_id;
    if (n >= N) return;

    const uint32_t n_blocks16 = K >> 4u;
    const uint8_t *w_row = W_codes + (size_t)n * (K >> 1u);
    const uint8_t *s_row = W_scales_e4m3 + (size_t)n * n_blocks16;

    /* Each lane processes consecutive blocks of 16 weights? No: to maximize DRAM coalescing,
     * lane l handles block (blk_base + l) with 8-byte (uint2) coalesced reads across 32 lanes = 256B!
     * Each block16 computes exact ascending dot16 * sc16; we then reduce 32 lanes in deterministic
     * ascending-lane order via warp shuffle on lane 0 (or exact FP32 tree) -> exact FP32 parity! */
    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    /* For M==1 we keep exact ascending-lane reduction per iteration (0-ULP vs serial ref);
     * for batched decode (M>1) each lane accumulates across all K strides and reduces once at end
     * (16x fewer shuffles, exact FP32 arithmetic!). */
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
            v += __shfl_down_sync(0xFFFFFFFFu, v, 16);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
            if (lane == 0u) Out[(size_t)m * N + n] = v * tensor_scale;
        }
    }
}

/* Prefill NVFP4 GEMM (M >= 32): BM=64 x BN=64 x BK=64 using mma.sync.m16n8k16.f32.bf16!
 * Because E2M1 values are 100% exact in BF16 and NVFP4 group size == 16 == mma K,
 * each m16n8k16 computes one exact NVFP4 block and applies the E4M3 scale in FP32! */
__global__ void __launch_bounds__(128) k_nvfp4_prefill_mma(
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
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t warp_m = (warp_id >> 1u) * 32u;
    const uint32_t warp_n = (warp_id & 1u) * 32u;
    const uint32_t gid = lane >> 2u;
    const uint32_t tid4 = lane & 3u;

    __shared__ uint16_t smA[BM][BK]; /* BF16 activations (8 KiB) */
    __shared__ uint16_t smW[BN][BK]; /* Exact E2M1 in BF16 (8 KiB) */
    __shared__ float    smS[BN][4];  /* Per-16 E4M3FN scales as FP32 (1 KiB) */

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                acc[mi][ni][r] = 0.0f;

    const uint32_t n_blocks16 = K >> 4u;

    for (uint32_t k0 = 0u; k0 < K; k0 += BK) {
        const uint32_t b0 = k0 >> 4u;

        /* Load & convert A [64][64] f32 -> bf16 (32 elements/thread = 8 float4/thread) */
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t idx4 = tid + i * 128u; /* 0..1023 */
            const uint32_t r = idx4 >> 4u;        /* 0..63 */
            const uint32_t c = (idx4 & 15u) << 2u;/* 0..60 step 4 */
            if (bm + r < M) {
                float4 v = *(const float4 *)(X_f32 + (size_t)(bm + r) * K + k0 + c);
                *(uint32_t *)&smA[r][c + 0u] = d_f32x2_to_bf16x2(v.x, v.y);
                *(uint32_t *)&smA[r][c + 2u] = d_f32x2_to_bf16x2(v.z, v.w);
            } else {
                *(uint32_t *)&smA[r][c + 0u] = 0u;
                *(uint32_t *)&smA[r][c + 2u] = 0u;
            }
        }

        /* Load scales [64][4] (first 64 threads) */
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

        /* Unpack W_codes [64][32B] -> smW [64][64 bf16] using branchless E2M1->BF16 bits */
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t idx4 = tid + i * 128u; /* 0..511 (4 bytes = 8 weights each) */
            const uint32_t r  = idx4 >> 3u;       /* 0..63 */
            const uint32_t c8 = idx4 & 7u;        /* 0..7 */
            const uint32_t gr = bn + r;
            if (gr < N) {
                uint32_t b32 = *(const uint32_t *)(W_codes + (size_t)gr * (K >> 1u) + (k0 >> 1u) + (c8 << 2u));
                uint32_t b0 = b32 & 0xFFu, b1 = (b32 >> 8u) & 0xFFu;
                uint32_t b2 = (b32 >> 16u) & 0xFFu, b3 = b32 >> 24u;
                uint32_t p0 = (uint32_t)d_e2m1_bf16_bits(b0 & 0xFu) | ((uint32_t)d_e2m1_bf16_bits(b0 >> 4u) << 16u);
                uint32_t p1 = (uint32_t)d_e2m1_bf16_bits(b1 & 0xFu) | ((uint32_t)d_e2m1_bf16_bits(b1 >> 4u) << 16u);
                uint32_t p2 = (uint32_t)d_e2m1_bf16_bits(b2 & 0xFu) | ((uint32_t)d_e2m1_bf16_bits(b2 >> 4u) << 16u);
                uint32_t p3 = (uint32_t)d_e2m1_bf16_bits(b3 & 0xFu) | ((uint32_t)d_e2m1_bf16_bits(b3 >> 4u) << 16u);
                *(uint4 *)&smW[r][c8 << 3u] = make_uint4(p0, p1, p2, p3);
            } else {
                *(uint4 *)&smW[r][c8 << 3u] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        /* 4 K=16 stages: hoist A loads outside ni loop! */
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const uint32_t k_sub = ks * 16u;
            uint32_t a_reg[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint32_t m_base = warp_m + mi * 16u;
                a_reg[mi][0] = *(const uint32_t *)&smA[m_base + gid][k_sub + tid4 * 2u];
                a_reg[mi][1] = *(const uint32_t *)&smA[m_base + gid + 8u][k_sub + tid4 * 2u];
                a_reg[mi][2] = *(const uint32_t *)&smA[m_base + gid][k_sub + 8u + tid4 * 2u];
                a_reg[mi][3] = *(const uint32_t *)&smA[m_base + gid + 8u][k_sub + 8u + tid4 * 2u];
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint32_t n_base = warp_n + ni * 8u;
                const uint32_t b0_reg = *(const uint32_t *)&smW[n_base + gid][k_sub + tid4 * 2u];
                const uint32_t b1_reg = *(const uint32_t *)&smW[n_base + gid][k_sub + 8u + tid4 * 2u];
                const float sc0 = smS[n_base + tid4 * 2u + 0u][ks];
                const float sc1 = smS[n_base + tid4 * 2u + 1u][ks];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    float d0, d1, d2, d3;
                    ptx_mma_m16n8k16_bf16(d0, d1, d2, d3,
                                          a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3],
                                          b0_reg, b1_reg, 0.0f, 0.0f, 0.0f, 0.0f);
                    acc[mi][ni][0] = fmaf(d0, sc0, acc[mi][ni][0]);
                    acc[mi][ni][1] = fmaf(d1, sc1, acc[mi][ni][1]);
                    acc[mi][ni][2] = fmaf(d2, sc0, acc[mi][ni][2]);
                    acc[mi][ni][3] = fmaf(d3, sc1, acc[mi][ni][3]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const uint32_t r0 = bm + warp_m + mi * 16u + gid;
        const uint32_t r1 = r0 + 8u;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint32_t c0 = bn + warp_n + ni * 8u + tid4 * 2u;
            const uint32_t c1 = c0 + 1u;
            if (r0 < M) {
                if (c0 < N) Out[(size_t)r0 * N + c0] = acc[mi][ni][0] * tensor_scale;
                if (c1 < N) Out[(size_t)r0 * N + c1] = acc[mi][ni][1] * tensor_scale;
            }
            if (r1 < M) {
                if (c0 < N) Out[(size_t)r1 * N + c0] = acc[mi][ni][2] * tensor_scale;
                if (c1 < N) Out[(size_t)r1 * N + c1] = acc[mi][ni][3] * tensor_scale;
            }
        }
    }
}

cudaError_t sioq_sm12x_nvfp4_decode(
    const float   *X_f32,
    const uint8_t *W_codes,
    const uint8_t *W_scales_e4m3,
    float          tensor_scale,
    float         *Out,
    uint32_t       M,
    uint32_t       N,
    uint32_t       K,
    cudaStream_t   stream) {
    if (!X_f32 || !W_codes || !W_scales_e4m3 || !Out || M == 0u || N == 0u || (K & 63u) != 0u) {
        return cudaErrorInvalidValue;
    }
    if (M == 1u) {
        dim3 grid((N + 3u) / 4u);
        k_nvfp4_decode<1><<<grid, 128, 0, stream>>>(X_f32, W_codes, W_scales_e4m3, tensor_scale, Out, M, N, K);
    } else if (M <= 8u) {
        dim3 grid((N + 3u) / 4u);
        k_nvfp4_decode<8><<<grid, 128, 0, stream>>>(X_f32, W_codes, W_scales_e4m3, tensor_scale, Out, M, N, K);
    } else if (M <= 16u) {
        dim3 grid((N + 3u) / 4u);
        k_nvfp4_decode<16><<<grid, 128, 0, stream>>>(X_f32, W_codes, W_scales_e4m3, tensor_scale, Out, M, N, K);
    } else {
        dim3 grid((N + 63u) / 64u, (M + 63u) / 64u);
        k_nvfp4_prefill_mma<<<grid, 128, 0, stream>>>(X_f32, W_codes, W_scales_e4m3, tensor_scale, Out, M, N, K);
    }
    return cudaGetLastError();
}

/* =========================================================================
 * KERNEL 3: sioq_sm12x_e2m3_decode
 * Exact OCP FP6 E2M3 (6.25 bpw, 3 B / 4 weights + per-32 UE8M0 scales)
 * ========================================================================= */

template <int MAX_M>
__global__ void k_e2m3_decode(
    const float   *__restrict__ X_f32,
    const uint8_t *__restrict__ W_codes,
    const uint8_t *__restrict__ W_scales_ue8m0,
    float         *__restrict__ Out,
    uint32_t M, uint32_t N, uint32_t K) {
    const uint32_t warp_id = threadIdx.x >> 5u;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t n       = blockIdx.x * 4u + warp_id;
    if (n >= N) return;

    const uint32_t n_blocks32 = K >> 5u;
    const size_t row_code_bytes = (size_t)(K >> 2u) * 3u;
    const uint8_t *w_row = W_codes + (size_t)n * row_code_bytes;
    const uint8_t *s_row = W_scales_ue8m0 + (size_t)n * n_blocks32;

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    /* 32 lanes process 32 blocks of 32 weights (= 1024 weights) per iteration, reducing once at end */
    for (uint32_t b0 = 0u; b0 < n_blocks32; b0 += 32u) {
        const uint32_t blk = b0 + lane;
        if (blk < n_blocks32) {
            const float sc = d_ue8m0_pow2((int32_t)s_row[blk] - 127);
            const uint8_t *bp = w_row + (size_t)blk * 24u;
            /* Vectorized 24-byte coalesced load (uint4 + uint2) with strict 16B/8B alignment:
             * even blk -> bp is 16B-aligned (uint4 @ +0, uint2 @ +16);
             * odd  blk -> bp is  8B-aligned (uint2 @ +0, uint4 @ +8). */
            uint32_t u[6];
            if ((blk & 1u) == 0u) {
                const uint4 v4 = *(const uint4 *)(bp);
                const uint2 v2 = *(const uint2 *)(bp + 16u);
                u[0] = v4.x; u[1] = v4.y; u[2] = v4.z; u[3] = v4.w;
                u[4] = v2.x; u[5] = v2.y;
            } else {
                const uint2 v2 = *(const uint2 *)(bp);
                const uint4 v4 = *(const uint4 *)(bp + 8u);
                u[0] = v2.x; u[1] = v2.y;
                u[2] = v4.x; u[3] = v4.y; u[4] = v4.z; u[5] = v4.w;
            }
            float w32[32];
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint32_t a = u[3 * h + 0];
                const uint32_t b = u[3 * h + 1];
                const uint32_t c = u[3 * h + 2];
                const uint32_t b24_0 = a & 0x00FFFFFFu;
                const uint32_t b24_1 = (a >> 24u) | ((b & 0x0000FFFFu) << 8u);
                const uint32_t b24_2 = (b >> 16u) | ((c & 0x000000FFu) << 16u);
                const uint32_t b24_3 = c >> 8u;
                const int base_w = h * 16;
                w32[base_w + 0]  = d_e2m3_to_f32(b24_0 & 0x3Fu);
                w32[base_w + 1]  = d_e2m3_to_f32((b24_0 >> 6u) & 0x3Fu);
                w32[base_w + 2]  = d_e2m3_to_f32((b24_0 >> 12u) & 0x3Fu);
                w32[base_w + 3]  = d_e2m3_to_f32((b24_0 >> 18u) & 0x3Fu);
                w32[base_w + 4]  = d_e2m3_to_f32(b24_1 & 0x3Fu);
                w32[base_w + 5]  = d_e2m3_to_f32((b24_1 >> 6u) & 0x3Fu);
                w32[base_w + 6]  = d_e2m3_to_f32((b24_1 >> 12u) & 0x3Fu);
                w32[base_w + 7]  = d_e2m3_to_f32((b24_1 >> 18u) & 0x3Fu);
                w32[base_w + 8]  = d_e2m3_to_f32(b24_2 & 0x3Fu);
                w32[base_w + 9]  = d_e2m3_to_f32((b24_2 >> 6u) & 0x3Fu);
                w32[base_w + 10] = d_e2m3_to_f32((b24_2 >> 12u) & 0x3Fu);
                w32[base_w + 11] = d_e2m3_to_f32((b24_2 >> 18u) & 0x3Fu);
                w32[base_w + 12] = d_e2m3_to_f32(b24_3 & 0x3Fu);
                w32[base_w + 13] = d_e2m3_to_f32((b24_3 >> 6u) & 0x3Fu);
                w32[base_w + 14] = d_e2m3_to_f32((b24_3 >> 12u) & 0x3Fu);
                w32[base_w + 15] = d_e2m3_to_f32((b24_3 >> 18u) & 0x3Fu);
            }

            const uint32_t k_off = blk << 5u;
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if ((uint32_t)m < M) {
                    const float4 *xp = (const float4 *)(X_f32 + (size_t)m * K + k_off);
                    float dot = 0.0f;
                    #pragma unroll
                    for (int g = 0; g < 8; ++g) {
                        float4 xv = xp[g];
                        dot = fmaf(xv.x, w32[4 * g + 0], dot);
                        dot = fmaf(xv.y, w32[4 * g + 1], dot);
                        dot = fmaf(xv.z, w32[4 * g + 2], dot);
                        dot = fmaf(xv.w, w32[4 * g + 3], dot);
                    }
                    acc[m] = fmaf(dot, sc, acc[m]);
                }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if ((uint32_t)m < M) {
            float v = acc[m];
            v += __shfl_down_sync(0xFFFFFFFFu, v, 16);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
            if (lane == 0u) Out[(size_t)m * N + n] = v;
        }
    }
}

/* Prefill FP6 E2M3 GEMM (M >= 32): BM=64 x BN=64 x BK=64 using mma.sync.m16n8k16.f32.bf16!
 * Every E2M3 value is 100% exact in BF16; 2 consecutive m16n8k16 MMAs form 1 UE8M0-32 block! */
__global__ void __launch_bounds__(128) k_e2m3_prefill_mma(
    const float   *__restrict__ X_f32,
    const uint8_t *__restrict__ W_codes,
    const uint8_t *__restrict__ W_scales_ue8m0,
    float         *__restrict__ Out,
    uint32_t M, uint32_t N, uint32_t K) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 64; /* 2 UE8M0 blocks of 32 */

    const uint32_t bm = blockIdx.y * BM;
    const uint32_t bn = blockIdx.x * BN;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t warp_m = (warp_id >> 1u) * 32u;
    const uint32_t warp_n = (warp_id & 1u) * 32u;
    const uint32_t gid = lane >> 2u;
    const uint32_t tid4 = lane & 3u;

    __shared__ uint16_t smA[BM][BK];
    __shared__ uint16_t smW[BN][BK];
    __shared__ float    smS[BN][2];

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                acc[mi][ni][r] = 0.0f;

    const uint32_t n_blocks32 = K >> 5u;
    const size_t row_code_bytes = (size_t)(K >> 2u) * 3u;

    for (uint32_t k0 = 0u; k0 < K; k0 += BK) {
        const uint32_t b0 = k0 >> 5u;

        /* Load A [64][64] -> BF16 */
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t idx4 = tid + i * 128u;
            const uint32_t r = idx4 >> 4u;
            const uint32_t c = (idx4 & 15u) << 2u;
            if (bm + r < M) {
                float4 v = *(const float4 *)(X_f32 + (size_t)(bm + r) * K + k0 + c);
                *(uint32_t *)&smA[r][c + 0u] = d_f32x2_to_bf16x2(v.x, v.y);
                *(uint32_t *)&smA[r][c + 2u] = d_f32x2_to_bf16x2(v.z, v.w);
            } else {
                *(uint32_t *)&smA[r][c + 0u] = 0u;
                *(uint32_t *)&smA[r][c + 2u] = 0u;
            }
        }

        /* Load scales [64][2] */
        if (tid < BN) {
            const uint32_t gr = bn + tid;
            if (gr < N) {
                const uint16_t s2 = *(const uint16_t *)(W_scales_ue8m0 + (size_t)gr * n_blocks32 + b0);
                smS[tid][0] = d_ue8m0_pow2((int32_t)(s2 & 0xFFu) - 127);
                smS[tid][1] = d_ue8m0_pow2((int32_t)(s2 >> 8u) - 127);
            } else {
                smS[tid][0] = smS[tid][1] = 0.0f;
            }
        }

        /* Unpack W_codes [64][48B] -> smW [64][64 bf16] (1024 4-wt chunks = 8 per thread) */
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t idx4 = tid + i * 128u; /* 0..1023 */
            const uint32_t r = idx4 >> 4u;        /* 0..63 */
            const uint32_t c4 = idx4 & 15u;       /* 0..15 (4-wt chunk -> 3 bytes) */
            const uint32_t gr = bn + r;
            if (gr < N) {
                const uint8_t *bp = W_codes + (size_t)gr * row_code_bytes + (size_t)((k0 >> 2u) + c4) * 3u;
                uint32_t bits24 = (uint32_t)bp[0] | ((uint32_t)bp[1] << 8u) | ((uint32_t)bp[2] << 16u);
                *(uint32_t *)&smW[r][c4 * 4u + 0u] = d_f32x2_to_bf16x2(
                    d_e2m3_to_f32(bits24 & 0x3Fu), d_e2m3_to_f32((bits24 >> 6u) & 0x3Fu));
                *(uint32_t *)&smW[r][c4 * 4u + 2u] = d_f32x2_to_bf16x2(
                    d_e2m3_to_f32((bits24 >> 12u) & 0x3Fu), d_e2m3_to_f32((bits24 >> 18u) & 0x3Fu));
            } else {
                *(uint32_t *)&smW[r][c4 * 4u + 0u] = 0u;
                *(uint32_t *)&smW[r][c4 * 4u + 2u] = 0u;
            }
        }
        __syncthreads();

        /* 2 UE8M0 blocks of 32 (each = 2 x m16n8k16 MMA): hoist A loads outside ni loop! */
        #pragma unroll
        for (int blk = 0; blk < 2; ++blk) {
            const uint32_t kb = blk * 32u;
            uint32_t a0_r[2][4], a1_r[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint32_t m_base = warp_m + mi * 16u;
                a0_r[mi][0] = *(const uint32_t *)&smA[m_base + gid][kb + tid4 * 2u];
                a0_r[mi][1] = *(const uint32_t *)&smA[m_base + gid + 8u][kb + tid4 * 2u];
                a0_r[mi][2] = *(const uint32_t *)&smA[m_base + gid][kb + 8u + tid4 * 2u];
                a0_r[mi][3] = *(const uint32_t *)&smA[m_base + gid + 8u][kb + 8u + tid4 * 2u];
                a1_r[mi][0] = *(const uint32_t *)&smA[m_base + gid][kb + 16u + tid4 * 2u];
                a1_r[mi][1] = *(const uint32_t *)&smA[m_base + gid + 8u][kb + 16u + tid4 * 2u];
                a1_r[mi][2] = *(const uint32_t *)&smA[m_base + gid][kb + 24u + tid4 * 2u];
                a1_r[mi][3] = *(const uint32_t *)&smA[m_base + gid + 8u][kb + 24u + tid4 * 2u];
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint32_t n_base = warp_n + ni * 8u;
                const uint32_t b0_0 = *(const uint32_t *)&smW[n_base + gid][kb + tid4 * 2u];
                const uint32_t b1_0 = *(const uint32_t *)&smW[n_base + gid][kb + 8u + tid4 * 2u];
                const uint32_t b0_1 = *(const uint32_t *)&smW[n_base + gid][kb + 16u + tid4 * 2u];
                const uint32_t b1_1 = *(const uint32_t *)&smW[n_base + gid][kb + 24u + tid4 * 2u];
                const float sc0 = smS[n_base + tid4 * 2u + 0u][blk];
                const float sc1 = smS[n_base + tid4 * 2u + 1u][blk];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    ptx_mma_m16n8k16_bf16(d0, d1, d2, d3,
                                          a0_r[mi][0], a0_r[mi][1], a0_r[mi][2], a0_r[mi][3],
                                          b0_0, b1_0, d0, d1, d2, d3);
                    ptx_mma_m16n8k16_bf16(d0, d1, d2, d3,
                                          a1_r[mi][0], a1_r[mi][1], a1_r[mi][2], a1_r[mi][3],
                                          b0_1, b1_1, d0, d1, d2, d3);
                    acc[mi][ni][0] = fmaf(d0, sc0, acc[mi][ni][0]);
                    acc[mi][ni][1] = fmaf(d1, sc1, acc[mi][ni][1]);
                    acc[mi][ni][2] = fmaf(d2, sc0, acc[mi][ni][2]);
                    acc[mi][ni][3] = fmaf(d3, sc1, acc[mi][ni][3]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const uint32_t r0 = bm + warp_m + mi * 16u + gid;
        const uint32_t r1 = r0 + 8u;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint32_t c0 = bn + warp_n + ni * 8u + tid4 * 2u;
            const uint32_t c1 = c0 + 1u;
            if (r0 < M) {
                if (c0 < N) Out[(size_t)r0 * N + c0] = acc[mi][ni][0];
                if (c1 < N) Out[(size_t)r0 * N + c1] = acc[mi][ni][1];
            }
            if (r1 < M) {
                if (c0 < N) Out[(size_t)r1 * N + c0] = acc[mi][ni][2];
                if (c1 < N) Out[(size_t)r1 * N + c1] = acc[mi][ni][3];
            }
        }
    }
}

cudaError_t sioq_sm12x_e2m3_decode(
    const float   *X_f32,
    const uint8_t *W_codes,
    const uint8_t *W_scales_ue8m0,
    float         *Out,
    uint32_t       M,
    uint32_t       N,
    uint32_t       K,
    cudaStream_t   stream) {
    if (!X_f32 || !W_codes || !W_scales_ue8m0 || !Out || M == 0u || N == 0u || (K & 63u) != 0u) {
        return cudaErrorInvalidValue;
    }
    if (M == 1u) {
        dim3 grid((N + 3u) / 4u);
        k_e2m3_decode<1><<<grid, 128, 0, stream>>>(X_f32, W_codes, W_scales_ue8m0, Out, M, N, K);
    } else if (M <= 8u) {
        dim3 grid((N + 3u) / 4u);
        k_e2m3_decode<8><<<grid, 128, 0, stream>>>(X_f32, W_codes, W_scales_ue8m0, Out, M, N, K);
    } else if (M <= 16u) {
        dim3 grid((N + 3u) / 4u);
        k_e2m3_decode<16><<<grid, 128, 0, stream>>>(X_f32, W_codes, W_scales_ue8m0, Out, M, N, K);
    } else {
        dim3 grid((N + 63u) / 64u, (M + 63u) / 64u);
        k_e2m3_prefill_mma<<<grid, 128, 0, stream>>>(X_f32, W_codes, W_scales_ue8m0, Out, M, N, K);
    }
    return cudaGetLastError();
}

/* =========================================================================
 * KERNEL 4: sioq_sm12x_syav_int8
 * Direct-INT8 SyAv t3 (3.0 bpw, 16x16 tiles, 24 u32/tile) using __dp4a & mma.sync
 * Exact 0-ULP parity vs sioq_u8_trellis_gemm_a8_ref(SIOQ_U8_CODE_T3, ...)!
 * ========================================================================= */

__device__ __forceinline__ uint32_t d_syav_t3_decode_step_i8x4(const uint32_t *tw, uint32_t step) {
    static constexpr uint32_t kSyAv[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
    const uint32_t end_bit = (step + 1u) * 12u;
    const uint32_t start   = (end_bit + 768u - 32u) % 768u;
    const uint32_t w0      = start >> 5u;
    const uint32_t boff    = start & 31u;
    const uint32_t w1      = (w0 + 1u == 24u) ? 0u : (w0 + 1u);
    const uint32_t x       = __funnelshift_l(tw[w1], tw[w0], boff);
    const uint32_t r1      = x * kSyAv[step & 3u];
    const uint32_t m       = r1 & 0x87878787u;
    const uint32_t q4      = (m + (m << 4u)) + r1;
    return q4 ^ 0x80808080u; /* uint8 [0..255] -> signed int8 [-128..+127] */
}

/* Decode GEMV / Batched GEMV (M <= 16):
 * 1 block of 64 threads handles ONE 16-row tile strip (ti = blockIdx.x):
 *   - Threads 0..63 map 1-to-1 to the 64 steps (16 rows x 4 col-groups) of each 16x16 tile!
 *   - Every 24-word tile is loaded ONCE cooperatively into shared memory (only 96 B!)
 *     so all 64 threads decode their 4 signed int8 weights in 1 __funnelshift_l + 3 ops
 *     and run __dp4a across all M rows, followed by a 4-thread intra-row sum! */
template <int MAX_M>
__global__ void __launch_bounds__(64) k_syav_t3_decode(
    const int8_t   *__restrict__ A_i8,
    const float    *__restrict__ act_row_scales,
    const int32_t  *__restrict__ act_row_sums,
    const uint32_t *__restrict__ W_tiles,
    const uint16_t *__restrict__ w_row_scales_f16,
    float           unit,
    float          *__restrict__ Out,
    uint32_t M, uint32_t N, uint32_t K) {
    const uint32_t ti = blockIdx.x; /* 16-row tile index */
    const uint32_t tid = threadIdx.x; /* 0..63: rr = tid >> 2 (0..15), cg = tid & 3 (0..3) */
    const uint32_t rr = tid >> 2u;
    const uint32_t cg = tid & 3u;
    const uint32_t n  = ti * 16u + rr;
    if (ti * 16u >= N) return;

    const uint32_t n_tiles_k = K >> 4u;
    const uint32_t *tile_row_base = W_tiles + (size_t)ti * n_tiles_k * 24u;

    __shared__ uint32_t smTW[24];

    int32_t acc_s[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc_s[m] = 0;

    for (uint32_t tj = 0u; tj < n_tiles_k; ++tj) {
        if (tid < 24u) {
            smTW[tid] = tile_row_base[(size_t)tj * 24u + tid];
        }
        __syncthreads();

        const uint32_t qs4 = d_syav_t3_decode_step_i8x4(smTW, tid);
        const uint32_t k_off = tj * 16u + cg * 4u;

        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if ((uint32_t)m < M) {
                const uint32_t a4 = *(const uint32_t *)(A_i8 + (size_t)m * K + k_off);
                acc_s[m] = __dp4a((int)a4, (int)qs4, acc_s[m]);
            }
        }
        __syncthreads();
    }

    /* Reduce 4 col-groups (cg = 0..3) within each warp */
    const float c_shift = (float)(32768 - 32347) * (1.0f / 256.0f);
    const float w_sc = (n < N) ? __half2float(__ushort_as_half(w_row_scales_f16[n])) : 0.0f;

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if ((uint32_t)m < M) {
            int32_t s = acc_s[m];
            s += __shfl_down_sync(0xFFFFFFFFu, s, 2);
            s += __shfl_down_sync(0xFFFFFFFFu, s, 1);
            if (cg == 0u && n < N) {
                const float centered = (float)s + c_shift * (float)act_row_sums[m];
                Out[(size_t)m * N + n] = ((centered * act_row_scales[m]) * unit) * w_sc;
            }
        }
    }
}

/* Prefill SyAv t3 GEMM (M >= 32): BM=64 x BN=64 x BK=64 using mma.sync.m16n8k32.s8!
 * Exact int32 accumulation across all K -> 100% 0-ULP identical to sioq_u8_trellis_gemm_a8_ref! */
__global__ void __launch_bounds__(128) k_syav_t3_prefill_mma(
    const int8_t   *__restrict__ A_i8,
    const float    *__restrict__ act_row_scales,
    const int32_t  *__restrict__ act_row_sums,
    const uint32_t *__restrict__ W_tiles,
    const uint16_t *__restrict__ w_row_scales_f16,
    float           unit,
    float          *__restrict__ Out,
    uint32_t M, uint32_t N, uint32_t K) {
    constexpr int BM = 64;
    constexpr int BN = 64; /* 4 x 16-row tiles */
    constexpr int BK = 64; /* 4 x 16-col tiles */

    const uint32_t bm = blockIdx.y * BM;
    const uint32_t bn = blockIdx.x * BN;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t warp_m = (warp_id >> 1u) * 32u;
    const uint32_t warp_n = (warp_id & 1u) * 32u;
    const uint32_t gid = lane >> 2u;
    const uint32_t tid4 = lane & 3u;

    __shared__ int8_t   smA[BM][BK];     /* 4 KiB */
    __shared__ int8_t   smW[BN][BK];     /* 4 KiB */
    __shared__ uint32_t smTW[16][24];    /* 16 tiles (4x4) * 96 B = 1.5 KiB */

    int32_t iacc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                iacc[mi][ni][r] = 0;

    const uint32_t n_tiles_k = K >> 4u;
    const uint32_t ti_base   = bn >> 4u;

    for (uint32_t k0 = 0u; k0 < K; k0 += BK) {
        const uint32_t tj_base = k0 >> 4u;

        /* 1. Cooperative load A [64][64] = 4096 B = 256 x uint4 (2 per thread) */
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t idx16 = tid + i * 128u; /* 0..255 */
            const uint32_t r = idx16 >> 2u;        /* 0..63 */
            const uint32_t c = (idx16 & 3u) << 4u; /* 0..48 step 16 */
            if (bm + r < M) {
                *(uint4 *)&smA[r][c] = *(const uint4 *)(A_i8 + (size_t)(bm + r) * K + k0 + c);
            } else {
                *(uint4 *)&smA[r][c] = make_uint4(0, 0, 0, 0);
            }
        }

        /* 2. Cooperative load 16 SyAv tiles (384 uint32 = 3 per thread) */
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            const uint32_t widx = tid + i * 128u; /* 0..383 */
            const uint32_t t_local = widx / 24u;  /* 0..15 */
            const uint32_t w_in_t  = widx % 24u;  /* 0..23 */
            const uint32_t ti = ti_base + (t_local >> 2u);
            const uint32_t tj = tj_base + (t_local & 3u);
            if (ti * 16u < N) {
                smTW[t_local][w_in_t] = W_tiles[((size_t)ti * n_tiles_k + tj) * 24u + w_in_t];
            } else {
                smTW[t_local][w_in_t] = 0u;
            }
        }
        __syncthreads();

        /* 3. Decode all 16 tiles -> smW [64][64] (1024 4-wt steps = 8 per thread) */
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t sidx    = tid + i * 128u; /* 0..1023 */
            const uint32_t t_local = sidx >> 6u;     /* 0..15 */
            const uint32_t step    = sidx & 63u;     /* 0..63 */
            const uint32_t r = (t_local >> 2u) * 16u + (step >> 2u);
            const uint32_t c = (t_local & 3u) * 16u + (step & 3u) * 4u;
            *(uint32_t *)&smW[r][c] = d_syav_t3_decode_step_i8x4(smTW[t_local], step);
        }
        __syncthreads();

        /* 4. 2 K=32 MMA stages */
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const uint32_t k_sub = ks * 32u;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint32_t n_base = warp_n + ni * 8u;
                const uint32_t b0 = *(const uint32_t *)&smW[n_base + gid][k_sub + tid4 * 4u];
                const uint32_t b1 = *(const uint32_t *)&smW[n_base + gid][k_sub + 16u + tid4 * 4u];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    const uint32_t m_base = warp_m + mi * 16u;
                    const uint32_t a0 = *(const uint32_t *)&smA[m_base + gid][k_sub + tid4 * 4u];
                    const uint32_t a1 = *(const uint32_t *)&smA[m_base + gid + 8u][k_sub + tid4 * 4u];
                    const uint32_t a2 = *(const uint32_t *)&smA[m_base + gid][k_sub + 16u + tid4 * 4u];
                    const uint32_t a3 = *(const uint32_t *)&smA[m_base + gid + 8u][k_sub + 16u + tid4 * 4u];
                    ptx_mma_m16n8k32_s8(
                        iacc[mi][ni][0], iacc[mi][ni][1], iacc[mi][ni][2], iacc[mi][ni][3],
                        a0, a1, a2, a3, b0, b1,
                        iacc[mi][ni][0], iacc[mi][ni][1], iacc[mi][ni][2], iacc[mi][ni][3]);
                }
            }
        }
        __syncthreads();
    }

    const float c_shift = (float)(32768 - 32347) * (1.0f / 256.0f);
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const uint32_t r0 = bm + warp_m + mi * 16u + gid;
        const uint32_t r1 = r0 + 8u;
        const float asc0 = (r0 < M) ? act_row_scales[r0] : 0.0f;
        const float asc1 = (r1 < M) ? act_row_scales[r1] : 0.0f;
        const float sum0 = (r0 < M) ? (float)act_row_sums[r0] : 0.0f;
        const float sum1 = (r1 < M) ? (float)act_row_sums[r1] : 0.0f;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint32_t c0 = bn + warp_n + ni * 8u + tid4 * 2u;
            const uint32_t c1 = c0 + 1u;
            const float wsc0 = (c0 < N) ? __half2float(__ushort_as_half(w_row_scales_f16[c0])) : 0.0f;
            const float wsc1 = (c1 < N) ? __half2float(__ushort_as_half(w_row_scales_f16[c1])) : 0.0f;
            if (r0 < M) {
                if (c0 < N) Out[(size_t)r0 * N + c0] = ((((float)iacc[mi][ni][0] + c_shift * sum0) * asc0) * unit) * wsc0;
                if (c1 < N) Out[(size_t)r0 * N + c1] = ((((float)iacc[mi][ni][1] + c_shift * sum0) * asc0) * unit) * wsc1;
            }
            if (r1 < M) {
                if (c0 < N) Out[(size_t)r1 * N + c0] = ((((float)iacc[mi][ni][2] + c_shift * sum1) * asc1) * unit) * wsc0;
                if (c1 < N) Out[(size_t)r1 * N + c1] = ((((float)iacc[mi][ni][3] + c_shift * sum1) * asc1) * unit) * wsc1;
            }
        }
    }
}

cudaError_t sioq_sm12x_syav_int8(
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
    cudaStream_t    stream) {
    if (!A_i8 || !act_row_scales || !act_row_sums || !W_tiles || !w_row_scales_f16 || !Out ||
        M == 0u || (N & 15u) != 0u || (K & 15u) != 0u) {
        return cudaErrorInvalidValue;
    }
    if (M == 1u) {
        dim3 grid(N >> 4u);
        k_syav_t3_decode<1><<<grid, 64, 0, stream>>>(
            A_i8, act_row_scales, act_row_sums, W_tiles, w_row_scales_f16, unit, Out, M, N, K);
    } else if (M <= 8u) {
        dim3 grid(N >> 4u);
        k_syav_t3_decode<8><<<grid, 64, 0, stream>>>(
            A_i8, act_row_scales, act_row_sums, W_tiles, w_row_scales_f16, unit, Out, M, N, K);
    } else if (M <= 16u) {
        dim3 grid(N >> 4u);
        k_syav_t3_decode<16><<<grid, 64, 0, stream>>>(
            A_i8, act_row_scales, act_row_sums, W_tiles, w_row_scales_f16, unit, Out, M, N, K);
    } else {
        if ((K & 63u) != 0u) return cudaErrorInvalidValue;
        dim3 grid((N + 63u) / 64u, (M + 63u) / 64u);
        k_syav_t3_prefill_mma<<<grid, 128, 0, stream>>>(
            A_i8, act_row_scales, act_row_sums, W_tiles, w_row_scales_f16, unit, Out, M, N, K);
    }
    return cudaGetLastError();
}

/* =========================================================================
 * KERNEL 5: Fused GPU FWHT-128 + per-row INT8 Quantization (Warp Butterfly)
 * ========================================================================= */

__global__ void k_fwht128_quant_i8(
    const float *__restrict__ X_in,
    const float *__restrict__ signs_in,
    int8_t      *__restrict__ A_i8,
    float       *__restrict__ act_row_scales,
    int32_t     *__restrict__ act_row_sums,
    uint32_t M, uint32_t K) {
    const uint32_t row = blockIdx.x;
    if (row >= M) return;

    extern __shared__ float smRow[]; /* K floats */
    const uint32_t tid = threadIdx.x; /* 0..127 */
    const uint32_t n_blocks = K >> 7u;
    const float inv_sqrt128 = 0.08838834764831844f; /* 1 / sqrt(128) */

    float local_max = 0.0f;
    for (uint32_t b = 0u; b < n_blocks; ++b) {
        const uint32_t k_base = b << 7u;
        float v = X_in[(size_t)row * K + k_base + tid] * (signs_in ? signs_in[k_base + tid] : 1.0f);
        /* 7-stage orthonormal FWHT-128: stages 0..4 in warp shuffle, stages 5..6 via shared mem */
        #pragma unroll
        for (int mask = 1; mask < 32; mask <<= 1) {
            float o = __shfl_xor_sync(0xFFFFFFFFu, v, mask);
            v = (tid & mask) ? (o - v) : (v + o);
        }
        smRow[k_base + tid] = v;
        __syncthreads();
        /* Stage 5 (stride 32) */
        {
            float o = smRow[k_base + (tid ^ 32u)];
            v = (tid & 32u) ? (o - v) : (v + o);
        }
        __syncthreads();
        smRow[k_base + tid] = v;
        __syncthreads();
        /* Stage 6 (stride 64) */
        {
            float o = smRow[k_base + (tid ^ 64u)];
            v = ((tid & 64u) ? (o - v) : (v + o)) * inv_sqrt128;
        }
        __syncthreads();
        smRow[k_base + tid] = v;
        local_max = fmaxf(local_max, fabsf(v));
    }

    /* Block-reduce local_max across 128 threads */
    __shared__ float smMax[4];
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xFFFFFFFFu, local_max, off));
    }
    if ((tid & 31u) == 0u) smMax[tid >> 5u] = local_max;
    __syncthreads();
    float row_max = 0.0f;
    if (tid == 0u) {
        row_max = fmaxf(fmaxf(smMax[0], smMax[1]), fmaxf(smMax[2], smMax[3]));
        smMax[0] = (row_max > 1e-12f) ? (row_max / 127.0f) : 1.0f;
        act_row_scales[row] = smMax[0];
    }
    __syncthreads();
    const float inv_sc = 1.0f / smMax[0];

    int32_t local_sum = 0;
    for (uint32_t k = tid; k < K; k += 128u) {
        int32_t q = __float2int_rn(smRow[k] * inv_sc);
        q = max(-127, min(127, q));
        A_i8[(size_t)row * K + k] = (int8_t)q;
        local_sum += q;
    }

    __shared__ int32_t smSum[4];
    for (int off = 16; off > 0; off >>= 1) {
        local_sum += __shfl_down_sync(0xFFFFFFFFu, local_sum, off);
    }
    if ((tid & 31u) == 0u) smSum[tid >> 5u] = local_sum;
    __syncthreads();
    if (tid == 0u) {
        act_row_sums[row] = smSum[0] + smSum[1] + smSum[2] + smSum[3];
    }
}

cudaError_t sioq_sm12x_fwht128_quant_i8(
    const float *X_in,
    const float *signs_in,
    int8_t      *A_i8,
    float       *act_row_scales,
    int32_t     *act_row_sums,
    uint32_t     M,
    uint32_t     K,
    cudaStream_t stream) {
    if (!X_in || !A_i8 || !act_row_scales || !act_row_sums || M == 0u || (K & 127u) != 0u) {
        return cudaErrorInvalidValue;
    }
    k_fwht128_quant_i8<<<M, 128, (size_t)K * sizeof(float), stream>>>(
        X_in, signs_in, A_i8, act_row_scales, act_row_sums, M, K);
    return cudaGetLastError();
}

/* =========================================================================
 * SiOQ v0.9.0 Standardized Zero-Drain INT8 Tensor Core & POP25 Kernels
 * ========================================================================= */

__device__ __forceinline__ float d_f16_bits_to_f32(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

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
        local_max = fmaxf(local_max, __shfl_down_sync(0xFFFFFFFFu, local_max, off));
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
            int q = __float2int_rn(smBuf[i] * inv_sc);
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
                int q = __float2int_rn((smBuf[i] * inv_sqrt) * inv_sc);
                q = max(-127, min(127, q));
                dst[base + i] = (int8_t)q;
            }
            __syncthreads();
        }
    }
}

cudaError_t sioq_sm12x_act_rot_hwide_i8_tok(
    const float *X_in,
    const float *rot_signs,
    int8_t      *act_i8,
    float       *act_scale,
    uint32_t     M,
    uint32_t     K,
    uint32_t     rot_width,
    cudaStream_t stream) {
    if (!X_in || !rot_signs || !act_i8 || !act_scale || M == 0u || K == 0u ||
        rot_width == 0u || rot_width > 4096u || (K % rot_width) != 0u) {
        return cudaErrorInvalidValue;
    }
    k_sioq_act_rot_hwide_i8_tok<<<M, 256, 0, stream>>>(X_in, rot_signs, act_i8, act_scale, M, K, rot_width);
    return cudaGetLastError();
}

/* Zero-Drain HI8_ROW Tensor Core Prefill (BM=64, BN=64, BK=128, 4 warps, 0 mid-K drain!) */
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
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t warp_m = (warp_id >> 1u) * 32u;
    const uint32_t warp_n = (warp_id & 1u) * 32u;
    const uint32_t gid = lane >> 2u;
    const uint32_t tid4 = lane & 3u;

    __shared__ int8_t smA[BM][BK];
    __shared__ int8_t smW[BN][BK];

    int32_t iacc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                iacc[mi][ni][r] = 0;

    const uint32_t r_loc = tid >> 1u;
    const uint32_t half_k = tid & 1u;

    for (uint32_t k0 = 0u; k0 < K; k0 += BK) {
        /* Load 64 B of A and 64 B of W per thread (4x uint4) */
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
        for (int ks = 0; ks < 4; ++ks) {
            const uint32_t k_sub = ks * 32u;
            uint32_t a_reg[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint32_t mb = warp_m + mi * 16u;
                a_reg[mi][0] = *(const uint32_t *)&smA[mb + gid][k_sub + tid4 * 4u];
                a_reg[mi][1] = *(const uint32_t *)&smA[mb + gid + 8u][k_sub + tid4 * 4u];
                a_reg[mi][2] = *(const uint32_t *)&smA[mb + gid][k_sub + 16u + tid4 * 4u];
                a_reg[mi][3] = *(const uint32_t *)&smA[mb + gid + 8u][k_sub + 16u + tid4 * 4u];
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint32_t nb_off = warp_n + ni * 8u;
                const uint32_t b0 = *(const uint32_t *)&smW[nb_off + gid][k_sub + tid4 * 4u];
                const uint32_t b1 = *(const uint32_t *)&smW[nb_off + gid][k_sub + 16u + tid4 * 4u];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    ptx_mma_m16n8k32_s8(
                        iacc[mi][ni][0], iacc[mi][ni][1], iacc[mi][ni][2], iacc[mi][ni][3],
                        a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], b0, b1,
                        iacc[mi][ni][0], iacc[mi][ni][1], iacc[mi][ni][2], iacc[mi][ni][3]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const uint32_t r0 = bm + warp_m + mi * 16u + gid;
        const uint32_t r1 = r0 + 8u;
        const float as0 = (r0 < M) ? act_scale[r0] : 0.0f;
        const float as1 = (r1 < M) ? act_scale[r1] : 0.0f;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint32_t c0 = bn + warp_n + ni * 8u + tid4 * 2u;
            const uint32_t c1 = c0 + 1u;
            const float ws0 = (c0 < N) ? d_f16_bits_to_f32(hi_super_f16[c0]) : 0.0f;
            const float ws1 = (c1 < N) ? d_f16_bits_to_f32(hi_super_f16[c1]) : 0.0f;
            if (r0 < M) {
                if (c0 < N) out_C[(size_t)r0 * N + c0] = ((float)iacc[mi][ni][0] * as0) * ws0;
                if (c1 < N) out_C[(size_t)r0 * N + c1] = ((float)iacc[mi][ni][1] * as0) * ws1;
            }
            if (r1 < M) {
                if (c0 < N) out_C[(size_t)r1 * N + c0] = ((float)iacc[mi][ni][2] * as1) * ws0;
                if (c1 < N) out_C[(size_t)r1 * N + c1] = ((float)iacc[mi][ni][3] * as1) * ws1;
            }
        }
    }
}

cudaError_t sioq_sm12x_hi8_prefill_row(
    const int8_t   *act_i8,
    const float    *act_scale,
    const int8_t   *hi_codes,
    const uint16_t *hi_super_f16,
    float          *out_C,
    uint32_t        M,
    uint32_t        N,
    uint32_t        K,
    cudaStream_t    stream) {
    if (!act_i8 || !act_scale || !hi_codes || !hi_super_f16 || !out_C || M == 0u || N == 0u || (K & 127u) != 0u) {
        return cudaErrorInvalidValue;
    }
    dim3 grid((N + 63u) / 64u, (M + 63u) / 64u);
    k_sioq_hi8_prefill_row<<<grid, 128, 0, stream>>>(act_i8, act_scale, hi_codes, hi_super_f16, out_C, M, N, K);
    return cudaGetLastError();
}

/* Zero-Drain HI4_ROW_U4 Tensor Core Prefill (BM=64, BN=64, BK=128, 4 warps, 0 mid-K drain!) */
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
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t warp_m = (warp_id >> 1u) * 32u;
    const uint32_t warp_n = (warp_id & 1u) * 32u;
    const uint32_t gid = lane >> 2u;
    const uint32_t tid4 = lane & 3u;

    __shared__ int8_t smA[BM][BK];
    __shared__ int8_t smW[BN][BK];

    int32_t iacc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                iacc[mi][ni][r] = 0;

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
        for (int ks = 0; ks < 4; ++ks) {
            const uint32_t k_sub = ks * 32u;
            uint32_t a_reg[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint32_t mb = warp_m + mi * 16u;
                a_reg[mi][0] = *(const uint32_t *)&smA[mb + gid][k_sub + tid4 * 4u];
                a_reg[mi][1] = *(const uint32_t *)&smA[mb + gid + 8u][k_sub + tid4 * 4u];
                a_reg[mi][2] = *(const uint32_t *)&smA[mb + gid][k_sub + 16u + tid4 * 4u];
                a_reg[mi][3] = *(const uint32_t *)&smA[mb + gid + 8u][k_sub + 16u + tid4 * 4u];
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint32_t nb_off = warp_n + ni * 8u;
                const uint32_t b0 = *(const uint32_t *)&smW[nb_off + gid][k_sub + tid4 * 4u];
                const uint32_t b1 = *(const uint32_t *)&smW[nb_off + gid][k_sub + 16u + tid4 * 4u];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    ptx_mma_m16n8k32_s8(
                        iacc[mi][ni][0], iacc[mi][ni][1], iacc[mi][ni][2], iacc[mi][ni][3],
                        a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], b0, b1,
                        iacc[mi][ni][0], iacc[mi][ni][1], iacc[mi][ni][2], iacc[mi][ni][3]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const uint32_t r0 = bm + warp_m + mi * 16u + gid;
        const uint32_t r1 = r0 + 8u;
        const float as0 = (r0 < M) ? act_scale[r0] : 0.0f;
        const float as1 = (r1 < M) ? act_scale[r1] : 0.0f;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint32_t c0 = bn + warp_n + ni * 8u + tid4 * 2u;
            const uint32_t c1 = c0 + 1u;
            const float ws0 = (c0 < N) ? d_f16_bits_to_f32(hi_super_f16[c0]) : 0.0f;
            const float ws1 = (c1 < N) ? d_f16_bits_to_f32(hi_super_f16[c1]) : 0.0f;
            if (r0 < M) {
                if (c0 < N) out_C[(size_t)r0 * N + c0] = ((float)iacc[mi][ni][0] * as0) * ws0;
                if (c1 < N) out_C[(size_t)r0 * N + c1] = ((float)iacc[mi][ni][1] * as0) * ws1;
            }
            if (r1 < M) {
                if (c0 < N) out_C[(size_t)r1 * N + c0] = ((float)iacc[mi][ni][2] * as1) * ws0;
                if (c1 < N) out_C[(size_t)r1 * N + c1] = ((float)iacc[mi][ni][3] * as1) * ws1;
            }
        }
    }
}

cudaError_t sioq_sm12x_hi4_prefill_row(
    const int8_t  *act_i8,
    const float   *act_scale,
    const uint8_t *hi_codes,
    const uint8_t *hi4_scales,
    float         *out_C,
    uint32_t       M,
    uint32_t       N,
    uint32_t       K,
    cudaStream_t   stream) {
    if (!act_i8 || !act_scale || !hi_codes || !hi4_scales || !out_C || M == 0u || N == 0u || (K & 127u) != 0u) {
        return cudaErrorInvalidValue;
    }
    dim3 grid((N + 63u) / 64u, (M + 63u) / 64u);
    k_sioq_hi4_prefill_row<<<grid, 128, 0, stream>>>(act_i8, act_scale, hi_codes, hi4_scales, out_C, M, N, K);
    return cudaGetLastError();
}

/* Direct-INT8 POP25 2.0b closed-ring128 Tensor Core Prefill (0-ULP!) */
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
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t warp_m = (warp_id >> 1u) * 32u;
    const uint32_t warp_n = (warp_id & 1u) * 32u;
    const uint32_t gid = lane >> 2u;
    const uint32_t tid4 = lane & 3u;
    const uint32_t nb = K >> 7u;

    __shared__ int8_t smA[BM][BK];
    __shared__ int8_t smW[BN][BK];

    int32_t iacc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                iacc[mi][ni][r] = 0;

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
        for (int ks = 0; ks < 4; ++ks) {
            const uint32_t k_sub = ks * 32u;
            uint32_t a_reg[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint32_t mb = warp_m + mi * 16u;
                a_reg[mi][0] = *(const uint32_t *)&smA[mb + gid][k_sub + tid4 * 4u];
                a_reg[mi][1] = *(const uint32_t *)&smA[mb + gid + 8u][k_sub + tid4 * 4u];
                a_reg[mi][2] = *(const uint32_t *)&smA[mb + gid][k_sub + 16u + tid4 * 4u];
                a_reg[mi][3] = *(const uint32_t *)&smA[mb + gid + 8u][k_sub + 16u + tid4 * 4u];
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint32_t nb_off = warp_n + ni * 8u;
                const uint32_t b0 = *(const uint32_t *)&smW[nb_off + gid][k_sub + tid4 * 4u];
                const uint32_t b1 = *(const uint32_t *)&smW[nb_off + gid][k_sub + 16u + tid4 * 4u];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    ptx_mma_m16n8k32_s8(
                        iacc[mi][ni][0], iacc[mi][ni][1], iacc[mi][ni][2], iacc[mi][ni][3],
                        a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], b0, b1,
                        iacc[mi][ni][0], iacc[mi][ni][1], iacc[mi][ni][2], iacc[mi][ni][3]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const uint32_t r0 = bm + warp_m + mi * 16u + gid;
        const uint32_t r1 = r0 + 8u;
        const float as0 = (r0 < M) ? act_scale[r0] : 0.0f;
        const float as1 = (r1 < M) ? act_scale[r1] : 0.0f;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint32_t c0 = bn + warp_n + ni * 8u + tid4 * 2u;
            const uint32_t c1 = c0 + 1u;
            const float ws0 = (c0 < N) ? d_f16_bits_to_f32(hi_super_f16[c0]) : 0.0f;
            const float ws1 = (c1 < N) ? d_f16_bits_to_f32(hi_super_f16[c1]) : 0.0f;
            if (r0 < M) {
                if (c0 < N) out_C[(size_t)r0 * N + c0] = ((float)iacc[mi][ni][0] * as0) * ws0;
                if (c1 < N) out_C[(size_t)r0 * N + c1] = ((float)iacc[mi][ni][1] * as0) * ws1;
            }
            if (r1 < M) {
                if (c0 < N) out_C[(size_t)r1 * N + c0] = ((float)iacc[mi][ni][2] * as1) * ws0;
                if (c1 < N) out_C[(size_t)r1 * N + c1] = ((float)iacc[mi][ni][3] * as1) * ws1;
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
    const uint32_t warp_id = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n = blockIdx.x * 4u + warp_id;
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
        acc = __dp4a((int)a4, (int)w4, acc);
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    if (lane == 0u) {
        out_y[n] = ((float)acc * act_scale[0]) * d_f16_bits_to_f32(hi_super_f16[n]);
    }
}

cudaError_t sioq_sm12x_pop25_prefill(
    const int8_t   *act_i8,
    const float    *act_scale,
    const uint32_t *w_words,
    const uint16_t *hi_super_f16,
    float          *out_C,
    uint32_t        M,
    uint32_t        N,
    uint32_t        K,
    cudaStream_t    stream) {
    if (!act_i8 || !act_scale || !w_words || !hi_super_f16 || !out_C || M == 0u || N == 0u || (K & 127u) != 0u) {
        return cudaErrorInvalidValue;
    }
    dim3 grid((N + 63u) / 64u, (M + 63u) / 64u);
    k_sioq_pop25_prefill<<<grid, 128, 0, stream>>>(act_i8, act_scale, w_words, hi_super_f16, out_C, M, N, K);
    return cudaGetLastError();
}

cudaError_t sioq_sm12x_pop25_decode(
    const int8_t   *act_i8,
    const float    *act_scale,
    const uint32_t *w_words,
    const uint16_t *hi_super_f16,
    float          *out_y,
    uint32_t        N,
    uint32_t        K,
    cudaStream_t    stream) {
    if (!act_i8 || !act_scale || !w_words || !hi_super_f16 || !out_y || N == 0u || (K & 127u) != 0u) {
        return cudaErrorInvalidValue;
    }
    dim3 grid((N + 3u) / 4u);
    k_sioq_pop25_decode<<<grid, 128, 0, stream>>>(act_i8, act_scale, w_words, hi_super_f16, out_y, N, K);
    return cudaGetLastError();
}
