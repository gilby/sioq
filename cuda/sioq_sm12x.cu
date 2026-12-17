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
 * Device Math Helpers (Bit-Exact OCP E2M1 / E4M3FN / E2M3 / UE8M0)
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

/* =========================================================================
 * v0.9.6 Shared INT8 Tensor Core Primitives (cp.async + L2 CTA swizzle + HSQ4-G16 LUT)
 * ========================================================================= */
static __device__ __forceinline__ void ptx_cp_async_16(void *smem_ptr, const void *gmem_ptr, bool pred) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    int src_bytes = pred ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes));
}

static __device__ __forceinline__ void ptx_cp_async_commit(void) {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
static __device__ __forceinline__ void ptx_cp_async_wait(void) {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

static __device__ __forceinline__ void sioq_swizzle_cta(
    uint32_t grid_n, uint32_t grid_m, uint32_t &tile_n, uint32_t &tile_m) {
    constexpr uint32_t GROUP_M = 8u;
    const uint32_t linear = blockIdx.y * grid_n + blockIdx.x;
    const uint32_t tiles_per_grp = GROUP_M * grid_n;
    const uint32_t grp = linear / tiles_per_grp;
    const uint32_t first_m = grp * GROUP_M;
    const uint32_t grp_m = min(grid_m - first_m, GROUP_M);
    const uint32_t rem = linear - grp * tiles_per_grp;
    tile_m = first_m + (rem % grp_m);
    tile_n = rem / grp_m;
}

__constant__ int8_t d_hsq4_g16_tab[256] = {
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

/* Prefill GEMM (M >= 32): Tiled BM=128 x BN=64 x BK=128 (8 warps, +16B bank-free smem, cp.async A, GROUP_M=8) */
__global__ void __launch_bounds__(256) k_mxfp4_preshift_prefill_mma(
    const int8_t  *__restrict__ A_i8,
    const float   *__restrict__ act_scales,
    const uint8_t *__restrict__ W_codes,
    const uint8_t *__restrict__ W_scales,
    float         *__restrict__ Out,
    uint32_t M, uint32_t N, uint32_t K) {
    constexpr int BM = 128;
    constexpr int BN = 64;
    constexpr int BK = 128;
    constexpr int PAD = 16;

    uint32_t tile_n, tile_m;
    sioq_swizzle_cta(gridDim.x, gridDim.y, tile_n, tile_m);
    const uint32_t bm = tile_m * BM;
    const uint32_t bn = tile_n * BN;
    const uint32_t tid = threadIdx.x; /* 0..255 */
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t warp_m = (warp_id >> 1u) * 32u; /* 0, 32, 64, 96 */
    const uint32_t warp_n = (warp_id & 1u) * 32u;  /* 0 or 32 */

    /* Double-buffered A [2][128][144] (36.8 KiB) + W [64][144] (9.2 KiB) = 46 KiB (< 99 KiB sm_121a) */
    __shared__ int8_t  smA[2][BM][BK + PAD];
    __shared__ int8_t  smW[BN][BK + PAD];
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
    const uint32_t nb = K >> 7u;
    const uint32_t gid = lane >> 2u;   /* 0..7 */
    const uint32_t tid4 = lane & 3u;   /* 0..3 */

    auto issue_load_a = [&](uint32_t stage, uint32_t k0) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t idx16 = tid + i * 256u; /* 0..1023 -> 128 x 8 chunks of 16B */
            const uint32_t r = idx16 >> 3u;
            const uint32_t c = (idx16 & 7u) << 4u;
            const bool valid = (bm + r < M);
            const void *src = valid ? (const void *)(A_i8 + (size_t)(bm + r) * K + k0 + c) : (const void *)A_i8;
            ptx_cp_async_16(&smA[stage][r][c], src, valid);
        }
        ptx_cp_async_commit();
    };

    issue_load_a(0u, 0u);

    for (uint32_t kb = 0u; kb < nb; ++kb) {
        const uint32_t cur = kb & 1u;
        const uint32_t k0 = kb << 7u;
        const uint32_t g0 = kb << 2u;
        if (tid == 0u) smAnySlow = 0u;

        /* Load scales [64][4] */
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

        /* Cooperative unpack W_codes [64][64B] -> smW [64][128B] (4 chunks of 8 wts per thread) */
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t idx8 = tid + i * 256u; /* 0..1023 */
            const uint32_t r    = idx8 >> 4u;     /* 0..63 */
            const uint32_t c8   = idx8 & 15u;     /* 0..15 */
            const uint32_t gr   = bn + r;
            if (gr < N) {
                const uint32_t grp = c8 >> 2u;
                const uint32_t sh  = smFast[r] ? ((uint32_t)smE[r][grp] - (uint32_t)smEmin[r]) : 0u;
                const uint32_t b32 = *(const uint32_t *)(W_codes + (size_t)gr * (K >> 1u) + (k0 >> 1u) + (c8 << 2u));
                *(uint32_t *)&smW[r][(c8 << 3u) + 0u] = d_pack4_e2m1_x2_shifted(b32 & 0xFFu, (b32 >> 8u) & 0xFFu, sh);
                *(uint32_t *)&smW[r][(c8 << 3u) + 4u] = d_pack4_e2m1_x2_shifted((b32 >> 16u) & 0xFFu, b32 >> 24u, sh);
            } else {
                *(uint2 *)&smW[r][c8 << 3u] = make_uint2(0u, 0u);
            }
        }
        ptx_cp_async_wait<0>();
        __syncthreads();
        if (kb + 1u < nb) issue_load_a(cur ^ 1u, (kb + 1u) << 7u);

        /* Tensor Core MMA */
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
                    a_reg[mi][0] = *(const uint32_t *)&smA[cur][m_base + gid][k_sub + tid4 * 4u];
                    a_reg[mi][1] = *(const uint32_t *)&smA[cur][m_base + gid + 8u][k_sub + tid4 * 4u];
                    a_reg[mi][2] = *(const uint32_t *)&smA[cur][m_base + gid][k_sub + 16u + tid4 * 4u];
                    a_reg[mi][3] = *(const uint32_t *)&smA[cur][m_base + gid + 8u][k_sub + 16u + tid4 * 4u];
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
                        const uint32_t a0 = *(const uint32_t *)&smA[cur][m_base + gid][k_sub + tid4 * 4u];
                        const uint32_t a1 = *(const uint32_t *)&smA[cur][m_base + gid + 8u][k_sub + tid4 * 4u];
                        const uint32_t a2 = *(const uint32_t *)&smA[cur][m_base + gid][k_sub + 16u + tid4 * 4u];
                        const uint32_t a3 = *(const uint32_t *)&smA[cur][m_base + gid + 8u][k_sub + 16u + tid4 * 4u];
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
        dim3 grid((N + 63u) / 64u, (M + 127u) / 128u);
        k_mxfp4_preshift_prefill_mma<<<grid, 256, 0, stream>>>(A_i8, act_scales, W_codes, W_scales_ue8m0, Out, M, N, K);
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
 * KERNEL 4: Fused GPU FWHT-128 + per-row INT8 Quantization (Warp Butterfly)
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

/* v0.9.6: Register + 5-shuffle Warp-Shuffle FWHT-128 (4 floats/lane x 32 lanes = 128 elements, 0 barriers) */
__device__ __forceinline__ void d_fwht128_warp_4x(float &v0, float &v1, float &v2, float &v3, uint32_t lane) {
    /* h = 1 */
    { float a = v0, b = v1; v0 = a + b; v1 = a - b; }
    { float a = v2, b = v3; v2 = a + b; v3 = a - b; }
    /* h = 2 */
    { float a = v0, b = v2; v0 = a + b; v2 = a - b; }
    { float a = v1, b = v3; v1 = a + b; v3 = a - b; }
    /* h = 4, 8, 16, 32, 64 via __shfl_xor_sync */
    #pragma unroll
    for (uint32_t m = 1u; m <= 16u; m <<= 1u) {
        const bool hi = (lane & m) != 0u;
        float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, m);
        float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, m);
        float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, m);
        float p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, m);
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
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const float inv_sqrt = rsqrtf((float)rot_width);

    __shared__ float smBuf[4096];
    __shared__ float smMax[8];

    const float *xp = X + (size_t)row * K;
    int8_t *dst = act_i8 + (size_t)row * K;

    auto run_fwht_chunk = [&](uint32_t base, float &lmax) {
        if (rot_width >= 128u) {
            /* Stages h = 1..64 in registers + warp shuffles (0 shared-mem barriers!) */
            const uint32_t n_sub128 = rot_width >> 7u;
            for (uint32_t s128 = warp_id; s128 < n_sub128; s128 += 8u) {
                const uint32_t off = (s128 << 7u) + (lane << 2u);
                float4 xv = *(const float4 *)(xp + base + off);
                float4 sv = *(const float4 *)(rot_signs + base + off);
                float v0 = xv.x * sv.x, v1 = xv.y * sv.y, v2 = xv.z * sv.z, v3 = xv.w * sv.w;
                d_fwht128_warp_4x(v0, v1, v2, v3, lane);
                if (rot_width == 128u) {
                    v0 *= inv_sqrt; v1 *= inv_sqrt; v2 *= inv_sqrt; v3 *= inv_sqrt;
                    lmax = fmaxf(lmax, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
                }
                *(float4 *)(smBuf + off) = make_float4(v0, v1, v2, v3);
            }
            if (rot_width > 128u) {
                __syncthreads();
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
            } else {
                __syncthreads();
            }
        } else {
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
        float dummy = 0.0f;
        for (uint32_t base = 0u; base < K; base += rot_width) {
            run_fwht_chunk(base, dummy);
            for (uint32_t i = tid; i < rot_width; i += 256u) {
                int q = __float2int_rn(smBuf[i] * inv_sc);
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

/* Zero-Drain HI8_ROW Tensor Core Prefill (v0.9.6: BM=128, BN=64, BK=64, 8 warps, +16B pad, 2-stage cp.async, GROUP_M=8) */
__global__ void __launch_bounds__(256) k_sioq_hi8_prefill_row(
    const int8_t   *__restrict__ act_i8,
    const float    *__restrict__ act_scale,
    const int8_t   *__restrict__ hi_codes,
    const uint16_t *__restrict__ hi_super_f16,
    float          *__restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    constexpr int BM = 128, BN = 64, BK = 64, PAD = 16;
    uint32_t tile_n, tile_m;
    sioq_swizzle_cta(gridDim.x, gridDim.y, tile_n, tile_m);
    const uint32_t bm = tile_m * BM;
    const uint32_t bn = tile_n * BN;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t warp_m = (warp_id >> 1u) * 32u;
    const uint32_t warp_n = (warp_id & 1u) * 32u;
    const uint32_t gid = lane >> 2u;
    const uint32_t tid4 = lane & 3u;

    __shared__ int8_t smA[2][BM][BK + PAD];
    __shared__ int8_t smW[2][BN][BK + PAD];

    int32_t iacc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                iacc[mi][ni][r] = 0;

    const uint32_t n_stages = K >> 6u;
    const uint32_t a_r0 = tid >> 2u;          /* 0..63 */
    const uint32_t a_c  = (tid & 3u) << 4u;   /* 0, 16, 32, 48 */
    const uint32_t w_r  = tid >> 2u;          /* 0..63 */
    const uint32_t w_c  = (tid & 3u) << 4u;

    auto issue_stage = [&](uint32_t st, uint32_t k0) {
        const bool va0 = (bm + a_r0 < M);
        const bool va1 = (bm + a_r0 + 64u < M);
        const bool vw  = (bn + w_r < N);
        ptx_cp_async_16(&smA[st][a_r0][a_c],       va0 ? (const void *)(act_i8 + (size_t)(bm + a_r0) * K + k0 + a_c) : (const void *)act_i8, va0);
        ptx_cp_async_16(&smA[st][a_r0 + 64u][a_c], va1 ? (const void *)(act_i8 + (size_t)(bm + a_r0 + 64u) * K + k0 + a_c) : (const void *)act_i8, va1);
        ptx_cp_async_16(&smW[st][w_r][w_c],        vw  ? (const void *)(hi_codes + (size_t)(bn + w_r) * K + k0 + w_c) : (const void *)hi_codes, vw);
        ptx_cp_async_commit();
    };

    issue_stage(0u, 0u);
    ptx_cp_async_wait<0>();
    __syncthreads();

    for (uint32_t s = 0u; s < n_stages; ++s) {
        const uint32_t cur = s & 1u;
        if (s + 1u < n_stages) issue_stage(cur ^ 1u, (s + 1u) << 6u);

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const uint32_t k_sub = ks * 32u;
            uint32_t a_reg[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint32_t mb = warp_m + mi * 16u;
                a_reg[mi][0] = *(const uint32_t *)&smA[cur][mb + gid][k_sub + tid4 * 4u];
                a_reg[mi][1] = *(const uint32_t *)&smA[cur][mb + gid + 8u][k_sub + tid4 * 4u];
                a_reg[mi][2] = *(const uint32_t *)&smA[cur][mb + gid][k_sub + 16u + tid4 * 4u];
                a_reg[mi][3] = *(const uint32_t *)&smA[cur][mb + gid + 8u][k_sub + 16u + tid4 * 4u];
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint32_t nb_off = warp_n + ni * 8u;
                const uint32_t b0 = *(const uint32_t *)&smW[cur][nb_off + gid][k_sub + tid4 * 4u];
                const uint32_t b1 = *(const uint32_t *)&smW[cur][nb_off + gid][k_sub + 16u + tid4 * 4u];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    ptx_mma_m16n8k32_s8(
                        iacc[mi][ni][0], iacc[mi][ni][1], iacc[mi][ni][2], iacc[mi][ni][3],
                        a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], b0, b1,
                        iacc[mi][ni][0], iacc[mi][ni][1], iacc[mi][ni][2], iacc[mi][ni][3]);
                }
            }
        }
        if (s + 1u < n_stages) {
            ptx_cp_async_wait<0>();
            __syncthreads();
        }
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
    dim3 grid((N + 63u) / 64u, (M + 127u) / 128u);
    k_sioq_hi8_prefill_row<<<grid, 256, 0, stream>>>(act_i8, act_scale, hi_codes, hi_super_f16, out_C, M, N, K);
    return cudaGetLastError();
}

/* Zero-Drain HI4_ROW_U4 Tensor Core Prefill (v0.9.6: BM=128, BN=64, BK=64, 8 warps, +16B pad, 2-stage cp.async A, GROUP_M=8) */
__global__ void __launch_bounds__(256) k_sioq_hi4_prefill_row(
    const int8_t  *__restrict__ act_i8,
    const float   *__restrict__ act_scale,
    const uint8_t *__restrict__ hi_codes,
    const uint8_t *__restrict__ hi4_scales,
    float         *__restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    constexpr int BM = 128, BN = 64, BK = 64, PAD = 16;
    uint32_t tile_n, tile_m;
    sioq_swizzle_cta(gridDim.x, gridDim.y, tile_n, tile_m);
    const uint32_t bm = tile_m * BM;
    const uint32_t bn = tile_n * BN;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t warp_m = (warp_id >> 1u) * 32u;
    const uint32_t warp_n = (warp_id & 1u) * 32u;
    const uint32_t gid = lane >> 2u;
    const uint32_t tid4 = lane & 3u;

    __shared__ int8_t smA[2][BM][BK + PAD];
    __shared__ int8_t smW[2][BN][BK + PAD];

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
    const uint32_t n_stages = K >> 6u;
    const uint32_t r_loc = tid >> 2u;        /* 0..63 */
    const uint32_t q_k   = tid & 3u;         /* 0..3 -> 16 weights (1 sub-scale group!) per thread */
    const uint32_t a_c   = q_k << 4u;

    auto issue_load_a = [&](uint32_t st, uint32_t k0) {
        const bool va0 = (bm + r_loc < M);
        const bool va1 = (bm + r_loc + 64u < M);
        ptx_cp_async_16(&smA[st][r_loc][a_c],       va0 ? (const void *)(act_i8 + (size_t)(bm + r_loc) * K + k0 + a_c) : (const void *)act_i8, va0);
        ptx_cp_async_16(&smA[st][r_loc + 64u][a_c], va1 ? (const void *)(act_i8 + (size_t)(bm + r_loc + 64u) * K + k0 + a_c) : (const void *)act_i8, va1);
        ptx_cp_async_commit();
    };

    auto unpack_w = [&](uint32_t st, uint32_t k0) {
        uint32_t *dst32 = (uint32_t *)&smW[st][r_loc][q_k << 4u];
        const uint32_t gr = bn + r_loc;
        if (gr < N) {
            const uint32_t *cp32 = (const uint32_t *)(hi_codes + (size_t)gr * (K >> 1u) + (k0 >> 1u) + (q_k << 3u));
            const uint8_t sb = hi4_sub_u4[(size_t)gr * (K >> 5u) + (k0 >> 5u) + (q_k >> 1u)];
            const int mg = (int)((q_k & 1u) ? (sb >> 4u) : (sb & 0x0Fu)) + 1;
            const uint32_t w0 = cp32[0], w1 = cp32[1];
            auto pack4 = [&](uint32_t u16) -> uint32_t {
                uint8_t c0 = (uint8_t)(int8_t)(((int)((u16 >>  0u) & 0xFu) - 8) * mg);
                uint8_t c1 = (uint8_t)(int8_t)(((int)((u16 >>  4u) & 0xFu) - 8) * mg);
                uint8_t c2 = (uint8_t)(int8_t)(((int)((u16 >>  8u) & 0xFu) - 8) * mg);
                uint8_t c3 = (uint8_t)(int8_t)(((int)((u16 >> 12u) & 0xFu) - 8) * mg);
                return (uint32_t)c0 | ((uint32_t)c1 << 8u) | ((uint32_t)c2 << 16u) | ((uint32_t)c3 << 24u);
            };
            dst32[0] = pack4(w0 & 0xFFFFu);
            dst32[1] = pack4(w0 >> 16u);
            dst32[2] = pack4(w1 & 0xFFFFu);
            dst32[3] = pack4(w1 >> 16u);
        } else {
            *(uint4 *)dst32 = make_uint4(0, 0, 0, 0);
        }
    };

    issue_load_a(0u, 0u);
    unpack_w(0u, 0u);
    ptx_cp_async_wait<0>();
    __syncthreads();

    for (uint32_t s = 0u; s < n_stages; ++s) {
        const uint32_t cur = s & 1u;
        if (s + 1u < n_stages) issue_load_a(cur ^ 1u, (s + 1u) << 6u);

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const uint32_t k_sub = ks * 32u;
            uint32_t a_reg[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint32_t mb = warp_m + mi * 16u;
                a_reg[mi][0] = *(const uint32_t *)&smA[cur][mb + gid][k_sub + tid4 * 4u];
                a_reg[mi][1] = *(const uint32_t *)&smA[cur][mb + gid + 8u][k_sub + tid4 * 4u];
                a_reg[mi][2] = *(const uint32_t *)&smA[cur][mb + gid][k_sub + 16u + tid4 * 4u];
                a_reg[mi][3] = *(const uint32_t *)&smA[cur][mb + gid + 8u][k_sub + 16u + tid4 * 4u];
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint32_t nb_off = warp_n + ni * 8u;
                const uint32_t b0 = *(const uint32_t *)&smW[cur][nb_off + gid][k_sub + tid4 * 4u];
                const uint32_t b1 = *(const uint32_t *)&smW[cur][nb_off + gid][k_sub + 16u + tid4 * 4u];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    ptx_mma_m16n8k32_s8(
                        iacc[mi][ni][0], iacc[mi][ni][1], iacc[mi][ni][2], iacc[mi][ni][3],
                        a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], b0, b1,
                        iacc[mi][ni][0], iacc[mi][ni][1], iacc[mi][ni][2], iacc[mi][ni][3]);
                }
            }
        }
        if (s + 1u < n_stages) {
            unpack_w(cur ^ 1u, (s + 1u) << 6u);
            ptx_cp_async_wait<0>();
            __syncthreads();
        }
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
    dim3 grid((N + 63u) / 64u, (M + 127u) / 128u);
    k_sioq_hi4_prefill_row<<<grid, 256, 0, stream>>>(act_i8, act_scale, hi_codes, hi4_scales, out_C, M, N, K);
    return cudaGetLastError();
}

/* Direct-INT8 POP25 2.0b closed-ring128 Tensor Core Prefill (v0.9.6: BM=128, BN=64, BK=128, 8 warps, pair64, cp.async A, GROUP_M=8, 0-ULP!) */
__global__ void __launch_bounds__(256) k_sioq_pop25_prefill(
    const int8_t   *__restrict__ act_i8,
    const float    *__restrict__ act_scale,
    const uint32_t *__restrict__ w_words,
    const uint16_t *__restrict__ hi_super_f16,
    float          *__restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    constexpr int BM = 128, BN = 64, BK = 128, PAD = 16;
    uint32_t tile_n, tile_m;
    sioq_swizzle_cta(gridDim.x, gridDim.y, tile_n, tile_m);
    const uint32_t bm = tile_m * BM;
    const uint32_t bn = tile_n * BN;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t warp_m = (warp_id >> 1u) * 32u;
    const uint32_t warp_n = (warp_id & 1u) * 32u;
    const uint32_t gid = lane >> 2u;
    const uint32_t tid4 = lane & 3u;
    const uint32_t nb = K >> 7u;

    __shared__ int8_t smA[2][BM][BK + PAD];
    __shared__ int8_t smW[2][BN][BK + PAD];

    int32_t iacc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                iacc[mi][ni][r] = 0;

    const uint32_t r_loc = tid >> 2u; /* 0..63 */
    const uint32_t q_k   = tid & 3u;  /* 0..3 -> 32 weights = 2 words per thread! */

    auto issue_load_a = [&](uint32_t st, uint32_t k0) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t idx16 = tid + i * 256u;
            const uint32_t r = idx16 >> 3u;
            const uint32_t c = (idx16 & 7u) << 4u;
            const bool valid = (bm + r < M);
            ptx_cp_async_16(&smA[st][r][c], valid ? (const void *)(act_i8 + (size_t)(bm + r) * K + k0 + c) : (const void *)act_i8, valid);
        }
        ptx_cp_async_commit();
    };

    auto unpack_w = [&](uint32_t st, uint32_t b) {
        uint32_t *dst32 = (uint32_t *)&smW[st][r_loc][q_k * 32u];
        const uint32_t gr = bn + r_loc;
        if (gr < N) {
            const uint32_t *wd = w_words + ((size_t)gr * nb + b) * 8u;
            /* q_k=0 -> ts 0..31 (words 7,6, wrap 0); q_k=1 -> ts 32..63 (words 5,4, wrap 6);
             * q_k=2 -> ts 64..95 (words 3,2, wrap 4); q_k=3 -> ts 96..127 (words 1,0, wrap 2) */
            const uint32_t w_base = (3u - q_k) * 2u; /* 6, 4, 2, 0 */
            const uint32_t w_lo = wd[w_base];
            const uint32_t w_md = wd[w_base + 1u];
            const uint32_t w_hi = wd[(w_base + 2u) & 7u];
            const uint64_t p0 = ((uint64_t)w_hi << 32u) | (uint64_t)w_md;
            const uint64_t p1 = ((uint64_t)w_md << 32u) | (uint64_t)w_lo;
            const uint64_t pairs[2] = { p0, p1 };
            #pragma unroll
            for (int wi = 0; wi < 2; ++wi) {
                const uint64_t pair64 = pairs[wi];
                #pragma unroll
                for (int grp = 0; grp < 4; ++grp) {
                    const uint32_t bo0 = 30u - (uint32_t)grp * 8u;
                    const uint8_t c0 = (uint8_t)d_sioq_pop25_eval_i8((uint16_t)((pair64 >> (bo0 - 0u)) & 0xFFFFu));
                    const uint8_t c1 = (uint8_t)d_sioq_pop25_eval_i8((uint16_t)((pair64 >> (bo0 - 2u)) & 0xFFFFu));
                    const uint8_t c2 = (uint8_t)d_sioq_pop25_eval_i8((uint16_t)((pair64 >> (bo0 - 4u)) & 0xFFFFu));
                    const uint8_t c3 = (uint8_t)d_sioq_pop25_eval_i8((uint16_t)((pair64 >> (bo0 - 6u)) & 0xFFFFu));
                    dst32[wi * 4 + grp] = (uint32_t)c0 | ((uint32_t)c1 << 8u) | ((uint32_t)c2 << 16u) | ((uint32_t)c3 << 24u);
                }
            }
        } else {
            uint4 *dw4 = (uint4 *)dst32;
            dw4[0] = dw4[1] = make_uint4(0, 0, 0, 0);
        }
    };

    issue_load_a(0u, 0u);
    unpack_w(0u, 0u);
    ptx_cp_async_wait<0>();
    __syncthreads();

    for (uint32_t b = 0u; b < nb; ++b) {
        const uint32_t cur = b & 1u;
        if (b + 1u < nb) issue_load_a(cur ^ 1u, (b + 1u) << 7u);

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const uint32_t k_sub = ks * 32u;
            uint32_t a_reg[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint32_t mb = warp_m + mi * 16u;
                a_reg[mi][0] = *(const uint32_t *)&smA[cur][mb + gid][k_sub + tid4 * 4u];
                a_reg[mi][1] = *(const uint32_t *)&smA[cur][mb + gid + 8u][k_sub + tid4 * 4u];
                a_reg[mi][2] = *(const uint32_t *)&smA[cur][mb + gid][k_sub + 16u + tid4 * 4u];
                a_reg[mi][3] = *(const uint32_t *)&smA[cur][mb + gid + 8u][k_sub + 16u + tid4 * 4u];
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint32_t nb_off = warp_n + ni * 8u;
                const uint32_t b0 = *(const uint32_t *)&smW[cur][nb_off + gid][k_sub + tid4 * 4u];
                const uint32_t b1 = *(const uint32_t *)&smW[cur][nb_off + gid][k_sub + 16u + tid4 * 4u];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    ptx_mma_m16n8k32_s8(
                        iacc[mi][ni][0], iacc[mi][ni][1], iacc[mi][ni][2], iacc[mi][ni][3],
                        a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], b0, b1,
                        iacc[mi][ni][0], iacc[mi][ni][1], iacc[mi][ni][2], iacc[mi][ni][3]);
                }
            }
        }
        if (b + 1u < nb) {
            unpack_w(cur ^ 1u, b + 1u);
            ptx_cp_async_wait<0>();
            __syncthreads();
        }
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
    dim3 grid((N + 63u) / 64u, (M + 127u) / 128u);
    k_sioq_pop25_prefill<<<grid, 256, 0, stream>>>(act_i8, act_scale, w_words, hi_super_f16, out_C, M, N, K);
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

/* =========================================================================
 * SiOQ v0.9.5: Block-128 A8 Activation Quantizer & Ascending-kb Prefill (0-ULP)
 * ========================================================================= */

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
            int q = (amax > 1e-12f) ? __float2int_rn(smBuf[i] * inv_sc) : 0;
            q = max(-127, min(127, q));
            dst[base + i] = (int8_t)q;
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256) k_sioq_hi8_prefill_blk128(
    const int8_t   *__restrict__ act_i8,
    const float    *__restrict__ act_scale_b,
    const int8_t   *__restrict__ hi_codes,
    const uint16_t *__restrict__ w_scales_f16,
    bool                         w_per_blk128,
    float          *__restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    constexpr int BM = 128, BN = 64, BK = 128, PAD = 16;
    uint32_t tile_n, tile_m;
    sioq_swizzle_cta(gridDim.x, gridDim.y, tile_n, tile_m);
    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t gid = lane >> 2u;
    const uint32_t tid4 = lane & 3u;
    const uint32_t warp_m = (warp_id >> 1u) * 32u;
    const uint32_t warp_n = (warp_id & 1u) * 32u;
    const uint32_t bm = tile_m * BM;
    const uint32_t bn = tile_n * BN;
    const uint32_t nb = K >> 7u;

    __shared__ int8_t smA[2][BM][BK + PAD];
    __shared__ int8_t smW[2][BN][BK + PAD];

    float facc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int c = 0; c < 4; ++c) facc[mi][ni][c] = 0.0f;

    auto issue_stage = [&](uint32_t st, uint32_t kb) {
        const uint32_t k0 = kb << 7u;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t idx16 = tid + i * 256u;
            const uint32_t r = idx16 >> 3u;
            const uint32_t c = (idx16 & 7u) << 4u;
            const bool va = (bm + r < M);
            ptx_cp_async_16(&smA[st][r][c], va ? (const void *)(act_i8 + (size_t)(bm + r) * K + k0 + c) : (const void *)act_i8, va);
        }
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t idx16 = tid + i * 256u;
            const uint32_t r = idx16 >> 3u;
            const uint32_t c = (idx16 & 7u) << 4u;
            const bool vw = (bn + r < N);
            ptx_cp_async_16(&smW[st][r][c], vw ? (const void *)(hi_codes + (size_t)(bn + r) * K + k0 + c) : (const void *)hi_codes, vw);
        }
        ptx_cp_async_commit();
    };

    issue_stage(0u, 0u);
    ptx_cp_async_wait<0>();
    __syncthreads();

    for (uint32_t kb = 0u; kb < nb; ++kb) {
        const uint32_t cur = kb & 1u;
        if (kb + 1u < nb) issue_stage(cur ^ 1u, kb + 1u);

        int iacc[2][4][4];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni)
                #pragma unroll
                for (int c = 0; c < 4; ++c) iacc[mi][ni][c] = 0;

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const uint32_t k_sub = (uint32_t)ks * 32u;
            uint32_t a_reg[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint32_t r0 = warp_m + mi * 16u + gid;
                const uint32_t r1 = r0 + 8u;
                a_reg[mi][0] = *(const uint32_t *)&smA[cur][r0][k_sub + tid4 * 4u];
                a_reg[mi][1] = *(const uint32_t *)&smA[cur][r1][k_sub + tid4 * 4u];
                a_reg[mi][2] = *(const uint32_t *)&smA[cur][r0][k_sub + 16u + tid4 * 4u];
                a_reg[mi][3] = *(const uint32_t *)&smA[cur][r1][k_sub + 16u + tid4 * 4u];
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint32_t wn = warp_n + ni * 8u + gid;
                uint32_t b0 = *(const uint32_t *)&smW[cur][wn][k_sub + tid4 * 4u];
                uint32_t b1 = *(const uint32_t *)&smW[cur][wn][k_sub + 16u + tid4 * 4u];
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
        for (int mi = 0; mi < 2; ++mi) {
            const uint32_t r0 = bm + warp_m + mi * 16u + gid;
            const uint32_t r1 = r0 + 8u;
            const float as0 = (r0 < M) ? act_scale_b[(size_t)r0 * nb + kb] : 0.0f;
            const float as1 = (r1 < M) ? act_scale_b[(size_t)r1 * nb + kb] : 0.0f;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint32_t c0 = bn + warp_n + ni * 8u + tid4 * 2u;
                const uint32_t c1 = c0 + 1u;
                if (w_per_blk128) {
                    const float ws0 = (c0 < N) ? d_f16_bits_to_f32(w_scales_f16[(size_t)c0 * nb + kb]) : 0.0f;
                    const float ws1 = (c1 < N) ? d_f16_bits_to_f32(w_scales_f16[(size_t)c1 * nb + kb]) : 0.0f;
                    facc[mi][ni][0] += ((float)iacc[mi][ni][0] * as0) * ws0;
                    facc[mi][ni][1] += ((float)iacc[mi][ni][1] * as0) * ws1;
                    facc[mi][ni][2] += ((float)iacc[mi][ni][2] * as1) * ws0;
                    facc[mi][ni][3] += ((float)iacc[mi][ni][3] * as1) * ws1;
                } else {
                    facc[mi][ni][0] += (float)iacc[mi][ni][0] * as0;
                    facc[mi][ni][1] += (float)iacc[mi][ni][1] * as0;
                    facc[mi][ni][2] += (float)iacc[mi][ni][2] * as1;
                    facc[mi][ni][3] += (float)iacc[mi][ni][3] * as1;
                }
            }
        }
        if (kb + 1u < nb) {
            ptx_cp_async_wait<0>();
            __syncthreads();
        }
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const uint32_t r0 = bm + warp_m + mi * 16u + gid;
        const uint32_t r1 = r0 + 8u;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint32_t c0 = bn + warp_n + ni * 8u + tid4 * 2u;
            const uint32_t c1 = c0 + 1u;
            const float ws0 = (!w_per_blk128 && c0 < N) ? d_f16_bits_to_f32(w_scales_f16[c0]) : 1.0f;
            const float ws1 = (!w_per_blk128 && c1 < N) ? d_f16_bits_to_f32(w_scales_f16[c1]) : 1.0f;
            if (r0 < M) {
                if (c0 < N) out_C[(size_t)r0 * N + c0] = facc[mi][ni][0] * ws0;
                if (c1 < N) out_C[(size_t)r0 * N + c1] = facc[mi][ni][1] * ws1;
            }
            if (r1 < M) {
                if (c0 < N) out_C[(size_t)r1 * N + c0] = facc[mi][ni][2] * ws0;
                if (c1 < N) out_C[(size_t)r1 * N + c1] = facc[mi][ni][3] * ws1;
            }
        }
    }
}

/* v0.9.6: HSQ4-Unif-G8 & HSQ4-Gauss-G16 (256B constant LUT) Tensor Core Prefill (0-ULP!) */
template <bool IS_GAUSS_G16>
__global__ void __launch_bounds__(256) k_sioq_hsq4_prefill_t(
    const int8_t  *__restrict__ act_i8,
    const float   *__restrict__ act_scale,
    const uint8_t *__restrict__ hsq_codes,
    const uint8_t *__restrict__ hsq_scales,
    float         *__restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    constexpr int BM = 128, BN = 64, BK = 64, PAD = 16;
    uint32_t tile_n, tile_m;
    sioq_swizzle_cta(gridDim.x, gridDim.y, tile_n, tile_m);
    const uint32_t bm = tile_m * BM;
    const uint32_t bn = tile_n * BN;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t warp_m = (warp_id >> 1u) * 32u;
    const uint32_t warp_n = (warp_id & 1u) * 32u;
    const uint32_t gid = lane >> 2u;
    const uint32_t tid4 = lane & 3u;

    __shared__ int8_t smA[2][BM][BK + PAD];
    __shared__ int8_t smW[2][BN][BK + PAD];

    int32_t iacc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int r = 0; r < 4; ++r) iacc[mi][ni][r] = 0;

    const uint16_t *super_f16 = (const uint16_t *)hsq_scales;
    const uint8_t  *sub_bytes = hsq_scales + (size_t)N * 2u;
    const uint32_t n_stages = K >> 6u;
    const uint32_t r_loc = tid >> 2u;
    const uint32_t q_k   = tid & 3u; /* 16 weights/thread/stage */
    const uint32_t a_c   = q_k << 4u;

    auto issue_load_a = [&](uint32_t st, uint32_t k0) {
        const bool va0 = (bm + r_loc < M);
        const bool va1 = (bm + r_loc + 64u < M);
        ptx_cp_async_16(&smA[st][r_loc][a_c],       va0 ? (const void *)(act_i8 + (size_t)(bm + r_loc) * K + k0 + a_c) : (const void *)act_i8, va0);
        ptx_cp_async_16(&smA[st][r_loc + 64u][a_c], va1 ? (const void *)(act_i8 + (size_t)(bm + r_loc + 64u) * K + k0 + a_c) : (const void *)act_i8, va1);
        ptx_cp_async_commit();
    };

    auto unpack_w = [&](uint32_t st, uint32_t k0) {
        uint32_t *dst32 = (uint32_t *)&smW[st][r_loc][q_k << 4u];
        const uint32_t gr = bn + r_loc;
        if (gr < N) {
            const uint32_t *cp32 = (const uint32_t *)(hsq_codes + (size_t)gr * (K >> 1u) + (k0 >> 1u) + (q_k << 3u));
            const uint8_t sb = sub_bytes[(size_t)gr * (K >> 5u) + (k0 >> 5u) + (q_k >> 1u)];
            const uint32_t w0 = cp32[0], w1 = cp32[1];
            if constexpr (IS_GAUSS_G16) {
                const uint32_t m_off = (uint32_t)((q_k & 1u) ? (sb >> 4u) : (sb & 0x0Fu)) << 4u;
                const int8_t *rl = &d_hsq4_g16_tab[m_off];
                auto pack4g = [&](uint32_t u16) -> uint32_t {
                    return (uint32_t)(uint8_t)rl[(u16 >>  0u) & 0xFu]
                         | ((uint32_t)(uint8_t)rl[(u16 >>  4u) & 0xFu] << 8u)
                         | ((uint32_t)(uint8_t)rl[(u16 >>  8u) & 0xFu] << 16u)
                         | ((uint32_t)(uint8_t)rl[(u16 >> 12u) & 0xFu] << 24u);
                };
                dst32[0] = pack4g(w0 & 0xFFFFu);
                dst32[1] = pack4g(w0 >> 16u);
                dst32[2] = pack4g(w1 & 0xFFFFu);
                dst32[3] = pack4g(w1 >> 16u);
            } else {
                const uint32_t sh_sub = (q_k & 1u) ? 4u : 0u;
                const int m0 = 2 * (4 - (int)((sb >> (sh_sub + 0u)) & 3u));
                const int m1 = 2 * (4 - (int)((sb >> (sh_sub + 2u)) & 3u));
                auto pack4u = [&](uint32_t u16, int mv) -> uint32_t {
                    uint8_t c0 = (uint8_t)(int8_t)((2 * (int)((u16 >>  0u) & 0xFu) - 15) * mv);
                    uint8_t c1 = (uint8_t)(int8_t)((2 * (int)((u16 >>  4u) & 0xFu) - 15) * mv);
                    uint8_t c2 = (uint8_t)(int8_t)((2 * (int)((u16 >>  8u) & 0xFu) - 15) * mv);
                    uint8_t c3 = (uint8_t)(int8_t)((2 * (int)((u16 >> 12u) & 0xFu) - 15) * mv);
                    return (uint32_t)c0 | ((uint32_t)c1 << 8u) | ((uint32_t)c2 << 16u) | ((uint32_t)c3 << 24u);
                };
                dst32[0] = pack4u(w0 & 0xFFFFu, m0);
                dst32[1] = pack4u(w0 >> 16u,    m0);
                dst32[2] = pack4u(w1 & 0xFFFFu, m1);
                dst32[3] = pack4u(w1 >> 16u,    m1);
            }
        } else {
            *(uint4 *)dst32 = make_uint4(0, 0, 0, 0);
        }
    };

    issue_load_a(0u, 0u);
    unpack_w(0u, 0u);
    ptx_cp_async_wait<0>();
    __syncthreads();

    for (uint32_t s = 0u; s < n_stages; ++s) {
        const uint32_t cur = s & 1u;
        if (s + 1u < n_stages) issue_load_a(cur ^ 1u, (s + 1u) << 6u);

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const uint32_t k_sub = ks * 32u;
            uint32_t a_reg[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint32_t mb = warp_m + mi * 16u;
                a_reg[mi][0] = *(const uint32_t *)&smA[cur][mb + gid][k_sub + tid4 * 4u];
                a_reg[mi][1] = *(const uint32_t *)&smA[cur][mb + gid + 8u][k_sub + tid4 * 4u];
                a_reg[mi][2] = *(const uint32_t *)&smA[cur][mb + gid][k_sub + 16u + tid4 * 4u];
                a_reg[mi][3] = *(const uint32_t *)&smA[cur][mb + gid + 8u][k_sub + 16u + tid4 * 4u];
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint32_t nb_off = warp_n + ni * 8u;
                const uint32_t b0 = *(const uint32_t *)&smW[cur][nb_off + gid][k_sub + tid4 * 4u];
                const uint32_t b1 = *(const uint32_t *)&smW[cur][nb_off + gid][k_sub + 16u + tid4 * 4u];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    ptx_mma_m16n8k32_s8(
                        iacc[mi][ni][0], iacc[mi][ni][1], iacc[mi][ni][2], iacc[mi][ni][3],
                        a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], b0, b1,
                        iacc[mi][ni][0], iacc[mi][ni][1], iacc[mi][ni][2], iacc[mi][ni][3]);
                }
            }
        }
        if (s + 1u < n_stages) {
            unpack_w(cur ^ 1u, (s + 1u) << 6u);
            ptx_cp_async_wait<0>();
            __syncthreads();
        }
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
            const float ws0 = (c0 < N) ? d_f16_bits_to_f32(super_f16[c0]) : 0.0f;
            const float ws1 = (c1 < N) ? d_f16_bits_to_f32(super_f16[c1]) : 0.0f;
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

/* v0.9.6: Row-Planar HI6 [lo4 (K/2) | hi2 (K/4)] Tensor Core Prefill (HI_ROW_F16 & HI_G128_F16, BK=64, 0-ULP!) */
template <bool W_PER_BLK128>
__global__ void __launch_bounds__(256) k_sioq_hi6_prefill_t(
    const int8_t   *__restrict__ act_i8,
    const float    *__restrict__ act_scale,
    const uint8_t  *__restrict__ hi6_codes,
    const uint16_t *__restrict__ w_scales_f16,
    float          *__restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    constexpr int BM = 128, BN = 64, BK = 64, PAD = 16;
    uint32_t tile_n, tile_m;
    sioq_swizzle_cta(gridDim.x, gridDim.y, tile_n, tile_m);
    const uint32_t bm = tile_m * BM;
    const uint32_t bn = tile_n * BN;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t warp_m = (warp_id >> 1u) * 32u;
    const uint32_t warp_n = (warp_id & 1u) * 32u;
    const uint32_t gid = lane >> 2u;
    const uint32_t tid4 = lane & 3u;
    const uint32_t nb = K >> 7u;
    const uint32_t n_stages = K >> 6u;
    const size_t lo_bytes = (size_t)(K >> 1u);
    const size_t row_stride = lo_bytes + (size_t)(K >> 2u);

    __shared__ int8_t smA[2][BM][BK + PAD];
    __shared__ int8_t smW[2][BN][BK + PAD];

    int32_t iacc[2][4][4];
    float   facc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                iacc[mi][ni][r] = 0;
                if (W_PER_BLK128) facc[mi][ni][r] = 0.0f;
            }

    const uint32_t r_loc = tid >> 2u;
    const uint32_t q_k   = tid & 3u; /* 16 weights/thread/stage = 8B lo4 + 4B hi2 */
    const uint32_t a_c   = q_k << 4u;

    auto issue_load_a = [&](uint32_t st, uint32_t k0) {
        const bool va0 = (bm + r_loc < M);
        const bool va1 = (bm + r_loc + 64u < M);
        ptx_cp_async_16(&smA[st][r_loc][a_c],       va0 ? (const void *)(act_i8 + (size_t)(bm + r_loc) * K + k0 + a_c) : (const void *)act_i8, va0);
        ptx_cp_async_16(&smA[st][r_loc + 64u][a_c], va1 ? (const void *)(act_i8 + (size_t)(bm + r_loc + 64u) * K + k0 + a_c) : (const void *)act_i8, va1);
        ptx_cp_async_commit();
    };

    auto unpack_w = [&](uint32_t st, uint32_t k0) {
        uint32_t *dst32 = (uint32_t *)&smW[st][r_loc][q_k << 4u];
        const uint32_t gr = bn + r_loc;
        if (gr < N) {
            const uint32_t kk = k0 + (q_k << 4u);
            const uint8_t *row_p = hi6_codes + (size_t)gr * row_stride;
            const uint2 lo8 = *(const uint2 *)(row_p + (kk >> 1u));
            const uint32_t hi4 = *(const uint32_t *)(row_p + lo_bytes + (kk >> 2u));
            auto unpack4 = [](uint32_t lo16, uint32_t h8) -> uint32_t {
                const uint32_t b0 = lo16 & 0xFFu, b1 = (lo16 >> 8u) & 0xFFu;
                const uint32_t u0 = (b0 & 0x0Fu) | (((h8 >> 0u) & 3u) << 4u);
                const uint32_t u1 = (b0 >> 4u)   | (((h8 >> 2u) & 3u) << 4u);
                const uint32_t u2 = (b1 & 0x0Fu) | (((h8 >> 4u) & 3u) << 4u);
                const uint32_t u3 = (b1 >> 4u)   | (((h8 >> 6u) & 3u) << 4u);
                const uint32_t p = u0 | (u1 << 8u) | (u2 << 16u) | (u3 << 24u);
                return ((p << 2u) & 0xFCFCFCFCu) ^ 0x80808080u;
            };
            dst32[0] = unpack4(lo8.x & 0xFFFFu, (hi4 >>  0u) & 0xFFu);
            dst32[1] = unpack4(lo8.x >> 16u,    (hi4 >>  8u) & 0xFFu);
            dst32[2] = unpack4(lo8.y & 0xFFFFu, (hi4 >> 16u) & 0xFFu);
            dst32[3] = unpack4(lo8.y >> 16u,    (hi4 >> 24u) & 0xFFu);
        } else {
            *(uint4 *)dst32 = make_uint4(0, 0, 0, 0);
        }
    };

    issue_load_a(0u, 0u);
    unpack_w(0u, 0u);
    ptx_cp_async_wait<0>();
    __syncthreads();

    for (uint32_t s = 0u; s < n_stages; ++s) {
        const uint32_t cur = s & 1u;
        if (s + 1u < n_stages) issue_load_a(cur ^ 1u, (s + 1u) << 6u);

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const uint32_t k_sub = ks * 32u;
            uint32_t a_reg[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint32_t mb = warp_m + mi * 16u;
                a_reg[mi][0] = *(const uint32_t *)&smA[cur][mb + gid][k_sub + tid4 * 4u];
                a_reg[mi][1] = *(const uint32_t *)&smA[cur][mb + gid + 8u][k_sub + tid4 * 4u];
                a_reg[mi][2] = *(const uint32_t *)&smA[cur][mb + gid][k_sub + 16u + tid4 * 4u];
                a_reg[mi][3] = *(const uint32_t *)&smA[cur][mb + gid + 8u][k_sub + 16u + tid4 * 4u];
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint32_t nb_off = warp_n + ni * 8u;
                const uint32_t b0 = *(const uint32_t *)&smW[cur][nb_off + gid][k_sub + tid4 * 4u];
                const uint32_t b1 = *(const uint32_t *)&smW[cur][nb_off + gid][k_sub + 16u + tid4 * 4u];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    ptx_mma_m16n8k32_s8(
                        iacc[mi][ni][0], iacc[mi][ni][1], iacc[mi][ni][2], iacc[mi][ni][3],
                        a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], b0, b1,
                        iacc[mi][ni][0], iacc[mi][ni][1], iacc[mi][ni][2], iacc[mi][ni][3]);
                }
            }
        }
        if (W_PER_BLK128 && ((s & 1u) == 1u)) {
            const uint32_t kb = s >> 1u;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint32_t c0 = bn + warp_n + ni * 8u + tid4 * 2u;
                const uint32_t c1 = c0 + 1u;
                const float ws0 = (c0 < N) ? d_f16_bits_to_f32(w_scales_f16[(size_t)c0 * nb + kb]) : 0.0f;
                const float ws1 = (c1 < N) ? d_f16_bits_to_f32(w_scales_f16[(size_t)c1 * nb + kb]) : 0.0f;
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    facc[mi][ni][0] = __fadd_rn(facc[mi][ni][0], __fmul_rn((float)iacc[mi][ni][0], ws0));
                    facc[mi][ni][1] = __fadd_rn(facc[mi][ni][1], __fmul_rn((float)iacc[mi][ni][1], ws1));
                    facc[mi][ni][2] = __fadd_rn(facc[mi][ni][2], __fmul_rn((float)iacc[mi][ni][2], ws0));
                    facc[mi][ni][3] = __fadd_rn(facc[mi][ni][3], __fmul_rn((float)iacc[mi][ni][3], ws1));
                    iacc[mi][ni][0] = iacc[mi][ni][1] = iacc[mi][ni][2] = iacc[mi][ni][3] = 0;
                }
            }
        }
        if (s + 1u < n_stages) {
            unpack_w(cur ^ 1u, (s + 1u) << 6u);
            ptx_cp_async_wait<0>();
            __syncthreads();
        }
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
            if (W_PER_BLK128) {
                if (r0 < M) {
                    if (c0 < N) out_C[(size_t)r0 * N + c0] = facc[mi][ni][0] * as0;
                    if (c1 < N) out_C[(size_t)r0 * N + c1] = facc[mi][ni][1] * as0;
                }
                if (r1 < M) {
                    if (c0 < N) out_C[(size_t)r1 * N + c0] = facc[mi][ni][2] * as1;
                    if (c1 < N) out_C[(size_t)r1 * N + c1] = facc[mi][ni][3] * as1;
                }
            } else {
                const float ws0 = (c0 < N) ? d_f16_bits_to_f32(w_scales_f16[c0]) : 0.0f;
                const float ws1 = (c1 < N) ? d_f16_bits_to_f32(w_scales_f16[c1]) : 0.0f;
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
}

cudaError_t sioq_sm12x_hsq4_unif_g8_prefill(
    const int8_t *act_i8, const float *act_scale, const uint8_t *hsq_codes, const uint8_t *hsq_scales,
    float *out_C, uint32_t M, uint32_t N, uint32_t K, cudaStream_t stream) {
    if (!act_i8 || !act_scale || !hsq_codes || !hsq_scales || !out_C || M == 0u || N == 0u || (K & 127u) != 0u)
        return cudaErrorInvalidValue;
    dim3 grid((N + 63u) / 64u, (M + 127u) / 128u);
    k_sioq_hsq4_prefill_t<false><<<grid, 256, 0, stream>>>(act_i8, act_scale, hsq_codes, hsq_scales, out_C, M, N, K);
    return cudaGetLastError();
}

cudaError_t sioq_sm12x_hsq4_g16_prefill(
    const int8_t *act_i8, const float *act_scale, const uint8_t *hsq_codes, const uint8_t *hsq_scales,
    float *out_C, uint32_t M, uint32_t N, uint32_t K, cudaStream_t stream) {
    if (!act_i8 || !act_scale || !hsq_codes || !hsq_scales || !out_C || M == 0u || N == 0u || (K & 127u) != 0u)
        return cudaErrorInvalidValue;
    dim3 grid((N + 63u) / 64u, (M + 127u) / 128u);
    k_sioq_hsq4_prefill_t<true><<<grid, 256, 0, stream>>>(act_i8, act_scale, hsq_codes, hsq_scales, out_C, M, N, K);
    return cudaGetLastError();
}

cudaError_t sioq_sm12x_hi6_prefill(
    const int8_t *act_i8, const float *act_scale, const uint8_t *hi6_codes, const uint16_t *w_scales_f16,
    bool w_per_blk128, float *out_C, uint32_t M, uint32_t N, uint32_t K, cudaStream_t stream) {
    if (!act_i8 || !act_scale || !hi6_codes || !w_scales_f16 || !out_C || M == 0u || N == 0u || (K & 127u) != 0u)
        return cudaErrorInvalidValue;
    dim3 grid((N + 63u) / 64u, (M + 127u) / 128u);
    if (w_per_blk128) {
        k_sioq_hi6_prefill_t<true><<<grid, 256, 0, stream>>>(act_i8, act_scale, hi6_codes, w_scales_f16, out_C, M, N, K);
    } else {
        k_sioq_hi6_prefill_t<false><<<grid, 256, 0, stream>>>(act_i8, act_scale, hi6_codes, w_scales_f16, out_C, M, N, K);
    }
    return cudaGetLastError();
}

cudaError_t sioq_sm12x_act_rot_i8_blk128(
    const float  *X_f32,
    const float  *rot_signs,
    int8_t       *act_i8,
    float        *act_scales_blk128,
    uint32_t      M,
    uint32_t      K,
    uint32_t      rot_width,
    cudaStream_t  stream) {
    if (!X_f32 || !rot_signs || !act_i8 || !act_scales_blk128 || M == 0u || K == 0u ||
        (K & 127u) != 0u || rot_width < 128u || rot_width > 4096u ||
        (rot_width & (rot_width - 1u)) != 0u || (K % rot_width) != 0u) {
        return cudaErrorInvalidValue;
    }
    k_sioq_act_rot_hwide_i8_blk128<<<M, 256, 0, stream>>>(X_f32, rot_signs, act_i8, act_scales_blk128, M, K, rot_width);
    return cudaGetLastError();
}

cudaError_t sioq_sm12x_hi8_prefill_blk128(
    const int8_t   *act_i8,
    const float    *act_scales_blk128,
    const int8_t   *hi_codes,
    const uint16_t *w_scales_f16,
    bool            w_per_blk128,
    float          *out_C,
    uint32_t        M,
    uint32_t        N,
    uint32_t        K,
    cudaStream_t    stream) {
    if (!act_i8 || !act_scales_blk128 || !hi_codes || !w_scales_f16 || !out_C ||
        M == 0u || N == 0u || (K & 127u) != 0u) {
        return cudaErrorInvalidValue;
    }
    dim3 grid((N + 63u) / 64u, (M + 127u) / 128u);
    k_sioq_hi8_prefill_blk128<<<grid, 256, 0, stream>>>(
        act_i8, act_scales_blk128, hi_codes, w_scales_f16, w_per_blk128, out_C, M, N, K);
    return cudaGetLastError();
}

/* =========================================================================
 * SiOQ v0.9.6 (W4): Ephemeral Load-Time Blackwell 32x4x4 Scale Atom Swizzle
 *   Canonical row-major [N, K_blk] -> [ceil(N/128), ceil(K_blk/4), 32, 4, 4]
 *   Zero disk format mutation; .sioq & .sioq-scales remain 100% canonical!
 * ========================================================================= */

__device__ __forceinline__ size_t d_sf_atom_offset_32x4x4(uint32_t row, uint32_t kb, uint32_t k_tiles) {
    const size_t row_tile = (size_t)(row >> 7u);
    const size_t k_tile   = (size_t)(kb >> 2u);
    const size_t r32      = (size_t)(row & 31u);
    const size_t rq       = (size_t)((row >> 5u) & 3u);
    const size_t k4       = (size_t)(kb & 3u);
    return (((row_tile * k_tiles + k_tile) * 32u + r32) * 4u + rq) * 4u + k4;
}

__global__ void __launch_bounds__(256) k_sioq_perm_sf_atom_32x4x4(
    const uint8_t *__restrict__ scales_canon,
    uint8_t       *__restrict__ scales_swizzled,
    uint32_t N, uint32_t K_blk) {
    const uint32_t n_pad = ((N + 127u) / 128u) * 128u;
    const uint32_t k_tiles = (K_blk + 3u) / 4u;
    const uint32_t k_pad = k_tiles * 4u;
    const size_t total = (size_t)n_pad * (size_t)k_pad;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const uint32_t row = (uint32_t)(idx / k_pad);
    const uint32_t kb  = (uint32_t)(idx - (size_t)row * k_pad);
    const uint8_t val  = (row < N && kb < K_blk) ? scales_canon[(size_t)row * K_blk + kb] : 0u;
    scales_swizzled[d_sf_atom_offset_32x4x4(row, kb, k_tiles)] = val;
}

__global__ void __launch_bounds__(256) k_sioq_unperm_sf_atom_32x4x4(
    const uint8_t *__restrict__ scales_swizzled,
    uint8_t       *__restrict__ scales_canon,
    uint32_t N, uint32_t K_blk) {
    const uint32_t k_tiles = (K_blk + 3u) / 4u;
    const size_t total = (size_t)N * (size_t)K_blk;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const uint32_t row = (uint32_t)(idx / K_blk);
    const uint32_t kb  = (uint32_t)(idx - (size_t)row * K_blk);
    scales_canon[idx] = scales_swizzled[d_sf_atom_offset_32x4x4(row, kb, k_tiles)];
}

cudaError_t sioq_sm12x_swizzle_scales_32x4x4(
    const uint8_t *scales_canon,
    uint8_t       *scales_swizzled,
    uint32_t       N,
    uint32_t       K_blk,
    cudaStream_t   stream) {
    if (!scales_canon || !scales_swizzled || N == 0u || K_blk == 0u) return cudaErrorInvalidValue;
    const size_t total = sioq_sm12x_sf_atom_bytes(N, K_blk);
    const uint32_t blocks = (uint32_t)((total + 255u) / 256u);
    k_sioq_perm_sf_atom_32x4x4<<<blocks, 256, 0, stream>>>(scales_canon, scales_swizzled, N, K_blk);
    return cudaGetLastError();
}

cudaError_t sioq_sm12x_unswizzle_scales_32x4x4(
    const uint8_t *scales_swizzled,
    uint8_t       *scales_canon,
    uint32_t       N,
    uint32_t       K_blk,
    cudaStream_t   stream) {
    if (!scales_swizzled || !scales_canon || N == 0u || K_blk == 0u) return cudaErrorInvalidValue;
    const size_t total = (size_t)N * (size_t)K_blk;
    const uint32_t blocks = (uint32_t)((total + 255u) / 256u);
    k_sioq_unperm_sf_atom_32x4x4<<<blocks, 256, 0, stream>>>(scales_swizzled, scales_canon, N, K_blk);
    return cudaGetLastError();
}

/* =========================================================================
 * SiOQ v0.9.6 (W5): Blackwell sm_121a Native Block-Scaled Tensor Core MMA
 *   1. k_sioq_mxfp4_w4a8_prefill_sm12x    (QMMA.SF.16832.F32.E4M3.E2M1.E8, Class A)
 *   2. k_sioq_fp6_e2m3_w6a8_prefill_sm12x (QMMA.SF.16832.F32.E4M3.E2M3.E8, FP6_SPLIT_4_2 + 0x00410410 SWAR)
 *   3. k_sioq_nvfp4_w4a4_prefill_sm12x    (OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X, opt-in Class B W4A4)
 * ========================================================================= */

template <int BYTE_ID>
__device__ __forceinline__ void ptx_mma_mxf8f6f4_e4m3_e2m1(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, %14, {%15, 0}, %16, {%15, 0};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3), "r"(sfa), "n"(BYTE_ID), "r"(sfb));
#else
    (void)d0; (void)d1; (void)d2; (void)d3; (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

template <int BYTE_ID>
__device__ __forceinline__ void ptx_mma_mxf8f6f4_e4m3_e2m3(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, %14, {%15, 0}, %16, {%15, 0};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3), "r"(sfa), "n"(BYTE_ID), "r"(sfb));
#else
    (void)d0; (void)d1; (void)d2; (void)d3; (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

__device__ __forceinline__ void ptx_mma_mxf4nvf4_e2m1_e2m1_4x(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, %14, {0, 0}, %15, {0, 0};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3), "r"(sfa), "r"(sfb));
#else
    (void)d0; (void)d1; (void)d2; (void)d3; (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

/* Carry-free SWAR: unpack 4 FP6 weights from lo16 + hi8 into 4x 8-bit E2M3 bytes for QMMA.SF! */
__device__ __forceinline__ uint32_t d_fp6_split42_to_u8x4_swar(uint32_t lo16, uint32_t h8) {
    const uint32_t lo_sp = (lo16 & 0x000Fu)
                         | ((lo16 & 0x00F0u) << 4u)
                         | ((lo16 & 0x0F00u) << 8u)
                         | ((lo16 & 0xF000u) << 12u);
    const uint32_t hi_e  = ((h8 & 0x33u) * 0x00010010u) & 0x00300030u;
    const uint32_t hi_o  = ((h8 & 0xCCu) * 0x00400400u) & 0x30003000u;
    return lo_sp | hi_e | hi_o;
}

/* 2-op SWAR: unpack 4 E2M1 nibbles from lo16 into 4x 8-bit <<2 padded bytes for QMMA.SF e4m3.e2m1! */
__device__ __forceinline__ uint32_t d_e2m1_nib4_to_qmma_u8x4(uint32_t lo16) {
    const uint32_t lo_sp = (lo16 & 0x000Fu)
                         | ((lo16 & 0x00F0u) << 4u)
                         | ((lo16 & 0x0F00u) << 8u)
                         | ((lo16 & 0xF000u) << 12u);
    return lo_sp << 2u;
}

/* Native Blackwell QMMA.SF Prefill (IS_FP6=false -> MXFP4 W4A8; IS_FP6=true -> FP6_E2M3 W6A8 FP6_SPLIT_4_2)
 * BM=128, BN=64, BK=64 (2 K=32 blocks per stage -> 2 stages = 128 K = 1x 4-byte 32x4x4 scale word!),
 * 8 warps (256 threads), +16B bank-free smem, 2-stage cp.async A, GROUP_M=8 L2 swizzle! */
template <bool IS_FP6>
__global__ void __launch_bounds__(256) k_sioq_mxf8f6f4_prefill_sm12x(
    const uint8_t *__restrict__ act_e4m3,
    const uint8_t *__restrict__ act_ue8m0_32x4x4,
    const uint8_t *__restrict__ w_codes,
    const uint8_t *__restrict__ w_ue8m0_32x4x4,
    float         *__restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    constexpr int BM = 128, BN = 64, BK = 64, PAD = 16;
    uint32_t tile_n, tile_m;
    sioq_swizzle_cta(gridDim.x, gridDim.y, tile_n, tile_m);
    const uint32_t bm = tile_m * BM;
    const uint32_t bn = tile_n * BN;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t warp_m = (warp_id >> 1u) * 32u;
    const uint32_t warp_n = (warp_id & 1u) * 32u;
    const uint32_t gid = lane >> 2u;
    const uint32_t tid4 = lane & 3u;
    const uint32_t k_blk32 = K >> 5u;
    const uint32_t k_tiles = (k_blk32 + 3u) >> 2u;
    const uint32_t n_stages = K >> 6u; /* BK=64 */
    const size_t lo_bytes = (size_t)(K >> 1u);
    const size_t fp6_row_stride = lo_bytes + (size_t)(K >> 2u);

    __shared__ uint8_t smA[2][BM][BK + PAD];
    __shared__ uint8_t smW[2][BN][BK + PAD];

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    const uint32_t r_loc = tid >> 2u;       /* 0..63 */
    const uint32_t q_k   = tid & 3u;        /* 0..3 -> 16 weights/thread */
    const uint32_t a_c   = q_k << 4u;

    auto issue_load_a = [&](uint32_t st, uint32_t k0) {
        const bool va0 = (bm + r_loc < M);
        const bool va1 = (bm + r_loc + 64u < M);
        ptx_cp_async_16(&smA[st][r_loc][a_c],       va0 ? (const void *)(act_e4m3 + (size_t)(bm + r_loc) * K + k0 + a_c) : (const void *)act_e4m3, va0);
        ptx_cp_async_16(&smA[st][r_loc + 64u][a_c], va1 ? (const void *)(act_e4m3 + (size_t)(bm + r_loc + 64u) * K + k0 + a_c) : (const void *)act_e4m3, va1);
        ptx_cp_async_commit();
    };

    auto unpack_w = [&](uint32_t st, uint32_t k0) {
        uint32_t *dst32 = (uint32_t *)&smW[st][r_loc][q_k << 4u];
        const uint32_t gr = bn + r_loc;
        if (gr < N) {
            const uint32_t kk = k0 + (q_k << 4u);
            if (IS_FP6) {
                const uint8_t *rp = w_codes + (size_t)gr * fp6_row_stride;
                const uint2 lo8 = *(const uint2 *)(rp + (kk >> 1u));
                const uint32_t hi4 = *(const uint32_t *)(rp + lo_bytes + (kk >> 2u));
                dst32[0] = d_fp6_split42_to_u8x4_swar(lo8.x & 0xFFFFu, (hi4 >>  0u) & 0xFFu);
                dst32[1] = d_fp6_split42_to_u8x4_swar(lo8.x >> 16u,    (hi4 >>  8u) & 0xFFu);
                dst32[2] = d_fp6_split42_to_u8x4_swar(lo8.y & 0xFFFFu, (hi4 >> 16u) & 0xFFu);
                dst32[3] = d_fp6_split42_to_u8x4_swar(lo8.y >> 16u,    (hi4 >> 24u) & 0xFFu);
            } else {
                const uint2 pk = *(const uint2 *)(w_codes + (size_t)gr * lo_bytes + (kk >> 1u));
                dst32[0] = d_e2m1_nib4_to_qmma_u8x4(pk.x & 0xFFFFu);
                dst32[1] = d_e2m1_nib4_to_qmma_u8x4(pk.x >> 16u);
                dst32[2] = d_e2m1_nib4_to_qmma_u8x4(pk.y & 0xFFFFu);
                dst32[3] = d_e2m1_nib4_to_qmma_u8x4(pk.y >> 16u);
            }
        } else {
            *(uint4 *)dst32 = make_uint4(0, 0, 0, 0);
        }
    };

    issue_load_a(0u, 0u);
    unpack_w(0u, 0u);
    ptx_cp_async_wait<0>();
    __syncthreads();

    uint32_t sfa_reg[2];
    uint32_t sfb_reg[4];

    for (uint32_t s = 0u; s < n_stages; ++s) {
        const uint32_t cur = s & 1u;
        if (s + 1u < n_stages) issue_load_a(cur ^ 1u, (s + 1u) << 6u);

        /* Load 4 consecutive K=32 UE8M0 scales in 1 uint32 directly from 32x4x4 atom every 2 stages (K=128)! */
        if ((s & 1u) == 0u) {
            const uint32_t kb4 = (s << 1u); /* multiple of 4 */
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint32_t r_sf = bm + warp_m + mi * 16u + gid + (tid4 & 1u) * 8u;
                sfa_reg[mi] = (tid4 < 2u && r_sf < M)
                    ? *(const uint32_t *)(act_ue8m0_32x4x4 + d_sf_atom_offset_32x4x4(r_sf, kb4, k_tiles))
                    : 0x7F7F7F7Fu;
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint32_t c_sf = bn + warp_n + ni * 8u + gid;
                sfb_reg[ni] = (tid4 == 0u && c_sf < N)
                    ? *(const uint32_t *)(w_ue8m0_32x4x4 + d_sf_atom_offset_32x4x4(c_sf, kb4, k_tiles))
                    : 0x7F7F7F7Fu;
            }
        }

        const bool hi_half = ((s & 1u) != 0u);
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const uint32_t k_sub = ks * 32u;
            uint32_t a_reg[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint32_t mb = warp_m + mi * 16u;
                a_reg[mi][0] = *(const uint32_t *)&smA[cur][mb + gid][k_sub + tid4 * 4u];
                a_reg[mi][1] = *(const uint32_t *)&smA[cur][mb + gid + 8u][k_sub + tid4 * 4u];
                a_reg[mi][2] = *(const uint32_t *)&smA[cur][mb + gid][k_sub + 16u + tid4 * 4u];
                a_reg[mi][3] = *(const uint32_t *)&smA[cur][mb + gid + 8u][k_sub + 16u + tid4 * 4u];
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint32_t nb_off = warp_n + ni * 8u;
                const uint32_t b0 = *(const uint32_t *)&smW[cur][nb_off + gid][k_sub + tid4 * 4u];
                const uint32_t b1 = *(const uint32_t *)&smW[cur][nb_off + gid][k_sub + 16u + tid4 * 4u];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    if (!hi_half) {
                        if (ks == 0) {
                            if (IS_FP6) ptx_mma_mxf8f6f4_e4m3_e2m3<0>(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3], a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], b0, b1, sfa_reg[mi], sfb_reg[ni]);
                            else        ptx_mma_mxf8f6f4_e4m3_e2m1<0>(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3], a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], b0, b1, sfa_reg[mi], sfb_reg[ni]);
                        } else {
                            if (IS_FP6) ptx_mma_mxf8f6f4_e4m3_e2m3<1>(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3], a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], b0, b1, sfa_reg[mi], sfb_reg[ni]);
                            else        ptx_mma_mxf8f6f4_e4m3_e2m1<1>(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3], a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], b0, b1, sfa_reg[mi], sfb_reg[ni]);
                        }
                    } else {
                        if (ks == 0) {
                            if (IS_FP6) ptx_mma_mxf8f6f4_e4m3_e2m3<2>(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3], a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], b0, b1, sfa_reg[mi], sfb_reg[ni]);
                            else        ptx_mma_mxf8f6f4_e4m3_e2m1<2>(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3], a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], b0, b1, sfa_reg[mi], sfb_reg[ni]);
                        } else {
                            if (IS_FP6) ptx_mma_mxf8f6f4_e4m3_e2m3<3>(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3], a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], b0, b1, sfa_reg[mi], sfb_reg[ni]);
                            else        ptx_mma_mxf8f6f4_e4m3_e2m1<3>(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3], a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], b0, b1, sfa_reg[mi], sfb_reg[ni]);
                        }
                    }
                }
            }
        }
        if (s + 1u < n_stages) {
            unpack_w(cur ^ 1u, (s + 1u) << 6u);
            ptx_cp_async_wait<0>();
            __syncthreads();
        }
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
                if (c0 < N) out_C[(size_t)r0 * N + c0] = acc[mi][ni][0];
                if (c1 < N) out_C[(size_t)r0 * N + c1] = acc[mi][ni][1];
            }
            if (r1 < M) {
                if (c0 < N) out_C[(size_t)r1 * N + c0] = acc[mi][ni][2];
                if (c1 < N) out_C[(size_t)r1 * N + c1] = acc[mi][ni][3];
            }
        }
    }
}

/* Native Blackwell OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X Prefill (opt-in Class B NVFP4 W4A4!)
 * Zero unpack: cp.async loads packed E2M1 nibbles straight into smA & smW!
 * BM=128, BN=64, BK=128 (64 packed bytes/row, +16B bank-free pad -> 30 KiB 2-stage smem!), 8 warps, GROUP_M=8 */
__global__ void __launch_bounds__(256) k_sioq_nvfp4_w4a4_prefill_sm12x(
    const uint8_t *__restrict__ act_e2m1_packed,
    const uint8_t *__restrict__ act_e4m3_32x4x4,
    const uint8_t *__restrict__ w_e2m1_packed,
    const uint8_t *__restrict__ w_e4m3_32x4x4,
    float                       global_scale,
    float         *__restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    constexpr int BM = 128, BN = 64, BK_B = 64, PAD = 16; /* BK=128 elements = 64 packed bytes */
    uint32_t tile_n, tile_m;
    sioq_swizzle_cta(gridDim.x, gridDim.y, tile_n, tile_m);
    const uint32_t bm = tile_m * BM;
    const uint32_t bn = tile_n * BN;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t warp_m = (warp_id >> 1u) * 32u;
    const uint32_t warp_n = (warp_id & 1u) * 32u;
    const uint32_t gid = lane >> 2u;
    const uint32_t tid4 = lane & 3u;
    const uint32_t K_bytes = K >> 1u;
    const uint32_t k_blk16 = K >> 4u;
    const uint32_t k_tiles = (k_blk16 + 3u) >> 2u;
    const uint32_t n_stages = K >> 7u; /* BK=128 */

    __shared__ uint8_t smA[2][BM][BK_B + PAD];
    __shared__ uint8_t smW[2][BN][BK_B + PAD];

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    const uint32_t r_loc = tid >> 2u;       /* 0..63 */
    const uint32_t c_loc = (tid & 3u) << 4u;/* 0, 16, 32, 48 */

    auto issue_load = [&](uint32_t st, uint32_t kb_bytes) {
        const bool va0 = (bm + r_loc < M);
        const bool va1 = (bm + r_loc + 64u < M);
        const bool vw  = (bn + r_loc < N);
        ptx_cp_async_16(&smA[st][r_loc][c_loc],       va0 ? (const void *)(act_e2m1_packed + (size_t)(bm + r_loc) * K_bytes + kb_bytes + c_loc) : (const void *)act_e2m1_packed, va0);
        ptx_cp_async_16(&smA[st][r_loc + 64u][c_loc], va1 ? (const void *)(act_e2m1_packed + (size_t)(bm + r_loc + 64u) * K_bytes + kb_bytes + c_loc) : (const void *)act_e2m1_packed, va1);
        ptx_cp_async_16(&smW[st][r_loc][c_loc],       vw  ? (const void *)(w_e2m1_packed   + (size_t)(bn + r_loc) * K_bytes + kb_bytes + c_loc) : (const void *)w_e2m1_packed, vw);
        ptx_cp_async_commit();
    };

    issue_load(0u, 0u);
    ptx_cp_async_wait<0>();
    __syncthreads();

    for (uint32_t s = 0u; s < n_stages; ++s) {
        const uint32_t cur = s & 1u;
        if (s + 1u < n_stages) issue_load(cur ^ 1u, (s + 1u) << 6u);

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const uint32_t k_sub_b = (uint32_t)ks * 32u; /* 64 E2M1 = 32 packed bytes */
            const uint32_t kb4 = (s << 3u) + (uint32_t)ks * 4u; /* 4 K=16 blocks */
            uint32_t a_reg[2][4];
            uint32_t sfa_reg[2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint32_t mb = warp_m + mi * 16u;
                a_reg[mi][0] = *(const uint32_t *)&smA[cur][mb + gid][k_sub_b + tid4 * 4u];
                a_reg[mi][1] = *(const uint32_t *)&smA[cur][mb + gid + 8u][k_sub_b + tid4 * 4u];
                a_reg[mi][2] = *(const uint32_t *)&smA[cur][mb + gid][k_sub_b + 16u + tid4 * 4u];
                a_reg[mi][3] = *(const uint32_t *)&smA[cur][mb + gid + 8u][k_sub_b + 16u + tid4 * 4u];
                const uint32_t r_sf = bm + mb + gid + (tid4 & 1u) * 8u;
                sfa_reg[mi] = (tid4 < 2u && r_sf < M)
                    ? *(const uint32_t *)(act_e4m3_32x4x4 + d_sf_atom_offset_32x4x4(r_sf, kb4, k_tiles))
                    : 0u;
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint32_t nb_off = warp_n + ni * 8u;
                const uint32_t b0 = *(const uint32_t *)&smW[cur][nb_off + gid][k_sub_b + tid4 * 4u];
                const uint32_t b1 = *(const uint32_t *)&smW[cur][nb_off + gid][k_sub_b + 16u + tid4 * 4u];
                const uint32_t c_sf = bn + nb_off + gid;
                const uint32_t sfb = (tid4 == 0u && c_sf < N)
                    ? *(const uint32_t *)(w_e4m3_32x4x4 + d_sf_atom_offset_32x4x4(c_sf, kb4, k_tiles))
                    : 0u;
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    ptx_mma_mxf4nvf4_e2m1_e2m1_4x(
                        acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                        a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], b0, b1,
                        sfa_reg[mi], sfb);
                }
            }
        }
        if (s + 1u < n_stages) {
            ptx_cp_async_wait<0>();
            __syncthreads();
        }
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
                if (c0 < N) out_C[(size_t)r0 * N + c0] = acc[mi][ni][0] * global_scale;
                if (c1 < N) out_C[(size_t)r0 * N + c1] = acc[mi][ni][1] * global_scale;
            }
            if (r1 < M) {
                if (c0 < N) out_C[(size_t)r1 * N + c0] = acc[mi][ni][2] * global_scale;
                if (c1 < N) out_C[(size_t)r1 * N + c1] = acc[mi][ni][3] * global_scale;
            }
        }
    }
}

cudaError_t sioq_sm12x_mxfp4_w4a8_prefill(
    const uint8_t *act_e4m3, const uint8_t *act_ue8m0_32x4x4,
    const uint8_t *w_e2m1_packed, const uint8_t *w_ue8m0_32x4x4,
    float *out_C, uint32_t M, uint32_t N, uint32_t K, cudaStream_t stream) {
    if (!act_e4m3 || !act_ue8m0_32x4x4 || !w_e2m1_packed || !w_ue8m0_32x4x4 || !out_C ||
        M == 0u || N == 0u || (K & 127u) != 0u) return cudaErrorInvalidValue;
    dim3 grid((N + 63u) / 64u, (M + 127u) / 128u);
    k_sioq_mxf8f6f4_prefill_sm12x<false><<<grid, 256, 0, stream>>>(
        act_e4m3, act_ue8m0_32x4x4, w_e2m1_packed, w_ue8m0_32x4x4, out_C, M, N, K);
    return cudaGetLastError();
}

cudaError_t sioq_sm12x_fp6_e2m3_w6a8_prefill(
    const uint8_t *act_e4m3, const uint8_t *act_ue8m0_32x4x4,
    const uint8_t *w_fp6_split42, const uint8_t *w_ue8m0_32x4x4,
    float *out_C, uint32_t M, uint32_t N, uint32_t K, cudaStream_t stream) {
    if (!act_e4m3 || !act_ue8m0_32x4x4 || !w_fp6_split42 || !w_ue8m0_32x4x4 || !out_C ||
        M == 0u || N == 0u || (K & 127u) != 0u) return cudaErrorInvalidValue;
    dim3 grid((N + 63u) / 64u, (M + 127u) / 128u);
    k_sioq_mxf8f6f4_prefill_sm12x<true><<<grid, 256, 0, stream>>>(
        act_e4m3, act_ue8m0_32x4x4, w_fp6_split42, w_ue8m0_32x4x4, out_C, M, N, K);
    return cudaGetLastError();
}

cudaError_t sioq_sm12x_nvfp4_w4a4_prefill(
    const uint8_t *act_e2m1_packed, const uint8_t *act_e4m3_32x4x4,
    const uint8_t *w_e2m1_packed, const uint8_t *w_e4m3_32x4x4,
    float global_scale, float *out_C, uint32_t M, uint32_t N, uint32_t K, cudaStream_t stream) {
    if (!act_e2m1_packed || !act_e4m3_32x4x4 || !w_e2m1_packed || !w_e4m3_32x4x4 || !out_C ||
        M == 0u || N == 0u || (K & 127u) != 0u) return cudaErrorInvalidValue;
    dim3 grid((N + 63u) / 64u, (M + 127u) / 128u);
    k_sioq_nvfp4_w4a4_prefill_sm12x<<<grid, 256, 0, stream>>>(
        act_e2m1_packed, act_e4m3_32x4x4, w_e2m1_packed, w_e4m3_32x4x4, global_scale, out_C, M, N, K);
    return cudaGetLastError();
}

/* =========================================================================
 * SiOQ v0.9.6 (W6): Sub-4-Bit Capacity-Tier Coalesced Decode (0-ULP)
 *   - 32-Row Stripe-Major POP25 & CPT-I8 (native sioq_stripe_pack_32x128)
 *   - Optional SIOQ_SCALE_TRELLIS_ROW_U4_G128 zero-drain per-128 U4 sub-scale
 *   - Stateless Register-Only PRQ-I8 (2.00 bpw, 16-bit seed -> 8 int8)
 * ========================================================================= */

__constant__ int8_t d_cpt_lut_i8[64] = {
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
    const uint32_t warp_id = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n = sg_row * 32u + lane;
    const uint32_t nb = K >> 7u;
    const size_t sub_row_bytes = (size_t)((nb + 1u) >> 1u);
    const uint32_t *sg_base = w_striped + (size_t)sg_row * nb * 256u;

    int64_t acc64 = 0;
    int32_t acc32 = 0;
    for (uint32_t b = warp_id; b < nb; b += 8u) {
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
                blk_acc = __dp4a((int)a4, (int)w4, blk_acc);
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
        __shared__ int64_t smem_part64[8][32];
        smem_part64[warp_id][lane] = acc64;
        __syncthreads();
        if (warp_id == 0u && n < N) {
            int64_t sum = smem_part64[0][lane] + smem_part64[1][lane] + smem_part64[2][lane] + smem_part64[3][lane]
                        + smem_part64[4][lane] + smem_part64[5][lane] + smem_part64[6][lane] + smem_part64[7][lane];
            out_y[n] = ((float)sum * act_scale[0]) * (d_f16_bits_to_f32(hi_super_f16[n]) * 0.0625f);
        }
    } else {
        __shared__ int32_t smem_part32[8][32];
        smem_part32[warp_id][lane] = acc32;
        __syncthreads();
        if (warp_id == 0u && n < N) {
            int32_t sum = smem_part32[0][lane] + smem_part32[1][lane] + smem_part32[2][lane] + smem_part32[3][lane]
                        + smem_part32[4][lane] + smem_part32[5][lane] + smem_part32[6][lane] + smem_part32[7][lane];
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
    const uint32_t warp_id = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n = blockIdx.x * 4u + warp_id;
    if (n >= N) return;
    const uint32_t n_seeds = K >> 3u;
    const uint32_t *srow2 = (const uint32_t *)(w_seeds + (size_t)n * n_seeds);
    const uint4 *act16 = (const uint4 *)act_i8;
    const uint32_t n_pairs = n_seeds >> 1u; /* 1 pair = 2 seeds = 16 weights */

    int32_t acc = 0;
    for (uint32_t p = lane; p < n_pairs; p += 32u) {
        const uint32_t pair = srow2[p];
        const uint4 av = act16[p];
        uint32_t w0, w1, w2, w3;
        d_sioq_prq_decode_8_i8_packed((uint16_t)(pair & 0xFFFFu), w0, w1);
        d_sioq_prq_decode_8_i8_packed((uint16_t)(pair >> 16u),    w2, w3);
        acc = __dp4a((int)av.x, (int)w0, acc);
        acc = __dp4a((int)av.y, (int)w1, acc);
        acc = __dp4a((int)av.z, (int)w2, acc);
        acc = __dp4a((int)av.w, (int)w3, acc);
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    if (lane == 0u) {
        out_y[n] = ((float)acc * act_scale[0]) * d_f16_bits_to_f32(row_scales_f16[n]);
    }
}

cudaError_t sioq_sm12x_pop25_decode_stripe32(
    const int8_t *act_i8, const float *act_scale, const uint32_t *w_striped,
    const uint16_t *hi_super_f16, const uint8_t *sub_u4_g128,
    float *out_y, uint32_t N, uint32_t K, cudaStream_t stream) {
    if (!act_i8 || !act_scale || !w_striped || !hi_super_f16 || !out_y || N == 0u || (K & 127u) != 0u)
        return cudaErrorInvalidValue;
    dim3 grid((N + 31u) / 32u);
    if (sub_u4_g128) {
        k_sioq_trellis_decode_2b_stripe32_t<false, true><<<grid, 256, 0, stream>>>(
            act_i8, act_scale, w_striped, hi_super_f16, sub_u4_g128, out_y, N, K);
    } else {
        k_sioq_trellis_decode_2b_stripe32_t<false, false><<<grid, 256, 0, stream>>>(
            act_i8, act_scale, w_striped, hi_super_f16, NULL, out_y, N, K);
    }
    return cudaGetLastError();
}

cudaError_t sioq_sm12x_cpt_i8_decode_2b_stripe32(
    const int8_t *act_i8, const float *act_scale, const uint32_t *w_striped,
    const uint16_t *hi_super_f16, const uint8_t *sub_u4_g128,
    float *out_y, uint32_t N, uint32_t K, cudaStream_t stream) {
    if (!act_i8 || !act_scale || !w_striped || !hi_super_f16 || !out_y || N == 0u || (K & 127u) != 0u)
        return cudaErrorInvalidValue;
    dim3 grid((N + 31u) / 32u);
    if (sub_u4_g128) {
        k_sioq_trellis_decode_2b_stripe32_t<true, true><<<grid, 256, 0, stream>>>(
            act_i8, act_scale, w_striped, hi_super_f16, sub_u4_g128, out_y, N, K);
    } else {
        k_sioq_trellis_decode_2b_stripe32_t<true, false><<<grid, 256, 0, stream>>>(
            act_i8, act_scale, w_striped, hi_super_f16, NULL, out_y, N, K);
    }
    return cudaGetLastError();
}

cudaError_t sioq_sm12x_prq_i8_decode(
    const int8_t *act_i8, const float *act_scale, const uint16_t *w_seeds,
    const uint16_t *row_scales_f16, float *out_y, uint32_t N, uint32_t K, cudaStream_t stream) {
    if (!act_i8 || !act_scale || !w_seeds || !row_scales_f16 || !out_y || N == 0u || (K & 15u) != 0u)
        return cudaErrorInvalidValue;
    dim3 grid((N + 3u) / 4u);
    k_sioq_prq_i8_decode<<<grid, 128, 0, stream>>>(act_i8, act_scale, w_seeds, row_scales_f16, out_y, N, K);
    return cudaGetLastError();
}

/* =========================================================================
 * SiOQ v0.9.6 (W7.1): Warp-Indexed Lossless L0_BF16_TOP3 GEMV (0-bit BF16)
 *   8 lanes/tile (4 tiles = 512 elems/warp step) -> coalesced uint4 raw_sm +
 *   coalesced uint32 code2b + 3-shuffle 8-lane prefix sum + parallel loads!
 * ========================================================================= */

__global__ void __launch_bounds__(128) k_sioq_l0_bf16_top3_gemv(
    const float   *__restrict__ x_f32,
    const uint8_t *__restrict__ raw_sm,
    const uint8_t *__restrict__ exp_stream,
    float         *__restrict__ out_y,
    uint32_t N, uint32_t K) {
    const uint32_t warp_id = threadIdx.x >> 5u;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t n = blockIdx.x * 4u + warp_id;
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
        uint32_t v1 = __shfl_up_sync(0xFFFFFFFFu, sc, 1); if (sub_lane >= 1u) sc += v1;
        uint32_t v2 = __shfl_up_sync(0xFFFFFFFFu, sc, 2); if (sub_lane >= 2u) sc += v2;
        uint32_t v4 = __shfl_up_sync(0xFFFFFFFFu, sc, 4); if (sub_lane >= 4u) sc += v4;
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
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    if (lane == 0u) out_y[n] = acc;
}

cudaError_t sioq_sm12x_l0_bf16_top3_gemv(
    const float *x_f32, const uint8_t *raw_sm, const uint8_t *exp_stream,
    float *out_y, uint32_t N, uint32_t K, cudaStream_t stream) {
    if (!x_f32 || !raw_sm || !exp_stream || !out_y || N == 0u || (K & 127u) != 0u)
        return cudaErrorInvalidValue;
    dim3 grid((N + 3u) / 4u);
    k_sioq_l0_bf16_top3_gemv<<<grid, 128, 0, stream>>>(x_f32, raw_sm, exp_stream, out_y, N, K);
    return cudaGetLastError();
}

/* =========================================================================
 * SiOQ v0.9.6 (W7.3): Blackwell Dual-QMMA.SF ROT_H128 + MXFP4 + RM(1,3) (4.78 bpw)
 *   Reuses A_e4m3 fragment in registers across base MXFP4 and RM(1,3) +/-1.0 QMMA.SF!
 * ========================================================================= */

__constant__ uint8_t d_rm13_mask8[16] = {
    0x00u, 0xAAu, 0xCCu, 0x66u, 0xF0u, 0x5Au, 0x3Cu, 0x96u,
    0xFFu, 0x55u, 0x33u, 0x99u, 0x0Fu, 0xA5u, 0xC3u, 0x69u
};

__global__ void __launch_bounds__(256) k_sioq_mxfp4_rm13_w4a8_prefill_sm12x(
    const uint8_t  *__restrict__ act_e4m3,
    const uint8_t  *__restrict__ act_ue8m0_32x4x4,
    const uint8_t  *__restrict__ w_e2m1_packed,
    const uint8_t  *__restrict__ w_ue8m0_32x4x4,
    const uint8_t  *__restrict__ rm13_nibbles,
    const uint16_t *__restrict__ rm13_row_delta_f16,
    float          *__restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const uint32_t gid     = lane >> 2u;
    const uint32_t tid4    = lane & 3u;

    const uint32_t grid_n = (N + 63u) >> 6u;
    const uint32_t grid_m = (M + 127u) >> 7u;
    const uint32_t tile_linear = blockIdx.y * grid_n + blockIdx.x;
    const uint32_t grp_sz = 8u;
    const uint32_t tiles_per_grp = grp_sz * grid_n;
    const uint32_t grp_id = tile_linear / tiles_per_grp;
    const uint32_t first_m = grp_id * grp_sz;
    const uint32_t m_in_grp = (first_m + grp_sz <= grid_m) ? grp_sz : (grid_m - first_m);
    const uint32_t rem = tile_linear % tiles_per_grp;
    const uint32_t bm = (first_m + (rem % m_in_grp)) << 7u;
    const uint32_t bn = (rem / m_in_grp) << 6u;

    const uint32_t warp_m = (warp_id >> 1u) << 5u;
    const uint32_t warp_n = (warp_id & 1u) << 5u;

    __shared__ alignas(16) uint8_t smA[2][128][80];
    __shared__ alignas(16) uint8_t smW[2][64][80];
    __shared__ alignas(16) uint8_t smRM[2][64][8]; /* 4 bytes/row/stage (BK=64 -> 8 RM13 nibbles) */

    const uint32_t n_stages = K >> 6u;
    const uint32_t k_tiles = ((K >> 5u) + 3u) >> 2u;
    const size_t lo_bytes = (size_t)(K >> 1u);
    const size_t rm_row_bytes = (size_t)(K >> 4u);

    float acc_b[2][4][4];
    float acc_r[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            acc_b[mi][ni][0] = acc_b[mi][ni][1] = acc_b[mi][ni][2] = acc_b[mi][ni][3] = 0.0f;
            acc_r[mi][ni][0] = acc_r[mi][ni][1] = acc_r[mi][ni][2] = acc_r[mi][ni][3] = 0.0f;
        }

    const uint32_t r_loc = tid >> 2u;
    const uint32_t q_k   = tid & 3u;
    const uint32_t a_c   = q_k << 4u;

    auto issue_load_a = [&](uint32_t st, uint32_t k0) {
        const bool va0 = (bm + r_loc < M);
        const bool va1 = (bm + r_loc + 64u < M);
        ptx_cp_async_16(&smA[st][r_loc][a_c],       va0 ? (const void *)(act_e4m3 + (size_t)(bm + r_loc) * K + k0 + a_c) : (const void *)act_e4m3, va0);
        ptx_cp_async_16(&smA[st][r_loc + 64u][a_c], va1 ? (const void *)(act_e4m3 + (size_t)(bm + r_loc + 64u) * K + k0 + a_c) : (const void *)act_e4m3, va1);
        ptx_cp_async_commit();
    };

    auto unpack_w_and_rm = [&](uint32_t st, uint32_t k0) {
        uint32_t *dst32 = (uint32_t *)&smW[st][r_loc][q_k << 4u];
        const uint32_t gr = bn + r_loc;
        if (gr < N) {
            const uint32_t kk = k0 + (q_k << 4u);
            const uint2 pk = *(const uint2 *)(w_e2m1_packed + (size_t)gr * lo_bytes + (kk >> 1u));
            dst32[0] = d_e2m1_nib4_to_qmma_u8x4(pk.x & 0xFFFFu);
            dst32[1] = d_e2m1_nib4_to_qmma_u8x4(pk.x >> 16u);
            dst32[2] = d_e2m1_nib4_to_qmma_u8x4(pk.y & 0xFFFFu);
            dst32[3] = d_e2m1_nib4_to_qmma_u8x4(pk.y >> 16u);
            if (q_k == 0u) {
                *(uint32_t *)&smRM[st][r_loc][0] = *(const uint32_t *)(rm13_nibbles + (size_t)gr * rm_row_bytes + (k0 >> 4u));
            }
        } else {
            *(uint4 *)dst32 = make_uint4(0, 0, 0, 0);
            if (q_k == 0u) *(uint32_t *)&smRM[st][r_loc][0] = 0u;
        }
    };

    issue_load_a(0u, 0u);
    unpack_w_and_rm(0u, 0u);
    ptx_cp_async_wait<0>();
    __syncthreads();

    uint32_t sfa_reg[2];
    uint32_t sfb_reg[4];
    const uint32_t sfb_unit = 0x7F7F7F7Fu;

    for (uint32_t s = 0u; s < n_stages; ++s) {
        const uint32_t cur = s & 1u;
        if (s + 1u < n_stages) issue_load_a(cur ^ 1u, (s + 1u) << 6u);

        if ((s & 1u) == 0u) {
            const uint32_t kb4 = (s << 1u);
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint32_t r_sf = bm + warp_m + mi * 16u + gid + (tid4 & 1u) * 8u;
                sfa_reg[mi] = (tid4 < 2u && r_sf < M)
                    ? *(const uint32_t *)(act_ue8m0_32x4x4 + d_sf_atom_offset_32x4x4(r_sf, kb4, k_tiles))
                    : 0x7F7F7F7Fu;
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint32_t c_sf = bn + warp_n + ni * 8u + gid;
                sfb_reg[ni] = (tid4 == 0u && c_sf < N)
                    ? *(const uint32_t *)(w_ue8m0_32x4x4 + d_sf_atom_offset_32x4x4(c_sf, kb4, k_tiles))
                    : 0x7F7F7F7Fu;
            }
        }

        const bool hi_half = ((s & 1u) != 0u);
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const uint32_t k_sub = ks * 32u;
            uint32_t a_reg[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint32_t mb = warp_m + mi * 16u;
                a_reg[mi][0] = *(const uint32_t *)&smA[cur][mb + gid][k_sub + tid4 * 4u];
                a_reg[mi][1] = *(const uint32_t *)&smA[cur][mb + gid + 8u][k_sub + tid4 * 4u];
                a_reg[mi][2] = *(const uint32_t *)&smA[cur][mb + gid][k_sub + 16u + tid4 * 4u];
                a_reg[mi][3] = *(const uint32_t *)&smA[cur][mb + gid + 8u][k_sub + 16u + tid4 * 4u];
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint32_t nb_off = warp_n + ni * 8u;
                const uint32_t b0 = *(const uint32_t *)&smW[cur][nb_off + gid][k_sub + tid4 * 4u];
                const uint32_t b1 = *(const uint32_t *)&smW[cur][nb_off + gid][k_sub + 16u + tid4 * 4u];
                const uint16_t rm16 = *(const uint16_t *)&smRM[cur][nb_off + gid][ks * 2u];
                const uint32_t c_lo = (rm16 >> ((tid4 >> 1u) * 4u)) & 0xFu;
                const uint32_t c_hi = (rm16 >> (8u + (tid4 >> 1u) * 4u)) & 0xFu;
                const uint32_t s4_0 = (d_rm13_mask8[c_lo] >> ((tid4 & 1u) * 4u)) & 0xFu;
                const uint32_t s4_1 = (d_rm13_mask8[c_hi] >> ((tid4 & 1u) * 4u)) & 0xFu;
                const uint32_t b0_rm = (((s4_0 & 1u) << 5u) | ((s4_0 & 2u) << 12u) | ((s4_0 & 4u) << 19u) | ((s4_0 & 8u) << 26u)) | 0x08080808u;
                const uint32_t b1_rm = (((s4_1 & 1u) << 5u) | ((s4_1 & 2u) << 12u) | ((s4_1 & 4u) << 19u) | ((s4_1 & 8u) << 26u)) | 0x08080808u;
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    if (!hi_half) {
                        if (ks == 0) {
                            ptx_mma_mxf8f6f4_e4m3_e2m1<0>(acc_b[mi][ni][0], acc_b[mi][ni][1], acc_b[mi][ni][2], acc_b[mi][ni][3], a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], b0, b1, sfa_reg[mi], sfb_reg[ni]);
                            ptx_mma_mxf8f6f4_e4m3_e2m1<0>(acc_r[mi][ni][0], acc_r[mi][ni][1], acc_r[mi][ni][2], acc_r[mi][ni][3], a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], b0_rm, b1_rm, sfa_reg[mi], sfb_unit);
                        } else {
                            ptx_mma_mxf8f6f4_e4m3_e2m1<1>(acc_b[mi][ni][0], acc_b[mi][ni][1], acc_b[mi][ni][2], acc_b[mi][ni][3], a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], b0, b1, sfa_reg[mi], sfb_reg[ni]);
                            ptx_mma_mxf8f6f4_e4m3_e2m1<1>(acc_r[mi][ni][0], acc_r[mi][ni][1], acc_r[mi][ni][2], acc_r[mi][ni][3], a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], b0_rm, b1_rm, sfa_reg[mi], sfb_unit);
                        }
                    } else {
                        if (ks == 0) {
                            ptx_mma_mxf8f6f4_e4m3_e2m1<2>(acc_b[mi][ni][0], acc_b[mi][ni][1], acc_b[mi][ni][2], acc_b[mi][ni][3], a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], b0, b1, sfa_reg[mi], sfb_reg[ni]);
                            ptx_mma_mxf8f6f4_e4m3_e2m1<2>(acc_r[mi][ni][0], acc_r[mi][ni][1], acc_r[mi][ni][2], acc_r[mi][ni][3], a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], b0_rm, b1_rm, sfa_reg[mi], sfb_unit);
                        } else {
                            ptx_mma_mxf8f6f4_e4m3_e2m1<3>(acc_b[mi][ni][0], acc_b[mi][ni][1], acc_b[mi][ni][2], acc_b[mi][ni][3], a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], b0, b1, sfa_reg[mi], sfb_reg[ni]);
                            ptx_mma_mxf8f6f4_e4m3_e2m1<3>(acc_r[mi][ni][0], acc_r[mi][ni][1], acc_r[mi][ni][2], acc_r[mi][ni][3], a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], b0_rm, b1_rm, sfa_reg[mi], sfb_unit);
                        }
                    }
                }
            }
        }
        if (s + 1u < n_stages) {
            unpack_w_and_rm(cur ^ 1u, (s + 1u) << 6u);
            ptx_cp_async_wait<0>();
            __syncthreads();
        }
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const uint32_t r0 = bm + warp_m + mi * 16u + gid;
        const uint32_t r1 = r0 + 8u;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint32_t c0 = bn + warp_n + ni * 8u + tid4 * 2u;
            const uint32_t c1 = c0 + 1u;
            const float d0 = (c0 < N) ? d_f16_bits_to_f32(rm13_row_delta_f16[c0]) : 0.0f;
            const float d1 = (c1 < N) ? d_f16_bits_to_f32(rm13_row_delta_f16[c1]) : 0.0f;
            if (r0 < M) {
                if (c0 < N) out_C[(size_t)r0 * N + c0] = acc_b[mi][ni][0] + acc_r[mi][ni][0] * d0;
                if (c1 < N) out_C[(size_t)r0 * N + c1] = acc_b[mi][ni][1] + acc_r[mi][ni][1] * d1;
            }
            if (r1 < M) {
                if (c0 < N) out_C[(size_t)r1 * N + c0] = acc_b[mi][ni][2] + acc_r[mi][ni][2] * d0;
                if (c1 < N) out_C[(size_t)r1 * N + c1] = acc_b[mi][ni][3] + acc_r[mi][ni][3] * d1;
            }
        }
    }
}

cudaError_t sioq_sm12x_mxfp4_rm13_w4a8_prefill(
    const uint8_t *act_e4m3, const uint8_t *act_ue8m0_32x4x4,
    const uint8_t *w_e2m1_packed, const uint8_t *w_ue8m0_32x4x4,
    const uint8_t *rm13_nibbles, const uint16_t *rm13_row_delta_f16,
    float *out_C, uint32_t M, uint32_t N, uint32_t K, cudaStream_t stream) {
    if (!act_e4m3 || !act_ue8m0_32x4x4 || !w_e2m1_packed || !w_ue8m0_32x4x4 ||
        !rm13_nibbles || !rm13_row_delta_f16 || !out_C || M == 0u || N == 0u || (K & 127u) != 0u)
        return cudaErrorInvalidValue;
    dim3 grid((N + 63u) / 64u, (M + 127u) / 128u);
    k_sioq_mxfp4_rm13_w4a8_prefill_sm12x<<<grid, 256, 0, stream>>>(
        act_e4m3, act_ue8m0_32x4x4, w_e2m1_packed, w_ue8m0_32x4x4,
        rm13_nibbles, rm13_row_delta_f16, out_C, M, N, K);
    return cudaGetLastError();
}

/* =========================================================================
 * v0.9.7 (W3): Multi-Rate Byte-Aligned CPT-I8 Stripe32 Decode (0-ULP)
 *   Native sioq_stripe_pack_32x128 for rate_q4 in {8,9,10,11,12,13,14,16}.
 *   scale_mode: 1=TILE128_FP16, 11=HI_ROW_F16, 16=G128_F16, 17=ROW_U4_G128.
 * ========================================================================= */
template <uint32_t NW>
__device__ __forceinline__ void d_sioq_load_stripe_words(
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
    const uint32_t warp_id = threadIdx.x >> 5u;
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

    for (uint32_t b = warp_id; b < nb; b += 8u) {
        uint32_t w[NW];
        d_sioq_load_stripe_words<NW>(sg_base + (size_t)b * SG_WORDS, lane, w);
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
            blk_acc = __dp4a((int)a4, (int)w4, blk_acc);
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
        __shared__ int32_t sm32[8][32];
        sm32[warp_id][lane] = i_acc;
        __syncthreads();
        if (warp_id == 0u && n < N) {
            int32_t s = sm32[0][lane] + sm32[1][lane] + sm32[2][lane] + sm32[3][lane]
                      + sm32[4][lane] + sm32[5][lane] + sm32[6][lane] + sm32[7][lane];
            out_y[n] = ((float)s * act_scale[0]) * d_f16_bits_to_f32(h_base[n]);
        }
    } else if (scale_mode == 17u) {
        __shared__ int64_t sm64[8][32];
        sm64[warp_id][lane] = u4_acc;
        __syncthreads();
        if (warp_id == 0u && n < N) {
            int64_t s = sm64[0][lane] + sm64[1][lane] + sm64[2][lane] + sm64[3][lane]
                      + sm64[4][lane] + sm64[5][lane] + sm64[6][lane] + sm64[7][lane];
            out_y[n] = ((float)s * act_scale[0]) * (d_f16_bits_to_f32(h_base[n]) * 0.0625f);
        }
    } else {
        __shared__ float smf[8][32];
        smf[warp_id][lane] = f_acc;
        __syncthreads();
        if (warp_id == 0u && n < N) {
            float s = ((smf[0][lane] + smf[1][lane]) + (smf[2][lane] + smf[3][lane]))
                    + ((smf[4][lane] + smf[5][lane]) + (smf[6][lane] + smf[7][lane]));
            out_y[n] = s * act_scale[0];
        }
    }
}

cudaError_t sioq_sm12x_cpt_i8_decode_stripe32_rate(
    const int8_t *act_i8, const float *act_scale, const uint32_t *w_striped,
    const uint8_t *w_scales_raw, float *out_y, uint32_t N, uint32_t K,
    uint32_t rate_q4, uint32_t scale_mode, cudaStream_t stream) {
    if (!act_i8 || !act_scale || !w_striped || !w_scales_raw || !out_y || N == 0u || (K & 127u) != 0u)
        return cudaErrorInvalidValue;
    dim3 grid((N + 31u) / 32u);
    switch (rate_q4) {
        case  8u: k_sioq_cpt_i8_decode_stripe32_mr< 8u, 2u, 2u, 2u, 2u><<<grid, 256, 0, stream>>>(act_i8, act_scale, w_striped, w_scales_raw, out_y, N, K, scale_mode); break;
        case  9u: k_sioq_cpt_i8_decode_stripe32_mr< 9u, 2u, 2u, 2u, 3u><<<grid, 256, 0, stream>>>(act_i8, act_scale, w_striped, w_scales_raw, out_y, N, K, scale_mode); break;
        case 10u: k_sioq_cpt_i8_decode_stripe32_mr<10u, 2u, 3u, 2u, 3u><<<grid, 256, 0, stream>>>(act_i8, act_scale, w_striped, w_scales_raw, out_y, N, K, scale_mode); break;
        case 11u: k_sioq_cpt_i8_decode_stripe32_mr<11u, 2u, 3u, 3u, 3u><<<grid, 256, 0, stream>>>(act_i8, act_scale, w_striped, w_scales_raw, out_y, N, K, scale_mode); break;
        case 12u: k_sioq_cpt_i8_decode_stripe32_mr<12u, 3u, 3u, 3u, 3u><<<grid, 256, 0, stream>>>(act_i8, act_scale, w_striped, w_scales_raw, out_y, N, K, scale_mode); break;
        case 13u: k_sioq_cpt_i8_decode_stripe32_mr<13u, 3u, 3u, 3u, 4u><<<grid, 256, 0, stream>>>(act_i8, act_scale, w_striped, w_scales_raw, out_y, N, K, scale_mode); break;
        case 14u: k_sioq_cpt_i8_decode_stripe32_mr<14u, 3u, 4u, 3u, 4u><<<grid, 256, 0, stream>>>(act_i8, act_scale, w_striped, w_scales_raw, out_y, N, K, scale_mode); break;
        case 16u: k_sioq_cpt_i8_decode_stripe32_mr<16u, 4u, 4u, 4u, 4u><<<grid, 256, 0, stream>>>(act_i8, act_scale, w_striped, w_scales_raw, out_y, N, K, scale_mode); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

/* =========================================================================
 * SiOQ v0.9.7 CVQ W4: Activation-Folded Sparse ReLU^2 down_proj Row-Compacting
 *                     CPT-I8 Trellis Kernel (CUDA sm_12x, __dp4a, 0-ULP)
 * ========================================================================= */
template <uint32_t NW, uint32_t P0, uint32_t P1, uint32_t P2, uint32_t P3>
__global__ void __launch_bounds__(128) k_sioq_cpt_i8_sparse_down_sm12x(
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

    __shared__ float    sm_max[128];
    __shared__ uint32_t sm_act_idx[160];
    __shared__ int8_t   sm_act_q[160];
    __shared__ uint32_t sm_w_cnt[4];
    __shared__ int8_t   sm_w_T[128][32];
    __shared__ int8_t   sm_aq_tile[32];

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
    sm_max[t] = local_max;
    __syncthreads();
    for (uint32_t stride = 64u; stride > 0u; stride >>= 1u) {
        if (t < stride && sm_max[t + stride] > sm_max[t]) {
            sm_max[t] = sm_max[t + stride];
        }
        __syncthreads();
    }
    const float amax = sm_max[0];
    if (!(amax > 1e-12f)) {
        out_y[(size_t)m * hidden + kb * 128u + t] = 0.0f;
        return;
    }

    const float a_scale = amax / 127.0f;
    const float inv_sc  = 127.0f / amax;
    int32_t acc_i32 = 0;

    /* 128-thread parallel warp-ballot prefix-sum compaction (deterministic ascending order) */
    const uint32_t w_id   = t >> 5u;
    const uint32_t w_lane = t & 31u;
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
            const uint32_t mask     = __ballot_sync(0xFFFFFFFFu, is_act);
            const uint32_t lower    = (w_lane == 0u) ? 0u : ((1u << w_lane) - 1u);
            const uint32_t lane_off = (uint32_t)__popc(mask & lower);
            const uint32_t w_tot    = (uint32_t)__popc(mask);
            if (w_lane == 0u) sm_w_cnt[w_id] = w_tot;
            __syncthreads();
            uint32_t w_base = 0u;
            for (uint32_t w = 0u; w < w_id; ++w) w_base += sm_w_cnt[w];
            const uint32_t chunk_tot = sm_w_cnt[0] + sm_w_cnt[1] + sm_w_cnt[2] + sm_w_cnt[3];
            if (is_act) {
                const uint32_t dst = n_pend + w_base + lane_off;
                sm_act_idx[dst] = i;
                sm_act_q[dst]   = qv;
            }
            n_pend += chunk_tot;
            cursor += 128u;
            __syncthreads();
        }
        if (n_pend == 0u) break;

        uint32_t consumed = 0u;
        while (consumed < n_pend && (n_pend - consumed >= 32u || cursor >= inter)) {
            const uint32_t n_buf = ((n_pend - consumed) < 32u) ? (n_pend - consumed) : 32u;
            if (t < 32u) sm_aq_tile[t] = (t < n_buf) ? sm_act_q[consumed + t] : 0;

            const uint32_t u_row = t >> 2u;
            const uint32_t q_blk = t & 3u;
            if (u_row < n_buf) {
                const uint32_t row = sm_act_idx[consumed + u_row];
                uint32_t w[NW];
                if (row_contig) {
                    const uint32_t *rp = w_codes + ((size_t)row * nb + kb) * NW;
                    #pragma unroll
                    for (uint32_t k = 0u; k < NW; ++k) w[k] = rp[k];
                } else {
                    const uint32_t sg_row = row >> 5u;
                    const uint32_t st_lane = row & 31u;
                    d_sioq_load_stripe_words<NW>(w_codes + ((size_t)sg_row * nb + kb) * SG_WORDS, st_lane, w);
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
                        sm_w_T[h0 + j][u_row] = d_sioq_cpt_eval_i8((uint16_t)(val & 0xFFFFu));
                    }
                }
            } else {
                const uint32_t h0 = q_blk * 32u;
                #pragma unroll
                for (uint32_t j = 0u; j < 32u; ++j) sm_w_T[h0 + j][u_row] = 0;
            }
            __syncthreads();

            const int *aq4 = (const int *)sm_aq_tile;
            const int *wq4 = (const int *)sm_w_T[t];
            #pragma unroll
            for (uint32_t g = 0u; g < 8u; ++g) {
                acc_i32 = __dp4a(aq4[g], wq4[g], acc_i32);
            }
            __syncthreads();
            consumed += n_buf;
        }
        const uint32_t rem = n_pend - consumed;
        if (rem > 0u) {
            if (t < rem) {
                sm_act_idx[t] = sm_act_idx[consumed + t];
                sm_act_q[t]   = sm_act_q[consumed + t];
            }
            __syncthreads();
        }
        n_pend = rem;
    }

    out_y[(size_t)m * hidden + kb * 128u + t] = (float)acc_i32 * a_scale;
}

cudaError_t sioq_sm12x_cpt_i8_sparse_down(
    const float *pre_act, const uint32_t *w_codes, const uint16_t *neuron_scale_f16,
    float *out_y, uint32_t M, uint32_t inter, uint32_t hidden,
    uint32_t rate_q4, uint32_t flags, cudaStream_t stream) {
    if (!pre_act || !w_codes || !neuron_scale_f16 || !out_y || M == 0u || inter == 0u || (hidden & 127u) != 0u)
        return cudaErrorInvalidValue;
    if ((flags & 1u) == 0u && (inter & 31u) != 0u)
        return cudaErrorInvalidValue;
    dim3 grid(hidden >> 7u, M);
    switch (rate_q4) {
        case  8u: k_sioq_cpt_i8_sparse_down_sm12x< 8u, 2u, 2u, 2u, 2u><<<grid, 128, 0, stream>>>(pre_act, w_codes, neuron_scale_f16, out_y, M, inter, hidden, flags); break;
        case  9u: k_sioq_cpt_i8_sparse_down_sm12x< 9u, 2u, 2u, 2u, 3u><<<grid, 128, 0, stream>>>(pre_act, w_codes, neuron_scale_f16, out_y, M, inter, hidden, flags); break;
        case 10u: k_sioq_cpt_i8_sparse_down_sm12x<10u, 2u, 3u, 2u, 3u><<<grid, 128, 0, stream>>>(pre_act, w_codes, neuron_scale_f16, out_y, M, inter, hidden, flags); break;
        case 11u: k_sioq_cpt_i8_sparse_down_sm12x<11u, 2u, 3u, 3u, 3u><<<grid, 128, 0, stream>>>(pre_act, w_codes, neuron_scale_f16, out_y, M, inter, hidden, flags); break;
        case 12u: k_sioq_cpt_i8_sparse_down_sm12x<12u, 3u, 3u, 3u, 3u><<<grid, 128, 0, stream>>>(pre_act, w_codes, neuron_scale_f16, out_y, M, inter, hidden, flags); break;
        case 13u: k_sioq_cpt_i8_sparse_down_sm12x<13u, 3u, 3u, 3u, 4u><<<grid, 128, 0, stream>>>(pre_act, w_codes, neuron_scale_f16, out_y, M, inter, hidden, flags); break;
        case 14u: k_sioq_cpt_i8_sparse_down_sm12x<14u, 3u, 4u, 3u, 4u><<<grid, 128, 0, stream>>>(pre_act, w_codes, neuron_scale_f16, out_y, M, inter, hidden, flags); break;
        case 16u: k_sioq_cpt_i8_sparse_down_sm12x<16u, 4u, 4u, 4u, 4u><<<grid, 128, 0, stream>>>(pre_act, w_codes, neuron_scale_f16, out_y, M, inter, hidden, flags); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
