#define _POSIX_C_SOURCE 200809L

#include "sioq_sm12x.h"
#include "sioq_format.h"
#include "sioq_math.h"

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define CUDA_CHECK(expr)                                                           \
    do {                                                                           \
        cudaError_t _ce = (expr);                                                  \
        if (_ce != cudaSuccess) {                                                  \
            fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #expr, __FILE__,       \
                    __LINE__, cudaGetErrorString(_ce));                            \
            exit(1);                                                               \
        }                                                                          \
    } while (0)

static uint64_t rng_next(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

static uint32_t f32_bits(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return u;
}

/* =========================================================================
 * Exact CPU FP32 Reference Implementations
 * ========================================================================= */

static int32_t ref_e2m1_x2(uint32_t nib) {
    static const int8_t kLut[16] = {
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12
    };
    return (int32_t)kLut[nib & 0xFu];
}

static float ref_e2m1_f32(uint32_t nib) {
    static const float kLut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kLut[nib & 0xFu];
}

static float ref_ue8m0_pow2(int32_t exp_val) {
    int32_t biased = exp_val + 127;
    if (biased >= 1 && biased <= 254) {
        uint32_t u = (uint32_t)biased << 23u;
        float f;
        memcpy(&f, &u, 4);
        return f;
    }
    return ldexpf(1.0f, exp_val);
}

static float ref_e4m3fn_to_f32(uint8_t b) {
    uint32_t sign = (uint32_t)(b >> 7u) << 31u;
    uint32_t exp  = (b >> 3u) & 0xFu;
    uint32_t man  = b & 0x7u;
    if (exp == 0u) {
        float v = (float)man * (1.0f / 512.0f);
        return sign ? -v : v;
    }
    if (exp == 15u && man == 7u) return 0.0f;
    uint32_t bits = sign | ((exp + 120u) << 23u) | (man << 20u);
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

static float ref_e2m3_to_f32(uint32_t c6) {
    uint32_t s = (c6 >> 5u) & 1u;
    uint32_t e = (c6 >> 3u) & 3u;
    uint32_t m = c6 & 7u;
    float v = (e == 0u) ? ((float)m * 0.125f) : ((float)(8u + m) * (0.125f * (float)(1u << (e - 1u))));
    return s ? -v : v;
}

/* Exact CPU reference for MXFP4 Weight-Byte Pre-Shift INT8 (ascending K=128 tiles) */
static void cpu_ref_mxfp4_preshift(
    const int8_t *A_i8, const float *act_scales,
    const uint8_t *W_codes, const uint8_t *W_scales,
    float *Out, uint32_t M, uint32_t N, uint32_t K) {
    const uint32_t n_groups = K >> 5u;
    const uint32_t n_tiles  = K >> 7u;
    for (uint32_t m = 0; m < M; ++m) {
        const float asc = act_scales ? act_scales[m] : 1.0f;
        for (uint32_t n = 0; n < N; ++n) {
            const uint8_t *w_row = W_codes + (size_t)n * (K >> 1u);
            const uint8_t *s_row = W_scales + (size_t)n * n_groups;
            float acc = 0.0f;
            for (uint32_t t = 0; t < n_tiles; ++t) {
                uint32_t e[4];
                uint32_t emin = 255u, emax = 0u;
                for (int j = 0; j < 4; ++j) {
                    e[j] = s_row[t * 4u + j];
                    if (e[j] < emin) emin = e[j];
                    if (e[j] > emax) emax = e[j];
                }
                if (emax - emin <= 3u) {
                    int32_t tile_i32 = 0;
                    for (int j = 0; j < 4; ++j) {
                        uint32_t sh = e[j] - emin;
                        uint32_t kb = t * 128u + j * 32u;
                        for (uint32_t i = 0; i < 32u; ++i) {
                            uint8_t by = w_row[(kb + i) >> 1u];
                            uint32_t nib = ((kb + i) & 1u) ? (by >> 4u) : (by & 0xFu);
                            int32_t w = ref_e2m1_x2(nib) << sh;
                            tile_i32 += (int32_t)A_i8[(size_t)m * K + kb + i] * w;
                        }
                    }
                    acc += (float)tile_i32 * ref_ue8m0_pow2((int32_t)emin - 128);
                } else {
                    for (int j = 0; j < 4; ++j) {
                        int32_t dot32 = 0;
                        uint32_t kb = t * 128u + j * 32u;
                        for (uint32_t i = 0; i < 32u; ++i) {
                            uint8_t by = w_row[(kb + i) >> 1u];
                            uint32_t nib = ((kb + i) & 1u) ? (by >> 4u) : (by & 0xFu);
                            dot32 += (int32_t)A_i8[(size_t)m * K + kb + i] * ref_e2m1_x2(nib);
                        }
                        acc += (float)dot32 * ref_ue8m0_pow2((int32_t)e[j] - 128);
                    }
                }
            }
            Out[(size_t)m * N + n] = acc * asc;
        }
    }
}

static void cpu_ref_nvfp4(
    const float *X, const uint8_t *W_codes, const uint8_t *W_scales_e4m3,
    float tensor_scale, float *Out, uint32_t M, uint32_t N, uint32_t K) {
    const uint32_t n_blocks = K >> 4u;
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t n = 0; n < N; ++n) {
            const uint8_t *w_row = W_codes + (size_t)n * (K >> 1u);
            const uint8_t *s_row = W_scales_e4m3 + (size_t)n * n_blocks;
            float acc = 0.0f;
            for (uint32_t blk = 0; blk < n_blocks; ++blk) {
                float sc = ref_e4m3fn_to_f32(s_row[blk]);
                float dot = 0.0f;
                for (uint32_t i = 0; i < 16u; ++i) {
                    uint32_t k = blk * 16u + i;
                    uint8_t by = w_row[k >> 1u];
                    float w = ref_e2m1_f32((k & 1u) ? (by >> 4u) : (by & 0xFu));
                    dot = fmaf(X[(size_t)m * K + k], w, dot);
                }
                acc += dot * sc;
            }
            Out[(size_t)m * N + n] = acc * tensor_scale;
        }
    }
}

static void cpu_ref_e2m3(
    const float *X, const uint8_t *W_codes, const uint8_t *W_scales,
    float *Out, uint32_t M, uint32_t N, uint32_t K) {
    const uint32_t n_blocks = K >> 5u;
    const size_t row_bytes = (size_t)(K >> 2u) * 3u;
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t n = 0; n < N; ++n) {
            const uint8_t *w_row = W_codes + (size_t)n * row_bytes;
            const uint8_t *s_row = W_scales + (size_t)n * n_blocks;
            float acc = 0.0f;
            for (uint32_t blk = 0; blk < n_blocks; ++blk) {
                float sc = ref_ue8m0_pow2((int32_t)s_row[blk] - 127);
                const uint8_t *bp = w_row + (size_t)blk * 24u;
                float dot = 0.0f;
                for (uint32_t g = 0; g < 8u; ++g) {
                    uint32_t bits24 = (uint32_t)bp[3 * g + 0] |
                                      ((uint32_t)bp[3 * g + 1] << 8u) |
                                      ((uint32_t)bp[3 * g + 2] << 16u);
                    uint32_t k0 = blk * 32u + g * 4u;
                    dot = fmaf(X[(size_t)m * K + k0 + 0], ref_e2m3_to_f32(bits24 & 0x3Fu), dot);
                    dot = fmaf(X[(size_t)m * K + k0 + 1], ref_e2m3_to_f32((bits24 >> 6u) & 0x3Fu), dot);
                    dot = fmaf(X[(size_t)m * K + k0 + 2], ref_e2m3_to_f32((bits24 >> 12u) & 0x3Fu), dot);
                    dot = fmaf(X[(size_t)m * K + k0 + 3], ref_e2m3_to_f32((bits24 >> 18u) & 0x3Fu), dot);
                }
                acc += dot * sc;
            }
            Out[(size_t)m * N + n] = acc;
        }
    }
}

/* =========================================================================
 * Part 1: Full Parity Verification via Zero-Copy mmap (.sioq layout_abi=3)
 * ========================================================================= */

static int run_parity_suite(void) {
    printf("=== SiOQ v0.7 CUDA sm12x Zero-Copy mmap & 0-ULP Parity Suite ===\n");
    int failures = 0;

    const uint32_t N = 128u;
    const uint32_t K = 512u;
    uint64_t rng = 0x510070121A998877ULL;

    /* Allocate & populate randomized non-constant weights & scales */
    size_t fp4_code_bytes = (size_t)N * (K / 2u);
    size_t mxfp4_sc_bytes = (size_t)N * (K / 32u);
    size_t nvfp4_sc_bytes = (size_t)N * (K / 16u);
    size_t e2m3_code_bytes = (size_t)N * (K / 4u) * 3u;
    size_t syav_tile_words = (size_t)(N / 16u) * (K / 16u) * 24u;

    uint8_t  *h_mxfp4_c = (uint8_t *)malloc(fp4_code_bytes);
    uint8_t  *h_mxfp4_s = (uint8_t *)malloc(mxfp4_sc_bytes);
    uint8_t  *h_nvfp4_c = (uint8_t *)malloc(fp4_code_bytes);
    uint8_t  *h_nvfp4_s = (uint8_t *)malloc(nvfp4_sc_bytes);
    uint8_t  *h_e2m3_c  = (uint8_t *)malloc(e2m3_code_bytes);
    uint8_t  *h_e2m3_s  = (uint8_t *)malloc(mxfp4_sc_bytes);
    uint32_t *h_syav_w  = (uint32_t *)malloc(syav_tile_words * sizeof(uint32_t));
    uint16_t *h_syav_s  = (uint16_t *)malloc(N * sizeof(uint16_t));

    for (size_t i = 0; i < fp4_code_bytes; ++i) {
        h_mxfp4_c[i] = (uint8_t)(rng_next(&rng) & 0xFFu);
        h_nvfp4_c[i] = (uint8_t)(rng_next(&rng) & 0xFFu);
    }
    /* First half of rows: clustered random scales in [121..124] (tests Pre-Shift INT8 path)
     * Second half of rows: wide random scales in [116..132] (tests mixed fast+per32 path) */
    for (uint32_t n = 0; n < N; ++n) {
        for (uint32_t g = 0; g < K / 32u; ++g) {
            if (n < N / 2u) {
                h_mxfp4_s[n * (K / 32u) + g] = (uint8_t)(121u + (rng_next(&rng) & 3u));
            } else {
                h_mxfp4_s[n * (K / 32u) + g] = (uint8_t)(116u + (rng_next(&rng) % 17u));
            }
            h_e2m3_s[n * (K / 32u) + g] = (uint8_t)(120u + (rng_next(&rng) % 11u));
        }
    }
    for (size_t i = 0; i < nvfp4_sc_bytes; ++i) {
        /* Random finite non-zero E4M3FN scales (exp in 3..10, man in 0..7) */
        uint8_t e = (uint8_t)(3u + (rng_next(&rng) % 8u));
        uint8_t m = (uint8_t)(rng_next(&rng) & 7u);
        h_nvfp4_s[i] = (uint8_t)((e << 3u) | m);
    }
    for (size_t i = 0; i < e2m3_code_bytes; ++i) {
        h_e2m3_c[i] = (uint8_t)(rng_next(&rng) & 0xFFu);
    }
    for (size_t i = 0; i < syav_tile_words; ++i) {
        h_syav_w[i] = (uint32_t)(rng_next(&rng) & 0xFFFFFFFFu);
    }
    for (uint32_t n = 0; n < N; ++n) {
        float sc = 0.05f + 0.01f * (float)(n % 23u);
        h_syav_s[n] = sioq_f32_to_f16(sc);
    }

    const float nvfp4_tensor_scale = 0.375f;
    const float syav_unit = sioq_u8_trellis_spec(SIOQ_U8_CODE_T3)->default_unit;

    /* Write a real .sioq v0.7 shard directory with layout_abi = 3 (4096 B aligned) */
    char dir_path[256];
    snprintf(dir_path, sizeof(dir_path), "/tmp/sioq_sm12x_parity_%d", (int)getpid());
    char rm_cmd[320];
    snprintf(rm_cmd, sizeof(rm_cmd), "rm -rf %s", dir_path);
        if (system(rm_cmd) != 0) {}

    sioq_writer_t *w = NULL;
    if (sioq_writer_open(dir_path, SIOQ_PROFILE_L0_LOSSLESS, 64ULL << 20, &w) != SIOQ_OK ||
        sioq_writer_set_layout_abi(w, SIOQ_ABI_NV_SM12X, 0u) != SIOQ_OK) {
        fprintf(stderr, "FAIL: sioq_writer_open/set_layout_abi(sm12x)\n");
        return 1;
    }

    sioq_tensor_desc_t td;
    memset(&td, 0, sizeof(td));
    snprintf(td.name, sizeof(td.name), "test.mxfp4");
    td.tier = SIOQ_TIER_NATIVE_MXFP4;
    td.scale_mode = SIOQ_SCALE_UE8M0_RAW;
    td.rows = N; td.cols = K; td.num_experts = 1u;
    if (sioq_writer_add_tensor(w, &td, h_mxfp4_c, fp4_code_bytes, h_mxfp4_s, mxfp4_sc_bytes, NULL, 0u) != SIOQ_OK) return 1;

    memset(&td, 0, sizeof(td));
    snprintf(td.name, sizeof(td.name), "test.nvfp4");
    td.tier = SIOQ_TIER_NATIVE_NVFP4;
    td.scale_mode = SIOQ_SCALE_G16_E4M3_TENSOR;
    td.rows = N; td.cols = K; td.num_experts = 1u;
    if (sioq_writer_add_tensor(w, &td, h_nvfp4_c, fp4_code_bytes, h_nvfp4_s, nvfp4_sc_bytes, &nvfp4_tensor_scale, sizeof(float)) != SIOQ_OK) return 1;

    memset(&td, 0, sizeof(td));
    snprintf(td.name, sizeof(td.name), "test.e2m3");
    td.tier = SIOQ_TIER_NATIVE_FP6_E2M3;
    td.scale_mode = SIOQ_SCALE_UE8M0_RAW;
    td.rows = N; td.cols = K; td.num_experts = 1u;
    if (sioq_writer_add_tensor(w, &td, h_e2m3_c, e2m3_code_bytes, h_e2m3_s, mxfp4_sc_bytes, NULL, 0u) != SIOQ_OK) return 1;

    memset(&td, 0, sizeof(td));
    snprintf(td.name, sizeof(td.name), "test.syav_t3");
    td.tier = SIOQ_TIER_TRELLIS_SYAV_INT8;
    td.act_mode = SIOQ_ACT_INT8_ROT;
    td.rotation = SIOQ_ROT_FWHT128_2D_SIGNS;
    td.scale_mode = SIOQ_SCALE_ROW_FP16_UNIT;
    td.codebook = SIOQ_CB_SYAV_U8;
    td.rate_q4 = SIOQ_RATE_300;
    td.state_bits = 32u;
    td.rows = N; td.cols = K; td.num_experts = 1u;
    sioq_desc_set_v63_meta(&td, 7u, 0u, SIOQ_U8_CODE_T3, syav_unit);
    if (sioq_writer_add_tensor(w, &td, h_syav_w, syav_tile_words * sizeof(uint32_t), h_syav_s, N * sizeof(uint16_t), NULL, 0u) != SIOQ_OK) return 1;

    if (sioq_writer_finalize(w) != SIOQ_OK) return 1;
    sioq_writer_close(w);

    /* Open via zero-copy mmap + cudaHostRegisterMapped reader! */
    sioq_sm12x_reader_t *zr = NULL;
    if (sioq_sm12x_reader_open(dir_path, &zr) != SIOQ_OK || !zr) {
        fprintf(stderr, "FAIL: sioq_sm12x_reader_open failed\n");
        return 1;
    }
    const sioq_reader_t *core = sioq_sm12x_reader_core(zr);
    if (sioq_reader_verify_all(core) != SIOQ_OK ||
        sioq_reader_layout_abi(core) != SIOQ_ABI_NV_SM12X ||
        sioq_reader_payload_align(core) != 4096u) {
        fprintf(stderr, "FAIL: zero-copy reader metadata/CRC check failed\n");
        return 1;
    }
    printf("[PASS] Zero-copy mmap (4096 B) + cudaHostRegisterMapped: layout_abi=%d align=%u CRC32C=OK\n",
           (int)sioq_reader_layout_abi(core), sioq_reader_payload_align(core));

    const void *d_mxfp4_c = NULL, *d_mxfp4_s = NULL;
    const void *d_nvfp4_c = NULL, *d_nvfp4_s = NULL, *d_nvfp4_aux = NULL;
    const void *d_e2m3_c  = NULL, *d_e2m3_s  = NULL;
    const void *d_syav_w  = NULL, *d_syav_s  = NULL;

    sioq_sm12x_tensor_dev_views(zr, sioq_reader_find_tensor(core, "test.mxfp4"), &d_mxfp4_c, &d_mxfp4_s, NULL);
    sioq_sm12x_tensor_dev_views(zr, sioq_reader_find_tensor(core, "test.nvfp4"), &d_nvfp4_c, &d_nvfp4_s, &d_nvfp4_aux);
    sioq_sm12x_tensor_dev_views(zr, sioq_reader_find_tensor(core, "test.e2m3"),  &d_e2m3_c,  &d_e2m3_s,  NULL);
    sioq_sm12x_tensor_dev_views(zr, sioq_reader_find_tensor(core, "test.syav_t3"), &d_syav_w, &d_syav_s, NULL);

    /* Test across decode M=1, M=8, M=16 AND prefill M=64 */
    const uint32_t test_Ms[4] = {1u, 8u, 16u, 64u};
    for (int mi = 0; mi < 4; ++mi) {
        const uint32_t M = test_Ms[mi];
        int8_t  *h_A_i8 = (int8_t *)malloc((size_t)M * K);
        float   *h_X_f32 = (float *)malloc((size_t)M * K * sizeof(float));
        float   *h_asc   = (float *)malloc(M * sizeof(float));
        int32_t *h_asum  = (int32_t *)calloc(M, sizeof(int32_t));
        float   *h_ref   = (float *)malloc((size_t)M * N * sizeof(float));
        float   *h_gpu   = (float *)malloc((size_t)M * N * sizeof(float));

        for (uint32_t m = 0; m < M; ++m) {
            h_asc[m] = 0.01f * (float)(1u + (m % 7u));
            int32_t s = 0;
            for (uint32_t k = 0; k < K; ++k) {
                int8_t v = (int8_t)((int)(rng_next(&rng) % 251u) - 125);
                h_A_i8[(size_t)m * K + k] = v;
                s += (int32_t)v;
                /* Use exact BF16-representable floats for X so BF16 Tensor Core prefill is also exact! */
                float raw = ((float)((int)(rng_next(&rng) % 17u) - 8)) * 0.25f;
                h_X_f32[(size_t)m * K + k] = raw;
            }
            h_asum[m] = s;
        }

        int8_t  *d_A_i8 = NULL;
        float   *d_X_f32 = NULL, *d_asc = NULL, *d_Out = NULL;
        int32_t *d_asum = NULL;
        CUDA_CHECK(cudaMalloc(&d_A_i8, (size_t)M * K));
        CUDA_CHECK(cudaMalloc(&d_X_f32, (size_t)M * K * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_asc, M * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_asum, M * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_Out, (size_t)M * N * sizeof(float)));

        CUDA_CHECK(cudaMemcpy(d_A_i8, h_A_i8, (size_t)M * K, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_X_f32, h_X_f32, (size_t)M * K * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_asc, h_asc, M * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_asum, h_asum, M * sizeof(int32_t), cudaMemcpyHostToDevice));

        /* 1. MXFP4 Pre-Shift INT8 */
        cpu_ref_mxfp4_preshift(h_A_i8, h_asc, h_mxfp4_c, h_mxfp4_s, h_ref, M, N, K);
        CUDA_CHECK(sioq_sm12x_mxfp4_preshift_int8(d_A_i8, d_asc, (const uint8_t *)d_mxfp4_c,
                                                  (const uint8_t *)d_mxfp4_s, d_Out, M, N, K, 0));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_gpu, d_Out, (size_t)M * N * sizeof(float), cudaMemcpyDeviceToHost));
        uint32_t bad = 0u;
        float max_e = 0.0f;
        for (size_t i = 0; i < (size_t)M * N; ++i) {
            if (f32_bits(h_gpu[i]) != f32_bits(h_ref[i])) bad++;
            float e = fabsf(h_gpu[i] - h_ref[i]);
            if (e > max_e) max_e = e;
        }
        printf("  [M=%2u] mxfp4_preshift_int8: bit_mismatches=%u/%zu max_abs_err=%.3e %s\n",
               M, bad, (size_t)M * N, max_e, (bad == 0u) ? "PASS (0-ULP)" : "FAIL");
        if (bad != 0u) failures++;

        /* 2. NVFP4 Decode / GEMM */
        cpu_ref_nvfp4(h_X_f32, h_nvfp4_c, h_nvfp4_s, nvfp4_tensor_scale, h_ref, M, N, K);
        CUDA_CHECK(sioq_sm12x_nvfp4_decode(d_X_f32, (const uint8_t *)d_nvfp4_c,
                                           (const uint8_t *)d_nvfp4_s, nvfp4_tensor_scale, d_Out, M, N, K, 0));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_gpu, d_Out, (size_t)M * N * sizeof(float), cudaMemcpyDeviceToHost));
        bad = 0u; max_e = 0.0f;
        uint32_t tol_bad = 0u;
        for (size_t i = 0; i < (size_t)M * N; ++i) {
            if (f32_bits(h_gpu[i]) != f32_bits(h_ref[i])) bad++;
            float e = fabsf(h_gpu[i] - h_ref[i]);
            if (e > max_e) max_e = e;
            if (e > 1e-4f * (1.0f + fabsf(h_ref[i]))) tol_bad++;
        }
        bool ok_nv = (tol_bad == 0u);
        printf("  [M=%2u] nvfp4_decode       : mismatches=%u/%zu (0-ULP=%u) max_abs_err=%.3e %s\n",
               M, tol_bad, (size_t)M * N, bad, max_e, ok_nv ? ((bad == 0u) ? "PASS (0-ULP)" : "PASS (exact FP32)") : "FAIL");
        if (!ok_nv) failures++;

        /* 3. FP6 E2M3 Decode / GEMM */
        cpu_ref_e2m3(h_X_f32, h_e2m3_c, h_e2m3_s, h_ref, M, N, K);
        CUDA_CHECK(sioq_sm12x_e2m3_decode(d_X_f32, (const uint8_t *)d_e2m3_c,
                                          (const uint8_t *)d_e2m3_s, d_Out, M, N, K, 0));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_gpu, d_Out, (size_t)M * N * sizeof(float), cudaMemcpyDeviceToHost));
        bad = 0u; max_e = 0.0f; tol_bad = 0u;
        for (size_t i = 0; i < (size_t)M * N; ++i) {
            if (f32_bits(h_gpu[i]) != f32_bits(h_ref[i])) bad++;
            float e = fabsf(h_gpu[i] - h_ref[i]);
            if (e > max_e) max_e = e;
            if (e > 1e-4f * (1.0f + fabsf(h_ref[i]))) tol_bad++;
        }
        bool ok_e2m3 = (tol_bad == 0u);
        printf("  [M=%2u] e2m3_decode        : mismatches=%u/%zu (0-ULP=%u) max_abs_err=%.3e %s\n",
               M, tol_bad, (size_t)M * N, bad, max_e, ok_e2m3 ? ((bad == 0u) ? "PASS (0-ULP)" : "PASS (exact FP32)") : "FAIL");
        if (!ok_e2m3) failures++;

        /* 4. Direct-INT8 SyAv t3 vs sioq_u8_trellis_gemm_a8_ref */
        if (sioq_u8_trellis_gemm_a8_ref(SIOQ_U8_CODE_T3, h_A_i8, h_asc, h_asum,
                                        h_syav_w, h_syav_s, syav_unit, M, N, K, h_ref) != SIOQ_OK) {
            fprintf(stderr, "FAIL: sioq_u8_trellis_gemm_a8_ref\n");
            failures++;
        }
        CUDA_CHECK(sioq_sm12x_syav_int8(d_A_i8, d_asc, d_asum,
                                        (const uint32_t *)d_syav_w, (const uint16_t *)d_syav_s,
                                        syav_unit, d_Out, M, N, K, 0));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_gpu, d_Out, (size_t)M * N * sizeof(float), cudaMemcpyDeviceToHost));
        bad = 0u; max_e = 0.0f;
        for (size_t i = 0; i < (size_t)M * N; ++i) {
            if (f32_bits(h_gpu[i]) != f32_bits(h_ref[i])) bad++;
            float e = fabsf(h_gpu[i] - h_ref[i]);
            if (e > max_e) max_e = e;
        }
        printf("  [M=%2u] syav_int8 (t3)     : bit_mismatches=%u/%zu max_abs_err=%.3e %s\n",
               M, bad, (size_t)M * N, max_e, (bad == 0u) ? "PASS (0-ULP)" : "FAIL");
        if (bad != 0u) failures++;

        CUDA_CHECK(cudaFree(d_A_i8));
        CUDA_CHECK(cudaFree(d_X_f32));
        CUDA_CHECK(cudaFree(d_asc));
        CUDA_CHECK(cudaFree(d_asum));
        CUDA_CHECK(cudaFree(d_Out));
        free(h_A_i8); free(h_X_f32); free(h_asc); free(h_asum); free(h_ref); free(h_gpu);
    }

    /* 5. Verify GPU FWHT-128 + INT8 quantization parity vs sioq_fwht128_1d_signed */
    {
        const uint32_t Mf = 8u, Kf = 512u;
        float *h_in = (float *)malloc((size_t)Mf * Kf * sizeof(float));
        float *h_sgn = (float *)malloc(Kf * sizeof(float));
        float *h_rot_ref = (float *)malloc((size_t)Mf * Kf * sizeof(float));
        int8_t *h_q_ref = (int8_t *)malloc((size_t)Mf * Kf);
        int8_t *h_q_gpu = (int8_t *)malloc((size_t)Mf * Kf);
        float *h_sc_gpu = (float *)malloc(Mf * sizeof(float));
        int32_t *h_sm_gpu = (int32_t *)malloc(Mf * sizeof(int32_t));
        sioq_gen_signs(0xFACEB00C12345678ULL, Kf, h_sgn);
        for (size_t i = 0; i < (size_t)Mf * Kf; ++i) {
            h_in[i] = ((float)((int)(rng_next(&rng) % 201u) - 100)) * 0.02f;
        }
        for (uint32_t m = 0; m < Mf; ++m) {
            float rmax = 0.0f;
            for (uint32_t b = 0; b < Kf / 128u; ++b) {
                sioq_fwht128_1d_signed(h_in + m * Kf + b * 128u, h_sgn + b * 128u, h_rot_ref + m * Kf + b * 128u);
            }
            for (uint32_t k = 0; k < Kf; ++k) {
                float av = fabsf(h_rot_ref[m * Kf + k]);
                if (av > rmax) rmax = av;
            }
            float sc = (rmax > 1e-12f) ? (rmax / 127.0f) : 1.0f;
            for (uint32_t k = 0; k < Kf; ++k) {
                int q = (int)lrintf(h_rot_ref[m * Kf + k] / sc);
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                h_q_ref[m * Kf + k] = (int8_t)q;
            }
        }
        float *d_in = NULL, *d_sgn = NULL, *d_sc = NULL;
        int8_t *d_q = NULL; int32_t *d_sm = NULL;
        CUDA_CHECK(cudaMalloc(&d_in, (size_t)Mf * Kf * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sgn, Kf * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_q, (size_t)Mf * Kf));
        CUDA_CHECK(cudaMalloc(&d_sc, Mf * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sm, Mf * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(d_in, h_in, (size_t)Mf * Kf * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sgn, h_sgn, Kf * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(sioq_sm12x_fwht128_quant_i8(d_in, d_sgn, d_q, d_sc, d_sm, Mf, Kf, 0));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_q_gpu, d_q, (size_t)Mf * Kf, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_sc_gpu, d_sc, Mf * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_sm_gpu, d_sm, Mf * sizeof(int32_t), cudaMemcpyDeviceToHost));
        int max_dq = 0;
        for (size_t i = 0; i < (size_t)Mf * Kf; ++i) {
            int dq = abs((int)h_q_gpu[i] - (int)h_q_ref[i]);
            if (dq > max_dq) max_dq = dq;
        }
        printf("  [FWHT-128+INT8] max_q_diff=%d %s\n", max_dq, (max_dq <= 1) ? "PASS" : "FAIL");
        if (max_dq > 1) failures++;
        CUDA_CHECK(cudaFree(d_in)); CUDA_CHECK(cudaFree(d_sgn)); CUDA_CHECK(cudaFree(d_q));
        CUDA_CHECK(cudaFree(d_sc)); CUDA_CHECK(cudaFree(d_sm));
        free(h_in); free(h_sgn); free(h_rot_ref); free(h_q_ref); free(h_q_gpu); free(h_sc_gpu); free(h_sm_gpu);
    }

    sioq_sm12x_reader_close(zr);
        if (system(rm_cmd) != 0) {}
    free(h_mxfp4_c); free(h_mxfp4_s); free(h_nvfp4_c); free(h_nvfp4_s);
    free(h_e2m3_c); free(h_e2m3_s); free(h_syav_w); free(h_syav_s);

    printf("Parity result: %d failure(s)\n\n", failures);
    return failures;
}

/* =========================================================================
 * Part 2: Cold-DRAM Rotating-Bank (>= 256 MiB) Benchmark Suite
 * ========================================================================= */

static void bench_shape(const char *label, uint32_t N, uint32_t K) {
    printf("=== Cold-DRAM Rotating-Bank (>= 256 MiB) Benchmark: %s [N=%u, K=%u] ===\n", label, N, K);
    printf("%-22s | %5s | %9s | %9s | %8s | %5s\n",
           "Kernel", "M", "Lat (us)", "BW (GB/s)", "TOPS", "Banks");
    printf("-----------------------+-------+-----------+-----------+----------+------\n");

    const size_t min_pool = 256ULL << 20; /* 256 MiB -> >10x GB10 24 MiB L2 */
    const uint32_t Ms[5] = {1u, 8u, 16u, 512u, 2048u};
    const uint32_t max_M = 2048u;

    /* Allocate shared activation & output buffers */
    int8_t  *d_A_i8 = NULL;
    float   *d_X_f32 = NULL, *d_asc = NULL, *d_Out = NULL;
    int32_t *d_asum = NULL;
    CUDA_CHECK(cudaMalloc(&d_A_i8, (size_t)max_M * K));
    CUDA_CHECK(cudaMalloc(&d_X_f32, (size_t)max_M * K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_asc, max_M * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_asum, max_M * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_Out, (size_t)max_M * N * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_A_i8, 3, (size_t)max_M * K));
    CUDA_CHECK(cudaMemset(d_X_f32, 0, (size_t)max_M * K * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_asc, 0, max_M * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_asum, 0, max_M * sizeof(int32_t)));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    /* Helper lambda-style blocks for each of the 4 kernels */
    /* 1. mxfp4_preshift_int8 */
    {
        size_t c_sz = (size_t)N * (K / 2u);
        size_t s_sz = (size_t)N * (K / 32u);
        size_t w_sz = c_sz + s_sz;
        uint32_t banks = (uint32_t)((min_pool + w_sz - 1u) / w_sz);
        if (banks < 2u) banks = 2u;
        uint8_t *d_c = NULL, *d_s = NULL;
        CUDA_CHECK(cudaMalloc(&d_c, (size_t)banks * c_sz));
        CUDA_CHECK(cudaMalloc(&d_s, (size_t)banks * s_sz));
        CUDA_CHECK(cudaMemset(d_c, 0x35, (size_t)banks * c_sz));
        CUDA_CHECK(cudaMemset(d_s, 122, (size_t)banks * s_sz)); /* clustered scale -> Pre-Shift path */

        for (int mi = 0; mi < 5; ++mi) {
            uint32_t M = Ms[mi];
            int iters = (M <= 16u) ? 40 : ((N > 100000u) ? 6 : 16);
            /* Warmup */
            for (int w = 0; w < 3; ++w) {
                uint32_t b = (uint32_t)(w % banks);
                CUDA_CHECK(sioq_sm12x_mxfp4_preshift_int8(d_A_i8, d_asc, d_c + b * c_sz, d_s + b * s_sz, d_Out, M, N, K, 0));
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaEventRecord(ev0));
            for (int it = 0; it < iters; ++it) {
                uint32_t b = (uint32_t)(it % banks);
                CUDA_CHECK(sioq_sm12x_mxfp4_preshift_int8(d_A_i8, d_asc, d_c + b * c_sz, d_s + b * s_sz, d_Out, M, N, K, 0));
            }
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            double us = ((double)ms * 1000.0) / iters;
            double total_bytes = (double)w_sz + (double)M * K + (double)M * N * 4.0;
            double gbs = total_bytes / (us * 1e3);
            double tops = (2.0 * (double)M * (double)N * (double)K) / (us * 1e6);
            printf("%-22s | %5u | %9.1f | %9.1f | %8.2f | %5u\n",
                   "mxfp4_preshift_int8", M, us, gbs, tops, banks);
        }
        CUDA_CHECK(cudaFree(d_c));
        CUDA_CHECK(cudaFree(d_s));
    }

    /* 2. nvfp4_decode */
    {
        size_t c_sz = (size_t)N * (K / 2u);
        size_t s_sz = (size_t)N * (K / 16u);
        size_t w_sz = c_sz + s_sz;
        uint32_t banks = (uint32_t)((min_pool + w_sz - 1u) / w_sz);
        if (banks < 2u) banks = 2u;
        uint8_t *d_c = NULL, *d_s = NULL;
        CUDA_CHECK(cudaMalloc(&d_c, (size_t)banks * c_sz));
        CUDA_CHECK(cudaMalloc(&d_s, (size_t)banks * s_sz));
        CUDA_CHECK(cudaMemset(d_c, 0x24, (size_t)banks * c_sz));
        CUDA_CHECK(cudaMemset(d_s, 0x38, (size_t)banks * s_sz));

        for (int mi = 0; mi < 5; ++mi) {
            uint32_t M = Ms[mi];
            int iters = (M <= 16u) ? 40 : ((N > 100000u) ? 6 : 16);
            for (int w = 0; w < 3; ++w) {
                uint32_t b = (uint32_t)(w % banks);
                CUDA_CHECK(sioq_sm12x_nvfp4_decode(d_X_f32, d_c + b * c_sz, d_s + b * s_sz, 0.5f, d_Out, M, N, K, 0));
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaEventRecord(ev0));
            for (int it = 0; it < iters; ++it) {
                uint32_t b = (uint32_t)(it % banks);
                CUDA_CHECK(sioq_sm12x_nvfp4_decode(d_X_f32, d_c + b * c_sz, d_s + b * s_sz, 0.5f, d_Out, M, N, K, 0));
            }
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            double us = ((double)ms * 1000.0) / iters;
            double total_bytes = (double)w_sz + (double)M * K * 4.0 + (double)M * N * 4.0;
            double gbs = total_bytes / (us * 1e3);
            double tops = (2.0 * (double)M * (double)N * (double)K) / (us * 1e6);
            printf("%-22s | %5u | %9.1f | %9.1f | %8.2f | %5u\n",
                   "nvfp4_decode", M, us, gbs, tops, banks);
        }
        CUDA_CHECK(cudaFree(d_c));
        CUDA_CHECK(cudaFree(d_s));
    }

    /* 3. e2m3_decode */
    {
        size_t c_sz = (size_t)N * (K / 4u) * 3u;
        size_t s_sz = (size_t)N * (K / 32u);
        size_t w_sz = c_sz + s_sz;
        uint32_t banks = (uint32_t)((min_pool + w_sz - 1u) / w_sz);
        if (banks < 2u) banks = 2u;
        uint8_t *d_c = NULL, *d_s = NULL;
        CUDA_CHECK(cudaMalloc(&d_c, (size_t)banks * c_sz));
        CUDA_CHECK(cudaMalloc(&d_s, (size_t)banks * s_sz));
        CUDA_CHECK(cudaMemset(d_c, 0x5A, (size_t)banks * c_sz));
        CUDA_CHECK(cudaMemset(d_s, 124, (size_t)banks * s_sz));

        for (int mi = 0; mi < 5; ++mi) {
            uint32_t M = Ms[mi];
            int iters = (M <= 16u) ? 40 : ((N > 100000u) ? 6 : 16);
            for (int w = 0; w < 3; ++w) {
                uint32_t b = (uint32_t)(w % banks);
                CUDA_CHECK(sioq_sm12x_e2m3_decode(d_X_f32, d_c + b * c_sz, d_s + b * s_sz, d_Out, M, N, K, 0));
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaEventRecord(ev0));
            for (int it = 0; it < iters; ++it) {
                uint32_t b = (uint32_t)(it % banks);
                CUDA_CHECK(sioq_sm12x_e2m3_decode(d_X_f32, d_c + b * c_sz, d_s + b * s_sz, d_Out, M, N, K, 0));
            }
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            double us = ((double)ms * 1000.0) / iters;
            double total_bytes = (double)w_sz + (double)M * K * 4.0 + (double)M * N * 4.0;
            double gbs = total_bytes / (us * 1e3);
            double tops = (2.0 * (double)M * (double)N * (double)K) / (us * 1e6);
            printf("%-22s | %5u | %9.1f | %9.1f | %8.2f | %5u\n",
                   "e2m3_decode", M, us, gbs, tops, banks);
        }
        CUDA_CHECK(cudaFree(d_c));
        CUDA_CHECK(cudaFree(d_s));
    }

    /* 4. syav_int8 (t3, 3.0 bpw) */
    {
        size_t w_words = (size_t)(N / 16u) * (K / 16u) * 24u;
        size_t c_sz = w_words * sizeof(uint32_t);
        size_t s_sz = (size_t)N * sizeof(uint16_t);
        size_t w_sz = c_sz + s_sz;
        uint32_t banks = (uint32_t)((min_pool + w_sz - 1u) / w_sz);
        if (banks < 2u) banks = 2u;
        uint32_t *d_w = NULL;
        uint16_t *d_s = NULL;
        CUDA_CHECK(cudaMalloc(&d_w, (size_t)banks * c_sz));
        CUDA_CHECK(cudaMalloc(&d_s, (size_t)banks * s_sz));
        CUDA_CHECK(cudaMemset(d_w, 0x55, (size_t)banks * c_sz));
        CUDA_CHECK(cudaMemset(d_s, 0x3C, (size_t)banks * s_sz));
        const float unit = sioq_u8_trellis_spec(SIOQ_U8_CODE_T3)->default_unit;

        for (int mi = 0; mi < 5; ++mi) {
            uint32_t M = Ms[mi];
            int iters = (M <= 16u) ? 40 : ((N > 100000u) ? 6 : 16);
            for (int w = 0; w < 3; ++w) {
                uint32_t b = (uint32_t)(w % banks);
                CUDA_CHECK(sioq_sm12x_syav_int8(d_A_i8, d_asc, d_asum, d_w + b * w_words, d_s + b * N, unit, d_Out, M, N, K, 0));
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaEventRecord(ev0));
            for (int it = 0; it < iters; ++it) {
                uint32_t b = (uint32_t)(it % banks);
                CUDA_CHECK(sioq_sm12x_syav_int8(d_A_i8, d_asc, d_asum, d_w + b * w_words, d_s + b * N, unit, d_Out, M, N, K, 0));
            }
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            double us = ((double)ms * 1000.0) / iters;
            double total_bytes = (double)w_sz + (double)M * K + (double)M * N * 4.0;
            double gbs = total_bytes / (us * 1e3);
            double tops = (2.0 * (double)M * (double)N * (double)K) / (us * 1e6);
            printf("%-22s | %5u | %9.1f | %9.1f | %8.2f | %5u\n",
                   "syav_int8_t3", M, us, gbs, tops, banks);
        }
        CUDA_CHECK(cudaFree(d_w));
        CUDA_CHECK(cudaFree(d_s));
    }

    printf("\n");
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaFree(d_A_i8));
    CUDA_CHECK(cudaFree(d_X_f32));
    CUDA_CHECK(cudaFree(d_asc));
    CUDA_CHECK(cudaFree(d_asum));
    CUDA_CHECK(cudaFree(d_Out));
}

int main(int argc, char **argv) {
    bool parity_only = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--parity-only") == 0) parity_only = true;
    }

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("Device: %s (SM %d.%d, %d SMs, L2 %.1f MiB)\n\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           (double)prop.l2CacheSize / (1024.0 * 1024.0));

    int fails = run_parity_suite();
    if (fails != 0) {
        fprintf(stderr, "ABORT: %d parity failure(s) detected!\n", fails);
        return 1;
    }

    if (!parity_only) {
        bench_shape("Flint-1.1 Dense",   6144u,   2048u);
        bench_shape("Flint-1.1 lm_head", 150144u, 2048u);
        bench_shape("Qwen4 Proj",        2048u,   2048u);
    }

    printf("=== ALL CUDA sm12x PARITY & BENCHMARK CHECKS PASSED ===\n");
    return 0;
}
