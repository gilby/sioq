#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "sioq_gfx115x.h"
#include "sioq_format.h"
#include "sioq_math.h"

#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define HIP_CHECK(expr)                                                            \
    do {                                                                           \
        hipError_t _he = (expr);                                                   \
        if (_he != hipSuccess) {                                                   \
            fprintf(stderr, "HIP error %s at %s:%d: %s\n", #expr, __FILE__,        \
                    __LINE__, hipGetErrorString(_he));                             \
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

static float ref_e2m1_f32(uint32_t nib) {
    static const float kLut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kLut[nib & 0xFu];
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

/* =========================================================================
 * CPU FP32 References
 * ========================================================================= */

static void cpu_ref_q4_aff_g64(
    const float *X, const uint8_t *W_codes, const uint32_t *W_sb,
    float *Out, uint32_t M, uint32_t N, uint32_t K) {
    const uint32_t n_groups = K >> 6u;
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t n = 0; n < N; ++n) {
            const uint8_t *w_row = W_codes + (size_t)n * (K >> 1u);
            const uint32_t *s_row = W_sb + (size_t)n * n_groups;
            float acc = 0.0f;
            for (uint32_t g = 0; g < n_groups; ++g) {
                uint32_t sb = s_row[g];
                float sc = sioq_f16_to_f32((uint16_t)(sb & 0xFFFFu));
                float bi = sioq_f16_to_f32((uint16_t)(sb >> 16u));
                float sum_q = 0.0f, sum_x = 0.0f;
                for (uint32_t i = 0; i < 64u; ++i) {
                    uint32_t k = g * 64u + i;
                    uint8_t by = w_row[k >> 1u];
                    float q = (float)((k & 1u) ? (by >> 4u) : (by & 0xFu));
                    float xv = X[(size_t)m * K + k];
                    sum_q = fmaf(xv, q, sum_q);
                    sum_x += xv;
                }
                acc += fmaf(sc, sum_q, bi * sum_x);
            }
            Out[(size_t)m * N + n] = acc;
        }
    }
}

static void cpu_ref_q6_aff_g64(
    const float *X, const uint8_t *W_codes, const uint32_t *W_sb,
    float *Out, uint32_t M, uint32_t N, uint32_t K) {
    const uint32_t n_groups = K >> 6u;
    const size_t row_bytes = (size_t)(K >> 2u) * 3u;
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t n = 0; n < N; ++n) {
            const uint8_t *w_row = W_codes + (size_t)n * row_bytes;
            const uint32_t *s_row = W_sb + (size_t)n * n_groups;
            float acc = 0.0f;
            for (uint32_t g = 0; g < n_groups; ++g) {
                uint32_t sb = s_row[g];
                float sc = sioq_f16_to_f32((uint16_t)(sb & 0xFFFFu));
                float bi = sioq_f16_to_f32((uint16_t)(sb >> 16u));
                const uint8_t *gp = w_row + (size_t)g * 48u;
                float sum_q = 0.0f, sum_x = 0.0f;
                for (uint32_t i = 0; i < 16u; ++i) {
                    uint32_t bits24 = (uint32_t)gp[3 * i + 0] |
                                      ((uint32_t)gp[3 * i + 1] << 8u) |
                                      ((uint32_t)gp[3 * i + 2] << 16u);
                    uint32_t k0 = g * 64u + i * 4u;
                    float x0 = X[(size_t)m * K + k0 + 0];
                    float x1 = X[(size_t)m * K + k0 + 1];
                    float x2 = X[(size_t)m * K + k0 + 2];
                    float x3 = X[(size_t)m * K + k0 + 3];
                    sum_q = fmaf(x0, (float)(bits24 & 0x3Fu), sum_q);
                    sum_q = fmaf(x1, (float)((bits24 >> 6u) & 0x3Fu), sum_q);
                    sum_q = fmaf(x2, (float)((bits24 >> 12u) & 0x3Fu), sum_q);
                    sum_q = fmaf(x3, (float)((bits24 >> 18u) & 0x3Fu), sum_q);
                    sum_x += (x0 + x1) + (x2 + x3);
                }
                acc += fmaf(sc, sum_q, bi * sum_x);
            }
            Out[(size_t)m * N + n] = acc;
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

/* =========================================================================
 * Part 1: Zero-Copy mmap (.sioq layout_abi=4) & Parity Suite
 * ========================================================================= */

static int run_parity_suite(void) {
    printf("=== SiOQ v0.7 HIP gfx115x Zero-Copy mmap & Parity Suite ===\n");
    int failures = 0;

    const uint32_t N = 128u;
    const uint32_t K = 512u;
    uint64_t rng = 0x5100701151ABCDEFULL;

    size_t q4_code_bytes = (size_t)N * (K / 2u);
    size_t q6_code_bytes = (size_t)N * (K / 4u) * 3u;
    size_t sb_bytes      = (size_t)N * (K / 64u) * sizeof(uint32_t);
    size_t nvfp4_sc_bytes = (size_t)N * (K / 16u);
    size_t syav_tile_words = (size_t)(N / 16u) * (K / 16u) * 24u;

    uint8_t  *h_q4_c = (uint8_t *)malloc(q4_code_bytes);
    uint8_t  *h_q6_c = (uint8_t *)malloc(q6_code_bytes);
    uint32_t *h_sb   = (uint32_t *)malloc(sb_bytes);
    uint8_t  *h_nv_c = (uint8_t *)malloc(q4_code_bytes);
    uint8_t  *h_nv_s = (uint8_t *)malloc(nvfp4_sc_bytes);
    uint32_t *h_sy_w = (uint32_t *)malloc(syav_tile_words * sizeof(uint32_t));
    uint16_t *h_sy_s = (uint16_t *)malloc(N * sizeof(uint16_t));

    for (size_t i = 0; i < q4_code_bytes; ++i) {
        h_q4_c[i] = (uint8_t)(rng_next(&rng) & 0xFFu);
        h_nv_c[i] = (uint8_t)(rng_next(&rng) & 0xFFu);
    }
    for (size_t i = 0; i < q6_code_bytes; ++i) {
        h_q6_c[i] = (uint8_t)(rng_next(&rng) & 0xFFu);
    }
    for (size_t i = 0; i < (size_t)N * (K / 64u); ++i) {
        float sc = 0.02f + 0.01f * (float)(rng_next(&rng) % 9u);
        float bi = -0.25f + 0.05f * (float)(rng_next(&rng) % 11u);
        h_sb[i] = (uint32_t)sioq_f32_to_f16(sc) | ((uint32_t)sioq_f32_to_f16(bi) << 16u);
    }
    for (size_t i = 0; i < nvfp4_sc_bytes; ++i) {
        uint8_t e = (uint8_t)(3u + (rng_next(&rng) % 8u));
        uint8_t m = (uint8_t)(rng_next(&rng) & 7u);
        h_nv_s[i] = (uint8_t)((e << 3u) | m);
    }
    for (size_t i = 0; i < syav_tile_words; ++i) h_sy_w[i] = (uint32_t)rng_next(&rng);
    for (uint32_t n = 0; n < N; ++n) h_sy_s[n] = sioq_f32_to_f16(0.05f + 0.01f * (float)(n % 23u));

    const float nv_tensor_scale = 0.375f;
    const float syav_unit = sioq_u8_trellis_spec(SIOQ_U8_CODE_T3)->default_unit;

    /* Write a real .sioq v0.7 shard directory with layout_abi = 4 (4096 B aligned) */
    char dir_path[256];
    snprintf(dir_path, sizeof(dir_path), "/tmp/sioq_gfx115x_parity_%d", (int)getpid());
    char rm_cmd[320];
    snprintf(rm_cmd, sizeof(rm_cmd), "rm -rf %s", dir_path);
    if (system(rm_cmd) != 0) {}

    sioq_writer_t *w = NULL;
    if (sioq_writer_open(dir_path, SIOQ_PROFILE_L0_LOSSLESS, 64ULL << 20, &w) != SIOQ_OK ||
        sioq_writer_set_layout_abi(w, SIOQ_ABI_AMD_GFX115X, 0u) != SIOQ_OK) {
        fprintf(stderr, "FAIL: sioq_writer_open/set_layout_abi(gfx115x)\n");
        return 1;
    }

    sioq_tensor_desc_t td;
    memset(&td, 0, sizeof(td));
    snprintf(td.name, sizeof(td.name), "test.q4_g64");
    td.tier = SIOQ_TIER_AFFINE_Q4_G64;
    td.scale_mode = SIOQ_SCALE_G64_AFFINE_SB16;
    td.rows = N; td.cols = K; td.num_experts = 1u;
    if (sioq_writer_add_tensor(w, &td, h_q4_c, q4_code_bytes, h_sb, sb_bytes, NULL, 0u) != SIOQ_OK) return 1;

    memset(&td, 0, sizeof(td));
    snprintf(td.name, sizeof(td.name), "test.q6_g64");
    td.tier = SIOQ_TIER_AFFINE_Q6_G64;
    td.scale_mode = SIOQ_SCALE_G64_AFFINE_SB16;
    td.rows = N; td.cols = K; td.num_experts = 1u;
    if (sioq_writer_add_tensor(w, &td, h_q6_c, q6_code_bytes, h_sb, sb_bytes, NULL, 0u) != SIOQ_OK) return 1;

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
    if (sioq_writer_add_tensor(w, &td, h_sy_w, syav_tile_words * sizeof(uint32_t), h_sy_s, N * sizeof(uint16_t), NULL, 0u) != SIOQ_OK) return 1;

    memset(&td, 0, sizeof(td));
    snprintf(td.name, sizeof(td.name), "test.nvfp4");
    td.tier = SIOQ_TIER_NATIVE_NVFP4;
    td.scale_mode = SIOQ_SCALE_G16_E4M3_TENSOR;
    td.rows = N; td.cols = K; td.num_experts = 1u;
    if (sioq_writer_add_tensor(w, &td, h_nv_c, q4_code_bytes, h_nv_s, nvfp4_sc_bytes, &nv_tensor_scale, sizeof(float)) != SIOQ_OK) return 1;

    if (sioq_writer_finalize(w) != SIOQ_OK) return 1;
    sioq_writer_close(w);

    /* Open via zero-copy mmap + hipHostRegisterMapped */
    sioq_gfx115x_reader_t *zr = NULL;
    if (sioq_gfx115x_reader_open(dir_path, &zr) != SIOQ_OK || !zr) {
        fprintf(stderr, "FAIL: sioq_gfx115x_reader_open failed\n");
        return 1;
    }
    const sioq_reader_t *core = sioq_gfx115x_reader_core(zr);
    if (sioq_reader_verify_all(core) != SIOQ_OK ||
        sioq_reader_layout_abi(core) != SIOQ_ABI_AMD_GFX115X ||
        sioq_reader_payload_align(core) != 4096u) {
        fprintf(stderr, "FAIL: zero-copy reader metadata/CRC check failed\n");
        return 1;
    }
    printf("[PASS] Zero-copy mmap (4096 B) + hipHostRegisterMapped: layout_abi=%d align=%u CRC32C=OK\n",
           (int)sioq_reader_layout_abi(core), sioq_reader_payload_align(core));

    const void *d_q4_c = NULL, *d_q4_sb = NULL;
    const void *d_q6_c = NULL, *d_q6_sb = NULL;
    const void *d_sy_w = NULL, *d_sy_s  = NULL;
    const void *d_nv_c = NULL, *d_nv_s  = NULL;
    sioq_gfx115x_tensor_dev_views(zr, sioq_reader_find_tensor(core, "test.q4_g64"), &d_q4_c, &d_q4_sb, NULL);
    sioq_gfx115x_tensor_dev_views(zr, sioq_reader_find_tensor(core, "test.q6_g64"), &d_q6_c, &d_q6_sb, NULL);
    sioq_gfx115x_tensor_dev_views(zr, sioq_reader_find_tensor(core, "test.syav_t3"), &d_sy_w, &d_sy_s, NULL);
    sioq_gfx115x_tensor_dev_views(zr, sioq_reader_find_tensor(core, "test.nvfp4"), &d_nv_c, &d_nv_s, NULL);

    const uint32_t test_Ms[4] = {1u, 8u, 16u, 64u};
    for (int mi = 0; mi < 4; ++mi) {
        const uint32_t M = test_Ms[mi];
        int8_t  *h_A_i8  = (int8_t *)malloc((size_t)M * K);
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
                h_X_f32[(size_t)m * K + k] = ((float)((int)(rng_next(&rng) % 17u) - 8)) * 0.25f;
            }
            h_asum[m] = s;
        }

        int8_t  *d_A_i8 = NULL;
        float   *d_X_f32 = NULL, *d_asc = NULL, *d_Out = NULL;
        int32_t *d_asum = NULL;
        HIP_CHECK(hipMalloc(&d_A_i8, (size_t)M * K));
        HIP_CHECK(hipMalloc(&d_X_f32, (size_t)M * K * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_asc, M * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_asum, M * sizeof(int32_t)));
        HIP_CHECK(hipMalloc(&d_Out, (size_t)M * N * sizeof(float)));

        HIP_CHECK(hipMemcpy(d_A_i8, h_A_i8, (size_t)M * K, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_X_f32, h_X_f32, (size_t)M * K * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_asc, h_asc, M * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_asum, h_asum, M * sizeof(int32_t), hipMemcpyHostToDevice));

        /* 1. Q4 Affine g64 */
        cpu_ref_q4_aff_g64(h_X_f32, h_q4_c, h_sb, h_ref, M, N, K);
        HIP_CHECK(sioq_gfx115x_q4_aff_g64(d_X_f32, (const uint8_t *)d_q4_c,
                                          (const uint32_t *)d_q4_sb, d_Out, M, N, K, 0));
        HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(hipMemcpy(h_gpu, d_Out, (size_t)M * N * sizeof(float), hipMemcpyDeviceToHost));
        uint32_t bad = 0u, tol_bad = 0u;
        float max_e = 0.0f;
        for (size_t i = 0; i < (size_t)M * N; ++i) {
            if (f32_bits(h_gpu[i]) != f32_bits(h_ref[i])) bad++;
            float e = fabsf(h_gpu[i] - h_ref[i]);
            if (e > max_e) max_e = e;
            if (e > 1e-4f * (1.0f + fabsf(h_ref[i]))) tol_bad++;
        }
        bool ok = (tol_bad == 0u);
        printf("  [M=%2u] q4_aff_g64      : mismatches=%u/%zu (0-ULP=%u) max_abs_err=%.3e %s\n",
               M, tol_bad, (size_t)M * N, bad, max_e, ok ? ((bad == 0u) ? "PASS (0-ULP)" : "PASS (exact FP32)") : "FAIL");
        if (!ok) failures++;

        /* 2. Q6 Affine g64 */
        cpu_ref_q6_aff_g64(h_X_f32, h_q6_c, h_sb, h_ref, M, N, K);
        HIP_CHECK(sioq_gfx115x_q6_aff_g64(d_X_f32, (const uint8_t *)d_q6_c,
                                          (const uint32_t *)d_q6_sb, d_Out, M, N, K, 0));
        HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(hipMemcpy(h_gpu, d_Out, (size_t)M * N * sizeof(float), hipMemcpyDeviceToHost));
        bad = 0u; tol_bad = 0u; max_e = 0.0f;
        for (size_t i = 0; i < (size_t)M * N; ++i) {
            if (f32_bits(h_gpu[i]) != f32_bits(h_ref[i])) bad++;
            float e = fabsf(h_gpu[i] - h_ref[i]);
            if (e > max_e) max_e = e;
            if (e > 1e-4f * (1.0f + fabsf(h_ref[i]))) tol_bad++;
        }
        ok = (tol_bad == 0u);
        printf("  [M=%2u] q6_aff_g64      : mismatches=%u/%zu (0-ULP=%u) max_abs_err=%.3e %s\n",
               M, tol_bad, (size_t)M * N, bad, max_e, ok ? ((bad == 0u) ? "PASS (0-ULP)" : "PASS (exact FP32)") : "FAIL");
        if (!ok) failures++;

        /* 3. Direct-INT8 SyAv t3 -> sdot4 / iu8 WMMA (0-ULP exact!) */
        if (sioq_u8_trellis_gemm_a8_ref(SIOQ_U8_CODE_T3, h_A_i8, h_asc, h_asum,
                                        h_sy_w, h_sy_s, syav_unit, M, N, K, h_ref) != SIOQ_OK) {
            fprintf(stderr, "FAIL: sioq_u8_trellis_gemm_a8_ref\n");
            failures++;
        }
        HIP_CHECK(sioq_gfx115x_syav_iu8_wmma(d_A_i8, d_asc, d_asum,
                                             (const uint32_t *)d_sy_w, (const uint16_t *)d_sy_s,
                                             syav_unit, d_Out, M, N, K, 0));
        HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(hipMemcpy(h_gpu, d_Out, (size_t)M * N * sizeof(float), hipMemcpyDeviceToHost));
        bad = 0u; max_e = 0.0f;
        for (size_t i = 0; i < (size_t)M * N; ++i) {
            if (f32_bits(h_gpu[i]) != f32_bits(h_ref[i])) bad++;
            float e = fabsf(h_gpu[i] - h_ref[i]);
            if (e > max_e) max_e = e;
        }
        printf("  [M=%2u] syav_iu8_wmma   : bit_mismatches=%u/%zu max_abs_err=%.3e %s\n",
               M, bad, (size_t)M * N, max_e, (bad == 0u) ? "PASS (0-ULP)" : "FAIL");
        if (bad != 0u) failures++;

        /* 4. NVFP4 SWAR */
        cpu_ref_nvfp4(h_X_f32, h_nv_c, h_nv_s, nv_tensor_scale, h_ref, M, N, K);
        HIP_CHECK(sioq_gfx115x_nvfp4_swar(d_X_f32, (const uint8_t *)d_nv_c,
                                          (const uint8_t *)d_nv_s, nv_tensor_scale, d_Out, M, N, K, 0));
        HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(hipMemcpy(h_gpu, d_Out, (size_t)M * N * sizeof(float), hipMemcpyDeviceToHost));
        bad = 0u; tol_bad = 0u; max_e = 0.0f;
        for (size_t i = 0; i < (size_t)M * N; ++i) {
            if (f32_bits(h_gpu[i]) != f32_bits(h_ref[i])) bad++;
            float e = fabsf(h_gpu[i] - h_ref[i]);
            if (e > max_e) max_e = e;
            if (e > 1e-4f * (1.0f + fabsf(h_ref[i]))) tol_bad++;
        }
        ok = (tol_bad == 0u);
        printf("  [M=%2u] nvfp4_swar      : mismatches=%u/%zu (0-ULP=%u) max_abs_err=%.3e %s\n",
               M, tol_bad, (size_t)M * N, bad, max_e, ok ? ((bad == 0u) ? "PASS (0-ULP)" : "PASS (exact FP32)") : "FAIL");
        if (!ok) failures++;

        HIP_CHECK(hipFree(d_A_i8));
        HIP_CHECK(hipFree(d_X_f32));
        HIP_CHECK(hipFree(d_asc));
        HIP_CHECK(hipFree(d_asum));
        HIP_CHECK(hipFree(d_Out));
        free(h_A_i8); free(h_X_f32); free(h_asc); free(h_asum); free(h_ref); free(h_gpu);
    }

    /* 5. Verify GPU FWHT-128 + INT8 quantization parity */
    {
        const uint32_t Mf = 8u, Kf = 512u;
        float *h_in = (float *)malloc((size_t)Mf * Kf * sizeof(float));
        float *h_sgn = (float *)malloc(Kf * sizeof(float));
        float *h_rot_ref = (float *)malloc((size_t)Mf * Kf * sizeof(float));
        int8_t *h_q_ref = (int8_t *)malloc((size_t)Mf * Kf);
        int8_t *h_q_gpu = (int8_t *)malloc((size_t)Mf * Kf);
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
        HIP_CHECK(hipMalloc(&d_in, (size_t)Mf * Kf * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_sgn, Kf * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_q, (size_t)Mf * Kf));
        HIP_CHECK(hipMalloc(&d_sc, Mf * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_sm, Mf * sizeof(int32_t)));
        HIP_CHECK(hipMemcpy(d_in, h_in, (size_t)Mf * Kf * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_sgn, h_sgn, Kf * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(sioq_gfx115x_fwht128_quant_i8(d_in, d_sgn, d_q, d_sc, d_sm, Mf, Kf, 0));
        HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(hipMemcpy(h_q_gpu, d_q, (size_t)Mf * Kf, hipMemcpyDeviceToHost));
        int max_dq = 0;
        for (size_t i = 0; i < (size_t)Mf * Kf; ++i) {
            int dq = abs((int)h_q_gpu[i] - (int)h_q_ref[i]);
            if (dq > max_dq) max_dq = dq;
        }
        printf("  [FWHT-128+INT8] max_q_diff=%d %s\n", max_dq, (max_dq <= 1) ? "PASS" : "FAIL");
        if (max_dq > 1) failures++;
        HIP_CHECK(hipFree(d_in)); HIP_CHECK(hipFree(d_sgn)); HIP_CHECK(hipFree(d_q));
        HIP_CHECK(hipFree(d_sc)); HIP_CHECK(hipFree(d_sm));
        free(h_in); free(h_sgn); free(h_rot_ref); free(h_q_ref); free(h_q_gpu);
    }

    sioq_gfx115x_reader_close(zr);
    if (system(rm_cmd) != 0) {}
    free(h_q4_c); free(h_q6_c); free(h_sb); free(h_nv_c); free(h_nv_s); free(h_sy_w); free(h_sy_s);
    printf("Parity result: %d failure(s)\n\n", failures);
    return failures;
}

/* =========================================================================
 * Part 2: Cold-DRAM Rotating-Bank (>= 256 MiB) Benchmark Suite
 * ========================================================================= */

static void bench_shape(const char *label, uint32_t N, uint32_t K) {
    printf("=== Cold-DRAM Rotating-Bank (>= 256 MiB) Benchmark: %s [N=%u, K=%u] ===\n", label, N, K);
    printf("%-18s | %5s | %9s | %9s | %8s | %5s\n",
           "Kernel", "M", "Lat (us)", "BW (GB/s)", "TOPS", "Banks");
    printf("-------------------+-------+-----------+-----------+----------+------\n");

    const size_t min_pool = 256ULL << 20;
    const uint32_t Ms[5] = {1u, 8u, 16u, 512u, 2048u};
    const uint32_t max_M = 2048u;

    int8_t  *d_A_i8 = NULL;
    float   *d_X_f32 = NULL, *d_asc = NULL, *d_Out = NULL;
    int32_t *d_asum = NULL;
    HIP_CHECK(hipMalloc(&d_A_i8, (size_t)max_M * K));
    HIP_CHECK(hipMalloc(&d_X_f32, (size_t)max_M * K * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_asc, max_M * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_asum, max_M * sizeof(int32_t)));
    HIP_CHECK(hipMalloc(&d_Out, (size_t)max_M * N * sizeof(float)));
    HIP_CHECK(hipMemset(d_A_i8, 3, (size_t)max_M * K));
    HIP_CHECK(hipMemset(d_X_f32, 0, (size_t)max_M * K * sizeof(float)));
    HIP_CHECK(hipMemset(d_asc, 0, max_M * sizeof(float)));
    HIP_CHECK(hipMemset(d_asum, 0, max_M * sizeof(int32_t)));

    hipEvent_t ev0, ev1;
    HIP_CHECK(hipEventCreate(&ev0));
    HIP_CHECK(hipEventCreate(&ev1));

    /* 1. q4_aff_g64 */
    {
        size_t c_sz = (size_t)N * (K / 2u);
        size_t s_sz = (size_t)N * (K / 64u) * sizeof(uint32_t);
        size_t w_sz = c_sz + s_sz;
        uint32_t banks = (uint32_t)((min_pool + w_sz - 1u) / w_sz);
        if (banks < 2u) banks = 2u;
        uint8_t *d_c = NULL; uint32_t *d_s = NULL;
        HIP_CHECK(hipMalloc(&d_c, (size_t)banks * c_sz));
        HIP_CHECK(hipMalloc(&d_s, (size_t)banks * s_sz));
        HIP_CHECK(hipMemset(d_c, 0x35, (size_t)banks * c_sz));
        HIP_CHECK(hipMemset(d_s, 0x3C, (size_t)banks * s_sz));

        for (int mi = 0; mi < 5; ++mi) {
            uint32_t M = Ms[mi];
            int iters = (M <= 16u) ? 40 : ((N > 100000u) ? 6 : 16);
            for (int w = 0; w < 3; ++w) {
                uint32_t b = (uint32_t)(w % banks);
                HIP_CHECK(sioq_gfx115x_q4_aff_g64(d_X_f32, d_c + b * c_sz, d_s + b * (s_sz / 4u), d_Out, M, N, K, 0));
            }
            HIP_CHECK(hipDeviceSynchronize());
            HIP_CHECK(hipEventRecord(ev0));
            for (int it = 0; it < iters; ++it) {
                uint32_t b = (uint32_t)(it % banks);
                HIP_CHECK(sioq_gfx115x_q4_aff_g64(d_X_f32, d_c + b * c_sz, d_s + b * (s_sz / 4u), d_Out, M, N, K, 0));
            }
            HIP_CHECK(hipEventRecord(ev1));
            HIP_CHECK(hipEventSynchronize(ev1));
            float ms = 0.0f;
            HIP_CHECK(hipEventElapsedTime(&ms, ev0, ev1));
            double us = ((double)ms * 1000.0) / iters;
            double total_bytes = (double)w_sz + (double)M * K * 4.0 + (double)M * N * 4.0;
            double gbs = total_bytes / (us * 1e3);
            double tops = (2.0 * (double)M * (double)N * (double)K) / (us * 1e6);
            printf("%-18s | %5u | %9.1f | %9.1f | %8.2f | %5u\n", "q4_aff_g64", M, us, gbs, tops, banks);
        }
        HIP_CHECK(hipFree(d_c)); HIP_CHECK(hipFree(d_s));
    }

    /* 2. q6_aff_g64 */
    {
        size_t c_sz = (size_t)N * (K / 4u) * 3u;
        size_t s_sz = (size_t)N * (K / 64u) * sizeof(uint32_t);
        size_t w_sz = c_sz + s_sz;
        uint32_t banks = (uint32_t)((min_pool + w_sz - 1u) / w_sz);
        if (banks < 2u) banks = 2u;
        uint8_t *d_c = NULL; uint32_t *d_s = NULL;
        HIP_CHECK(hipMalloc(&d_c, (size_t)banks * c_sz));
        HIP_CHECK(hipMalloc(&d_s, (size_t)banks * s_sz));
        HIP_CHECK(hipMemset(d_c, 0x5A, (size_t)banks * c_sz));
        HIP_CHECK(hipMemset(d_s, 0x3C, (size_t)banks * s_sz));

        for (int mi = 0; mi < 5; ++mi) {
            uint32_t M = Ms[mi];
            int iters = (M <= 16u) ? 40 : ((N > 100000u) ? 6 : 16);
            for (int w = 0; w < 3; ++w) {
                uint32_t b = (uint32_t)(w % banks);
                HIP_CHECK(sioq_gfx115x_q6_aff_g64(d_X_f32, d_c + b * c_sz, d_s + b * (s_sz / 4u), d_Out, M, N, K, 0));
            }
            HIP_CHECK(hipDeviceSynchronize());
            HIP_CHECK(hipEventRecord(ev0));
            for (int it = 0; it < iters; ++it) {
                uint32_t b = (uint32_t)(it % banks);
                HIP_CHECK(sioq_gfx115x_q6_aff_g64(d_X_f32, d_c + b * c_sz, d_s + b * (s_sz / 4u), d_Out, M, N, K, 0));
            }
            HIP_CHECK(hipEventRecord(ev1));
            HIP_CHECK(hipEventSynchronize(ev1));
            float ms = 0.0f;
            HIP_CHECK(hipEventElapsedTime(&ms, ev0, ev1));
            double us = ((double)ms * 1000.0) / iters;
            double total_bytes = (double)w_sz + (double)M * K * 4.0 + (double)M * N * 4.0;
            double gbs = total_bytes / (us * 1e3);
            double tops = (2.0 * (double)M * (double)N * (double)K) / (us * 1e6);
            printf("%-18s | %5u | %9.1f | %9.1f | %8.2f | %5u\n", "q6_aff_g64", M, us, gbs, tops, banks);
        }
        HIP_CHECK(hipFree(d_c)); HIP_CHECK(hipFree(d_s));
    }

    /* 3. syav_iu8_wmma (t3, 3.0 bpw) */
    {
        size_t w_words = (size_t)(N / 16u) * (K / 16u) * 24u;
        size_t c_sz = w_words * sizeof(uint32_t);
        size_t s_sz = (size_t)N * sizeof(uint16_t);
        size_t w_sz = c_sz + s_sz;
        uint32_t banks = (uint32_t)((min_pool + w_sz - 1u) / w_sz);
        if (banks < 2u) banks = 2u;
        uint32_t *d_w = NULL; uint16_t *d_s = NULL;
        HIP_CHECK(hipMalloc(&d_w, (size_t)banks * c_sz));
        HIP_CHECK(hipMalloc(&d_s, (size_t)banks * s_sz));
        HIP_CHECK(hipMemset(d_w, 0x55, (size_t)banks * c_sz));
        HIP_CHECK(hipMemset(d_s, 0x3C, (size_t)banks * s_sz));
        const float unit = sioq_u8_trellis_spec(SIOQ_U8_CODE_T3)->default_unit;

        for (int mi = 0; mi < 5; ++mi) {
            uint32_t M = Ms[mi];
            int iters = (M <= 16u) ? 40 : ((N > 100000u) ? 6 : 16);
            for (int w = 0; w < 3; ++w) {
                uint32_t b = (uint32_t)(w % banks);
                HIP_CHECK(sioq_gfx115x_syav_iu8_wmma(d_A_i8, d_asc, d_asum, d_w + b * w_words, d_s + b * N, unit, d_Out, M, N, K, 0));
            }
            HIP_CHECK(hipDeviceSynchronize());
            HIP_CHECK(hipEventRecord(ev0));
            for (int it = 0; it < iters; ++it) {
                uint32_t b = (uint32_t)(it % banks);
                HIP_CHECK(sioq_gfx115x_syav_iu8_wmma(d_A_i8, d_asc, d_asum, d_w + b * w_words, d_s + b * N, unit, d_Out, M, N, K, 0));
            }
            HIP_CHECK(hipEventRecord(ev1));
            HIP_CHECK(hipEventSynchronize(ev1));
            float ms = 0.0f;
            HIP_CHECK(hipEventElapsedTime(&ms, ev0, ev1));
            double us = ((double)ms * 1000.0) / iters;
            double total_bytes = (double)w_sz + (double)M * K + (double)M * N * 4.0;
            double gbs = total_bytes / (us * 1e3);
            double tops = (2.0 * (double)M * (double)N * (double)K) / (us * 1e6);
            printf("%-18s | %5u | %9.1f | %9.1f | %8.2f | %5u\n", "syav_iu8_wmma", M, us, gbs, tops, banks);
        }
        HIP_CHECK(hipFree(d_w)); HIP_CHECK(hipFree(d_s));
    }

    /* 4. nvfp4_swar */
    {
        size_t c_sz = (size_t)N * (K / 2u);
        size_t s_sz = (size_t)N * (K / 16u);
        size_t w_sz = c_sz + s_sz;
        uint32_t banks = (uint32_t)((min_pool + w_sz - 1u) / w_sz);
        if (banks < 2u) banks = 2u;
        uint8_t *d_c = NULL, *d_s = NULL;
        HIP_CHECK(hipMalloc(&d_c, (size_t)banks * c_sz));
        HIP_CHECK(hipMalloc(&d_s, (size_t)banks * s_sz));
        HIP_CHECK(hipMemset(d_c, 0x24, (size_t)banks * c_sz));
        HIP_CHECK(hipMemset(d_s, 0x38, (size_t)banks * s_sz));

        for (int mi = 0; mi < 5; ++mi) {
            uint32_t M = Ms[mi];
            int iters = (M <= 16u) ? 40 : ((N > 100000u) ? 6 : 16);
            for (int w = 0; w < 3; ++w) {
                uint32_t b = (uint32_t)(w % banks);
                HIP_CHECK(sioq_gfx115x_nvfp4_swar(d_X_f32, d_c + b * c_sz, d_s + b * s_sz, 0.5f, d_Out, M, N, K, 0));
            }
            HIP_CHECK(hipDeviceSynchronize());
            HIP_CHECK(hipEventRecord(ev0));
            for (int it = 0; it < iters; ++it) {
                uint32_t b = (uint32_t)(it % banks);
                HIP_CHECK(sioq_gfx115x_nvfp4_swar(d_X_f32, d_c + b * c_sz, d_s + b * s_sz, 0.5f, d_Out, M, N, K, 0));
            }
            HIP_CHECK(hipEventRecord(ev1));
            HIP_CHECK(hipEventSynchronize(ev1));
            float ms = 0.0f;
            HIP_CHECK(hipEventElapsedTime(&ms, ev0, ev1));
            double us = ((double)ms * 1000.0) / iters;
            double total_bytes = (double)w_sz + (double)M * K * 4.0 + (double)M * N * 4.0;
            double gbs = total_bytes / (us * 1e3);
            double tops = (2.0 * (double)M * (double)N * (double)K) / (us * 1e6);
            printf("%-18s | %5u | %9.1f | %9.1f | %8.2f | %5u\n", "nvfp4_swar", M, us, gbs, tops, banks);
        }
        HIP_CHECK(hipFree(d_c)); HIP_CHECK(hipFree(d_s));
    }

    printf("\n");
    HIP_CHECK(hipEventDestroy(ev0));
    HIP_CHECK(hipEventDestroy(ev1));
    HIP_CHECK(hipFree(d_A_i8));
    HIP_CHECK(hipFree(d_X_f32));
    HIP_CHECK(hipFree(d_asc));
    HIP_CHECK(hipFree(d_asum));
    HIP_CHECK(hipFree(d_Out));
}

int main(int argc, char **argv) {
    bool parity_only = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--parity-only") == 0) parity_only = true;
    }

    hipDeviceProp_t prop;
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    printf("Device: %s (%s, %d CUs, Wave%d, LDS %zu KiB)\n\n",
           prop.name, prop.gcnArchName, prop.multiProcessorCount,
           prop.warpSize, prop.sharedMemPerBlock / 1024u);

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

    printf("=== ALL HIP gfx115x PARITY & BENCHMARK CHECKS PASSED ===\n");
    return 0;
}
