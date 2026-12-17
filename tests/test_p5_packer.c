#include "sioq_format.h"
#include "sioq_math.h"
#include "sioq_trellis.h"

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t g_rng = 0x9E3779B97F4A7C15ULL;

static uint64_t xorshift64(void) {
    uint64_t x = g_rng;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    g_rng = x;
    return x;
}

static double rand_uniform01(void) {
    return ((double)(xorshift64() >> 11) + 0.5) / (double)(1ULL << 53);
}

static double rand_normal(void) {
    double u1 = rand_uniform01();
    double u2 = rand_uniform01();
    return sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * u2);
}

static uint16_t f32_to_bf16(float x) {
    uint32_t u = 0u;
    memcpy(&u, &x, sizeof(u));
    uint32_t lsb = (u >> 16u) & 1u;
    return (uint16_t)((u + 0x7FFFu + lsb) >> 16u);
}

static float e2m1_val(uint8_t c) {
    static const float t[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float v = t[c & 7u];
    return (c & 8u) ? -v : v;
}

static float e4m3_val(uint8_t b) {
    float s = (b & 0x80u) ? -1.0f : 1.0f;
    uint32_t e = (b >> 3u) & 0x0Fu;
    uint32_t m = b & 0x07u;
    if (e == 0u) return s * ((float)m / 512.0f);
    if (e == 15u && m == 7u) return 0.0f;
    return s * ldexpf(1.0f + (float)m * 0.125f, (int)e - 7);
}

static void dequant_nvfp4_ref(const uint8_t *codes, const uint8_t *scales,
                              float t_scale, uint32_t rows, uint32_t cols,
                              float *out_W) {
    const uint32_t nb = cols >> 4u;
    for (uint32_t r = 0u; r < rows; ++r) {
        for (uint32_t b = 0u; b < nb; ++b) {
            const float sc = e4m3_val(scales[(size_t)r * nb + b]) * t_scale;
            const uint8_t *cp = codes + (size_t)r * (cols >> 1u) + (size_t)b * 8u;
            float *op = out_W + (size_t)r * cols + (size_t)b * 16u;
            for (uint32_t i = 0u; i < 8u; ++i) {
                op[2u * i]      = e2m1_val(cp[i] & 0x0Fu) * sc;
                op[2u * i + 1u] = e2m1_val(cp[i] >> 4u)   * sc;
            }
        }
    }
}

static void test_int8_g32_and_angelslim_414(void) {
    const uint32_t rows = 64u, cols = 512u;
    const size_t n = (size_t)rows * cols;
    float *W = (float *)malloc(n * sizeof(float));
    float *W_hat = (float *)malloc(n * sizeof(float));
    int8_t *codes = (int8_t *)malloc(n);
    uint16_t *scales = (uint16_t *)malloc((size_t)rows * (cols / 32u) * sizeof(uint16_t));
    double *imatrix = (double *)malloc((size_t)cols * sizeof(double));
    assert(W && W_hat && codes && scales && imatrix);

    /* 1. AngelSlim #414 scale-bias audit: full-scale ramp & Gaussian weights */
    for (uint32_t r = 0u; r < rows; ++r) {
        for (uint32_t c = 0u; c < cols; ++c) {
            W[(size_t)r * cols + c] = (float)(0.05 * rand_normal());
        }
    }
    for (uint32_t c = 0u; c < cols; ++c) {
        imatrix[c] = (c % 16u == 0u) ? 40.0 : 1.0;
    }

    assert(sioq_int8_g32_encode(W, NULL, rows, cols, 1u, 0u, codes, scales) == SIOQ_OK);
    assert(sioq_int8_g32_decode(codes, scales, rows, cols, W_hat) == SIOQ_OK);

    double sig = 0.0, err = 0.0, dot = 0.0, nrm_hat = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        double d = (double)W[i] - (double)W_hat[i];
        sig += (double)W[i] * (double)W[i];
        err += d * d;
        dot += (double)W[i] * (double)W_hat[i];
        nrm_hat += (double)W_hat[i] * (double)W_hat[i];
    }
    double snr_base = 10.0 * log10(sig / err);
    double gain_ratio = dot / nrm_hat;
    /* Must be ~1.000 (not ~0.875 or ~1.143 as in AngelSlim #414 absmax/7 vs absmax/8 bug) */
    assert(snr_base > 44.0);
    assert(gain_ratio > 0.995 && gain_ratio < 1.005);

    /* 2. With 8-cand scale search + FP64 imatrix-ALS on weighted MSE */
    double w_err_base = 0.0, w_sig = 0.0;
    for (uint32_t r = 0u; r < rows; ++r) {
        for (uint32_t c = 0u; c < cols; ++c) {
            double d = (double)W[(size_t)r * cols + c] - (double)W_hat[(size_t)r * cols + c];
            w_err_base += imatrix[c] * d * d;
            w_sig += imatrix[c] * (double)W[(size_t)r * cols + c] * (double)W[(size_t)r * cols + c];
        }
    }
    assert(sioq_int8_g32_encode(W, imatrix, rows, cols, 8u, 4u, codes, scales) == SIOQ_OK);
    assert(sioq_int8_g32_decode(codes, scales, rows, cols, W_hat) == SIOQ_OK);
    double w_err_als = 0.0;
    for (uint32_t r = 0u; r < rows; ++r) {
        for (uint32_t c = 0u; c < cols; ++c) {
            double d = (double)W[(size_t)r * cols + c] - (double)W_hat[(size_t)r * cols + c];
            w_err_als += imatrix[c] * d * d;
        }
    }
    double w_snr_base = 10.0 * log10(w_sig / w_err_base);
    double w_snr_als  = 10.0 * log10(w_sig / w_err_als);
    assert(w_err_als <= w_err_base);
    printf("[PASS] INT8-g32 & AngelSlim #414 check: SQNR=%.2f dB, gain_ratio=%.5f, wSQNR %.2f -> %.2f dB\n",
           snr_base, gain_ratio, w_snr_base, w_snr_als);

    free(W); free(W_hat); free(codes); free(scales); free(imatrix);
}

static void test_bf16_c12_lossless_roundtrip(void) {
    /* 1. Exhaustive 0-ULP test across ALL 65,536 possible BF16 uint16 bit patterns */
    const size_t n_all = 65536u;
    uint16_t *all_in = (uint16_t *)malloc(n_all * sizeof(uint16_t));
    uint16_t *all_out = (uint16_t *)malloc(n_all * sizeof(uint16_t));
    size_t cap_all = sioq_bf16_c12_max_bytes(n_all);
    uint8_t *blob_all = (uint8_t *)malloc(cap_all);
    assert(all_in && all_out && blob_all);
    for (size_t i = 0u; i < n_all; ++i) all_in[i] = (uint16_t)i;

    size_t used_all = 0u;
    assert(sioq_bf16_c12_encode(all_in, n_all, blob_all, cap_all, &used_all) == SIOQ_OK);
    assert(sioq_bf16_c12_decode(blob_all, used_all, n_all, all_out) == SIOQ_OK);
    for (size_t i = 0u; i < n_all; ++i) {
        assert(all_in[i] == all_out[i]);
    }
    /* Truncation & bad-magic fail-closed check */
    assert(sioq_bf16_c12_decode(blob_all, used_all - 1u, n_all, all_out) != SIOQ_OK);
    blob_all[0] ^= 0xFFu;
    assert(sioq_bf16_c12_decode(blob_all, used_all, n_all, all_out) == SIOQ_ERR_BAD_MAGIC);

    /* 2. Realistic LLM BF16 tensor: verify exact -23.4% compression & 0-ULP bit-exactness */
    const size_t n_llm = 128u * 5120u;
    uint16_t *llm_in = (uint16_t *)malloc(n_llm * sizeof(uint16_t));
    uint16_t *llm_out = (uint16_t *)malloc(n_llm * sizeof(uint16_t));
    size_t cap_llm = sioq_bf16_c12_max_bytes(n_llm);
    uint8_t *blob_llm = (uint8_t *)malloc(cap_llm);
    assert(llm_in && llm_out && blob_llm);

    for (size_t i = 0u; i < n_llm; ++i) {
        if ((i % 100u) == 0u) {
            llm_in[i] = 0x0000u; /* exact zero */
        } else {
            llm_in[i] = f32_to_bf16((float)(0.02 * rand_normal()));
        }
    }
    size_t used_llm = 0u;
    assert(sioq_bf16_c12_encode(llm_in, n_llm, blob_llm, cap_llm, &used_llm) == SIOQ_OK);
    assert(sioq_bf16_c12_decode(blob_llm, used_llm, n_llm, llm_out) == SIOQ_OK);
    assert(memcmp(llm_in, llm_out, n_llm * sizeof(uint16_t)) == 0);

    const double raw_bytes = (double)(n_llm * 2u);
    const double saved_pct = 100.0 * (1.0 - (double)used_llm / raw_bytes);
    const double eff_bpw = ((double)used_llm * 8.0) / (double)n_llm;
    assert(saved_pct >= 23.0 && saved_pct <= 23.6);
    assert(eff_bpw <= 12.30);
    printf("[PASS] Lossless C12 BF16 (gufo #2002): 65,536/65,536 0-ULP exact, LLM=%.3f bpw (-%.2f%% size)\n",
           eff_bpw, saved_pct);

    free(all_in); free(all_out); free(blob_all);
    free(llm_in); free(llm_out); free(blob_llm);
}

static void test_nvfp4_and_cpt_scale_search_imatrix_als(void) {
    const uint32_t rows = 128u, cols = 512u;
    const size_t n = (size_t)rows * cols;
    float *W = (float *)malloc(n * sizeof(float));
    float *W_base = (float *)malloc(n * sizeof(float));
    float *W_als = (float *)malloc(n * sizeof(float));
    double *imatrix = (double *)malloc((size_t)cols * sizeof(double));
    assert(W && W_base && W_als && imatrix);

    /* Realistic LLM weight distribution with heavy tails + heteroscedastic activation imatrix */
    for (uint32_t c = 0u; c < cols; ++c) {
        /* 12.5% salient activation channels (typical LLM outlier channels) */
        double s = ((c % 8u) == 0u) ? 25.0 : (((c % 4u) == 0u) ? 4.0 : 0.4);
        imatrix[c] = s;
    }
    for (uint32_t r = 0u; r < rows; ++r) {
        double row_gain = 0.03 * (0.5 + 1.5 * ((double)(r % 16u) / 15.0));
        for (uint32_t c = 0u; c < cols; ++c) {
            double g = rand_normal();
            /* Add realistic heavy-tail outliers (~3% of weights) + block-variance variation */
            double blk_var = (((c >> 7u) + r) % 2u == 0u) ? 1.0 : 0.25;
            if ((xorshift64() & 31u) == 0u) g *= 3.8;
            W[(size_t)r * cols + c] = (float)(row_gain * blk_var * g);
        }
    }

    /* --- 1. NVFP4: naive 1-cand absmax/6 vs 8-cand 1.0-1.5x + FP64 imatrix-ALS --- */
    uint8_t *nv_c0 = (uint8_t *)malloc(n / 2u);
    uint8_t *nv_s0 = (uint8_t *)malloc(n / 16u);
    uint8_t *nv_c1 = (uint8_t *)malloc(n / 2u);
    uint8_t *nv_s1 = (uint8_t *)malloc(n / 16u);
    float ts0 = 1.0f, ts1 = 1.0f;
    assert(nv_c0 && nv_s0 && nv_c1 && nv_s1);

    assert(sioq_nvfp4_imatrix_als_encode(W, NULL, rows, cols, 1u, 0u, nv_c0, nv_s0, &ts0) == SIOQ_OK);
    assert(sioq_nvfp4_imatrix_als_encode(W, imatrix, rows, cols, 8u, 4u, nv_c1, nv_s1, &ts1) == SIOQ_OK);
    dequant_nvfp4_ref(nv_c0, nv_s0, ts0, rows, cols, W_base);
    dequant_nvfp4_ref(nv_c1, nv_s1, ts1, rows, cols, W_als);

    double sig_w = 0.0, e_nv0 = 0.0, e_nv1 = 0.0;
    for (uint32_t r = 0u; r < rows; ++r) {
        for (uint32_t c = 0u; c < cols; ++c) {
            double hw = imatrix[c];
            double wv = (double)W[(size_t)r * cols + c];
            double d0 = wv - (double)W_base[(size_t)r * cols + c];
            double d1 = wv - (double)W_als[(size_t)r * cols + c];
            sig_w += hw * wv * wv;
            e_nv0 += hw * d0 * d0;
            e_nv1 += hw * d1 * d1;
        }
    }
    double nv_nmse_drop = 100.0 * (1.0 - e_nv1 / e_nv0);
    double nv_sqnr0 = 10.0 * log10(sig_w / e_nv0);
    double nv_sqnr1 = 10.0 * log10(sig_w / e_nv1);
    assert(nv_nmse_drop >= 20.0);
    assert((nv_sqnr1 - nv_sqnr0) >= 1.5);
    printf("[PASS] NVFP4 8-cand + FP64 imatrix-ALS: wNMSE -%.1f%%, wSQNR %.2f -> %.2f dB (+%.2f dB)\n",
           nv_nmse_drop, nv_sqnr0, nv_sqnr1, nv_sqnr1 - nv_sqnr0);
    free(nv_c0); free(nv_s0); free(nv_c1); free(nv_s1);

    /* --- 2. CPT-FP8 Trellis ROW_U4_G128 (rate_q4=6 and rate_q4=8): guardrails + ALS gain --- */
    const size_t sc_bytes = sioq_trellis_g128_scale_bytes(rows, cols, SIOQ_SCALE_TRELLIS_ROW_U4_G128);
    sioq_trellis_cfg_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.state_bits = 12u;
    cfg.codebook = SIOQ_CB_CPT_FP8;
    cfg.open_chain = false;
    cfg.max_closures = 3u;

    /* Guardrail check: reject odd rate_q4 in {7, 9, 11, 13} and unweighted rate_q4=4 */
    uint8_t dummy_buf[64] = {0};
    const sioq_rate_q4_t odd_rates[4] = {SIOQ_RATE_175, SIOQ_RATE_225, SIOQ_RATE_275, SIOQ_RATE_325};
    for (int i = 0; i < 4; ++i) {
        cfg.rate_q4 = odd_rates[i];
        assert(sioq_trellis_encode_matrix_g128_als(
                   W, imatrix, rows, cols, &cfg, SIOQ_SCALE_TRELLIS_ROW_U4_G128,
                   SIOQ_ROT_NONE, 0ULL, 0ULL, 8u, 3u, true, dummy_buf, dummy_buf, NULL)
               == SIOQ_ERR_INVALID_ARG);
    }
    cfg.rate_q4 = SIOQ_RATE_100;
    assert(sioq_trellis_encode_matrix_g128_als(
               W, NULL, rows, cols, &cfg, SIOQ_SCALE_TRELLIS_ROW_U4_G128,
               SIOQ_ROT_NONE, 0ULL, 0ULL, 8u, 3u, true, dummy_buf, dummy_buf, NULL)
           == SIOQ_ERR_INVALID_ARG);

    const sioq_rate_q4_t even_rates[2] = {SIOQ_RATE_150, SIOQ_RATE_200};
    for (int ri = 0; ri < 2; ++ri) {
        cfg.rate_q4 = even_rates[ri];
        const size_t grp_b = sioq_ring128_group_bytes(cfg.rate_q4);
        const size_t code_bytes = (size_t)(rows / 32u) * (size_t)(cols / 128u) * grp_b;
        uint8_t *c_base = (uint8_t *)malloc(code_bytes);
        uint8_t *s_base = (uint8_t *)malloc(sc_bytes);
        uint8_t *c_als  = (uint8_t *)malloc(code_bytes);
        uint8_t *s_als  = (uint8_t *)malloc(sc_bytes);
        assert(c_base && s_base && c_als && s_als);

        sioq_trellis_stats_t st0, st1;
        assert(sioq_trellis_encode_matrix_g128(
                   W, NULL, rows, cols, &cfg, SIOQ_SCALE_TRELLIS_ROW_U4_G128,
                   SIOQ_ROT_NONE, 0ULL, 0ULL, c_base, s_base, &st0) == SIOQ_OK);
        assert(sioq_trellis_encode_matrix_g128_als(
                   W, imatrix, rows, cols, &cfg, SIOQ_SCALE_TRELLIS_ROW_U4_G128,
                   SIOQ_ROT_NONE, 0ULL, 0ULL, 8u, 3u, true, c_als, s_als, &st1) == SIOQ_OK);

        assert(sioq_trellis_decode_matrix_g128(
                   c_base, s_base, rows, cols, &cfg, SIOQ_SCALE_TRELLIS_ROW_U4_G128,
                   SIOQ_ROT_NONE, 0ULL, 0ULL, W_base) == SIOQ_OK);
        assert(sioq_trellis_decode_matrix_g128(
                   c_als, s_als, rows, cols, &cfg, SIOQ_SCALE_TRELLIS_ROW_U4_G128,
                   SIOQ_ROT_NONE, 0ULL, 0ULL, W_als) == SIOQ_OK);

        double e0 = 0.0, e1 = 0.0;
        for (uint32_t r = 0u; r < rows; ++r) {
            for (uint32_t c = 0u; c < cols; ++c) {
                double hw = imatrix[c];
                double wv = (double)W[(size_t)r * cols + c];
                double d0 = wv - (double)W_base[(size_t)r * cols + c];
                double d1 = wv - (double)W_als[(size_t)r * cols + c];
                e0 += hw * d0 * d0;
                e1 += hw * d1 * d1;
            }
        }
        double nmse_drop = 100.0 * (1.0 - e1 / e0);
        double sqnr0 = 10.0 * log10(sig_w / e0);
        double sqnr1 = 10.0 * log10(sig_w / e1);
        double gain_db = sqnr1 - sqnr0;
        printf("[PASS] CPT-FP8 ROW_U4_G128 rate_q4=%u (%.2f bpw) 8-cand + FP64 imatrix-ALS: "
               "wNMSE -%.1f%%, wSQNR %.2f -> %.2f dB (+%.2f dB) [stats=%.2f dB]\n",
               (unsigned)cfg.rate_q4, 0.25 * (double)cfg.rate_q4,
               nmse_drop, sqnr0, sqnr1, gain_db, st1.snr_db);
        assert(nmse_drop >= 40.0);
        assert(gain_db >= 2.5);
        assert(fabs(sqnr1 - st1.snr_db) < 0.05);

        free(c_base); free(s_base); free(c_als); free(s_als);
    }

    free(W); free(W_base); free(W_als); free(imatrix);
}

int main(void) {
    printf("=== SiOQ P5 Offline Packer C Unit & Benchmark Tests ===\n");
    test_int8_g32_and_angelslim_414();
    test_bf16_c12_lossless_roundtrip();
    test_nvfp4_and_cpt_scale_search_imatrix_als();
    printf("=== ALL P5 PACKER C TESTS PASSED ===\n");
    return 0;
}
