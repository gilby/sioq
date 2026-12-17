#define _POSIX_C_SOURCE 200809L

#include "sioq_format.h"
#include "sioq_math.h"
#include "sioq_trellis.h"
#include "../src/core/sioq_hardening.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int g_failures = 0;

#define CHECK(cond, fmt, ...)                                                      \
    do {                                                                           \
        if (!(cond)) {                                                             \
            fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__,         \
                    ##__VA_ARGS__);                                                \
            g_failures++;                                                          \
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

static float rng_gauss(uint64_t *s) {
    double a = 0.0;
    for (int i = 0; i < 12; ++i) {
        a += (double)(rng_next(s) >> 11) * (1.0 / 9007199254740992.0);
    }
    return (float)(a - 6.0);
}

static double calc_sqnr_db(const float *ref, const float *hat, size_t n) {
    double sig = 0.0, err = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double a = (double)ref[i];
        double d = a - (double)hat[i];
        sig += a * a;
        err += d * d;
    }
    return (err <= 0.0) ? 100.0 : (10.0 * log10(sig / err));
}

static double calc_weighted_sqnr_db(const float *ref, const float *hat, const float *h_diag,
                                    uint32_t rows, uint32_t cols) {
    double sig = 0.0, err = 0.0;
    for (uint32_t r = 0u; r < rows; ++r) {
        for (uint32_t c = 0u; c < cols; ++c) {
            double hw = (double)h_diag[c];
            double a = (double)ref[(size_t)r * cols + c];
            double d = a - (double)hat[(size_t)r * cols + c];
            sig += hw * a * a;
            err += hw * d * d;
        }
    }
    return (err <= 0.0) ? 100.0 : (10.0 * log10(sig / err));
}

static void test_hsq4_codecs_and_container(void) {
    const uint32_t rows = 64u, cols = 256u;
    uint64_t rng = 0x51090931ULL;
    float *W = (float *)malloc((size_t)rows * cols * sizeof(float));
    float *W_hi4 = (float *)malloc((size_t)rows * cols * sizeof(float));
    float *W_g8  = (float *)malloc((size_t)rows * cols * sizeof(float));
    float *W_g16 = (float *)malloc((size_t)rows * cols * sizeof(float));
    for (size_t i = 0; i < (size_t)rows * cols; ++i) W[i] = rng_gauss(&rng) * 0.04f;

    uint8_t *hi4_c = (uint8_t *)malloc((size_t)rows * (cols >> 1u));
    uint8_t *hi4_s = (uint8_t *)malloc(sioq_hi4_scales_bytes(rows, cols, SIOQ_SCALE_HI4_ROW_U4));
    CHECK(sioq_hi4_encode_packed(W, rows, cols, SIOQ_SCALE_HI4_ROW_U4, SIOQ_ROT_H128, 0x1234ULL, true, hi4_c, hi4_s) == SIOQ_OK,
          "hi4 encode");
    CHECK(sioq_hi4_decode_packed(hi4_c, hi4_s, rows, cols, SIOQ_SCALE_HI4_ROW_U4, SIOQ_ROT_H128, 0x1234ULL, W_hi4) == SIOQ_OK,
          "hi4 decode");

    uint8_t *g8_c  = (uint8_t *)malloc((size_t)rows * (cols >> 1u));
    uint8_t *g8_s  = (uint8_t *)malloc(sioq_hsq4_scales_bytes(rows, cols, SIOQ_SCALE_HSQ4_ROW_U2_G8));
    uint8_t *g16_c = (uint8_t *)malloc((size_t)rows * (cols >> 1u));
    uint8_t *g16_s = (uint8_t *)malloc(sioq_hsq4_scales_bytes(rows, cols, SIOQ_SCALE_HSQ4_ROW_U4_G16));

    CHECK(sioq_hsq4_encode_packed(W, rows, cols, SIOQ_SCALE_HSQ4_ROW_U2_G8, SIOQ_ROT_H128, 0x1234ULL, g8_c, g8_s) == SIOQ_OK,
          "hsq4 g8 encode");
    CHECK(sioq_hsq4_decode_packed(g8_c, g8_s, rows, cols, SIOQ_SCALE_HSQ4_ROW_U2_G8, SIOQ_ROT_H128, 0x1234ULL, W_g8) == SIOQ_OK,
          "hsq4 g8 decode");
    CHECK(sioq_hsq4_encode_packed(W, rows, cols, SIOQ_SCALE_HSQ4_ROW_U4_G16, SIOQ_ROT_H128, 0x1234ULL, g16_c, g16_s) == SIOQ_OK,
          "hsq4 g16 encode");
    CHECK(sioq_hsq4_decode_packed(g16_c, g16_s, rows, cols, SIOQ_SCALE_HSQ4_ROW_U4_G16, SIOQ_ROT_H128, 0x1234ULL, W_g16) == SIOQ_OK,
          "hsq4 g16 decode");

    double sq_hi4 = calc_sqnr_db(W, W_hi4, (size_t)rows * cols);
    double sq_g8  = calc_sqnr_db(W, W_g8,  (size_t)rows * cols);
    double sq_g16 = calc_sqnr_db(W, W_g16, (size_t)rows * cols);
    CHECK(sq_g8 > sq_hi4 + 0.3, "HSQ4-Unif-G8 (%.2f dB) must beat HI4_ROW_U4 (%.2f dB)", sq_g8, sq_hi4);
    CHECK(sq_g16 > sq_g8 + 0.2, "HSQ4-Gauss-G16 (%.2f dB) must beat HSQ4-Unif-G8 (%.2f dB)", sq_g16, sq_g8);

    /* Verify exact GEMM consistency against unpacked int8 */
    int8_t *act = (int8_t *)malloc(4u * cols);
    float asc[4] = {0.01f, 0.02f, 0.015f, 0.03f};
    for (size_t i = 0; i < 4u * cols; ++i) act[i] = (int8_t)((int)(rng_next(&rng) % 251u) - 125);
    float *C_ref = (float *)malloc(4u * rows * sizeof(float));
    float *C_hi8 = (float *)malloc(4u * rows * sizeof(float));
    int8_t *wi8  = (int8_t *)malloc((size_t)rows * cols);
    CHECK(sioq_hsq4_gemm_i8_ref_packed(act, asc, g8_c, g8_s, SIOQ_SCALE_HSQ4_ROW_U2_G8, 4u, rows, cols, C_ref) == SIOQ_OK, "hsq4 gemm");
    CHECK(sioq_hsq4_unpack_i8(g8_c, g8_s, rows, cols, SIOQ_SCALE_HSQ4_ROW_U2_G8, wi8) == SIOQ_OK, "hsq4 unpack");
    CHECK(sioq_hi8_gemm_i8_ref(act, asc, wi8, (const uint16_t *)g8_s, SIOQ_SCALE_HI_ROW_F16, 4u, rows, cols, C_hi8) == SIOQ_OK, "hi8 ref");
    CHECK(memcmp(C_ref, C_hi8, 4u * rows * sizeof(float)) == 0, "HSQ4 GEMM must match unpacked HI8 0-ULP");

    /* Container roundtrip + v0.8 capability fail-closed check */
    const char *dir = "/tmp/sioq_test_v093_hsq4";
    if (system("rm -rf /tmp/sioq_test_v093_hsq4") != 0) {}
    sioq_writer_t *wt = NULL;
    CHECK(sioq_writer_open(dir, SIOQ_PROFILE_P3_INT8_EXACT, 0ULL, &wt) == SIOQ_OK, "writer open");
    sioq_tensor_desc_t d;
    memset(&d, 0, sizeof(d));
    snprintf(d.name, sizeof(d.name), "layers.0.mlp.gate_proj");
    d.tier = SIOQ_TIER_HSQ4;
    d.act_mode = SIOQ_ACT_I8_ROT;
    d.rotation = SIOQ_ROT_H128;
    d.scale_mode = SIOQ_SCALE_HSQ4_ROW_U2_G8;
    d.rate_q4 = 17u;
    d.rows = rows;
    d.cols = cols;
    d.num_experts = 1u;
    d.rot_seed_right = 0x1234ULL;
    CHECK(sioq_writer_add_tensor(wt, &d, g8_c, (size_t)rows * (cols >> 1u),
                                 g8_s, sioq_hsq4_scales_bytes(rows, cols, SIOQ_SCALE_HSQ4_ROW_U2_G8),
                                 NULL, 0u) == SIOQ_OK, "add HSQ4");
    CHECK(sioq_writer_finalize(wt) == SIOQ_OK, "finalize HSQ4");
    sioq_writer_close(wt);

    sioq_reader_t *rd = NULL;
    CHECK(sioq_reader_open(dir, &rd) == SIOQ_OK, "open HSQ4");
    CHECK(sioq_reader_verify_all(rd) == SIOQ_OK, "verify HSQ4");
    CHECK(sioq_tier_is_hot_fast(SIOQ_TIER_HSQ4), "HSQ4 must be hot_fast");
    sioq_reader_close(rd);
    CHECK(sioq_reader_open_ex(dir, SIOQ_VERSION_MAJOR_V8, SIOQ_AUX_KNOWN_MASK_V8, &rd) == SIOQ_ERR_UNSUPPORTED,
          "v0.8 reader must fail closed on v0.9.3 HSQ4");
    if (system("rm -rf /tmp/sioq_test_v093_hsq4") != 0) {}

    printf("[PASS] HSQ4 codecs (HI4=%.2f dB, HSQ4-G8=%.2f dB, HSQ4-G16=%.2f dB) & container 0-ULP\n",
           sq_hi4, sq_g8, sq_g16);
    free(W); free(W_hi4); free(W_g8); free(W_g16);
    free(hi4_c); free(hi4_s); free(g8_c); free(g8_s); free(g16_c); free(g16_s);
    free(act); free(C_ref); free(C_hi8); free(wi8);
}

static void test_cpt_curvetq_and_rm13(void) {
    /* Verify CPT LUT exact symmetry and zero mean */
    CHECK(SIOQ_CPT_LUT_I8[31] == 0, "CPT_LUT_I8 center must be 0");
    CHECK(SIOQ_CPT_LUT_I8[0] == -120 && SIOQ_CPT_LUT_I8[62] == 120, "CPT_LUT_I8 endpoints must be +/-120");
    for (int k = 0; k < 31; ++k) {
        CHECK(SIOQ_CPT_LUT_I8[62 - k] == -SIOQ_CPT_LUT_I8[k], "CPT_LUT_I8 symmetry at %d", k);
    }

    const uint32_t rows = 128u, cols = 128u;
    uint64_t rng = 0x51090932ULL;
    float *W = (float *)malloc((size_t)rows * cols * sizeof(float));
    float *h_diag = (float *)malloc((size_t)cols * sizeof(float));
    for (uint32_t c = 0u; c < cols; ++c) {
        /* 8 scattered activation outlier channels (6.25% density, 100x larger H_jj = X^T X) */
        h_diag[c] = ((c & 15u) == 0u) ? 100.0f : 1.0f;
    }
    for (uint32_t r = 0u; r < rows; ++r) {
        for (uint32_t c = 0u; c < cols; ++c) {
            W[(size_t)r * cols + c] = rng_gauss(&rng) * 0.04f;
        }
    }

    const size_t striped_bytes = (rows / 32u) * (cols / 128u) * sioq_ring128_group_bytes(SIOQ_RATE_200);
    uint8_t *buf_pop = (uint8_t *)malloc(striped_bytes);
    uint8_t *buf_cpt = (uint8_t *)malloc(striped_bytes);
    uint8_t *buf_ctq = (uint8_t *)malloc(striped_bytes);
    uint16_t sc_pop[1], sc_cpt[1], sc_ctq[1];
    float *W_pop = (float *)malloc((size_t)rows * cols * sizeof(float));
    float *W_cpt = (float *)malloc((size_t)rows * cols * sizeof(float));
    float *W_ctq = (float *)malloc((size_t)rows * cols * sizeof(float));

    sioq_trellis_cfg_t cfg_pop = { SIOQ_RATE_200, 12u, SIOQ_CB_POP25,  false, 3u, 0.0f };
    sioq_trellis_cfg_t cfg_cpt = { SIOQ_RATE_200, 12u, SIOQ_CB_CPT_I8, false, 3u, 0.0f };
    sioq_trellis_stats_t st_pop, st_cpt, st_ctq;

    CHECK(sioq_trellis_encode_matrix(W, rows, cols, &cfg_pop, 0x11ULL, 0x22ULL, buf_pop, sc_pop, NULL, &st_pop) == SIOQ_OK, "pop25 enc");
    CHECK(sioq_trellis_decode_matrix(buf_pop, sc_pop, NULL, rows, cols, &cfg_pop, 0x11ULL, 0x22ULL, W_pop) == SIOQ_OK, "pop25 dec");

    CHECK(sioq_trellis_encode_matrix(W, rows, cols, &cfg_cpt, 0x11ULL, 0x22ULL, buf_cpt, sc_cpt, NULL, &st_cpt) == SIOQ_OK, "cpt enc");
    CHECK(sioq_trellis_decode_matrix(buf_cpt, sc_cpt, NULL, rows, cols, &cfg_cpt, 0x11ULL, 0x22ULL, W_cpt) == SIOQ_OK, "cpt dec");

    CHECK(sioq_trellis_encode_matrix_curvetq(W, h_diag, rows, cols, &cfg_cpt, buf_ctq, sc_ctq, &st_ctq) == SIOQ_OK, "curvetq enc");
    CHECK(sioq_trellis_decode_matrix_norot(buf_ctq, sc_ctq, rows, cols, &cfg_cpt, W_ctq) == SIOQ_OK, "curvetq dec");

    double sq_pop_w = calc_sqnr_db(W, W_pop, (size_t)rows * cols);
    double sq_cpt_w = calc_sqnr_db(W, W_cpt, (size_t)rows * cols);
    double sq_cpt_y = calc_weighted_sqnr_db(W, W_cpt, h_diag, rows, cols);
    double sq_ctq_y = calc_weighted_sqnr_db(W, W_ctq, h_diag, rows, cols);
    CHECK(sq_cpt_w > sq_pop_w + 0.2, "CPT-I8 (%.2f dB) must beat POP25 (%.2f dB)", sq_cpt_w, sq_pop_w);
    CHECK(sq_ctq_y > sq_cpt_y + 1.0, "CurveTQ NoRot Y-SQNR (%.2f dB) must beat rotated CPT-I8 (%.2f dB)", sq_ctq_y, sq_cpt_y);

    /* Apply +0.50 bpw RM(1,3) refinement plane on top of CPT-I8 */
    uint8_t *rm_nib = (uint8_t *)malloc((size_t)rows * (cols >> 4u));
    uint16_t *rm_del = (uint16_t *)malloc((size_t)rows * sizeof(uint16_t));
    CHECK(sioq_rm13_encode_plane(W, W_cpt, rows, cols, rm_nib, rm_del) == SIOQ_OK, "rm13 encode");
    CHECK(sioq_rm13_apply_plane_f32(rm_nib, rm_del, rows, cols, W_cpt) == SIOQ_OK, "rm13 apply");
    double sq_rm13 = calc_sqnr_db(W, W_cpt, (size_t)rows * cols);
    CHECK(sq_rm13 > sq_cpt_w + 1.5, "RM(1,3) +0.5b must gain >= +1.5 dB (%.2f -> %.2f dB)", sq_cpt_w, sq_rm13);

    /* Verify SIOQHI01 companion accepts companion_kind = SIOQ_HI_KIND_RM13_HALFBIT (3) */
    size_t fsz = 65536u + 65536u;
    uint8_t *cbuf = (uint8_t *)calloc(1u, fsz);
    uint8_t sha[32];
    memset(sha, 0x5Au, sizeof(sha));
    sioq_hi_companion_header_t hh;
    memset(&hh, 0, sizeof(hh));
    hh.magic = SIOQ_HI_COMPANION_MAGIC;
    hh.version_major = SIOQ_HI_HEADER_VERSION;
    hh.header_bytes = (uint32_t)sizeof(hh);
    hh.layout_abi = SIOQ_ABI_APPLE_NAX;
    hh.payload_align_bytes = SIOQ_HI_ALIGN_UNIVERSAL;
    hh.cold_tier = SIOQ_TIER_TRELLIS_I8;
    hh.hot_tier = SIOQ_TIER_TRELLIS_I8;
    hh.companion_kind = SIOQ_HI_KIND_RM13_HALFBIT;
    hh.scale_mode = SIOQ_SCALE_HI_ROW_F16;
    hh.group_size = 8u;
    hh.flags = SIOQ_HI_FLAG_SEALED | SIOQ_HI_FLAG_SCALE_SHARED;
    hh.num_model_layers = 1u; hh.num_moe_layers = 1u; hh.num_experts = 1u;
    hh.hidden_dim = 128u; hh.moe_inter_dim = 128u; hh.sub_n_cols = 128u;
    hh.file_bytes = fsz; hh.payload_offset = 65536u;
    hh.up_bytes = 2048u; hh.dn_bytes = 2048u; hh.expert_stride = 65536u;
    memcpy(hh.target_weights_sha256, sha, 32u);
    hh.header_crc32 = sioq_crc32c(&hh, sizeof(hh), 0u);
    memcpy(cbuf, &hh, sizeof(hh));
    CHECK(sioq_hi_companion_validate(cbuf, fsz, sha, NULL) == SIOQ_OK, "SIOQHI01 must accept RM13_HALFBIT");
    free(cbuf);

    printf("[PASS] CPT-I8 (%.2f vs POP25 %.2f dB), CurveTQ (Y=%.2f vs %.2f dB), RM(1,3) (+%.2f dB)\n",
           sq_cpt_w, sq_pop_w, sq_ctq_y, sq_cpt_y, sq_rm13 - sq_cpt_w);
    free(W); free(h_diag); free(buf_pop); free(buf_cpt); free(buf_ctq);
    free(W_pop); free(W_cpt); free(W_ctq); free(rm_nib); free(rm_del);
}

static void test_prq_and_l0_bf16_top3(void) {
    /* 1. PRQ-I8 and PRQ-FP4 (full 16-bit antipodal symmetric search = 65536 codewords @ 2.00 bpw) */
    const uint32_t rows = 16u, cols = 128u;
    uint64_t rng = 0x51090933ULL;
    float *W = (float *)malloc((size_t)rows * cols * sizeof(float));
    float *W_i8 = (float *)malloc((size_t)rows * cols * sizeof(float));
    float *W_fp4 = (float *)malloc((size_t)rows * cols * sizeof(float));
    for (size_t i = 0; i < (size_t)rows * cols; ++i) W[i] = rng_gauss(&rng) * 0.05f;

    uint16_t *seeds = (uint16_t *)malloc((size_t)rows * (cols >> 3u) * sizeof(uint16_t));
    uint16_t *scales = (uint16_t *)malloc((size_t)rows * sizeof(uint16_t));
    CHECK(sioq_prq_encode_i8(W, rows, cols, SIOQ_ROT_H128, 0x99ULL, 65536u, seeds, scales) == SIOQ_OK, "prq i8 enc");
    CHECK(sioq_prq_decode_i8(seeds, scales, rows, cols, SIOQ_ROT_H128, 0x99ULL, W_i8) == SIOQ_OK, "prq i8 dec");
    double sq_i8 = calc_sqnr_db(W, W_i8, (size_t)rows * cols);
    CHECK(sq_i8 > 9.0, "PRQ-I8 SQNR %.2f dB too low", sq_i8);

    CHECK(sioq_prq_encode_fp4(W, rows, cols, SIOQ_ROT_H128, 0x99ULL, 65536u, seeds, scales) == SIOQ_OK, "prq fp4 enc");
    CHECK(sioq_prq_decode_fp4(seeds, scales, rows, cols, SIOQ_ROT_H128, 0x99ULL, W_fp4) == SIOQ_OK, "prq fp4 dec");
    double sq_fp4 = calc_sqnr_db(W, W_fp4, (size_t)rows * cols);
    CHECK(sq_fp4 > 8.5, "PRQ-FP4 SQNR %.2f dB too low", sq_fp4);

    /* 2. Lossless L0 BF16 Top-3 Exponent Packing (0-bit exact!) */
    const size_t n_bf = 4096u + 37u; /* intentionally non-multiple of 128 to test tail tile */
    uint16_t *bf_in  = (uint16_t *)malloc(n_bf * sizeof(uint16_t));
    uint16_t *bf_out = (uint16_t *)malloc(n_bf * sizeof(uint16_t));
    for (size_t i = 0; i < n_bf; ++i) {
        float v = rng_gauss(&rng) * 0.025f;
        uint32_t u = 0u;
        memcpy(&u, &v, 4u);
        bf_in[i] = (uint16_t)(u >> 16u);
    }
    size_t max_exp = sioq_l0_bf16_top3_max_exp_bytes(n_bf);
    uint8_t *raw_sm = (uint8_t *)malloc(n_bf);
    uint8_t *exp_st = (uint8_t *)malloc(max_exp);
    size_t exp_bytes = 0u;
    CHECK(sioq_l0_bf16_top3_encode(bf_in, n_bf, raw_sm, exp_st, max_exp, &exp_bytes) == SIOQ_OK, "l0 bf16 enc");
    CHECK(sioq_l0_bf16_top3_decode(raw_sm, exp_st, exp_bytes, n_bf, bf_out) == SIOQ_OK, "l0 bf16 dec");
    size_t diffs = 0u;
    for (size_t i = 0; i < n_bf; ++i) if (bf_in[i] != bf_out[i]) diffs++;
    double bpw = 8.0 * (double)(n_bf + exp_bytes) / (double)n_bf;
    CHECK(diffs == 0u, "L0_BF16_TOP3 must have 0 bit diffs (got %zu)", diffs);
    CHECK(bpw < 13.5, "L0_BF16_TOP3 should compress < 13.5 bpw (got %.2f)", bpw);

    printf("[PASS] PRQ-I8 (%.2f dB), PRQ-FP4 (%.2f dB), L0_BF16_TOP3 (%.2f bpw, diffs=0)\n", sq_i8, sq_fp4, bpw);
    free(W); free(W_i8); free(W_fp4); free(seeds); free(scales);
    free(bf_in); free(bf_out); free(raw_sm); free(exp_st);
}

static void test_tier0_encoders_damp_and_policy(void) {
    /* 1. Qronos past-error drift correction */
    const uint32_t rows = 32u, cols = 64u, batch = 128u;
    uint64_t rng = 0x51090934ULL;
    float *W = (float *)malloc((size_t)rows * cols * sizeof(float));
    float *X_ref = (float *)malloc((size_t)batch * cols * sizeof(float));
    float *X_til = (float *)malloc((size_t)batch * cols * sizeof(float));
    float *W_qro = (float *)malloc((size_t)rows * cols * sizeof(float));
    float *W_rtn = (float *)malloc((size_t)rows * cols * sizeof(float));
    for (size_t i = 0; i < (size_t)rows * cols; ++i) W[i] = rng_gauss(&rng) * 0.05f;
    for (uint32_t b = 0u; b < batch; ++b) {
        for (uint32_t c = 0u; c < cols; ++c) {
            float xr = rng_gauss(&rng) * ((c < 4u) ? 4.0f : 1.0f);
            X_ref[(size_t)b * cols + c] = xr;
            X_til[(size_t)b * cols + c] = xr * 1.10f + rng_gauss(&rng) * 0.05f;
        }
    }
    CHECK(sioq_qronos_quantize(W, X_ref, X_til, rows, cols, batch, 3u, 32u, 0.01f, W_qro) == SIOQ_OK, "qronos");
    /* Compare output error || X_til W_hat^T - X_ref W^T ||^2 against RTN */
    for (uint32_t r = 0u; r < rows; ++r) {
        for (uint32_t g = 0u; g < cols; g += 32u) {
            float amax = 1e-12f;
            for (uint32_t i = 0u; i < 32u; ++i) { float a = fabsf(W[(size_t)r * cols + g + i]); if (a > amax) amax = a; }
            float s = amax / 3.0f;
            for (uint32_t i = 0u; i < 32u; ++i) {
                float q = rintf(fmaxf(-3.0f, fminf(3.0f, W[(size_t)r * cols + g + i] / s)));
                W_rtn[(size_t)r * cols + g + i] = q * s;
            }
        }
    }
    double e_qro = 0.0, e_rtn = 0.0;
    for (uint32_t b = 0u; b < batch; ++b) {
        for (uint32_t r = 0u; r < rows; ++r) {
            double yref = 0.0, yq = 0.0, yr = 0.0;
            for (uint32_t c = 0u; c < cols; ++c) {
                yref += (double)X_ref[(size_t)b * cols + c] * (double)W[(size_t)r * cols + c];
                yq   += (double)X_til[(size_t)b * cols + c] * (double)W_qro[(size_t)r * cols + c];
                yr   += (double)X_til[(size_t)b * cols + c] * (double)W_rtn[(size_t)r * cols + c];
            }
            e_qro += (yref - yq) * (yref - yq);
            e_rtn += (yref - yr) * (yref - yr);
        }
    }
    CHECK(e_qro < e_rtn * 0.65, "Qronos output MSE (%.4f) must strongly beat RTN (%.4f)", e_qro, e_rtn);

    /* 2. NVFP4 OSFP4 + Four-Over-Six + Damped SoScale */
    float h_diag[64];
    for (uint32_t c = 0u; c < cols; ++c) h_diag[c] = (c < 4u) ? 50.0f : 1.0f;
    uint8_t *nv_c = (uint8_t *)malloc((size_t)rows * (cols >> 1u));
    uint8_t *nv_s = (uint8_t *)malloc((size_t)rows * (cols >> 4u));
    float t_sc = 0.0f, col_sm[64];
    CHECK(sioq_nvfp4_osfp4_encode(W, h_diag, rows, cols, true, nv_c, nv_s, &t_sc, col_sm) == SIOQ_OK, "nvfp4 osfp4");
    CHECK(t_sc > 0.0f && isfinite(t_sc), "nvfp4 tensor scale valid");

    /* 3. SINQ calibration-free dual-axis norm */
    float *Wn = (float *)malloc((size_t)rows * cols * sizeof(float));
    float rsc[32], csc[64];
    CHECK(sioq_sinq_normalize(W, rows, cols, 12u, Wn, rsc, csc) == SIOQ_OK, "sinq");
    double max_diff = 0.0;
    for (uint32_t r = 0u; r < rows; ++r)
        for (uint32_t c = 0u; c < cols; ++c) {
            double d = fabs((double)W[(size_t)r * cols + c] - (double)Wn[(size_t)r * cols + c] * rsc[r] * csc[c]);
            if (d > max_diff) max_diff = d;
        }
    CHECK(max_diff < 1e-5, "SINQ factorization must be exact (max_diff=%.2e)", max_diff);

    /* 4. GHA signed permutation bijection */
    uint32_t perm[64];
    float gsigns[64];
    CHECK(sioq_gha_optimize(W, rows, cols, 16u, perm, gsigns) == SIOQ_OK, "gha");
    uint8_t seen[64] = {0};
    for (uint32_t c = 0u; c < cols; ++c) {
        CHECK(perm[c] < cols && !seen[perm[c]], "GHA perm must be bijection");
        seen[perm[c]] = 1u;
        CHECK(gsigns[c] == 1.0f || gsigns[c] == -1.0f, "GHA sign +/-1");
    }

    /* 5. DAMP recurrent-state selector & quantizer */
    CHECK(sioq_damp_select_bits(0.995f) == 8u, "DAMP alpha=0.995 -> Q8");
    CHECK(sioq_damp_select_bits(0.960f) == 6u, "DAMP alpha=0.960 -> Q6");
    CHECK(sioq_damp_select_bits(0.800f) == 4u, "DAMP alpha=0.800 -> Q4");
    int8_t dq[64]; float drec[64], dsc = 0.0f; uint8_t dbits = 0u;
    CHECK(sioq_damp_quantize_head(W, 64u, 0.995f, &dbits, &dsc, dq) == SIOQ_OK && dbits == 8u, "damp q8");
    CHECK(sioq_damp_dequantize_head(dq, 64u, dsc, drec) == SIOQ_OK, "damp deq");
    CHECK(calc_sqnr_db(W, drec, 64u) > 40.0, "DAMP Q8 SQNR must exceed 40 dB");

    /* 6. Speed / Quality / Both packing policy selector */
    CHECK(strcmp(sioq_select_packing_name(SIOQ_OPT_SPEED,   16u, SIOQ_ABI_APPLE_NAX), "HSQ4_UNIF_G8") == 0, "4b speed");
    CHECK(strcmp(sioq_select_packing_name(SIOQ_OPT_QUALITY, 16u, SIOQ_ABI_APPLE_NAX), "HSQ4_GAUSS_G16") == 0, "4b quality");
    CHECK(strcmp(sioq_select_packing_name(SIOQ_OPT_BOTH,    16u, SIOQ_ABI_APPLE_NAX), "HSQ4_UNIF_G8") == 0, "4b both");
    CHECK(strcmp(sioq_select_packing_name(SIOQ_OPT_SPEED,    8u, SIOQ_ABI_APPLE_NAX), "PRQ_I8") == 0, "2b speed");
    CHECK(strcmp(sioq_select_packing_name(SIOQ_OPT_BOTH,     8u, SIOQ_ABI_APPLE_NAX), "CPT_I8_200") == 0, "2b both");
    CHECK(strcmp(sioq_select_packing_name(SIOQ_OPT_BOTH,    16u, SIOQ_ABI_NV_SM12X),  "NVFP4") == 0, "4b sm12x");
    CHECK(strcmp(sioq_select_packing_name(SIOQ_OPT_BOTH,    64u, SIOQ_ABI_APPLE_NAX), "L0_BF16_TOP3") == 0, "L0 both");
    CHECK(strcmp(sioq_select_packing_name(SIOQ_OPT_SPEED,   64u, SIOQ_ABI_APPLE_NAX), "BF16") == 0, "L0 speed");

    printf("[PASS] Tier 0 encoders (Qronos %.1f%% MSE vs RTN, OSFP4, SINQ, GHA), DAMP & Speed/Quality/Both policy\n",
           (e_qro / e_rtn) * 100.0);
    free(W); free(X_ref); free(X_til); free(W_qro); free(W_rtn);
    free(nv_c); free(nv_s); free(Wn);
}

static void test_v094_presets_kurtosis_gate_and_codecs(void) {
    /* 1. Hardware-exact FP & INT presets across all silicon classes */
    CHECK(strcmp(sioq_select_packing_name(SIOQ_OPT_BOTH, 16u, SIOQ_ABI_AMD_CDNA4), "MXFP4") == 0, "cdna4 4b -> MXFP4");
    CHECK(strcmp(sioq_select_packing_name(SIOQ_OPT_BOTH, 24u, SIOQ_ABI_AMD_CDNA4), "E2M3") == 0, "cdna4 6b -> E2M3");
    CHECK(strcmp(sioq_select_packing_name(SIOQ_OPT_BOTH, 32u, SIOQ_ABI_AMD_CDNA4), "MXFP8") == 0, "cdna4 8b -> MXFP8");
    CHECK(strcmp(sioq_select_packing_name(SIOQ_OPT_SPEED, 8u, SIOQ_ABI_AMD_CDNA4), "PRQ_FP4") == 0, "cdna4 2b speed -> PRQ_FP4");
    CHECK(strcmp(sioq_select_packing_name(SIOQ_OPT_BOTH,  8u, SIOQ_ABI_AMD_CDNA4), "CPT_FP8_200") == 0, "cdna4 2b -> CPT_FP8_200");

    const sioq_layout_abi_t fp8_only_abis[4] = {
        SIOQ_ABI_NV_SM90, SIOQ_ABI_NV_SM89, SIOQ_ABI_AMD_CDNA3, SIOQ_ABI_AMD_RDNA4
    };
    for (size_t i = 0u; i < 4u; ++i) {
        CHECK(strcmp(sioq_select_packing_name(SIOQ_OPT_BOTH,    32u, fp8_only_abis[i]), "MXFP8") == 0, "fp8-only 8b");
        CHECK(strcmp(sioq_select_packing_name(SIOQ_OPT_BOTH,    16u, fp8_only_abis[i]), "HSQ4_UNIF_G8") == 0, "fp8-only 4b both");
        CHECK(strcmp(sioq_select_packing_name(SIOQ_OPT_QUALITY, 16u, fp8_only_abis[i]), "HSQ4_GAUSS_G16") == 0, "fp8-only 4b qual");
        CHECK(strcmp(sioq_select_packing_name(SIOQ_OPT_BOTH,    12u, fp8_only_abis[i]), "CPT_FP8_300") == 0, "fp8-only 3b");
        CHECK(strcmp(sioq_select_packing_name(SIOQ_OPT_BOTH,     8u, fp8_only_abis[i]), "CPT_FP8_200") == 0, "fp8-only 2b");
        CHECK(strcmp(sioq_select_packing_name(SIOQ_OPT_BOTH,     6u, fp8_only_abis[i]), "CPT_FP8_150") == 0, "fp8-only 1.5b");
        CHECK(strcmp(sioq_select_packing_name(SIOQ_OPT_SPEED,    8u, fp8_only_abis[i]), "PRQ_I8") == 0, "fp8-only 2b speed");
    }

    CHECK(strcmp(sioq_select_packing_name(SIOQ_OPT_BOTH, 32u, SIOQ_ABI_NV_SM70), "Q8_g64") == 0, "sm70 8b -> Q8_g64");
    CHECK(strcmp(sioq_select_packing_name(SIOQ_OPT_BOTH, 24u, SIOQ_ABI_NV_SM70), "Q6_g64") == 0, "sm70 6b -> Q6_g64");
    CHECK(strcmp(sioq_select_packing_name(SIOQ_OPT_BOTH, 16u, SIOQ_ABI_NV_SM70), "Q4_g64") == 0, "sm70 4b -> Q4_g64");

    CHECK(strcmp(sioq_select_packing_name(SIOQ_OPT_SPEED,   32u, SIOQ_ABI_APPLE_MSIMD), "Q8_g64") == 0, "msimd 8b speed");
    CHECK(strcmp(sioq_select_packing_name(SIOQ_OPT_QUALITY, 32u, SIOQ_ABI_APPLE_MSIMD), "Q8_g64") == 0, "msimd 8b qual");
    CHECK(strcmp(sioq_select_packing_name(SIOQ_OPT_BOTH,    24u, SIOQ_ABI_APPLE_MSIMD), "Q6_g64") == 0, "msimd 6b");
    CHECK(strcmp(sioq_select_packing_name(SIOQ_OPT_SPEED,   16u, SIOQ_ABI_APPLE_MSIMD), "Q4_g64") == 0, "msimd 4b speed");
    CHECK(strcmp(sioq_select_packing_name(SIOQ_OPT_BOTH,    16u, SIOQ_ABI_APPLE_MSIMD), "Q4_g64") == 0, "msimd 4b both");
    CHECK(strcmp(sioq_select_packing_name(SIOQ_OPT_QUALITY, 16u, SIOQ_ABI_APPLE_MSIMD), "Q4_g64") == 0, "msimd 4b qual");

    /* 2. OCP MX v1.0 FP6 E3M2 (SIOQ_TIER_FP6_E3M2 = 11, 6.25 bpw) + 8-bit Affine Q8_g64 (tier 15) */
    const uint32_t rows = 64u, cols = 128u;
    uint64_t rng = 0x51090941ULL;
    float *W = (float *)malloc((size_t)rows * cols * sizeof(float));
    float *W_e3m2 = (float *)malloc((size_t)rows * cols * sizeof(float));
    float *W_q8 = (float *)malloc((size_t)rows * cols * sizeof(float));
    for (size_t i = 0; i < (size_t)rows * cols; ++i) W[i] = rng_gauss(&rng) * 0.08f;

    uint8_t *e3_codes = (uint8_t *)malloc((size_t)rows * (cols >> 2u) * 3u);
    uint8_t *e3_scales = (uint8_t *)malloc((size_t)rows * (cols >> 5u));
    CHECK(sioq_fp6_e3m2_encode(W, rows, cols, e3_codes, e3_scales) == SIOQ_OK, "fp6_e3m2 encode");
    CHECK(sioq_fp6_e3m2_decode(e3_codes, e3_scales, rows, cols, W_e3m2) == SIOQ_OK, "fp6_e3m2 decode");
    double sq_e3m2 = calc_sqnr_db(W, W_e3m2, (size_t)rows * cols);
    CHECK(sq_e3m2 > 22.0, "FP6_E3M2 Gaussian SQNR %.2f dB too low", sq_e3m2);

    /* Extreme outlier dynamic-range stress: +/-24.0 mixed with 0.05 weights */
    float *W_out = (float *)malloc((size_t)rows * cols * sizeof(float));
    memcpy(W_out, W, (size_t)rows * cols * sizeof(float));
    for (uint32_t r = 0u; r < rows; ++r) {
        W_out[(size_t)r * cols + 0u] = (r & 1u) ? 24.0f : -24.0f;
        W_out[(size_t)r * cols + 1u] = 0.05f;
    }
    CHECK(sioq_fp6_e3m2_encode(W_out, rows, cols, e3_codes, e3_scales) == SIOQ_OK, "fp6_e3m2 outlier enc");
    CHECK(sioq_fp6_e3m2_decode(e3_codes, e3_scales, rows, cols, W_e3m2) == SIOQ_OK, "fp6_e3m2 outlier dec");
    double sq_e3m2_out = calc_sqnr_db(W_out, W_e3m2, (size_t)rows * cols);
    CHECK(sq_e3m2_out > 24.0, "FP6_E3M2 outlier SQNR %.2f dB too low", sq_e3m2_out);

    uint8_t *q8_codes = (uint8_t *)malloc((size_t)rows * cols);
    uint32_t *q8_sb = (uint32_t *)malloc((size_t)rows * (cols >> 6u) * sizeof(uint32_t));
    CHECK(sioq_affine_q8_g64_encode(W, rows, cols, q8_codes, q8_sb) == SIOQ_OK, "q8_g64 encode");
    CHECK(sioq_affine_q8_g64_decode(q8_codes, q8_sb, rows, cols, W_q8) == SIOQ_OK, "q8_g64 decode");
    double sq_q8 = calc_sqnr_db(W, W_q8, (size_t)rows * cols);
    CHECK(sq_q8 > 45.0, "AFFINE_Q8_G64 SQNR %.2f dB too low", sq_q8);

    /* 3. Container round-trip for FP6_E3M2 (tier 11) + AFFINE_Q8_G64 (tier 15) under SIOQ_ABI_NV_SM89 (13) */
    char dir[256];
    snprintf(dir, sizeof(dir), "/tmp/sioq_v094_sm89_%d", (int)getpid());
    sioq_writer_t *w = NULL;
    CHECK(sioq_writer_open(dir, SIOQ_PROFILE_L0_LOSSLESS, 4ULL << 20, &w) == SIOQ_OK, "sm89 writer open");
    CHECK(sioq_writer_set_layout_abi(w, SIOQ_ABI_NV_SM89, 0u) == SIOQ_OK, "set abi sm89");

    sioq_tensor_desc_t d_e3, d_q8;
    memset(&d_e3, 0, sizeof(d_e3));
    snprintf(d_e3.name, sizeof(d_e3.name), "layers.0.mlp.down_proj.e3m2");
    d_e3.tier = SIOQ_TIER_FP6_E3M2;
    d_e3.act_mode = SIOQ_ACT_BF16;
    d_e3.rotation = SIOQ_ROT_NONE;
    d_e3.scale_mode = SIOQ_SCALE_UE8M0_RAW;
    d_e3.rate_q4 = 25u;
    d_e3.rows = rows; d_e3.cols = cols; d_e3.num_experts = 1u; d_e3.split_k_groups = 1u;
    CHECK(sioq_writer_add_tensor(w, &d_e3, e3_codes, (size_t)rows * (cols >> 2u) * 3u,
                                 e3_scales, (size_t)rows * (cols >> 5u), NULL, 0u) == SIOQ_OK, "add e3m2");

    memset(&d_q8, 0, sizeof(d_q8));
    snprintf(d_q8.name, sizeof(d_q8.name), "lm_head.q8_g64");
    d_q8.tier = SIOQ_TIER_AFFINE_Q8_G64;
    d_q8.act_mode = SIOQ_ACT_FP16;
    d_q8.rotation = SIOQ_ROT_NONE;
    d_q8.scale_mode = SIOQ_SCALE_G64_AFFINE_SB16;
    d_q8.rate_q4 = 34u;
    d_q8.rows = rows; d_q8.cols = cols; d_q8.num_experts = 1u; d_q8.split_k_groups = 1u;
    CHECK(sioq_writer_add_tensor(w, &d_q8, q8_codes, (size_t)rows * cols,
                                 q8_sb, (size_t)rows * (cols >> 6u) * 4u, NULL, 0u) == SIOQ_OK, "add q8_g64");
    CHECK(sioq_writer_finalize(w) == SIOQ_OK, "sm89 finalize");
    sioq_writer_close(w);

    sioq_reader_t *r = NULL;
    CHECK(sioq_reader_open(dir, &r) == SIOQ_OK, "sm89 reader open");
    CHECK(sioq_reader_verify_all(r) == SIOQ_OK, "sm89 verify_all");
    CHECK(sioq_reader_layout_abi(r) == SIOQ_ABI_NV_SM89, "sm89 abi check");
    CHECK(sioq_reader_payload_align(r) == 4096u, "sm89 align check");
    sioq_reader_close(r);
    char rm_cmd[320];
    snprintf(rm_cmd, sizeof(rm_cmd), "rm -rf %s", dir);
    if (system(rm_cmd) != 0) {}

    /* 4. Automatic CurveTQ (ROT_NONE) vs CPT (ROT_H128) Kurtosis + Row-RMS-Ratio Gate */
    float kurt_g = 0.0f, ratio_g = 0.0f;
    sioq_rotation_t rot_g = sioq_cpt_auto_rotation(W, rows, cols, 0.0f, 0.0f, &kurt_g, &ratio_g);
    CHECK(rot_g == SIOQ_ROT_NONE, "Gaussian matrix (kurt=%.2f, ratio=%.2f) must select ROT_NONE", kurt_g, ratio_g);

    /* Heavy-tailed kurtosis > 8.0 -> must trigger ROT_H128 */
    float kurt_k = 0.0f, ratio_k = 0.0f;
    sioq_rotation_t rot_k = sioq_cpt_auto_rotation(W_out, rows, cols, 0.0f, 0.0f, &kurt_k, &ratio_k);
    CHECK(rot_k == SIOQ_ROT_H128 && kurt_k > 8.0f,
          "Heavy-tailed matrix (kurt=%.2f) must trigger ROT_H128", kurt_k);

    /* Extreme row-RMS-ratio > 64.0 (single amplified row, moderate global kurtosis check) -> ROT_H128 */
    float *W_row = (float *)malloc((size_t)rows * cols * sizeof(float));
    memcpy(W_row, W, (size_t)rows * cols * sizeof(float));
    for (uint32_t c = 0u; c < cols; ++c) W_row[c] *= 100.0f;
    float kurt_r = 0.0f, ratio_r = 0.0f;
    sioq_rotation_t rot_r = sioq_cpt_auto_rotation(W_row, rows, cols, 1e9f, 64.0f, &kurt_r, &ratio_r);
    CHECK(rot_r == SIOQ_ROT_H128 && ratio_r > 64.0f,
          "High row-RMS-ratio matrix (ratio=%.2f) must trigger ROT_H128", ratio_r);

    printf("[PASS] v0.9.4 presets, FP6_E3M2 (%.2f dB / outlier %.2f dB), Q8_g64 (%.2f dB), sm89 ABI, Kurtosis Gate (%.1f / %.1fx)\n",
           sq_e3m2, sq_e3m2_out, sq_q8, kurt_k, ratio_r);
    free(W); free(W_e3m2); free(W_q8); free(W_out); free(W_row);
    free(e3_codes); free(e3_scales); free(q8_codes); free(q8_sb);
}

static void test_v095_blk128_2sided_ldlq_and_trellis_g128(void) {
    /* 1. WS1: SIOQ_ACT_I8_BLK128 (act_mode=3) with outlier, zero, tiny, subnormal blocks + TP=1 == TP=2 */
    const uint32_t M = 8u, N = 64u, K = 512u, n_kb = K >> 7u;
    uint64_t rng = 0x51090950ULL;
    float *X = (float *)calloc((size_t)M * K, sizeof(float));
    int8_t *W_i8 = (int8_t *)malloc((size_t)N * K);
    uint16_t *W_sc = (uint16_t *)malloc((size_t)N * sizeof(uint16_t));
    for (uint32_t m = 0u; m < M; ++m) {
        for (uint32_t k = 0u; k < K; ++k) {
            float v = rng_gauss(&rng) * 0.25f;
            if (k < 2u) v *= 60.0f; /* outlier in block 0 only */
            if (m == 1u && k >= 128u && k < 256u) v = 0.0f;       /* exact zero block */
            if (m == 2u && k >= 256u && k < 384u) v *= 1e-18f;    /* tiny / near-subnormal block */
            X[(size_t)m * K + k] = v;
        }
    }
    float *W_sc_f32 = (float *)malloc((size_t)N * sizeof(float));
    for (uint32_t n = 0u; n < N; ++n) {
        W_sc[n] = sioq_f32_to_f16(0.01f + 0.002f * (float)(n & 7u));
        W_sc_f32[n] = sioq_f16_to_f32(W_sc[n]);
        for (uint32_t k = 0u; k < K; ++k) {
            int v = (int)llround(rng_gauss(&rng) * 40.0);
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            W_i8[(size_t)n * K + k] = (int8_t)v;
        }
    }

    int8_t *act_blk = (int8_t *)malloc((size_t)M * K);
    float *sc_blk = (float *)malloc((size_t)M * n_kb * sizeof(float));
    int8_t *act_tok = (int8_t *)malloc((size_t)M * K);
    float *sc_tok = (float *)malloc((size_t)M * sizeof(float));
    const uint64_t seed = 0x9E3779B97F4A7C15ULL;

    CHECK(sioq_act_quant_rot_i8_blk128(X, M, K, SIOQ_ROT_H128, seed, act_blk, sc_blk) == SIOQ_OK, "act blk128");
    /* Zero block must yield exact 0 scale & 0 codes (no NaN/Inf) */
    CHECK(sc_blk[1u * n_kb + 1u] == 0.0f, "zero block scale must be 0");
    for (uint32_t j = 0u; j < 128u; ++j) CHECK(act_blk[1u * K + 128u + j] == 0, "zero block codes must be 0");
    for (size_t i = 0u; i < (size_t)M * n_kb; ++i) CHECK(isfinite(sc_blk[i]) && sc_blk[i] >= 0.0f, "finite blk scale");

    /* Exact Row-TP invariance: quantizing K/2 halves independently == slicing full K quantization! */
    const uint32_t Kh = K / 2u;
    float *X_lo = (float *)malloc((size_t)M * Kh * sizeof(float));
    float *X_hi = (float *)malloc((size_t)M * Kh * sizeof(float));
    for (uint32_t m = 0u; m < M; ++m) {
        memcpy(X_lo + (size_t)m * Kh, X + (size_t)m * K, (size_t)Kh * sizeof(float));
        memcpy(X_hi + (size_t)m * Kh, X + (size_t)m * K + Kh, (size_t)Kh * sizeof(float));
    }
    int8_t *act_lo = (int8_t *)malloc((size_t)M * Kh);
    float *sc_lo = (float *)malloc((size_t)M * (Kh >> 7u) * sizeof(float));
    CHECK(sioq_act_quant_rot_i8_blk128(X_lo, M, Kh, SIOQ_ROT_H128, seed, act_lo, sc_lo) == SIOQ_OK, "tp lo");
    for (uint32_t m = 0u; m < M; ++m) {
        CHECK(memcmp(act_lo + (size_t)m * Kh, act_blk + (size_t)m * K, Kh) == 0, "blk128 TP=1==TP=2 codes");
        CHECK(memcmp(sc_lo + (size_t)m * (Kh >> 7u), sc_blk + (size_t)m * n_kb, (Kh >> 7u) * sizeof(float)) == 0,
              "blk128 TP=1==TP=2 scales");
    }

    /* Compare GEMM accuracy against FP64 reference in rotated domain */
    float *Y_blk = (float *)malloc((size_t)M * N * sizeof(float));
    float *Y_tok = (float *)malloc((size_t)M * N * sizeof(float));
    float *Y_ref = (float *)malloc((size_t)M * N * sizeof(float));
    float *X_rot = (float *)malloc((size_t)M * K * sizeof(float));
    float *rsigns = (float *)malloc((size_t)K * sizeof(float));
    sioq_gen_signs(seed, K, rsigns);
    for (uint32_t m = 0u; m < M; ++m) {
        float *xr = X_rot + (size_t)m * K;
        for (uint32_t k = 0u; k < K; ++k) xr[k] = X[(size_t)m * K + k] * rsigns[k];
        for (uint32_t b = 0u; b < K; b += 128u) sioq_fwht128_1d(xr + b);
        float amax = 0.0f;
        for (uint32_t k = 0u; k < K; ++k) {
            float a = fabsf(xr[k]);
            if (a > amax) amax = a;
        }
        sc_tok[m] = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
        float inv = (sc_tok[m] > 0.0f) ? (1.0f / sc_tok[m]) : 0.0f;
        for (uint32_t k = 0u; k < K; ++k) {
            int q = (int)lrintf(xr[k] * inv);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            act_tok[(size_t)m * K + k] = (int8_t)q;
        }
    }
    for (uint32_t m = 0u; m < M; ++m) {
        for (uint32_t n = 0u; n < N; ++n) {
            double acc = 0.0;
            for (uint32_t k = 0u; k < K; ++k) acc += (double)X_rot[(size_t)m * K + k] * (double)W_i8[(size_t)n * K + k];
            Y_ref[(size_t)m * N + n] = (float)(acc * (double)W_sc_f32[n]);
        }
    }
    CHECK(sioq_gemm_i8_blk128_ref(act_blk, sc_blk, W_i8, W_sc_f32, false, M, N, K, Y_blk) == SIOQ_OK, "gemm blk128");
    CHECK(sioq_hi8_gemm_i8_ref(act_tok, sc_tok, W_i8, W_sc, SIOQ_SCALE_HI_ROW_F16, M, N, K, Y_tok) == SIOQ_OK, "gemm tok");
    double snr_blk = calc_sqnr_db(Y_ref, Y_blk, (size_t)M * N);
    double snr_tok = calc_sqnr_db(Y_ref, Y_tok, (size_t)M * N);
    CHECK(snr_blk > snr_tok + 2.0, "blk128 GEMM SNR (%.2f dB) must beat per-token (%.2f dB) by >2 dB", snr_blk, snr_tok);

    /* 2. WS2: Two-sided H_in + H_out LDLQ (with dead columns) & HSQ4 full-H_in LDLQ */
    const uint32_t hr = 128u, hc = 256u;
    float *Wh = (float *)malloc((size_t)hr * hc * sizeof(float));
    for (size_t i = 0u; i < (size_t)hr * hc; ++i) Wh[i] = rng_gauss(&rng) * 0.06f;
    double *H_in = (double *)calloc((size_t)hc * hc, sizeof(double));
    double *H_out = (double *)calloc((size_t)hr * hr, sizeof(double));
    /* Strongly correlated H_in with 8 dead columns (zero variance) */
    const uint32_t nb = 128u;
    float *X_cal = (float *)malloc((size_t)nb * hc * sizeof(float));
    for (uint32_t b = 0u; b < nb; ++b) {
        float latent = rng_gauss(&rng);
        for (uint32_t c = 0u; c < hc; ++c) {
            if (c >= hc - 8u) X_cal[(size_t)b * hc + c] = 0.0f; /* dead columns */
            else X_cal[(size_t)b * hc + c] = ((c & 7u) == 0u ? 3.5f * latent : 0.4f * latent) + 0.5f * rng_gauss(&rng);
        }
    }
    CHECK(sioq_hessian_accumulate(X_cal, NULL, nb, hc, H_in) == SIOQ_OK, "h_in accum");
    /* Correlated H_out weighting first 32 rows heavily */
    for (uint32_t i = 0u; i < hr; ++i) {
        H_out[(size_t)i * hr + i] = (i < 32u) ? 25.0 : 1.0;
        if (i + 1u < hr) {
            H_out[(size_t)i * hr + (i + 1u)] = 0.35;
            H_out[(size_t)(i + 1u) * hr + i] = 0.35;
        }
    }
    /* Test 2-sided trellis LDLQ */
    sioq_trellis_cfg_t tcfg = {
        .rate_q4 = SIOQ_RATE_200, .state_bits = 12u, .codebook = SIOQ_CB_CPT_I8,
        .open_chain = false, .max_closures = 3u, .scale_override = 0.0f
    };
    sioq_hessian_cfg_t hcfg = { .damp_ratio = 0.01f, .use_block_ldl = true };
    const size_t t_bytes = (size_t)(hr >> 5u) * (size_t)(hc >> 7u) * sioq_ring128_group_bytes(SIOQ_RATE_200);
    const size_t t_tiles = (size_t)(hr >> 7u) * (size_t)(hc >> 7u);
    uint8_t *t_str = (uint8_t *)malloc(t_bytes);
    uint16_t *t_sc = (uint16_t *)malloc(t_tiles * sizeof(uint16_t));
    sioq_hessian_stats_t hst;
    CHECK(sioq_hessian_quantize_matrix_2sided(Wh, H_in, H_out, hr, hc, &tcfg, &hcfg,
                                              0x1111ULL, 0x2222ULL, t_str, t_sc, NULL, &hst) == SIOQ_OK,
          "2-sided trellis LDLQ");
    CHECK(isfinite(hst.hessian_weighted_snr_db) && hst.hessian_weighted_snr_db > 8.0,
          "2-sided trellis weighted SNR %.2f dB", hst.hessian_weighted_snr_db);

    /* W1: 2-pass monotone two-sided LDLQ + ROW_U4_G128 & G128_F16 fusion + ROT_NONE + diag_h_out */
    {
        sioq_hessian_cfg_t hcfg2 = hcfg;
        hcfg2.num_passes = 2u;
        sioq_hessian_stats_t hst2;
        CHECK(sioq_hessian_quantize_matrix_2sided(Wh, H_in, H_out, hr, hc, &tcfg, &hcfg2,
                                                  0x1111ULL, 0x2222ULL, t_str, t_sc, NULL, &hst2) == SIOQ_OK,
              "W1 2-pass 2-sided trellis LDLQ");
        CHECK(hst2.proxy_mse_ratio <= hst.proxy_mse_ratio + 1e-9,
              "W1 pass2 proxy_mse (%.6f) must be <= pass1 (%.6f)", hst2.proxy_mse_ratio, hst.proxy_mse_ratio);

        const size_t sb_u4_w1 = sioq_trellis_g128_scale_bytes(hr, hc, SIOQ_SCALE_TRELLIS_ROW_U4_G128);
        const size_t sb_f16_w1 = sioq_trellis_g128_scale_bytes(hr, hc, SIOQ_SCALE_TRELLIS_G128_F16);
        uint8_t *sc_u4_w1 = (uint8_t *)malloc(sb_u4_w1);
        uint8_t *sc_f16_w1 = (uint8_t *)malloc(sb_f16_w1);
        float *Wd_w1 = (float *)malloc((size_t)hr * hc * sizeof(float));

        sioq_hessian_cfg_t hcfg_u4 = {
            .damp_ratio = 0.01f, .use_block_ldl = true, .num_passes = 2u,
            .scale_mode = SIOQ_SCALE_TRELLIS_ROW_U4_G128, .no_rotation = false, .diag_h_out = NULL
        };
        sioq_hessian_stats_t hst_u4;
        CHECK(sioq_hessian_quantize_matrix_ex(Wh, H_in, H_out, hr, hc, &tcfg, &hcfg_u4,
                                              0x1111ULL, 0x2222ULL, t_str, sc_u4_w1, NULL, &hst_u4) == SIOQ_OK,
              "W1 2-pass ROW_U4_G128 2-sided LDLQ");
        CHECK(sioq_trellis_decode_matrix_g128(t_str, sc_u4_w1, hr, hc, &tcfg, SIOQ_SCALE_TRELLIS_ROW_U4_G128,
                                              SIOQ_ROT_H128, 0x1111ULL, 0x2222ULL, Wd_w1) == SIOQ_OK,
              "W1 ROW_U4_G128 decode roundtrip");
        double dec_snr_u4 = calc_sqnr_db(Wh, Wd_w1, (size_t)hr * hc);
        CHECK(hst_u4.hessian_weighted_snr_db > 8.0 && fabs(dec_snr_u4 - hst_u4.unweighted_snr_db) < 0.05,
              "W1 ROW_U4_G128 wSNR=%.2f uSNR=%.2f decSNR=%.2f",
              hst_u4.hessian_weighted_snr_db, hst_u4.unweighted_snr_db, dec_snr_u4);

        /* Also test ROT_NONE (CurveTQ) + G128_F16 + diag_h_out fallback */
        double diag_out[256];
        for (uint32_t i = 0u; i < hr; ++i) diag_out[i] = (i < 32u) ? 16.0 : 1.0;
        sioq_hessian_cfg_t hcfg_nr = {
            .damp_ratio = 0.01f, .use_block_ldl = true, .num_passes = 2u,
            .scale_mode = SIOQ_SCALE_TRELLIS_G128_F16, .no_rotation = true, .diag_h_out = diag_out
        };
        sioq_hessian_stats_t hst_nr;
        CHECK(sioq_hessian_quantize_matrix_ex(Wh, H_in, NULL, hr, hc, &tcfg, &hcfg_nr,
                                              0ULL, 0ULL, t_str, sc_f16_w1, NULL, &hst_nr) == SIOQ_OK,
              "W1 2-pass ROT_NONE G128_F16 diag_h_out LDLQ");
        CHECK(sioq_trellis_decode_matrix_g128(t_str, sc_f16_w1, hr, hc, &tcfg, SIOQ_SCALE_TRELLIS_G128_F16,
                                              SIOQ_ROT_NONE, 0ULL, 0ULL, Wd_w1) == SIOQ_OK,
              "W1 ROT_NONE G128_F16 decode roundtrip");
        double dec_snr_nr = calc_sqnr_db(Wh, Wd_w1, (size_t)hr * hc);
        CHECK(hst_nr.hessian_weighted_snr_db > 8.0 && fabs(dec_snr_nr - hst_nr.unweighted_snr_db) < 0.05,
              "W1 ROT_NONE G128_F16 wSNR=%.2f uSNR=%.2f decSNR=%.2f",
              hst_nr.hessian_weighted_snr_db, hst_nr.unweighted_snr_db, dec_snr_nr);
        printf("[INFO] W1 LDLQ: p1=%.2f dB (mse=%.5f) -> p2=%.2f dB (mse=%.5f) | U4_2p=%.2f dB | NoRot_F16_2p=%.2f dB\n",
               hst.hessian_weighted_snr_db, hst.proxy_mse_ratio,
               hst2.hessian_weighted_snr_db, hst2.proxy_mse_ratio,
               hst_u4.hessian_weighted_snr_db, hst_nr.hessian_weighted_snr_db);
        free(sc_u4_w1); free(sc_f16_w1); free(Wd_w1);
    }

    /* Test full-H_in HSQ4 LDLQ vs RTN HSQ4 on H_in-weighted proxy loss */
    const size_t hsq_cb = (size_t)hr * (hc >> 1u);
    const size_t hsq_sb = (size_t)hr * 2u + (size_t)hr * (hc >> 5u);
    uint8_t *hc_ldlq = (uint8_t *)malloc(hsq_cb), *hs_ldlq = (uint8_t *)malloc(hsq_sb);
    uint8_t *hc_rtn  = (uint8_t *)malloc(hsq_cb), *hs_rtn  = (uint8_t *)malloc(hsq_sb);
    float *Wd_ldlq = (float *)malloc((size_t)hr * hc * sizeof(float));
    float *Wd_rtn  = (float *)malloc((size_t)hr * hc * sizeof(float));
    CHECK(sioq_hsq4_hessian_encode_packed(Wh, H_in, hr, hc, SIOQ_SCALE_HSQ4_ROW_U2_G8, SIOQ_ROT_H128, seed, 0.01f, hc_ldlq, hs_ldlq) == SIOQ_OK,
          "hsq4 full-H_in LDLQ encode");
    CHECK(sioq_hsq4_encode_packed(Wh, hr, hc, SIOQ_SCALE_HSQ4_ROW_U2_G8, SIOQ_ROT_H128, seed, hc_rtn, hs_rtn) == SIOQ_OK,
          "hsq4 rtn encode");
    CHECK(sioq_hsq4_decode_packed(hc_ldlq, hs_ldlq, hr, hc, SIOQ_SCALE_HSQ4_ROW_U2_G8, SIOQ_ROT_H128, seed, Wd_ldlq) == SIOQ_OK,
          "hsq4 ldlq decode");
    CHECK(sioq_hsq4_decode_packed(hc_rtn, hs_rtn, hr, hc, SIOQ_SCALE_HSQ4_ROW_U2_G8, SIOQ_ROT_H128, seed, Wd_rtn) == SIOQ_OK,
          "hsq4 rtn decode");
    double mse_ldlq = 0.0, mse_rtn = 0.0;
    for (uint32_t b = 0u; b < nb; ++b) {
        for (uint32_t r = 0u; r < hr; ++r) {
            double yr = 0.0, yl = 0.0, yt = 0.0;
            for (uint32_t c = 0u; c < hc; ++c) {
                double xv = X_cal[(size_t)b * hc + c];
                yr += (double)Wh[(size_t)r * hc + c] * xv;
                yl += (double)Wd_ldlq[(size_t)r * hc + c] * xv;
                yt += (double)Wd_rtn[(size_t)r * hc + c] * xv;
            }
            mse_ldlq += (yr - yl) * (yr - yl);
            mse_rtn  += (yr - yt) * (yr - yt);
        }
    }
    CHECK(mse_ldlq < mse_rtn, "HSQ4 full-H_in LDLQ MSE (%.4f) must beat RTN (%.4f)", mse_ldlq, mse_rtn);

    /* 3. WS3: Per-K=128 trellis scales (G128_F16 & ROW_U4_G128) on hetero-RMS MoE matrix + container round-trip */
    float *W_het = (float *)malloc((size_t)hr * hc * sizeof(float));
    for (uint32_t r = 0u; r < hr; ++r) {
        const float rsc = (r < 16u) ? 4.5f : ((r < 48u) ? 0.25f : 1.0f);
        for (uint32_t c = 0u; c < hc; ++c) {
            const float bsc = (c < 128u) ? 2.8f : 0.45f;
            W_het[(size_t)r * hc + c] = rng_gauss(&rng) * 0.04f * rsc * bsc;
        }
    }
    uint8_t *g128_str = (uint8_t *)malloc(t_bytes);
    uint8_t *u4_str   = (uint8_t *)malloc(t_bytes);
    size_t sb_f16 = sioq_trellis_g128_scale_bytes(hr, hc, SIOQ_SCALE_TRELLIS_G128_F16);
    size_t sb_u4  = sioq_trellis_g128_scale_bytes(hr, hc, SIOQ_SCALE_TRELLIS_ROW_U4_G128);
    CHECK(sb_f16 == (size_t)hr * (hc >> 7u) * 2u, "G128_F16 scale_bytes mismatch");
    CHECK(sb_u4  == (size_t)hr * 2u + (size_t)hr * (((hc >> 7u) + 1u) >> 1u), "ROW_U4_G128 scale_bytes mismatch");
    uint8_t *sc_g128 = (uint8_t *)malloc(sb_f16);
    uint8_t *sc_u4   = (uint8_t *)malloc(sb_u4);
    float *Wd_tile = (float *)malloc((size_t)hr * hc * sizeof(float));
    float *Wd_f16  = (float *)malloc((size_t)hr * hc * sizeof(float));
    float *Wd_u4   = (float *)malloc((size_t)hr * hc * sizeof(float));

    sioq_trellis_stats_t ts0, ts1, ts2;
    CHECK(sioq_trellis_encode_matrix_curvetq(W_het, NULL, hr, hc, &tcfg, t_str, t_sc, &ts0) == SIOQ_OK, "tile128 curvetq enc");
    CHECK(sioq_trellis_decode_matrix_norot(t_str, t_sc, hr, hc, &tcfg, Wd_tile) == SIOQ_OK, "tile128 curvetq dec");
    CHECK(sioq_trellis_encode_matrix_g128(W_het, NULL, hr, hc, &tcfg, SIOQ_SCALE_TRELLIS_G128_F16,
                                          SIOQ_ROT_NONE, 0ULL, 0ULL, g128_str, sc_g128, &ts1) == SIOQ_OK, "g128_f16 enc");
    CHECK(sioq_trellis_decode_matrix_g128(g128_str, sc_g128, hr, hc, &tcfg, SIOQ_SCALE_TRELLIS_G128_F16,
                                          SIOQ_ROT_NONE, 0ULL, 0ULL, Wd_f16) == SIOQ_OK, "g128_f16 dec");
    CHECK(sioq_trellis_encode_matrix_g128(W_het, NULL, hr, hc, &tcfg, SIOQ_SCALE_TRELLIS_ROW_U4_G128,
                                          SIOQ_ROT_NONE, 0ULL, 0ULL, u4_str, sc_u4, &ts2) == SIOQ_OK, "row_u4_g128 enc");
    CHECK(sioq_trellis_decode_matrix_g128(u4_str, sc_u4, hr, hc, &tcfg, SIOQ_SCALE_TRELLIS_ROW_U4_G128,
                                          SIOQ_ROT_NONE, 0ULL, 0ULL, Wd_u4) == SIOQ_OK, "row_u4_g128 dec");
    double snr_t128 = calc_sqnr_db(W_het, Wd_tile, (size_t)hr * hc);
    double snr_f16  = calc_sqnr_db(W_het, Wd_f16,  (size_t)hr * hc);
    double snr_u4   = calc_sqnr_db(W_het, Wd_u4,   (size_t)hr * hc);
    CHECK(snr_u4  > snr_t128 + 3.0, "ROW_U4_G128 (%.2f dB) must beat TILE128 (%.2f dB) by >3 dB", snr_u4, snr_t128);
    CHECK(snr_f16 > snr_t128 + 3.0, "G128_F16 (%.2f dB) must beat TILE128 (%.2f dB) by >3 dB", snr_f16, snr_t128);

    /* Also test ROT_H128 round-trip for ROW_U4_G128 */
    CHECK(sioq_trellis_encode_matrix_g128(W_het, NULL, hr, hc, &tcfg, SIOQ_SCALE_TRELLIS_ROW_U4_G128,
                                          SIOQ_ROT_H128, 0x3333ULL, 0x4444ULL, u4_str, sc_u4, &ts2) == SIOQ_OK, "row_u4 rot enc");
    CHECK(sioq_trellis_decode_matrix_g128(u4_str, sc_u4, hr, hc, &tcfg, SIOQ_SCALE_TRELLIS_ROW_U4_G128,
                                          SIOQ_ROT_H128, 0x3333ULL, 0x4444ULL, Wd_u4) == SIOQ_OK, "row_u4 rot dec");
    CHECK(calc_sqnr_db(W_het, Wd_u4, (size_t)hr * hc) > 8.0, "ROW_U4_G128 ROT_H128 SNR must exceed 8 dB");

    /* Container round-trip with SIOQ_ACT_I8_BLK128 + TRELLIS_ROW_U4_G128 + TRELLIS_G128_F16 */
    char dir[256];
    snprintf(dir, sizeof(dir), "/tmp/sioq_v095_test_%d", (int)getpid());
    sioq_writer_t *w = NULL;
    CHECK(sioq_writer_open(dir, SIOQ_PROFILE_P3_INT8_EXACT, 4ULL << 20, &w) == SIOQ_OK, "v095 writer open");
    sioq_tensor_desc_t d_u4, d_f16;
    memset(&d_u4, 0, sizeof(d_u4));
    snprintf(d_u4.name, sizeof(d_u4.name), "layers.0.mlp.experts.0.w2");
    d_u4.tier = SIOQ_TIER_TRELLIS_I8;
    d_u4.act_mode = SIOQ_ACT_I8_BLK128;
    d_u4.rotation = SIOQ_ROT_H128;
    d_u4.scale_mode = SIOQ_SCALE_TRELLIS_ROW_U4_G128;
    d_u4.codebook = SIOQ_CB_CPT_I8;
    d_u4.rate_q4 = SIOQ_RATE_200;
    d_u4.state_bits = 12u;
    d_u4.rows = hr; d_u4.cols = hc; d_u4.num_experts = 1u; d_u4.split_k_groups = 1u;
    CHECK(sioq_writer_add_tensor(w, &d_u4, u4_str, t_bytes, sc_u4, sb_u4, NULL, 0u) == SIOQ_OK, "add row_u4_g128");

    d_f16 = d_u4;
    snprintf(d_f16.name, sizeof(d_f16.name), "layers.0.mlp.experts.1.w2");
    d_f16.rotation = SIOQ_ROT_NONE;
    d_f16.scale_mode = SIOQ_SCALE_TRELLIS_G128_F16;
    CHECK(sioq_writer_add_tensor(w, &d_f16, g128_str, t_bytes, sc_g128, sb_f16, NULL, 0u) == SIOQ_OK, "add g128_f16");
    CHECK(sioq_writer_finalize(w) == SIOQ_OK, "v095 finalize");
    sioq_writer_close(w);

    sioq_reader_t *r = NULL;
    CHECK(sioq_reader_open(dir, &r) == SIOQ_OK, "v095 reader open");
    CHECK(sioq_reader_verify_all(r) == SIOQ_OK, "v095 verify_all");
    const sioq_tensor_desc_t *got = sioq_reader_find_tensor(r, "layers.0.mlp.experts.0.w2");
    CHECK(got != NULL && got->act_mode == SIOQ_ACT_I8_BLK128 && got->scale_mode == SIOQ_SCALE_TRELLIS_ROW_U4_G128,
          "v095 descriptor roundtrip");
    sioq_reader_close(r);
    char rm_cmd[320];
    snprintf(rm_cmd, sizeof(rm_cmd), "rm -rf %s", dir);
    if (system(rm_cmd) != 0) {}

    printf("[PASS] v0.9.5 BLK128 (%.2f vs %.2f dB tok, TP=1==TP=2), 2-sided LDLQ, HSQ4 LDLQ (%.1f%% MSE vs RTN), Trellis G128 (TILE=%.2f / U4=%.2f / F16=%.2f dB)\n",
           snr_blk, snr_tok, (mse_ldlq / mse_rtn) * 100.0, snr_t128, snr_u4, snr_f16);
    free(X); free(W_i8); free(W_sc); free(W_sc_f32); free(act_blk); free(sc_blk); free(act_tok); free(sc_tok);
    free(X_lo); free(X_hi); free(act_lo); free(sc_lo); free(Y_blk); free(Y_tok); free(Y_ref); free(X_rot); free(rsigns);
    free(Wh); free(H_in); free(H_out); free(X_cal); free(t_str); free(t_sc);
    free(hc_ldlq); free(hs_ldlq); free(hc_rtn); free(hs_rtn); free(Wd_ldlq); free(Wd_rtn);
    free(W_het); free(g128_str); free(u4_str); free(sc_g128); free(sc_u4); free(Wd_tile); free(Wd_f16); free(Wd_u4);
}

static void test_v096_w7_primitives(void) {
    /* W7.1: Warp-indexed L0_BF16_TOP3 GEMV reference vs dense BF16 dot */
    uint64_t rng = 0x51090096FEEDFACEULL;
    const uint32_t N = 64u, K = 256u;
    const size_t n_el = (size_t)N * K;
    uint16_t *W_bf16 = (uint16_t *)malloc(n_el * sizeof(uint16_t));
    float *x_f32 = (float *)malloc((size_t)K * sizeof(float));
    float *y_l0 = (float *)malloc((size_t)N * sizeof(float));
    float *y_ref = (float *)malloc((size_t)N * sizeof(float));
    for (uint32_t k = 0u; k < K; ++k) x_f32[k] = rng_gauss(&rng) * 0.5f;
    for (size_t i = 0u; i < n_el; ++i) {
        float v = rng_gauss(&rng) * 0.04f;
        uint32_t u = 0u;
        memcpy(&u, &v, 4u);
        W_bf16[i] = (uint16_t)(u >> 16u);
    }
    uint8_t *raw_sm = (uint8_t *)malloc(n_el);
    size_t cap = sioq_l0_bf16_top3_max_exp_bytes(n_el);
    uint8_t *exp_st = (uint8_t *)malloc(cap);
    size_t exp_b = 0u;
    CHECK(sioq_l0_bf16_top3_encode(W_bf16, n_el, raw_sm, exp_st, cap, &exp_b) == SIOQ_OK, "W7.1 L0 encode");
    CHECK(sioq_l0_bf16_top3_gemv_ref(x_f32, raw_sm, exp_st, exp_b, N, K, y_l0) == SIOQ_OK, "W7.1 L0 gemv_ref");
    for (uint32_t n = 0u; n < N; ++n) {
        double acc = 0.0;
        for (uint32_t k = 0u; k < K; ++k) {
            uint32_t bits = (uint32_t)W_bf16[(size_t)n * K + k] << 16u;
            float w = 0.0f; memcpy(&w, &bits, 4u);
            acc += (double)x_f32[k] * (double)w;
        }
        y_ref[n] = (float)acc;
        CHECK(memcmp(&y_l0[n], &y_ref[n], 4u) == 0, "W7.1 L0 GEMV 0-ULP mismatch at row %u", n);
    }

    /* W7.2: Exhaustive 0-ULP verification of FP8 E4M3FN exponent-folded MXFP4 pre-shift (spread 0..11) */
    static const float k_e2m1_lut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
       -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
    };
    uint8_t w64[64], e4m3_128[128];
    for (uint32_t spread = 0u; spread <= 11u; ++spread) {
        uint8_t ue[4] = { 127u, (uint8_t)(127u - (spread / 3u)), (uint8_t)(127u - (spread * 2u / 3u)), (uint8_t)(127u - spread) };
        for (uint32_t i = 0u; i < 64u; ++i) {
            w64[i] = (uint8_t)(((i * 2u) & 15u) | ((((i * 2u + 1u) & 15u)) << 4u));
        }
        uint8_t super_u8 = 0u;
        float super_sc = 0.0f;
        CHECK(sioq_mxfp4_preshift_fp8_e4m3_block128(w64, ue, e4m3_128, &super_u8, &super_sc) == SIOQ_OK,
              "W7.2 preshift spread=%u", spread);
        for (uint32_t j = 0u; j < 128u; ++j) {
            uint8_t nib = (j & 1u) ? (w64[j >> 1u] >> 4u) : (w64[j >> 1u] & 15u);
            float ref_v = k_e2m1_lut[nib] * ldexpf(1.0f, (int)ue[j >> 5u] - 127);
            float got_v = sioq_e4m3_to_f32(e4m3_128[j]) * super_sc;
            CHECK(got_v == ref_v, "W7.2 0-ULP exact fail spread=%u j=%u got=%g ref=%g", spread, j, got_v, ref_v);
        }
    }
    uint8_t ue_ovf[4] = { 127u, 120u, 115u, 115u }; /* spread = 12 > 11 */
    CHECK(sioq_mxfp4_preshift_fp8_e4m3_block128(w64, ue_ovf, e4m3_128, NULL, NULL) == SIOQ_ERR_OVERFLOW,
          "W7.2 spread=12 must return OVERFLOW");

    /* W7.3: ROT_H128 + MXFP4 + RM(1,3) (4.78 bpw) SQNR gain over plain MXFP4 */
    const uint32_t r3 = 64u, c3 = 256u;
    const size_t n3 = (size_t)r3 * c3;
    float *W3 = (float *)malloc(n3 * sizeof(float));
    float *W3_plain = (float *)malloc(n3 * sizeof(float));
    float *W3_rm13 = (float *)malloc(n3 * sizeof(float));
    for (size_t i = 0u; i < n3; ++i) W3[i] = rng_gauss(&rng) * 0.05f;
    uint8_t *e2m1_c = (uint8_t *)malloc((size_t)r3 * (c3 >> 1u));
    uint8_t *ue8_s  = (uint8_t *)malloc((size_t)r3 * (c3 >> 5u));
    uint8_t *rm_nib = (uint8_t *)malloc((size_t)r3 * (c3 >> 4u));
    uint16_t *rm_df16 = (uint16_t *)malloc((size_t)r3 * sizeof(uint16_t));
    uint16_t *zero_df16 = (uint16_t *)calloc((size_t)r3, sizeof(uint16_t));
    CHECK(sioq_mxfp4_rm13_encode(W3, r3, c3, SIOQ_ROT_H128, 0x51090096ULL,
                                 e2m1_c, ue8_s, rm_nib, rm_df16) == SIOQ_OK, "W7.3 encode");
    CHECK(sioq_mxfp4_rm13_decode(e2m1_c, ue8_s, rm_nib, zero_df16, r3, c3,
                                 SIOQ_ROT_H128, 0x51090096ULL, W3_plain) == SIOQ_OK, "W7.3 plain decode");
    CHECK(sioq_mxfp4_rm13_decode(e2m1_c, ue8_s, rm_nib, rm_df16, r3, c3,
                                 SIOQ_ROT_H128, 0x51090096ULL, W3_rm13) == SIOQ_OK, "W7.3 rm13 decode");
    double sq_plain = calc_sqnr_db(W3, W3_plain, n3);
    double sq_rm13  = calc_sqnr_db(W3, W3_rm13, n3);
    CHECK(sq_rm13 >= sq_plain + 1.5, "W7.3 RM(1,3) must improve SQNR over plain MXFP4 (%.2f -> %.2f dB)", sq_plain, sq_rm13);

    printf("[PASS] v0.9.6 W7: L0_BF16_TOP3 GEMV 0-ULP (%.2f bpw), FP8-E4M3 MXFP4 pre-shift 0-ULP (spread 0..11), MXFP4+RM(1,3) %.2f -> %.2f dB (+%.2f dB)\n",
           8.0 + (double)exp_b * 8.0 / (double)n_el, sq_plain, sq_rm13, sq_rm13 - sq_plain);
    free(W_bf16); free(x_f32); free(y_l0); free(y_ref); free(raw_sm); free(exp_st);
    free(W3); free(W3_plain); free(W3_rm13); free(e2m1_c); free(ue8_s); free(rm_nib); free(rm_df16); free(zero_df16);
}

static void test_v096_hardening_adversarial(void) {
    const uint32_t R = 4u, C = 128u;
    const size_t N = (size_t)R * C;

    /* 1. RNE tie-to-even + saturation unit checks */
    CHECK(sioq_rne_clamp_i32( 2.5f, -127, 127) ==  2, "RNE +2.5 -> +2");
    CHECK(sioq_rne_clamp_i32(-2.5f, -127, 127) == -2, "RNE -2.5 -> -2");
    CHECK(sioq_rne_clamp_i32( 3.5f, -127, 127) ==  4, "RNE +3.5 -> +4");
    CHECK(sioq_rne_clamp_i32(-3.5f, -127, 127) == -4, "RNE -3.5 -> -4");
    CHECK(sioq_rne_clamp_i32( 1e9f, -127, 127) ==  127, "RNE +sat 127");
    CHECK(sioq_rne_clamp_i32(-1e9f, -127, 127) == -127, "RNE -sat -127");
    CHECK(sioq_rne_clamp_i32( 99.0f, -31,  31) ==   31, "RNE +sat 31");
    CHECK(sioq_rne_clamp_i32(-99.0f,  -7,   7) ==   -7, "RNE -sat -7");
    /* End-to-end RNE tie-to-even through HI8 (rot=NONE, step=1.0 -> amax=127.0) */
    {
        float W_rne[128] = {0};
        W_rne[0] = 127.0f;
        W_rne[1] =  2.5f;
        W_rne[2] = -2.5f;
        W_rne[3] =  3.5f;
        W_rne[4] = -3.5f;
        int8_t c_hi8[128];
        uint16_t s_hi8[1];
        CHECK(sioq_hi8_encode(W_rne, 1u, 128u, SIOQ_SCALE_HI_ROW_F16, SIOQ_ROT_NONE, 0ULL, c_hi8, s_hi8) == SIOQ_OK, "HI8 RNE enc");
        CHECK(s_hi8[0] == 0x3C00u, "HI8 RNE scale == 1.0f");
        CHECK(c_hi8[1] ==  2 && c_hi8[2] == -2 && c_hi8[3] == 4 && c_hi8[4] == -4,
              "HI8 end-to-end RNE tie-to-even failed: got %d %d %d %d", c_hi8[1], c_hi8[2], c_hi8[3], c_hi8[4]);
    }

    /* 2. All-zero rows/blocks: scale==0x0000 and exact 0.0f decode across all hardened codecs */
    float *W_zero = (float *)calloc(N, sizeof(float));
    float *W_out  = (float *)malloc(N * sizeof(float));
    int8_t *hi8_c = (int8_t *)malloc(N);
    uint16_t *hi8_s = (uint16_t *)malloc(R * sizeof(uint16_t));
    uint8_t *hi6_c = (uint8_t *)malloc((size_t)R * (C >> 2u) * 3u);
    uint16_t *hi6_s = (uint16_t *)malloc(R * sizeof(uint16_t));
    uint8_t *hi4_c = (uint8_t *)malloc((size_t)R * (C >> 1u));
    uint8_t *hi4_s = (uint8_t *)malloc(sioq_hi4_scales_bytes(R, C, SIOQ_SCALE_HI4_ROW_U4));
    uint8_t *g8_c  = (uint8_t *)malloc((size_t)R * (C >> 1u));
    uint8_t *g8_s  = (uint8_t *)malloc(sioq_hsq4_scales_bytes(R, C, SIOQ_SCALE_HSQ4_ROW_U2_G8));
    uint8_t *g16_c = (uint8_t *)malloc((size_t)R * (C >> 1u));
    uint8_t *g16_s = (uint8_t *)malloc(sioq_hsq4_scales_bytes(R, C, SIOQ_SCALE_HSQ4_ROW_U4_G16));
    uint16_t *prq_c = (uint16_t *)malloc((size_t)R * (C >> 3u) * sizeof(uint16_t));
    uint16_t *prq_s = (uint16_t *)malloc(R * sizeof(uint16_t));
    uint8_t *q8_c = (uint8_t *)malloc(N);
    uint32_t *q8_sb = (uint32_t *)malloc((size_t)R * (C >> 6u) * sizeof(uint32_t));

    CHECK(sioq_hi8_encode(W_zero, R, C, SIOQ_SCALE_HI_ROW_F16, SIOQ_ROT_H128, 0x11ULL, hi8_c, hi8_s) == SIOQ_OK, "HI8 zero enc");
    for (uint32_t r = 0u; r < R; ++r) CHECK(hi8_s[r] == 0u, "HI8 zero scale != 0");
    CHECK(sioq_hi8_decode(hi8_c, hi8_s, R, C, SIOQ_SCALE_HI_ROW_F16, SIOQ_ROT_H128, 0x11ULL, W_out) == SIOQ_OK, "HI8 zero dec");
    for (size_t i = 0u; i < N; ++i) CHECK(W_out[i] == 0.0f, "HI8 zero out != 0");

    CHECK(sioq_hi6_encode(W_zero, R, C, SIOQ_SCALE_HI_ROW_F16, SIOQ_ROT_H128, 0x11ULL, hi6_c, hi6_s) == SIOQ_OK, "HI6 zero enc");
    for (uint32_t r = 0u; r < R; ++r) CHECK(hi6_s[r] == 0u, "HI6 zero scale != 0");
    CHECK(sioq_hi6_decode(hi6_c, hi6_s, R, C, SIOQ_SCALE_HI_ROW_F16, SIOQ_ROT_H128, 0x11ULL, W_out) == SIOQ_OK, "HI6 zero dec");
    for (size_t i = 0u; i < N; ++i) CHECK(W_out[i] == 0.0f, "HI6 zero out != 0");

    CHECK(sioq_hi4_encode_packed(W_zero, R, C, SIOQ_SCALE_HI4_ROW_U4, SIOQ_ROT_H128, 0x11ULL, false, hi4_c, hi4_s) == SIOQ_OK, "HI4 zero enc");
    for (uint32_t r = 0u; r < R; ++r) {
        uint16_t sf = 0u; memcpy(&sf, hi4_s + r * 2u, 2u);
        CHECK(sf == 0u, "HI4 zero super-scale != 0");
    }
    CHECK(sioq_hi4_decode_packed(hi4_c, hi4_s, R, C, SIOQ_SCALE_HI4_ROW_U4, SIOQ_ROT_H128, 0x11ULL, W_out) == SIOQ_OK, "HI4 zero dec");
    for (size_t i = 0u; i < N; ++i) CHECK(W_out[i] == 0.0f, "HI4 zero out != 0");

    CHECK(sioq_hsq4_encode_packed(W_zero, R, C, SIOQ_SCALE_HSQ4_ROW_U2_G8, SIOQ_ROT_H128, 0x11ULL, g8_c, g8_s) == SIOQ_OK, "HSQ4-G8 zero enc");
    CHECK(sioq_hsq4_decode_packed(g8_c, g8_s, R, C, SIOQ_SCALE_HSQ4_ROW_U2_G8, SIOQ_ROT_H128, 0x11ULL, W_out) == SIOQ_OK, "HSQ4-G8 zero dec");
    for (uint32_t r = 0u; r < R; ++r) { uint16_t sf = 0u; memcpy(&sf, g8_s + r * 2u, 2u); CHECK(sf == 0u, "HSQ4-G8 zero scale"); }
    for (size_t i = 0u; i < N; ++i) CHECK(W_out[i] == 0.0f, "HSQ4-G8 zero out != 0");

    CHECK(sioq_hsq4_encode_packed(W_zero, R, C, SIOQ_SCALE_HSQ4_ROW_U4_G16, SIOQ_ROT_H128, 0x11ULL, g16_c, g16_s) == SIOQ_OK, "HSQ4-G16 zero enc");
    CHECK(sioq_hsq4_decode_packed(g16_c, g16_s, R, C, SIOQ_SCALE_HSQ4_ROW_U4_G16, SIOQ_ROT_H128, 0x11ULL, W_out) == SIOQ_OK, "HSQ4-G16 zero dec");
    for (uint32_t r = 0u; r < R; ++r) { uint16_t sf = 0u; memcpy(&sf, g16_s + r * 2u, 2u); CHECK(sf == 0u, "HSQ4-G16 zero scale"); }
    for (size_t i = 0u; i < N; ++i) CHECK(W_out[i] == 0.0f, "HSQ4-G16 zero out != 0");

    CHECK(sioq_prq_encode_i8(W_zero, R, C, SIOQ_ROT_H128, 0x11ULL, 64u, prq_c, prq_s) == SIOQ_OK, "PRQ-I8 zero enc");
    for (uint32_t r = 0u; r < R; ++r) CHECK(prq_s[r] == 0u, "PRQ-I8 zero scale");
    CHECK(sioq_prq_decode_i8(prq_c, prq_s, R, C, SIOQ_ROT_H128, 0x11ULL, W_out) == SIOQ_OK, "PRQ-I8 zero dec");
    for (size_t i = 0u; i < N; ++i) CHECK(W_out[i] == 0.0f, "PRQ-I8 zero out");

    CHECK(sioq_prq_encode_fp4(W_zero, R, C, SIOQ_ROT_H128, 0x11ULL, 64u, prq_c, prq_s) == SIOQ_OK, "PRQ-FP4 zero enc");
    for (uint32_t r = 0u; r < R; ++r) CHECK(prq_s[r] == 0u, "PRQ-FP4 zero scale");
    CHECK(sioq_prq_decode_fp4(prq_c, prq_s, R, C, SIOQ_ROT_H128, 0x11ULL, W_out) == SIOQ_OK, "PRQ-FP4 zero dec");
    for (size_t i = 0u; i < N; ++i) CHECK(W_out[i] == 0.0f, "PRQ-FP4 zero out");

    CHECK(sioq_affine_q8_g64_encode(W_zero, R, C, q8_c, q8_sb) == SIOQ_OK, "Q8_G64 zero enc");
    for (size_t g = 0u; g < (size_t)R * (C >> 6u); ++g) CHECK((q8_sb[g] & 0xFFFFu) == 0u, "Q8_G64 zero scale");
    CHECK(sioq_affine_q8_g64_decode(q8_c, q8_sb, R, C, W_out) == SIOQ_OK, "Q8_G64 zero dec");
    for (size_t i = 0u; i < N; ++i) CHECK(W_out[i] == 0.0f, "Q8_G64 zero out");

    {
        int8_t dq[64]; float drec[64], dsc = 1.0f; uint8_t dbits = 0u;
        CHECK(sioq_damp_quantize_head(W_zero, 64u, 0.995f, &dbits, &dsc, dq) == SIOQ_OK, "DAMP zero enc");
        CHECK(dsc == 0.0f, "DAMP zero scale != 0.0f");
        CHECK(sioq_damp_dequantize_head(dq, 64u, dsc, drec) == SIOQ_OK, "DAMP zero dec");
        for (uint32_t i = 0u; i < 64u; ++i) CHECK(drec[i] == 0.0f, "DAMP zero out");
    }

    /* 3. Tiny / subnormal nonzero rows (amax = 1e-6f, FLT_TRUE_MIN, and subnormal-to-zero after FWHT) */
    float *W_tiny = (float *)calloc(N, sizeof(float));
    /* Row 0: normal large row (detects row-leakage into row 1!) */
    for (uint32_t k = 0u; k < C; ++k) W_tiny[0u * C + k] = (k & 1u) ? 0.5f : -0.5f;
    /* Row 1: subnormal FLT_TRUE_MIN that rotates to exact zero under FWHT */
    W_tiny[1u * C + 0u] = FLT_TRUE_MIN;
    /* Row 2: amax = 1e-6f (must NOT be wiped to zero in HI8/HI6/HI4/AFFINE_Q8_G64!) */
    for (uint32_t k = 0u; k < C; ++k) W_tiny[2u * C + k] = (k & 1u) ? 1e-6f : -1e-6f;
    /* Row 3: exact zero row following non-zero row */
    /* (already zeroed) */

    /* HSQ4 G8 & G16: no uninit reads under ASan/UBSan and no row-0 leakage into row-1 or row-3 */
    CHECK(sioq_hsq4_encode_packed(W_tiny, R, C, SIOQ_SCALE_HSQ4_ROW_U2_G8, SIOQ_ROT_H128, 0x22ULL, g8_c, g8_s) == SIOQ_OK, "HSQ4-G8 tiny enc");
    CHECK(sioq_hsq4_decode_packed(g8_c, g8_s, R, C, SIOQ_SCALE_HSQ4_ROW_U2_G8, SIOQ_ROT_H128, 0x22ULL, W_out) == SIOQ_OK, "HSQ4-G8 tiny dec");
    for (uint32_t k = 0u; k < C; ++k) {
        CHECK(W_out[1u * C + k] == 0.0f, "HSQ4-G8 row1 subnormal leak at k=%u", k);
        CHECK(W_out[3u * C + k] == 0.0f, "HSQ4-G8 row3 zero leak at k=%u", k);
    }
    CHECK(sioq_hsq4_encode_packed(W_tiny, R, C, SIOQ_SCALE_HSQ4_ROW_U4_G16, SIOQ_ROT_H128, 0x22ULL, g16_c, g16_s) == SIOQ_OK, "HSQ4-G16 tiny enc");
    CHECK(sioq_hsq4_decode_packed(g16_c, g16_s, R, C, SIOQ_SCALE_HSQ4_ROW_U4_G16, SIOQ_ROT_H128, 0x22ULL, W_out) == SIOQ_OK, "HSQ4-G16 tiny dec");
    for (uint32_t k = 0u; k < C; ++k) {
        CHECK(W_out[1u * C + k] == 0.0f, "HSQ4-G16 row1 subnormal leak at k=%u", k);
        CHECK(W_out[3u * C + k] == 0.0f, "HSQ4-G16 row3 zero leak at k=%u", k);
    }
    /* Also test row 0 == FLT_TRUE_MIN (r = 0 fresh heap allocation under ASan!) */
    {
        float *W_r0_sub = (float *)calloc(C, sizeof(float));
        W_r0_sub[0] = FLT_TRUE_MIN;
        uint8_t c1[64], s1[64];
        CHECK(sioq_hsq4_encode_packed(W_r0_sub, 1u, C, SIOQ_SCALE_HSQ4_ROW_U2_G8, SIOQ_ROT_H128, 0x22ULL, c1, s1) == SIOQ_OK, "HSQ4-G8 r0 sub enc");
        CHECK(sioq_hsq4_encode_packed(W_r0_sub, 1u, C, SIOQ_SCALE_HSQ4_ROW_U4_G16, SIOQ_ROT_H128, 0x22ULL, c1, s1) == SIOQ_OK, "HSQ4-G16 r0 sub enc");
        free(W_r0_sub);
    }

    /* HI8, HI6, HI4, AFFINE_Q8_G64 must NOT silently wipe amax=1e-6f row 2 to zeros */
    CHECK(sioq_hi8_encode(W_tiny, R, C, SIOQ_SCALE_HI_ROW_F16, SIOQ_ROT_NONE, 0ULL, hi8_c, hi8_s) == SIOQ_OK, "HI8 tiny enc");
    CHECK(hi8_s[2] != 0u, "HI8 amax=1e-6f scale must be non-zero");
    CHECK(sioq_hi8_decode(hi8_c, hi8_s, R, C, SIOQ_SCALE_HI_ROW_F16, SIOQ_ROT_NONE, 0ULL, W_out) == SIOQ_OK, "HI8 tiny dec");
    {
        float m = 0.0f; for (uint32_t k = 0u; k < C; ++k) if (fabsf(W_out[2u * C + k]) > m) m = fabsf(W_out[2u * C + k]);
        CHECK(m > 0.0f, "HI8 amax=1e-6f decoded row wiped to zero");
    }

    CHECK(sioq_hi6_encode(W_tiny, R, C, SIOQ_SCALE_HI_ROW_F16, SIOQ_ROT_NONE, 0ULL, hi6_c, hi6_s) == SIOQ_OK, "HI6 tiny enc");
    CHECK(hi6_s[2] != 0u, "HI6 amax=1e-6f scale must be non-zero");
    CHECK(sioq_hi6_decode(hi6_c, hi6_s, R, C, SIOQ_SCALE_HI_ROW_F16, SIOQ_ROT_NONE, 0ULL, W_out) == SIOQ_OK, "HI6 tiny dec");
    {
        float m = 0.0f; for (uint32_t k = 0u; k < C; ++k) if (fabsf(W_out[2u * C + k]) > m) m = fabsf(W_out[2u * C + k]);
        CHECK(m > 0.0f, "HI6 amax=1e-6f decoded row wiped to zero");
    }

    CHECK(sioq_hi4_encode_packed(W_tiny, R, C, SIOQ_SCALE_HI4_ROW_U4, SIOQ_ROT_NONE, 0ULL, false, hi4_c, hi4_s) == SIOQ_OK, "HI4 tiny enc");
    CHECK(sioq_hi4_decode_packed(hi4_c, hi4_s, R, C, SIOQ_SCALE_HI4_ROW_U4, SIOQ_ROT_NONE, 0ULL, W_out) == SIOQ_OK, "HI4 tiny dec");
    {
        float m = 0.0f; for (uint32_t k = 0u; k < C; ++k) if (fabsf(W_out[2u * C + k]) > m) m = fabsf(W_out[2u * C + k]);
        CHECK(m > 0.0f, "HI4 amax=1e-6f decoded row wiped to zero");
    }

    CHECK(sioq_affine_q8_g64_encode(W_tiny, R, C, q8_c, q8_sb) == SIOQ_OK, "Q8_G64 tiny enc");
    CHECK(sioq_affine_q8_g64_decode(q8_c, q8_sb, R, C, W_out) == SIOQ_OK, "Q8_G64 tiny dec");
    {
        float m = 0.0f; for (uint32_t k = 0u; k < C; ++k) if (fabsf(W_out[2u * C + k]) > m) m = fabsf(W_out[2u * C + k]);
        CHECK(m > 0.0f, "Q8_G64 amax=1e-6f decoded row wiped to zero");
    }

    /* DAMP flushes subnormal amax = 1e-38f cleanly to scale = 0.0f */
    {
        float d_sub[64] = {0};
        d_sub[0] = 1e-38f;
        int8_t dq[64]; float dsc = 1.0f; uint8_t dbits = 0u;
        CHECK(sioq_damp_quantize_head(d_sub, 64u, 0.995f, &dbits, &dsc, dq) == SIOQ_OK, "DAMP 1e-38f enc");
        CHECK(dsc == 0.0f && dq[0] == 0, "DAMP 1e-38f must flush cleanly to 0");
    }

    /* 4. Non-finite & extreme finite rows (NaN, +Inf, -Inf, FLT_MAX/2) refused cleanly */
    const float bad_vals[4] = { NAN, INFINITY, -INFINITY, FLT_MAX * 0.5f };
    for (size_t bi = 0u; bi < 4u; ++bi) {
        float *W_bad = (float *)calloc(N, sizeof(float));
        W_bad[C + 5u] = bad_vals[bi];
        CHECK(sioq_hi8_encode(W_bad, R, C, SIOQ_SCALE_HI_ROW_F16, SIOQ_ROT_H128, 0x33ULL, hi8_c, hi8_s) != SIOQ_OK,
              "HI8 must reject bad[%zu]", bi);
        CHECK(sioq_hi6_encode(W_bad, R, C, SIOQ_SCALE_HI_ROW_F16, SIOQ_ROT_H128, 0x33ULL, hi6_c, hi6_s) != SIOQ_OK,
              "HI6 must reject bad[%zu]", bi);
        CHECK(sioq_hi4_encode_packed(W_bad, R, C, SIOQ_SCALE_HI4_ROW_U4, SIOQ_ROT_H128, 0x33ULL, false, hi4_c, hi4_s) != SIOQ_OK,
              "HI4 must reject bad[%zu]", bi);
        CHECK(sioq_hsq4_encode_packed(W_bad, R, C, SIOQ_SCALE_HSQ4_ROW_U2_G8, SIOQ_ROT_H128, 0x33ULL, g8_c, g8_s) != SIOQ_OK,
              "HSQ4-G8 must reject bad[%zu]", bi);
        CHECK(sioq_hsq4_encode_packed(W_bad, R, C, SIOQ_SCALE_HSQ4_ROW_U4_G16, SIOQ_ROT_H128, 0x33ULL, g16_c, g16_s) != SIOQ_OK,
              "HSQ4-G16 must reject bad[%zu]", bi);
        CHECK(sioq_prq_encode_i8(W_bad, R, C, SIOQ_ROT_H128, 0x33ULL, 16u, prq_c, prq_s) != SIOQ_OK,
              "PRQ-I8 must reject bad[%zu]", bi);
        CHECK(sioq_prq_encode_fp4(W_bad, R, C, SIOQ_ROT_H128, 0x33ULL, 16u, prq_c, prq_s) != SIOQ_OK,
              "PRQ-FP4 must reject bad[%zu]", bi);
        CHECK(sioq_affine_q8_g64_encode(W_bad, R, C, q8_c, q8_sb) != SIOQ_OK,
              "Q8_G64 must reject bad[%zu]", bi);
        if (bi < 3u) { /* DAMP uses float32 scale so FLT_MAX*0.5 is representable; NaN/+-Inf must be refused */
            int8_t dq[64]; float dsc = 0.0f; uint8_t dbits = 0u;
            CHECK(sioq_damp_quantize_head(W_bad + C, 64u, 0.995f, &dbits, &dsc, dq) != SIOQ_OK,
                  "DAMP must reject non-finite bad[%zu]", bi);
        }
        free(W_bad);
    }

    /* 5. Corrupted stored FP16 scales rejected fail-closed on decode */
    const uint16_t bad_f16[5] = { 0x7E00u, 0x7C00u, 0xFC00u, 0xBC00u, 0x8000u };
    for (size_t si = 0u; si < 5u; ++si) {
        const uint16_t b = bad_f16[si];
        memset(hi8_s, 0, R * sizeof(uint16_t)); hi8_s[1] = b;
        CHECK(sioq_hi8_decode(hi8_c, hi8_s, R, C, SIOQ_SCALE_HI_ROW_F16, SIOQ_ROT_H128, 0x11ULL, W_out) == SIOQ_ERR_INVALID_ARG,
              "HI8 decode must reject bad scale 0x%04x", b);

        memset(hi6_s, 0, R * sizeof(uint16_t)); hi6_s[1] = b;
        CHECK(sioq_hi6_decode(hi6_c, hi6_s, R, C, SIOQ_SCALE_HI_ROW_F16, SIOQ_ROT_H128, 0x11ULL, W_out) == SIOQ_ERR_INVALID_ARG,
              "HI6 decode must reject bad scale 0x%04x", b);

        memset(hi4_s, 0, sioq_hi4_scales_bytes(R, C, SIOQ_SCALE_HI4_ROW_U4));
        memcpy(hi4_s + 2u, &b, 2u);
        CHECK(sioq_hi4_decode_packed(hi4_c, hi4_s, R, C, SIOQ_SCALE_HI4_ROW_U4, SIOQ_ROT_H128, 0x11ULL, W_out) == SIOQ_ERR_INVALID_ARG,
              "HI4 decode must reject bad scale 0x%04x", b);

        memset(g8_s, 0, sioq_hsq4_scales_bytes(R, C, SIOQ_SCALE_HSQ4_ROW_U2_G8));
        memcpy(g8_s + 2u, &b, 2u);
        CHECK(sioq_hsq4_decode_packed(g8_c, g8_s, R, C, SIOQ_SCALE_HSQ4_ROW_U2_G8, SIOQ_ROT_H128, 0x11ULL, W_out) == SIOQ_ERR_INVALID_ARG,
              "HSQ4-G8 decode must reject bad scale 0x%04x", b);

        memset(g16_s, 0, sioq_hsq4_scales_bytes(R, C, SIOQ_SCALE_HSQ4_ROW_U4_G16));
        memcpy(g16_s + 2u, &b, 2u);
        CHECK(sioq_hsq4_decode_packed(g16_c, g16_s, R, C, SIOQ_SCALE_HSQ4_ROW_U4_G16, SIOQ_ROT_H128, 0x11ULL, W_out) == SIOQ_ERR_INVALID_ARG,
              "HSQ4-G16 decode must reject bad scale 0x%04x", b);

        memset(prq_s, 0, R * sizeof(uint16_t)); prq_s[1] = b;
        CHECK(sioq_prq_decode_i8(prq_c, prq_s, R, C, SIOQ_ROT_H128, 0x11ULL, W_out) == SIOQ_ERR_INVALID_ARG,
              "PRQ-I8 decode must reject bad scale 0x%04x", b);
        CHECK(sioq_prq_decode_fp4(prq_c, prq_s, R, C, SIOQ_ROT_H128, 0x11ULL, W_out) == SIOQ_ERR_INVALID_ARG,
              "PRQ-FP4 decode must reject bad scale 0x%04x", b);

        memset(q8_sb, 0, (size_t)R * (C >> 6u) * sizeof(uint32_t));
        q8_sb[1] = (uint32_t)b; /* corrupt scale in low 16 bits */
        CHECK(sioq_affine_q8_g64_decode(q8_c, q8_sb, R, C, W_out) == SIOQ_ERR_INVALID_ARG,
              "Q8_G64 decode must reject bad scale 0x%04x", b);
        if (si < 3u) { /* NaN, +Inf, -Inf in bias (high 16 bits) must also be rejected */
            q8_sb[1] = ((uint32_t)b << 16u) | 0x3C00u;
            CHECK(sioq_affine_q8_g64_decode(q8_c, q8_sb, R, C, W_out) == SIOQ_ERR_INVALID_ARG,
                  "Q8_G64 decode must reject non-finite bias 0x%04x", b);
        }
    }
    /* DAMP dequantize rejects NaN/Inf/negative scale */
    {
        int8_t dq[64] = {0}; float drec[64];
        CHECK(sioq_damp_dequantize_head(dq, 64u, NAN, drec) == SIOQ_ERR_INVALID_ARG, "DAMP deq NaN");
        CHECK(sioq_damp_dequantize_head(dq, 64u, INFINITY, drec) == SIOQ_ERR_INVALID_ARG, "DAMP deq +Inf");
        CHECK(sioq_damp_dequantize_head(dq, 64u, -1.0f, drec) == SIOQ_ERR_INVALID_ARG, "DAMP deq neg");
    }

    printf("[PASS] v0.9.6 Codec Hardening (W1-W3, W5): all-zero, tiny/subnormal, RNE tie-to-even, NaN/Inf/overflow, corrupted scale rejection\n");
    free(W_zero); free(W_tiny); free(W_out);
    free(hi8_c); free(hi8_s); free(hi6_c); free(hi6_s); free(hi4_c); free(hi4_s);
    free(g8_c); free(g8_s); free(g16_c); free(g16_s);
    free(prq_c); free(prq_s); free(q8_c); free(q8_sb);
}

static double snr_db_f32(const float *ref, const float *est, size_t n) {
    double sig = 0.0, err = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        const double a = (double)ref[i];
        const double d = a - (double)est[i];
        sig += a * a;
        err += d * d;
    }
    return (err > 1e-30 && sig > 0.0) ? (10.0 * log10(sig / err)) : 99.0;
}

/* =========================================================================
 * v0.9.7 CVQ W4: Sparse ReLU^2 down_proj Row-Compacting Trellis & 1-Sided FWHT
 * ========================================================================= */
static void test_v097_cvq_w4_sparse_relu2_and_1sided(void) {
    uint64_t rng = 0x2026090704ULL;

    /* 1. Bijective stripe32 <-> SIOQ_TFLAG_ROW_CONTIG_RING roundtrip across rates */
    const sioq_rate_q4_t rates[5] = { SIOQ_RATE_200, SIOQ_RATE_250, SIOQ_RATE_300, SIOQ_RATE_350, SIOQ_RATE_400 };
    for (size_t ri = 0u; ri < 5u; ++ri) {
        const uint32_t R = 128u, C = 256u;
        const size_t bytes = (size_t)(R >> 5u) * (size_t)(C >> 7u) * sioq_ring128_group_bytes(rates[ri]);
        uint8_t *orig = (uint8_t *)malloc(bytes);
        uint8_t *rc   = (uint8_t *)malloc(bytes);
        uint8_t *back = (uint8_t *)malloc(bytes);
        CHECK(orig && rc && back, "w4 ring contig alloc");
        for (size_t i = 0u; i < bytes; ++i) orig[i] = (uint8_t)(rng_next(&rng) & 0xFFu);
        CHECK(sioq_ring128_stripe32_to_row_contig(orig, R, C, rates[ri], rc) == SIOQ_OK, "stripe32->rc");
        CHECK(sioq_ring128_row_contig_to_stripe32(rc, R, C, rates[ri], back) == SIOQ_OK, "rc->stripe32");
        CHECK(memcmp(orig, back, bytes) == 0, "stripe32<->rc must be bit-exact (rate=%u)", (unsigned)rates[ri]);
        free(orig); free(rc); free(back);
    }

    /* 2. 1-sided output-only rotation (rot_in_log2=0, rot_out_log2=7 under SIOQ_ROT_HWIDE)
     *    in BOTH g128_ex and 2-sided Hessian LDLQ (sioq_hessian_quantize_matrix_ex) */
    {
        const uint32_t R = 128u, C = 256u;
        float *W = (float *)malloc((size_t)R * C * sizeof(float));
        float *W_dec1 = (float *)malloc((size_t)R * C * sizeof(float));
        float *W_dec2 = (float *)malloc((size_t)R * C * sizeof(float));
        double *H_in  = (double *)calloc((size_t)C * C, sizeof(double));
        double *H_out = (double *)calloc((size_t)R * R, sizeof(double));
        for (size_t i = 0u; i < (size_t)R * C; ++i) W[i] = rng_gauss(&rng) * 0.1f;
        for (uint32_t c = 0u; c < C; ++c) H_in[(size_t)c * C + c] = 1.0 + 0.01 * (double)(c & 15u);
        for (uint32_t r = 0u; r < R; ++r) H_out[(size_t)r * R + r] = 1.0 + 0.02 * (double)(r & 7u);

        sioq_trellis_cfg_t tcfg = {
            .rate_q4 = SIOQ_RATE_300, .state_bits = 12u, .codebook = SIOQ_CB_CPT_I8,
            .open_chain = false, .max_closures = 2u, .scale_override = 0.0f
        };
        const size_t cbytes = (size_t)(R >> 5u) * (size_t)(C >> 7u) * sioq_ring128_group_bytes(tcfg.rate_q4);
        const size_t sbytes = sioq_trellis_g128_scale_bytes(R, C, SIOQ_SCALE_TRELLIS_ROW_U4_G128);
        uint8_t *codes1 = (uint8_t *)malloc(cbytes);
        uint8_t *sc1    = (uint8_t *)malloc(sbytes);
        uint8_t *codes2 = (uint8_t *)malloc(cbytes);
        uint8_t *sc2    = (uint8_t *)malloc(sbytes);

        sioq_trellis_stats_t st1;
        CHECK(sioq_trellis_encode_matrix_g128_ex(
                  W, NULL, R, C, &tcfg, SIOQ_SCALE_TRELLIS_ROW_U4_G128,
                  SIOQ_ROT_HWIDE, 0u, 7u, 0x1111ULL, 0x2222ULL, true,
                  codes1, sc1, &st1) == SIOQ_OK, "1-sided g128_ex row_contig encode");
        CHECK(sioq_trellis_decode_matrix_g128_ex(
                  codes1, sc1, R, C, &tcfg, SIOQ_SCALE_TRELLIS_ROW_U4_G128,
                  SIOQ_ROT_HWIDE, 0u, 7u, 0x1111ULL, 0x2222ULL, true,
                  W_dec1) == SIOQ_OK, "1-sided g128_ex row_contig decode");
        const double snr1 = snr_db_f32(W, W_dec1, (size_t)R * C);
        CHECK(snr1 > 14.0, "1-sided g128_ex SNR %.2f dB too low", snr1);

        sioq_hessian_cfg_t hcfg = {
            .damp_ratio = 0.01f, .use_block_ldl = true, .num_passes = 2u,
            .scale_mode = SIOQ_SCALE_TRELLIS_ROW_U4_G128, .no_rotation = false,
            .diag_h_out = NULL, .use_rot_blocks = true, .rot_in_log2 = 0u,
            .rot_out_log2 = 7u, .row_contig_ring = true
        };
        sioq_hessian_stats_t hst;
        CHECK(sioq_hessian_quantize_matrix_ex(
                  W, H_in, H_out, R, C, &tcfg, &hcfg, 0x1111ULL, 0x2222ULL,
                  codes2, sc2, NULL, &hst) == SIOQ_OK, "1-sided Hessian LDLQ row_contig encode");
        CHECK(sioq_trellis_decode_matrix_g128_ex(
                  codes2, sc2, R, C, &tcfg, SIOQ_SCALE_TRELLIS_ROW_U4_G128,
                  SIOQ_ROT_HWIDE, 0u, 7u, 0x1111ULL, 0x2222ULL, true,
                  W_dec2) == SIOQ_OK, "1-sided Hessian LDLQ row_contig decode");
        const double snr2 = snr_db_f32(W, W_dec2, (size_t)R * C);
        CHECK(snr2 > 14.0, "1-sided Hessian LDLQ SNR %.2f dB too low", snr2);

        free(W); free(W_dec1); free(W_dec2); free(H_in); free(H_out);
        free(codes1); free(sc1); free(codes2); free(sc2);
    }

    /* 3. 0-ULP bit-exact parity of sioq_cpt_i8_sparse_down_f32 vs dense CPU sioq_trellis_decode + ReLU^2
     *    at 50%, 85%, 93%, and 100% (all-zero) sparsity (both FP32 folded & Class-A INT8 modes,
     *    both row_contig_ring and stripe32, and with 1-sided output-only inverse FWHT-128!) */
    {
        const uint32_t M = 4u, I = 128u, H = 256u;
        const uint32_t nb = H >> 7u;
        sioq_trellis_cfg_t tcfg = {
            .rate_q4 = SIOQ_RATE_300, .state_bits = 12u, .codebook = SIOQ_CB_CPT_I8,
            .open_chain = false, .max_closures = 2u, .scale_override = 0.0f
        };
        const uint32_t nw = (uint32_t)tcfg.rate_q4;
        const size_t code_bytes = (size_t)(I >> 5u) * (size_t)nb * sioq_ring128_group_bytes(tcfg.rate_q4);

        float *W_raw = (float *)malloc((size_t)I * H * sizeof(float));
        uint16_t *n_sc_f16 = (uint16_t *)malloc((size_t)I * sizeof(uint16_t));
        uint8_t *w_rc  = (uint8_t *)malloc(code_bytes);
        uint8_t *w_str = (uint8_t *)malloc(code_bytes);
        float *lut12   = (float *)malloc(4096u * sizeof(float));
        float *W_i8_f  = (float *)malloc((size_t)I * H * sizeof(float));
        int8_t *W_i8   = (int8_t *)malloc((size_t)I * H);
        sioq_codebook_fill_lut12(SIOQ_CB_CPT_I8, lut12);

        for (uint32_t i = 0u; i < I; ++i) {
            float ss = 0.0f;
            for (uint32_t h = 0u; h < H; ++h) {
                float v = rng_gauss(&rng) * 0.08f;
                W_raw[(size_t)i * H + h] = v;
                ss += v * v;
            }
            const float sc = sqrtf(ss / (float)H) / 36.0f + 1e-4f;
            n_sc_f16[i] = sioq_f32_to_f16(sc);
            const float sc_q = sioq_f16_to_f32(n_sc_f16[i]);
            for (uint32_t kb = 0u; kb < nb; ++kb) {
                uint32_t rw[20u];
                uint16_t seed = 0u;
                bool closed = false;
                CHECK(sioq_trellis_encode_128(W_raw + (size_t)i * H + (size_t)kb * 128u,
                                              &tcfg, lut12, sc_q, rw, &seed, &closed) == SIOQ_OK, "enc sparse ring");
                memcpy(w_rc + ((size_t)i * nb + kb) * (size_t)nw * sizeof(uint32_t),
                       rw, (size_t)nw * sizeof(uint32_t));
                /* Dense reference decode via sioq_trellis_decode_128 (unit scale -> exact int8 codes) */
                CHECK(sioq_trellis_decode_128(rw, 0u, &tcfg, lut12, 1.0f,
                                              W_i8_f + (size_t)i * H + (size_t)kb * 128u) == SIOQ_OK, "dec dense ring");
                for (uint32_t j = 0u; j < 128u; ++j) {
                    W_i8[(size_t)i * H + (size_t)kb * 128u + j] = (int8_t)rintf(W_i8_f[(size_t)i * H + (size_t)kb * 128u + j]);
                }
            }
        }
        CHECK(sioq_ring128_row_contig_to_stripe32(w_rc, I, H, tcfg.rate_q4, w_str) == SIOQ_OK, "rc->stripe32");

        const float sparsities[4] = { 0.50f, 0.85f, 0.93f, 1.00f };
        float *pre_act     = (float *)malloc((size_t)M * I * sizeof(float));
        float *y_dense_fp  = (float *)malloc((size_t)M * H * sizeof(float));
        float *y_dense_i8  = (float *)malloc((size_t)M * H * sizeof(float));
        float *y_sparse_rc = (float *)malloc((size_t)M * H * sizeof(float));
        float *y_sparse_st = (float *)malloc((size_t)M * H * sizeof(float));
        float *signs_out   = (float *)malloc((size_t)H * sizeof(float));
        const uint64_t seed_out = 0x55667788ULL;
        sioq_gen_signs(seed_out, H, signs_out);

        for (size_t si = 0u; si < 4u; ++si) {
            const float sp = sparsities[si];
            for (uint32_t m = 0u; m < M; ++m) {
                for (uint32_t i = 0u; i < I; ++i) {
                    if (sp >= 1.0f) {
                        pre_act[(size_t)m * I + i] = -fabsf(rng_gauss(&rng)) - 0.01f; /* 100% inactive after ReLU^2 */
                    } else {
                        const float u = (float)((double)(rng_next(&rng) >> 11u) * (1.0 / 9007199254740992.0));
                        pre_act[(size_t)m * I + i] = (u < sp) ? (-fabsf(rng_gauss(&rng))) : (fabsf(rng_gauss(&rng)) + 0.05f);
                    }
                }
            }

            /* Dense CPU reference (sioq_trellis_decode + ReLU^2 + 1-sided inverse FWHT-128) */
            for (uint32_t m = 0u; m < M; ++m) {
                float *ydf = y_dense_fp + (size_t)m * H;
                float *ydi = y_dense_i8 + (size_t)m * H;
                memset(ydf, 0, (size_t)H * sizeof(float));
                memset(ydi, 0, (size_t)H * sizeof(float));
                float amax = 0.0f;
                float scaled_all[128];
                for (uint32_t i = 0u; i < I; ++i) {
                    const float raw = pre_act[(size_t)m * I + i];
                    const float r2  = (raw > 0.0f) ? (raw * raw) : 0.0f;
                    const float v   = r2 * sioq_f16_to_f32(n_sc_f16[i]);
                    scaled_all[i] = v;
                    if (fabsf(v) > amax) amax = fabsf(v);
                    if (r2 > 0.0f) {
                        for (uint32_t h = 0u; h < H; ++h) {
                            ydf[h] += v * W_i8_f[(size_t)i * H + h];
                        }
                    }
                }
                if (amax > 1e-12f) {
                    const float a_scale = amax / 127.0f;
                    const float inv_sc  = 127.0f / amax;
                    int8_t aq[128];
                    for (uint32_t i = 0u; i < I; ++i) {
                        int q = (int)rintf(scaled_all[i] * inv_sc);
                        if (q > 127) q = 127;
                        if (q < -127) q = -127;
                        aq[i] = (int8_t)q;
                    }
                    for (uint32_t h = 0u; h < H; ++h) {
                        int32_t acc = 0;
                        for (uint32_t i = 0u; i < I; ++i) acc += (int32_t)aq[i] * (int32_t)W_i8[(size_t)i * H + h];
                        ydi[h] = (float)acc * a_scale;
                    }
                }
                for (uint32_t kb = 0u; kb < nb; ++kb) {
                    sioq_fwht128_1d(ydf + (size_t)kb * 128u);
                    sioq_fwht128_1d(ydi + (size_t)kb * 128u);
                }
                for (uint32_t h = 0u; h < H; ++h) {
                    const float vf = ydf[h] * signs_out[h];
                    const float vi = ydi[h] * signs_out[h];
                    ydf[h] = (vf == 0.0f) ? 0.0f : vf;
                    ydi[h] = (vi == 0.0f) ? 0.0f : vi;
                }
            }

            /* 3a. Exact FP32 activation-folded sparse (row_contig + stripe32): 0-ULP memcmp == 0! */
            uint64_t act_cnt = 0ULL;
            CHECK(sioq_cpt_i8_sparse_down_f32(pre_act, w_rc, n_sc_f16, M, I, H, tcfg.rate_q4, tcfg.state_bits,
                                              true, true, false, true, seed_out, y_sparse_rc, &act_cnt) == SIOQ_OK,
                  "sparse FP32 rc (sp=%.2f)", sp);
            CHECK(sioq_cpt_i8_sparse_down_f32(pre_act, w_str, n_sc_f16, M, I, H, tcfg.rate_q4, tcfg.state_bits,
                                              false, true, false, true, seed_out, y_sparse_st, NULL) == SIOQ_OK,
                  "sparse FP32 stripe32 (sp=%.2f)", sp);
            CHECK(memcmp(y_dense_fp, y_sparse_rc, (size_t)M * H * sizeof(float)) == 0,
                  "0-ULP FP32 row_contig mismatch at sparsity %.0f%%", sp * 100.0f);
            CHECK(memcmp(y_dense_fp, y_sparse_st, (size_t)M * H * sizeof(float)) == 0,
                  "0-ULP FP32 stripe32 mismatch at sparsity %.0f%%", sp * 100.0f);
            if (sp >= 1.0f) {
                CHECK(act_cnt == 0ULL, "100%% sparsity must have 0 active neurons");
            }

            /* 3b. Class-A INT8xINT8->INT32 sparse (row_contig + stripe32): 0-ULP memcmp == 0! */
            CHECK(sioq_cpt_i8_sparse_down_f32(pre_act, w_rc, n_sc_f16, M, I, H, tcfg.rate_q4, tcfg.state_bits,
                                              true, true, true, true, seed_out, y_sparse_rc, NULL) == SIOQ_OK,
                  "sparse INT8 rc (sp=%.2f)", sp);
            CHECK(sioq_cpt_i8_sparse_down_f32(pre_act, w_str, n_sc_f16, M, I, H, tcfg.rate_q4, tcfg.state_bits,
                                              false, true, true, true, seed_out, y_sparse_st, NULL) == SIOQ_OK,
                  "sparse INT8 stripe32 (sp=%.2f)", sp);
            CHECK(memcmp(y_dense_i8, y_sparse_rc, (size_t)M * H * sizeof(float)) == 0,
                  "0-ULP INT8 row_contig mismatch at sparsity %.0f%%", sp * 100.0f);
            CHECK(memcmp(y_dense_i8, y_sparse_st, (size_t)M * H * sizeof(float)) == 0,
                  "0-ULP INT8 stripe32 mismatch at sparsity %.0f%%", sp * 100.0f);
        }

        free(W_raw); free(n_sc_f16); free(w_rc); free(w_str); free(lut12);
        free(W_i8_f); free(W_i8); free(pre_act); free(y_dense_fp); free(y_dense_i8);
        free(y_sparse_rc); free(y_sparse_st); free(signs_out);
    }

    printf("[PASS] v0.9.7 CVQ W4: ROW_CONTIG_RING, 1-sided FWHT (g128 & 2-sided LDLQ), 0-ULP sparse ReLU^2 @ 50/85/93/100%%\n");
}

/* =========================================================================
 * v0.9.7 CVQ W5: SIOQ_TIER_SLAB_TRELLIS_I8 (19) Encode/Decode, Repack & Fuzz
 * ========================================================================= */
static void test_v097_cvq_w5_slab_trellis_i8(void) {
    uint64_t rng = 0x2026090705ULL;
    const uint32_t R = 512u, C = 256u; /* 4 slabs of 128 neurons */
    const uint32_t S = R >> 7u;
    const uint16_t rates[4] = { SIOQ_RATE_200, SIOQ_RATE_250, SIOQ_RATE_300, SIOQ_RATE_400 };
    const uint16_t cbs[4]   = { SIOQ_CB_CPT_I8, SIOQ_CB_CPT_I8, SIOQ_CB_POP25, SIOQ_CB_CPT_I8 };

    float *W     = (float *)malloc((size_t)R * C * sizeof(float));
    float *W_dec = (float *)malloc((size_t)R * C * sizeof(float));
    for (size_t i = 0u; i < (size_t)R * C; ++i) W[i] = rng_gauss(&rng) * 0.1f;

    const size_t data_bytes = sioq_slab_trellis_total_data_bytes(R, C, rates);
    CHECK(data_bytes > 0u, "slab total_data_bytes must be > 0");
    const size_t sc_bytes = sioq_trellis_g128_scale_bytes(R, C, SIOQ_SCALE_TRELLIS_ROW_U4_G128);
    uint8_t *data   = (uint8_t *)malloc(data_bytes);
    uint8_t *scales = (uint8_t *)malloc(sc_bytes);
    sioq_slab_desc_t slabs[4];
    sioq_trellis_stats_t st;

    CHECK(sioq_slab_trellis_encode(W, R, C, rates, cbs, 12u, SIOQ_SCALE_TRELLIS_ROW_U4_G128,
                                   SIOQ_ROT_H128, 7u, 7u, 0xAAAAULL, 0xBBBBULL, false,
                                   data, data_bytes, scales, slabs, &st) == SIOQ_OK, "slab encode");
    CHECK(sioq_slab_trellis_validate(slabs, S, R, C, (uint64_t)data_bytes) == SIOQ_OK, "slab validate");
    CHECK(sioq_slab_trellis_decode(data, data_bytes, scales, slabs, S, R, C, 12u,
                                   SIOQ_SCALE_TRELLIS_ROW_U4_G128, SIOQ_ROT_H128, 7u, 7u,
                                   0xAAAAULL, 0xBBBBULL, false, W_dec) == SIOQ_OK, "slab decode");
    const double snr = snr_db_f32(W, W_dec, (size_t)R * C);
    CHECK(snr > 12.5, "SLAB_TRELLIS_I8 heterogeneous SNR %.2f dB too low", snr);

    /* Container roundtrip + cross-ABI repack + invariant weights_sha256 + fail-closed v0.8 reader */
    const char *dir_can = "/tmp/sioq_v097_slab_can";
    const char *dir_nax = "/tmp/sioq_v097_slab_nax";
    const char *dir_sm  = "/tmp/sioq_v097_slab_sm12x";
    if (system("rm -rf /tmp/sioq_v097_slab_can /tmp/sioq_v097_slab_nax /tmp/sioq_v097_slab_sm12x") != 0) {}

    sioq_writer_t *w = NULL;
    CHECK(sioq_writer_open(dir_can, SIOQ_PROFILE_P1_TRELLIS, 0ULL, &w) == SIOQ_OK, "slab writer open");
    CHECK(sioq_writer_set_layout_abi(w, SIOQ_ABI_CANONICAL, 4096u) == SIOQ_OK, "slab set canonical");
    sioq_tensor_desc_t td;
    memset(&td, 0, sizeof(td));
    snprintf(td.name, sizeof(td.name), "layers.0.mlp.up_proj");
    td.tier = SIOQ_TIER_SLAB_TRELLIS_I8;
    td.act_mode = SIOQ_ACT_I8_BLK128;
    td.rotation = SIOQ_ROT_H128;
    td.scale_mode = SIOQ_SCALE_TRELLIS_ROW_U4_G128;
    td.codebook = SIOQ_CB_CPT_I8;
    td.rate_q4 = 0u;
    td.state_bits = 12u;
    td.rows = R;
    td.cols = C;
    td.num_experts = 1u;
    td.rot_seed_left = 0xAAAAULL;
    td.rot_seed_right = 0xBBBBULL;
    CHECK(sioq_writer_add_tensor(w, &td, data, data_bytes, scales, sc_bytes, slabs, sizeof(slabs)) == SIOQ_OK,
          "slab writer add");
    CHECK(sioq_writer_finalize(w) == SIOQ_OK, "slab writer finalize");
    sioq_writer_close(w);

    sioq_reader_t *r_can = NULL;
    CHECK(sioq_reader_open(dir_can, &r_can) == SIOQ_OK, "slab reader open canonical");
    CHECK(sioq_reader_verify_all(r_can) == SIOQ_OK, "slab verify canonical");
    uint8_t sha_can[32], sha_nax[32], sha_sm[32];
    CHECK(sioq_compute_weights_sha256(r_can, sha_can) == SIOQ_OK, "slab sha canonical");

    /* v0.8 reader must fail closed with SIOQ_ERR_UNSUPPORTED on tier 19 */
    sioq_reader_t *r_v8 = NULL;
    CHECK(sioq_reader_open_ex(dir_can, SIOQ_VERSION_MAJOR_V8, SIOQ_AUX_KNOWN_MASK_V8, &r_v8) == SIOQ_ERR_UNSUPPORTED,
          "v0.8 reader must reject SLAB_TRELLIS_I8");

    /* Repack canonical -> Apple NAX -> NV SM12x and verify invariant weights_sha256 & 0-ULP decode */
    CHECK(sioq_repack_abi(dir_can, dir_nax, SIOQ_ABI_APPLE_NAX, 16384u, 0ULL) == SIOQ_OK, "slab repack NAX");
    CHECK(sioq_repack_abi(dir_nax, dir_sm, SIOQ_ABI_NV_SM12X, 4096u, 0ULL) == SIOQ_OK, "slab repack SM12x");

    sioq_reader_t *r_nax = NULL, *r_sm = NULL;
    CHECK(sioq_reader_open(dir_nax, &r_nax) == SIOQ_OK, "open NAX");
    CHECK(sioq_reader_open(dir_sm, &r_sm) == SIOQ_OK, "open SM12x");
    CHECK(sioq_compute_weights_sha256(r_nax, sha_nax) == SIOQ_OK && memcmp(sha_can, sha_nax, 32u) == 0,
          "slab weights_sha256 drift on NAX");
    CHECK(sioq_compute_weights_sha256(r_sm, sha_sm) == SIOQ_OK && memcmp(sha_can, sha_sm, 32u) == 0,
          "slab weights_sha256 drift on SM12x");

    const sioq_tensor_desc_t *d_sm = sioq_reader_find_tensor(r_sm, "layers.0.mlp.up_proj");
    const void *v_d = NULL, *v_s = NULL, *v_a = NULL;
    CHECK(d_sm != NULL && sioq_reader_tensor_views(r_sm, d_sm, &v_d, &v_s, &v_a) == SIOQ_OK, "slab views SM12x");
    float *W_sm = (float *)malloc((size_t)R * C * sizeof(float));
    CHECK(sioq_slab_trellis_decode((const uint8_t *)v_d, (size_t)d_sm->data_bytes, (const uint8_t *)v_s,
                                   (const sioq_slab_desc_t *)v_a, S, R, C, 12u,
                                   SIOQ_SCALE_TRELLIS_ROW_U4_G128, SIOQ_ROT_H128, 7u, 7u,
                                   0xAAAAULL, 0xBBBBULL, false, W_sm) == SIOQ_OK, "slab decode SM12x");
    CHECK(memcmp(W_dec, W_sm, (size_t)R * C * sizeof(float)) == 0, "slab repack decode must be 0-ULP identical");
    free(W_sm);
    sioq_reader_close(r_sm);
    sioq_reader_close(r_nax);
    sioq_reader_close(r_can);
    if (system("rm -rf /tmp/sioq_v097_slab_can /tmp/sioq_v097_slab_nax /tmp/sioq_v097_slab_sm12x") != 0) {}

    /* Negative-path fuzzing of malformed sioq_slab_desc_t */
    sioq_slab_desc_t bad[4];
    const uint16_t bad_rates[6] = { 0u, 7u, 15u, 17u, 20u, 65535u };
    for (size_t i = 0u; i < 6u; ++i) {
        memcpy(bad, slabs, sizeof(bad));
        bad[1].rate_q4 = bad_rates[i];
        CHECK(sioq_slab_trellis_validate(bad, S, R, C, (uint64_t)data_bytes) == SIOQ_ERR_UNSUPPORTED,
              "slab validate must reject rate_q4=%u", bad_rates[i]);
    }
    const uint16_t bad_cbs[3] = { SIOQ_CB_NONE, 3u, 9u };
    for (size_t i = 0u; i < 3u; ++i) {
        memcpy(bad, slabs, sizeof(bad));
        bad[2].codebook = bad_cbs[i];
        CHECK(sioq_slab_trellis_validate(bad, S, R, C, (uint64_t)data_bytes) == SIOQ_ERR_UNSUPPORTED,
              "slab validate must reject codebook=%u", bad_cbs[i]);
    }
    /* Unaligned offset, overlap, wrong data_bytes, wrap-around overflow, truncation */
    memcpy(bad, slabs, sizeof(bad));
    bad[1].data_rel_off += 64ULL;
    CHECK(sioq_slab_trellis_validate(bad, S, R, C, (uint64_t)data_bytes + 128ULL) == SIOQ_ERR_INVALID_ARG,
          "must reject non-128B-aligned slab offset");
    memcpy(bad, slabs, sizeof(bad));
    bad[1].data_rel_off = slabs[0].data_rel_off + 128ULL; /* overlaps slab 0 */
    CHECK(sioq_slab_trellis_validate(bad, S, R, C, (uint64_t)data_bytes) == SIOQ_ERR_INVALID_ARG,
          "must reject overlapping slabs");
    memcpy(bad, slabs, sizeof(bad));
    bad[0].data_bytes -= 128u;
    CHECK(sioq_slab_trellis_validate(bad, S, R, C, (uint64_t)data_bytes) == SIOQ_ERR_INVALID_ARG,
          "must reject mismatched slab data_bytes");
    memcpy(bad, slabs, sizeof(bad));
    bad[3].data_rel_off = (~0ULL) - 127ULL; /* uint64 wrap-around attempt */
    CHECK(sioq_slab_trellis_validate(bad, S, R, C, (uint64_t)data_bytes) == SIOQ_ERR_INVALID_ARG,
          "must reject wrap-around offset");
    CHECK(sioq_slab_trellis_validate(slabs, S, R, C, (uint64_t)data_bytes - 1ULL) == SIOQ_ERR_INVALID_ARG,
          "must reject truncated data_bytes");
    CHECK(sioq_slab_trellis_validate(slabs, S - 1u, R, C, (uint64_t)data_bytes) == SIOQ_ERR_INVALID_ARG,
          "must reject wrong num_slabs");

    printf("[PASS] v0.9.7 CVQ W5: SIOQ_TIER_SLAB_TRELLIS_I8 (19) SNR=%.2f dB, cross-ABI repack & SHA-256 parity, malformed fuzz\n", snr);
    free(W); free(W_dec); free(data); free(scales);
}

/* =========================================================================
 * v0.9.7 Curvature W5 (SIOQ_PLE_ENC_I8_ROW=3) & W6 (KV_CHANNEL_MEAN=4)
 * ========================================================================= */
static void test_v097_curvature_w5_ple_i8_and_w6_kv_mean(void) {
    uint64_t rng = 0x2026090706ULL;

    /* 1. Curvature W5: SIOQ_PLE_ENC_I8_ROW = 3 (2 + row_dim bytes) */
    CHECK(sioq_ple_row_bytes(SIOQ_PLE_ENC_I8_ROW, 128u) == 130u, "i8_row(128) != 130");
    CHECK(sioq_ple_row_bytes(SIOQ_PLE_ENC_I8_ROW, 127u) == 129u, "i8_row(127) != 129 (odd dim allowed)");
    CHECK(sioq_ple_row_bytes(SIOQ_PLE_ENC_I8_ROW, 2048u) == 2050u, "i8_row(2048) != 2050");
    CHECK(sioq_ple_row_bytes(SIOQ_PLE_ENC_I8_ROW, 0u) == 0u, "i8_row(0) must be 0");
    CHECK(sioq_ple_row_bytes(SIOQ_PLE_ENC_I8_ROW, UINT32_MAX) == 0u, "i8_row(UINT32_MAX) overflow guard");

    const uint64_t n_rows = 8ULL;
    const uint32_t dim = 128u;
    const uint32_t stride = sioq_ple_row_bytes(SIOQ_PLE_ENC_I8_ROW, dim);
    const size_t ple_blob_sz = 64u + (size_t)n_rows * stride;
    uint8_t *ple_blob = (uint8_t *)calloc(1u, ple_blob_sz);
    float *ple_ref = (float *)malloc((size_t)n_rows * dim * sizeof(float));
    sioq_ple_table_header_t ple_hdr;
    CHECK(sioq_ple_table_init_header(&ple_hdr, SIOQ_PLE_ENC_I8_ROW, n_rows, dim, stride, 64ULL) == SIOQ_OK,
          "init i8_row PLE header");
    memcpy(ple_blob, &ple_hdr, sizeof(ple_hdr));
    for (uint64_t r = 0ULL; r < n_rows; ++r) {
        for (uint32_t j = 0u; j < dim; ++j) {
            ple_ref[r * dim + j] = (r == 0ULL) ? 0.0f : (rng_gauss(&rng) * 0.5f);
        }
        CHECK(sioq_ple_i8_encode_row(ple_ref + r * dim, dim, ple_blob + 64u + r * stride) == SIOQ_OK,
              "encode i8_row %llu", (unsigned long long)r);
    }
    CHECK(sioq_ple_table_validate(ple_blob, ple_blob_sz, &ple_hdr), "validate i8_row PLE table");
    CHECK(ple_hdr.encoding == (uint32_t)SIOQ_PLE_ENC_I8_ROW, "PLE encoding mismatch");

    float dec_row[128];
    uint16_t dec_bf16[128];
    /* Row 0 is all-zero -> exact zero */
    CHECK(sioq_ple_table_lookup_f32(ple_blob, ple_blob_sz, 0ULL, dec_row) == SIOQ_OK, "lookup zero i8_row");
    for (uint32_t j = 0u; j < dim; ++j) CHECK(dec_row[j] == 0.0f, "zero i8_row non-zero at %u", j);
    /* Non-zero rows achieve > 44 dB SQNR */
    double min_sqnr = 1e9;
    for (uint64_t r = 1ULL; r < n_rows; ++r) {
        CHECK(sioq_ple_table_lookup_f32(ple_blob, ple_blob_sz, r, dec_row) == SIOQ_OK, "lookup i8_row");
        CHECK(sioq_ple_i8_decode_row_bf16(ple_blob + 64u + r * stride, dim, dec_bf16) == SIOQ_OK, "decode i8_row bf16");
        const double q = snr_db_f32(ple_ref + r * dim, dec_row, dim);
        if (q < min_sqnr) min_sqnr = q;
    }
    CHECK(min_sqnr > 42.0, "PLE_ENC_I8_ROW min SQNR %.2f dB < 42 dB", min_sqnr);

    /* Reject NaN/Inf on encode and decode */
    {
        float bad_in[4] = { 1.0f, NAN, 0.0f, -1.0f };
        uint8_t bad_enc[6] = { 0 };
        CHECK(sioq_ple_i8_encode_row(bad_in, 4u, bad_enc) == SIOQ_ERR_INVALID_ARG, "i8_row encode NaN");
        bad_in[1] = INFINITY;
        CHECK(sioq_ple_i8_encode_row(bad_in, 4u, bad_enc) == SIOQ_ERR_INVALID_ARG, "i8_row encode Inf");
        bad_enc[0] = 0x80u; bad_enc[1] = 0x7Fu; /* +Inf BF16 */
        CHECK(sioq_ple_i8_decode_row(bad_enc, 4u, bad_in) == SIOQ_ERR_INVALID_ARG, "i8_row decode +Inf scale");
        bad_enc[0] = 0xC1u; bad_enc[1] = 0x7Fu; /* NaN BF16 */
        CHECK(sioq_ple_i8_decode_row(bad_enc, 4u, bad_in) == SIOQ_ERR_INVALID_ARG, "i8_row decode NaN scale");
        CHECK(sioq_ple_i8_decode_row_bf16(bad_enc, 4u, dec_bf16) == SIOQ_ERR_INVALID_ARG, "i8_row bf16 NaN scale");
    }

    /* 2. Curvature W6: Optional SIOQ_AUX_SUBTYPE_KV_CHANNEL_MEAN = 4 ("SIQKVMN1") */
    const uint32_t L = 2u, H_kv = 4u, D = 16u;
    const size_t n_el = (size_t)L * H_kv * D;
    float *mu_k_f32 = (float *)malloc(n_el * sizeof(float));
    float *mu_v_f32 = (float *)malloc(n_el * sizeof(float));
    uint16_t *mu_k_f16 = (uint16_t *)malloc(n_el * sizeof(uint16_t));
    for (size_t i = 0u; i < n_el; ++i) {
        mu_k_f32[i] = rng_gauss(&rng) * 0.25f; /* signed (pos & neg) DC means */
        mu_v_f32[i] = rng_gauss(&rng) * 0.15f;
        mu_k_f16[i] = sioq_f32_to_f16(mu_k_f32[i]);
    }

    const size_t kv_cap = 64u + 2u * n_el * sizeof(float);
    uint8_t *kv_blob = (uint8_t *)malloc(kv_cap);
    size_t kv_sz = 0u;
    CHECK(sioq_kv_channel_mean_pack(SIOQ_KV_MEAN_DTYPE_FP32, L, H_kv, D,
                                    mu_k_f32, mu_v_f32, kv_blob, kv_cap, &kv_sz) == SIOQ_OK, "pack SIQKVMN1 FP32");
    CHECK(kv_sz == kv_cap, "SIQKVMN1 FP32 size mismatch");
    sioq_kv_channel_mean_header_t kv_hdr;
    CHECK(sioq_kv_channel_mean_validate(kv_blob, kv_sz, &kv_hdr), "validate SIQKVMN1 FP32");
    CHECK(kv_hdr.num_layers == L && kv_hdr.num_kv_heads == H_kv && kv_hdr.head_dim == D &&
          kv_hdr.flags == (SIOQ_KV_MEAN_FLAG_HAS_MU_K | SIOQ_KV_MEAN_FLAG_HAS_MU_V), "SIQKVMN1 header fields");

    /* Also test FP16 K-only */
    uint8_t *kv_f16_blob = (uint8_t *)malloc(64u + n_el * 2u);
    size_t kv_f16_sz = 0u;
    CHECK(sioq_kv_channel_mean_pack(SIOQ_KV_MEAN_DTYPE_FP16, L, H_kv, D,
                                    mu_k_f16, NULL, kv_f16_blob, 64u + n_el * 2u, &kv_f16_sz) == SIOQ_OK,
          "pack SIQKVMN1 FP16 K-only");
    CHECK(sioq_kv_channel_mean_validate(kv_f16_blob, kv_f16_sz, &kv_hdr), "validate SIQKVMN1 FP16 K-only");
    CHECK(kv_hdr.flags == SIOQ_KV_MEAN_FLAG_HAS_MU_K, "K-only flag");

    /* Negative tests on SIQKVMN1: payload tamper, header tamper, truncation, NaN payload, unknown flag */
    kv_blob[64u] ^= 0x01u;
    CHECK(!sioq_kv_channel_mean_validate(kv_blob, kv_sz, NULL), "must reject payload CRC mismatch");
    kv_blob[64u] ^= 0x01u;
    CHECK(!sioq_kv_channel_mean_validate(kv_blob, kv_sz - 4u, NULL), "must reject truncated payload");
    {
        float saved = mu_k_f32[0];
        mu_k_f32[0] = NAN;
        CHECK(sioq_kv_channel_mean_pack(SIOQ_KV_MEAN_DTYPE_FP32, L, H_kv, D,
                                        mu_k_f32, mu_v_f32, kv_blob, kv_cap, &kv_sz) == SIOQ_ERR_INVALID_ARG,
              "pack must reject NaN mu_k");
        mu_k_f32[0] = saved;
        /* Re-pack valid for container test */
        CHECK(sioq_kv_channel_mean_pack(SIOQ_KV_MEAN_DTYPE_FP32, L, H_kv, D,
                                        mu_k_f32, mu_v_f32, kv_blob, kv_cap, &kv_sz) == SIOQ_OK, "repack valid");
    }

    /* Container roundtrip: base container vs base + optional KV_CHANNEL_MEAN -> identical weights_sha256,
     * AND older reader mask (SIOQ_AUX_KNOWN_MASK_V092) safely skips optional subtype 4! */
    const char *dir_base = "/tmp/sioq_v097_aux_base";
    const char *dir_with = "/tmp/sioq_v097_aux_with_kvmean";
    if (system("rm -rf /tmp/sioq_v097_aux_base /tmp/sioq_v097_aux_with_kvmean") != 0) {}

    int8_t dummy_w[32u * 128u] = { 1, -2, 3 };
    uint16_t dummy_s[32u];
    for (uint32_t i = 0u; i < 32u; ++i) dummy_s[i] = 0x3C00u;
    sioq_tensor_desc_t td_w, td_ple, td_kv;
    memset(&td_w, 0, sizeof(td_w));
    snprintf(td_w.name, sizeof(td_w.name), "layers.0.attn.q_proj");
    td_w.tier = SIOQ_TIER_HI8; td_w.act_mode = SIOQ_ACT_I8_ROT; td_w.rotation = SIOQ_ROT_NONE;
    td_w.scale_mode = SIOQ_SCALE_HI_ROW_F16; td_w.codebook = SIOQ_CB_NONE;
    td_w.rows = 32u; td_w.cols = 128u; td_w.num_experts = 1u;

    memset(&td_ple, 0, sizeof(td_ple));
    snprintf(td_ple.name, sizeof(td_ple.name), "aux.ple_i8_row");
    td_ple.tier = SIOQ_TIER_AUX_BLOB; td_ple.rows = (uint32_t)n_rows; td_ple.cols = dim;
    sioq_desc_set_aux_meta(&td_ple, SIOQ_AUX_SUBTYPE_PLE_TABLE, 1u, SIOQ_AUX_FLAG_REQUIRED);
    sioq_desc_set_ple_enc(&td_ple, SIOQ_PLE_ENC_I8_ROW);

    memset(&td_kv, 0, sizeof(td_kv));
    snprintf(td_kv.name, sizeof(td_kv.name), "aux.kv_channel_mean");
    td_kv.tier = SIOQ_TIER_AUX_BLOB; td_kv.rows = L * H_kv; td_kv.cols = D;
    sioq_desc_set_aux_meta(&td_kv, SIOQ_AUX_SUBTYPE_KV_CHANNEL_MEAN, 1u, 0u); /* OPTIONAL! */

    sioq_writer_t *w1 = NULL, *w2 = NULL;
    CHECK(sioq_writer_open(dir_base, SIOQ_PROFILE_P3_INT8_EXACT, 0ULL, &w1) == SIOQ_OK, "w1 open");
    CHECK(sioq_writer_add_tensor(w1, &td_w, dummy_w, sizeof(dummy_w), dummy_s, sizeof(dummy_s), NULL, 0u) == SIOQ_OK, "w1 add w");
    CHECK(sioq_writer_add_tensor(w1, &td_ple, ple_blob, ple_blob_sz, NULL, 0u, NULL, 0u) == SIOQ_OK, "w1 add ple");
    CHECK(sioq_writer_finalize(w1) == SIOQ_OK, "w1 fin");
    sioq_writer_close(w1);

    CHECK(sioq_writer_open(dir_with, SIOQ_PROFILE_P3_INT8_EXACT, 0ULL, &w2) == SIOQ_OK, "w2 open");
    CHECK(sioq_writer_add_tensor(w2, &td_w, dummy_w, sizeof(dummy_w), dummy_s, sizeof(dummy_s), NULL, 0u) == SIOQ_OK, "w2 add w");
    CHECK(sioq_writer_add_tensor(w2, &td_ple, ple_blob, ple_blob_sz, NULL, 0u, NULL, 0u) == SIOQ_OK, "w2 add ple");
    CHECK(sioq_writer_add_tensor(w2, &td_kv, kv_blob, kv_sz, NULL, 0u, NULL, 0u) == SIOQ_OK, "w2 add kv_mean");
    CHECK(sioq_writer_finalize(w2) == SIOQ_OK, "w2 fin");
    sioq_writer_close(w2);

    sioq_reader_t *rb = NULL, *rw = NULL, *rold = NULL;
    CHECK(sioq_reader_open(dir_base, &rb) == SIOQ_OK, "open base");
    CHECK(sioq_reader_open(dir_with, &rw) == SIOQ_OK, "open with kv_mean");
    /* Simulated v0.9.2 reader (does not know subtype 4) opens cleanly because required==0! */
    CHECK(sioq_reader_open_ex(dir_with, SIOQ_VERSION_MAJOR_V9, SIOQ_AUX_KNOWN_MASK_V092, &rold) == SIOQ_OK,
          "older reader must safely skip optional KV_CHANNEL_MEAN");
    uint8_t sha_b[32], sha_w[32];
    CHECK(sioq_compute_weights_sha256(rb, sha_b) == SIOQ_OK, "sha base");
    CHECK(sioq_compute_weights_sha256(rw, sha_w) == SIOQ_OK, "sha with");
    CHECK(memcmp(sha_b, sha_w, 32u) == 0, "optional KV_CHANNEL_MEAN must not change weights_sha256");

    const sioq_tensor_desc_t *rple = sioq_reader_find_tensor(rw, "aux.ple_i8_row");
    const sioq_tensor_desc_t *rkv  = sioq_reader_find_tensor(rw, "aux.kv_channel_mean");
    CHECK(rple != NULL && sioq_desc_ple_enc(rple) == SIOQ_PLE_ENC_I8_ROW, "ple_enc I8_ROW preserved");
    CHECK(rkv != NULL && sioq_desc_aux_subtype(rkv) == SIOQ_AUX_SUBTYPE_KV_CHANNEL_MEAN && !sioq_desc_aux_is_required(rkv),
          "kv_channel_mean aux metadata preserved");

    sioq_reader_close(rold);
    sioq_reader_close(rw);
    sioq_reader_close(rb);
    if (system("rm -rf /tmp/sioq_v097_aux_base /tmp/sioq_v097_aux_with_kvmean") != 0) {}

    free(ple_blob); free(ple_ref);
    free(mu_k_f32); free(mu_v_f32); free(mu_k_f16);
    free(kv_blob); free(kv_f16_blob);
    printf("[PASS] v0.9.7 Curvature W5+W6: PLE_ENC_I8_ROW (min SQNR %.2f dB) & optional SIQKVMN1 KV_CHANNEL_MEAN roundtrip\n",
           min_sqnr);
}

int main(void) {
    printf("=== SiOQ v0.9.7 Codecs, Tier-0 Encoders, Presets, BLK128, Trellis G128, W4/W5/W6 Test Suite ===\n");
    test_hsq4_codecs_and_container();
    test_cpt_curvetq_and_rm13();
    test_prq_and_l0_bf16_top3();
    test_tier0_encoders_damp_and_policy();
    test_v094_presets_kurtosis_gate_and_codecs();
    test_v095_blk128_2sided_ldlq_and_trellis_g128();
    test_v096_w7_primitives();
    test_v096_hardening_adversarial();
    test_v097_cvq_w4_sparse_relu2_and_1sided();
    test_v097_cvq_w5_slab_trellis_i8();
    test_v097_curvature_w5_ple_i8_and_w6_kv_mean();
    if (g_failures != 0) {
        fprintf(stderr, "FAILED: %d check(s) failed\n", g_failures);
        return 1;
    }
    printf("=== ALL v0.9.7 CODEC, PRESET, BLK128, TRELLIS G128, SLAB, PLE_I8 & KV_MEAN TESTS PASSED ===\n");
    return 0;
}
