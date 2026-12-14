#define _POSIX_C_SOURCE 200809L

#include "sioq_format.h"
#include "sioq_math.h"
#include "sioq_trellis.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

int main(void) {
    printf("=== SiOQ v0.9.3 Codecs, Tier-0 Encoders & Speed/Quality/Both Test Suite ===\n");
    test_hsq4_codecs_and_container();
    test_cpt_curvetq_and_rm13();
    test_prq_and_l0_bf16_top3();
    test_tier0_encoders_damp_and_policy();
    if (g_failures != 0) {
        fprintf(stderr, "FAILED: %d check(s) failed\n", g_failures);
        return 1;
    }
    printf("=== ALL v0.9.3 CODEC & ENCODER TESTS PASSED ===\n");
    return 0;
}
