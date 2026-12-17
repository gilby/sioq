#define _POSIX_C_SOURCE 200809L

#include "sioq_format.h"
#include "sioq_math.h"
#include "sioq_trellis.h"
#include "sioq_vulkan.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int g_failures = 0;

#define CHECK(cond, fmt, ...)                                                        \
    do {                                                                             \
        if (!(cond)) {                                                               \
            fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__,           \
                    ##__VA_ARGS__);                                                  \
            g_failures++;                                                            \
        }                                                                            \
    } while (0)

static uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

static float randn_approx(uint64_t *s) {
    double acc = 0.0;
    for (int i = 0; i < 12; ++i) {
        acc += (double)(xorshift64(s) >> 11) * (1.0 / 9007199254740992.0);
    }
    return (float)(acc - 6.0);
}

static double calc_snr_db(const float *ref, const float *est, size_t n) {
    double sig = 0.0, err = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double r = (double)ref[i];
        double d = r - (double)est[i];
        sig += r * r;
        err += d * d;
    }
    if (err <= 1e-30) return 120.0;
    return 10.0 * log10(sig / err);
}

static void hex_to_bytes(const char *hex, uint8_t out[32]) {
    for (int i = 0; i < 32; ++i) {
        unsigned int v = 0;
        (void)sscanf(hex + 2 * i, "%02x", &v);
        out[i] = (uint8_t)v;
    }
}

static void test_sha256_nist_vectors(void) {
    uint8_t got[32], want[32];

    /* Vector 1: "" */
    sioq_sha256("", 0u, got);
    hex_to_bytes("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", want);
    CHECK(memcmp(got, want, 32u) == 0, "SHA-256 empty string mismatch");

    /* Vector 2: "abc" */
    sioq_sha256("abc", 3u, got);
    hex_to_bytes("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", want);
    CHECK(memcmp(got, want, 32u) == 0, "SHA-256 'abc' mismatch");

    /* Vector 3: 2-block NIST vector */
    const char *v3 = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    sioq_sha256(v3, strlen(v3), got);
    hex_to_bytes("248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1", want);
    CHECK(memcmp(got, want, 32u) == 0, "SHA-256 2-block NIST vector mismatch");

    printf("[PASS] FIPS 180-4 SHA-256 NIST vectors (0B, 3B, 56B)\n");
}

static void test_pop25_codebook_and_trellis(void) {
    double sum = 0.0, sum2 = 0.0;
    int min_v = 127, max_v = -128;
    for (uint32_t s = 0u; s < 65536u; ++s) {
        int8_t q = sioq_pop25_eval_i8((uint16_t)s);
        CHECK(q == sioq_cb_eval_i8((uint16_t)s, SIOQ_CB_POP25), "cb_eval_i8 POP25 mismatch");
        CHECK(sioq_codebook_eval((uint16_t)s, SIOQ_CB_POP25) == (float)q, "codebook_eval POP25 float mismatch");
        if (q < min_v) min_v = q;
        if (q > max_v) max_v = q;
        sum += (double)q;
        sum2 += (double)q * (double)q;
    }
    const double mean = sum / 65536.0;
    const double rms = sqrt(sum2 / 65536.0);
    CHECK(min_v >= -12 && max_v <= 12 && min_v <= -9 && max_v >= 9,
          "POP25 realized range unexpected: [%d,%d]", min_v, max_v);
    CHECK(fabs(mean) < 0.01, "POP25 mean drift: %.5f", mean);
    CHECK(fabs(rms - sqrt(6.0)) < 0.01, "POP25 RMS expected ~2.4495, got %.5f", rms);

    /* Closed ring128 Viterbi across 1.0..3.0 bpw (12-bit fast & 16-bit high-quality) */
    uint64_t rng = 0x20260901CAFEBABEULL;
    float src[128], dec[128];
    double src_sq = 0.0;
    for (size_t i = 0; i < 128u; ++i) {
        src[i] = randn_approx(&rng);
        src_sq += (double)src[i] * (double)src[i];
    }
    const float src_rms = (float)sqrt(src_sq / 128.0);
    const float pop25_scale = src_rms / (float)sqrt(6.0);

    float *lut16 = (float *)malloc(65536u * sizeof(float));
    float *lut12 = (float *)malloc(4096u * sizeof(float));
    CHECK(lut16 && lut12, "lut oom");
    sioq_codebook_fill_lut16(SIOQ_CB_POP25, lut16);
    sioq_codebook_fill_lut12(SIOQ_CB_POP25, lut12);

    const sioq_rate_q4_t rates[4] = {SIOQ_RATE_100, SIOQ_RATE_150, SIOQ_RATE_200, SIOQ_RATE_300};
    const double min_snr[4]       = {4.5,           7.2,           10.0,          15.5};
    double snr_out[4] = {0};
    for (size_t ri = 0; ri < 4u; ++ri) {
        sioq_trellis_cfg_t cfg = {
            .rate_q4 = rates[ri],
            .state_bits = 16u,
            .codebook = SIOQ_CB_POP25,
            .open_chain = false,
            .max_closures = 3u,
            .scale_override = 0.0f
        };
        uint32_t words[20];
        uint16_t init_st = 0u;
        bool closed = false;
        CHECK(sioq_trellis_encode_128(src, &cfg, lut16, pop25_scale, words, &init_st, &closed) == SIOQ_OK,
              "POP25 16b encode rate=%d", (int)rates[ri]);
        CHECK(sioq_trellis_decode_128(words, init_st, &cfg, lut16, pop25_scale, dec) == SIOQ_OK,
              "POP25 16b decode rate=%d", (int)rates[ri]);
        snr_out[ri] = calc_snr_db(src, dec, 128u);
        CHECK(snr_out[ri] > min_snr[ri], "POP25 rate=%d SNR=%.2f dB < %.2f dB",
              (int)rates[ri], snr_out[ri], min_snr[ri]);
    }
    /* Also verify 12-bit POP25 at 2.00 bpw */
    {
        sioq_trellis_cfg_t cfg12 = {
            .rate_q4 = SIOQ_RATE_200,
            .state_bits = 12u,
            .codebook = SIOQ_CB_POP25,
            .open_chain = false,
            .max_closures = 3u,
            .scale_override = 0.0f
        };
        uint32_t words[16];
        uint16_t init_st = 0u;
        bool closed = false;
        CHECK(sioq_trellis_encode_128(src, &cfg12, lut12, pop25_scale, words, &init_st, &closed) == SIOQ_OK,
              "POP25 12b encode");
        CHECK(sioq_trellis_decode_128(words, init_st, &cfg12, lut12, pop25_scale, dec) == SIOQ_OK,
              "POP25 12b decode");
        double snr12 = calc_snr_db(src, dec, 128u);
        CHECK(snr12 > 9.5, "POP25 12b 2.0bpw SNR=%.2f dB", snr12);
    }
    free(lut16);
    free(lut12);
    printf("[PASS] POP25 (w=24, [-12..+12], RMS=%.4f) ring128 Viterbi: 1b=%.2f 1.5b=%.2f 2b=%.2f 3b=%.2f dB\n",
           rms, snr_out[0], snr_out[1], snr_out[2], snr_out[3]);
}

static void test_hi8_hi6_hi4_and_hwide(void) {
    const uint32_t M = 4u, N = 32u, K = 512u;
    uint64_t rng = 0x9090ABCDEF012345ULL;
    float *W = (float *)malloc((size_t)N * K * sizeof(float));
    float *W_dec = (float *)malloc((size_t)N * K * sizeof(float));
    int8_t *act_i8 = (int8_t *)malloc((size_t)M * K);
    float *act_scale = (float *)malloc((size_t)M * sizeof(float));
    float *C_got = (float *)malloc((size_t)M * N * sizeof(float));
    float *C_ref = (float *)malloc((size_t)M * N * sizeof(float));
    CHECK(W && W_dec && act_i8 && act_scale && C_got && C_ref, "oom");

    for (size_t i = 0; i < (size_t)N * K; ++i) {
        W[i] = randn_approx(&rng) * 0.05f;
        /* Inject realistic outliers to exercise MSE clipping */
        if ((i % 97u) == 0u) W[i] *= 4.0f;
    }
    for (uint32_t m = 0u; m < M; ++m) {
        act_scale[m] = 0.01f * (float)(m + 1u);
        for (uint32_t k = 0u; k < K; ++k) {
            act_i8[(size_t)m * K + k] = (int8_t)((int)(xorshift64(&rng) % 255u) - 127);
        }
    }

    const uint64_t seed = 0x5109090012345678ULL;
    CHECK(sioq_rot_wide_width(512u) == 512u && sioq_rot_wide_width(4096u) == 4096u &&
          sioq_rot_wide_width(2560u) == 512u && sioq_rot_wide_width(3072u) == 1024u,
          "sioq_rot_wide_width mismatch");

    /* 1. HI8 (HI_ROW_F16 & HI_G128_F16, ROT_HWIDE) */
    {
        int8_t *codes = (int8_t *)malloc((size_t)N * K);
        uint16_t *sc = (uint16_t *)malloc((size_t)N * (K >> 7u) * sizeof(uint16_t));
        const sioq_scale_mode_t modes[2] = {SIOQ_SCALE_HI_ROW_F16, SIOQ_SCALE_HI_G128_F16};
        for (size_t mi = 0; mi < 2u; ++mi) {
            CHECK(sioq_hi8_encode(W, N, K, modes[mi], SIOQ_ROT_HWIDE, seed, codes, sc) == SIOQ_OK, "hi8 enc");
            CHECK(sioq_hi8_decode(codes, sc, N, K, modes[mi], SIOQ_ROT_HWIDE, seed, W_dec) == SIOQ_OK, "hi8 dec");
            double snr = calc_snr_db(W, W_dec, (size_t)N * K);
            CHECK(snr > 41.0, "HI8 mode=%d SNR=%.2f dB", (int)modes[mi], snr);
            CHECK(sioq_hi8_gemm_i8_ref(act_i8, act_scale, codes, sc, modes[mi], M, N, K, C_got) == SIOQ_OK, "hi8 gemm");
            /* Verify exact integer dot product */
            for (uint32_t m = 0u; m < M; ++m) {
                for (uint32_t n = 0u; n < N; ++n) {
                    float want = 0.0f;
                    if (modes[mi] == SIOQ_SCALE_HI_ROW_F16) {
                        int32_t acc = 0;
                        for (uint32_t k = 0u; k < K; ++k)
                            acc += (int32_t)act_i8[(size_t)m * K + k] * (int32_t)codes[(size_t)n * K + k];
                        want = ((float)acc * act_scale[m]) * sioq_f16_to_f32(sc[n]);
                    } else {
                        for (uint32_t b = 0u; b < (K >> 7u); ++b) {
                            int32_t ba = 0;
                            for (uint32_t j = 0u; j < 128u; ++j)
                                ba += (int32_t)act_i8[(size_t)m * K + (b << 7u) + j] *
                                      (int32_t)codes[(size_t)n * K + (b << 7u) + j];
                            want += (float)ba * sioq_f16_to_f32(sc[(size_t)n * (K >> 7u) + b]);
                        }
                        want *= act_scale[m];
                    }
                    C_ref[(size_t)m * N + n] = want;
                }
            }
            CHECK(memcmp(C_got, C_ref, (size_t)M * N * sizeof(float)) == 0, "HI8 GEMM 0-ULP mismatch");
        }
        free(codes);
        free(sc);
    }

    /* 2. HI6 (ROT_HWIDE) */
    {
        uint8_t *codes = (uint8_t *)malloc((size_t)N * (K >> 2u) * 3u);
        uint16_t *sc = (uint16_t *)malloc((size_t)N * sizeof(uint16_t));
        CHECK(sioq_hi6_encode(W, N, K, SIOQ_SCALE_HI_ROW_F16, SIOQ_ROT_HWIDE, seed, codes, sc) == SIOQ_OK, "hi6 enc");
        CHECK(sioq_hi6_decode(codes, sc, N, K, SIOQ_SCALE_HI_ROW_F16, SIOQ_ROT_HWIDE, seed, W_dec) == SIOQ_OK, "hi6 dec");
        double snr = calc_snr_db(W, W_dec, (size_t)N * K);
        CHECK(snr > 29.0, "HI6 HWIDE SNR=%.2f dB", snr);
        CHECK(sioq_hi6_gemm_i8_ref(act_i8, act_scale, codes, sc, SIOQ_SCALE_HI_ROW_F16, M, N, K, C_got) == SIOQ_OK,
              "hi6 gemm");
        free(codes);
        free(sc);
    }

    /* 3. HI4: G128_U4 (MSE vs amax) & ROW_U4 (zero-drain packed scales) */
    {
        uint8_t *codes = (uint8_t *)malloc((size_t)N * (K >> 1u));
        const size_t sc_g128_b = sioq_hi4_scales_bytes(N, K, SIOQ_SCALE_HI4_G128_U4);
        const size_t sc_row_b  = sioq_hi4_scales_bytes(N, K, SIOQ_SCALE_HI4_ROW_U4);
        uint8_t *sc_g128 = (uint8_t *)malloc(sc_g128_b);
        uint8_t *sc_row  = (uint8_t *)malloc(sc_row_b);
        int8_t  *w_i8    = (int8_t *)malloc((size_t)N * K);

        /* Compare amax vs MSE-clipped G128_U4 */
        CHECK(sioq_hi4_encode_packed(W, N, K, SIOQ_SCALE_HI4_G128_U4, SIOQ_ROT_H128, seed, false, codes, sc_g128) == SIOQ_OK,
              "hi4 g128 amax enc");
        CHECK(sioq_hi4_decode_packed(codes, sc_g128, N, K, SIOQ_SCALE_HI4_G128_U4, SIOQ_ROT_H128, seed, W_dec) == SIOQ_OK,
              "hi4 g128 amax dec");
        double snr_g128_amax = calc_snr_db(W, W_dec, (size_t)N * K);

        CHECK(sioq_hi4_encode_packed(W, N, K, SIOQ_SCALE_HI4_G128_U4, SIOQ_ROT_H128, seed, true, codes, sc_g128) == SIOQ_OK,
              "hi4 g128 mse enc");
        CHECK(sioq_hi4_decode_packed(codes, sc_g128, N, K, SIOQ_SCALE_HI4_G128_U4, SIOQ_ROT_H128, seed, W_dec) == SIOQ_OK,
              "hi4 g128 mse dec");
        double snr_g128_mse = calc_snr_db(W, W_dec, (size_t)N * K);
        CHECK(snr_g128_mse >= snr_g128_amax, "MSE-clipping must not worsen SNR (%.2f vs %.2f)",
              snr_g128_mse, snr_g128_amax);

        /* Zero-drain HI4_ROW_U4 (MSE-clipped + ROT_HWIDE + packed scales) */
        CHECK(sioq_hi4_encode_packed(W, N, K, SIOQ_SCALE_HI4_ROW_U4, SIOQ_ROT_HWIDE, seed, true, codes, sc_row) == SIOQ_OK,
              "hi4 row mse enc");
        CHECK(sioq_hi4_decode_packed(codes, sc_row, N, K, SIOQ_SCALE_HI4_ROW_U4, SIOQ_ROT_HWIDE, seed, W_dec) == SIOQ_OK,
              "hi4 row mse dec");
        double snr_row_mse = calc_snr_db(W, W_dec, (size_t)N * K);
        CHECK(snr_row_mse > 20.0, "HI4_ROW_U4 MSE SNR too low: %.2f dB", snr_row_mse);

        /* Verify exact 0-ULP zero-drain GEMM parity for HI4_ROW_U4 */
        const size_t sup_bytes = sioq_hi4_super_count(N, K, SIOQ_SCALE_HI4_ROW_U4) * sizeof(uint16_t);
        CHECK(sioq_hi4_unpack_i8(codes, sc_row + sup_bytes, N, K, SIOQ_SCALE_HI4_ROW_U4, w_i8) == SIOQ_OK,
              "hi4 row unpack");
        for (size_t i = 0; i < (size_t)N * K; ++i) {
            CHECK(w_i8[i] >= -112 && w_i8[i] <= 112, "HI4_ROW_U4 w_i8 out of [-112,112]");
        }
        CHECK(sioq_hi4_gemm_i8_ref_packed(act_i8, act_scale, codes, sc_row, SIOQ_SCALE_HI4_ROW_U4,
                                          M, N, K, C_got) == SIOQ_OK, "hi4 row gemm");
        const uint16_t *sup_row = (const uint16_t *)sc_row;
        for (uint32_t m = 0u; m < M; ++m) {
            for (uint32_t n = 0u; n < N; ++n) {
                int32_t acc = 0;
                for (uint32_t k = 0u; k < K; ++k) {
                    acc += (int32_t)act_i8[(size_t)m * K + k] * (int32_t)w_i8[(size_t)n * K + k];
                }
                C_ref[(size_t)m * N + n] = ((float)acc * act_scale[m]) * sioq_f16_to_f32(sup_row[n]);
            }
        }
        CHECK(memcmp(C_got, C_ref, (size_t)M * N * sizeof(float)) == 0, "HI4_ROW_U4 zero-drain GEMM 0-ULP mismatch");

        printf("[PASS] HI8 / HI6 / HI4 (G128 amax=%.2f -> MSE=%.2f dB, ROW_U4 zero-drain=%.2f dB, 0-ULP GEMM)\n",
               snr_g128_amax, snr_g128_mse, snr_row_mse);
        free(codes);
        free(sc_g128);
        free(sc_row);
        free(w_i8);
    }

    free(W);
    free(W_dec);
    free(act_i8);
    free(act_scale);
    free(C_got);
    free(C_ref);
}

static void test_v09_canonical_weights_sha256_and_repack(void) {
    const int pid = (int)getpid();
    char d_canon[256], d_rev[256], d_nax[256], d_sm12x[256], d_gfx[256], d_xe2[256], d_cdna3[256], d_back[256];
    snprintf(d_canon, sizeof(d_canon), "/tmp/sioq_v09_canon_%d", pid);
    snprintf(d_rev,   sizeof(d_rev),   "/tmp/sioq_v09_rev_%d",   pid);
    snprintf(d_nax,   sizeof(d_nax),   "/tmp/sioq_v09_nax_%d",   pid);
    snprintf(d_sm12x, sizeof(d_sm12x), "/tmp/sioq_v09_sm12x_%d", pid);
    snprintf(d_gfx,   sizeof(d_gfx),   "/tmp/sioq_v09_gfx_%d",   pid);
    snprintf(d_xe2,   sizeof(d_xe2),   "/tmp/sioq_v09_xe2_%d",   pid);
    snprintf(d_cdna3, sizeof(d_cdna3), "/tmp/sioq_v09_cdna3_%d", pid);
    snprintf(d_back,  sizeof(d_back),  "/tmp/sioq_v09_back_%d",  pid);

    /* Prepare representative payloads */
    const uint32_t R = 16u, C = 256u;
    uint64_t rng = 0x510920260900ULL;
    float W[16u * 256u];
    for (size_t i = 0; i < 16u * 256u; ++i) W[i] = randn_approx(&rng) * 0.1f;

    uint8_t hi4_codes[16u * 128u];
    uint8_t hi4_scales[16u * 2u + 16u * 8u]; /* packed ROW_U4 scales, aux_bytes = 0 */
    CHECK(sizeof(hi4_scales) == sioq_hi4_scales_bytes(R, C, SIOQ_SCALE_HI4_ROW_U4), "hi4_scales size");
    CHECK(sioq_hi4_encode_packed(W, R, C, SIOQ_SCALE_HI4_ROW_U4, SIOQ_ROT_HWIDE, 0x777ULL,
                                 true, hi4_codes, hi4_scales) == SIOQ_OK, "pack HI4_ROW_U4");

    int8_t hi8_codes[16u * 256u];
    uint16_t hi8_sc[16u];
    CHECK(sioq_hi8_encode(W, R, C, SIOQ_SCALE_HI_ROW_F16, SIOQ_ROT_HWIDE, 0x888ULL,
                          hi8_codes, hi8_sc) == SIOQ_OK, "pack HI8");

    /* FP8 E4M3 payload intentionally containing 0x80 (-0.0, NaN hazard on CDNA3!) */
    uint8_t fp8_data[16u * 256u];
    uint8_t fp8_ue8m0[16u * 8u];
    for (size_t i = 0; i < sizeof(fp8_data); ++i) {
        fp8_data[i] = (i % 13u == 0u) ? 0x80u : (uint8_t)((i * 37u) & 0x7Du);
    }
    for (size_t i = 0; i < sizeof(fp8_ue8m0); ++i) fp8_ue8m0[i] = 127u; /* 2^0 = 1.0 */

    /* POP25 trellis tensor */
    uint32_t pop25_words[32u * 8u]; /* dummy canonical payload for container round-trip */
    uint16_t pop25_sc[16u];
    for (size_t i = 0; i < 32u * 8u; ++i) pop25_words[i] = (uint32_t)(i * 0x9E3779B9u);
    for (size_t i = 0; i < 16u; ++i) pop25_sc[i] = sioq_f32_to_f16(0.25f);

    uint8_t req_aux[64], opt_aux[32];
    for (size_t i = 0; i < sizeof(req_aux); ++i) req_aux[i] = (uint8_t)(i ^ 0x5Au);
    for (size_t i = 0; i < sizeof(opt_aux); ++i) opt_aux[i] = (uint8_t)(i ^ 0xA5u);

    sioq_tensor_desc_t d_hi4, d_hi8, d_fp8, d_pop25, d_req, d_opt;
    memset(&d_hi4, 0, sizeof(d_hi4));
    snprintf(d_hi4.name, sizeof(d_hi4.name), "layers.0.mlp.w1.hi4");
    d_hi4.tier = SIOQ_TIER_HI4; d_hi4.act_mode = SIOQ_ACT_I8_ROT; d_hi4.rotation = SIOQ_ROT_HWIDE;
    d_hi4.scale_mode = SIOQ_SCALE_HI4_ROW_U4; d_hi4.rows = R; d_hi4.cols = C; d_hi4.num_experts = 1u;
    d_hi4.rot_seed_right = 0x777ULL;
    d_hi4.reserved[0] = SIOQ_TFLAG_MSE_CLIPPED | SIOQ_TFLAG_SHARED_MOE_SEED;

    memset(&d_hi8, 0, sizeof(d_hi8));
    snprintf(d_hi8.name, sizeof(d_hi8.name), "lm_head.hi8");
    d_hi8.tier = SIOQ_TIER_HI8; d_hi8.act_mode = SIOQ_ACT_I8_ROT; d_hi8.rotation = SIOQ_ROT_HWIDE;
    d_hi8.scale_mode = SIOQ_SCALE_HI_ROW_F16; d_hi8.rows = R; d_hi8.cols = C; d_hi8.num_experts = 1u;
    d_hi8.rot_seed_right = 0x888ULL;

    memset(&d_fp8, 0, sizeof(d_fp8));
    snprintf(d_fp8.name, sizeof(d_fp8.name), "layers.0.attn.k_proj.fp8");
    d_fp8.tier = SIOQ_TIER_FP8_E4M3; d_fp8.act_mode = SIOQ_ACT_BF16; d_fp8.rotation = SIOQ_ROT_NONE;
    d_fp8.scale_mode = SIOQ_SCALE_UE8M0_RAW; d_fp8.rows = R; d_fp8.cols = C; d_fp8.num_experts = 1u;

    memset(&d_pop25, 0, sizeof(d_pop25));
    snprintf(d_pop25.name, sizeof(d_pop25.name), "layers.0.mlp.cold_expert.pop25");
    d_pop25.tier = SIOQ_TIER_TRELLIS_I8; d_pop25.act_mode = SIOQ_ACT_I8_ROT; d_pop25.rotation = SIOQ_ROT_H128;
    d_pop25.scale_mode = SIOQ_SCALE_TILE128_FP16; d_pop25.codebook = SIOQ_CB_POP25;
    d_pop25.rate_q4 = SIOQ_RATE_200; d_pop25.state_bits = 16u;
    d_pop25.rows = R; d_pop25.cols = C; d_pop25.num_experts = 1u;
    d_pop25.reserved[0] = SIOQ_TFLAG_CLASS_B_A16_DECODE;

    memset(&d_req, 0, sizeof(d_req));
    snprintf(d_req.name, sizeof(d_req.name), "aux.draft_vocab_map");
    d_req.tier = SIOQ_TIER_AUX_BLOB;
    sioq_desc_set_aux_meta(&d_req, SIOQ_AUX_SUBTYPE_DRAFT_VOCAB_MAP, 1u, SIOQ_AUX_FLAG_REQUIRED);

    memset(&d_opt, 0, sizeof(d_opt));
    snprintf(d_opt.name, sizeof(d_opt.name), "aux.optional_cache_hint");
    d_opt.tier = SIOQ_TIER_AUX_BLOB;
    sioq_desc_set_aux_meta(&d_opt, SIOQ_AUX_SUBTYPE_PLE_TABLE, 1u, 0u);

    /* Write canonical container (SIOQ_ABI_CANONICAL = 16) */
    {
        sioq_writer_t *w = NULL;
        CHECK(sioq_writer_open(d_canon, SIOQ_PROFILE_P3_INT8_EXACT, 4ULL << 20, &w) == SIOQ_OK, "canon open");
        CHECK(sioq_writer_set_layout_abi(w, SIOQ_ABI_CANONICAL, 0u) == SIOQ_OK, "canon abi");

        /* Negative writer checks: unassigned codebook IDs (e.g. 7, 9), scale mode 16, tier 19 must be rejected on write */
        sioq_tensor_desc_t bad = d_pop25;
        bad.codebook = (sioq_codebook_t)9u;
        CHECK(sioq_writer_add_tensor(w, &bad, pop25_words, sizeof(pop25_words), pop25_sc, sizeof(pop25_sc), NULL, 0u)
              == SIOQ_ERR_UNSUPPORTED, "unassigned codebook 9 must fail on write");
        bad.codebook = (sioq_codebook_t)7u;
        CHECK(sioq_writer_add_tensor(w, &bad, pop25_words, sizeof(pop25_words), pop25_sc, sizeof(pop25_sc), NULL, 0u)
              == SIOQ_ERR_UNSUPPORTED, "unassigned codebook 7 must fail on write");
        sioq_tensor_desc_t bad_sm = d_hi4;
        bad_sm.scale_mode = (sioq_scale_mode_t)18u;
        CHECK(sioq_writer_add_tensor(w, &bad_sm, hi4_codes, sizeof(hi4_codes), hi4_scales, sizeof(hi4_scales), NULL, 0u)
              == SIOQ_ERR_UNSUPPORTED, "unassigned scale_mode 18 must fail on write");
        sioq_tensor_desc_t bad_tier = d_hi4;
        bad_tier.tier = (sioq_tier_t)26u;
        CHECK(sioq_writer_add_tensor(w, &bad_tier, hi4_codes, sizeof(hi4_codes), hi4_scales, sizeof(hi4_scales), NULL, 0u)
              == SIOQ_ERR_UNSUPPORTED, "unknown tier 26 must fail on write");
        bad_tier.tier = SIOQ_TIER_SLAB_TRELLIS_I8;
        CHECK(sioq_writer_add_tensor(w, &bad_tier, hi4_codes, sizeof(hi4_codes), hi4_scales, sizeof(hi4_scales), NULL, 0u)
              == SIOQ_ERR_INVALID_ARG, "SLAB_TRELLIS_I8 without slab aux must fail on write");

        CHECK(sioq_writer_add_tensor(w, &d_hi4, hi4_codes, sizeof(hi4_codes), hi4_scales, sizeof(hi4_scales), NULL, 0u) == SIOQ_OK, "add hi4");
        CHECK(sioq_writer_add_tensor(w, &d_hi8, hi8_codes, sizeof(hi8_codes), hi8_sc, sizeof(hi8_sc), NULL, 0u) == SIOQ_OK, "add hi8");
        CHECK(sioq_writer_add_tensor(w, &d_fp8, fp8_data, sizeof(fp8_data), fp8_ue8m0, sizeof(fp8_ue8m0), NULL, 0u) == SIOQ_OK, "add fp8");
        CHECK(sioq_writer_add_tensor(w, &d_pop25, pop25_words, sizeof(pop25_words), pop25_sc, sizeof(pop25_sc), NULL, 0u) == SIOQ_OK, "add pop25");
        CHECK(sioq_writer_add_tensor(w, &d_req, req_aux, sizeof(req_aux), NULL, 0u, NULL, 0u) == SIOQ_OK, "add req_aux");
        CHECK(sioq_writer_add_tensor(w, &d_opt, opt_aux, sizeof(opt_aux), NULL, 0u, NULL, 0u) == SIOQ_OK, "add opt_aux");
        CHECK(sioq_writer_finalize(w) == SIOQ_OK, "canon finalize");
        sioq_writer_close(w);
    }

    /* Write same tensors in REVERSE order & WITHOUT optional AUX_BLOB -> must yield IDENTICAL weights_sha256! */
    {
        sioq_writer_t *w = NULL;
        CHECK(sioq_writer_open(d_rev, SIOQ_PROFILE_P3_INT8_EXACT, 4ULL << 20, &w) == SIOQ_OK, "rev open");
        CHECK(sioq_writer_set_layout_abi(w, SIOQ_ABI_CANONICAL, 0u) == SIOQ_OK, "rev abi");
        CHECK(sioq_writer_add_tensor(w, &d_req, req_aux, sizeof(req_aux), NULL, 0u, NULL, 0u) == SIOQ_OK, "rev req");
        CHECK(sioq_writer_add_tensor(w, &d_pop25, pop25_words, sizeof(pop25_words), pop25_sc, sizeof(pop25_sc), NULL, 0u) == SIOQ_OK, "rev pop25");
        CHECK(sioq_writer_add_tensor(w, &d_fp8, fp8_data, sizeof(fp8_data), fp8_ue8m0, sizeof(fp8_ue8m0), NULL, 0u) == SIOQ_OK, "rev fp8");
        CHECK(sioq_writer_add_tensor(w, &d_hi8, hi8_codes, sizeof(hi8_codes), hi8_sc, sizeof(hi8_sc), NULL, 0u) == SIOQ_OK, "rev hi8");
        CHECK(sioq_writer_add_tensor(w, &d_hi4, hi4_codes, sizeof(hi4_codes), hi4_scales, sizeof(hi4_scales), NULL, 0u) == SIOQ_OK, "rev hi4");
        CHECK(sioq_writer_finalize(w) == SIOQ_OK, "rev finalize");
        sioq_writer_close(w);
    }

    /* Verify v0.8 reader fails closed on v0.9 canonical container */
    {
        sioq_reader_t *r_old = NULL;
        CHECK(sioq_reader_open_ex(d_canon, SIOQ_VERSION_MAJOR_V8, SIOQ_AUX_KNOWN_MASK_V8, &r_old) == SIOQ_ERR_UNSUPPORTED,
              "v0.8 reader must fail closed on v0.9 container");
    }

    sioq_reader_t *r_canon = NULL, *r_rev = NULL;
    CHECK(sioq_reader_open(d_canon, &r_canon) == SIOQ_OK, "open canon");
    CHECK(sioq_reader_open(d_rev, &r_rev) == SIOQ_OK, "open rev");
    CHECK((sioq_reader_flags(r_canon) & SIOQ_HDR_FLAG_CANONICAL) != 0u, "missing HDR_FLAG_CANONICAL");
    CHECK(sioq_reader_layout_abi(r_canon) == SIOQ_ABI_CANONICAL, "canon ABI mismatch");
    CHECK(sioq_reader_payload_align(r_canon) == 4096u, "canon align != 4096");

    uint8_t sha_canon[32], sha_rev[32];
    CHECK(sioq_compute_weights_sha256(r_canon, sha_canon) == SIOQ_OK, "sha canon");
    CHECK(sioq_compute_weights_sha256(r_rev, sha_rev) == SIOQ_OK, "sha rev");
    CHECK(memcmp(sha_canon, sha_rev, 32u) == 0,
          "weights_sha256 must be invariant to tensor write order & optional AUX_BLOB!");

    /* Repack across 5 diverse silicon ABIs + round-trip back from CDNA3 to CANONICAL */
    CHECK(sioq_repack_abi(d_canon, d_nax,   SIOQ_ABI_APPLE_NAX,   0u, 4ULL << 20) == SIOQ_OK, "repack APPLE_NAX");
    CHECK(sioq_repack_abi(d_canon, d_sm12x, SIOQ_ABI_NV_SM12X,    0u, 4ULL << 20) == SIOQ_OK, "repack NV_SM12X");
    CHECK(sioq_repack_abi(d_canon, d_gfx,   SIOQ_ABI_AMD_GFX115X, 0u, 4ULL << 20) == SIOQ_OK, "repack AMD_GFX115X");
    CHECK(sioq_repack_abi(d_canon, d_xe2,   SIOQ_ABI_INTEL_XE2,   0u, 4ULL << 20) == SIOQ_OK, "repack INTEL_XE2");
    CHECK(sioq_repack_abi(d_canon, d_cdna3, SIOQ_ABI_AMD_CDNA3,   0u, 4ULL << 20) == SIOQ_OK, "repack AMD_CDNA3");
    CHECK(sioq_repack_abi(d_cdna3, d_back,  SIOQ_ABI_CANONICAL,   0u, 4ULL << 20) == SIOQ_OK, "repack CDNA3->CANONICAL");

    const char *dirs[6] = {d_nax, d_sm12x, d_gfx, d_xe2, d_cdna3, d_back};
    const sioq_layout_abi_t abis[6] = {
        SIOQ_ABI_APPLE_NAX, SIOQ_ABI_NV_SM12X, SIOQ_ABI_AMD_GFX115X,
        SIOQ_ABI_INTEL_XE2, SIOQ_ABI_AMD_CDNA3, SIOQ_ABI_CANONICAL
    };
    const uint32_t aligns[6] = {16384u, 4096u, 4096u, 4096u, 4096u, 4096u};

    float W_dec_ref[16u * 256u];
    CHECK(sioq_hi4_decode_packed(hi4_codes, hi4_scales, R, C, SIOQ_SCALE_HI4_ROW_U4,
                                 SIOQ_ROT_HWIDE, 0x777ULL, W_dec_ref) == SIOQ_OK, "ref hi4 decode");

    for (size_t i = 0; i < 6u; ++i) {
        sioq_reader_t *rr = NULL;
        CHECK(sioq_reader_open(dirs[i], &rr) == SIOQ_OK, "open repacked %zu", i);
        CHECK(sioq_reader_verify_all(rr) == SIOQ_OK, "verify repacked %zu", i);
        CHECK(sioq_reader_layout_abi(rr) == abis[i], "abi mismatch %zu", i);
        CHECK(sioq_reader_payload_align(rr) == aligns[i], "align mismatch %zu", i);
        const bool want_canon_flag = (abis[i] == SIOQ_ABI_CANONICAL);
        CHECK(((sioq_reader_flags(rr) & SIOQ_HDR_FLAG_CANONICAL) != 0u) == want_canon_flag,
              "HDR_FLAG_CANONICAL mismatch %zu", i);

        uint8_t stored_sha[32], comp_sha[32];
        CHECK(sioq_reader_weights_sha256(rr, stored_sha), "missing stored weights_sha256 %zu", i);
        CHECK(sioq_compute_weights_sha256(rr, comp_sha) == SIOQ_OK, "compute weights_sha256 %zu", i);
        CHECK(memcmp(stored_sha, sha_canon, 32u) == 0, "stored weights_sha256 drifted on ABI %zu!", i);
        CHECK(memcmp(comp_sha, sha_canon, 32u) == 0, "computed weights_sha256 drifted on ABI %zu!", i);

        /* Verify HI4 tensor flags and 0-ULP decode parity */
        const sioq_tensor_desc_t *dh = sioq_reader_find_tensor(rr, "layers.0.mlp.w1.hi4");
        CHECK(dh && dh->aux_bytes == 0ULL &&
              dh->reserved[0] == (SIOQ_TFLAG_MSE_CLIPPED | SIOQ_TFLAG_SHARED_MOE_SEED),
              "HI4 descriptor metadata mismatch on ABI %zu", i);
        const void *p_data = NULL, *p_sc = NULL, *p_aux = NULL;
        CHECK(sioq_reader_tensor_views(rr, dh, &p_data, &p_sc, &p_aux) == SIOQ_OK, "views %zu", i);
        float W_dec_i[16u * 256u];
        CHECK(sioq_hi4_decode_packed((const uint8_t *)p_data, (const uint8_t *)p_sc, R, C,
                                     SIOQ_SCALE_HI4_ROW_U4, SIOQ_ROT_HWIDE, 0x777ULL, W_dec_i) == SIOQ_OK,
              "decode hi4 %zu", i);
        CHECK(memcmp(W_dec_i, W_dec_ref, sizeof(W_dec_ref)) == 0, "0-ULP decode drift on ABI %zu", i);

        /* Verify AMD CDNA3 FP8 E4M3FN -> E4M3FNUZ NaN scrub & exact scale +1 exponent */
        if (abis[i] == SIOQ_ABI_AMD_CDNA3) {
            const sioq_tensor_desc_t *df = sioq_reader_find_tensor(rr, "layers.0.attn.k_proj.fp8");
            const void *fd = NULL, *fs = NULL, *fa = NULL;
            CHECK(df && sioq_reader_tensor_views(rr, df, &fd, &fs, &fa) == SIOQ_OK, "cdna3 fp8 views");
            const uint8_t *fb = (const uint8_t *)fd;
            const uint8_t *sb = (const uint8_t *)fs;
            for (size_t j = 0; j < sizeof(fp8_data); ++j) {
                CHECK(fb[j] != 0x80u, "CDNA3 FP8 still contains 0x80 NaN hazard at %zu!", j);
            }
            for (size_t j = 0; j < sizeof(fp8_ue8m0); ++j) {
                CHECK(sb[j] == 128u, "CDNA3 FP8 UE8M0 scale not re-biased 127->128 (got %u)", sb[j]);
            }
        }
        sioq_reader_close(rr);
    }

    sioq_reader_close(r_canon);
    sioq_reader_close(r_rev);

    char rm_cmd[4096];
    snprintf(rm_cmd, sizeof(rm_cmd), "rm -rf %s %s %s %s %s %s %s %s",
             d_canon, d_rev, d_nax, d_sm12x, d_gfx, d_xe2, d_cdna3, d_back);
    if (system(rm_cmd) != 0) {}

    printf("[PASS] v0.9 ABI_CANONICAL + weights_sha256 invariance + 6-ABI lossless repack (incl. CDNA3 FNUZ scrub)\n");
}

static void test_vulkan_host_profiles_and_staging(void) {
    sioq_vk_device_profile_t prof;
    sioq_vk_staging_plan_t plan;

    /* Discrete Intel Arc Battlemage Xe2 (B580/B60/B70): SIMD16, 8x16x32, 64 MiB PCIe staging */
    CHECK(sioq_vk_select_profile(SIOQ_ABI_INTEL_XE2, false, true, &prof) == SIOQ_OK, "xe2 discrete profile");
    CHECK(prof.subgroup_size == 16u && prof.coop_m == 8u && prof.coop_n == 16u && prof.coop_k == 32u,
          "xe2 coop-mat geometry mismatch");
    CHECK(prof.mem_policy == SIOQ_VK_MEM_DISCRETE_STAGING_64M, "xe2 discrete must use 64 MiB staging");
    CHECK(sioq_vk_plan_shard_staging(&prof, (200ULL << 20), &plan) == SIOQ_OK, "xe2 plan");
    CHECK(plan.chunk_count == 4u && plan.last_chunk_bytes == (8ULL << 20) && plan.issue_madv_dontneed,
          "xe2 200 MiB chunk schedule mismatch");

    /* Integrated Intel Xe2 (Lunar/Panther Lake): UMA zero-copy */
    CHECK(sioq_vk_select_profile(SIOQ_ABI_INTEL_XE2, true, true, &prof) == SIOQ_OK, "xe2 uma profile");
    CHECK(prof.mem_policy == SIOQ_VK_MEM_UMA_ZERO_COPY, "xe2 integrated must use UMA zero-copy");
    CHECK(sioq_vk_plan_shard_staging(&prof, (200ULL << 20), &plan) == SIOQ_OK, "xe2 uma plan");
    CHECK(plan.chunk_count == 1u && !plan.issue_madv_dontneed, "xe2 uma plan mismatch");

    /* AMD RDNA 3.5 (gfx1151) & RDNA 4 (gfx120x): Wave32, 16x16x16 */
    CHECK(sioq_vk_select_profile(SIOQ_ABI_AMD_GFX115X, true, true, &prof) == SIOQ_OK, "gfx115x profile");
    CHECK(prof.subgroup_size == 32u && prof.coop_m == 16u && prof.coop_n == 16u && prof.coop_k == 16u,
          "gfx115x geometry mismatch");
    CHECK(sioq_vk_select_profile(SIOQ_ABI_AMD_RDNA4, false, true, &prof) == SIOQ_OK, "rdna4 profile");
    CHECK(prof.mem_policy == SIOQ_VK_MEM_DISCRETE_STAGING_64M, "rdna4 discrete staging");

    /* NVIDIA Vulkan: Warp32, 16x8x32 */
    CHECK(sioq_vk_select_profile(SIOQ_ABI_NV_SM12X, true, true, &prof) == SIOQ_OK, "nv uma profile");
    CHECK(prof.subgroup_size == 32u && prof.coop_m == 16u && prof.coop_n == 8u && prof.coop_k == 32u,
          "nv geometry mismatch");
    CHECK(sioq_vk_select_profile(SIOQ_ABI_NV_SM89, false, true, &prof) == SIOQ_OK, "nv sm89 profile");
    CHECK(prof.mem_policy == SIOQ_VK_MEM_DISCRETE_STAGING_64M, "nv sm89 discrete staging");

    /* SPIR-V magic header validation */
    const uint32_t good_spv[5] = {0x07230203u, 0x00010600u, 0u, 1u, 0u};
    const uint32_t bad_spv[5]  = {0xDEADBEEFu, 0u, 0u, 0u, 0u};
    CHECK(sioq_vk_validate_spirv_bytes(good_spv, sizeof(good_spv)) == SIOQ_OK, "valid spirv header");
    CHECK(sioq_vk_validate_spirv_bytes(bad_spv, sizeof(bad_spv)) == SIOQ_ERR_BAD_MAGIC, "bad spirv magic");
    CHECK(sioq_vk_validate_spirv_bytes(good_spv, 16u) == SIOQ_ERR_BAD_MAGIC, "short spirv");

    printf("[PASS] Vulkan coop-mat device profiles (Intel Xe2 / AMD RDNA3.5-4 / NV) + 64 MiB staging + SPIR-V check\n");
}

static void test_v091_nf4_ple_and_scale_overlay(void) {
    /* 1. nf4_row Host PLE encoding (66 B/row for dim=128, -74.2% vs BF16) */
    CHECK(sizeof(sioq_ple_table_header_t) == 64u, "sioq_ple_table_header_t must be 64 bytes");
    CHECK(sizeof(sioq_scale_overlay_header_t) == 128u, "sioq_scale_overlay_header_t must be 128 bytes");
    CHECK(sizeof(sioq_scale_overlay_entry_t) == 192u, "sioq_scale_overlay_entry_t must be 192 bytes");
    CHECK(sioq_ple_row_bytes(SIOQ_PLE_ENC_NF4_ROW, 128u) == 66u, "nf4_row(128) != 66 B");
    CHECK(sioq_ple_row_bytes(SIOQ_PLE_ENC_BF16, 128u) == 256u, "bf16(128) != 256 B");
    CHECK(sioq_ple_row_bytes(SIOQ_PLE_ENC_NF4_ROW, 127u) == 0u, "odd dim nf4_row must fail");

    const uint32_t dim = 128u;
    const uint64_t n_rows = 32ULL;
    const uint32_t stride = sioq_ple_row_bytes(SIOQ_PLE_ENC_NF4_ROW, dim);
    const size_t ple_blob_bytes = 64u + (size_t)n_rows * (size_t)stride;
    uint8_t *ple_blob = (uint8_t *)calloc(1u, ple_blob_bytes);
    CHECK(ple_blob != NULL, "oom ple_blob");

    sioq_ple_table_header_t ple_hdr;
    CHECK(sioq_ple_table_init_header(&ple_hdr, SIOQ_PLE_ENC_NF4_ROW, n_rows, dim, stride, 64ULL) == SIOQ_OK,
          "ple init header failed");
    memcpy(ple_blob, &ple_hdr, sizeof(ple_hdr));

    uint64_t rng = 0xCAFEBABE12345678ULL;
    double sig_e = 0.0, err_e = 0.0;
    float row0_ref[128];
    for (uint64_t r = 0ULL; r < n_rows; ++r) {
        float row[128];
        for (uint32_t c = 0u; c < dim; ++c) {
            if (r == 0ULL) {
                row[c] = 0.0f; /* exact zero row test */
            } else {
                float acc = 0.0f;
                for (int k = 0; k < 6; ++k) {
                    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                    acc += ((float)((rng >> 40u) & 0xFFFFFFu) / 16777216.0f) - 0.5f;
                }
                row[c] = acc * 0.35f;
            }
        }
        if (r == 1ULL) memcpy(row0_ref, row, sizeof(row0_ref));
        uint8_t *dst = ple_blob + 64u + (size_t)r * (size_t)stride;
        CHECK(sioq_ple_nf4_encode_row(row, dim, dst) == SIOQ_OK, "ple nf4 encode row failed");

        float dec[128];
        uint16_t dec_bf16[128];
        CHECK(sioq_ple_nf4_decode_row(dst, dim, dec) == SIOQ_OK, "ple nf4 decode f32 failed");
        CHECK(sioq_ple_nf4_decode_row_bf16(dst, dim, dec_bf16) == SIOQ_OK, "ple nf4 decode bf16 failed");
        if (r == 0ULL) {
            for (uint32_t c = 0u; c < dim; ++c) {
                CHECK(dec[c] == 0.0f && dec_bf16[c] == 0u, "zero row must decode to exact 0");
            }
        } else {
            for (uint32_t c = 0u; c < dim; ++c) {
                sig_e += (double)row[c] * (double)row[c];
                const double d = (double)row[c] - (double)dec[c];
                err_e += d * d;
            }
        }
    }
    const double sqnr_db = 10.0 * log10(sig_e / (err_e + 1e-18));
    CHECK(sqnr_db >= 19.5, "nf4_row PLE SQNR too low: %.2f dB", sqnr_db);

    /* Reject NaN input to encode_row */
    float bad_row[128];
    memset(bad_row, 0, sizeof(bad_row));
    bad_row[3] = NAN;
    uint8_t tmp_enc[66];
    CHECK(sioq_ple_nf4_encode_row(bad_row, dim, tmp_enc) == SIOQ_ERR_INVALID_ARG,
          "nf4_row must reject NaN");

    /* 2. Store nf4_row PLE AUX_BLOB + HI8 + HI4 in a real v0.9.1 container */
    const char *base_dir = "/tmp/sioq_v091_base_test";
    const char *ov_path  = "/tmp/sioq_v091_test.sioq-scales";
    char rm_cmd[256];
    snprintf(rm_cmd, sizeof(rm_cmd), "rm -rf %s %s", base_dir, ov_path);
    if (system(rm_cmd) != 0) {}

    const uint32_t rows = 16u, cols = 128u;
    float W[16 * 128];
    for (uint32_t i = 0u; i < rows * cols; ++i) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        W[i] = (((float)((rng >> 40u) & 0xFFFFFFu) / 16777216.0f) - 0.5f) * 0.5f;
    }

    int8_t hi8_q[16 * 128];
    uint16_t hi8_sc[16];
    CHECK(sioq_hi8_encode(W, rows, cols, SIOQ_SCALE_HI_ROW_F16, SIOQ_ROT_H128, 0x1111ULL,
                          hi8_q, hi8_sc) == SIOQ_OK, "hi8 encode failed");

    uint8_t hi4_codes[16 * 64];
    uint8_t hi4_sub[16 * 4];
    uint16_t hi4_sup[16];
    CHECK(sioq_hi4_encode(W, rows, cols, SIOQ_SCALE_HI4_ROW_U4, SIOQ_ROT_H128, 0x2222ULL,
                          true, hi4_codes, hi4_sub, hi4_sup) == SIOQ_OK, "hi4 encode failed");
    uint8_t hi4_packed_sc[sizeof(hi4_sup) + sizeof(hi4_sub)];
    memcpy(hi4_packed_sc, hi4_sup, sizeof(hi4_sup));
    memcpy(hi4_packed_sc + sizeof(hi4_sup), hi4_sub, sizeof(hi4_sub));

    sioq_writer_t *w = NULL;
    CHECK(sioq_writer_open(base_dir, SIOQ_PROFILE_P3_INT8_EXACT, (64ULL << 20), &w) == SIOQ_OK,
          "v0.9.1 writer open");
    CHECK(sioq_writer_set_layout_abi(w, SIOQ_ABI_CANONICAL, 4096u) == SIOQ_OK, "set canonical abi");

    sioq_tensor_desc_t d_hi8;
    memset(&d_hi8, 0, sizeof(d_hi8));
    strncpy(d_hi8.name, "layers.0.attn.q_proj", SIOQ_MAX_NAME_LEN - 1u);
    d_hi8.tier = SIOQ_TIER_HI8;
    d_hi8.act_mode = SIOQ_ACT_I8_ROT;
    d_hi8.rotation = SIOQ_ROT_H128;
    d_hi8.scale_mode = SIOQ_SCALE_HI_ROW_F16;
    d_hi8.rows = rows;
    d_hi8.cols = cols;
    d_hi8.num_experts = 1u;
    d_hi8.rot_seed_right = 0x1111ULL;
    CHECK(sioq_writer_add_tensor(w, &d_hi8, hi8_q, sizeof(hi8_q), hi8_sc, sizeof(hi8_sc), NULL, 0u) == SIOQ_OK,
          "add hi8 tensor");

    sioq_tensor_desc_t d_hi4;
    memset(&d_hi4, 0, sizeof(d_hi4));
    strncpy(d_hi4.name, "layers.0.mlp.gate_proj", SIOQ_MAX_NAME_LEN - 1u);
    d_hi4.tier = SIOQ_TIER_HI4;
    d_hi4.act_mode = SIOQ_ACT_I8_ROT;
    d_hi4.rotation = SIOQ_ROT_H128;
    d_hi4.scale_mode = SIOQ_SCALE_HI4_ROW_U4;
    d_hi4.rows = rows;
    d_hi4.cols = cols;
    d_hi4.num_experts = 1u;
    d_hi4.rot_seed_right = 0x2222ULL;
    d_hi4.reserved[0] = SIOQ_TFLAG_MSE_CLIPPED;
    CHECK(sioq_writer_add_tensor(w, &d_hi4, hi4_codes, sizeof(hi4_codes),
                                 hi4_packed_sc, sizeof(hi4_packed_sc), NULL, 0u) == SIOQ_OK,
          "add hi4 tensor");

    sioq_tensor_desc_t d_ple;
    memset(&d_ple, 0, sizeof(d_ple));
    strncpy(d_ple.name, "aux.ple_layer1_nf4", SIOQ_MAX_NAME_LEN - 1u);
    d_ple.tier = SIOQ_TIER_AUX_BLOB;
    sioq_desc_set_aux_meta(&d_ple, SIOQ_AUX_SUBTYPE_PLE_TABLE, 1u, SIOQ_AUX_FLAG_REQUIRED);
    sioq_desc_set_ple_enc(&d_ple, SIOQ_PLE_ENC_NF4_ROW);
    CHECK(sioq_writer_add_tensor(w, &d_ple, ple_blob, ple_blob_bytes, NULL, 0u, NULL, 0u) == SIOQ_OK,
          "add ple aux blob");

    CHECK(sioq_writer_finalize(w) == SIOQ_OK, "finalize v0.9.1 container");
    sioq_writer_close(w);

    sioq_reader_t *r = NULL;
    CHECK(sioq_reader_open(base_dir, &r) == SIOQ_OK, "open v0.9.1 container");
    CHECK(sioq_reader_verify_all(r) == SIOQ_OK, "verify v0.9.1 container");

    /* Verify PLE AUX_BLOB metadata & row lookup directly from zero-copy mmap */
    const sioq_tensor_desc_t *r_ple = sioq_reader_find_tensor(r, "aux.ple_layer1_nf4");
    CHECK(r_ple != NULL && sioq_desc_ple_enc(r_ple) == SIOQ_PLE_ENC_NF4_ROW, "ple_enc metadata lost");
    const void *ple_map = NULL;
    CHECK(sioq_reader_tensor_views(r, r_ple, &ple_map, NULL, NULL) == SIOQ_OK && ple_map != NULL,
          "ple mmap view");
    float lookup_row1[128];
    CHECK(sioq_ple_table_lookup_f32(ple_map, (size_t)r_ple->data_bytes, 1ULL, lookup_row1) == SIOQ_OK,
          "ple table lookup row 1");
    double r1_sig = 0.0, r1_err = 0.0;
    for (uint32_t c = 0u; c < dim; ++c) {
        r1_sig += (double)row0_ref[c] * (double)row0_ref[c];
        const double diff = (double)row0_ref[c] - (double)lookup_row1[c];
        r1_err += diff * diff;
    }
    CHECK(10.0 * log10(r1_sig / (r1_err + 1e-18)) >= 18.0, "ple mmap lookup row1 SQNR check");

    /* 3. Scale-Only Calibration Sidecar Overlay (.sioq-scales) */
    uint8_t base_wsha[32];
    CHECK(sioq_compute_weights_sha256(r, base_wsha) == SIOQ_OK, "compute base weights_sha256");

    /* Perturb scales slightly (simulating post-quantization KL healing) */
    uint16_t healed_hi8_sc[16];
    for (uint32_t i = 0u; i < rows; ++i) {
        healed_hi8_sc[i] = sioq_f32_to_f16(sioq_f16_to_f32(hi8_sc[i]) * 0.985f);
    }
    uint8_t healed_hi4_sc[sizeof(hi4_packed_sc)];
    memcpy(healed_hi4_sc, hi4_packed_sc, sizeof(healed_hi4_sc));
    for (uint32_t i = 0u; i < rows; ++i) {
        uint16_t h = sioq_f32_to_f16(sioq_f16_to_f32(hi4_sup[i]) * 1.015f);
        memcpy(healed_hi4_sc + (size_t)i * 2u, &h, 2u);
    }

    const uint32_t base_hi8_sc_crc = sioq_crc32c(hi8_sc, sizeof(hi8_sc), 0u);
    sioq_scale_overlay_patch_t patches[2];
    memset(patches, 0, sizeof(patches));
    patches[0].name = "layers.0.attn.q_proj";
    patches[0].expected_tier = SIOQ_TIER_HI8;
    patches[0].expected_scale_mode = SIOQ_SCALE_HI_ROW_F16;
    patches[0].scale_dtype = SIOQ_SCALE_DTYPE_FP16;
    patches[0].expected_base_scale_crc32 = base_hi8_sc_crc;
    patches[0].scales = healed_hi8_sc;
    patches[0].scale_bytes = sizeof(healed_hi8_sc);

    patches[1].name = "layers.0.mlp.gate_proj";
    patches[1].expected_tier = SIOQ_TIER_HI4;
    patches[1].expected_scale_mode = SIOQ_SCALE_HI4_ROW_U4;
    patches[1].scale_dtype = SIOQ_SCALE_DTYPE_RAW;
    patches[1].expected_base_scale_crc32 = 0u;
    patches[1].scales = healed_hi4_sc;
    patches[1].scale_bytes = sizeof(healed_hi4_sc);

    CHECK(sioq_scale_overlay_write(ov_path, base_wsha, NULL,
                                   SIOQ_SCALE_OVERLAY_FLAG_REQUIRE_BASE_CRC,
                                   patches, 2u) == SIOQ_OK, "scale overlay write failed");

    sioq_scale_overlay_t *ov = NULL;
    CHECK(sioq_scale_overlay_open(ov_path, &ov) == SIOQ_OK && ov != NULL, "scale overlay open failed");
    CHECK(sioq_scale_overlay_entry_count(ov) == 2u, "overlay entry count != 2");
    CHECK(sioq_scale_overlay_validate_against(ov, r) == SIOQ_OK, "overlay validate_against failed");

    const sioq_tensor_desc_t *r_hi8 = sioq_reader_find_tensor(r, "layers.0.attn.q_proj");
    const void *b_d = NULL, *b_s = NULL, *b_a = NULL;
    const void *h_d = NULL, *h_s = NULL, *h_a = NULL;
    CHECK(sioq_reader_tensor_views(r, r_hi8, &b_d, &b_s, &b_a) == SIOQ_OK, "base view");
    CHECK(sioq_reader_tensor_views_healed(r, ov, r_hi8, &h_d, &h_s, &h_a) == SIOQ_OK, "healed view");
    CHECK(h_d == b_d && h_a == b_a, "healed view must leave data & aux untouched");
    CHECK(h_s != b_s && memcmp(h_s, healed_hi8_sc, sizeof(healed_hi8_sc)) == 0,
          "healed view must substitute scales cleanly");
    sioq_scale_overlay_close(ov);

    /* 4. Negative fail-closed overlay checks */
    /* 4a. Wrong target_weights_sha256 -> KEY_MISMATCH */
    uint8_t wrong_sha[32];
    memcpy(wrong_sha, base_wsha, 32u);
    wrong_sha[0] ^= 0xFFu;
    CHECK(sioq_scale_overlay_write(ov_path, wrong_sha, NULL, 0u, patches, 1u) == SIOQ_OK, "write wrong-sha");
    CHECK(sioq_scale_overlay_open(ov_path, &ov) == SIOQ_OK, "open wrong-sha");
    CHECK(sioq_scale_overlay_validate_against(ov, r) == SIOQ_ERR_KEY_MISMATCH,
          "wrong weights_sha256 must fail closed with KEY_MISMATCH");
    sioq_scale_overlay_close(ov);

    /* 4b. NaN FP16 rejected at write time */
    uint16_t nan_sc[16];
    memcpy(nan_sc, healed_hi8_sc, sizeof(nan_sc));
    nan_sc[3] = 0x7E01u; /* FP16 NaN */
    sioq_scale_overlay_patch_t bad_p = patches[0];
    bad_p.scales = nan_sc;
    CHECK(sioq_scale_overlay_write(ov_path, base_wsha, NULL, 0u, &bad_p, 1u) == SIOQ_ERR_INVALID_ARG,
          "NaN FP16 scale must be rejected");

    /* 4c. NaN smuggled into HI4 leading FP16 super-scale under RAW dtype rejected by validate_against */
    uint8_t bad_hi4_sc[sizeof(healed_hi4_sc)];
    memcpy(bad_hi4_sc, healed_hi4_sc, sizeof(bad_hi4_sc));
    bad_hi4_sc[0] = 0x01u;
    bad_hi4_sc[1] = 0x7Eu; /* FP16 NaN in super-scale[0] */
    sioq_scale_overlay_patch_t bad_hi4_p = patches[1];
    bad_hi4_p.scales = bad_hi4_sc;
    CHECK(sioq_scale_overlay_write(ov_path, base_wsha, NULL, 0u, &bad_hi4_p, 1u) == SIOQ_OK, "write raw hi4");
    CHECK(sioq_scale_overlay_open(ov_path, &ov) == SIOQ_OK, "open raw hi4");
    CHECK(sioq_scale_overlay_validate_against(ov, r) == SIOQ_ERR_INVALID_ARG,
          "NaN in HI4 super-scale must fail closed during validate_against");
    sioq_scale_overlay_close(ov);

    /* 4d. Wrong expected_base_scale_crc32 -> BAD_CRC */
    sioq_scale_overlay_patch_t bad_crc_p = patches[0];
    bad_crc_p.expected_base_scale_crc32 = base_hi8_sc_crc ^ 1u;
    CHECK(sioq_scale_overlay_write(ov_path, base_wsha, NULL, 0u, &bad_crc_p, 1u) == SIOQ_OK, "write bad-base-crc");
    CHECK(sioq_scale_overlay_open(ov_path, &ov) == SIOQ_OK, "open bad-base-crc");
    CHECK(sioq_scale_overlay_validate_against(ov, r) == SIOQ_ERR_BAD_CRC,
          "base scale CRC mismatch must fail closed");
    sioq_scale_overlay_close(ov);

    /* 4e. Finite checks across BF16, FP32, E4M3, UE8M0 */
    const uint16_t inf_bf16[2] = { 0x3F80u, 0x7F80u };
    const float inf_f32[2] = { 1.0f, INFINITY };
    const uint8_t nan_e4m3[2] = { 0x38u, 0xFFu };
    const uint8_t nan_ue8m0[2] = { 0x7Fu, 0xFFu };
    CHECK(!sioq_scale_buffer_is_finite(SIOQ_SCALE_DTYPE_BF16, inf_bf16, sizeof(inf_bf16)), "BF16 Inf");
    CHECK(!sioq_scale_buffer_is_finite(SIOQ_SCALE_DTYPE_FP32, inf_f32, sizeof(inf_f32)), "FP32 Inf");
    CHECK(!sioq_scale_buffer_is_finite(SIOQ_SCALE_DTYPE_E4M3, nan_e4m3, sizeof(nan_e4m3)), "E4M3 NaN");
    CHECK(!sioq_scale_buffer_is_finite(SIOQ_SCALE_DTYPE_UE8M0, nan_ue8m0, sizeof(nan_ue8m0)), "UE8M0 NaN");

    sioq_reader_close(r);
    free(ple_blob);
    if (system(rm_cmd) != 0) {}

    printf("[PASS] v0.9.1 nf4_row Host PLE (66 B/row, %.2f dB SQNR) + .sioq-scales Scale-Only Overlay (fail-closed)\n",
           sqnr_db);
}

static void test_v096_w4_container_integrity(void) {
    char root_dir[256];
    snprintf(root_dir, sizeof(root_dir), "/tmp/sioq_v096_w4_%lu", (unsigned long)getpid());
    char rm_cmd[320];
    snprintf(rm_cmd, sizeof(rm_cmd), "rm -rf %s", root_dir);
    if (system(rm_cmd) != 0) {}

    char d_canon[300], d_sm12x[300], d_back[300], d_badflag[300], ov_path[300];
    snprintf(d_canon, sizeof(d_canon), "%s/canon", root_dir);
    snprintf(d_sm12x, sizeof(d_sm12x), "%s/sm12x", root_dir);
    snprintf(d_back,  sizeof(d_back),  "%s/back",  root_dir);
    snprintf(d_badflag, sizeof(d_badflag), "%s/badflag", root_dir);
    snprintf(ov_path, sizeof(ov_path), "%s/fp6.sioq-scales", root_dir);
    mkdir(root_dir, 0755);
    mkdir(d_canon, 0755);
    mkdir(d_sm12x, 0755);
    mkdir(d_back, 0755);
    mkdir(d_badflag, 0755);

    const uint32_t R = 32u, C = 128u;
    const size_t fp6_cb = (size_t)R * (size_t)(C >> 2u) * 3u;
    const size_t fp6_sb = (size_t)R * (size_t)(C >> 5u);
    uint8_t fp6_codes[32u * 96u];
    uint8_t fp6_scales[32u * 4u];
    uint8_t fp6_scales_healed[32u * 4u];
    uint64_t rng = 0x51090964ULL;
    for (size_t i = 0; i < fp6_cb; ++i) fp6_codes[i] = (uint8_t)(xorshift64(&rng) & 0xFFu);
    for (size_t i = 0; i < fp6_sb; ++i) {
        fp6_scales[i] = (uint8_t)(120u + (i & 15u));
        fp6_scales_healed[i] = (uint8_t)(121u + (i & 15u));
    }

    /* 1. Direct bijective unit check of sioq_fp6_pack_split_4_2 / unpack_split_4_2 */
    uint8_t split_buf[32u * 96u], round_buf[32u * 96u];
    CHECK(sioq_fp6_pack_split_4_2(fp6_codes, R, C, split_buf) == SIOQ_OK, "fp6 split pack");
    CHECK(sioq_fp6_unpack_split_4_2(split_buf, R, C, round_buf) == SIOQ_OK, "fp6 split unpack");
    CHECK(memcmp(fp6_codes, round_buf, fp6_cb) == 0, "fp6 4+2 split-plane must be 100%% bijective");
    CHECK(memcmp(fp6_codes, split_buf, fp6_cb) != 0, "fp6 4+2 split-plane must actually permute payload");

    /* 2. Write canonical container with FP6_E2M3 tensor, repack CANONICAL -> sm12x -> CANONICAL */
    sioq_writer_t *w = NULL;
    CHECK(sioq_writer_open(d_canon, SIOQ_PROFILE_P3_INT8_EXACT, 4ULL << 20, &w) == SIOQ_OK, "open canon fp6");
    CHECK(sioq_writer_set_layout_abi(w, SIOQ_ABI_CANONICAL, 0u) == SIOQ_OK, "set canon abi");
    CHECK(sioq_writer_set_flags(w, SIOQ_HDR_FLAG_CANONICAL | SIOQ_HDR_FLAG_ZERO_ULP) == SIOQ_OK, "set flags");
    sioq_tensor_desc_t td;
    memset(&td, 0, sizeof(td));
    snprintf(td.name, sizeof(td.name), "layers.0.attn.q_proj");
    td.tier = SIOQ_TIER_FP6_E2M3;
    td.act_mode = SIOQ_ACT_BF16;
    td.rotation = SIOQ_ROT_NONE;
    td.scale_mode = SIOQ_SCALE_UE8M0_RAW;
    td.rate_q4 = 25u;
    td.rows = R; td.cols = C; td.num_experts = 1u; td.split_k_groups = 1u;
    CHECK(sioq_writer_add_tensor(w, &td, fp6_codes, fp6_cb, fp6_scales, fp6_sb, NULL, 0u) == SIOQ_OK, "add fp6");
    CHECK(sioq_writer_finalize(w) == SIOQ_OK, "fin canon fp6");
    sioq_writer_close(w);

    CHECK(sioq_repack_abi(d_canon, d_sm12x, SIOQ_ABI_NV_SM12X, 0u, 4ULL << 20) == SIOQ_OK, "repack -> sm12x");
    CHECK(sioq_repack_abi(d_sm12x, d_back,  SIOQ_ABI_CANONICAL, 0u, 4ULL << 20) == SIOQ_OK, "repack -> canon");

    sioq_reader_t *rc = NULL, *rs = NULL, *rb = NULL;
    CHECK(sioq_reader_open(d_canon, &rc) == SIOQ_OK, "open rc");
    CHECK(sioq_reader_open(d_sm12x, &rs) == SIOQ_OK, "open rs");
    CHECK(sioq_reader_open(d_back,  &rb) == SIOQ_OK, "open rb");

    CHECK((sioq_reader_abi_flags(rs) & SIOQ_ABI_FLAG_FP6_SPLIT_4_2) != 0u, "sm12x must set FP6_SPLIT_4_2");
    CHECK((sioq_reader_abi_flags(rb) & SIOQ_ABI_FLAG_FP6_SPLIT_4_2) == 0u, "canonical must clear FP6_SPLIT_4_2");

    uint8_t sha_c[32], sha_s[32], sha_b[32];
    CHECK(sioq_compute_weights_sha256(rc, sha_c) == SIOQ_OK, "sha rc");
    CHECK(sioq_compute_weights_sha256(rs, sha_s) == SIOQ_OK, "sha rs");
    CHECK(sioq_compute_weights_sha256(rb, sha_b) == SIOQ_OK, "sha rb");
    CHECK(memcmp(sha_c, sha_s, 32u) == 0, "weights_sha256 MUST be identical across FP6_SPLIT_4_2 repack!");
    CHECK(memcmp(sha_c, sha_b, 32u) == 0, "weights_sha256 MUST survive sm12x -> canonical roundtrip!");

    const sioq_tensor_desc_t *dc = sioq_reader_find_tensor(rc, "layers.0.attn.q_proj");
    const sioq_tensor_desc_t *ds = sioq_reader_find_tensor(rs, "layers.0.attn.q_proj");
    const sioq_tensor_desc_t *db = sioq_reader_find_tensor(rb, "layers.0.attn.q_proj");
    const void *vc_d = NULL, *vc_s = NULL, *vs_d = NULL, *vs_s = NULL, *vb_d = NULL, *vb_s = NULL;
    CHECK(sioq_reader_tensor_views(rc, dc, &vc_d, &vc_s, NULL) == SIOQ_OK, "vc");
    CHECK(sioq_reader_tensor_views(rs, ds, &vs_d, &vs_s, NULL) == SIOQ_OK, "vs");
    CHECK(sioq_reader_tensor_views(rb, db, &vb_d, &vb_s, NULL) == SIOQ_OK, "vb");
    CHECK(memcmp(vc_d, vb_d, fp6_cb) == 0, "CANONICAL -> sm12x -> CANONICAL must be 0-byte diff!");
    CHECK(memcmp(vc_s, vs_s, fp6_sb) == 0, "scales must remain 100%% canonical across sm12x repack!");

    /* 3. .sioq-scales overlay pinned to canonical weights_sha256 works on BOTH canonical and sm12x! */
    sioq_scale_overlay_patch_t patch;
    memset(&patch, 0, sizeof(patch));
    patch.name = "layers.0.attn.q_proj";
    patch.expected_tier = SIOQ_TIER_FP6_E2M3;
    patch.expected_scale_mode = SIOQ_SCALE_UE8M0_RAW;
    patch.scale_dtype = SIOQ_SCALE_DTYPE_UE8M0;
    patch.expected_base_scale_crc32 = sioq_crc32c(fp6_scales, fp6_sb, 0u);
    patch.scales = fp6_scales_healed;
    patch.scale_bytes = fp6_sb;
    CHECK(sioq_scale_overlay_write(ov_path, sha_c, NULL, SIOQ_SCALE_OVERLAY_FLAG_REQUIRE_BASE_CRC, &patch, 1u) == SIOQ_OK,
          "write fp6 overlay");
    sioq_scale_overlay_t *ov = NULL;
    CHECK(sioq_scale_overlay_open(ov_path, &ov) == SIOQ_OK, "open fp6 overlay");
    CHECK(sioq_scale_overlay_validate_against(ov, rc) == SIOQ_OK, "overlay valid on CANONICAL");
    CHECK(sioq_scale_overlay_validate_against(ov, rs) == SIOQ_OK, "overlay valid on sm12x(FP6_SPLIT_4_2)");
    sioq_scale_overlay_close(ov);

    sioq_reader_close(rc);
    sioq_reader_close(rs);
    sioq_reader_close(rb);

    /* 4. Negative CI test: unknown abi_flags bit fails closed with SIOQ_ERR_UNSUPPORTED */
    sioq_writer_t *wb = NULL;
    CHECK(sioq_writer_open(d_badflag, SIOQ_PROFILE_P3_INT8_EXACT, 4ULL << 20, &wb) == SIOQ_OK, "open badflag");
    CHECK(sioq_writer_set_layout_abi(wb, SIOQ_ABI_CANONICAL, 0u) == SIOQ_OK, "set abi");
    CHECK(sioq_writer_set_tile_geometry(wb, 0u, 0u, 0u, (uint16_t)(1u << 15)) == SIOQ_OK, "set unknown abi_flag");
    CHECK(sioq_writer_add_tensor(wb, &td, fp6_codes, fp6_cb, fp6_scales, fp6_sb, NULL, 0u) == SIOQ_OK, "add badflag");
    CHECK(sioq_writer_finalize(wb) == SIOQ_OK, "fin badflag");
    sioq_writer_close(wb);
    sioq_reader_t *rbad = NULL;
    CHECK(sioq_reader_open(d_badflag, &rbad) == SIOQ_ERR_UNSUPPORTED,
          "unknown abi_flags bit must fail closed with SIOQ_ERR_UNSUPPORTED");

    /* 5. Negative CI test: tampering 1 byte in sm12x FP6 payload fails verify_all AND changes weights_sha256 */
    char shard_p[340];
    snprintf(shard_p, sizeof(shard_p), "%s/model-00000.sioq", d_sm12x);
    FILE *fp = fopen(shard_p, "r+b");
    CHECK(fp != NULL, "open sm12x shard for tamper test");
    if (fp) {
        CHECK(fseek(fp, 4096L, SEEK_SET) == 0, "seek payload");
        int b0 = fgetc(fp);
        CHECK(b0 >= 0, "read byte");
        CHECK(fseek(fp, 4096L, SEEK_SET) == 0, "seek back");
        fputc((b0 ^ 0x01) & 0xFF, fp);
        fclose(fp);
    }
    sioq_reader_t *rtamp = NULL;
    CHECK(sioq_reader_open(d_sm12x, &rtamp) == SIOQ_OK, "open tampered sm12x");
    CHECK(sioq_reader_verify_all(rtamp) == SIOQ_ERR_BAD_CRC, "tampered shard must fail CRC32C");
    uint8_t sha_tamp[32];
    CHECK(sioq_compute_weights_sha256(rtamp, sha_tamp) == SIOQ_OK, "sha tampered");
    CHECK(memcmp(sha_tamp, sha_c, 32u) != 0, "tampered payload must change weights_sha256");
    sioq_reader_close(rtamp);

    if (system(rm_cmd) != 0) {}
    printf("[PASS] v0.9.6 W4 integrity: FP6_SPLIT_4_2 0-byte roundtrip, canonical weights_sha256, .sioq-scales, fail-closed abi_flags & tamper check\n");
}

static void test_v096_hardening_reader_bounds(void) {
    char root_dir[256];
    snprintf(root_dir, sizeof(root_dir), "/tmp/sioq_v096_w4_bounds_%lu", (unsigned long)getpid());
    char rm_cmd[320];
    snprintf(rm_cmd, sizeof(rm_cmd), "rm -rf %s", root_dir);
    if (system(rm_cmd) != 0) {}
    mkdir(root_dir, 0755);

    const uint32_t R = 16u, C = 128u;
    int8_t w_buf[16u * 128u] = {0};
    uint16_t s_ok[16u];
    for (uint32_t i = 0u; i < R; ++i) s_ok[i] = 0x3C00u;

    /* 1. Truncated HI8 HI_ROW_F16 scale_bytes (needs R*2 = 32B, supply 30B) -> INVALID_ARG */
    {
        char d[300];
        snprintf(d, sizeof(d), "%s/trunc_row", root_dir);
        mkdir(d, 0755);
        sioq_writer_t *w = NULL;
        CHECK(sioq_writer_open(d, SIOQ_PROFILE_P3_INT8_EXACT, 4ULL << 20, &w) == SIOQ_OK, "w trunc_row");
        sioq_tensor_desc_t td;
        memset(&td, 0, sizeof(td));
        snprintf(td.name, sizeof(td.name), "layers.0.attn.q_proj");
        td.tier = SIOQ_TIER_HI8; td.act_mode = SIOQ_ACT_I8_ROT; td.rotation = SIOQ_ROT_H128;
        td.scale_mode = SIOQ_SCALE_HI_ROW_F16; td.rate_q4 = 32u;
        td.rows = R; td.cols = C; td.num_experts = 1u;
        CHECK(sioq_writer_add_tensor(w, &td, w_buf, sizeof(w_buf), s_ok, (size_t)R * 2u - 2u, NULL, 0u) == SIOQ_OK, "add trunc_row");
        CHECK(sioq_writer_finalize(w) == SIOQ_OK, "fin trunc_row");
        sioq_writer_close(w);
        sioq_reader_t *r = NULL;
        CHECK(sioq_reader_open(d, &r) == SIOQ_ERR_INVALID_ARG, "HI8 truncated ROW_F16 scale_bytes must fail closed");
    }

    /* 2. Truncated HI8 HI_G128_F16 scale_bytes (C=256 -> needs 16*2*2 = 64B, supply 32B) -> INVALID_ARG */
    {
        char d[300];
        snprintf(d, sizeof(d), "%s/trunc_g128", root_dir);
        mkdir(d, 0755);
        int8_t w2[16u * 256u] = {0};
        sioq_writer_t *w = NULL;
        CHECK(sioq_writer_open(d, SIOQ_PROFILE_P3_INT8_EXACT, 4ULL << 20, &w) == SIOQ_OK, "w trunc_g128");
        sioq_tensor_desc_t td;
        memset(&td, 0, sizeof(td));
        snprintf(td.name, sizeof(td.name), "layers.0.attn.k_proj");
        td.tier = SIOQ_TIER_HI8; td.act_mode = SIOQ_ACT_I8_ROT; td.rotation = SIOQ_ROT_H128;
        td.scale_mode = SIOQ_SCALE_HI_G128_F16; td.rate_q4 = 32u;
        td.rows = R; td.cols = 256u; td.num_experts = 1u;
        CHECK(sioq_writer_add_tensor(w, &td, w2, sizeof(w2), s_ok, sizeof(s_ok), NULL, 0u) == SIOQ_OK, "add trunc_g128");
        CHECK(sioq_writer_finalize(w) == SIOQ_OK, "fin trunc_g128");
        sioq_writer_close(w);
        sioq_reader_t *r = NULL;
        CHECK(sioq_reader_open(d, &r) == SIOQ_ERR_INVALID_ARG, "HI8 truncated G128_F16 scale_bytes must fail closed");
    }

    /* 3. Non-128-aligned cols (cols=64) on HI8 HI_ROW_F16 -> INVALID_ARG */
    {
        char d[300];
        snprintf(d, sizeof(d), "%s/unaligned_cols", root_dir);
        mkdir(d, 0755);
        sioq_writer_t *w = NULL;
        CHECK(sioq_writer_open(d, SIOQ_PROFILE_P3_INT8_EXACT, 4ULL << 20, &w) == SIOQ_OK, "w unaligned");
        sioq_tensor_desc_t td;
        memset(&td, 0, sizeof(td));
        snprintf(td.name, sizeof(td.name), "layers.0.attn.v_proj");
        td.tier = SIOQ_TIER_HI8; td.act_mode = SIOQ_ACT_I8_ROT; td.rotation = SIOQ_ROT_H128;
        td.scale_mode = SIOQ_SCALE_HI_ROW_F16; td.rate_q4 = 32u;
        td.rows = R; td.cols = 64u; td.num_experts = 1u;
        CHECK(sioq_writer_add_tensor(w, &td, w_buf, (size_t)R * 64u, s_ok, sizeof(s_ok), NULL, 0u) == SIOQ_OK, "add unaligned");
        CHECK(sioq_writer_finalize(w) == SIOQ_OK, "fin unaligned");
        sioq_writer_close(w);
        sioq_reader_t *r = NULL;
        CHECK(sioq_reader_open(d, &r) == SIOQ_ERR_INVALID_ARG, "HI8 non-128-aligned cols must fail closed");
    }

    /* 4. Unsupported scale_mode (TILE128_FP16) on HI8 -> UNSUPPORTED */
    {
        char d[300];
        snprintf(d, sizeof(d), "%s/bad_sm", root_dir);
        mkdir(d, 0755);
        sioq_writer_t *w = NULL;
        CHECK(sioq_writer_open(d, SIOQ_PROFILE_P3_INT8_EXACT, 4ULL << 20, &w) == SIOQ_OK, "w bad_sm");
        sioq_tensor_desc_t td;
        memset(&td, 0, sizeof(td));
        snprintf(td.name, sizeof(td.name), "layers.0.attn.o_proj");
        td.tier = SIOQ_TIER_HI8; td.act_mode = SIOQ_ACT_I8_ROT; td.rotation = SIOQ_ROT_H128;
        td.scale_mode = SIOQ_SCALE_TILE128_FP16; td.rate_q4 = 32u;
        td.rows = R; td.cols = C; td.num_experts = 1u;
        CHECK(sioq_writer_add_tensor(w, &td, w_buf, sizeof(w_buf), s_ok, sizeof(s_ok), NULL, 0u) == SIOQ_OK, "add bad_sm");
        CHECK(sioq_writer_finalize(w) == SIOQ_OK, "fin bad_sm");
        sioq_writer_close(w);
        sioq_reader_t *r = NULL;
        CHECK(sioq_reader_open(d, &r) == SIOQ_ERR_UNSUPPORTED, "HI8 unsupported scale_mode must fail closed");
    }

    if (system(rm_cmd) != 0) {}
    printf("[PASS] v0.9.6 Reader Hardening (W4, W5): HI8 truncated scale_bytes, non-128 cols & invalid scale_mode rejected fail-closed\n");
}

int main(void) {
    printf("=== SIOQ v0.9.6 Unified Quantization & Cross-ABI Repack Unit Tests ===\n");
    test_sha256_nist_vectors();
    test_pop25_codebook_and_trellis();
    test_hi8_hi6_hi4_and_hwide();
    test_v09_canonical_weights_sha256_and_repack();
    test_vulkan_host_profiles_and_staging();
    test_v091_nf4_ple_and_scale_overlay();
    test_v096_w4_container_integrity();
    test_v096_hardening_reader_bounds();
    if (g_failures == 0) {
        printf("=== ALL SIOQ v0.9.6 UNIFIED TESTS PASSED ===\n");
        return 0;
    }
    fprintf(stderr, "FAILED with %d errors\n", g_failures);
    return 1;
}
