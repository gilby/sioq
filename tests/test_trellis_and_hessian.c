#include "sioq_trellis.h"
#include "sioq_math.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Deterministic PRNG (xoshiro/splitmix64 + Box-Muller Gaussian) */
static uint64_t rng_next(uint64_t *st) {
    uint64_t z = (*st += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static double rng_uniform(uint64_t *st) {
    return ((double)(rng_next(st) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}

static float rng_normal(uint64_t *st) {
    double u1 = rng_uniform(st);
    double u2 = rng_uniform(st);
    return (float)(sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * u2));
}

static double wall_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

#define CHECK(cond, msg, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        exit(1); \
    } \
} while (0)

static const sioq_rate_q4_t ALL_RATES[11] = {
    SIOQ_RATE_150, SIOQ_RATE_175,
    SIOQ_RATE_200, SIOQ_RATE_225, SIOQ_RATE_250, SIOQ_RATE_275,
    SIOQ_RATE_300, SIOQ_RATE_325, SIOQ_RATE_350, SIOQ_RATE_400,
    SIOQ_RATE_500
};

static const double ALL_BPW[11] = {
    1.50, 1.75, 2.00, 2.25, 2.50, 2.75, 3.00, 3.25, 3.50, 4.00, 5.00
};

static void test_rate_patterns(void) {
    printf("[1/5] Testing quarter-step rate patterns (all 11 v0.6 rates 1.50..5.00 bpw)...\n");
    static const uint8_t expected[11][4] = {
        {1,2,1,2}, {1,2,2,2},
        {2,2,2,2}, {2,2,2,3}, {2,3,2,3}, {2,3,3,3},
        {3,3,3,3}, {3,3,3,4}, {3,4,3,4}, {4,4,4,4},
        {5,5,5,5}
    };
    for (int i = 0; i < 11; i++) {
        uint8_t pat[4] = {0,0,0,0};
        sioq_rate_pattern(ALL_RATES[i], pat);
        uint32_t sum = 0;
        for (int j = 0; j < 4; j++) {
            CHECK(pat[j] == expected[i][j], "rate %d pat[%d]=%u != %u",
                  (int)ALL_RATES[i], j, pat[j], expected[i][j]);
            sum += pat[j];
        }
        CHECK(sum == (uint32_t)ALL_RATES[i], "sum(pat)=%u != rate_q4=%u", sum, (uint32_t)ALL_RATES[i]);
    }
    printf("  PASS: All 11 quarter-step rate patterns verified.\n");
}

/* Measure SNR across a bank of Gaussian 128-vectors with scale search */
static double eval_rate_snr(sioq_rate_q4_t rate_q4, uint16_t state_bits,
                            bool open_chain, sioq_codebook_t cb,
                            const float *lut, const float *vecs, uint32_t n_vecs,
                            double *out_mse) {
    sioq_trellis_cfg_t cfg = {
        .rate_q4        = rate_q4,
        .state_bits     = state_bits,
        .codebook       = cb,
        .open_chain     = open_chain,
        .max_closures   = 3u,
        .scale_override = 0.0f
    };

    /* Pick best scale among a small grid on the first 4 vectors for clean evaluation */
    static const float scale_grid[5] = { 0.92f, 0.98f, 1.04f, 1.10f, 1.18f };
    float best_scale = 1.0f;
    double best_probe_err = 1e300;
    uint32_t words[20];
    float dec[128], dec2[128];

    sioq_trellis_cfg_t probe_cfg = cfg;
    probe_cfg.open_chain = true;

    for (int si = 0; si < 5; si++) {
        float sc = scale_grid[si];
        double perr = 0.0;
        uint32_t np = (n_vecs < 4u) ? n_vecs : 4u;
        for (uint32_t v = 0; v < np; v++) {
            uint16_t seed = 0;
            bool closed = false;
            CHECK(sioq_trellis_encode_128(vecs + (size_t)v * 128u, &probe_cfg, lut, sc,
                                          words, &seed, &closed) == SIOQ_OK, "probe encode failed");
            CHECK(sioq_trellis_decode_128(words, seed, &probe_cfg, lut, sc, dec) == SIOQ_OK, "probe decode failed");
            for (int c = 0; c < 128; c++) {
                double d = (double)vecs[(size_t)v * 128u + c] - (double)dec[c];
                perr += d * d;
            }
        }
        if (perr < best_probe_err) {
            best_probe_err = perr;
            best_scale = sc;
        }
    }

    double sig = 0.0, err = 0.0;
    for (uint32_t v = 0; v < n_vecs; v++) {
        const float *w = vecs + (size_t)v * 128u;
        uint16_t seed = 0;
        bool closed = false;
        CHECK(sioq_trellis_encode_128(w, &cfg, lut, best_scale, words, &seed, &closed) == SIOQ_OK,
              "encode_128 failed");
        CHECK(closed, "ring failed to close (rate=%d, bits=%u, open=%d)",
              (int)rate_q4, state_bits, (int)open_chain);

        CHECK(sioq_trellis_decode_128(words, seed, &cfg, lut, best_scale, dec) == SIOQ_OK,
              "decode_128 failed");

        if (!open_chain) {
            /* Verify 0-byte seed overhead: passing garbage init_state must yield BIT-EXACT output */
            CHECK(sioq_trellis_decode_128(words, 0xBEEFu, &cfg, lut, best_scale, dec2) == SIOQ_OK,
                  "decode_128 garbage seed failed");
            CHECK(memcmp(dec, dec2, sizeof(dec)) == 0,
                  "closed ring128 decode depended on init_state!");
        }

        for (int c = 0; c < 128; c++) {
            double x = (double)w[c];
            double d = x - (double)dec[c];
            sig += x * x;
            err += d * d;
        }
    }
    if (out_mse) *out_mse = err / ((double)n_vecs * 128.0);
    return 10.0 * log10(sig / err);
}

static void test_all_rates_and_topologies(void) {
    printf("[2/5] Testing all 11 rates (1.50..5.00 bpw) at 12-bit & 16-bit (ring128 & open_chain)...\n");

    const uint32_t n_vecs = 64u;
    float *vecs = (float *)malloc((size_t)n_vecs * 128u * sizeof(float));
    float *lut12 = (float *)malloc(4096u * sizeof(float));
    float *lut16 = (float *)malloc(65536u * sizeof(float));
    CHECK(vecs && lut12 && lut16, "OOM");

    uint64_t rng = 0x123456789ABCDEF0ULL;
    for (uint32_t i = 0; i < n_vecs * 128u; i++) {
        vecs[i] = rng_normal(&rng);
    }

    sioq_codebook_fill_lut12(SIOQ_CB_EXL3_HASH16, lut12);
    sioq_codebook_fill_lut16(SIOQ_CB_EXL3_HASH16, lut16);

    double snr12_open[11], snr12_ring[11], snr16_open[11], snr16_ring[11];
    double mse16_ring[11];

    double t0 = wall_sec();
    printf("  Rate   | 12b open | 12b ring | 16b open | 16b ring | ring-open gap\n");
    printf("  -------+----------+----------+----------+----------+--------------\n");
    for (int i = 0; i < 11; i++) {
        double m = 0.0;
        /* Use 8 vecs for 16-bit 5.00 bpw (k=5, 32 branches x 65536 states) to keep ASan runtime fast */
        uint32_t nv16 = (ALL_RATES[i] == SIOQ_RATE_500) ? 8u : n_vecs;
        snr12_open[i] = eval_rate_snr(ALL_RATES[i], 12u, true,  SIOQ_CB_EXL3_HASH16, lut12, vecs, n_vecs, &m);
        snr12_ring[i] = eval_rate_snr(ALL_RATES[i], 12u, false, SIOQ_CB_EXL3_HASH16, lut12, vecs, n_vecs, &m);
        snr16_open[i] = eval_rate_snr(ALL_RATES[i], 16u, true,  SIOQ_CB_EXL3_HASH16, lut16, vecs, nv16, &m);
        snr16_ring[i] = eval_rate_snr(ALL_RATES[i], 16u, false, SIOQ_CB_EXL3_HASH16, lut16, vecs, nv16, &mse16_ring[i]);
        printf("  %.2f b | %6.2f dB | %6.2f dB | %6.2f dB | %6.2f dB | %+6.3f dB\n",
               ALL_BPW[i], snr12_open[i], snr12_ring[i], snr16_open[i], snr16_ring[i],
               snr16_ring[i] - snr16_open[i]);
    }
    printf("  Elapsed for all 44 configs: %.2f s\n", wall_sec() - t0);

    /* Assert 16-bit ring128 SNR benchmarks across full 1.50..5.00 bpw range */
    CHECK(snr16_ring[0]  >=  7.5, "16b ring128 @ 1.50b SNR %.2f < 7.5 dB",  snr16_ring[0]);
    CHECK(snr16_ring[2]  >= 11.2, "16b ring128 @ 2.00b SNR %.2f < 11.2 dB", snr16_ring[2]);
    CHECK(snr16_ring[6]  >= 17.1, "16b ring128 @ 3.00b SNR %.2f < 17.1 dB", snr16_ring[6]);
    CHECK(snr16_ring[9]  >= 22.9, "16b ring128 @ 4.00b SNR %.2f < 22.9 dB", snr16_ring[9]);
    CHECK(snr16_ring[10] >= 27.5, "16b ring128 @ 5.00b SNR %.2f < 27.5 dB", snr16_ring[10]);

    /* Verify strict monotonicity with rate */
    for (int i = 1; i < 11; i++) {
        CHECK(snr12_ring[i] > snr12_ring[i - 1], "12b ring not monotonic at idx %d", i);
        CHECK(snr16_ring[i] > snr16_ring[i - 1], "16b ring not monotonic at idx %d", i);
    }

    /* Verify intra-chain 2.50 bpw ({2,3,2,3}) beats 50/50 group-mix of 2.00b + 3.00b */
    double sig_var = 0.0;
    for (uint32_t i = 0; i < n_vecs * 128u; i++) sig_var += (double)vecs[i] * (double)vecs[i];
    sig_var /= (double)(n_vecs * 128u);
    double group_mix_mse_250 = 0.5 * mse16_ring[2] + 0.5 * mse16_ring[6];
    double group_mix_snr_250 = 10.0 * log10(sig_var / group_mix_mse_250);
    double gain_250 = snr16_ring[4] - group_mix_snr_250;
    printf("  Intra-chain 2.50b vs 50/50 group-mix(2b+3b): %.2f dB vs %.2f dB (gain %+.2f dB)\n",
           snr16_ring[4], group_mix_snr_250, gain_250);
    CHECK(gain_250 > 0.30, "Intra-chain 2.50b gain %.2f dB <= 0.30 dB", gain_250);

    /* Quick sanity test of EXLR8-E4M3 codebook */
    sioq_codebook_fill_lut12(SIOQ_CB_EXLR8_E4M3_HASH16, lut12);
    double m_e4m3 = 0.0;
    double snr_e4m3 = eval_rate_snr(SIOQ_RATE_300, 12u, false, SIOQ_CB_EXLR8_E4M3_HASH16,
                                    lut12, vecs, 16u, &m_e4m3);
    printf("  EXLR8-E4M3 12b ring128 @ 3.00b SNR: %.2f dB\n", snr_e4m3);
    CHECK(snr_e4m3 >= 15.5, "EXLR8-E4M3 12b @ 3.00b SNR %.2f < 15.5 dB", snr_e4m3);

    free(vecs);
    free(lut12);
    free(lut16);
    printf("  PASS: All 11 rates, 12b/16b, ring128/open_chain, and intra-chain gain verified.\n");
}

static void test_heavy_tailed_matrix_roundtrip(void) {
    printf("[3/5] Testing 256x512 heavy-tailed outlier matrix (kurtosis > 30) @ 3.00 bpw...\n");
    const uint32_t rows = 256u, cols = 512u;
    const size_t n = (size_t)rows * cols;

    float *W = (float *)malloc(n * sizeof(float));
    float *W_rot_check = (float *)malloc(n * sizeof(float));
    float *W_hat = (float *)malloc(n * sizeof(float));
    CHECK(W && W_rot_check && W_hat, "OOM");

    uint64_t rng = 0xCAFEBABE00112233ULL;
    for (size_t i = 0; i < n; i++) {
        float x = rng_normal(&rng);
        /* Inject 0.5% heavy-tailed channel/element outliers (12x sigma) -> excess kurtosis >> 30 */
        if (rng_uniform(&rng) < 0.005) {
            x *= 12.0f;
        }
        W[i] = x * 0.05f;
    }

    double raw_kurt = sioq_excess_kurtosis(W, n);
    CHECK(raw_kurt > 30.0, "expected raw excess kurtosis > 30, got %.2f", raw_kurt);

    /* Check kurtosis after 2D FWHT-128 */
    const uint64_t seed_l = 0xA1B2C3D4E5F60718ULL;
    const uint64_t seed_r = 0x9988776655443322ULL;
    float sL[256], sR[512];
    sioq_gen_signs(seed_l, rows, sL);
    sioq_gen_signs(seed_r, cols, sR);
    float tile[128 * 128];
    for (uint32_t tr = 0; tr < rows / 128u; tr++) {
        for (uint32_t tc = 0; tc < cols / 128u; tc++) {
            for (uint32_t r = 0; r < 128u; r++) {
                memcpy(tile + (size_t)r * 128u, W + (size_t)(tr * 128u + r) * cols + tc * 128u, 128u * sizeof(float));
            }
            sioq_fwht128_2d_forward(tile, sL + tr * 128u, sR + tc * 128u);
            for (uint32_t r = 0; r < 128u; r++) {
                memcpy(W_rot_check + (size_t)(tr * 128u + r) * cols + tc * 128u, tile + (size_t)r * 128u, 128u * sizeof(float));
            }
        }
    }
    double rot_kurt = sioq_excess_kurtosis(W_rot_check, n);
    printf("  Excess kurtosis: raw = %.2f -> after 2D FWHT-128 = %.3f\n", raw_kurt, rot_kurt);
    CHECK(rot_kurt < 2.0, "2D FWHT-128 failed to crush kurtosis (got %.3f)", rot_kurt);

    /* Encode & decode 16-bit ring128 @ 3.00 bpw with 1 fp16 tile scale */
    sioq_trellis_cfg_t cfg = {
        .rate_q4        = SIOQ_RATE_300,
        .state_bits     = 16u,
        .codebook       = SIOQ_CB_EXL3_HASH16,
        .open_chain     = false,
        .max_closures   = 3u,
        .scale_override = 0.0f
    };

    const size_t sg_bytes = (size_t)cfg.rate_q4 * 128u;
    const size_t striped_bytes = (size_t)(rows / 32u) * (cols / 128u) * sg_bytes;
    const size_t n_tiles = (size_t)(rows / 128u) * (cols / 128u);

    uint8_t  *striped = (uint8_t *)malloc(striped_bytes);
    uint16_t *scales  = (uint16_t *)malloc(n_tiles * sizeof(uint16_t));
    uint16_t *seeds   = (uint16_t *)malloc((size_t)rows * (cols / 128u) * sizeof(uint16_t));
    CHECK(striped && scales && seeds, "OOM");

    sioq_trellis_stats_t stats;
    double t0 = wall_sec();
    CHECK(sioq_trellis_encode_matrix(W, rows, cols, &cfg, seed_l, seed_r,
                                     striped, scales, NULL, &stats) == SIOQ_OK,
          "encode_matrix ring128 failed");
    double enc_s = wall_sec() - t0;

    CHECK(stats.closed_rings == stats.total_rings && stats.total_rings == rows * (cols / 128u),
          "not all rings closed: %u/%u", stats.closed_rings, stats.total_rings);

    CHECK(sioq_trellis_decode_matrix(striped, scales, NULL, rows, cols, &cfg,
                                     seed_l, seed_r, W_hat) == SIOQ_OK,
          "decode_matrix ring128 failed");

    double sig = 0.0, err = 0.0;
    for (size_t i = 0; i < n; i++) {
        double v = (double)W[i];
        double d = v - (double)W_hat[i];
        sig += v * v;
        err += d * d;
    }
    double dec_snr = 10.0 * log10(sig / err);
    printf("  16b ring128 @ 3.00b (256x512, 1 fp16/tile): stats SNR=%.3f dB, decoded SNR=%.3f dB (%.2f s)\n",
           stats.snr_db, dec_snr, enc_s);
    CHECK(fabs(dec_snr - stats.snr_db) < 1e-3, "stats SNR %.4f != decoded SNR %.4f", stats.snr_db, dec_snr);
    CHECK(dec_snr >= 17.0, "heavy-tailed 256x512 decoded SNR %.3f < 17.0 dB", dec_snr);

    /* Also test 12-bit open_chain matrix roundtrip */
    cfg.state_bits = 12u;
    cfg.open_chain = true;
    CHECK(sioq_trellis_encode_matrix(W, rows, cols, &cfg, seed_l, seed_r,
                                     striped, scales, seeds, &stats) == SIOQ_OK,
          "encode_matrix open_chain failed");
    CHECK(sioq_trellis_decode_matrix(striped, scales, seeds, rows, cols, &cfg,
                                     seed_l, seed_r, W_hat) == SIOQ_OK,
          "decode_matrix open_chain failed");

    sig = 0.0; err = 0.0;
    for (size_t i = 0; i < n; i++) {
        double v = (double)W[i];
        double d = v - (double)W_hat[i];
        sig += v * v;
        err += d * d;
    }
    double open_snr = 10.0 * log10(sig / err);
    printf("  12b open_seg @ 3.00b (256x512, 1 fp16/tile): stats SNR=%.3f dB, decoded SNR=%.3f dB\n",
           stats.snr_db, open_snr);
    CHECK(fabs(open_snr - stats.snr_db) < 1e-3, "open_seg stats SNR %.4f != decoded SNR %.4f", stats.snr_db, open_snr);
    CHECK(open_snr >= 16.0, "open_seg 12b @ 3.00b SNR %.3f < 16.0 dB", open_snr);

    /* Matrix encode/decode at boundary v0.6 rates: 1.50b (k=1), 1.75b (k=1), and 5.00b (k=5, 20 words) */
    {
        const sioq_rate_q4_t boundary_rates[3] = { SIOQ_RATE_150, SIOQ_RATE_175, SIOQ_RATE_500 };
        const double min_snrs[3] = { 6.5, 8.0, 25.0 };
        uint8_t *b_striped = (uint8_t *)malloc(4u * 20u * 128u);
        uint16_t b_scales[1];
        float *b_hat = (float *)malloc(128u * 128u * sizeof(float));
        CHECK(b_striped && b_hat, "OOM");
        for (int bi = 0; bi < 3; bi++) {
            sioq_trellis_cfg_t bcfg = {
                .rate_q4 = boundary_rates[bi], .state_bits = 12u,
                .codebook = SIOQ_CB_EXL3_HASH16, .open_chain = false,
                .max_closures = 3u, .scale_override = 0.0f
            };
            sioq_trellis_stats_t bstats;
            CHECK(sioq_trellis_encode_matrix(W, 128u, 128u, &bcfg, seed_l, seed_r,
                                             b_striped, b_scales, NULL, &bstats) == SIOQ_OK,
                  "boundary matrix encode failed (rate_q4=%u)", (unsigned)boundary_rates[bi]);
            CHECK(bstats.closed_rings == 128u, "boundary rate_q4=%u did not close all rings", (unsigned)boundary_rates[bi]);
            CHECK(sioq_trellis_decode_matrix(b_striped, b_scales, NULL, 128u, 128u, &bcfg,
                                             seed_l, seed_r, b_hat) == SIOQ_OK,
                  "boundary matrix decode failed (rate_q4=%u)", (unsigned)boundary_rates[bi]);
            CHECK(bstats.snr_db >= min_snrs[bi],
                  "boundary rate_q4=%u SNR %.2f < %.2f dB", (unsigned)boundary_rates[bi], bstats.snr_db, min_snrs[bi]);
        }
        free(b_striped);
        free(b_hat);
    }

    free(W); free(W_rot_check); free(W_hat);
    free(striped); free(scales); free(seeds);
    printf("  PASS: Heavy-tailed 256x512 + boundary 1.50/1.75/5.00b matrix roundtrip verified.\n");
}

static double eval_unrotated_weighted_mse(const float *W, const float *Wh,
                                          const double *H, uint32_t rows, uint32_t cols,
                                          double *out_weighted_sig) {
    double w_err = 0.0, w_sig = 0.0;
    double *eh = (double *)malloc((size_t)cols * sizeof(double));
    double *wh = (double *)malloc((size_t)cols * sizeof(double));
    CHECK(eh && wh, "OOM");
    for (uint32_t r = 0; r < rows; r++) {
        const float *wr = W + (size_t)r * cols;
        const float *hr = Wh + (size_t)r * cols;
        for (uint32_t j = 0; j < cols; j++) {
            double se = 0.0, sw = 0.0;
            const double *hcol = H + (size_t)j * cols;
            for (uint32_t i = 0; i < cols; i++) {
                double e = (double)wr[i] - (double)hr[i];
                se += e * hcol[i];
                sw += (double)wr[i] * hcol[i];
            }
            eh[j] = se;
            wh[j] = sw;
        }
        for (uint32_t j = 0; j < cols; j++) {
            double e = (double)wr[j] - (double)hr[j];
            w_err += e * eh[j];
            w_sig += (double)wr[j] * wh[j];
        }
    }
    free(eh);
    free(wh);
    if (out_weighted_sig) *out_weighted_sig = w_sig;
    return w_err;
}

static void test_router_weighted_hessian_ldl(void) {
    printf("[4/5] Testing router-weighted Hessian LDL^T quantization on correlated 256x512...\n");
    const uint32_t rows = 256u, cols = 512u, batch = 1024u;
    const uint32_t latent_dim = 48u;

    float  *W       = (float  *)malloc((size_t)rows * cols * sizeof(float));
    float  *W_hat   = (float  *)malloc((size_t)rows * cols * sizeof(float));
    float  *X       = (float  *)malloc((size_t)batch * cols * sizeof(float));
    float  *router  = (float  *)malloc((size_t)batch * sizeof(float));
    float  *B_fac   = (float  *)malloc((size_t)latent_dim * cols * sizeof(float));
    double *H       = (double *)calloc((size_t)cols * cols, sizeof(double));
    double *H_ref   = (double *)calloc((size_t)cols * cols, sizeof(double));
    CHECK(W && W_hat && X && router && B_fac && H && H_ref, "OOM");

    uint64_t rng = 0xDEADBEEF13579BDFULL;
    for (size_t i = 0; i < (size_t)rows * cols; i++) {
        W[i] = rng_normal(&rng) * 0.04f;
    }

    /* Generate realistic correlated activations: low-rank shared subspace + AR(1) + anisotropic channels */
    for (size_t i = 0; i < (size_t)latent_dim * cols; i++) {
        B_fac[i] = rng_normal(&rng) / sqrtf((float)latent_dim);
    }
    for (uint32_t b = 0; b < batch; b++) {
        /* Sparse MoE-like router weights (some tokens heavily routed to this expert) */
        double u = rng_uniform(&rng);
        router[b] = (u < 0.25) ? (float)(0.5 + 1.5 * rng_uniform(&rng)) : (float)(0.05 * rng_uniform(&rng));

        float z[48];
        for (uint32_t k = 0; k < latent_dim; k++) z[k] = rng_normal(&rng);

        float prev = 0.0f;
        float *xrow = X + (size_t)b * cols;
        for (uint32_t c = 0; c < cols; c++) {
            float s = 0.0f;
            for (uint32_t k = 0; k < latent_dim; k++) {
                s += z[k] * B_fac[(size_t)k * cols + c];
            }
            /* Correlated cross-block + AR(1) noise */
            float eps = 0.25f * rng_normal(&rng);
            prev = 0.85f * prev + eps;
            float chan_scale = (c % 17u == 0u) ? 2.5f : 1.0f;
            xrow[c] = chan_scale * (1.2f * s + 0.35f * prev);
        }
    }

    /* Accumulate H in two chunks to test incremental accumulation */
    CHECK(sioq_hessian_accumulate(X, router, 400u, cols, H) == SIOQ_OK, "accumulate chunk 1 failed");
    CHECK(sioq_hessian_accumulate(X + (size_t)400u * cols, router + 400u, batch - 400u, cols, H) == SIOQ_OK,
          "accumulate chunk 2 failed");

    /* Verify accumulation against direct reference on sample entries */
    double max_rel = 0.0;
    for (uint32_t i = 0; i < cols; i += 37u) {
        for (uint32_t j = 0; j < cols; j += 41u) {
            double ref = 0.0;
            for (uint32_t b = 0; b < batch; b++) {
                ref += (double)router[b] * (double)X[(size_t)b * cols + i] * (double)X[(size_t)b * cols + j];
            }
            double rel = fabs(H[(size_t)i * cols + j] - ref) / (fabs(ref) + 1e-12);
            if (rel > max_rel) max_rel = rel;
            CHECK(fabs(H[(size_t)i * cols + j] - H[(size_t)j * cols + i]) < 1e-12, "H not symmetric");
        }
    }
    printf("  sioq_hessian_accumulate max rel error vs reference: %.3e\n", max_rel);
    CHECK(max_rel < 1e-10, "hessian accumulate error too large: %.3e", max_rel);

    const uint64_t seed_l = 0x1111222233334444ULL;
    const uint64_t seed_r = 0x5555666677778888ULL;
    sioq_hessian_cfg_t hcfg = {
        .damp_ratio    = 0.01f,
        .use_block_ldl = true
    };

    /* Test 12-bit ring128 @ 2.50 bpw */
    sioq_trellis_cfg_t tcfg12 = {
        .rate_q4        = SIOQ_RATE_250,
        .state_bits     = 12u,
        .codebook       = SIOQ_CB_EXL3_HASH16,
        .open_chain     = false,
        .max_closures   = 3u,
        .scale_override = 0.0f
    };

    const size_t n_tiles = (size_t)(rows / 128u) * (cols / 128u);
    uint8_t  *striped = (uint8_t *)malloc((size_t)(rows / 32u) * (cols / 128u) * 20u * 128u);
    uint16_t *scales  = (uint16_t *)malloc(n_tiles * sizeof(uint16_t));
    uint16_t *seeds   = (uint16_t *)malloc((size_t)rows * (cols / 128u) * sizeof(uint16_t));
    CHECK(striped && scales && seeds, "OOM");

    sioq_hessian_stats_t hstats12;
    double t0 = wall_sec();
    CHECK(sioq_hessian_quantize_matrix(W, H, rows, cols, &tcfg12, &hcfg,
                                       seed_l, seed_r, striped, scales, NULL, &hstats12) == SIOQ_OK,
          "hessian_quantize_matrix 12b failed");
    double dt12 = wall_sec() - t0;

    CHECK(sioq_trellis_decode_matrix(striped, scales, NULL, rows, cols, &tcfg12,
                                     seed_l, seed_r, W_hat) == SIOQ_OK,
          "decode_matrix after hessian 12b failed");

    double w_sig = 0.0;
    double w_err_dec = eval_unrotated_weighted_mse(W, W_hat, H, rows, cols, &w_sig);
    double dec_wsnr = 10.0 * log10(w_sig / w_err_dec);
    double gain_db12 = -10.0 * log10(hstats12.proxy_mse_ratio);
    printf("  12b ring128 @ 2.50b: unwSNR=%.2f dB, wSNR=%.2f dB (dec=%.2f dB), proxy_mse_ratio=%.4f (%+.2f dB) [%.2f s]\n",
           hstats12.unweighted_snr_db, hstats12.hessian_weighted_snr_db, dec_wsnr,
           hstats12.proxy_mse_ratio, gain_db12, dt12);
    CHECK(fabs(dec_wsnr - hstats12.hessian_weighted_snr_db) < 1e-3,
          "decoded wSNR %.4f != stats wSNR %.4f", dec_wsnr, hstats12.hessian_weighted_snr_db);
    CHECK(hstats12.proxy_mse_ratio < 0.85,
          "12b proxy_mse_ratio %.4f >= 0.85", hstats12.proxy_mse_ratio);

    /* Test 16-bit ring128 @ 3.00 bpw */
    sioq_trellis_cfg_t tcfg16 = {
        .rate_q4        = SIOQ_RATE_300,
        .state_bits     = 16u,
        .codebook       = SIOQ_CB_EXL3_HASH16,
        .open_chain     = false,
        .max_closures   = 3u,
        .scale_override = 0.0f
    };

    sioq_hessian_stats_t hstats16;
    t0 = wall_sec();
    CHECK(sioq_hessian_quantize_matrix(W, H, rows, cols, &tcfg16, &hcfg,
                                       seed_l, seed_r, striped, scales, NULL, &hstats16) == SIOQ_OK,
          "hessian_quantize_matrix 16b failed");
    double dt16 = wall_sec() - t0;

    CHECK(sioq_trellis_decode_matrix(striped, scales, NULL, rows, cols, &tcfg16,
                                     seed_l, seed_r, W_hat) == SIOQ_OK,
          "decode_matrix after hessian 16b failed");

    w_err_dec = eval_unrotated_weighted_mse(W, W_hat, H, rows, cols, &w_sig);
    dec_wsnr = 10.0 * log10(w_sig / w_err_dec);
    double gain_db16 = -10.0 * log10(hstats16.proxy_mse_ratio);
    printf("  16b ring128 @ 3.00b: unwSNR=%.2f dB, wSNR=%.2f dB (dec=%.2f dB), proxy_mse_ratio=%.4f (%+.2f dB) [%.2f s]\n",
           hstats16.unweighted_snr_db, hstats16.hessian_weighted_snr_db, dec_wsnr,
           hstats16.proxy_mse_ratio, gain_db16, dt16);
    CHECK(fabs(dec_wsnr - hstats16.hessian_weighted_snr_db) < 1e-3,
          "decoded 16b wSNR %.4f != stats wSNR %.4f", dec_wsnr, hstats16.hessian_weighted_snr_db);
    CHECK(hstats16.proxy_mse_ratio < 0.85,
          "16b proxy_mse_ratio %.4f >= 0.85", hstats16.proxy_mse_ratio);

    /* Test 12-bit open_chain @ 2.00 bpw */
    sioq_trellis_cfg_t tcfg_open = {
        .rate_q4        = SIOQ_RATE_200,
        .state_bits     = 12u,
        .codebook       = SIOQ_CB_EXL3_HASH16,
        .open_chain     = true,
        .max_closures   = 0u,
        .scale_override = 0.0f
    };
    sioq_hessian_stats_t hstats_open;
    CHECK(sioq_hessian_quantize_matrix(W, H, rows, cols, &tcfg_open, &hcfg,
                                       seed_l, seed_r, striped, scales, seeds, &hstats_open) == SIOQ_OK,
          "hessian_quantize_matrix 12b open_chain failed");
    CHECK(sioq_trellis_decode_matrix(striped, scales, seeds, rows, cols, &tcfg_open,
                                     seed_l, seed_r, W_hat) == SIOQ_OK,
          "decode_matrix after hessian 12b open_chain failed");
    w_err_dec = eval_unrotated_weighted_mse(W, W_hat, H, rows, cols, &w_sig);
    dec_wsnr = 10.0 * log10(w_sig / w_err_dec);
    printf("  12b open_seg @ 2.00b: unwSNR=%.2f dB, wSNR=%.2f dB (dec=%.2f dB), proxy_mse_ratio=%.4f (%+.2f dB)\n",
           hstats_open.unweighted_snr_db, hstats_open.hessian_weighted_snr_db, dec_wsnr,
           hstats_open.proxy_mse_ratio, -10.0 * log10(hstats_open.proxy_mse_ratio));
    CHECK(fabs(dec_wsnr - hstats_open.hessian_weighted_snr_db) < 1e-3,
          "decoded open wSNR %.4f != stats wSNR %.4f", dec_wsnr, hstats_open.hessian_weighted_snr_db);
    CHECK(hstats_open.proxy_mse_ratio < 0.85,
          "12b open proxy_mse_ratio %.4f >= 0.85", hstats_open.proxy_mse_ratio);

    /* Test 12-bit ring128 @ 5.00 bpw (20 words/row stack-overflow regression guard) */
    {
        sioq_trellis_cfg_t tcfg500 = {
            .rate_q4 = SIOQ_RATE_500, .state_bits = 12u,
            .codebook = SIOQ_CB_EXL3_HASH16, .open_chain = false,
            .max_closures = 3u, .scale_override = 0.0f
        };
        sioq_hessian_stats_t hstats500;
        CHECK(sioq_hessian_quantize_matrix(W, H, 128u, 128u, &tcfg500, &hcfg,
                                           seed_l, seed_r, striped, scales, NULL, &hstats500) == SIOQ_OK,
              "hessian_quantize_matrix 5.00b failed");
        CHECK(sioq_trellis_decode_matrix(striped, scales, NULL, 128u, 128u, &tcfg500,
                                         seed_l, seed_r, W_hat) == SIOQ_OK,
              "decode_matrix after hessian 5.00b failed");
        CHECK(hstats500.unweighted_snr_db >= 24.0, "hessian 5.00b SNR %.2f < 24.0 dB", hstats500.unweighted_snr_db);
    }

    free(W); free(W_hat); free(X); free(router); free(B_fac);
    free(H); free(H_ref); free(striped); free(scales); free(seeds);
    printf("  PASS: Router-weighted Hessian LDL^T quantization verified.\n");
}

static void test_edge_cases(void) {
    printf("[5/5] Testing edge cases (zero weights, outliers, NaN router_w, invalid args)...\n");
    float lut12[4096];
    sioq_codebook_fill_lut12(SIOQ_CB_EXL3_HASH16, lut12);

    float zeros[128];
    memset(zeros, 0, sizeof(zeros));
    uint32_t words[20];
    float dec[128], dec2[128];
    uint16_t seed = 0;
    bool closed = false;

    sioq_trellis_cfg_t cfg = {
        .rate_q4        = SIOQ_RATE_200,
        .state_bits     = 12u,
        .codebook       = SIOQ_CB_EXL3_HASH16,
        .open_chain     = false,
        .max_closures   = 3u,
        .scale_override = 0.0f
    };

    /* Zero scale should decode cleanly to exact 0.0f */
    CHECK(sioq_trellis_encode_128(zeros, &cfg, lut12, 0.0f, words, &seed, &closed) == SIOQ_OK, "zero scale encode");
    CHECK(sioq_trellis_decode_128(words, seed, &cfg, lut12, 0.0f, dec) == SIOQ_OK, "zero scale decode");
    for (int i = 0; i < 128; i++) CHECK(dec[i] == 0.0f, "zero scale decoded non-zero");

    /* Extreme outliers (1e30, -1e30, NaN, Inf) with tiny scale must still emit a valid closed ring */
    {
        float extreme[128];
        for (int i = 0; i < 128; i++) extreme[i] = (i % 4 == 0) ? 1e30f : (i % 4 == 1) ? -1e30f : (i % 4 == 2) ? NAN : INFINITY;
        CHECK(sioq_trellis_encode_128(extreme, &cfg, lut12, 1e-20f, words, &seed, &closed) == SIOQ_OK,
              "extreme outlier encode failed");
        CHECK(closed, "extreme outlier ring did not close");
        CHECK(sioq_trellis_decode_128(words, seed, &cfg, lut12, 1e-20f, dec) == SIOQ_OK, "extreme decode failed");
        CHECK(sioq_trellis_decode_128(words, 0xBEEFu, &cfg, lut12, 1e-20f, dec2) == SIOQ_OK, "extreme decode2 failed");
        CHECK(memcmp(dec, dec2, sizeof(dec)) == 0, "extreme closed ring depended on init_state!");
        for (int i = 0; i < 128; i++) CHECK(isfinite(dec[i]), "extreme decoded non-finite at %d", i);
    }

    /* Invalid args */
    CHECK(sioq_trellis_encode_128(NULL, &cfg, lut12, 1.0f, words, &seed, &closed) == SIOQ_ERR_INVALID_ARG, "null w");
    CHECK(sioq_trellis_encode_128(zeros, &cfg, lut12, -1.0f, words, &seed, &closed) == SIOQ_ERR_INVALID_ARG, "neg scale");
    CHECK(sioq_trellis_encode_128(zeros, &cfg, lut12, NAN, words, &seed, &closed) == SIOQ_ERR_INVALID_ARG, "nan scale");
    cfg.state_bits = 14u;
    CHECK(sioq_trellis_encode_128(zeros, &cfg, lut12, 1.0f, words, &seed, &closed) == SIOQ_ERR_INVALID_ARG, "bad state_bits");
    cfg.state_bits = 12u;
    cfg.rate_q4 = (sioq_rate_q4_t)15;
    CHECK(sioq_trellis_encode_128(zeros, &cfg, lut12, 1.0f, words, &seed, &closed) == SIOQ_ERR_INVALID_ARG, "bad rate_q4");

    /* Non-multiple-of-128 matrix rejected */
    cfg.rate_q4 = SIOQ_RATE_200;
    uint8_t dummy_s[16];
    uint16_t dummy_sc[4];
    CHECK(sioq_trellis_encode_matrix(zeros, 100u, 128u, &cfg, 1, 2, dummy_s, dummy_sc, NULL, NULL) == SIOQ_ERR_INVALID_ARG,
          "bad rows");
    CHECK(sioq_hessian_accumulate(NULL, NULL, 10u, 128u, NULL) == SIOQ_ERR_INVALID_ARG, "null hessian accumulate");

    /* sioq_hessian_accumulate must reject negative, NaN, and Inf router_w without mutating H */
    {
        float x_small[2 * 4] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
        double h_small[16];
        memset(h_small, 0, sizeof(h_small));
        float rw_neg[2] = { 1.0f, -0.5f };
        float rw_nan[2] = { 1.0f, NAN };
        float rw_inf[2] = { INFINITY, 1.0f };
        CHECK(sioq_hessian_accumulate(x_small, rw_neg, 2u, 4u, h_small) == SIOQ_ERR_INVALID_ARG, "neg rw accepted");
        CHECK(sioq_hessian_accumulate(x_small, rw_nan, 2u, 4u, h_small) == SIOQ_ERR_INVALID_ARG, "nan rw accepted");
        CHECK(sioq_hessian_accumulate(x_small, rw_inf, 2u, 4u, h_small) == SIOQ_ERR_INVALID_ARG, "inf rw accepted");
        for (int i = 0; i < 16; i++) CHECK(h_small[i] == 0.0, "H mutated on rejected router_w");
    }

    printf("  PASS: All edge cases verified.\n");
}

static void test_pop7_septenary_codebook_and_low_rates(void) {
    printf("[Test 6] POP7 septenary popcount6 codebook (SIOQ_CB_POP7_I8) & sub-1-bit..2.00 bpw rates...\n");

    /* 1. Verify exact {-3..+3} range and Binomial(6,0.5)-3 histogram on all 65,536 states */
    uint32_t hist[7] = {0};
    double sum = 0.0, sum_sq = 0.0;
    for (uint32_t s = 0; s < 65536u; s++) {
        int8_t qi = sioq_pop7_eval_i8((uint16_t)s);
        float  qf = sioq_codebook_eval((uint16_t)s, SIOQ_CB_POP7_I8);
        CHECK(qi >= -3 && qi <= 3, "POP7 value out of [-3,+3]: %d", (int)qi);
        CHECK(qf == (float)qi, "POP7 float mismatch at state %u", s);
        hist[qi + 3]++;
        sum += (double)qi;
        sum_sq += (double)qi * (double)qi;
    }
    const double mean = sum / 65536.0;
    const double rms  = sqrt(sum_sq / 65536.0);
    CHECK(fabs(mean) < 0.01, "POP7 mean drifted: %.5f", mean);
    CHECK(fabs(rms - sqrt(1.5)) < 0.01, "POP7 RMS drifted: %.5f vs %.5f", rms, sqrt(1.5));
    /* Ideal Binomial(6,0.5) counts over 65536: {1024, 6144, 15360, 20480, 15360, 6144, 1024} */
    const uint32_t ideal[7] = {1024u, 6144u, 15360u, 20480u, 15360u, 6144u, 1024u};
    for (int i = 0; i < 7; i++) {
        int diff = (int)hist[i] - (int)ideal[i];
        CHECK(abs(diff) <= 8, "POP7 binomial bin %d off: got %u vs ideal %u", i, hist[i], ideal[i]);
    }

    /* 2. Round-trip 128x128 Gaussian matrix at 0.75, 1.00, 1.25, 1.50, 2.00 bpw (ring128 + open) */
    const sioq_rate_q4_t rates[] = {
        SIOQ_RATE_075, SIOQ_RATE_100, SIOQ_RATE_125, SIOQ_RATE_150, SIOQ_RATE_200
    };
    const uint32_t R = 128u, C = 128u;
    float *W = (float *)malloc((size_t)R * C * sizeof(float));
    float *Wh = (float *)malloc((size_t)R * C * sizeof(float));
    CHECK(W && Wh, "alloc failed");
    uint64_t rng = 0x77771234ABCD5678ULL;
    for (uint32_t i = 0; i < R * C; i++) W[i] = rng_normal(&rng) * 0.1f;

    double prev_snr = -100.0;
    for (size_t ri = 0; ri < sizeof(rates) / sizeof(rates[0]); ri++) {
        const sioq_rate_q4_t rq4 = rates[ri];
        const size_t grp_b = sioq_ring128_group_bytes(rq4);
        CHECK(grp_b == (size_t)rq4 * 128u, "POP7 group bytes mismatch");

        for (int open = 0; open <= 1; open++) {
            sioq_trellis_cfg_t cfg;
            memset(&cfg, 0, sizeof(cfg));
            cfg.rate_q4      = rq4;
            cfg.state_bits   = 12u;
            cfg.codebook     = SIOQ_CB_POP7_I8;
            cfg.open_chain   = (open != 0);
            cfg.max_closures = 2u;

            uint8_t  *striped = (uint8_t *)malloc((R / 32u) * (C / 128u) * grp_b);
            uint16_t *scales  = (uint16_t *)malloc((R / 128u) * (C / 128u) * sizeof(uint16_t));
            uint16_t *seeds   = open ? (uint16_t *)malloc(R * (C / 128u) * sizeof(uint16_t)) : NULL;
            sioq_trellis_stats_t st;

            CHECK(sioq_trellis_encode_matrix(W, R, C, &cfg, 0x1111ULL, 0x2222ULL,
                                             striped, scales, seeds, &st) == SIOQ_OK,
                  "POP7 encode_matrix failed rate_q4=%d open=%d", (int)rq4, open);
            CHECK(st.closed_rings == st.total_rings, "POP7 rings did not close");
            CHECK(sioq_trellis_decode_matrix(striped, scales, seeds, R, C, &cfg,
                                             0x1111ULL, 0x2222ULL, Wh) == SIOQ_OK,
                  "POP7 decode_matrix failed rate_q4=%d open=%d", (int)rq4, open);

            double sig = 0.0, err = 0.0;
            for (size_t i = 0; i < (size_t)R * C; i++) {
                double d = (double)W[i] - (double)Wh[i];
                sig += (double)W[i] * (double)W[i];
                err += d * d;
            }
            double snr = 10.0 * log10(sig / (err + 1e-30));
            CHECK(isfinite(snr) && snr > 2.5, "POP7 SNR too low at rate_q4=%d open=%d: %.2f dB",
                  (int)rq4, open, snr);
            if (!open) {
                printf("    POP7 %.2f bpw (ring128, %zu B/grp): SNR = %.2f dB\n",
                       (double)rq4 / 4.0, grp_b, snr);
                CHECK(snr > prev_snr - 0.1, "POP7 SNR non-monotonic: %.2f -> %.2f", prev_snr, snr);
                prev_snr = snr;
            }
            free(striped);
            free(scales);
            free(seeds);
        }
    }
    free(W);
    free(Wh);
    printf("  PASS: POP7 septenary codebook & 0.75..2.00 bpw trellis verified.\n");
}

int main(void) {
    printf("=== SIOQ v0.5 Trellis & Router-Weighted Hessian LDL^T Test Suite ===\n");
    test_rate_patterns();
    test_all_rates_and_topologies();
    test_heavy_tailed_matrix_roundtrip();
    test_router_weighted_hessian_ldl();
    test_edge_cases();
    test_pop7_septenary_codebook_and_low_rates();
    printf("=== ALL TRELLIS & HESSIAN TESTS PASSED ===\n");
    return 0;
}
