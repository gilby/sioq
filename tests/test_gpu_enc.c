#include "sioq_gpu_enc.h"
#include "sioq_math.h"
#include "sioq_trellis.h"

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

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

static double compute_snr(const float *ref, const float *est, size_t n) {
    double sig = 0.0, err = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double r = (double)ref[i];
        double d = r - (double)est[i];
        sig += r * r;
        err += d * d;
    }
    if (sig <= 0.0) return 0.0;
    if (err <= 1e-30) return 100.0;
    return 10.0 * log10(sig / err);
}

/* Verify every 32x128 super-group via manual sioq_stripe_unpack_32x128 +
 * sioq_trellis_decode_128 + sioq_fwht128_2d_inverse, checking 100% ring closure
 * (garbage-seed bit-exactness) when open_chain == 0! */
static double verify_full_decode_and_closure_ex(
    const float *W_ref,
    const uint8_t *striped,
    const uint16_t *tile_scales_f16,
    const uint16_t *open_seeds,
    uint32_t rows,
    uint32_t cols,
    uint16_t rate_q4,
    uint32_t state_bits,
    int open_chain,
    uint32_t codebook,
    uint64_t seed_l,
    uint64_t seed_r,
    uint32_t *out_closed_ok,
    uint32_t *out_total_rings)
{
    const uint32_t n_states = 1u << state_bits;
    const uint32_t s_mask   = n_states - 1u;
    float *lut = (float *)malloc((size_t)n_states * sizeof(float));
    CHECK(lut != NULL, "OOM");
    if (state_bits == 16u) {
        sioq_codebook_fill_lut16((sioq_codebook_t)codebook, lut);
    } else {
        sioq_codebook_fill_lut12((sioq_codebook_t)codebook, lut);
    }

    float *sgn_l = (float *)malloc((size_t)rows * sizeof(float));
    float *sgn_r = (float *)malloc((size_t)cols * sizeof(float));
    float *W_dec = (float *)malloc((size_t)rows * cols * sizeof(float));
    CHECK(sgn_l && sgn_r && W_dec, "OOM");

    sioq_gen_signs(seed_l, rows, sgn_l);
    sioq_gen_signs(seed_r, cols, sgn_r);

    sioq_trellis_cfg_t cfg = {
        .rate_q4        = (sioq_rate_q4_t)rate_q4,
        .state_bits     = (uint16_t)state_bits,
        .codebook       = (sioq_codebook_t)codebook,
        .open_chain     = (open_chain != 0),
        .max_closures   = 3u,
        .scale_override = 0.0f
    };

    const uint32_t tr_count = rows >> 7u;
    const uint32_t tc_count = cols >> 7u;
    const uint32_t nw       = (uint32_t)rate_q4;
    const size_t   sg_bytes = sioq_ring128_group_bytes((sioq_rate_q4_t)rate_q4);

    uint32_t striped_sg[32u * 16u];
    uint32_t lane_words[32u * 16u];
    float    tile[128u * 128u];
    float    dec_alt[128u];

    uint32_t closed_ok = 0u;
    uint32_t total_rings = 0u;

    for (uint32_t tr = 0u; tr < tr_count; ++tr) {
        const float *sL = sgn_l + (size_t)tr * 128u;
        for (uint32_t tc = 0u; tc < tc_count; ++tc) {
            const float *sR = sgn_r + (size_t)tc * 128u;
            const float sc = sioq_f16_to_f32(tile_scales_f16[(size_t)tr * tc_count + tc]);

            for (uint32_t r_sub = 0u; r_sub < 4u; ++r_sub) {
                const size_t sg_idx = ((size_t)tr * 4u + r_sub) * tc_count + tc;
                memcpy(striped_sg, striped + sg_idx * sg_bytes, sg_bytes);
                sioq_stripe_unpack_32x128(striped_sg, (sioq_rate_q4_t)rate_q4, lane_words);

                for (uint32_t lane = 0u; lane < 32u; ++lane) {
                    const uint32_t local_r  = r_sub * 32u + lane;
                    const uint32_t global_r = tr * 128u + local_r;
                    const uint16_t seed = open_chain
                        ? open_seeds[(size_t)global_r * tc_count + tc]
                        : 0u;
                    const uint32_t *wptr = lane_words + (size_t)lane * nw;
                    float *dst = tile + (size_t)local_r * 128u;

                    CHECK(sioq_trellis_decode_128(wptr, seed, &cfg, lut, sc, dst) == SIOQ_OK,
                          "decode_128 failed");

                    if (!open_chain) {
                        CHECK(sioq_trellis_decode_128(wptr, 0xBEEFu, &cfg, lut, sc, dec_alt) == SIOQ_OK,
                              "decode_128 garbage seed failed");
                        CHECK(memcmp(dst, dec_alt, sizeof(dec_alt)) == 0,
                              "closed ring128 depended on init_state");

                        uint8_t pat[4];
                        sioq_rate_pattern((sioq_rate_q4_t)rate_q4, pat);
                        const uint32_t total_bits = nw * 32u;
                        uint32_t s_prev = wptr[0] & s_mask;
                        uint32_t s_start = s_prev;
                        uint32_t end_bit = 0u;
                        bool ring_valid = true;
                        for (uint32_t t = 0u; t < 128u; ++t) {
                            uint32_t k = pat[t & 3u];
                            end_bit += k;
                            uint32_t rev_pos = total_bits - end_bit;
                            uint32_t wi = rev_pos >> 5u;
                            uint32_t bo = rev_pos & 31u;
                            uint32_t win = wptr[wi] >> bo;
                            if (bo + state_bits > 32u) {
                                uint32_t w1 = wptr[(wi + 1u < nw) ? (wi + 1u) : 0u];
                                win |= w1 << (32u - bo);
                            }
                            win &= s_mask;
                            uint32_t sym = win & ((1u << k) - 1u);
                            uint32_t s_step = ((s_prev << k) | sym) & s_mask;
                            if (s_step != win) {
                                ring_valid = false;
                                break;
                            }
                            s_prev = s_step;
                        }
                        if (ring_valid && s_prev == s_start) {
                            closed_ok++;
                        }
                    } else {
                        closed_ok++;
                    }
                    total_rings++;
                }
            }

            sioq_fwht128_2d_inverse(tile, sL, sR);
            for (uint32_t r = 0u; r < 128u; ++r) {
                memcpy(W_dec + (size_t)(tr * 128u + r) * cols + (size_t)tc * 128u,
                       tile + (size_t)r * 128u,
                       128u * sizeof(float));
            }
        }
    }

    float *W_dec2 = (float *)malloc((size_t)rows * cols * sizeof(float));
    CHECK(W_dec2 != NULL, "OOM");
    CHECK(sioq_trellis_decode_matrix(striped, tile_scales_f16, open_seeds,
                                     rows, cols, &cfg, seed_l, seed_r, W_dec2) == SIOQ_OK,
          "sioq_trellis_decode_matrix failed");
    CHECK(memcmp(W_dec, W_dec2, (size_t)rows * cols * sizeof(float)) == 0,
          "manual unpack/decode diverged from sioq_trellis_decode_matrix");

    double snr = compute_snr(W_ref, W_dec, (size_t)rows * cols);
    if (out_closed_ok)   *out_closed_ok   = closed_ok;
    if (out_total_rings) *out_total_rings = total_rings;

    free(W_dec2);
    free(W_dec);
    free(sgn_l);
    free(sgn_r);
    free(lut);
    return snr;
}

static double verify_full_decode_and_closure(
    const float *W_ref,
    const uint8_t *striped,
    const uint16_t *tile_scales_f16,
    const uint16_t *open_seeds,
    uint32_t rows,
    uint32_t cols,
    uint16_t rate_q4,
    int open_chain,
    uint32_t codebook,
    uint64_t seed_l,
    uint64_t seed_r,
    uint32_t *out_closed_ok,
    uint32_t *out_total_rings)
{
    return verify_full_decode_and_closure_ex(
        W_ref, striped, tile_scales_f16, open_seeds,
        rows, cols, rate_q4, 12u, open_chain, codebook,
        seed_l, seed_r, out_closed_ok, out_total_rings);
}

int main(int argc, char **argv) {
    const char *metal_dir = (argc > 1) ? argv[1] : NULL;

    printf("=== SIOQ v5 GPU Encoder Parity & Throughput Test ===\n");
    void *ctx = sioq_gpu_enc_create(metal_dir);
    if (!ctx) {
        fprintf(stderr, "[ERROR] sioq_gpu_enc_create() returned NULL (no Metal device?)\n");
        return 1;
    }

    uint64_t rng = 0x51A7C0DE20261128ULL;

    // ------------------------------------------------------------------------
    // 1. Rate & Topology Parity Sweep on [512 x 1024] Gaussian Matrix
    // ------------------------------------------------------------------------
    printf("\n[1/5] GPU vs CPU Decode Parity Sweep (512 x 1024 = 524,288 weights)...\n");
    {
        const uint32_t R = 512u, K = 1024u;
        float *W = (float *)malloc((size_t)R * K * sizeof(float));
        CHECK(W != NULL, "OOM");
        for (size_t i = 0; i < (size_t)R * K; ++i) {
            W[i] = rng_normal(&rng) * 0.04f;
        }

        const uint64_t seed_l = 0x1122334455667788ULL;
        const uint64_t seed_r = 0x99AABBCCDDEEFF01ULL;

        const struct {
            uint16_t rate_q4;
            int open_chain;
            uint32_t codebook;
            double min_snr;
            const char *label;
        } cases[] = {
            {  8u, 0, (uint32_t)SIOQ_CB_POP25, 10.5, "2.00b ring128 (POP25) " },
            { 10u, 0, (uint32_t)SIOQ_CB_POP25, 13.5, "2.50b ring128 (POP25) " },
            { 12u, 0, (uint32_t)SIOQ_CB_POP25, 16.0, "3.00b ring128 (POP25) " },
            { 12u, 1, (uint32_t)SIOQ_CB_POP25, 16.0, "3.00b open_seg (POP25)" },
            { 13u, 0, (uint32_t)SIOQ_CB_POP25, 16.8, "3.25b ring128 (POP25) " },
            { 14u, 0, (uint32_t)SIOQ_CB_POP25, 17.5, "3.50b ring128 (POP25) " },
            { 16u, 0, (uint32_t)SIOQ_CB_POP25, 18.5, "4.00b ring128 (POP25) " },
            { 16u, 1, (uint32_t)SIOQ_CB_POP25, 18.5, "4.00b open_seg (POP25)" },
        };

        const uint32_t n_tiles = (R / 128u) * (K / 128u);
        const uint32_t n_seeds = R * (K / 128u);
        uint16_t *scales = (uint16_t *)malloc(n_tiles * sizeof(uint16_t));
        uint16_t *seeds  = (uint16_t *)malloc(n_seeds * sizeof(uint16_t));

        for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
            const size_t sb = (size_t)(R / 32u) * (K / 128u) *
                              sioq_ring128_group_bytes((sioq_rate_q4_t)cases[ci].rate_q4);
            uint8_t *striped = (uint8_t *)malloc(sb);
            CHECK(striped != NULL, "OOM");

            float gpu_snr = 0.0f;
            int rc = sioq_gpu_encode_matrix_p1(
                ctx, W, R, K,
                cases[ci].rate_q4, cases[ci].open_chain, cases[ci].codebook,
                seed_l, seed_r,
                striped, scales, cases[ci].open_chain ? seeds : NULL, &gpu_snr);
            CHECK(rc == SIOQ_OK, "sioq_gpu_encode_matrix_p1 failed (%d) for %s", rc, cases[ci].label);

            uint32_t closed_ok = 0u, total_rings = 0u;
            double cpu_dec_snr = verify_full_decode_and_closure(
                W, striped, scales, cases[ci].open_chain ? seeds : NULL,
                R, K, cases[ci].rate_q4, cases[ci].open_chain, cases[ci].codebook,
                seed_l, seed_r, &closed_ok, &total_rings);

            printf("  %s | gpu_snr=%6.2f dB | cpu_dec_snr=%6.2f dB | closed=%u/%u -> PASS\n",
                   cases[ci].label, gpu_snr, cpu_dec_snr, closed_ok, total_rings);

            CHECK(closed_ok == total_rings, "Ring closure failed: %u/%u", closed_ok, total_rings);
            CHECK(fabs((double)gpu_snr - cpu_dec_snr) < 0.05,
                  "GPU SNR %.3f != CPU decode SNR %.3f", gpu_snr, cpu_dec_snr);
            CHECK(cpu_dec_snr >= cases[ci].min_snr,
                  "%s SNR %.2f dB < required %.2f dB", cases[ci].label, cpu_dec_snr, cases[ci].min_snr);
            free(striped);
        }

        free(scales);
        free(seeds);
        free(W);
    }

    // ------------------------------------------------------------------------
    // 2. Heavy-Tailed Outlier Matrix (Kurtosis > 30) & CPU Encoder Comparison
    // ------------------------------------------------------------------------
    printf("\n[2/5] Heavy-Tailed Outlier Matrix & CPU sioq_trellis_encode_matrix Parity (256 x 512)...\n");
    {
        const uint32_t R = 256u, K = 512u;
        float *W = (float *)malloc((size_t)R * K * sizeof(float));
        CHECK(W != NULL, "OOM");
        for (size_t i = 0; i < (size_t)R * K; ++i) {
            float v = rng_normal(&rng) * 0.03f;
            if ((i % 197u) == 0u) v *= 12.0f; // heavy-tailed channel outliers
            W[i] = v;
        }
        double kurt = sioq_excess_kurtosis(W, (size_t)R * K);
        CHECK(kurt > 30.0, "Expected heavy-tailed kurtosis > 30, got %.2f", kurt);

        const size_t sb = (size_t)(R / 32u) * (K / 128u) * sioq_ring128_group_bytes(SIOQ_RATE_300);
        const uint32_t n_tiles = (R / 128u) * (K / 128u);
        uint8_t  *gpu_st = (uint8_t  *)malloc(sb);
        uint16_t *gpu_sc = (uint16_t *)malloc(n_tiles * sizeof(uint16_t));
        uint8_t  *cpu_st = (uint8_t  *)malloc(sb);
        uint16_t *cpu_sc = (uint16_t *)malloc(n_tiles * sizeof(uint16_t));

        float gpu_snr = 0.0f;
        CHECK(sioq_gpu_encode_matrix_p1(ctx, W, R, K, 12u, 0, (uint32_t)SIOQ_CB_POP25, 0xABCDULL, 0x1234ULL,
                                        gpu_st, gpu_sc, NULL, &gpu_snr) == SIOQ_OK,
              "GPU encode failed");
        uint32_t cl = 0, tot = 0;
        double gpu_dec_snr = verify_full_decode_and_closure(
            W, gpu_st, gpu_sc, NULL, R, K, 12u, 0, (uint32_t)SIOQ_CB_POP25, 0xABCDULL, 0x1234ULL, &cl, &tot);

        sioq_trellis_cfg_t cfg = {
            .rate_q4 = SIOQ_RATE_300, .state_bits = 12u,
            .codebook = SIOQ_CB_POP25, .open_chain = false,
            .max_closures = 3u, .scale_override = 0.0f
        };
        sioq_trellis_stats_t cstats;
        CHECK(sioq_trellis_encode_matrix(W, R, K, &cfg, 0xABCDULL, 0x1234ULL,
                                         cpu_st, cpu_sc, NULL, &cstats) == SIOQ_OK,
              "CPU encode failed");
        double cpu_dec_snr = verify_full_decode_and_closure(
            W, cpu_st, cpu_sc, NULL, R, K, 12u, 0, (uint32_t)SIOQ_CB_POP25, 0xABCDULL, 0x1234ULL, &cl, &tot);

        printf("  Heavy-tail raw kurtosis=%.1f | GPU 3.00b=%.2f dB | CPU 3.00b=%.2f dB (delta=%+.2f dB) -> PASS\n",
               kurt, gpu_dec_snr, cpu_dec_snr, gpu_dec_snr - cpu_dec_snr);
        CHECK(gpu_dec_snr >= 16.0, "Heavy-tail GPU 3.00b SNR %.2f < 16.0 dB", gpu_dec_snr);
        CHECK(fabs(gpu_dec_snr - cpu_dec_snr) < 0.35, "GPU vs CPU parity gap too large");

        free(gpu_st); free(gpu_sc); free(cpu_st); free(cpu_sc); free(W);
    }

    // ------------------------------------------------------------------------
    // 3. Row-Slice Bit-Exactness & Stacked MoE Expert Bank API
    // ------------------------------------------------------------------------
    printf("\n[3/5] Row-Slice Bit-Exactness & Stacked MoE Expert Bank [8, 256, 512]...\n");
    {
        const uint32_t E = 8u, N = 256u, K = 512u, R = E * N;
        float *W = (float *)malloc((size_t)R * K * sizeof(float));
        for (size_t i = 0; i < (size_t)R * K; ++i) W[i] = rng_normal(&rng) * 0.05f;

        const size_t sb = (size_t)(R / 32u) * (K / 128u) * sioq_ring128_group_bytes(SIOQ_RATE_300);
        const uint32_t n_tiles = (R / 128u) * (K / 128u);
        uint8_t  *st_full  = (uint8_t  *)malloc(sb);
        uint16_t *sc_full  = (uint16_t *)malloc(n_tiles * sizeof(uint16_t));
        uint8_t  *st_slice = (uint8_t  *)malloc(sb);
        uint16_t *sc_slice = (uint16_t *)malloc(n_tiles * sizeof(uint16_t));

        float snr_full = 0.0f;
        CHECK(sioq_gpu_encode_experts_p1(ctx, W, E, N, K, 12u, 0, (uint32_t)SIOQ_CB_POP25, 0xDEADULL, 0xBEEFULL,
                                         st_full, sc_full, NULL, &snr_full) == SIOQ_OK,
              "experts_p1 failed");

        // Encode in 4 slices of 2 experts (512 rows each)
        const uint32_t sl_rows = 2u * N;
        const size_t sl_sb = sb / 4u;
        const uint32_t sl_tiles = n_tiles / 4u;
        double tot_sig = 0.0, tot_err = 0.0;
        for (uint32_t s = 0u; s < 4u; ++s) {
            double sg = 0.0, er = 0.0;
            CHECK(sioq_gpu_encode_matrix_p1_slice(
                      ctx, W + (size_t)(s * sl_rows) * K, sl_rows, K, R, s * sl_rows,
                      12u, 0, (uint32_t)SIOQ_CB_POP25, 0xDEADULL, 0xBEEFULL,
                      st_slice + s * sl_sb, sc_slice + s * sl_tiles, NULL,
                      &sg, &er, NULL) == SIOQ_OK,
                  "slice encode failed");
            tot_sig += sg;
            tot_err += er;
        }
        CHECK(memcmp(st_full, st_slice, sb) == 0, "Slice stripes differed from full-bank encode!");
        CHECK(memcmp(sc_full, sc_slice, n_tiles * sizeof(uint16_t)) == 0, "Slice scales differed!");
        double snr_slice = 10.0 * log10(tot_sig / tot_err);
        printf("  [8, 256, 512] full vs 4-slice: 0/%zu bit diffs | SNR=%.2f dB (slice=%.2f dB) -> PASS\n",
               sb, snr_full, snr_slice);

        free(st_full); free(sc_full); free(st_slice); free(sc_slice); free(W);
    }

    // ------------------------------------------------------------------------
    // 4. Production Shape [2048 x 4096] Multi-Chunk Throughput Benchmark
    // ------------------------------------------------------------------------
    printf("\n[4/5] Production Matrix [2048 x 4096] (8.39M weights = 65,536 vecs) Throughput...\n");
    {
        const uint32_t R = 2048u, K = 4096u;
        const double weights = (double)R * (double)K;
        float *W = (float *)malloc((size_t)R * K * sizeof(float));
        CHECK(W != NULL, "OOM");
        for (size_t i = 0; i < (size_t)R * K; ++i) {
            W[i] = rng_normal(&rng) * 0.03f;
        }

        const uint32_t n_tiles = (R / 128u) * (K / 128u);
        const uint32_t n_seeds = R * (K / 128u);
        uint16_t *scales = (uint16_t *)malloc(n_tiles * sizeof(uint16_t));
        uint16_t *seeds  = (uint16_t *)malloc(n_seeds * sizeof(uint16_t));
        uint8_t  *striped = (uint8_t *)malloc((size_t)(R / 32u) * (K / 128u) * 2048u);
        CHECK(scales && seeds && striped, "OOM");

        const struct {
            uint16_t rate_q4;
            int open_chain;
            double min_snr;
            const char *label;
        } bcases[] = {
            { 12u, 0, 16.0, "3.00b ring128 (2-pass)" },
            { 12u, 1, 16.0, "3.00b open_seg (1-pass)" },
            { 16u, 0, 18.5, "4.00b ring128 (2-pass)" },
            { 16u, 1, 18.5, "4.00b open_seg (1-pass)" },
        };

        printf("  %-24s | %8s | %11s | %7s | %15s | %11s\n",
               "Config", "Time(ms)", "M steps/s", "SNR(dB)", "GLM-5.3-Flash", "DSV4.1-544B");
        printf("  -------------------------+----------+-------------+---------+-----------------+------------\n");

        for (size_t ci = 0; ci < sizeof(bcases) / sizeof(bcases[0]); ++ci) {
            float snr_db = 0.0f;
            // Warmup (ensures reusable Metal buffers are allocated)
            CHECK(sioq_gpu_encode_matrix_p1(
                      ctx, W, R, K, bcases[ci].rate_q4, bcases[ci].open_chain, (uint32_t)SIOQ_CB_POP25,
                      0x1111ULL, 0x2222ULL, striped, scales,
                      bcases[ci].open_chain ? seeds : NULL, &snr_db) == SIOQ_OK,
                  "warmup failed");

            // Timed runs (end-to-end including FWHT-2D + Viterbi + Stripe Pack + host copy)
            const int reps = 3;
            double best_s = 1e9;
            for (int r = 0; r < reps; ++r) {
                double t0 = wall_sec();
                CHECK(sioq_gpu_encode_matrix_p1(
                          ctx, W, R, K, bcases[ci].rate_q4, bcases[ci].open_chain, (uint32_t)SIOQ_CB_POP25,
                          0x1111ULL, 0x2222ULL, striped, scales,
                          bcases[ci].open_chain ? seeds : NULL, NULL) == SIOQ_OK,
                      "timed encode failed");
                double dt = wall_sec() - t0;
                if (dt < best_s) best_s = dt;
            }
            const double msteps = weights / best_s / 1e6;
            const double glm_min = (304.41e9 / (msteps * 1e6)) / 60.0;
            const double dsv_min = (543.58e9 / (msteps * 1e6)) / 60.0;
            printf("  %-24s | %8.2f | %11.2f | %7.2f | %8.1f min | %8.1f min\n",
                   bcases[ci].label, best_s * 1e3, msteps, snr_db, glm_min, dsv_min);
            CHECK((double)snr_db >= bcases[ci].min_snr,
                  "%s SNR %.2f < %.2f dB", bcases[ci].label, snr_db, bcases[ci].min_snr);
        }

        free(striped);
        free(seeds);
        free(scales);
        free(W);
    }

    // ------------------------------------------------------------------------
    // 5. v0.9.2 LS Scale Refit & 16-Bit (65,536-State) GPU Viterbi Gate
    // ------------------------------------------------------------------------
    printf("\n[5/6] v0.9.2 LS Scale Refit + 16-Bit GPU POP25 Viterbi Parity & Gain (256 x 512)...\n");
    {
        const uint32_t R = 256u, K = 512u;
        float *W = (float *)malloc((size_t)R * K * sizeof(float));
        CHECK(W != NULL, "OOM");
        for (size_t i = 0; i < (size_t)R * K; ++i) {
            W[i] = rng_normal(&rng) * 0.04f;
        }
        const uint32_t n_tiles = (R / 128u) * (K / 128u);
        uint16_t *scales = (uint16_t *)malloc(n_tiles * sizeof(uint16_t));
        uint16_t *seeds  = (uint16_t *)malloc((size_t)R * (K / 128u) * sizeof(uint16_t));
        CHECK(scales && seeds, "OOM");

        const uint16_t rates[] = { 8u, 10u, 12u, 16u };
        for (size_t ri = 0; ri < sizeof(rates) / sizeof(rates[0]); ++ri) {
            const uint16_t rq = rates[ri];
            const size_t sb = (size_t)(R / 32u) * (K / 128u) * sioq_ring128_group_bytes((sioq_rate_q4_t)rq);
            uint8_t *striped = (uint8_t *)malloc(sb);
            CHECK(striped != NULL, "OOM");

            float snr12_nols = 0.0f, snr12_ls = 0.0f, snr16_ls = 0.0f;
            CHECK(sioq_gpu_encode_matrix_p1_ex(
                      ctx, W, R, K, R, 0u, rq, 12u, 0, 0, (uint32_t)SIOQ_CB_POP25,
                      0x5102ULL, 0x9922ULL, striped, scales, NULL, NULL, NULL, &snr12_nols) == SIOQ_OK,
                  "12b no-LS failed");
            CHECK(sioq_gpu_encode_matrix_p1_ex(
                      ctx, W, R, K, R, 0u, rq, 12u, 0, 1, (uint32_t)SIOQ_CB_POP25,
                      0x5102ULL, 0x9922ULL, striped, scales, NULL, NULL, NULL, &snr12_ls) == SIOQ_OK,
                  "12b LS failed");
            CHECK(snr12_ls >= snr12_nols - 0.01f,
                  "LS refit regressed rate_q4=%u: %.3f < %.3f", rq, snr12_ls, snr12_nols);

            double t0 = wall_sec();
            CHECK(sioq_gpu_encode_matrix_p1_ex(
                      ctx, W, R, K, R, 0u, rq, 16u, 0, 1, (uint32_t)SIOQ_CB_POP25,
                      0x5102ULL, 0x9922ULL, striped, scales, NULL, NULL, NULL, &snr16_ls) == SIOQ_OK,
                  "16b LS failed");
            double dt_ms = (wall_sec() - t0) * 1e3;

            uint32_t cl16 = 0u, tot16 = 0u;
            double cpu16 = verify_full_decode_and_closure_ex(
                W, striped, scales, NULL, R, K, rq, 16u, 0, (uint32_t)SIOQ_CB_POP25,
                0x5102ULL, 0x9922ULL, &cl16, &tot16);

            printf("  %4.2fb ring128 | 12b=%6.2f -> +LS=%6.2f (%+.2f) | 16b+LS=%6.2f (cpu=%6.2f, gain=%+.2f dB, closed=%u/%u, %.1f ms) -> PASS\n",
                   (double)rq * 0.25, snr12_nols, snr12_ls, snr12_ls - snr12_nols,
                   snr16_ls, cpu16, cpu16 - snr12_ls, cl16, tot16, dt_ms);

            CHECK(cl16 == tot16, "16b ring128 closure failed: %u/%u", cl16, tot16);
            CHECK(fabs((double)snr16_ls - cpu16) < 0.05,
                  "16b GPU SNR %.3f != CPU decode SNR %.3f", snr16_ls, cpu16);
            CHECK(cpu16 > (double)snr12_ls + 0.30,
                  "16b gain too small at rate_q4=%u: %.2f vs %.2f", rq, cpu16, snr12_ls);
            free(striped);
        }

        /* Also verify 16-bit open_seg @ 3.00b */
        {
            const size_t sb = (size_t)(R / 32u) * (K / 128u) * sioq_ring128_group_bytes(SIOQ_RATE_300);
            uint8_t *striped = (uint8_t *)malloc(sb);
            float snr16_open = 0.0f;
            CHECK(sioq_gpu_encode_matrix_p1_ex(
                      ctx, W, R, K, R, 0u, 12u, 16u, 1, 1, (uint32_t)SIOQ_CB_POP25,
                      0x5102ULL, 0x9922ULL, striped, scales, seeds, NULL, NULL, &snr16_open) == SIOQ_OK,
                  "16b open_seg failed");
            uint32_t cl = 0u, tot = 0u;
            double cpu16 = verify_full_decode_and_closure_ex(
                W, striped, scales, seeds, R, K, 12u, 16u, 1, (uint32_t)SIOQ_CB_POP25,
                0x5102ULL, 0x9922ULL, &cl, &tot);
            printf("  3.00b open_seg| 16b+LS=%6.2f (cpu=%6.2f) -> PASS\n", snr16_open, cpu16);
            CHECK(fabs((double)snr16_open - cpu16) < 0.05, "16b open_seg GPU/CPU mismatch");
            free(striped);
        }

        free(seeds);
        free(scales);
        free(W);
    }

    printf("\n[6/6] Destroying GPU encoder context...\n");
    sioq_gpu_enc_destroy(ctx);
    printf("=== ALL GPU ENCODER TESTS PASSED ===\n");
    return 0;
}
