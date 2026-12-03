#include "sioq_format.h"
#include "sioq_math.h"
#include "sioq_trellis.h"
#include "sioq_packers.h"
#include "sioq_scheduler.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint64_t rng_state = 0x123456789ABCDEF0ULL;
static inline uint64_t rng_u64(void) {
    uint64_t z = (rng_state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static inline double rng_u01(void) {
    return (double)(rng_u64() >> 11) * (1.0 / 9007199254740992.0);
}
static float rng_gauss(void) {
    double u1 = rng_u01(); if (u1 < 1e-12) u1 = 1e-12;
    double u2 = rng_u01();
    return (float)(sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2));
}

static void bench_fwht(void) {
    float tile[128 * 128];
    float sl[128], sr[128];
    sioq_gen_signs(11, 128, sl);
    sioq_gen_signs(22, 128, sr);
    for (int i = 0; i < 128 * 128; i++) tile[i] = rng_gauss();

    const int iters = 200;
    double t0 = now_sec();
    for (int i = 0; i < iters; i++) {
        sioq_fwht128_2d_forward(tile, sl, sr);
    }
    double dt = now_sec() - t0;
    double tiles_per_s = (double)iters / dt;
    double weights_m_s = tiles_per_s * (128.0 * 128.0) / 1e6;
    printf("[FWHT-128 2D]  %.1f tiles/s  (%.1f M weights/s, %.3f ms/tile)\n",
           tiles_per_s, weights_m_s, (dt / iters) * 1e3);
}

static void bench_trellis(void) {
    float lut12[4096];
    float lut16[65536];
    sioq_codebook_fill_lut12(SIOQ_CB_EXL3_HASH16, lut12);
    sioq_codebook_fill_lut16(SIOQ_CB_EXL3_HASH16, lut16);

    float w[128];
    for (int i = 0; i < 128; i++) w[i] = rng_gauss();

    const sioq_rate_q4_t rates[] = { SIOQ_RATE_200, SIOQ_RATE_300, SIOQ_RATE_400 };
    const char *rnames[] = { "2.00", "3.00", "4.00" };

    printf("\n[Trellis Single-Core Encoder Throughput (128-weight rings & 1-pass open chains)]\n");
    printf("  %-6s %-6s %-10s | %12s | %9s | %10s\n",
           "Rate", "State", "Mode", "Steps/s/core", "SNR (dB)", "Closed");
    printf("  ---------------------------------------------------------------\n");

    for (size_t ri = 0; ri < 3; ri++) {
        for (int sb_idx = 0; sb_idx < 2; sb_idx++) {
            uint16_t sb = (sb_idx == 0) ? 12u : 16u;
            const float *lut = (sb == 12u) ? lut12 : lut16;
            for (int open = 0; open < 2; open++) {
                sioq_trellis_cfg_t cfg = {
                    .rate_q4 = rates[ri],
                    .state_bits = sb,
                    .codebook = SIOQ_CB_EXL3_HASH16,
                    .open_chain = (open != 0),
                    .max_closures = 2,
                    .scale_override = 1.0f
                };
                int iters = (sb == 12u) ? 40 : 4;
                uint32_t words[16];
                uint16_t seed = 0;
                bool closed = false;
                uint32_t n_closed = 0;

                double t0 = now_sec();
                for (int it = 0; it < iters; it++) {
                    sioq_trellis_encode_128(w, &cfg, lut, 1.0f, words, &seed, &closed);
                    if (closed) n_closed++;
                }
                double dt = now_sec() - t0;
                float dec[128];
                sioq_trellis_decode_128(words, seed, &cfg, lut, 1.0f, dec);
                double sig = 0.0, err = 0.0;
                for (int i = 0; i < 128; i++) {
                    sig += (double)w[i] * w[i];
                    double d = (double)w[i] - dec[i];
                    err += d * d;
                }
                double snr = 10.0 * log10(sig / (err + 1e-18));
                double steps_s = ((double)iters * 128.0) / dt;
                printf("  %-6s %-6u %-10s | %12.0f | %9.2f | %4u/%-4d\n",
                       rnames[ri], sb, open ? "open-1pass" : "ring128",
                       steps_s, snr, n_closed, iters);
            }
        }
    }
}

static void bench_packers(void) {
    printf("\n[L0 Lossless Packers: UE8M0 Top-3 Popcount & 256B Row-tANS Engram]\n");
    const uint32_t n_scales = 1000000u;
    uint8_t *scales = (uint8_t *)malloc(n_scales);
    uint8_t *decoded = (uint8_t *)malloc(n_scales);
    for (uint32_t i = 0; i < n_scales; i++) {
        double r = rng_u01();
        if (r < 0.5732) scales[i] = 120u;
        else if (r < 0.9755) scales[i] = 121u;
        else if (r < 0.9934) scales[i] = 122u;
        else scales[i] = (uint8_t)(113u + (rng_u64() % 12u));
    }
    const uint8_t gdict[3] = { 120u, 121u, 122u };
    sioq_ue8m0_packed_t pk;
    double t0 = now_sec();
    sioq_ue8m0_pack(scales, n_scales, gdict, &pk);
    double t_pack = now_sec() - t0;

    t0 = now_sec();
    for (int r = 0; r < 10; r++) {
        sioq_ue8m0_decode_all(&pk, decoded);
    }
    double t_dec = (now_sec() - t0) / 10.0;
    size_t pk_bytes = sioq_ue8m0_packed_bytes(&pk);
    printf("  UE8M0 (1M scales, 99.34%% top-3): %zu -> %zu B (%.2f%%, -%.2f%% saved) | pack %.2f GB/s | decode %.2f GB/s\n",
           (size_t)n_scales, pk_bytes,
           100.0 * (double)pk_bytes / (double)n_scales,
           100.0 * (1.0 - (double)pk_bytes / (double)n_scales),
           ((double)n_scales / 1e9) / t_pack,
           ((double)n_scales / 1e9) / t_dec);
    sioq_ue8m0_free(&pk);
    free(scales);
    free(decoded);

    /* 256B Row-Framed tANS benchmark (DeepSeek-V4.1 Engram 48 rows/token) */
    const uint32_t n_rows = 4096u;
    const uint32_t row_len = 256u;
    uint8_t *engram = (uint8_t *)malloc((size_t)n_rows * row_len);
    for (size_t i = 0; i < (size_t)n_rows * row_len; i++) {
        /* Simulated FP8 E4M3 Gaussian weight byte distribution (~6.5 b/B entropy) */
        float g = rng_gauss();
        uint8_t sign = (g < 0.0f) ? 0x80u : 0x00u;
        float a = fabsf(g);
        int exp = (int)floorf(log2f(a + 1e-4f)) + 7;
        if (exp < 0) exp = 0;
        if (exp > 14) exp = 14;
        uint8_t mant = (uint8_t)(rng_u64() & 7u);
        engram[i] = (uint8_t)(sign | ((uint8_t)exp << 3) | mant);
    }
    sioq_tans_model_t model;
    sioq_tans_table_t tbl;
    sioq_tans_build_model(engram, (size_t)n_rows * row_len, &model);
    sioq_tans_encode_rows(engram, n_rows, row_len, &model, &tbl);
    size_t tot_comp = sioq_tans_total_bytes(&tbl);

    uint8_t row_out[256];
    const int tok_iters = 500;
    t0 = now_sec();
    for (int it = 0; it < tok_iters; it++) {
        for (int k = 0; k < 48; k++) {
            uint32_t rid = (uint32_t)((it * 48 + k * 73) % n_rows);
            sioq_tans_decode_row(&tbl, rid, row_out);
        }
    }
    double us_per_48 = ((now_sec() - t0) / (double)tok_iters) * 1e6;
    printf("  Row-tANS (4096 x 256B FP8):      %zu -> %zu B (%.2f%%, -%.2f%% saved) | 48-row token decode: %.2f us\n",
           (size_t)n_rows * row_len, tot_comp,
           100.0 * (double)tot_comp / ((double)n_rows * row_len),
           100.0 * (1.0 - (double)tot_comp / ((double)n_rows * row_len)),
           us_per_48);

    sioq_tans_free(&tbl);
    free(engram);
}

static void bench_moe_grouping(void) {
    printf("\n[Concurrency-First Decode Row-by-Expert Grouping (GLM-5.3-Flash: E=288, topk=8)]\n");
    const uint32_t E = 288u, topk = 8u;
    const uint32_t R_vals[] = { 1, 4, 8, 16, 32, 64 };
    sioq_moe_job_t jobs[512];
    uint32_t rows_buf[64 * 8];
    float wts_buf[64 * 8];
    uint32_t picks[64 * 8];
    float weights[64 * 8];

    for (size_t ri = 0; ri < 6; ri++) {
        uint32_t R = R_vals[ri];
        for (uint32_t r = 0; r < R; r++) {
            uint8_t used[288] = {0};
            for (uint32_t k = 0; k < topk; k++) {
                uint32_t e;
                do {
                    /* Mild Zipfian skew (half from top 64 hot experts) */
                    e = (rng_u01() < 0.5) ? (uint32_t)(rng_u64() % 64u) : (uint32_t)(rng_u64() % E);
                } while (used[e]);
                used[e] = 1;
                picks[r * topk + k] = e;
                weights[r * topk + k] = 1.0f / (float)topk;
            }
        }
        sioq_moe_plan_t plan;
        sioq_moe_group_decode(picks, weights, R, topk, E, jobs, rows_buf, wts_buf, &plan);
        printf("  R=%2u: %3u assignments -> %3u distinct experts (%3u M=16 tiles) | weight bytes saved: %5.1f%%\n",
               R, plan.total_assignments, plan.num_active_experts, plan.total_m16_tiles,
               plan.weight_read_saving * 100.0);
    }
}

int main(void) {
    printf("=== SIOQ v0.5 CPU / NEON / Accelerate Benchmark Suite ===\n");
    bench_fwht();
    bench_trellis();
    bench_packers();
    bench_moe_grouping();
    return 0;
}
