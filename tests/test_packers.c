#define _POSIX_C_SOURCE 200809L

#include "sioq_packers.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Deterministic xorshift64* PRNG for reproducible tests */
static uint64_t rng_next(uint64_t *state) {
    uint64_t x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * 2685821657736338717ULL;
}

static double rng_uniform01(uint64_t *state) {
    return (double)(rng_next(state) >> 11) * (1.0 / 9007199254740992.0);
}

/* Convert float to FP8 E4M3FN byte (1 sign, 4 exp bias=7, 3 mantissa, max=448.0) */
static uint8_t float_to_fp8_e4m3(float x) {
    uint8_t sign = 0u;
    if (x < 0.0f) {
        sign = 0x80u;
        x = -x;
    }
    if (x == 0.0f) {
        return sign;
    }
    if (x > 448.0f) {
        x = 448.0f;
    }
    /* Smallest normal is 2^-6 = 0.015625; subnormals are k * 2^-9 */
    if (x < 0.015625f) {
        int m = (int)lrintf(x * 512.0f);
        if (m > 7) {
            return (uint8_t)(sign | 0x08u); /* 2^-6 */
        }
        return (uint8_t)(sign | (uint8_t)m);
    }
    int e = 0;
    float frac = frexpf(x, &e); /* x = frac * 2^e, frac in [0.5, 1.0) */
    int exp_unbiased = e - 1;
    float sig = frac * 2.0f - 1.0f; /* in [0, 1) */
    int m = (int)lrintf(sig * 8.0f);
    if (m == 8) {
        m = 0;
        exp_unbiased++;
    }
    int exp_biased = exp_unbiased + 7;
    if (exp_biased <= 0) {
        return sign;
    }
    if (exp_biased >= 15) {
        exp_biased = 15;
        if (m > 6) {
            m = 6; /* 0x7F is NaN in E4M3FN */
        }
    }
    return (uint8_t)(sign | ((uint8_t)exp_biased << 3) | (uint8_t)m);
}

static double shannon_entropy_bits(const uint8_t *data, size_t len) {
    uint64_t hist[256];
    memset(hist, 0, sizeof(hist));
    for (size_t i = 0u; i < len; i++) {
        hist[data[i]]++;
    }
    double h = 0.0;
    for (uint32_t s = 0u; s < 256u; s++) {
        if (hist[s] > 0u) {
            double p = (double)hist[s] / (double)len;
            h -= p * log2(p);
        }
    }
    return h;
}

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da < db) ? -1 : (da > db) ? 1 : 0;
}

/* =========================================================================
 * UE8M0 Tests
 * ========================================================================= */

static void verify_ue8m0_roundtrip(const uint8_t *scales, uint32_t n,
                                   const uint8_t *forced_dict,
                                   sioq_ue8m0_packed_t *out_p) {
    sioq_ue8m0_packed_t local;
    sioq_ue8m0_packed_t *p = (out_p != NULL) ? out_p : &local;

    sioq_status_t st = sioq_ue8m0_pack(scales, n, forced_dict, p);
    assert(st == SIOQ_OK);

    uint8_t *dec = (n > 0u) ? (uint8_t *)malloc((size_t)n) : NULL;
    assert(n == 0u || dec != NULL);

    st = sioq_ue8m0_decode_all(p, dec);
    assert(st == SIOQ_OK);

    for (uint32_t i = 0u; i < n; i++) {
        assert(dec[i] == scales[i]);
        uint8_t one = sioq_ue8m0_decode_one(p, i);
        assert(one == scales[i]);
    }

    free(dec);
    if (out_p == NULL) {
        sioq_ue8m0_free(p);
    }
}

static void test_ue8m0_bit_positions_and_patterns(void) {
    const uint8_t dict[3] = {120u, 121u, 122u};

    /* Test all 16 positions b = 0..15 across multiple superblocks (384 scales) */
    const uint32_t N = 384u;
    uint8_t buf[384];

    /* Pattern 1: 0 escapes (all dictionary entries) */
    for (uint32_t i = 0u; i < N; i++) {
        buf[i] = dict[i % 3u];
    }
    sioq_ue8m0_packed_t p;
    verify_ue8m0_roundtrip(buf, N, dict, &p);
    assert(p.is_raw == 0u && p.num_exceptions == 0u);
    sioq_ue8m0_free(&p);

    /* Pattern 2: single escape at each position b = 0..15 in every word */
    for (uint32_t b = 0u; b < 16u; b++) {
        for (uint32_t i = 0u; i < N; i++) {
            if ((i & 15u) == b) {
                buf[i] = (uint8_t)(200u + ((i >> 4) & 31u));
            } else {
                buf[i] = dict[(i + b) % 3u];
            }
        }
        verify_ue8m0_roundtrip(buf, N, dict, &p);
        assert(p.is_raw == 0u);
        assert(p.num_exceptions == N / 16u);
        sioq_ue8m0_free(&p);
    }

    /* Pattern 3: alternating escapes (50% exceptions -> packed 78% < 100%, stays packed!) */
    for (uint32_t phase = 0u; phase < 2u; phase++) {
        for (uint32_t i = 0u; i < N; i++) {
            if ((i & 1u) == phase) {
                buf[i] = (uint8_t)((i * 37u + 5u) & 0xFFu);
                if (buf[i] == 120u || buf[i] == 121u || buf[i] == 122u) {
                    buf[i] = 250u;
                }
            } else {
                buf[i] = dict[i % 3u];
            }
        }
        verify_ue8m0_roundtrip(buf, N, dict, &p);
        assert(p.is_raw == 0u);
        assert(p.num_exceptions == N / 2u);
        sioq_ue8m0_free(&p);
    }

    /* Pattern 4: all 16 positions escaped in first word of each superblock, 0 in rest */
    for (uint32_t i = 0u; i < N; i++) {
        if ((i & 127u) < 16u) {
            buf[i] = (uint8_t)(10u + (i & 15u) + (i >> 7) * 20u);
        } else {
            buf[i] = dict[i % 3u];
        }
    }
    verify_ue8m0_roundtrip(buf, N, dict, &p);
    assert(p.is_raw == 0u);
    assert(p.num_exceptions == 48u);
    sioq_ue8m0_free(&p);

    /* Pattern 5: all 16 positions escaped in EVERY word (100% exceptions -> raw fallback) */
    for (uint32_t i = 0u; i < N; i++) {
        buf[i] = (uint8_t)(50u + (i & 63u));
    }
    verify_ue8m0_roundtrip(buf, N, dict, &p);
    assert(p.is_raw == 1u);
    sioq_ue8m0_free(&p);

    /* Pattern 6: non-aligned lengths & superblock boundary edge cases */
    const uint32_t edge_lens[] = {0u, 1u, 2u, 15u, 16u, 17u, 127u, 128u, 129u, 255u, 256u, 257u};
    uint64_t rng = 0x123456789ABCDEF0ULL;
    for (size_t k = 0u; k < sizeof(edge_lens) / sizeof(edge_lens[0]); k++) {
        uint32_t len = edge_lens[k];
        uint8_t tmp[260];
        for (uint32_t i = 0u; i < len; i++) {
            uint64_t r = rng_next(&rng) % 100u;
            tmp[i] = (r < 85u) ? dict[r % 3u] : (uint8_t)(130u + (i & 63u));
        }
        verify_ue8m0_roundtrip(tmp, len, NULL, NULL);
        verify_ue8m0_roundtrip(tmp, len, dict, NULL);
    }

    printf("[PASS] UE8M0 bit-positions (b=0..15), dense/sparse/boundary patterns\n");
}

static void test_ue8m0_deepseek_and_outlier(void) {
    /* 1. Simulated DeepSeek-V4.1 distribution:
     *    1,000,000 scales: 57.32% 120, 40.23% 121, 1.79% 122, 0.66% random other bytes */
    const uint32_t N = 1000000u;
    uint8_t *scales = (uint8_t *)malloc((size_t)N);
    assert(scales != NULL);

    uint64_t rng = 0xD5E41000CAFEBABEULL;
    for (uint32_t i = 0u; i < N; i++) {
        uint32_t r = (uint32_t)(rng_next(&rng) % 10000u);
        if (r < 5732u) {
            scales[i] = 120u;
        } else if (r < 5732u + 4023u) {
            scales[i] = 121u;
        } else if (r < 5732u + 4023u + 179u) {
            scales[i] = 122u;
        } else {
            uint8_t exc = (uint8_t)(rng_next(&rng) & 0xFFu);
            while (exc == 120u || exc == 121u || exc == 122u) {
                exc = (uint8_t)((exc + 1u) & 0xFFu);
            }
            scales[i] = exc;
        }
    }

    sioq_ue8m0_packed_t p;
    verify_ue8m0_roundtrip(scales, N, NULL, &p);
    assert(p.is_raw == 0u);
    assert(p.dict[0] == 120u && p.dict[1] == 121u && p.dict[2] == 122u);

    size_t packed_sz = sioq_ue8m0_packed_bytes(&p);
    double ratio_pct = 100.0 * (double)packed_sz / (double)N;
    printf("[PASS] UE8M0 DeepSeek-V4.1 (N=%u): packed=%zu B, ratio=%.2f%% (exceptions=%.2f%%)\n",
           N, packed_sz, ratio_pct, 100.0 * (double)p.num_exceptions / (double)N);
    assert(ratio_pct <= 30.0);
    sioq_ue8m0_free(&p);

    /* 2. Worst-case outlier tensor: 61.26% top-3, 38.74% exceptions */
    const uint32_t M = 262144u;
    for (uint32_t i = 0u; i < M; i++) {
        uint32_t r = (uint32_t)(rng_next(&rng) % 10000u);
        if (r < 2800u) {
            scales[i] = 118u;
        } else if (r < 4800u) {
            scales[i] = 119u;
        } else if (r < 6126u) {
            scales[i] = 120u;
        } else {
            uint8_t exc = (uint8_t)(rng_next(&rng) & 0xFFu);
            while (exc == 118u || exc == 119u || exc == 120u) {
                exc = (uint8_t)((exc + 1u) & 0xFFu);
            }
            scales[i] = exc;
        }
    }

    verify_ue8m0_roundtrip(scales, M, NULL, &p);
    size_t outlier_sz = sioq_ue8m0_packed_bytes(&p);
    double outlier_pct = 100.0 * (double)outlier_sz / (double)M;
    printf("[PASS] UE8M0 Outlier Tensor (61.26%% top-3, N=%u): is_raw=%u, packed=%zu B, ratio=%.2f%%\n",
           M, p.is_raw, outlier_sz, outlier_pct);
    assert(outlier_pct < 70.0);
    sioq_ue8m0_free(&p);

    /* 3. Uniform high-entropy tensor (~98.8% exceptions) -> must trigger raw fallback */
    for (uint32_t i = 0u; i < M; i++) {
        scales[i] = (uint8_t)(rng_next(&rng) & 0xFFu);
    }
    verify_ue8m0_roundtrip(scales, M, NULL, &p);
    assert(p.is_raw == 1u);
    size_t raw_sz = sioq_ue8m0_packed_bytes(&p);
    printf("[PASS] UE8M0 High-Entropy Fallback (N=%u): is_raw=%u, packed=%zu B (ratio=%.2f%%)\n",
           M, p.is_raw, raw_sz, 100.0 * (double)raw_sz / (double)M);
    sioq_ue8m0_free(&p);

    free(scales);
}

/* =========================================================================
 * tANS Tests
 * ========================================================================= */

static void test_tans_edge_cases(void) {
    /* 1. Single-symbol constant distribution (freq[c] == 4096, nb == 0) */
    uint8_t const_rows[32 * 256];
    memset(const_rows, 0x42, sizeof(const_rows));
    sioq_tans_model_t model;
    assert(sioq_tans_build_model(const_rows, sizeof(const_rows), &model) == SIOQ_OK);
    assert(model.freq[0x42] == SIOQ_TANS_TABLE_SIZE);
    assert(model.cum_freq[256] == SIOQ_TANS_TABLE_SIZE);

    sioq_tans_table_t tbl;
    assert(sioq_tans_encode_rows(const_rows, 32u, 256u, &model, &tbl) == SIOQ_OK);
    uint8_t out[256];
    for (uint32_t r = 0u; r < 32u; r++) {
        assert(sioq_tans_decode_row(&tbl, r, out) == SIOQ_OK);
        assert(memcmp(out, const_rows + r * 256u, 256u) == 0);
        assert(tbl.row_byte_lens[r] == 3u); /* just 24-bit dual initial state */
    }
    sioq_tans_free(&tbl);

    /* 2. Various short/odd row_lens including 1, 2, 3, 4, 5, 17, 255 */
    uint8_t sample[4096];
    uint64_t rng = 0x55AA112233445566ULL;
    for (size_t i = 0u; i < sizeof(sample); i++) {
        uint32_t r = (uint32_t)(rng_next(&rng) % 100u);
        sample[i] = (r < 60u) ? 10u : (r < 90u) ? 20u : (uint8_t)(30u + (r % 5u));
    }
    assert(sioq_tans_build_model(sample, sizeof(sample), &model) == SIOQ_OK);

    const uint32_t test_lens[] = {1u, 2u, 3u, 4u, 5u, 7u, 17u, 64u, 255u};
    for (size_t k = 0u; k < sizeof(test_lens) / sizeof(test_lens[0]); k++) {
        uint32_t rl = test_lens[k];
        uint32_t nr = 37u;
        uint8_t *in_buf = (uint8_t *)malloc((size_t)nr * (size_t)rl);
        uint8_t *out_buf = (uint8_t *)malloc((size_t)rl);
        assert(in_buf != NULL && out_buf != NULL);

        for (uint32_t r = 0u; r < nr; r++) {
            for (uint32_t i = 0u; i < rl; i++) {
                if (r == 15u || r == 16u) {
                    /* Inject unseen symbol 0xFE to test raw fallback across SB boundary */
                    in_buf[r * rl + i] = (i == 0u) ? 0xFEu : sample[(r * rl + i) % sizeof(sample)];
                } else {
                    in_buf[r * rl + i] = sample[(r * rl + i) % sizeof(sample)];
                }
            }
        }
        assert(sioq_tans_encode_rows(in_buf, nr, rl, &model, &tbl) == SIOQ_OK);
        assert(tbl.row_byte_lens[15] == (uint16_t)(rl + 1u));
        assert(tbl.row_byte_lens[16] == (uint16_t)(rl + 1u));

        for (uint32_t r = 0u; r < nr; r++) {
            assert(sioq_tans_decode_row(&tbl, r, out_buf) == SIOQ_OK);
            assert(memcmp(out_buf, in_buf + (size_t)r * (size_t)rl, (size_t)rl) == 0);
        }
        sioq_tans_free(&tbl);
        free(in_buf);
        free(out_buf);
    }

    printf("[PASS] tANS edge cases (constant, unseen-symbol raw fallback, odd row_lens)\n");
}

static void test_tans_engram_fp8_and_bench(void) {
    const uint32_t NUM_ROWS = 4096u;
    const uint32_t ROW_LEN = SIOQ_TANS_ROW_BYTES; /* 256 */
    const size_t TOTAL_BYTES = (size_t)NUM_ROWS * (size_t)ROW_LEN; /* 1 MiB */

    uint8_t *rows = (uint8_t *)malloc(TOTAL_BYTES);
    assert(rows != NULL);

    /* Generate simulated FP8 E4M3 Engram table (~6.52 bits/B Gaussian distribution).
     * Also replace 16 scattered rows with incompressible uniform random noise
     * to verify mixed compressed + raw fallback roundtrip inside the same table. */
    uint64_t rng = 0xE431E43100001234ULL;
    const float sigma = 448.0f / 5.2f;
    for (uint32_t r = 0u; r < NUM_ROWS; r++) {
        uint8_t *dst = rows + (size_t)r * (size_t)ROW_LEN;
        if ((r % 257u) == 17u) {
            /* Incompressible uniform random row */
            for (uint32_t i = 0u; i < ROW_LEN; i++) {
                dst[i] = (uint8_t)(rng_next(&rng) & 0xFFu);
            }
        } else {
            for (uint32_t i = 0u; i < ROW_LEN; i += 2u) {
                double u1 = rng_uniform01(&rng);
                double u2 = rng_uniform01(&rng);
                if (u1 < 1e-12) {
                    u1 = 1e-12;
                }
                double rad = sqrt(-2.0 * log(u1));
                double theta = 6.28318530717958647692 * u2;
                float g0 = (float)(rad * cos(theta)) * sigma;
                float g1 = (float)(rad * sin(theta)) * sigma;
                dst[i] = float_to_fp8_e4m3(g0);
                if (i + 1u < ROW_LEN) {
                    dst[i + 1u] = float_to_fp8_e4m3(g1);
                }
            }
        }
    }

    double ent = shannon_entropy_bits(rows, TOTAL_BYTES);

    sioq_tans_model_t model;
    assert(sioq_tans_build_model(rows, TOTAL_BYTES, &model) == SIOQ_OK);

    uint32_t freq_sum = 0u;
    for (uint32_t s = 0u; s < 256u; s++) {
        freq_sum += model.freq[s];
    }
    assert(freq_sum == SIOQ_TANS_TABLE_SIZE);

    sioq_tans_table_t tbl;
    assert(sioq_tans_encode_rows(rows, NUM_ROWS, ROW_LEN, &model, &tbl) == SIOQ_OK);

    /* Count raw fallback rows (must include the incompressible noise rows) */
    uint32_t raw_rows = 0u;
    for (uint32_t r = 0u; r < NUM_ROWS; r++) {
        if (tbl.row_byte_lens[r] == (uint16_t)(ROW_LEN + 1u)) {
            raw_rows++;
        }
    }
    assert(raw_rows >= 15u);

    /* Exhaustive bit-exact roundtrip on ALL 4,096 rows (sequential + permuted order) */
    uint8_t decoded[SIOQ_TANS_ROW_BYTES];
    for (uint32_t r = 0u; r < NUM_ROWS; r++) {
        assert(sioq_tans_decode_row(&tbl, r, decoded) == SIOQ_OK);
        assert(memcmp(decoded, rows + (size_t)r * (size_t)ROW_LEN, ROW_LEN) == 0);
    }

    uint32_t stride = 1031u; /* coprime to 4096 */
    for (uint32_t k = 0u; k < NUM_ROWS; k++) {
        uint32_t r = (k * stride) & (NUM_ROWS - 1u);
        assert(sioq_tans_decode_row(&tbl, r, decoded) == SIOQ_OK);
        assert(memcmp(decoded, rows + (size_t)r * (size_t)ROW_LEN, ROW_LEN) == 0);
    }

    size_t total_comp = sioq_tans_total_bytes(&tbl);
    double ratio_pct = 100.0 * (double)total_comp / (double)TOTAL_BYTES;
    double savings_pct = 100.0 - ratio_pct;
    printf("[PASS] tANS FP8 Engram (4096x256B = 1 MiB, H=%.2f b/B): total=%zu B (stream=%zu B), "
           "ratio=%.2f%%, savings=%.2f%% (raw_rows=%u)\n",
           ent, total_comp, tbl.stream_bytes, ratio_pct, savings_pct, raw_rows);
    assert(savings_pct >= 14.0);

    /* Benchmark: decode 48 random 256B rows (1 DeepSeek-V4.1 Engram token) x 1,000 iterations */
    const uint32_t BATCH = 48u;
    const uint32_t ITERS = 1000u;
    uint32_t indices[48];
    double times_us[1000];
    uint8_t batch_out[48 * SIOQ_TANS_ROW_BYTES];

    /* Warmup */
    for (uint32_t w = 0u; w < 50u; w++) {
        for (uint32_t j = 0u; j < BATCH; j++) {
            uint32_t idx = (uint32_t)(rng_next(&rng) & (NUM_ROWS - 1u));
            assert(sioq_tans_decode_row(&tbl, idx, batch_out + j * ROW_LEN) == SIOQ_OK);
        }
    }

    volatile uint64_t sink = 0u;
    for (uint32_t it = 0u; it < ITERS; it++) {
        for (uint32_t j = 0u; j < BATCH; j++) {
            indices[j] = (uint32_t)(rng_next(&rng) & (NUM_ROWS - 1u));
        }
        double t0 = now_us();
        for (uint32_t j = 0u; j < BATCH; j++) {
            sioq_tans_decode_row(&tbl, indices[j], batch_out + j * ROW_LEN);
        }
        double t1 = now_us();
        times_us[it] = t1 - t0;
        sink += batch_out[(it * 13u) % sizeof(batch_out)];
    }
    (void)sink;

    qsort(times_us, ITERS, sizeof(double), cmp_double);
    double p50_us = times_us[ITERS / 2u];
    double p95_us = times_us[(ITERS * 95u) / 100u];
    double p99_us = times_us[(ITERS * 99u) / 100u];
    double bw_gbs = ((double)(BATCH * ROW_LEN) / (p50_us * 1e-6)) / 1e9;

    printf("[PASS] tANS 48-row (12 KiB) Engram decode latency over %u iters: "
           "median=%.2f us, p95=%.2f us, p99=%.2f us (%.2f GB/s)\n",
           ITERS, p50_us, p95_us, p99_us, bw_gbs);
#if defined(__SANITIZE_ADDRESS__)
    const double p50_limit_us = 250.0;
#elif defined(__has_feature)
#  if __has_feature(address_sanitizer)
    const double p50_limit_us = 250.0;
#  else
    const double p50_limit_us = 50.0;
#  endif
#else
    const double p50_limit_us = 50.0;
#endif
    assert(p50_us < p50_limit_us);

    sioq_tans_free(&tbl);
    free(rows);
}

static void test_tans_malformed_and_ue8m0_oob(void) {
    /* 1. Malformed / truncated tANS bitstreams must return errors with zero OOB reads (ASan) */
    uint8_t sample[256];
    for (uint32_t i = 0u; i < 256u; i++) {
        sample[i] = (uint8_t)((i < 180u) ? 10u : (i < 240u) ? 20u : (30u + (i & 7u)));
    }
    sioq_tans_model_t model;
    assert(sioq_tans_build_model(sample, sizeof(sample), &model) == SIOQ_OK);

    sioq_tans_table_t tbl;
    assert(sioq_tans_encode_rows(sample, 1u, 256u, &model, &tbl) == SIOQ_OK);
    uint8_t out[256];

    /* 1a. Truncated compressed row (cur_len = 4 bytes on 256-byte row, stream_bytes = 4) */
    {
        sioq_tans_table_t bad = tbl;
        uint8_t tiny_stream[4] = { 0x12u, 0x34u, 0x56u, 0x78u };
        uint16_t bad_lens[1] = { 4u };
        uint32_t bad_sb[1] = { 0u };
        bad.stream = tiny_stream;
        bad.stream_bytes = sizeof(tiny_stream);
        bad.row_byte_lens = bad_lens;
        bad.sb_byte_offsets = bad_sb;
        assert(sioq_tans_decode_row(&bad, 0u, out) == SIOQ_ERR_INVALID_ARG);
    }
    /* 1b. row_len == 1 with compressed cur_len != row_len + 1 must be rejected (no underflow) */
    {
        sioq_tans_table_t bad = tbl;
        uint8_t tiny_stream[3] = { 0u, 0u, 0u };
        uint16_t bad_lens[1] = { 3u };
        uint32_t bad_sb[1] = { 0u };
        bad.row_len = 1u;
        bad.stream = tiny_stream;
        bad.stream_bytes = sizeof(tiny_stream);
        bad.row_byte_lens = bad_lens;
        bad.sb_byte_offsets = bad_sb;
        assert(sioq_tans_decode_row(&bad, 0u, out) == SIOQ_ERR_INVALID_ARG);
    }
    /* 1c. cur_len > row_len (and != row_len + 1) & cur_len < 3 rejected */
    {
        sioq_tans_table_t bad = tbl;
        uint16_t bad_lens[1] = { 2u };
        uint32_t bad_sb[1] = { 0u };
        bad.row_len = 16u;
        bad.row_byte_lens = bad_lens;
        bad.sb_byte_offsets = bad_sb;
        assert(sioq_tans_decode_row(&bad, 0u, out) == SIOQ_ERR_INVALID_ARG);
        bad_lens[0] = 20u;
        assert(sioq_tans_decode_row(&bad, 0u, out) == SIOQ_ERR_INVALID_ARG);
    }
    sioq_tans_free(&tbl);

    /* 2. Corrupted UE8M0 superblock offsets / num_exceptions must not read OOB */
    {
        const uint8_t dict3[3] = { 120u, 121u, 122u };
        uint8_t scales[128];
        for (uint32_t i = 0u; i < 128u; i++) scales[i] = (i == 7u) ? 200u : dict3[i % 3u];
        sioq_ue8m0_packed_t p;
        assert(sioq_ue8m0_pack(scales, 128u, dict3, &p) == SIOQ_OK);
        assert(p.is_raw == 0u && p.num_exceptions == 1u);

        uint32_t saved_off = p.sb_exc_offsets[0];
        p.sb_exc_offsets[0] = 999999u;
        assert(sioq_ue8m0_decode_one(&p, 7u) == 0u);
        uint8_t dec[128];
        assert(sioq_ue8m0_decode_all(&p, dec) == SIOQ_ERR_INVALID_ARG);

        p.sb_exc_offsets[0] = saved_off;
        uint32_t saved_exc = p.num_exceptions;
        p.num_exceptions = 0u;
        assert(sioq_ue8m0_decode_one(&p, 7u) == 0u);
        assert(sioq_ue8m0_decode_all(&p, dec) == SIOQ_ERR_INVALID_ARG);
        p.num_exceptions = saved_exc;

        sioq_ue8m0_free(&p);
    }
    printf("[PASS] Malformed tANS & corrupted UE8M0 OOB guards verified under ASan\n");
}

int main(void) {
    printf("=== SIOQ L0 Lossless Packers Test Suite ===\n");
    test_ue8m0_bit_positions_and_patterns();
    test_ue8m0_deepseek_and_outlier();
    test_tans_edge_cases();
    test_tans_malformed_and_ue8m0_oob();
    test_tans_engram_fp8_and_bench();
    printf("=== ALL PACKER TESTS PASSED ===\n");
    return 0;
}
