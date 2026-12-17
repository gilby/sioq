#define _POSIX_C_SOURCE 200809L

#include "sioq_format.h"
#include "sioq_math.h"
#include "sioq_tp.h"
#include "sioq_trellis.h"

#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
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

static uint32_t ref_crc32c_bit(const uint8_t *data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; i++) {
        crc ^= (uint32_t)data[i];
        for (int b = 0; b < 8; b++) {
            crc = (crc >> 1) ^ ((crc & 1u) ? 0x82F63B78u : 0u);
        }
    }
    return ~crc;
}

static uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

static double rand_uniform01(uint64_t *s) {
    return ((double)(xorshift64(s) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}

static double rand_normal(uint64_t *s) {
    double u1 = rand_uniform01(s);
    double u2 = rand_uniform01(s);
    return sqrt(-2.0 * log(u1)) * cos(6.2831853071795864769 * u2);
}

static void test_crc32c_and_rates(void) {
    const char *vec = "123456789";
    uint32_t c = sioq_crc32c(vec, 9u, 0u);
    CHECK(c == 0xE3069283u, "CRC32C(\"123456789\") = 0x%08X, expected 0xE3069283", c);

    /* Incremental check */
    uint32_t c1 = sioq_crc32c(vec, 4u, 0u);
    uint32_t c2 = sioq_crc32c(vec + 4u, 5u, c1);
    CHECK(c2 == 0xE3069283u, "Incremental CRC32C mismatch: 0x%08X", c2);

    /* Bitwise reference check across varied sizes */
    uint8_t buf[1024];
    uint64_t rng = 0x123456789ABCDEF0ULL;
    for (size_t i = 0; i < sizeof(buf); i++) {
        buf[i] = (uint8_t)(xorshift64(&rng) & 0xFFu);
    }
    const size_t lens[] = {0u, 1u, 3u, 7u, 16u, 63u, 255u, 1024u};
    for (size_t k = 0; k < sizeof(lens) / sizeof(lens[0]); k++) {
        uint32_t fast = sioq_crc32c(buf, lens[k], 0u);
        uint32_t ref = ref_crc32c_bit(buf, lens[k]);
        CHECK(fast == ref, "CRC32C len=%zu mismatch: fast=0x%08X ref=0x%08X",
              lens[k], fast, ref);
    }

    /* Ring128 group bytes for all 11 valid SIOQ v0.6 rates and invalid rates */
    const sioq_rate_q4_t valid_rates[11] = {
        SIOQ_RATE_150, SIOQ_RATE_175,
        SIOQ_RATE_200, SIOQ_RATE_225, SIOQ_RATE_250, SIOQ_RATE_275,
        SIOQ_RATE_300, SIOQ_RATE_325, SIOQ_RATE_350, SIOQ_RATE_400,
        SIOQ_RATE_500
    };
    const size_t expected_bytes[11] = {
        768u, 896u, 1024u, 1152u, 1280u, 1408u, 1536u, 1664u, 1792u, 2048u, 2560u
    };
    for (size_t i = 0; i < 11; i++) {
        size_t gb = sioq_ring128_group_bytes(valid_rates[i]);
        CHECK(gb == expected_bytes[i], "rate %d: got %zu expected %zu",
              (int)valid_rates[i], gb, expected_bytes[i]);
    }
    CHECK(sioq_ring128_group_bytes(SIOQ_RATE_075) == 384u, "rate 3 (0.75 bpw) should return 384");
    CHECK(sioq_ring128_group_bytes(SIOQ_RATE_100) == 512u, "rate 4 (1.00 bpw) should return 512");
    CHECK(sioq_ring128_group_bytes(SIOQ_RATE_125) == 640u, "rate 5 (1.25 bpw) should return 640");
    CHECK(sioq_ring128_group_bytes((sioq_rate_q4_t)0) == 0u, "rate 0 should return 0");
    CHECK(sioq_ring128_group_bytes((sioq_rate_q4_t)2) == 0u, "rate 2 should return 0");
    CHECK(sioq_ring128_group_bytes((sioq_rate_q4_t)15) == 0u, "rate 15 should return 0");
    CHECK(sioq_ring128_group_bytes((sioq_rate_q4_t)17) == 0u, "rate 17 should return 0");

    printf("[PASS] CRC32C (0x%08X) & ring128 group bytes (11 v0.6 rates: 1.50..5.00 bpw)\n", c);
}

static void flip_byte_in_file(const char *path, off_t offset) {
    int fd = open(path, O_RDWR);
    CHECK(fd >= 0, "open(%s) failed", path);
    if (fd < 0) return;
    uint8_t b = 0;
    ssize_t nr = pread(fd, &b, 1u, offset);
    CHECK(nr == 1, "pread failed");
    b ^= 0x01u;
    ssize_t nw = pwrite(fd, &b, 1u, offset);
    CHECK(nw == 1, "pwrite failed");
    close(fd);
}

static void test_container_multishard_roundtrip(void) {
    char dir_path[256];
    snprintf(dir_path, sizeof(dir_path), "/tmp/sioq_test_fmt_%ld", (long)getpid());

    /* Force 3+ shards with max_shard_bytes = 64 KiB */
    const uint64_t shard_cap = 65536ULL;
    sioq_writer_t *w = NULL;
    sioq_status_t st = sioq_writer_open(dir_path, SIOQ_PROFILE_P1_TRELLIS, shard_cap, &w);
    CHECK(st == SIOQ_OK && w != NULL, "sioq_writer_open failed: %d", (int)st);
    if (st != SIOQ_OK || !w) return;

    /* Prepare 5 deterministic tensors (each 20..28 KiB data + optional scales/aux -> forces >= 4 shards) */
    uint8_t *t_data[5];
    uint8_t *t_scales[5];
    uint8_t *t_aux[5];
    size_t d_lens[5] = {24576u, 28672u, 20480u, 32768u, 18432u};
    size_t s_lens[5] = {1024u,  2048u,  0u,     512u,   4096u};
    size_t a_lens[5] = {256u,   0u,     128u,   0u,     512u};
    const char *names[5] = {
        "layers.0.self_attn.q_proj",
        "layers.0.mlp.experts.gate_up",
        "layers.0.mlp.experts.down",
        "layers.1.self_attn.v_proj_p3",
        "layers.1.engram.table"
    };
    const sioq_tier_t tiers[5] = {
        SIOQ_TIER_TRELLIS_I8,
        SIOQ_TIER_TRELLIS_I8,
        SIOQ_TIER_MXFP4,
        SIOQ_TIER_HI8,
        SIOQ_TIER_ENGRAM_TANS_FP8
    };

    uint64_t rng = 0xCAFEBABE13572468ULL;
    for (int i = 0; i < 5; i++) {
        t_data[i] = (uint8_t *)malloc(d_lens[i]);
        t_scales[i] = s_lens[i] ? (uint8_t *)malloc(s_lens[i]) : NULL;
        t_aux[i] = a_lens[i] ? (uint8_t *)malloc(a_lens[i]) : NULL;
        for (size_t j = 0; j < d_lens[i]; j++) t_data[i][j] = (uint8_t)xorshift64(&rng);
        for (size_t j = 0; j < s_lens[i]; j++) t_scales[i][j] = (uint8_t)xorshift64(&rng);
        for (size_t j = 0; j < a_lens[i]; j++) t_aux[i][j] = (uint8_t)xorshift64(&rng);

        sioq_tensor_desc_t desc;
        memset(&desc, 0, sizeof(desc));
        snprintf(desc.name, sizeof(desc.name), "%s", names[i]);
        desc.tier = (uint32_t)tiers[i];
        desc.act_mode = (tiers[i] == SIOQ_TIER_HI8) ? SIOQ_ACT_I8_ROT : SIOQ_ACT_FP16;
        desc.rotation = SIOQ_ROT_H128;
        desc.scale_mode = (tiers[i] == SIOQ_TIER_HI8) ? SIOQ_SCALE_HI_ROW_F16 : SIOQ_SCALE_TILE128_FP16;
        desc.codebook = (tiers[i] == SIOQ_TIER_TRELLIS_I8) ? SIOQ_CB_POP25 : SIOQ_CB_NONE;
        desc.rate_q4 = SIOQ_RATE_300;
        desc.state_bits = 16u;
        desc.rows = (tiers[i] == SIOQ_TIER_HI8) ? 256u : 1024u;
        desc.cols = (tiers[i] == SIOQ_TIER_HI8) ? 128u : 4096u;
        desc.num_experts = (i == 1 || i == 2) ? 16u : 1u;
        desc.split_k_groups = 4u;
        desc.rot_seed_left = 0x1000ULL + (uint64_t)i;
        desc.rot_seed_right = 0x2000ULL + (uint64_t)i;

        st = sioq_writer_add_tensor(w, &desc,
                                    t_data[i], d_lens[i],
                                    t_scales[i], s_lens[i],
                                    t_aux[i], a_lens[i]);
        CHECK(st == SIOQ_OK, "add_tensor[%d] failed: %d", i, (int)st);
    }

    /* Verify SIOQ_INT8_K_MAX overflow rejection in writer */
    {
        sioq_tensor_desc_t bad_desc;
        memset(&bad_desc, 0, sizeof(bad_desc));
        snprintf(bad_desc.name, sizeof(bad_desc.name), "bad.hi4.overflow");
        bad_desc.tier = SIOQ_TIER_HI4;
        bad_desc.scale_mode = SIOQ_SCALE_HI4_G128_U4;
        bad_desc.rows = 16u;
        bad_desc.cols = SIOQ_INT8_K_MAX + 1u;
        uint8_t dummy[16] = {0};
        st = sioq_writer_add_tensor(w, &bad_desc, dummy, sizeof(dummy), NULL, 0u, NULL, 0u);
        CHECK(st == SIOQ_ERR_OVERFLOW,
              "Expected SIOQ_ERR_OVERFLOW for HI4 cols=%u, got %d",
              bad_desc.cols, (int)st);
    }

    st = sioq_writer_finalize(w);
    CHECK(st == SIOQ_OK, "sioq_writer_finalize failed: %d", (int)st);
    sioq_writer_close(w);

    /* Open zero-copy mmap reader and verify everything */
    sioq_reader_t *r = NULL;
    st = sioq_reader_open(dir_path, &r);
    CHECK(st == SIOQ_OK && r != NULL, "sioq_reader_open failed: %d", (int)st);
    if (st == SIOQ_OK && r) {
        uint32_t nshards = sioq_reader_shard_count(r);
        uint32_t ntensors = sioq_reader_tensor_count(r);
        CHECK(nshards >= 3u, "Expected >= 3 shards, got %u", nshards);
        CHECK(ntensors == 5u, "Expected 5 tensors, got %u", ntensors);
        CHECK(sioq_reader_profile(r) == SIOQ_PROFILE_P1_TRELLIS,
              "Unexpected profile: %d", (int)sioq_reader_profile(r));
        CHECK(sioq_reader_find_tensor(r, "nonexistent.tensor") == NULL,
              "Missing tensor should return NULL");

        for (int i = 0; i < 5; i++) {
            const sioq_tensor_desc_t *d = sioq_reader_find_tensor(r, names[i]);
            CHECK(d != NULL, "Could not find tensor %s", names[i]);
            CHECK(d == sioq_reader_tensor_at(r, (uint32_t)i),
                  "tensor_at(%d) mismatch", i);
            if (!d) continue;

            const void *vd = NULL, *vs = NULL, *va = NULL;
            st = sioq_reader_tensor_views(r, d, &vd, &vs, &va);
            CHECK(st == SIOQ_OK, "tensor_views[%d] failed: %d", i, (int)st);

            /* File offsets must be strictly 16 KiB aligned; mmap pointers are OS-page aligned
             * (16 KiB on Apple Silicon, 4 KiB on 4 KiB-page Linux). */
            const size_t os_page = (size_t)sysconf(_SC_PAGESIZE);
            const size_t ptr_align = (os_page < SIOQ_PAGE_ALIGN) ? os_page : SIOQ_PAGE_ALIGN;
            CHECK((d->data_offset % SIOQ_PAGE_ALIGN) == 0u,
                  "tensor[%d] data_offset %llu not 16KiB aligned", i, (unsigned long long)d->data_offset);
            CHECK(vd != NULL && (((uintptr_t)vd % ptr_align) == 0u),
                  "tensor[%d] data ptr %p not %zuB page aligned", i, vd, ptr_align);
            CHECK(memcmp(vd, t_data[i], d_lens[i]) == 0,
                  "tensor[%d] data payload mismatch", i);

            if (s_lens[i] > 0u) {
                CHECK((d->scale_offset % SIOQ_PAGE_ALIGN) == 0u,
                      "tensor[%d] scale_offset %llu not 16KiB aligned", i, (unsigned long long)d->scale_offset);
                CHECK(vs != NULL && (((uintptr_t)vs % ptr_align) == 0u),
                      "tensor[%d] scales ptr %p not %zuB page aligned", i, vs, ptr_align);
                CHECK(memcmp(vs, t_scales[i], s_lens[i]) == 0,
                      "tensor[%d] scales payload mismatch", i);
            } else {
                CHECK(vs == NULL, "tensor[%d] expected NULL scales", i);
            }

            if (a_lens[i] > 0u) {
                CHECK((d->aux_offset % SIOQ_PAGE_ALIGN) == 0u,
                      "tensor[%d] aux_offset %llu not 16KiB aligned", i, (unsigned long long)d->aux_offset);
                CHECK(va != NULL && (((uintptr_t)va % ptr_align) == 0u),
                      "tensor[%d] aux ptr %p not %zuB page aligned", i, va, ptr_align);
                CHECK(memcmp(va, t_aux[i], a_lens[i]) == 0,
                      "tensor[%d] aux payload mismatch", i);
            } else {
                CHECK(va == NULL, "tensor[%d] expected NULL aux", i);
            }
        }

        st = sioq_reader_verify_all(r);
        CHECK(st == SIOQ_OK, "sioq_reader_verify_all failed: %d", (int)st);

        /* Record shard 1 path & payload offset for corruption tests */
        uint32_t saved_shards = nshards;
        sioq_reader_close(r);

        /* Test 1: Payload bit-flip CRC detection on shard 1 */
        char shard1_path[512];
        snprintf(shard1_path, sizeof(shard1_path), "%s/model-00001.sioq", dir_path);
        flip_byte_in_file(shard1_path, (off_t)(SIOQ_PAGE_ALIGN + 77ULL));

        sioq_reader_t *r_corrupt = NULL;
        st = sioq_reader_open(dir_path, &r_corrupt);
        CHECK(st == SIOQ_OK && r_corrupt != NULL,
              "Reader open should succeed before verify_all on payload corruption: %d", (int)st);
        if (r_corrupt) {
            st = sioq_reader_verify_all(r_corrupt);
            CHECK(st == SIOQ_ERR_BAD_CRC,
                  "Expected SIOQ_ERR_BAD_CRC on corrupted payload, got %d", (int)st);
            sioq_reader_close(r_corrupt);
        }
        /* Restore payload byte */
        flip_byte_in_file(shard1_path, (off_t)(SIOQ_PAGE_ALIGN + 77ULL));

        /* Test 2: Header bit-flip CRC detection on shard 1 */
        flip_byte_in_file(shard1_path, 128);
        sioq_reader_t *r_hdr_bad = NULL;
        st = sioq_reader_open(dir_path, &r_hdr_bad);
        CHECK(st == SIOQ_ERR_BAD_CRC && r_hdr_bad == NULL,
              "Expected SIOQ_ERR_BAD_CRC on corrupted shard header, got %d", (int)st);
        /* Restore header byte */
        flip_byte_in_file(shard1_path, 128);

        /* Test 3: Magic corruption detection on shard 0 */
        char shard0_path[512];
        snprintf(shard0_path, sizeof(shard0_path), "%s/model-00000.sioq", dir_path);
        flip_byte_in_file(shard0_path, 0);
        sioq_reader_t *r_magic_bad = NULL;
        st = sioq_reader_open(dir_path, &r_magic_bad);
        CHECK(st == SIOQ_ERR_BAD_MAGIC && r_magic_bad == NULL,
              "Expected SIOQ_ERR_BAD_MAGIC on corrupted magic, got %d", (int)st);

        printf("[PASS] Multi-shard container (%u shards, 5 tensors, 16KiB aligned mmap, CRC & overflow checks)\n",
               saved_shards);

        /* Clean up temp shard files and directory */
        for (uint32_t s = 0; s < saved_shards; s++) {
            char spath[512];
            snprintf(spath, sizeof(spath), "%s/model-%05u.sioq", dir_path, s);
            unlink(spath);
        }
        rmdir(dir_path);
    }

    for (int i = 0; i < 5; i++) {
        free(t_data[i]);
        free(t_scales[i]);
        free(t_aux[i]);
    }
}

static void test_fwht128_2d_and_kurtosis(void) {
    float signs_l[128], signs_r[128];
    sioq_gen_signs(0x1122334455667788ULL, 128u, signs_l);
    sioq_gen_signs(0x8877665544332211ULL, 128u, signs_r);

    /* Build heavy-tailed 128x128 tile (Gaussian + sparse 25x outliers) */
    const size_t N = 128u * 128u;
    float *orig = (float *)malloc(N * sizeof(float));
    float *tile = (float *)malloc(N * sizeof(float));
    uint64_t rng = 0xDEADBEEFCAFE0001ULL;
    for (size_t i = 0; i < N; i++) {
        double v = rand_normal(&rng);
        if ((i % 257u) == 0u) {
            v = ((i & 1u) ? 25.0 : -25.0);
        }
        orig[i] = (float)v;
        tile[i] = (float)v;
    }

    double k_before = sioq_excess_kurtosis(tile, N);
    sioq_fwht128_2d_forward(tile, signs_l, signs_r);
    double k_after = sioq_excess_kurtosis(tile, N);

    CHECK(k_before > 20.0, "Expected heavy-tailed kurtosis > 20, got %.3f", k_before);
    CHECK(fabs(k_after) < 1.0, "Expected rotated kurtosis crushed to < 1.0, got %.4f", k_after);

    sioq_fwht128_2d_inverse(tile, signs_l, signs_r);
    double max_err = 0.0;
    for (size_t i = 0; i < N; i++) {
        double e = fabs((double)tile[i] - (double)orig[i]);
        if (e > max_err) max_err = e;
    }
    CHECK(max_err < 1e-5, "2D FWHT-128 roundtrip max_err=%.3e >= 1e-5", max_err);

    printf("[PASS] 2D FWHT-128 roundtrip (max_err=%.3e) & kurtosis crush (%.2f -> %.4f)\n",
           max_err, k_before, k_after);

    free(orig);
    free(tile);
}

static void test_codebooks_remap_stripes(void) {
    /* 1. Active trellis codebook: POP25 (mean ~= 0, RMS ~= sqrt(6) ~= 2.449); NONE evaluates to 0 */
    float *lut16 = (float *)malloc(65536u * sizeof(float));
    float *lut12 = (float *)malloc(4096u * sizeof(float));
    CHECK(sioq_codebook_eval(0x1234u, SIOQ_CB_NONE) == 0.0f, "SIOQ_CB_NONE must evaluate to 0.0f");
    {
        sioq_codebook_fill_lut16(SIOQ_CB_POP25, lut16);
        sioq_codebook_fill_lut12(SIOQ_CB_POP25, lut12);
        double sum = 0.0, sum2 = 0.0;
        for (uint32_t s = 0; s < 65536u; s++) {
            double v = (double)lut16[s];
            sum += v;
            sum2 += v * v;
        }
        double mean = sum / 65536.0;
        double rms = sqrt(sum2 / 65536.0);
        CHECK(fabs(rms - sqrt(6.0)) < 0.05, "POP25 RMS=%.5f not ~= sqrt(6)", rms);
        CHECK(fabs(mean) < 0.02, "POP25 mean=%.5f not ~= 0.0", mean);
        for (uint32_t s = 0; s < 4096u; s++) {
            CHECK(lut12[s] == lut16[s << 4], "POP25 lut12[%u] != lut16[%u]", s, s << 4);
        }
        printf("[PASS] Codebook POP25: mean=%+.5f, RMS=%.5f\n", mean, rms);
    }
    free(lut16);
    free(lut12);

    /* 2. Pre-M5 lane remap S(l) involution & bijection check */
    uint32_t seen = 0u;
    for (uint32_t l = 0; l < 32u; l++) {
        uint32_t sl = sioq_lane_remap_m1_m4(l);
        CHECK(sl < 32u, "S(%u) = %u out of range", l, sl);
        CHECK(sioq_lane_remap_m1_m4(sl) == l, "S(S(%u)) != %u", l, l);
        seen |= (1u << sl);
    }
    CHECK(seen == 0xFFFFFFFFu, "S(l) is not a bijection: mask=0x%08X", seen);
    printf("[PASS] Lane remap S(l) involution & bijection on [0..31]\n");

    /* 4. Coalesced 32-lane stripe pack/unpack roundtrip for ALL 8 quarter-step rates */
    const sioq_rate_q4_t rates[8] = {
        SIOQ_RATE_200, SIOQ_RATE_225, SIOQ_RATE_250, SIOQ_RATE_275,
        SIOQ_RATE_300, SIOQ_RATE_325, SIOQ_RATE_350, SIOQ_RATE_400
    };
    uint32_t src_words[32 * 16];
    uint32_t striped[32 * 16];
    uint32_t dst_words[32 * 16];

    for (size_t ri = 0; ri < 8; ri++) {
        uint32_t nw = (uint32_t)rates[ri];
        size_t total_w = 32u * nw;
        for (uint32_t lane = 0; lane < 32u; lane++) {
            for (uint32_t w = 0; w < nw; w++) {
                src_words[lane * nw + w] =
                    ((uint32_t)rates[ri] << 24) ^ (lane << 12) ^ (w * 0x9E37u + 1u);
            }
        }
        memset(striped, 0xAA, sizeof(striped));
        memset(dst_words, 0x55, sizeof(dst_words));
        sioq_stripe_pack_32x128(src_words, rates[ri], striped);
        sioq_stripe_unpack_32x128(striped, rates[ri], dst_words);
        CHECK(memcmp(src_words, dst_words, total_w * sizeof(uint32_t)) == 0,
              "Stripe pack/unpack mismatch for rate_q4=%u", nw);
    }

    /* R32.2 Bijection gate: 1,000 random expert blocks across all rates + pair_major round-trip */
    uint64_t rng = 0xD5041F061B1EC710ULL;
    for (uint32_t blk = 0; blk < 1000u; ++blk) {
        sioq_rate_q4_t r = rates[blk % 8u];
        uint32_t nw = (uint32_t)r;
        size_t total_w = 32u * nw;
        for (size_t i = 0; i < total_w; ++i) {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            src_words[i] = (uint32_t)((rng * 0x2545F4914F6CDD1DULL) >> 32);
        }
        sioq_stripe_pack_32x128(src_words, r, striped);
        sioq_stripe_unpack_32x128(striped, r, dst_words);
        CHECK(memcmp(src_words, dst_words, total_w * sizeof(uint32_t)) == 0,
              "Random stripe bijection mismatch at blk=%u rate_q4=%u", blk, nw);
        /* Pair-major permutation bijection on [IT=2][OT=2][n_halfwords] */
        uint16_t pm_mid[32 * 32];
        uint16_t pm_back[32 * 32];
        uint32_t n_hw = (uint32_t)(total_w / 2u); /* 4 tiles of n_hw halfwords = total_w * 2 halfwords */
        CHECK(sioq_tile_to_pair_major((const uint16_t *)striped, 2u, 2u, n_hw, pm_mid) == SIOQ_OK,
              "pair_major forward failed");
        CHECK(sioq_tile_from_pair_major(pm_mid, 2u, 2u, n_hw, pm_back) == SIOQ_OK,
              "pair_major inverse failed");
        CHECK(memcmp(striped, pm_back, total_w * sizeof(uint32_t)) == 0,
              "Random pair_major bijection mismatch at blk=%u rate_q4=%u", blk, nw);
    }
    printf("[PASS] Coalesced 32-lane stripe + pair_major bijection (all 8 rates + 1000 random blocks)\n");
}

static void test_v6_features_and_v5_compat(void) {
    /* 1. Verify sioq_align_up near-UINT64_MAX saturation (no wrap to 0) */
    CHECK(sioq_align_up(UINT64_MAX - 1ULL, 16384ULL) == UINT64_MAX,
          "sioq_align_up near-UINT64_MAX wrapped!");
    CHECK(sioq_align_up(0ULL, 16384ULL) == 0ULL && sioq_align_up(1ULL, 16384ULL) == 16384ULL,
          "sioq_align_up basic values failed");

    /* 2. pair_major tile reorder roundtrip ([IT][OT][n] <-> [OT/2][IT][2][n]) */
    const uint32_t it = 8u, ot = 12u, nw = 36u;
    const size_t total_hw = (size_t)it * ot * nw;
    uint16_t *src = (uint16_t *)malloc(total_hw * sizeof(uint16_t));
    uint16_t *pm  = (uint16_t *)malloc(total_hw * sizeof(uint16_t));
    uint16_t *dst = (uint16_t *)malloc(total_hw * sizeof(uint16_t));
    for (size_t i = 0; i < total_hw; i++) src[i] = (uint16_t)((i * 2654435761u) >> 16);
    CHECK(sioq_tile_to_pair_major(src, it, ot, nw, pm) == SIOQ_OK, "to_pair_major failed");
    CHECK(sioq_tile_from_pair_major(pm, it, ot, nw, dst) == SIOQ_OK, "from_pair_major failed");
    CHECK(memcmp(src, dst, total_hw * sizeof(uint16_t)) == 0, "pair_major roundtrip mismatch");
    free(src); free(pm); free(dst);

    /* 3. v0.6 mixed-expert bank container + v0.5 backward-compatible reader */
    char dir_v6[256], dir_v5[256];
    snprintf(dir_v6, sizeof(dir_v6), "/tmp/sioq_test_v6_%ld", (long)getpid());
    snprintf(dir_v5, sizeof(dir_v5), "/tmp/sioq_test_v5compat_%ld", (long)getpid());

    sioq_writer_t *w6 = NULL;
    CHECK(sioq_writer_open(dir_v6, SIOQ_PROFILE_P1_MIXED_V6, 1ULL << 20, &w6) == SIOQ_OK,
          "v0.6 writer open failed");
    CHECK(sioq_writer_set_version(w6, SIOQ_VERSION_MAJOR_V6) == SIOQ_OK, "set_version(6) failed");
    const uint32_t v6_flags = SIOQ_HDR_FLAG_I8_HEAD | SIOQ_HDR_FLAG_DRAFT_FP4 |
                              SIOQ_HDR_FLAG_PAIR_MAJOR;
    CHECK(sioq_writer_set_flags(w6, v6_flags) == SIOQ_OK, "set_flags failed");

    /* 4-expert heterogeneous bank: E0=MXFP4, E1=3.00b POP25, E2=2.50b POP25, E3=1.75b POP25 */
    uint8_t bank_data[4096];
    uint8_t bank_scales[512];
    memset(bank_data, 0xA5, sizeof(bank_data));
    memset(bank_scales, 0x7A, sizeof(bank_scales));
    sioq_expert_tier_entry_t entries[4];
    memset(entries, 0, sizeof(entries));
    entries[0] = (sioq_expert_tier_entry_t){0u, SIOQ_TIER_MXFP4, 0u, SIOQ_CB_NONE, 0u, 1024u, 0ULL, 0u, 128u};
    entries[1] = (sioq_expert_tier_entry_t){1u, SIOQ_TIER_TRELLIS_I8, SIOQ_RATE_300, SIOQ_CB_POP25, SIOQ_EXPERT_FLAG_PAIR_MAJOR, 1024u, 1024ULL, 128u, 128u};
    entries[2] = (sioq_expert_tier_entry_t){2u, SIOQ_TIER_TRELLIS_I8, SIOQ_RATE_250, SIOQ_CB_POP25, 0u, 1024u, 2048ULL, 256u, 128u};
    entries[3] = (sioq_expert_tier_entry_t){3u, SIOQ_TIER_TRELLIS_I8, SIOQ_RATE_175, SIOQ_CB_POP25, SIOQ_EXPERT_FLAG_DIRICHLET_FLOORED, 1024u, 3072ULL, 384u, 128u};

    sioq_tensor_desc_t td;
    memset(&td, 0, sizeof(td));
    snprintf(td.name, sizeof(td.name), "layers.0.mlp.experts.mixed_bank");
    td.tier = SIOQ_TIER_MIXED_EXPERT_BANK;
    td.rows = 4u * 128u;
    td.cols = 128u;
    td.num_experts = 4u;
    td.reserved[0] = 0x5Au; /* verify tensor_flags preservation */
    CHECK(sioq_writer_add_tensor(w6, &td, bank_data, sizeof(bank_data),
                                 bank_scales, sizeof(bank_scales),
                                 entries, sizeof(entries)) == SIOQ_OK,
          "add mixed_bank failed");
    CHECK(sioq_writer_finalize(w6) == SIOQ_OK, "v0.6 finalize failed");
    sioq_writer_close(w6);

    sioq_reader_t *r6 = NULL;
    CHECK(sioq_reader_open(dir_v6, &r6) == SIOQ_OK, "v0.6 reader open failed");
    if (r6) {
        CHECK(sioq_reader_version_major(r6) == SIOQ_VERSION_MAJOR_V6, "expected v0.6 major");
        CHECK(sioq_reader_profile(r6) == SIOQ_PROFILE_P1_MIXED_V6, "expected P1_MIXED_V6");
        CHECK((sioq_reader_flags(r6) & (v6_flags | SIOQ_HDR_FLAG_PER_EXPERT_TIER)) ==
              (v6_flags | SIOQ_HDR_FLAG_PER_EXPERT_TIER), "v0.6 flags mismatch");
        CHECK(sioq_reader_verify_all(r6) == SIOQ_OK, "v0.6 CRC verify failed");
        const sioq_tensor_desc_t *found = sioq_reader_find_tensor(r6, "layers.0.mlp.experts.mixed_bank");
        CHECK(found != NULL && found->reserved[0] == 0x5Au,
              "desc.reserved[0] tensor_flags not preserved (got 0x%02x)", found ? found->reserved[0] : 0u);
        sioq_reader_close(r6);
    }

    /* v0.5 backward-compatible roundtrip */
    sioq_writer_t *w5 = NULL;
    CHECK(sioq_writer_open(dir_v5, SIOQ_PROFILE_L0_LOSSLESS, 1ULL << 20, &w5) == SIOQ_OK,
          "v0.5 compat writer open failed");
    CHECK(sioq_writer_set_version(w5, SIOQ_VERSION_MAJOR_V5) == SIOQ_OK, "set_version(5) failed");
    sioq_tensor_desc_t td5;
    memset(&td5, 0, sizeof(td5));
    snprintf(td5.name, sizeof(td5.name), "layers.0.attn.wq_a");
    td5.tier = SIOQ_TIER_FP8_E4M3;
    td5.rows = 128u; td5.cols = 128u; td5.num_experts = 1u;
    CHECK(sioq_writer_add_tensor(w5, &td5, bank_data, 1024u, NULL, 0u, NULL, 0u) == SIOQ_OK,
          "v0.5 add tensor failed");
    CHECK(sioq_writer_finalize(w5) == SIOQ_OK, "v0.5 finalize failed");
    sioq_writer_close(w5);

    sioq_reader_t *r5 = NULL;
    CHECK(sioq_reader_open(dir_v5, &r5) == SIOQ_OK, "v0.5 reader open failed");
    if (r5) {
        CHECK(sioq_reader_version_major(r5) == SIOQ_VERSION_MAJOR_V5, "expected v0.5 major");
        CHECK(sioq_reader_verify_all(r5) == SIOQ_OK, "v0.5 CRC verify failed");
        sioq_reader_close(r5);
    }

    char cmd[640];
    snprintf(cmd, sizeof(cmd), "rm -rf %s %s", dir_v6, dir_v5);
    if (system(cmd) != 0) {}
    printf("[PASS] SIOQ v0.6 features (pair_major, mixed-expert bank) & v0.5 compat\n");
}

static void test_v61_tp_sharding(void) {
    CHECK(SIOQ_VERSION_MAJOR >= SIOQ_VERSION_MAJOR_V6, "expected v0.6.1+ version");
    CHECK(SIOQ_STATE_BITS_DEFAULT_V61 == 16u, "expected 16-bit default state for v0.6.1");

    /* 1. Uniform TRELLIS_I8 matrix: N=512 (4 rowblks), K=256 (2 g128) */
    const uint32_t N = 512u, K = 256u, n_rb = N / 128u, g128 = K / 128u;
    const uint64_t total_bytes = (uint64_t)n_rb * 4ULL * (uint64_t)g128 * (uint64_t)sioq_ring128_group_bytes(SIOQ_RATE_300);

    /* 2. Col-TP (TP=2 & TP=4) + sign slice parity */
    float full_dl[512];
    const uint64_t seed_left = 0x1111222233334444ULL;
    sioq_gen_signs(seed_left, N, full_dl);
    for (uint32_t world = 2u; world <= 4u; world *= 2u) {
        uint64_t sum_bytes = 0ULL;
        for (uint32_t rank = 0u; rank < world; rank++) {
            sioq_tp_slice_t sl;
            CHECK(sioq_tp_plan_col(N, K, SIOQ_RATE_300, rank, world, &sl) == SIOQ_OK, "col-tp plan");
            CHECK(sl.row_count == N / world && (sl.row_count & 127u) == 0u, "col-tp 128-align");
            sum_bytes += sl.data_byte_len;
            float sub_dl[256];
            CHECK(sioq_tp_gen_signs_slice(seed_left, N, sl.row_start, sl.row_count, sub_dl) == SIOQ_OK, "sign slice");
            for (uint32_t i = 0u; i < sl.row_count; i++) {
                CHECK(sub_dl[i] == full_dl[sl.row_start + i], "sign slice mismatch");
            }
        }
        CHECK(sum_bytes == total_bytes, "col-tp total bytes conservation");
    }

    /* 3. Row-TP (TP=2) + EP-in-TP (TP=2 & TP=4) over MIXED_EXPERT_BANK */
    sioq_tp_slice_t rsl0, rsl1;
    CHECK(sioq_tp_plan_row(N, K, SIOQ_RATE_300, 0u, 2u, &rsl0) == SIOQ_OK, "row-tp r0");
    CHECK(sioq_tp_plan_row(N, K, SIOQ_RATE_300, 1u, 2u, &rsl1) == SIOQ_OK, "row-tp r1");
    CHECK(rsl0.col_start == 0u && rsl0.col_count == 128u && rsl1.col_start == 128u && rsl1.col_count == 128u, "row-tp split");
    CHECK(rsl0.scale_count + rsl1.scale_count == n_rb * g128, "row-tp scale conservation");

    sioq_expert_tier_entry_t exps[8];
    uint64_t eoff = 0ULL;
    uint32_t esoff = 0u;
    for (uint32_t e = 0u; e < 8u; e++) {
        memset(&exps[e], 0, sizeof(exps[e]));
        exps[e].expert_id = e;
        exps[e].sub_tier = (e < 2u) ? SIOQ_TIER_MXFP4 : SIOQ_TIER_TRELLIS_I8;
        exps[e].rate_q4 = (e < 2u) ? 0u : ((e < 4u) ? SIOQ_RATE_300 : SIOQ_RATE_250);
        exps[e].codebook = (e < 2u) ? SIOQ_CB_NONE : SIOQ_CB_POP25;
        exps[e].data_bytes = (e < 2u) ? 4096u : ((e < 4u) ? 3072u : 2560u);
        exps[e].data_rel_off = eoff;
        exps[e].scale_rel_off = esoff;
        exps[e].scale_bytes = 256u;
        eoff += exps[e].data_bytes;
        esoff += exps[e].scale_bytes;
    }
    uint64_t ep_bytes_sum = 0ULL;
    for (uint32_t rank = 0u; rank < 4u; rank++) {
        sioq_tp_slice_t esl;
        sioq_expert_tier_entry_t sub_e[2];
        uint32_t sc_base = 0u, sc_len = 0u;
        CHECK(sioq_tp_plan_experts(8u, exps, 0ULL, 0u, rank, 4u, &esl) == SIOQ_OK, "ep-in-tp plan");
        CHECK(sioq_tp_slice_expert_bank(exps, 8u, &esl, sub_e, &sc_base, &sc_len) == SIOQ_OK, "ep-in-tp slice");
        CHECK(sub_e[0].expert_id == 0u && sub_e[0].data_rel_off == 0ULL && sub_e[0].scale_rel_off == 0u, "ep-in-tp rebase");
        ep_bytes_sum += esl.data_byte_len;
    }
    CHECK(ep_bytes_sum == eoff, "ep-in-tp byte conservation");

    /* 4. Hot/Cold physical split verification (hot MXFP4 prefix before cold trellis) */
    {
        uint32_t hc = 0u;
        CHECK(sioq_mixed_bank_check_hot_cold_split(exps, 8u, &hc) && hc == 2u,
              "hot/cold split valid prefix failed (hc=%u)", hc);
        sioq_expert_tier_entry_t bad[8];
        memcpy(bad, exps, sizeof(bad));
        bad[5].sub_tier = SIOQ_TIER_MXFP4; /* hot placed after cold -> must fail */
        CHECK(!sioq_mixed_bank_check_hot_cold_split(bad, 8u, &hc),
              "interleaved hot/cold should be rejected");
        CHECK((SIOQ_HDR_FLAG_HOT_COLD_SPLIT & SIOQ_HDR_FLAG_FUSED_SV_FWHT) == 0u,
              "hot/cold flag bit collision");
    }

    printf("[PASS] SIOQ TP sharding (16b state default, Col-TP / Row-TP / EP-in-TP / hot-cold split)\n");
}

static void test_v62_companions_and_l0_hot_cluster(void) {
    char dir_v62[256];
    snprintf(dir_v62, sizeof(dir_v62), "/tmp/sioq_test_v62_%d", (int)getpid());
    char rm_cmd[320];
    snprintf(rm_cmd, sizeof(rm_cmd), "rm -rf %s", dir_v62);
    if (system(rm_cmd) != 0) {}

    sioq_writer_t *w = NULL;
    CHECK(sioq_writer_open(dir_v62, SIOQ_PROFILE_L0_LOSSLESS, 4ULL << 20, &w) == SIOQ_OK,
          "v0.6.2 writer_open failed");
    const uint32_t flags_v62 = SIOQ_HDR_FLAG_ZERO_ULP |
                               SIOQ_HDR_FLAG_K64_ASC |
                               SIOQ_HDR_FLAG_I8_HEAD |
                               SIOQ_HDR_FLAG_FP4_HEAD |
                               SIOQ_HDR_FLAG_A8_PREFILL |
                               SIOQ_HDR_FLAG_INLINE_NON_EXPERT |
                               SIOQ_HDR_FLAG_HOT_COLD_SPLIT |
                               SIOQ_HDR_FLAG_L0_HOT_CLUSTERED;
    CHECK(sioq_writer_set_flags(w, flags_v62) == SIOQ_OK, "v0.6.2 set_flags failed");

    uint8_t want_sha[32];
    for (size_t i = 0; i < 32u; i++) want_sha[i] = (uint8_t)(0xA5u ^ (uint8_t)(i * 7u + 3u));
    CHECK(sioq_writer_set_source_sha256(w, want_sha) == SIOQ_OK, "v0.6.2 set_source_sha256 failed");

    /* 1. Zero-copy FP4Head (SIOQ_TIER_FP4_HEAD): 64 x 128 */
    const uint32_t fp4_rows = 64u, fp4_cols = 128u;
    uint8_t fp4_codes[64u * 64u];
    uint16_t fp4_scales[64u * 4u];
    float fp4_err[64u];
    for (size_t i = 0; i < sizeof(fp4_codes); i++) fp4_codes[i] = (uint8_t)(i * 13u + 5u);
    for (size_t i = 0; i < 64u * 4u; i++) fp4_scales[i] = 0x3C00u;
    for (size_t i = 0; i < 64u; i++) fp4_err[i] = 0.0125f;
    sioq_tensor_desc_t td_fp4;
    memset(&td_fp4, 0, sizeof(td_fp4));
    snprintf(td_fp4.name, sizeof(td_fp4.name), "lm_head.fp4h");
    td_fp4.tier = SIOQ_TIER_FP4_HEAD;
    td_fp4.act_mode = SIOQ_ACT_BF16;
    td_fp4.scale_mode = SIOQ_SCALE_G32_FP16_FP4HEAD;
    td_fp4.rate_q4 = 16u;
    td_fp4.rows = fp4_rows;
    td_fp4.cols = fp4_cols;
    td_fp4.num_experts = 1u;
    td_fp4.split_k_groups = 1u;
    CHECK(sioq_writer_add_tensor(w, &td_fp4, fp4_codes, sizeof(fp4_codes),
                                 fp4_scales, sizeof(fp4_scales),
                                 fp4_err, sizeof(fp4_err)) == SIOQ_OK,
          "v0.6.2 add lm_head.fp4h failed");

    /* 2. Zero-copy A8 prefill companion (SIOQ_TIER_HI8): 64 x 128 */
    int8_t a8_codes[64u * 128u];
    float a8_scales[64u];
    for (size_t i = 0; i < sizeof(a8_codes); i++) a8_codes[i] = (int8_t)((int)(i % 251u) - 125);
    for (size_t i = 0; i < 64u; i++) a8_scales[i] = 0.005f * (float)(i + 1u);
    sioq_tensor_desc_t td_a8;
    memset(&td_a8, 0, sizeof(td_a8));
    snprintf(td_a8.name, sizeof(td_a8.name), "layers.0.attn.wo_b.a8");
    td_a8.tier = SIOQ_TIER_HI8;
    td_a8.act_mode = SIOQ_ACT_BF16;
    td_a8.scale_mode = SIOQ_SCALE_G32_FP16_A8;
    td_a8.rate_q4 = 32u;
    td_a8.rows = 64u;
    td_a8.cols = 128u;
    td_a8.num_experts = 1u;
    td_a8.split_k_groups = 1u;
    CHECK(sioq_writer_add_tensor(w, &td_a8, a8_codes, sizeof(a8_codes),
                                 a8_scales, sizeof(a8_scales), NULL, 0u) == SIOQ_OK,
          "v0.6.2 add A8 prefill failed");

    /* 3. N5 Lossless L0 Hot-Clustered MXFP4 bank (8 experts, 2 hot contiguous prefix + 6 cold MXFP4) */
    const uint32_t n_exp = 8u;
    const uint32_t exp_code_b = 512u;
    const uint32_t exp_sc_b = 32u;
    uint8_t bank_codes[8u * 512u];
    uint8_t bank_scales[8u * 32u];
    sioq_expert_tier_entry_t l0_exps[8u];
    /* Logical experts {3, 6} are hot -> placed physically at slots 0, 1 (bytes [0..1024)) */
    const uint32_t phys_order[8u] = { 3u, 6u, 0u, 1u, 2u, 4u, 5u, 7u };
    for (uint32_t slot = 0u; slot < n_exp; slot++) {
        uint32_t eid = phys_order[slot];
        memset(bank_codes + slot * exp_code_b, (int)(0x10u + eid), exp_code_b);
        memset(bank_scales + slot * exp_sc_b, (int)(127u + eid), exp_sc_b);
        l0_exps[eid].expert_id = eid;
        l0_exps[eid].sub_tier = (uint16_t)SIOQ_TIER_MXFP4;
        l0_exps[eid].rate_q4 = 16u;
        l0_exps[eid].codebook = 0u;
        l0_exps[eid].flags = (slot < 2u) ? SIOQ_EXPERT_FLAG_HOT_CONTIG : 0u;
        l0_exps[eid].data_bytes = exp_code_b;
        l0_exps[eid].data_rel_off = (uint64_t)slot * exp_code_b;
        l0_exps[eid].scale_rel_off = slot * exp_sc_b;
        l0_exps[eid].scale_bytes = exp_sc_b;
    }
    uint32_t hot_cnt = 0u;
    CHECK(sioq_l0_check_hot_cluster(l0_exps, n_exp, &hot_cnt) && hot_cnt == 2u,
          "N5 L0 hot cluster prefix check failed (hot=%u)", hot_cnt);

    sioq_tensor_desc_t td_l0c;
    memset(&td_l0c, 0, sizeof(td_l0c));
    snprintf(td_l0c.name, sizeof(td_l0c.name), "layers.0.moe.w13.l0_clustered");
    td_l0c.tier = SIOQ_TIER_MIXED_EXPERT_BANK;
    td_l0c.act_mode = SIOQ_ACT_BF16;
    td_l0c.scale_mode = SIOQ_SCALE_UE8M0_RAW;
    td_l0c.rate_q4 = 16u;
    td_l0c.rows = 8u * 16u;
    td_l0c.cols = 64u;
    td_l0c.num_experts = n_exp;
    td_l0c.split_k_groups = 1u;
    CHECK(sioq_writer_add_tensor(w, &td_l0c, bank_codes, sizeof(bank_codes),
                                 bank_scales, sizeof(bank_scales),
                                 l0_exps, sizeof(l0_exps)) == SIOQ_OK,
          "N5 add L0 hot-clustered bank failed");

    CHECK(sioq_writer_finalize(w) == SIOQ_OK, "v0.6.2 finalize failed");
    sioq_writer_close(w);

    sioq_reader_t *r = NULL;
    CHECK(sioq_reader_open(dir_v62, &r) == SIOQ_OK, "v0.6.2 reader_open failed");
    CHECK(sioq_reader_version_major(r) == SIOQ_VERSION_MAJOR && sioq_reader_version_minor(r) == SIOQ_VERSION_MINOR,
          "v0.6.2 version mismatch: %u.%u", sioq_reader_version_major(r), sioq_reader_version_minor(r));
    CHECK(sioq_reader_flags(r) == flags_v62, "v0.6.2 flags mismatch");
    uint8_t got_sha[32];
    CHECK(sioq_reader_source_sha256(r, got_sha) && memcmp(got_sha, want_sha, 32u) == 0,
          "v0.6.2 source_sha256 roundtrip mismatch");
    CHECK(sioq_reader_verify_all(r) == SIOQ_OK, "v0.6.2 verify_all CRC32C failed");

    /* Verify exact zero-copy logical expert lookup on N5 clustered L0 bank */
    const sioq_tensor_desc_t *dl0 = sioq_reader_find_tensor(r, "layers.0.moe.w13.l0_clustered");
    CHECK(dl0 != NULL && dl0->tier == SIOQ_TIER_MIXED_EXPERT_BANK, "N5 tensor lookup failed");
    const void *p_c = NULL, *p_s = NULL, *p_a = NULL;
    CHECK(sioq_reader_tensor_views(r, dl0, &p_c, &p_s, &p_a) == SIOQ_OK, "N5 tensor views failed");
    const sioq_expert_tier_entry_t *ent = (const sioq_expert_tier_entry_t *)p_a;
    CHECK(sioq_l0_check_hot_cluster(ent, n_exp, &hot_cnt) && hot_cnt == 2u, "N5 mmap hot cluster failed");
    for (uint32_t eid = 0u; eid < n_exp; eid++) {
        const uint8_t *ec = (const uint8_t *)p_c + ent[eid].data_rel_off;
        const uint8_t *es = (const uint8_t *)p_s + ent[eid].scale_rel_off;
        CHECK(ec[0] == (uint8_t)(0x10u + eid) && es[0] == (uint8_t)(127u + eid),
              "N5 logical expert %u byte mismatch", eid);
    }
    sioq_reader_close(r);

    if (system(rm_cmd) != 0) {}
    printf("[PASS] SIOQ v0.6.2 (FP4Head, A8Prefill, source_sha256, N5 lossless L0 hot-clustered bank)\n");
}

static void test_wide_fwht_weights_sha_and_unassigned_ids(void) {
    CHECK(sizeof(sioq_file_header_t) == 256u, "file header must remain 256 bytes");
    CHECK(sizeof(sioq_tensor_desc_t) == 256u, "tensor desc must remain 256 bytes");
    CHECK(SIOQ_VERSION_MAJOR >= SIOQ_VERSION_MAJOR_V7, "expected SIOQ v0.7+");

    /* 1. Wide 2-sided FWHT (rot_in=512..4096, rot_out=128) exact orthogonality */
    {
        const uint32_t rows = 128u, cols = 4096u;
        float *W = (float *)malloc((size_t)rows * cols * sizeof(float));
        float *W0 = (float *)malloc((size_t)rows * cols * sizeof(float));
        float s_in[4096], s_out[128];
        sioq_gen_signs(0x1111222233334444ULL, cols, s_in);
        sioq_gen_signs(0x5555666677778888ULL, rows, s_out);
        for (size_t i = 0u; i < (size_t)rows * cols; ++i) {
            W[i] = W0[i] = sinf((float)i * 0.013f) + ((i % 997u == 0u) ? 40.0f : 0.0f);
        }
        CHECK(sioq_fwht_2d_wide_forward(W, rows, cols, 4096u, 128u, s_in, s_out) == SIOQ_OK, "wide fwht fwd");
        CHECK(sioq_fwht_2d_wide_inverse(W, rows, cols, 4096u, 128u, s_in, s_out) == SIOQ_OK, "wide fwht inv");
        float max_e = 0.0f;
        for (size_t i = 0u; i < (size_t)rows * cols; ++i) {
            float e = fabsf(W[i] - W0[i]);
            if (e > max_e) max_e = e;
        }
        CHECK(max_e < 2e-4f, "wide FWHT 4096x128 roundtrip error too high: %.3e", max_e);
        free(W);
        free(W0);
    }

    /* 2. Container round-trip: HI8 + Wide FWHT rot_blocks + weights_sha256 + drafter pairing */
    {
        const char *dir_tgt = "/tmp/sioq_test_wide_target";
        const char *dir_drf = "/tmp/sioq_test_wide_drafter";
        if (system("rm -rf /tmp/sioq_test_wide_target /tmp/sioq_test_wide_drafter") != 0) {}

        uint8_t src_sha[32], w_sha[32];
        for (uint32_t i = 0u; i < 32u; ++i) {
            src_sha[i] = (uint8_t)(0x20u + i);
            w_sha[i]   = (uint8_t)(0xA0u + i);
        }

        sioq_writer_t *wt = NULL;
        CHECK(sioq_writer_open(dir_tgt, SIOQ_PROFILE_P3_INT8_EXACT, 0ULL, &wt) == SIOQ_OK, "wide target open");
        const uint32_t flags_wide = SIOQ_HDR_FLAG_WIDE_FWHT | SIOQ_HDR_FLAG_WEIGHTS_SHA256;
        CHECK(sioq_writer_set_flags(wt, flags_wide) == SIOQ_OK, "wide set_flags");
        CHECK(sioq_writer_set_source_sha256(wt, src_sha) == SIOQ_OK, "wide set_source_sha256");
        CHECK(sioq_writer_set_weights_sha256(wt, w_sha) == SIOQ_OK, "wide set_weights_sha256");

        sioq_tensor_desc_t td;
        memset(&td, 0, sizeof(td));
        snprintf(td.name, sizeof(td.name), "layers.0.attn.q_proj");
        td.tier = SIOQ_TIER_HI8;
        td.act_mode = SIOQ_ACT_I8_ROT;
        td.rotation = SIOQ_ROT_HWIDE;
        td.scale_mode = SIOQ_SCALE_HI_ROW_F16;
        td.codebook = SIOQ_CB_NONE;
        td.rate_q4 = 32u;
        td.rows = 32u;
        td.cols = 128u;
        td.num_experts = 1u;
        sioq_desc_set_rot_blocks(&td, 6u, 5u);
        int8_t mat_w[32u * 128u] = {0};
        uint16_t mat_s[32u];
        for (uint32_t i = 0u; i < 32u; ++i) mat_s[i] = 0x3C00u;
        CHECK(sioq_writer_add_tensor(wt, &td, mat_w, sizeof(mat_w), mat_s, sizeof(mat_s), NULL, 0u) == SIOQ_OK,
              "wide add HI8");

        /* 3. Verify unknown wire IDs fail closed on writer and validation helpers */
        const uint32_t freed_tiers[2] = { 26u, 255u };
        for (size_t i = 0u; i < 2u; ++i) {
            CHECK(!sioq_tier_supported_by_version(freed_tiers[i], SIOQ_VERSION_MAJOR_V9),
                  "unknown tier %u must be unsupported", freed_tiers[i]);
            sioq_tensor_desc_t bad = td;
            snprintf(bad.name, sizeof(bad.name), "bad.tier.%u", freed_tiers[i]);
            bad.tier = freed_tiers[i];
            CHECK(sioq_writer_add_tensor(wt, &bad, mat_w, sizeof(mat_w), mat_s, sizeof(mat_s), NULL, 0u) == SIOQ_ERR_UNSUPPORTED,
                  "writer must reject unknown tier %u", freed_tiers[i]);
        }
        /* v0.9.6 minor gate must fail closed on v0.9.7 SIOQ_TIER_SLAB_TRELLIS_I8 (19) */
        CHECK(sioq_tier_supported_by_version(SIOQ_TIER_SLAB_TRELLIS_I8, SIOQ_VERSION_MAJOR_V9),
              "SLAB_TRELLIS_I8 must be active in v0.9.7");
        CHECK(!sioq_tier_supported_by_version(SIOQ_TIER_SLAB_TRELLIS_I8, SIOQ_VERSION_MAJOR_V8),
              "SLAB_TRELLIS_I8 must fail closed in v0.8");
        CHECK(!sioq_tier_supported_by_version_minor(SIOQ_TIER_SLAB_TRELLIS_I8, SIOQ_VERSION_MAJOR_V9, 6u),
              "SLAB_TRELLIS_I8 must fail closed on v0.9.6 minor gate");
        CHECK(sioq_tier_supported_by_version_minor(SIOQ_TIER_SLAB_TRELLIS_I8, SIOQ_VERSION_MAJOR_V9, 7u),
              "SLAB_TRELLIS_I8 must pass v0.9.7 minor gate");
        const uint32_t freed_cbs[6] = { 3u, 4u, 5u, 6u, 7u, 9u };
        for (size_t i = 0u; i < 6u; ++i) {
            CHECK(!sioq_codebook_is_valid(freed_cbs[i]), "freed codebook %u must be invalid", freed_cbs[i]);
            sioq_tensor_desc_t bad = td;
            snprintf(bad.name, sizeof(bad.name), "bad.cb.%u", freed_cbs[i]);
            bad.codebook = freed_cbs[i];
            CHECK(sioq_writer_add_tensor(wt, &bad, mat_w, sizeof(mat_w), mat_s, sizeof(mat_s), NULL, 0u) == SIOQ_ERR_UNSUPPORTED,
                  "writer must reject freed codebook %u", freed_cbs[i]);
        }
        {
            /* TRELLIS_I8 with SIOQ_CB_NONE (0) must fail closed (requires POP25, CPT_I8, or CPT_FP8) */
            sioq_tensor_desc_t bad = td;
            snprintf(bad.name, sizeof(bad.name), "bad.trellis.cb0");
            bad.tier = SIOQ_TIER_TRELLIS_I8;
            bad.codebook = SIOQ_CB_NONE;
            CHECK(sioq_writer_add_tensor(wt, &bad, mat_w, sizeof(mat_w), mat_s, sizeof(mat_s), NULL, 0u) == SIOQ_ERR_UNSUPPORTED,
                  "writer must reject TRELLIS_I8 with SIOQ_CB_NONE");
        }
        const uint32_t freed_scales[3] = { 18u, 19u, 255u };
        for (size_t i = 0u; i < 3u; ++i) {
            CHECK(!sioq_scale_mode_is_valid(freed_scales[i]), "freed scale %u must be invalid", freed_scales[i]);
            sioq_tensor_desc_t bad = td;
            snprintf(bad.name, sizeof(bad.name), "bad.sm.%u", freed_scales[i]);
            bad.scale_mode = freed_scales[i];
            CHECK(sioq_writer_add_tensor(wt, &bad, mat_w, sizeof(mat_w), mat_s, sizeof(mat_s), NULL, 0u) == SIOQ_ERR_UNSUPPORTED,
                  "writer must reject freed scale_mode %u", freed_scales[i]);
        }
        {
            /* v0.9.5: fail-closed act_mode > SIOQ_ACT_I8_BLK128 (3) */
            CHECK(sioq_act_mode_is_valid(SIOQ_ACT_I8_BLK128), "SIOQ_ACT_I8_BLK128 must be valid");
            CHECK(!sioq_act_mode_is_valid(4u), "act_mode 4 must be invalid");
            sioq_tensor_desc_t bad = td;
            snprintf(bad.name, sizeof(bad.name), "bad.act.4");
            bad.act_mode = 4u;
            CHECK(sioq_writer_add_tensor(wt, &bad, mat_w, sizeof(mat_w), mat_s, sizeof(mat_s), NULL, 0u) == SIOQ_ERR_UNSUPPORTED,
                  "writer must reject act_mode 4");
        }

        CHECK(sioq_writer_finalize(wt) == SIOQ_OK, "wide target finalize");
        sioq_writer_close(wt);

        /* Write generic drafter bound to target's source_sha256 */
        sioq_writer_t *wd = NULL;
        CHECK(sioq_writer_open(dir_drf, SIOQ_PROFILE_P3_INT8_EXACT, 0ULL, &wd) == SIOQ_OK, "wide drafter open");
        CHECK(sioq_writer_set_drafter_target_sha256(wd, src_sha) == SIOQ_OK, "wide set drafter target");
        CHECK(sioq_writer_add_tensor(wd, &td, mat_w, sizeof(mat_w), mat_s, sizeof(mat_s), NULL, 0u) == SIOQ_OK,
              "wide drafter add");
        CHECK(sioq_writer_finalize(wd) == SIOQ_OK, "wide drafter finalize");
        sioq_writer_close(wd);

        sioq_reader_t *rt = NULL, *rd = NULL;
        CHECK(sioq_reader_open(dir_tgt, &rt) == SIOQ_OK, "wide target reader open");
        CHECK(sioq_reader_open(dir_drf, &rd) == SIOQ_OK, "wide drafter reader open");
        uint8_t got_w[32];
        CHECK(sioq_reader_weights_sha256(rt, got_w) && memcmp(got_w, w_sha, 32u) == 0, "weights_sha256 mismatch");
        CHECK(sioq_drafter_matches_target(rd, rt), "generic drafter must match target via source_sha256");
        const sioq_tensor_desc_t *dq = sioq_reader_find_tensor(rt, "layers.0.attn.q_proj");
        CHECK(dq != NULL && sioq_desc_rot_in_block(dq) == 64u && sioq_desc_rot_out_block(dq) == 32u,
              "wide FWHT descriptor rot_blocks mismatch");
        CHECK(sioq_reader_verify_all(rt) == SIOQ_OK && sioq_reader_verify_all(rd) == SIOQ_OK, "wide verify_all");
        sioq_reader_close(rd);
        sioq_reader_close(rt);
        if (system("rm -rf /tmp/sioq_test_wide_target /tmp/sioq_test_wide_drafter") != 0) {}
    }

    printf("[PASS] Wide FWHT-4096, weights_sha256/drafter pairing, and fail-closed unassigned wire IDs\n");
}

static void test_v70_cross_silicon_abi_and_tiers(void) {
    CHECK(SIOQ_VERSION_MAJOR >= SIOQ_VERSION_MAJOR_V7,
          "Expected v0.7+, got v0.%u.%u", SIOQ_VERSION_MAJOR, SIOQ_VERSION_MINOR);
    CHECK(SIOQ_VERSION_MAJOR == SIOQ_VERSION_MAJOR_V9 && SIOQ_VERSION_MINOR == 7u,
          "Expected v0.9.7, got v0.%u.%u", SIOQ_VERSION_MAJOR, SIOQ_VERSION_MINOR);
    CHECK(strcmp(SIOQ_VERSION_STR, "0.9.7") == 0, "Expected SIOQ_VERSION_STR == \"0.9.7\"");

    /* 1. Verify sioq_abi_default_align() across all silicon ABIs */
    CHECK(sioq_abi_default_align(SIOQ_ABI_DEFAULT) == 16384u, "DEFAULT align != 16384");
    CHECK(sioq_abi_default_align(SIOQ_ABI_APPLE_NAX) == 16384u, "APPLE_NAX align != 16384");
    CHECK(sioq_abi_default_align(SIOQ_ABI_APPLE_MSIMD) == 16384u, "APPLE_MSIMD align != 16384");
    CHECK(sioq_abi_default_align(SIOQ_ABI_NV_SM12X) == 4096u, "NV_SM12X align != 4096");
    CHECK(sioq_abi_default_align(SIOQ_ABI_AMD_GFX115X) == 4096u, "AMD_GFX115X align != 4096");
    CHECK(sioq_abi_default_align(SIOQ_ABI_NV_SM8X) == 4096u, "NV_SM8X align != 4096");
    CHECK(sioq_abi_default_align(SIOQ_ABI_NV_SM89) == 4096u, "NV_SM89 align != 4096");
    CHECK(sioq_abi_default_align(SIOQ_ABI_NV_SM70) == 4096u, "NV_SM70 align != 4096");
    CHECK(sioq_abi_default_align(SIOQ_ABI_NV_SM100) == 4096u, "NV_SM100 align != 4096");

    /* 2. Verify tier enum values */
    CHECK((int)SIOQ_TIER_FP6_E3M2 == 11, "SIOQ_TIER_FP6_E3M2 != 11");
    CHECK((int)SIOQ_TIER_AFFINE_Q8_G64 == 15, "SIOQ_TIER_AFFINE_Q8_G64 != 15");
    CHECK((int)SIOQ_TIER_FP6_E2M3 == 20, "SIOQ_TIER_FP6_E2M3 != 20");
    CHECK((int)SIOQ_TIER_AFFINE_Q4_G64 == 21, "SIOQ_TIER_AFFINE_Q4_G64 != 21");
    CHECK((int)SIOQ_TIER_AFFINE_Q6_G64 == 22, "SIOQ_TIER_AFFINE_Q6_G64 != 22");

    /* 3. Round-trip sm12x (4096 B aligned) container with FP6_E2M3 + NVFP4 */
    char dir_sm12x[256], dir_gfx[256];
    snprintf(dir_sm12x, sizeof(dir_sm12x), "/tmp/sioq_test_v70_sm12x_%d", (int)getpid());
    snprintf(dir_gfx, sizeof(dir_gfx), "/tmp/sioq_test_v70_gfx115x_%d", (int)getpid());

    {
        sioq_writer_t *w = NULL;
        CHECK(sioq_writer_open(dir_sm12x, SIOQ_PROFILE_L0_LOSSLESS, 4ULL << 20, &w) == SIOQ_OK, "sm12x open");
        CHECK(sioq_writer_set_layout_abi(w, SIOQ_ABI_NV_SM12X, 0u) == SIOQ_OK, "sm12x set_layout_abi");

        /* FP6 E2M3: 64 x 128 -> codes = 64 * 96 = 6144 B, scales = 64 * 4 = 256 B */
        uint8_t e2m3_codes[64u * 96u];
        uint8_t e2m3_scales[64u * 4u];
        for (size_t i = 0; i < sizeof(e2m3_codes); ++i) e2m3_codes[i] = (uint8_t)((i * 29u + 7u) & 0xFFu);
        for (size_t i = 0; i < sizeof(e2m3_scales); ++i) e2m3_scales[i] = (uint8_t)(124u + (i & 7u));

        sioq_tensor_desc_t td_e2m3;
        memset(&td_e2m3, 0, sizeof(td_e2m3));
        snprintf(td_e2m3.name, sizeof(td_e2m3.name), "layers.0.self_attn.q_proj");
        td_e2m3.tier = SIOQ_TIER_FP6_E2M3;
        td_e2m3.act_mode = SIOQ_ACT_BF16;
        td_e2m3.scale_mode = SIOQ_SCALE_UE8M0_RAW;
        td_e2m3.rate_q4 = 25u;
        td_e2m3.rows = 64u;
        td_e2m3.cols = 128u;
        td_e2m3.num_experts = 1u;
        CHECK(sioq_writer_add_tensor(w, &td_e2m3, e2m3_codes, sizeof(e2m3_codes),
                                     e2m3_scales, sizeof(e2m3_scales), NULL, 0u) == SIOQ_OK,
              "sm12x add FP6_E2M3");
        CHECK(sioq_writer_finalize(w) == SIOQ_OK, "sm12x finalize");
        sioq_writer_close(w);

        sioq_reader_t *r = NULL;
        CHECK(sioq_reader_open(dir_sm12x, &r) == SIOQ_OK && r != NULL, "sm12x reader open");
        if (r) {
            CHECK(sioq_reader_layout_abi(r) == SIOQ_ABI_NV_SM12X, "sm12x ABI mismatch");
            CHECK(sioq_reader_payload_align(r) == 4096u, "sm12x align != 4096");
            const void *base = NULL;
            uint64_t sz = 0ULL;
            CHECK(sioq_reader_shard_mapping(r, 0u, &base, &sz) == SIOQ_OK && base != NULL && sz >= 4096ULL,
                  "sm12x shard_mapping failed");
            const sioq_tensor_desc_t *d = sioq_reader_find_tensor(r, "layers.0.self_attn.q_proj");
            CHECK(d != NULL && d->tier == SIOQ_TIER_FP6_E2M3 && (d->data_offset % 4096ULL) == 0ULL,
                  "sm12x FP6_E2M3 descriptor/align mismatch");
            CHECK(sioq_reader_verify_all(r) == SIOQ_OK, "sm12x CRC verify failed");
            sioq_reader_close(r);
        }
    }

    /* 4. Round-trip gfx115x (4096 B aligned) container with AFFINE_Q4_G64 + AFFINE_Q6_G64 */
    {
        sioq_writer_t *w = NULL;
        CHECK(sioq_writer_open(dir_gfx, SIOQ_PROFILE_L0_LOSSLESS, 4ULL << 20, &w) == SIOQ_OK, "gfx115x open");
        CHECK(sioq_writer_set_layout_abi(w, SIOQ_ABI_AMD_GFX115X, 0u) == SIOQ_OK, "gfx115x set_layout_abi");

        /* Q4_G64: 64 x 128 -> codes = 64 * 64 = 4096 B, sb = 64 * 2 * 4 = 512 B */
        uint8_t q4_codes[64u * 64u];
        uint32_t q4_sb[64u * 2u];
        memset(q4_codes, 0x73, sizeof(q4_codes));
        for (size_t i = 0; i < 64u * 2u; ++i) q4_sb[i] = 0xBC003C00u;

        sioq_tensor_desc_t td_q4;
        memset(&td_q4, 0, sizeof(td_q4));
        snprintf(td_q4.name, sizeof(td_q4.name), "layers.0.mlp.experts.w1");
        td_q4.tier = SIOQ_TIER_AFFINE_Q4_G64;
        td_q4.act_mode = SIOQ_ACT_BF16;
        td_q4.scale_mode = SIOQ_SCALE_G64_AFFINE_SB16;
        td_q4.rate_q4 = 18u;
        td_q4.rows = 64u;
        td_q4.cols = 128u;
        td_q4.num_experts = 1u;
        CHECK(sioq_writer_add_tensor(w, &td_q4, q4_codes, sizeof(q4_codes),
                                     q4_sb, sizeof(q4_sb), NULL, 0u) == SIOQ_OK,
              "gfx115x add AFFINE_Q4_G64");

        /* Q6_G64: 64 x 128 -> codes = 64 * 96 = 6144 B, sb = 64 * 2 * 4 = 512 B */
        uint8_t q6_codes[64u * 96u];
        memset(q6_codes, 0x5A, sizeof(q6_codes));
        sioq_tensor_desc_t td_q6 = td_q4;
        snprintf(td_q6.name, sizeof(td_q6.name), "lm_head.weight");
        td_q6.tier = SIOQ_TIER_AFFINE_Q6_G64;
        td_q6.rate_q4 = 26u;
        CHECK(sioq_writer_add_tensor(w, &td_q6, q6_codes, sizeof(q6_codes),
                                     q4_sb, sizeof(q4_sb), NULL, 0u) == SIOQ_OK,
              "gfx115x add AFFINE_Q6_G64");

        CHECK(sioq_writer_finalize(w) == SIOQ_OK, "gfx115x finalize");
        sioq_writer_close(w);

        sioq_reader_t *r = NULL;
        CHECK(sioq_reader_open(dir_gfx, &r) == SIOQ_OK && r != NULL, "gfx115x reader open");
        if (r) {
            CHECK(sioq_reader_layout_abi(r) == SIOQ_ABI_AMD_GFX115X, "gfx115x ABI mismatch");
            CHECK(sioq_reader_payload_align(r) == 4096u, "gfx115x align != 4096");
            CHECK(sioq_reader_verify_all(r) == SIOQ_OK, "gfx115x CRC verify failed");
            sioq_reader_close(r);
        }
    }

    char cmd[640];
    snprintf(cmd, sizeof(cmd), "rm -rf %s %s", dir_sm12x, dir_gfx);
    if (system(cmd) != 0) {}
    printf("[PASS] SIOQ v0.7.0 (sioq_abi_default_align, sm12x/gfx115x 4KiB zero-copy, FP6_E2M3, AFFINE_Q4/Q6_G64)\n");
}

int main(void) {
    printf("=== SIOQ Format & Core Math Unit Tests ===\n");
    test_crc32c_and_rates();
    test_container_multishard_roundtrip();
    test_fwht128_2d_and_kurtosis();
    test_codebooks_remap_stripes();
    test_v6_features_and_v5_compat();
    test_v61_tp_sharding();
    test_v62_companions_and_l0_hot_cluster();
    test_wide_fwht_weights_sha_and_unassigned_ids();
    test_v70_cross_silicon_abi_and_tiers();

    if (g_failures > 0) {
        fprintf(stderr, "FAILED with %d errors\n", g_failures);
        return 1;
    }
    printf("=== ALL FORMAT & MATH TESTS PASSED ===\n");
    return 0;
}
