#define _POSIX_C_SOURCE 200809L

#include "sioq_format.h"
#include "sioq_kv_cache.h"
#include "sioq_math.h"

#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include <utime.h>

static int g_failures = 0;

#define CHECK(cond, fmt, ...)                                                      \
    do {                                                                           \
        if (!(cond)) {                                                             \
            fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__,         \
                    ##__VA_ARGS__);                                                \
            g_failures++;                                                          \
        }                                                                          \
    } while (0)

static uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

static double rand_normal(uint64_t *s) {
    double u1 = ((double)(xorshift64(s) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    double u2 = ((double)(xorshift64(s) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    return sqrt(-2.0 * log(u1)) * cos(6.2831853071795864769 * u2);
}

static void test_v08_hot_fast_generalization(void) {
    const sioq_tier_t hot_tiers[4] = {
        SIOQ_TIER_NATIVE_MXFP4,
        SIOQ_TIER_NATIVE_NVFP4,
        SIOQ_TIER_AFFINE_Q4_G64,
        SIOQ_TIER_HINT4_G16,
    };
    for (size_t t = 0u; t < 4u; ++t) {
        CHECK(sioq_tier_is_hot_fast((uint16_t)hot_tiers[t]), "tier %d should be hot-fast", (int)hot_tiers[t]);

        /* 1. Mixed bank: 2 hot + 4 cold trellis */
        sioq_expert_tier_entry_t mix[6];
        memset(mix, 0, sizeof(mix));
        for (uint32_t e = 0u; e < 6u; ++e) {
            mix[e].expert_id = e;
            mix[e].sub_tier = (e < 2u) ? (uint16_t)hot_tiers[t] : (uint16_t)SIOQ_TIER_TRELLIS_RING128;
            mix[e].flags = (e < 2u) ? SIOQ_EXPERT_FLAG_HOT_CONTIG : 0u;
            mix[e].data_bytes = 1024u;
            mix[e].data_rel_off = (uint64_t)e * 1024ULL;
        }
        uint32_t hc = 0u;
        CHECK(sioq_mixed_bank_check_hot_cold_split(mix, 6u, &hc) && hc == 2u,
              "mixed_bank hot_cold_split failed for tier=%d (hc=%u)", (int)hot_tiers[t], hc);

        /* Interleaved hot after cold must fail */
        mix[4].sub_tier = (uint16_t)hot_tiers[t];
        mix[4].flags = SIOQ_EXPERT_FLAG_HOT_CONTIG;
        CHECK(!sioq_mixed_bank_check_hot_cold_split(mix, 6u, &hc),
              "interleaved hot/cold should fail for tier=%d", (int)hot_tiers[t]);

        /* 2. Lossless L0 hot-clustered bank for all 4 hot-fast tiers */
        sioq_expert_tier_entry_t l0[4];
        memset(l0, 0, sizeof(l0));
        const uint32_t order[4] = {2u, 0u, 3u, 1u};
        for (uint32_t slot = 0u; slot < 4u; ++slot) {
            uint32_t eid = order[slot];
            l0[eid].expert_id = eid;
            l0[eid].sub_tier = (uint16_t)hot_tiers[t];
            l0[eid].flags = (slot < 2u) ? SIOQ_EXPERT_FLAG_HOT_CONTIG : 0u;
            l0[eid].data_bytes = 512u;
            l0[eid].data_rel_off = (uint64_t)slot * 512ULL;
        }
        CHECK(sioq_l0_check_hot_cluster(l0, 4u, &hc) && hc == 2u,
              "l0_check_hot_cluster failed for tier=%d (hc=%u)", (int)hot_tiers[t], hc);

        /* Non-hot-fast tier inside L0 cluster must be rejected */
        l0[1].sub_tier = (uint16_t)SIOQ_TIER_TRELLIS_RING128;
        CHECK(!sioq_l0_check_hot_cluster(l0, 4u, &hc),
              "trellis tier inside l0_check_hot_cluster should fail");
    }
    CHECK(!sioq_tier_is_hot_fast((uint16_t)SIOQ_TIER_TRELLIS_RING128), "trellis must not be hot-fast");
    CHECK(!sioq_tier_is_hot_fast((uint16_t)SIOQ_TIER_HINT6_G128), "HINT6 must not be hot-fast");
    printf("[PASS] sioq_tier_is_hot_fast() generalized for MXFP4/NVFP4/Q4_G64/HINT4_G16 (both validators)\n");
}

static void test_v08_kv_profile_aux_and_fail_closed(void) {
    char dir_v7[256], dir_v8[256], dir_req[256];
    snprintf(dir_v7, sizeof(dir_v7), "/tmp/sioq_v08_test_v7compat_%d", (int)getpid());
    snprintf(dir_v8, sizeof(dir_v8), "/tmp/sioq_v08_test_main_%d", (int)getpid());
    snprintf(dir_req, sizeof(dir_req), "/tmp/sioq_v08_test_req_%d", (int)getpid());

    /* 1. v0.7 pack opens byte-identically under both v0.7 and v0.8 readers */
    {
        sioq_writer_t *w7 = NULL;
        CHECK(sioq_writer_open(dir_v7, SIOQ_PROFILE_L0_LOSSLESS, 4ULL << 20, &w7) == SIOQ_OK, "v7 open");
        CHECK(sioq_writer_set_version(w7, SIOQ_VERSION_MAJOR_V7) == SIOQ_OK, "v7 set_version");
        CHECK(sioq_writer_set_layout_abi(w7, SIOQ_ABI_NV_SM12X, 0u) == SIOQ_OK, "v7 abi");
        uint8_t codes[16u * 96u];
        uint8_t scales[16u * 4u];
        memset(codes, 0x33, sizeof(codes));
        memset(scales, 127, sizeof(scales));
        sioq_tensor_desc_t td;
        memset(&td, 0, sizeof(td));
        snprintf(td.name, sizeof(td.name), "layers.0.q_proj");
        td.tier = SIOQ_TIER_NATIVE_FP6_E2M3;
        td.act_mode = SIOQ_ACT_BF16;
        td.scale_mode = SIOQ_SCALE_UE8M0_RAW;
        td.rows = 16u; td.cols = 128u; td.num_experts = 1u;
        CHECK(sioq_writer_add_tensor(w7, &td, codes, sizeof(codes), scales, sizeof(scales), NULL, 0u) == SIOQ_OK, "v7 add");
        CHECK(sioq_writer_finalize(w7) == SIOQ_OK, "v7 finalize");
        sioq_writer_close(w7);

        sioq_reader_t *r_as_v7 = NULL, *r_as_v8 = NULL;
        CHECK(sioq_reader_open_ex(dir_v7, SIOQ_VERSION_MAJOR_V7, 0u, &r_as_v7) == SIOQ_OK, "v7 open_ex(v7)");
        CHECK(sioq_reader_open(dir_v7, &r_as_v8) == SIOQ_OK, "v7 open(v8)");
        CHECK(sioq_reader_version_major(r_as_v8) == SIOQ_VERSION_MAJOR_V7, "v7 major preserved");
        CHECK(sioq_reader_verify_all(r_as_v8) == SIOQ_OK, "v7 verify_all");
        sioq_reader_close(r_as_v7);
        sioq_reader_close(r_as_v8);
    }

    /* 2. v0.8 container with KV_PROFILE, HINT6, HINT4, known AUX_BLOBs, and unknown OPTIONAL AUX_BLOB */
    {
        sioq_writer_t *w8 = NULL;
        CHECK(sioq_writer_open(dir_v8, SIOQ_PROFILE_P3_INT8_EXACT, 4ULL << 20, &w8) == SIOQ_OK, "v8 open");
        CHECK(sioq_writer_set_version(w8, SIOQ_VERSION_MAJOR_V8) == SIOQ_OK, "v8 set_version");
        CHECK(sioq_writer_set_layout_abi(w8, SIOQ_ABI_APPLE_NAX, 0u) == SIOQ_OK, "v8 abi");

        sioq_kv_profile_t kvp;
        memset(&kvp, 0, sizeof(kvp));
        kvp.global_k_fmt = SIOQ_KV_FMT_Q8_G32;
        kvp.global_v_fmt = SIOQ_KV_FMT_FP4_E4M3_BLK16;
        kvp.swa_kv_fmt = SIOQ_KV_FMT_BF16;
        kvp.flags = SIOQ_KV_PROFILE_FLAG_SIDE_CONTIG_FP4 | SIOQ_KV_PROFILE_FLAG_ASYM_KV;
        kvp.auto_q8_ctx_thr = 65536u;
        kvp.swa_window = 4096u;
        CHECK(sioq_writer_set_kv_profile(w8, &kvp) == SIOQ_OK, "v8 set_kv_profile");

        /* HINT6_G128 tensor (row-scale) */
        uint8_t h6_codes[16u * 96u];
        uint16_t h6_scales[16u];
        memset(h6_codes, 0x22, sizeof(h6_codes));
        for (size_t i = 0; i < 16u; ++i) h6_scales[i] = 0x3C00u;
        sioq_tensor_desc_t td_h6;
        memset(&td_h6, 0, sizeof(td_h6));
        snprintf(td_h6.name, sizeof(td_h6.name), "layers.0.attn.q_proj.hint6");
        td_h6.tier = SIOQ_TIER_HINT6_G128;
        td_h6.act_mode = SIOQ_ACT_INT8_ROT;
        td_h6.rotation = SIOQ_ROT_FWHT128_2D_SIGNS;
        td_h6.scale_mode = SIOQ_SCALE_ROW_FP16_HINT;
        td_h6.rows = 16u; td_h6.cols = 128u; td_h6.num_experts = 1u;
        CHECK(sioq_writer_add_tensor(w8, &td_h6, h6_codes, sizeof(h6_codes),
                                     h6_scales, sizeof(h6_scales), NULL, 0u) == SIOQ_OK, "add HINT6");

        /* HINT4_G16 tensor */
        uint8_t h4_codes[16u * 64u];
        uint8_t h4_subs[16u * 4u];
        uint16_t h4_sup[16u * 1u];
        memset(h4_codes, 0x88, sizeof(h4_codes));
        memset(h4_subs, 0x55, sizeof(h4_subs));
        for (size_t i = 0; i < 16u; ++i) h4_sup[i] = 0x3C00u;
        sioq_tensor_desc_t td_h4;
        memset(&td_h4, 0, sizeof(td_h4));
        snprintf(td_h4.name, sizeof(td_h4.name), "layers.0.mlp.w1.hint4");
        td_h4.tier = SIOQ_TIER_HINT4_G16;
        td_h4.act_mode = SIOQ_ACT_INT8_ROT;
        td_h4.rotation = SIOQ_ROT_FWHT128_2D_SIGNS;
        td_h4.scale_mode = SIOQ_SCALE_G128_U4_SUB16;
        td_h4.rows = 16u; td_h4.cols = 128u; td_h4.num_experts = 1u;
        CHECK(sioq_writer_add_tensor(w8, &td_h4, h4_codes, sizeof(h4_codes),
                                     h4_subs, sizeof(h4_subs), h4_sup, sizeof(h4_sup)) == SIOQ_OK, "add HINT4");

        /* Known required AUX_BLOB (PLE_TABLE) + verify reserved[0..7] untouched! */
        uint8_t ple_blob[256];
        for (size_t i = 0; i < sizeof(ple_blob); ++i) ple_blob[i] = (uint8_t)i;
        sioq_tensor_desc_t td_ple;
        memset(&td_ple, 0, sizeof(td_ple));
        snprintf(td_ple.name, sizeof(td_ple.name), "aux.ple_table");
        td_ple.tier = SIOQ_TIER_AUX_BLOB;
        td_ple.reserved[0] = 0xABu;
        sioq_desc_set_v63_meta(&td_ple, 7u, 5u, SIOQ_U8_CODE_T3, 0.5f);
        sioq_desc_set_aux_meta(&td_ple, SIOQ_AUX_SUBTYPE_PLE_TABLE, 1u, SIOQ_AUX_FLAG_REQUIRED);
        CHECK(td_ple.reserved[0] == 0xABu && td_ple.reserved[1] == 7u && td_ple.reserved[3] == SIOQ_U8_CODE_T3,
              "sioq_desc_set_aux_meta clobbered reserved[0..7]!");
        CHECK(sioq_writer_add_tensor(w8, &td_ple, ple_blob, sizeof(ple_blob), NULL, 0u, NULL, 0u) == SIOQ_OK,
              "add PLE AUX_BLOB");

        /* Unknown OPTIONAL AUX_BLOB (subtype=99, required=0) -> must be skipped safely! */
        uint8_t opt_blob[64];
        memset(opt_blob, 0x7E, sizeof(opt_blob));
        sioq_tensor_desc_t td_opt;
        memset(&td_opt, 0, sizeof(td_opt));
        snprintf(td_opt.name, sizeof(td_opt.name), "aux.future_opt");
        td_opt.tier = SIOQ_TIER_AUX_BLOB;
        sioq_desc_set_aux_meta(&td_opt, 99u, 1u, 0u);
        CHECK(sioq_writer_add_tensor(w8, &td_opt, opt_blob, sizeof(opt_blob), NULL, 0u, NULL, 0u) == SIOQ_OK,
              "add optional unknown AUX_BLOB");

        CHECK(sioq_writer_finalize(w8) == SIOQ_OK, "v8 finalize");
        sioq_writer_close(w8);

        /* Verify header bytes 200..255 (reserved[16..71], 56 B) are strictly zeroed on disk */
        char shard0[512];
        snprintf(shard0, sizeof(shard0), "%s/model-00000.sioq", dir_v8);
        int fd = open(shard0, O_RDONLY);
        CHECK(fd >= 0, "open shard0 raw");
        sioq_file_header_t raw_hdr;
        CHECK(pread(fd, &raw_hdr, sizeof(raw_hdr), 0) == (ssize_t)sizeof(raw_hdr), "pread raw_hdr");
        close(fd);
        for (size_t i = 16u; i < 72u; ++i) {
            CHECK(raw_hdr.reserved[i] == 0u, "header reserved[%zu] not zeroed!", i);
        }

        /* v0.8 reader opens, validates KV_PROFILE, AUX_BLOBs, and CRC32C */
        sioq_reader_t *r8 = NULL;
        CHECK(sioq_reader_open(dir_v8, &r8) == SIOQ_OK && r8 != NULL, "v8 reader open failed");
        if (r8) {
            CHECK(sioq_reader_version_major(r8) == SIOQ_VERSION_MAJOR_V8, "expected v0.8 major");
            const uint32_t fl = sioq_reader_flags(r8);
            CHECK((fl & SIOQ_HDR_FLAG_HAS_KV_PROFILE) != 0u, "missing HAS_KV_PROFILE flag");
            CHECK((fl & SIOQ_HDR_FLAG_HAS_AUX_REQUIRED) != 0u, "missing HAS_AUX_REQUIRED flag");
            CHECK((fl & SIOQ_HDR_FLAG_HAS_AUX_OPTIONAL) != 0u, "missing HAS_AUX_OPTIONAL flag");
            sioq_kv_profile_t got_kv;
            CHECK(sioq_reader_kv_profile(r8, &got_kv), "kv_profile missing");
            CHECK(got_kv.global_k_fmt == SIOQ_KV_FMT_Q8_G32 &&
                  got_kv.global_v_fmt == SIOQ_KV_FMT_FP4_E4M3_BLK16 &&
                  got_kv.auto_q8_ctx_thr == 65536u &&
                  got_kv.swa_window == 4096u &&
                  sioq_kv_profile_validate(&got_kv), "kv_profile roundtrip mismatch");
            const sioq_tensor_desc_t *dple = sioq_reader_find_tensor(r8, "aux.ple_table");
            CHECK(dple != NULL &&
                  sioq_desc_aux_subtype(dple) == SIOQ_AUX_SUBTYPE_PLE_TABLE &&
                  sioq_desc_aux_version(dple) == 1u &&
                  sioq_desc_aux_is_required(dple) &&
                  dple->reserved[0] == 0xABu, "AUX_BLOB metadata mismatch");
            CHECK(sioq_reader_verify_all(r8) == SIOQ_OK, "v8 verify_all failed");
            sioq_reader_close(r8);
        }

        /* Simulated v0.7 reader MUST fail closed on v0.8 / tier >= 23 */
        sioq_reader_t *r_fail = NULL;
        CHECK(sioq_reader_open_ex(dir_v8, SIOQ_VERSION_MAJOR_V7, 0u, &r_fail) == SIOQ_ERR_UNSUPPORTED && !r_fail,
              "simulated v0.7 reader must reject v0.8 tiers >= 23");

        /* Corrupt kv_profile CRC (while recomputing header CRC) -> reader must reject with SIOQ_ERR_BAD_CRC */
        raw_hdr.reserved[12] ^= 0xFFu; /* corrupt profile_crc32c */
        raw_hdr.header_crc32 = 0u;
        raw_hdr.header_crc32 = sioq_crc32c(&raw_hdr, sizeof(raw_hdr), 0u);
        fd = open(shard0, O_RDWR);
        CHECK(fd >= 0 && pwrite(fd, &raw_hdr, sizeof(raw_hdr), 0) == (ssize_t)sizeof(raw_hdr), "rewrite hdr");
        close(fd);
        CHECK(sioq_reader_open(dir_v8, &r_fail) == SIOQ_ERR_BAD_CRC && !r_fail,
              "corrupted kv_profile_crc32c must fail with SIOQ_ERR_BAD_CRC");
    }

    /* 3. Unknown REQUIRED AUX_BLOB (subtype=99, required=1) MUST fail closed! */
    {
        sioq_writer_t *wr = NULL;
        CHECK(sioq_writer_open(dir_req, SIOQ_PROFILE_L0_LOSSLESS, 4ULL << 20, &wr) == SIOQ_OK, "req open");
        uint8_t blob[32] = {1, 2, 3, 4};
        sioq_tensor_desc_t td;
        memset(&td, 0, sizeof(td));
        snprintf(td.name, sizeof(td.name), "aux.future_required");
        td.tier = SIOQ_TIER_AUX_BLOB;
        sioq_desc_set_aux_meta(&td, 99u, 1u, SIOQ_AUX_FLAG_REQUIRED);
        CHECK(sioq_writer_add_tensor(wr, &td, blob, sizeof(blob), NULL, 0u, NULL, 0u) == SIOQ_OK, "add req");
        CHECK(sioq_writer_finalize(wr) == SIOQ_OK, "req finalize");
        sioq_writer_close(wr);

        sioq_reader_t *rr = NULL;
        CHECK(sioq_reader_open(dir_req, &rr) == SIOQ_ERR_UNSUPPORTED && !rr,
              "unknown required=1 AUX_BLOB must fail closed with SIOQ_ERR_UNSUPPORTED");
    }

    char cmd[1024];
    snprintf(cmd, sizeof(cmd), "rm -rf %s %s %s", dir_v7, dir_v8, dir_req);
    (void)system(cmd);
    printf("[PASS] v0.8 KV_PROFILE (bytes 184..199, 56B free zeroed), AUX_BLOB, v0.7 compat & fail-closed\n");
}

static void test_sioq_kv_cache_and_arc(void) {
    char dir_kv[256], kv_path[320];
    snprintf(dir_kv, sizeof(dir_kv), "/tmp/sioq_kv_test_%d", (int)getpid());
    mkdir(dir_kv, 0700);
    snprintf(kv_path, sizeof(kv_path), "%s/prefix_a.sioq-kv", dir_kv);

    /* Side-contiguous FP4 layout > 512 KiB (3 stripes of 256 KiB) */
    sioq_kv_fp4_side_contig_layout_t lay;
    CHECK(sioq_kv_fp4_side_contig_compute(128u, 4u, 8u, 128u, &lay) == SIOQ_OK, "fp4 layout compute");
    CHECK(lay.codes_bytes == 128ULL * 4ULL * 2ULL * 8ULL * 64ULL, "fp4 codes_bytes");
    CHECK(lay.scales_bytes == 128ULL * 4ULL * 2ULL * 8ULL * 8ULL, "fp4 scales_bytes");
    CHECK(lay.total_bytes > 512ULL * 1024ULL, "expect > 2 stripes");

    uint8_t *payload = (uint8_t *)malloc((size_t)lay.total_bytes);
    CHECK(payload != NULL, "OOM");
    for (size_t i = 0; i < (size_t)lay.total_bytes; ++i) {
        payload[i] = (uint8_t)((i * 37u + 11u) & 0xFFu);
    }

    sioq_kv_profile_t kvp;
    memset(&kvp, 0, sizeof(kvp));
    kvp.global_k_fmt = SIOQ_KV_FMT_Q8_G32;
    kvp.global_v_fmt = SIOQ_KV_FMT_FP4_E4M3_BLK16;
    kvp.swa_kv_fmt = SIOQ_KV_FMT_BF16;
    kvp.flags = SIOQ_KV_PROFILE_FLAG_SIDE_CONTIG_FP4 | SIOQ_KV_PROFILE_FLAG_ASYM_KV;
    kvp.profile_crc32c = sioq_kv_profile_compute_crc(&kvp);

    sioq_kv_meta_t meta;
    memset(&meta, 0, sizeof(meta));
    memset(meta.key.target_weights_sha256, 0x11, 32u);
    meta.key.kv_profile_crc32c = kvp.profile_crc32c;
    memset(meta.key.engine_kv_abi_hash, 0x22, 32u);
    memset(meta.key.tokenizer_template_hash, 0x33, 32u);
    memset(meta.key.prefix_xxh3_128, 0x44, 16u);
    meta.kv_profile = kvp;
    meta.layout_kind = SIOQ_KV_LAYOUT_SIDE_CONTIG_FP4;
    meta.act_mode = SIOQ_ACT_BF16;
    meta.parity_class = SIOQ_PARITY_CLASS_A;
    meta.num_layers = 4u;
    meta.num_kv_heads = 8u;
    meta.head_dim = 128u;
    meta.seq_len = 128u;

    CHECK(sioq_kv_cache_write_file(kv_path, &meta, payload, (size_t)lay.total_bytes) == SIOQ_OK,
          "sioq_kv_cache_write_file failed");

    /* Verify strict 0600 owner-only permissions */
    struct stat sb;
    CHECK(stat(kv_path, &sb) == 0 && (sb.st_mode & 0777) == 0600,
          ".sioq-kv file permissions must be 0600, got %04o", (unsigned)(sb.st_mode & 0777));

    /* Open with exact key -> PASS + 4 KiB alignment + all stripes CRC PASS */
    sioq_kv_reader_t *kr = NULL;
    CHECK(sioq_kv_cache_open_checked(kv_path, &meta.key, &kr) == SIOQ_OK && kr != NULL,
          "checked open with matching key failed");
    if (kr) {
        const sioq_kv_file_header_t *kh = sioq_kv_reader_header(kr);
        CHECK(kh->payload_offset == 4096ULL && kh->stripe_bytes == SIOQ_KV_STRIPE_BYTES &&
              kh->stripe_count == 3u, "kv header geometry mismatch");
        uint64_t pbytes = 0ULL;
        const void *pptr = sioq_kv_reader_payload(kr, &pbytes);
        CHECK(pbytes == lay.total_bytes && memcmp(pptr, payload, (size_t)pbytes) == 0,
              "kv payload roundtrip mismatch");
        CHECK(sioq_kv_cache_verify_all_stripes(kr) == SIOQ_OK, "stripe CRC verify failed");
        sioq_kv_cache_close(kr);
    }

    /* Mismatch refusal for EVERY ONE of the 5 binding fields (including engine_kv_abi_hash!) */
    for (int field = 0; field < 5; ++field) {
        sioq_kv_key_t bad = meta.key;
        if (field == 0) bad.target_weights_sha256[7] ^= 1u;
        else if (field == 1) bad.kv_profile_crc32c ^= 1u;
        else if (field == 2) bad.engine_kv_abi_hash[0] ^= 0x80u;
        else if (field == 3) bad.tokenizer_template_hash[31] ^= 1u;
        else bad.prefix_xxh3_128[15] ^= 1u;
        sioq_kv_reader_t *bad_r = NULL;
        CHECK(sioq_kv_cache_open_checked(kv_path, &bad, &bad_r) == SIOQ_ERR_KEY_MISMATCH && !bad_r,
              "key field %d mismatch must fail with SIOQ_ERR_KEY_MISMATCH", field);
    }

    /* Corrupt 1 byte in stripe 1 -> stripe 0 PASS, stripe 1 BAD_CRC */
    {
        int fd = open(kv_path, O_RDWR);
        CHECK(fd >= 0, "open kv for bitflip");
        uint8_t b = 0;
        const off_t off = (off_t)(4096ULL + (uint64_t)SIOQ_KV_STRIPE_BYTES + 17ULL);
        CHECK(pread(fd, &b, 1u, off) == 1, "pread bitflip");
        b ^= 0x01u;
        CHECK(pwrite(fd, &b, 1u, off) == 1, "pwrite bitflip");
        close(fd);

        sioq_kv_reader_t *rc = NULL;
        CHECK(sioq_kv_cache_open_checked(kv_path, &meta.key, &rc) == SIOQ_OK && rc != NULL, "open corrupted");
        if (rc) {
            CHECK(sioq_kv_cache_verify_stripe(rc, 0u) == SIOQ_OK, "stripe 0 should still pass");
            CHECK(sioq_kv_cache_verify_stripe(rc, 1u) == SIOQ_ERR_BAD_CRC, "stripe 1 must fail CRC");
            CHECK(sioq_kv_cache_verify_all_stripes(rc) == SIOQ_ERR_BAD_CRC, "verify_all must fail");
            sioq_kv_cache_close(rc);
        }
    }

    /* Scan-resistant ARC (T1/T2 + B1/B2) quota test */
    {
        sioq_kv_arc_t *arc = sioq_kv_arc_create(400ULL);
        CHECK(arc != NULL, "arc create");
        uint64_t ev[8];
        size_t nev = 0u;
        CHECK(!sioq_kv_arc_touch(arc, 1u, 100ULL, ev, 8u, &nev), "miss 1");
        CHECK(!sioq_kv_arc_touch(arc, 2u, 100ULL, ev, 8u, &nev), "miss 2");
        CHECK(sioq_kv_arc_touch(arc, 1u, 100ULL, ev, 8u, &nev), "hit 1 -> T2");
        CHECK(sioq_kv_arc_touch(arc, 2u, 100ULL, ev, 8u, &nev), "hit 2 -> T2");
        for (uint64_t k = 100u; k < 108u; ++k) {
            CHECK(!sioq_kv_arc_touch(arc, k, 100ULL, ev, 8u, &nev), "scan miss");
        }
        CHECK(sioq_kv_arc_contains(arc, 1u) && sioq_kv_arc_contains(arc, 2u),
              "ARC must protect frequent T2 prompts from one-time scans");
        CHECK(sioq_kv_arc_resident_bytes(arc) <= 400ULL, "ARC exceeded max_bytes");
        sioq_kv_arc_destroy(arc);
    }

    /* Directory LRU disk quota enforcement test */
    {
        char f1[320], f2[320];
        snprintf(f1, sizeof(f1), "%s/old.sioq-kv", dir_kv);
        snprintf(f2, sizeof(f2), "%s/new.sioq-kv", dir_kv);
        uint8_t tiny[4096];
        memset(tiny, 0x5A, sizeof(tiny));
        meta.layout_kind = SIOQ_KV_LAYOUT_STANDARD;
        CHECK(sioq_kv_cache_write_file(f1, &meta, tiny, sizeof(tiny)) == SIOQ_OK, "write old");
        CHECK(sioq_kv_cache_write_file(f2, &meta, tiny, sizeof(tiny)) == SIOQ_OK, "write new");
        struct utimbuf ut_old = {1700000000, 1700000000};
        struct utimbuf ut_new = {1700000500, 1700000500};
        utime(f1, &ut_old);
        utime(f2, &ut_new);
        /* Remove large prefix_a so only old + new remain (~16 KiB total), enforce 10 KiB cap */
        unlink(kv_path);
        uint32_t removed = 0u;
        uint64_t rem_b = 0ULL;
        CHECK(sioq_kv_enforce_disk_quota(dir_kv, 10000ULL, &removed, &rem_b) == SIOQ_OK, "disk quota");
        CHECK(removed == 1u && rem_b <= 10000ULL, "expected 1 oldest file evicted (removed=%u, rem=%llu)",
              removed, (unsigned long long)rem_b);
        CHECK(access(f1, F_OK) != 0 && access(f2, F_OK) == 0, "oldest file should be evicted first");
    }

    free(payload);
    char cmd[512];
    snprintf(cmd, sizeof(cmd), "rm -rf %s", dir_kv);
    (void)system(cmd);
    printf("[PASS] .sioq-kv (4KiB hdr, 0600, 5-key mismatch refusal, 256KiB stripe CRC, FP4 side-contig, ARC & disk quota)\n");
}

static void test_hint6_and_hint4_0ulp_parity(void) {
    /* 1. Exhaustive HINT6 (u6 << 2) ^ 0x80 scalar & SWAR check over [1..63] */
    for (uint8_t u = 1u; u <= 63u; ++u) {
        int8_t got = sioq_hint6_u6_to_i8(u);
        int8_t want = (int8_t)(4 * ((int)u - 32));
        CHECK(got == want, "HINT6 u6=%u -> %d != %d", u, (int)got, (int)want);
    }
    CHECK(sioq_hint6_u6_to_i8(32u) == 0, "HINT6 u6=32 must be exact 0");
    {
        uint32_t p = 1u | (32u << 8u) | (63u << 16u) | (17u << 24u);
        uint32_t r = sioq_hint6_u6x4_to_i8x4(p);
        CHECK((int8_t)(r & 0xFFu) == -124 &&
              (int8_t)((r >> 8u) & 0xFFu) == 0 &&
              (int8_t)((r >> 16u) & 0xFFu) == 124 &&
              (int8_t)((r >> 24u) & 0xFFu) == -60, "HINT6 SWAR mismatch");
    }

    const uint32_t M = 8u, N = 32u, K = 256u;
    const uint64_t rot_seed = 0x510C0008CAFEBABEULL;
    float *W = (float *)malloc((size_t)N * K * sizeof(float));
    float *W_dec = (float *)malloc((size_t)N * K * sizeof(float));
    int8_t *A_i8 = (int8_t *)malloc((size_t)M * K);
    float a_sc[8];
    uint64_t rng = 0x123456789ABCDEF1ULL;
    for (size_t i = 0; i < (size_t)N * K; ++i) {
        double v = rand_normal(&rng) * 0.04;
        if ((i % 256u) == 19u) v *= 9.0; /* heavy-tailed outlier channel */
        W[i] = (float)v;
    }
    for (uint32_t m = 0u; m < M; ++m) {
        a_sc[m] = 0.015f + 0.004f * (float)m;
        for (uint32_t k = 0u; k < K; ++k) {
            A_i8[m * K + k] = (int8_t)((int)(xorshift64(&rng) % 255ULL) - 127);
        }
    }

    /* 2. HINT6 row-scale & g128 encode/decode SNR + 0-ULP integer dot-product parity */
    const sioq_scale_mode_t h6_modes[2] = {SIOQ_SCALE_ROW_FP16_HINT, SIOQ_SCALE_G128_FP16_HINT};
    for (int mi = 0; mi < 2; ++mi) {
        const sioq_scale_mode_t sm = h6_modes[mi];
        uint8_t *codes = (uint8_t *)malloc((size_t)N * (K / 4u) * 3u);
        uint16_t *scales = (uint16_t *)malloc((size_t)N * (K / 128u) * sizeof(uint16_t));
        int8_t *w_i8 = (int8_t *)malloc((size_t)N * K);
        float *C_got = (float *)malloc((size_t)M * N * sizeof(float));
        float *C_ref = (float *)malloc((size_t)M * N * sizeof(float));

        CHECK(sioq_hint6_encode(W, N, K, sm, rot_seed, codes, scales) == SIOQ_OK, "hint6 encode");
        CHECK(sioq_hint6_decode(codes, scales, N, K, sm, rot_seed, W_dec) == SIOQ_OK, "hint6 decode");
        CHECK(sioq_hint6_unpack_i8(codes, N, K, w_i8) == SIOQ_OK, "hint6 unpack_i8");
        CHECK(sioq_hint6_gemm_a8_ref(A_i8, a_sc, codes, scales, sm, M, N, K, C_got) == SIOQ_OK, "hint6 gemm");

        double sig = 0.0, err = 0.0;
        for (size_t i = 0; i < (size_t)N * K; ++i) {
            sig += (double)W[i] * W[i];
            double d = (double)W[i] - W_dec[i];
            err += d * d;
        }
        double snr = 10.0 * log10(sig / (err + 1e-30));
        CHECK(snr > 29.0, "HINT6 mode=%d SNR too low: %.2f dB", (int)sm, snr);

        /* Direct unpacked int8 x int8 -> int32 check: must match 0-ULP (bit-exact memcmp!) */
        for (uint32_t m = 0u; m < M; ++m) {
            for (uint32_t n = 0u; n < N; ++n) {
                if (sm == SIOQ_SCALE_ROW_FP16_HINT) {
                    int32_t acc = 0;
                    for (uint32_t k = 0u; k < K; ++k) acc += (int32_t)A_i8[m * K + k] * (int32_t)w_i8[n * K + k];
                    C_ref[m * N + n] = ((float)acc * a_sc[m]) * sioq_f16_to_f32(scales[n]);
                } else {
                    float acc_f = 0.0f;
                    for (uint32_t b = 0u; b < K / 128u; ++b) {
                        int32_t blk = 0;
                        for (uint32_t j = 0u; j < 128u; ++j)
                            blk += (int32_t)A_i8[m * K + b * 128u + j] * (int32_t)w_i8[n * K + b * 128u + j];
                        acc_f += (float)blk * sioq_f16_to_f32(scales[n * (K / 128u) + b]);
                    }
                    C_ref[m * N + n] = acc_f * a_sc[m];
                }
            }
        }
        CHECK(memcmp(C_got, C_ref, (size_t)M * N * sizeof(float)) == 0,
              "HINT6 mode=%d GEMM not 0-ULP bit-exact!", (int)sm);
        free(codes); free(scales); free(w_i8); free(C_got); free(C_ref);
    }

    /* 3. HINT4 U4-linear & LOG4-E2M1 encode/decode SNR + range [-112..+112] + 0-ULP GEMM parity */
    const sioq_scale_mode_t h4_modes[2] = {SIOQ_SCALE_G128_U4_SUB16, SIOQ_SCALE_G128_LOG4_SUB16};
    for (int mi = 0; mi < 2; ++mi) {
        const sioq_scale_mode_t sm = h4_modes[mi];
        uint8_t *codes = (uint8_t *)malloc((size_t)N * (K / 2u));
        uint8_t *subs = (uint8_t *)malloc((size_t)N * (K / 32u));
        uint16_t *supers = (uint16_t *)malloc((size_t)N * (K / 128u) * sizeof(uint16_t));
        int8_t *w_i8 = (int8_t *)malloc((size_t)N * K);
        float *C_got = (float *)malloc((size_t)M * N * sizeof(float));
        float *C_ref = (float *)malloc((size_t)M * N * sizeof(float));

        CHECK(sioq_hint4_encode(W, N, K, sm, rot_seed, codes, subs, supers) == SIOQ_OK, "hint4 encode");
        CHECK(sioq_hint4_decode(codes, subs, supers, N, K, sm, rot_seed, W_dec) == SIOQ_OK, "hint4 decode");
        CHECK(sioq_hint4_unpack_i8(codes, subs, N, K, sm, w_i8) == SIOQ_OK, "hint4 unpack_i8");
        CHECK(sioq_hint4_gemm_a8_ref(A_i8, a_sc, codes, subs, supers, sm, M, N, K, C_got) == SIOQ_OK, "hint4 gemm");

        for (size_t i = 0; i < (size_t)N * K; ++i) {
            CHECK(w_i8[i] >= -112 && w_i8[i] <= 112, "HINT4 w_i8 out of [-112..+112]: %d", (int)w_i8[i]);
        }
        double sig = 0.0, err = 0.0;
        for (size_t i = 0; i < (size_t)N * K; ++i) {
            sig += (double)W[i] * W[i];
            double d = (double)W[i] - W_dec[i];
            err += d * d;
        }
        double snr = 10.0 * log10(sig / (err + 1e-30));
        CHECK(snr > 18.0, "HINT4 mode=%d SNR too low: %.2f dB", (int)sm, snr);

        for (uint32_t m = 0u; m < M; ++m) {
            for (uint32_t n = 0u; n < N; ++n) {
                float acc_f = 0.0f;
                for (uint32_t b = 0u; b < K / 128u; ++b) {
                    int32_t blk = 0;
                    for (uint32_t j = 0u; j < 128u; ++j)
                        blk += (int32_t)A_i8[m * K + b * 128u + j] * (int32_t)w_i8[n * K + b * 128u + j];
                    acc_f += (float)blk * sioq_f16_to_f32(supers[n * (K / 128u) + b]);
                }
                C_ref[m * N + n] = acc_f * a_sc[m];
            }
        }
        CHECK(memcmp(C_got, C_ref, (size_t)M * N * sizeof(float)) == 0,
              "HINT4 mode=%d GEMM not 0-ULP bit-exact!", (int)sm);
        free(codes); free(subs); free(supers); free(w_i8); free(C_got); free(C_ref);
    }

    free(W); free(W_dec); free(A_i8);
    printf("[PASS] HINT6 (row & g128) and HINT4 (U4 linear & LOG4) 0-ULP integer dot-product parity & SNR\n");
}

int main(void) {
    printf("=== SIOQ v0.8 Container, .sioq-kv & HINT6/HINT4 Unit Tests ===\n");
    test_v08_hot_fast_generalization();
    test_v08_kv_profile_aux_and_fail_closed();
    test_sioq_kv_cache_and_arc();
    test_hint6_and_hint4_0ulp_parity();

    if (g_failures > 0) {
        fprintf(stderr, "FAILED with %d errors\n", g_failures);
        return 1;
    }
    printf("=== ALL SIOQ v0.8 & KV TESTS PASSED ===\n");
    return 0;
}
