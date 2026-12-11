#define _POSIX_C_SOURCE 200809L

#include "sioq_format.h"
#include "sioq_kv_cache.h"

#include <fcntl.h>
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

static sioq_kv_meta_t make_meta(uint8_t model_tag, uint8_t prefix_tag,
                                uint32_t seq_len, sioq_kv_layout_t layout) {
    sioq_kv_meta_t m;
    memset(&m, 0, sizeof(m));
    memset(m.key.target_weights_sha256, model_tag, 32u);
    memset(m.key.engine_kv_abi_hash, (uint8_t)(model_tag ^ 0x5Au), 32u);
    memset(m.key.tokenizer_template_hash, (uint8_t)(model_tag ^ 0xA5u), 32u);
    memset(m.key.prefix_xxh3_128, prefix_tag, 16u);
    m.kv_profile.global_k_fmt = SIOQ_KV_FMT_Q8_G32;
    m.kv_profile.global_v_fmt = SIOQ_KV_FMT_FP4_E4M3_BLK16;
    m.kv_profile.swa_kv_fmt = SIOQ_KV_FMT_BF16;
    m.kv_profile.swa_window = 513u;
    m.kv_profile.profile_crc32c = sioq_kv_profile_compute_crc(&m.kv_profile);
    m.key.kv_profile_crc32c = m.kv_profile.profile_crc32c;
    m.layout_kind = layout;
    m.act_mode = SIOQ_ACT_INT8_ROT;
    m.parity_class = SIOQ_PARITY_CLASS_A;
    m.num_layers = 4u;
    m.num_kv_heads = 4u;
    m.head_dim = 128u;
    m.seq_len = seq_len;
    m.stripe_bytes = 65536u;
    return m;
}

static void test_lcp_compute_edge_cases(void) {
    const uint32_t a[6] = {10u, 20u, 30u, 40u, 50u, 60u};
    const uint32_t b[6] = {10u, 20u, 30u, 99u, 50u, 60u};

    CHECK(sioq_kv_compute_lcp(a, 6u, b, 6u) == 3u, "divergent LCP should be 3");
    /* Exact match must be capped at prompt_len - 1 so at least 1 token is prefilled */
    CHECK(sioq_kv_compute_lcp(a, 6u, a, 6u) == 5u, "identical prompt LCP must cap at prompt_len-1");
    /* Longer cached prefix than prompt: capped at prompt_len - 1 */
    CHECK(sioq_kv_compute_lcp(a, 4u, a, 6u) == 3u, "shorter prompt LCP must cap at prompt_len-1");
    /* Shorter cached prefix than prompt: full cached_len is an exact hit */
    CHECK(sioq_kv_compute_lcp(a, 6u, a, 4u) == 4u, "longer prompt should match all 4 cached tokens");
    /* Edge cases: 0 or 1 token prompts */
    CHECK(sioq_kv_compute_lcp(a, 1u, a, 6u) == 0u, "1-token prompt must have LCP=0");
    CHECK(sioq_kv_compute_lcp(a, 0u, a, 6u) == 0u, "0-token prompt must have LCP=0");
    CHECK(sioq_kv_compute_lcp(NULL, 6u, a, 6u) == 0u, "NULL prompt must return 0");
    printf("[PASS] sioq_kv_compute_lcp edge cases\n");
}

static void test_write_read_tokens_and_corruption(const char *dir) {
    char p_legacy[512], p_tok[512];
    snprintf(p_legacy, sizeof(p_legacy), "%s/legacy.sioq-kv", dir);
    snprintf(p_tok, sizeof(p_tok), "%s/with_tokens.sioq-kv", dir);

    uint8_t payload[8192];
    for (size_t i = 0; i < sizeof(payload); ++i) payload[i] = (uint8_t)(i * 131u + 7u);

    /* 1. Legacy v1 file without token_ids still works identically */
    sioq_kv_meta_t m0 = make_meta(0x11u, 0x22u, 64u, SIOQ_KV_LAYOUT_STANDARD);
    CHECK(sioq_kv_cache_write_file(p_legacy, &m0, payload, sizeof(payload)) == SIOQ_OK,
          "legacy write failed");
    struct stat sb;
    CHECK(stat(p_legacy, &sb) == 0 && (sb.st_mode & 0777) == 0600, "legacy perms must be 0600");

    sioq_kv_reader_t *r0 = NULL;
    CHECK(sioq_kv_cache_open_checked(p_legacy, &m0.key, &r0) == SIOQ_OK && r0 != NULL,
          "legacy open_checked failed");
    if (r0) {
        uint32_t tcnt = 99u;
        CHECK(sioq_kv_reader_token_ids(r0, &tcnt) == NULL && tcnt == 0u,
              "legacy file must report 0 token_ids");
        CHECK(sioq_kv_cache_verify_all_stripes(r0) == SIOQ_OK, "legacy stripes verify");
        sioq_kv_cache_close(r0);
    }

    /* 2. File with token_ids[] + SWA window hint */
    uint32_t tids[128];
    for (uint32_t i = 0u; i < 128u; ++i) tids[i] = 1000u + i * 3u;
    sioq_kv_meta_t m1 = make_meta(0x11u, 0x33u, 128u, SIOQ_KV_LAYOUT_STANDARD);
    CHECK(sioq_kv_cache_write_file_with_tokens(p_tok, &m1, payload, sizeof(payload),
                                               tids, 128u, 513u) == SIOQ_OK,
          "write_with_tokens failed");
    CHECK(stat(p_tok, &sb) == 0 && (sb.st_mode & 0777) == 0600, "token file perms must be 0600");

    /* open_for_lcp ignores prefix_xxh3_128 but enforces weights/ABI/profile/tokenizer */
    sioq_kv_key_t diff_prefix_key = m1.key;
    memset(diff_prefix_key.prefix_xxh3_128, 0xFFu, 16u);
    sioq_kv_reader_t *r1 = NULL;
    CHECK(sioq_kv_cache_open_checked(p_tok, &diff_prefix_key, &r1) == SIOQ_ERR_KEY_MISMATCH,
          "open_checked must reject different prefix hash");
    CHECK(sioq_kv_cache_open_for_lcp(p_tok, &diff_prefix_key, &r1) == SIOQ_OK && r1 != NULL,
          "open_for_lcp must allow different prefix hash for same model/ABI/tokenizer");
    if (r1) {
        uint32_t tcnt = 0u;
        const uint32_t *got = sioq_kv_reader_token_ids(r1, &tcnt);
        CHECK(got != NULL && tcnt == 128u && memcmp(got, tids, sizeof(tids)) == 0,
              "token_ids roundtrip mismatch");
        CHECK(sioq_kv_reader_header(r1)->swa_window == 513u, "swa_window roundtrip mismatch");
        CHECK((sioq_kv_reader_header(r1)->flags & SIOQ_KV_FLAG_HAS_TOKEN_IDS) != 0u,
              "HAS_TOKEN_IDS flag missing");
        sioq_kv_cache_close(r1);
    }

    /* Wrong weights_sha256 must STILL be rejected by open_for_lcp! */
    sioq_kv_key_t bad_model_key = m1.key;
    bad_model_key.target_weights_sha256[0] ^= 0x01u;
    CHECK(sioq_kv_cache_open_for_lcp(p_tok, &bad_model_key, &r1) == SIOQ_ERR_KEY_MISMATCH,
          "open_for_lcp must reject different weights_sha256");

    /* Tampering a single byte in token_ids[] must fail CRC32C */
    int fd = open(p_tok, O_RDWR);
    CHECK(fd >= 0, "open p_tok for tamper");
    if (fd >= 0) {
        struct stat tsb;
        CHECK(fstat(fd, &tsb) == 0, "fstat p_tok");
        uint8_t b = 0u;
        CHECK(pread(fd, &b, 1u, tsb.st_size - 4) == 1, "pread last token byte");
        b ^= 0x80u;
        CHECK(pwrite(fd, &b, 1u, tsb.st_size - 4) == 1, "pwrite tampered token byte");
        close(fd);
        CHECK(sioq_kv_cache_open_for_lcp(p_tok, &diff_prefix_key, &r1) == SIOQ_ERR_BAD_CRC,
              "tampered token_ids must fail CRC32C");
    }
    unlink(p_legacy);
    unlink(p_tok);
    printf("[PASS] .sioq-kv token_ids roundtrip, legacy compat, key binding & CRC tamper check\n");
}

static void test_find_best_lcp_and_fp4_zero_copy_slice(const char *dir) {
    char p_short[512], p_long[512], p_other_model[512];
    snprintf(p_short, sizeof(p_short), "%s/entry_short.sioq-kv", dir);
    snprintf(p_long, sizeof(p_long), "%s/entry_long.sioq-kv", dir);
    snprintf(p_other_model, sizeof(p_other_model), "%s/entry_other.sioq-kv", dir);

    /* Simulate compaction / sibling-subagent workload:
     * - Shared system+tools prefix = 700 tokens (> SWA-513!)
     * - entry_short: 400 tokens (exact prefix of system prompt)
     * - entry_long:  1024 tokens (700 shared + 324 turn-A tokens)
     * - entry_other: 1024 tokens matching ALL 1024, but WRONG model weights! */
    const uint32_t seq_long = 1024u;
    const uint32_t seq_short = 400u;
    uint32_t tids_long[1024], tids_prompt[900];
    for (uint32_t i = 0u; i < seq_long; ++i) tids_long[i] = 5000u + i;
    for (uint32_t i = 0u; i < 700u; ++i) tids_prompt[i] = tids_long[i];
    for (uint32_t i = 700u; i < 900u; ++i) tids_prompt[i] = 90000u + i; /* Diverges at 700! */

    /* Build deterministic FP4 side-contiguous KV payload for seq_long */
    sioq_kv_fp4_side_contig_layout_t lay_long, lay_short;
    CHECK(sioq_kv_fp4_side_contig_compute(seq_long, 4u, 4u, 128u, &lay_long) == SIOQ_OK, "lay_long");
    CHECK(sioq_kv_fp4_side_contig_compute(seq_short, 4u, 4u, 128u, &lay_short) == SIOQ_OK, "lay_short");

    uint8_t *pay_long = (uint8_t *)calloc(1u, (size_t)lay_long.total_bytes);
    uint8_t *pay_short = (uint8_t *)calloc(1u, (size_t)lay_short.total_bytes);
    CHECK(pay_long != NULL && pay_short != NULL, "alloc FP4 payloads");
    for (uint64_t i = 0ULL; i < lay_long.codes_bytes; ++i) {
        pay_long[lay_long.codes_offset + i] = (uint8_t)((i * 37ULL + 11ULL) & 0xFFu);
    }
    for (uint64_t i = 0ULL; i < lay_long.scales_bytes; ++i) {
        pay_long[lay_long.scales_offset + i] = (uint8_t)((i * 73ULL + 5ULL) & 0xFFu);
    }
    memcpy(pay_short + lay_short.codes_offset, pay_long + lay_long.codes_offset, (size_t)lay_short.codes_bytes);
    memcpy(pay_short + lay_short.scales_offset, pay_long + lay_long.scales_offset, (size_t)lay_short.scales_bytes);

    sioq_kv_meta_t m_short = make_meta(0x42u, 0x01u, seq_short, SIOQ_KV_LAYOUT_SIDE_CONTIG_FP4);
    sioq_kv_meta_t m_long  = make_meta(0x42u, 0x02u, seq_long,  SIOQ_KV_LAYOUT_SIDE_CONTIG_FP4);
    sioq_kv_meta_t m_other = make_meta(0x99u, 0x03u, seq_long,  SIOQ_KV_LAYOUT_SIDE_CONTIG_FP4);

    CHECK(sioq_kv_cache_write_file_with_tokens(p_short, &m_short, pay_short, (size_t)lay_short.total_bytes,
                                               tids_long, seq_short, 513u) == SIOQ_OK, "write short");
    CHECK(sioq_kv_cache_write_file_with_tokens(p_long, &m_long, pay_long, (size_t)lay_long.total_bytes,
                                               tids_long, seq_long, 513u) == SIOQ_OK, "write long");
    CHECK(sioq_kv_cache_write_file_with_tokens(p_other_model, &m_other, pay_long, (size_t)lay_long.total_bytes,
                                               tids_prompt, 900u, 513u) == SIOQ_OK, "write other model");

    /* 1. Lookup diverged prompt (shares 700 tokens with entry_long, 400 with entry_short) */
    sioq_kv_lcp_match_t match;
    CHECK(sioq_kv_find_best_lcp(dir, &m_long.key, tids_prompt, 900u, 64u, &match) == SIOQ_OK,
          "find_best_lcp should match entry_long");
    CHECK(strcmp(match.file_path, p_long) == 0, "wrong winning file: %s", match.file_path);
    CHECK(match.lcp_len == 700u, "expected lcp=700, got %u", match.lcp_len);
    CHECK(match.cached_seq_len == 1024u, "expected cached_seq_len=1024, got %u", match.cached_seq_len);
    CHECK(!match.exact_hit, "sliced hit must have exact_hit=false");
    CHECK(match.swa_replay_len == 513u, "expected swa_replay_len=min(700,513)=513, got %u", match.swa_replay_len);

    /* 2. Zero-copy in-place slice to L=700 must be memcmp==0 vs [0..700) of original */
    sioq_kv_reader_t *rl = NULL;
    CHECK(sioq_kv_cache_open_for_lcp(match.file_path, &m_long.key, &rl) == SIOQ_OK && rl != NULL,
          "open winning lcp file");
    if (rl) {
        const void *scodes = NULL, *sscales = NULL;
        uint64_t sc_bytes = 0ULL, ss_bytes = 0ULL;
        CHECK(sioq_kv_reader_slice_fp4_side_contig(rl, match.lcp_len,
                                                   &scodes, &sc_bytes, &sscales, &ss_bytes) == SIOQ_OK,
              "slice_fp4_side_contig failed");
        CHECK(sc_bytes == 700ULL * lay_long.token_codes_stride, "sliced codes_bytes mismatch");
        CHECK(ss_bytes == 700ULL * lay_long.token_scale_stride, "sliced scales_bytes mismatch");
        CHECK(memcmp(scodes, pay_long + lay_long.codes_offset, (size_t)sc_bytes) == 0,
              "sliced codes memcmp != 0");
        CHECK(memcmp(sscales, pay_long + lay_long.scales_offset, (size_t)ss_bytes) == 0,
              "sliced scales memcmp != 0");
        sioq_kv_cache_close(rl);
    }

    /* 3. Prompt that diverges at 400 -> tie between entry_short (exact hit!) and entry_long (sliced!) -> must pick exact hit! */
    uint32_t tids_tie[500];
    for (uint32_t i = 0u; i < 400u; ++i) tids_tie[i] = tids_long[i];
    for (uint32_t i = 400u; i < 500u; ++i) tids_tie[i] = 77777u + i;
    CHECK(sioq_kv_find_best_lcp(dir, &m_long.key, tids_tie, 500u, 64u, &match) == SIOQ_OK,
          "tie lookup failed");
    CHECK(strcmp(match.file_path, p_short) == 0 && match.lcp_len == 400u &&
          match.exact_hit && match.swa_replay_len == 0u,
          "tie must prefer exact hit (0 SWA replay!)");

    /* 4. Diverges at 200 (< 513): swa_replay_len == min(200, 513) == 200 */
    uint32_t tids_subswa[300];
    for (uint32_t i = 0u; i < 200u; ++i) tids_subswa[i] = tids_long[i];
    for (uint32_t i = 200u; i < 300u; ++i) tids_subswa[i] = 88888u + i;
    CHECK(sioq_kv_find_best_lcp(dir, &m_long.key, tids_subswa, 300u, 64u, &match) == SIOQ_OK,
          "sub-SWA lookup failed");
    CHECK(match.lcp_len == 200u && !match.exact_hit && match.swa_replay_len == 200u,
          "expected lcp=200 swa_replay=200, got lcp=%u replay=%u", match.lcp_len, match.swa_replay_len);

    /* 5. min_lcp threshold refusal */
    CHECK(sioq_kv_find_best_lcp(dir, &m_long.key, tids_subswa, 300u, 256u, &match) == SIOQ_ERR_NOT_FOUND,
          "must return SIOQ_ERR_NOT_FOUND when lcp < min_lcp");

    free(pay_long);
    free(pay_short);
    unlink(p_short);
    unlink(p_long);
    unlink(p_other_model);
    printf("[PASS] sioq_kv_find_best_lcp & zero-copy FP4 prefix slicing (memcmp == 0)\n");
}

int main(void) {
    char dir[256];
    snprintf(dir, sizeof(dir), "/tmp/sioq_kv_lcp_test_%d", (int)getpid());
    if (mkdir(dir, 0700) != 0) {
        perror("mkdir");
        return 1;
    }

    test_lcp_compute_edge_cases();
    test_write_read_tokens_and_corruption(dir);
    test_find_best_lcp_and_fp4_zero_copy_slice(dir);

    rmdir(dir);
    if (g_failures > 0) {
        fprintf(stderr, "FAILED: %d assertions failed\n", g_failures);
        return 1;
    }
    printf("ALL SIOQ KV CACHE LCP TESTS PASSED!\n");
    return 0;
}
