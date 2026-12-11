#define _POSIX_C_SOURCE 200809L
#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#endif

#include "sioq_kv_cache.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

_Static_assert(sizeof(sioq_kv_file_header_t) == SIOQ_KV_HEADER_BYTES,
               "sioq_kv_file_header_t must be exact 4096 bytes");

/* =========================================================================
 * Side-Contiguous Per-Token FP4 Scale Layout Helper
 * ========================================================================= */

sioq_status_t sioq_kv_fp4_side_contig_compute(uint32_t seq_len,
                                              uint32_t num_layers,
                                              uint32_t num_kv_heads,
                                              uint32_t head_dim,
                                              sioq_kv_fp4_side_contig_layout_t *out_layout) {
    if (!out_layout || seq_len == 0u || num_layers == 0u || num_kv_heads == 0u ||
        head_dim == 0u || (head_dim & 15u) != 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    const uint64_t tok_codes = (uint64_t)num_layers * 2ULL * (uint64_t)num_kv_heads * (uint64_t)(head_dim >> 1u);
    const uint64_t tok_scales = (uint64_t)num_layers * 2ULL * (uint64_t)num_kv_heads * (uint64_t)(head_dim >> 4u);
    const uint64_t codes_bytes = (uint64_t)seq_len * tok_codes;
    const uint64_t scales_offset = sioq_align_up(codes_bytes, 64ULL);
    const uint64_t scales_bytes = (uint64_t)seq_len * tok_scales;
    if (scales_offset == ~0ULL || scales_bytes > (~0ULL) - scales_offset) {
        return SIOQ_ERR_OVERFLOW;
    }
    out_layout->codes_offset = 0ULL;
    out_layout->codes_bytes = codes_bytes;
    out_layout->scales_offset = scales_offset;
    out_layout->scales_bytes = scales_bytes;
    out_layout->total_bytes = scales_offset + scales_bytes;
    out_layout->token_codes_stride = tok_codes;
    out_layout->token_scale_stride = tok_scales;
    return SIOQ_OK;
}

/* =========================================================================
 * Atomic 0600 .sioq-kv Writer & Checked Zero-Copy mmap Reader
 * ========================================================================= */

static sioq_status_t kv_write_all_at(int fd, uint64_t offset, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    const size_t max_chunk = (size_t)128u << 20;
    size_t done = 0u;
    while (done < len) {
        size_t rem = len - done;
        size_t step = (rem > max_chunk) ? max_chunk : rem;
        ssize_t n = pwrite(fd, p + done, step, (off_t)(offset + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            return SIOQ_ERR_IO;
        }
        if (n == 0) return SIOQ_ERR_IO;
        done += (size_t)n;
    }
    return SIOQ_OK;
}

sioq_status_t sioq_kv_cache_write_file_with_tokens(const char *file_path,
                                                   const sioq_kv_meta_t *meta,
                                                   const void *payload,
                                                   size_t payload_bytes,
                                                   const uint32_t *token_ids,
                                                   uint32_t token_count,
                                                   uint32_t swa_window) {
    if (!file_path || file_path[0] == '\0' || !meta || (payload_bytes > 0u && !payload)) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (token_count > 0u && !token_ids) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (meta->layout_kind != SIOQ_KV_LAYOUT_STANDARD &&
        meta->layout_kind != SIOQ_KV_LAYOUT_SIDE_CONTIG_FP4) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (meta->layout_kind == SIOQ_KV_LAYOUT_SIDE_CONTIG_FP4) {
        sioq_kv_fp4_side_contig_layout_t lay;
        sioq_status_t st = sioq_kv_fp4_side_contig_compute(
            meta->seq_len, meta->num_layers, meta->num_kv_heads, meta->head_dim, &lay);
        if (st != SIOQ_OK || (uint64_t)payload_bytes < lay.total_bytes) {
            return SIOQ_ERR_INVALID_ARG;
        }
    }

    const uint32_t stripe_b = (meta->stripe_bytes == 0u) ? SIOQ_KV_STRIPE_BYTES : meta->stripe_bytes;
    if (stripe_b < 4096u || (stripe_b & 4095u) != 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    const uint32_t stripe_count = (payload_bytes == 0u)
                                      ? 0u
                                      : (uint32_t)(((uint64_t)payload_bytes + (uint64_t)stripe_b - 1ULL) / (uint64_t)stripe_b);

    uint32_t *stripe_crcs = stripe_count ? (uint32_t *)malloc((size_t)stripe_count * sizeof(uint32_t)) : NULL;
    if (stripe_count && !stripe_crcs) {
        return SIOQ_ERR_OOM;
    }
    const uint8_t *pbytes = (const uint8_t *)payload;
    for (uint32_t i = 0u; i < stripe_count; ++i) {
        const size_t off = (size_t)i * (size_t)stripe_b;
        const size_t len = (payload_bytes - off > (size_t)stripe_b) ? (size_t)stripe_b : (payload_bytes - off);
        stripe_crcs[i] = sioq_crc32c(pbytes + off, len, 0u);
    }

    sioq_kv_profile_t kvp = meta->kv_profile;
    kvp.profile_crc32c = sioq_kv_profile_compute_crc(&kvp);

    const uint64_t payload_off = (uint64_t)SIOQ_KV_HEADER_BYTES;
    const uint64_t crc_off = sioq_align_up(payload_off + (uint64_t)payload_bytes, 4ULL);
    const uint64_t tok_off = (token_count > 0u) ? (crc_off + (uint64_t)stripe_count * 4ULL) : 0ULL;
    const size_t tok_bytes = (size_t)token_count * sizeof(uint32_t);
    const uint32_t tok_crc = (token_count > 0u) ? sioq_crc32c(token_ids, tok_bytes, 0u) : 0u;

    sioq_kv_file_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic = SIOQ_KV_MAGIC;
    hdr.version = SIOQ_KV_VERSION;
    hdr.header_bytes = SIOQ_KV_HEADER_BYTES;
    hdr.flags = meta->flags | ((token_count > 0u) ? SIOQ_KV_FLAG_HAS_TOKEN_IDS : 0u);
    memcpy(hdr.target_weights_sha256, meta->key.target_weights_sha256, 32u);
    hdr.kv_profile_crc32c = (meta->key.kv_profile_crc32c != 0u)
                                ? meta->key.kv_profile_crc32c
                                : kvp.profile_crc32c;
    hdr.layout_kind = (uint32_t)meta->layout_kind;
    memcpy(hdr.engine_kv_abi_hash, meta->key.engine_kv_abi_hash, 32u);
    memcpy(hdr.tokenizer_template_hash, meta->key.tokenizer_template_hash, 32u);
    memcpy(hdr.prefix_xxh3_128, meta->key.prefix_xxh3_128, 16u);
    hdr.kv_profile = kvp;
    hdr.act_mode = (uint32_t)meta->act_mode;
    hdr.parity_class = (uint32_t)meta->parity_class;
    hdr.num_layers = meta->num_layers;
    hdr.num_kv_heads = meta->num_kv_heads;
    hdr.head_dim = meta->head_dim;
    hdr.seq_len = meta->seq_len;
    hdr.stripe_bytes = stripe_b;
    hdr.stripe_count = stripe_count;
    hdr.payload_offset = payload_off;
    hdr.payload_bytes = (uint64_t)payload_bytes;
    hdr.stripe_crc_offset = crc_off;
    hdr.token_ids_offset = tok_off;
    hdr.token_ids_count = token_count;
    hdr.token_ids_crc32c = tok_crc;
    hdr.swa_window = swa_window;
    hdr.header_crc32c = 0u;
    hdr.header_crc32c = sioq_crc32c(&hdr, sizeof(hdr), 0u);

    char tmp_path[1024];
    int pn = snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%ld", file_path, (long)getpid());
    if (pn < 0 || (size_t)pn >= sizeof(tmp_path)) {
        free(stripe_crcs);
        return SIOQ_ERR_INVALID_ARG;
    }

    int fd = open(tmp_path, O_RDWR | O_CREAT | O_TRUNC, (mode_t)SIOQ_KV_FILE_MODE);
    if (fd < 0) {
        free(stripe_crcs);
        return SIOQ_ERR_IO;
    }
    /* Explicitly enforce owner-only 0600 regardless of process umask */
    if (fchmod(fd, (mode_t)SIOQ_KV_FILE_MODE) != 0) {
        close(fd);
        unlink(tmp_path);
        free(stripe_crcs);
        return SIOQ_ERR_IO;
    }

    sioq_status_t st = kv_write_all_at(fd, 0ULL, &hdr, sizeof(hdr));
    if (st == SIOQ_OK && payload_bytes > 0u) {
        st = kv_write_all_at(fd, payload_off, payload, payload_bytes);
    }
    if (st == SIOQ_OK && crc_off > payload_off + (uint64_t)payload_bytes) {
        uint8_t pad[4] = {0};
        st = kv_write_all_at(fd, payload_off + (uint64_t)payload_bytes, pad,
                             (size_t)(crc_off - (payload_off + (uint64_t)payload_bytes)));
    }
    if (st == SIOQ_OK && stripe_count > 0u) {
        st = kv_write_all_at(fd, crc_off, stripe_crcs, (size_t)stripe_count * sizeof(uint32_t));
    }
    if (st == SIOQ_OK && token_count > 0u) {
        st = kv_write_all_at(fd, tok_off, token_ids, tok_bytes);
    }
    free(stripe_crcs);

    if (close(fd) != 0 && st == SIOQ_OK) {
        st = SIOQ_ERR_IO;
    }
    if (st != SIOQ_OK) {
        unlink(tmp_path);
        return st;
    }
    if (rename(tmp_path, file_path) != 0) {
        unlink(tmp_path);
        return SIOQ_ERR_IO;
    }
    return SIOQ_OK;
}

sioq_status_t sioq_kv_cache_write_file(const char *file_path,
                                       const sioq_kv_meta_t *meta,
                                       const void *payload,
                                       size_t payload_bytes) {
    return sioq_kv_cache_write_file_with_tokens(file_path, meta, payload, payload_bytes, NULL, 0u, 0u);
}

struct sioq_kv_reader {
    void                  *base;
    uint64_t               file_size;
    sioq_kv_file_header_t  hdr;
};

static sioq_status_t kv_cache_open_internal(const char *file_path,
                                            const sioq_kv_key_t *expected_key,
                                            bool check_prefix_hash,
                                            sioq_kv_reader_t **out_reader) {
    if (!file_path || file_path[0] == '\0' || !out_reader) {
        return SIOQ_ERR_INVALID_ARG;
    }
    *out_reader = NULL;

    int fd = open(file_path, O_RDONLY);
    if (fd < 0) return SIOQ_ERR_IO;

    struct stat sb;
    if (fstat(fd, &sb) != 0) {
        close(fd);
        return SIOQ_ERR_IO;
    }
    if (sb.st_size < (off_t)SIOQ_KV_HEADER_BYTES) {
        close(fd);
        return SIOQ_ERR_BAD_MAGIC;
    }
    const uint64_t fsize = (uint64_t)sb.st_size;
    void *base = mmap(NULL, (size_t)fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (base == MAP_FAILED) {
        return SIOQ_ERR_IO;
    }

    sioq_kv_file_header_t hdr;
    memcpy(&hdr, base, sizeof(hdr));
    if (hdr.magic != SIOQ_KV_MAGIC ||
        hdr.version != SIOQ_KV_VERSION ||
        hdr.header_bytes != SIOQ_KV_HEADER_BYTES) {
        munmap(base, (size_t)fsize);
        return SIOQ_ERR_BAD_MAGIC;
    }

    const uint32_t stored_crc = hdr.header_crc32c;
    hdr.header_crc32c = 0u;
    const uint32_t calc_crc = sioq_crc32c(&hdr, sizeof(hdr), 0u);
    if (calc_crc != stored_crc) {
        munmap(base, (size_t)fsize);
        return SIOQ_ERR_BAD_CRC;
    }
    hdr.header_crc32c = stored_crc;

    if (!sioq_kv_profile_validate(&hdr.kv_profile)) {
        munmap(base, (size_t)fsize);
        return SIOQ_ERR_BAD_CRC;
    }

    if (expected_key) {
        bool match =
            memcmp(hdr.target_weights_sha256, expected_key->target_weights_sha256, 32u) == 0 &&
            hdr.kv_profile_crc32c == expected_key->kv_profile_crc32c &&
            memcmp(hdr.engine_kv_abi_hash, expected_key->engine_kv_abi_hash, 32u) == 0 &&
            memcmp(hdr.tokenizer_template_hash, expected_key->tokenizer_template_hash, 32u) == 0;
        if (check_prefix_hash) {
            match = match && (memcmp(hdr.prefix_xxh3_128, expected_key->prefix_xxh3_128, 16u) == 0);
        }
        if (!match) {
            munmap(base, (size_t)fsize);
            return SIOQ_ERR_KEY_MISMATCH;
        }
    }

    if (hdr.payload_offset < SIOQ_KV_HEADER_BYTES ||
        (hdr.payload_offset & 4095ULL) != 0ULL ||
        hdr.payload_offset > fsize ||
        hdr.payload_bytes > fsize - hdr.payload_offset ||
        hdr.stripe_bytes < 4096u ||
        (hdr.stripe_bytes & 4095u) != 0u) {
        munmap(base, (size_t)fsize);
        return SIOQ_ERR_INVALID_ARG;
    }
    const uint32_t need_stripes = (hdr.payload_bytes == 0ULL)
                                      ? 0u
                                      : (uint32_t)((hdr.payload_bytes + (uint64_t)hdr.stripe_bytes - 1ULL) /
                                                   (uint64_t)hdr.stripe_bytes);
    const uint64_t crc_table_bytes = (uint64_t)hdr.stripe_count * 4ULL;
    if (hdr.stripe_count != need_stripes ||
        hdr.stripe_crc_offset < hdr.payload_offset + hdr.payload_bytes ||
        hdr.stripe_crc_offset > fsize ||
        crc_table_bytes > fsize - hdr.stripe_crc_offset) {
        munmap(base, (size_t)fsize);
        return SIOQ_ERR_INVALID_ARG;
    }

    if (hdr.token_ids_count > 0u) {
        const uint64_t tok_bytes = (uint64_t)hdr.token_ids_count * 4ULL;
        if ((hdr.token_ids_offset & 3ULL) != 0ULL ||
            hdr.token_ids_offset < hdr.stripe_crc_offset + crc_table_bytes ||
            hdr.token_ids_offset > fsize ||
            tok_bytes > fsize - hdr.token_ids_offset) {
            munmap(base, (size_t)fsize);
            return SIOQ_ERR_INVALID_ARG;
        }
        const uint32_t got_tcrc = sioq_crc32c((const uint8_t *)base + hdr.token_ids_offset,
                                              (size_t)tok_bytes, 0u);
        if (got_tcrc != hdr.token_ids_crc32c) {
            munmap(base, (size_t)fsize);
            return SIOQ_ERR_BAD_CRC;
        }
    }

    sioq_kv_reader_t *r = (sioq_kv_reader_t *)calloc(1u, sizeof(sioq_kv_reader_t));
    if (!r) {
        munmap(base, (size_t)fsize);
        return SIOQ_ERR_OOM;
    }
    r->base = base;
    r->file_size = fsize;
    r->hdr = hdr;
    *out_reader = r;
    return SIOQ_OK;
}

sioq_status_t sioq_kv_cache_open_checked(const char *file_path,
                                         const sioq_kv_key_t *expected_key,
                                         sioq_kv_reader_t **out_reader) {
    return kv_cache_open_internal(file_path, expected_key, true, out_reader);
}

sioq_status_t sioq_kv_cache_open_for_lcp(const char *file_path,
                                         const sioq_kv_key_t *expected_model_key,
                                         sioq_kv_reader_t **out_reader) {
    return kv_cache_open_internal(file_path, expected_model_key, false, out_reader);
}

const sioq_kv_file_header_t *sioq_kv_reader_header(const sioq_kv_reader_t *r) {
    return r ? &r->hdr : NULL;
}

const void *sioq_kv_reader_payload(const sioq_kv_reader_t *r, uint64_t *out_bytes) {
    if (!r) {
        if (out_bytes) *out_bytes = 0ULL;
        return NULL;
    }
    if (out_bytes) *out_bytes = r->hdr.payload_bytes;
    return (r->hdr.payload_bytes > 0ULL)
               ? (const void *)((const uint8_t *)r->base + r->hdr.payload_offset)
               : NULL;
}

const uint32_t *sioq_kv_reader_token_ids(const sioq_kv_reader_t *r, uint32_t *out_count) {
    if (!r || r->hdr.token_ids_count == 0u || r->hdr.token_ids_offset == 0ULL) {
        if (out_count) *out_count = 0u;
        return NULL;
    }
    if (out_count) *out_count = r->hdr.token_ids_count;
    return (const uint32_t *)((const uint8_t *)r->base + r->hdr.token_ids_offset);
}

uint32_t sioq_kv_compute_lcp(const uint32_t *prompt_ids, uint32_t prompt_len,
                             const uint32_t *cached_ids, uint32_t cached_len) {
    if (!prompt_ids || !cached_ids || prompt_len <= 1u || cached_len == 0u) {
        return 0u;
    }
    /* Cap LCP at prompt_len - 1 so at least 1 token is always prefilled for final logits. */
    const uint32_t cap = ((prompt_len - 1u) < cached_len) ? (prompt_len - 1u) : cached_len;
    uint32_t lcp = 0u;
    while (lcp < cap && prompt_ids[lcp] == cached_ids[lcp]) {
        ++lcp;
    }
    return lcp;
}

static bool has_sioq_kv_suffix(const char *name);

sioq_status_t sioq_kv_find_best_lcp(const char *dir_path,
                                    const sioq_kv_key_t *expected_model_key,
                                    const uint32_t *prompt_ids,
                                    uint32_t prompt_len,
                                    uint32_t min_lcp,
                                    sioq_kv_lcp_match_t *out_match) {
    if (!dir_path || dir_path[0] == '\0' || !prompt_ids || prompt_len <= 1u || !out_match) {
        return SIOQ_ERR_INVALID_ARG;
    }
    memset(out_match, 0, sizeof(*out_match));

    DIR *dp = opendir(dir_path);
    if (!dp) return SIOQ_ERR_IO;

    bool found = false;
    struct dirent *de;
    while ((de = readdir(dp)) != NULL) {
        if (!has_sioq_kv_suffix(de->d_name)) continue;
        char full[1024];
        int n = snprintf(full, sizeof(full), "%s/%s", dir_path, de->d_name);
        if (n < 0 || (size_t)n >= sizeof(full)) continue;

        sioq_kv_reader_t *r = NULL;
        if (sioq_kv_cache_open_for_lcp(full, expected_model_key, &r) != SIOQ_OK || !r) {
            continue;
        }
        uint32_t tcnt = 0u;
        const uint32_t *tids = sioq_kv_reader_token_ids(r, &tcnt);
        if (tids && tcnt > 0u) {
            const uint32_t seq_cap = (r->hdr.seq_len > 0u && r->hdr.seq_len < tcnt) ? r->hdr.seq_len : tcnt;
            const uint32_t lcp = sioq_kv_compute_lcp(prompt_ids, prompt_len, tids, seq_cap);
            if (lcp >= min_lcp && lcp > 0u) {
                const bool exact = (lcp == r->hdr.seq_len);
                const bool better =
                    !found ||
                    (lcp > out_match->lcp_len) ||
                    (lcp == out_match->lcp_len && exact && !out_match->exact_hit) ||
                    (lcp == out_match->lcp_len && exact == out_match->exact_hit && r->hdr.seq_len < out_match->cached_seq_len);
                if (better) {
                    found = true;
                    memcpy(out_match->file_path, full, (size_t)n + 1u);
                    out_match->lcp_len = lcp;
                    out_match->cached_seq_len = r->hdr.seq_len;
                    out_match->exact_hit = exact;
                    if (!exact && r->hdr.swa_window > 0u) {
                        out_match->swa_replay_len = (lcp < r->hdr.swa_window) ? lcp : r->hdr.swa_window;
                    } else {
                        out_match->swa_replay_len = 0u;
                    }
                }
            }
        }
        sioq_kv_cache_close(r);
    }
    closedir(dp);
    return found ? SIOQ_OK : SIOQ_ERR_NOT_FOUND;
}

sioq_status_t sioq_kv_reader_slice_fp4_side_contig(const sioq_kv_reader_t *r,
                                                   uint32_t lcp_len,
                                                   const void **out_codes,
                                                   uint64_t *out_codes_bytes,
                                                   const void **out_scales,
                                                   uint64_t *out_scales_bytes) {
    if (!r || lcp_len == 0u || lcp_len > r->hdr.seq_len ||
        r->hdr.layout_kind != SIOQ_KV_LAYOUT_SIDE_CONTIG_FP4) {
        return SIOQ_ERR_INVALID_ARG;
    }
    sioq_kv_fp4_side_contig_layout_t full_lay;
    sioq_status_t st = sioq_kv_fp4_side_contig_compute(
        r->hdr.seq_len, r->hdr.num_layers, r->hdr.num_kv_heads, r->hdr.head_dim, &full_lay);
    if (st != SIOQ_OK || r->hdr.payload_bytes < full_lay.total_bytes) {
        return SIOQ_ERR_INVALID_ARG;
    }
    const uint8_t *p = (const uint8_t *)r->base + r->hdr.payload_offset;
    if (out_codes)        *out_codes        = p + full_lay.codes_offset;
    if (out_codes_bytes)  *out_codes_bytes  = (uint64_t)lcp_len * full_lay.token_codes_stride;
    if (out_scales)       *out_scales       = p + full_lay.scales_offset;
    if (out_scales_bytes) *out_scales_bytes = (uint64_t)lcp_len * full_lay.token_scale_stride;
    return SIOQ_OK;
}

sioq_status_t sioq_kv_cache_verify_stripe(const sioq_kv_reader_t *r, uint32_t stripe_idx) {
    if (!r || stripe_idx >= r->hdr.stripe_count) {
        return SIOQ_ERR_INVALID_ARG;
    }
    const uint8_t *base = (const uint8_t *)r->base;
    const uint64_t off = (uint64_t)stripe_idx * (uint64_t)r->hdr.stripe_bytes;
    const uint64_t rem = r->hdr.payload_bytes - off;
    const size_t len = (rem > (uint64_t)r->hdr.stripe_bytes) ? (size_t)r->hdr.stripe_bytes : (size_t)rem;
    uint32_t stored = 0u;
    memcpy(&stored, base + r->hdr.stripe_crc_offset + (size_t)stripe_idx * 4u, sizeof(uint32_t));
    const uint32_t calc = sioq_crc32c(base + r->hdr.payload_offset + off, len, 0u);
    return (calc == stored) ? SIOQ_OK : SIOQ_ERR_BAD_CRC;
}

sioq_status_t sioq_kv_cache_verify_all_stripes(const sioq_kv_reader_t *r) {
    if (!r) return SIOQ_ERR_INVALID_ARG;
    for (uint32_t i = 0u; i < r->hdr.stripe_count; ++i) {
        sioq_status_t st = sioq_kv_cache_verify_stripe(r, i);
        if (st != SIOQ_OK) return st;
    }
    return SIOQ_OK;
}

void sioq_kv_cache_close(sioq_kv_reader_t *r) {
    if (!r) return;
    if (r->base && r->base != MAP_FAILED && r->file_size > 0ULL) {
        munmap(r->base, (size_t)r->file_size);
    }
    free(r);
}

/* =========================================================================
 * Scan-Resistant ARC (T1/T2 + B1/B2) Quota Manager
 * ========================================================================= */

typedef enum {
    ARC_LIST_T1 = 0,
    ARC_LIST_T2 = 1,
    ARC_LIST_B1 = 2,
    ARC_LIST_B2 = 3
} arc_list_id_t;

typedef struct arc_node {
    uint64_t         key_id;
    uint64_t         bytes;
    arc_list_id_t    list_id;
    struct arc_node *prev;
    struct arc_node *next;
} arc_node_t;

typedef struct {
    arc_node_t *head; /* MRU */
    arc_node_t *tail; /* LRU */
    uint64_t    bytes;
    size_t      count;
} arc_dll_t;

struct sioq_kv_arc {
    uint64_t  max_bytes;
    uint64_t  p_target;  /* Adaptive target bytes for T1 */
    arc_dll_t lists[4];  /* T1, T2, B1, B2 */
};

static void dll_unlink(arc_dll_t *l, arc_node_t *n) {
    if (n->prev) n->prev->next = n->next;
    else l->head = n->next;
    if (n->next) n->next->prev = n->prev;
    else l->tail = n->prev;
    n->prev = n->next = NULL;
    l->bytes -= n->bytes;
    l->count--;
}

static void dll_push_mru(arc_dll_t *l, arc_node_t *n, arc_list_id_t lid) {
    n->list_id = lid;
    n->prev = NULL;
    n->next = l->head;
    if (l->head) l->head->prev = n;
    else l->tail = n;
    l->head = n;
    l->bytes += n->bytes;
    l->count++;
}

static arc_node_t *dll_pop_lru(arc_dll_t *l) {
    arc_node_t *n = l->tail;
    if (!n) return NULL;
    dll_unlink(l, n);
    return n;
}

static arc_node_t *arc_find(const sioq_kv_arc_t *arc, uint64_t key_id) {
    for (int li = 0; li < 4; ++li) {
        for (arc_node_t *cur = arc->lists[li].head; cur; cur = cur->next) {
            if (cur->key_id == key_id) return cur;
        }
    }
    return NULL;
}

static void arc_replace_one(sioq_kv_arc_t *arc, bool in_b2,
                            uint64_t *out_evicted, size_t max_evicted, size_t *out_n) {
    arc_dll_t *t1 = &arc->lists[ARC_LIST_T1];
    arc_dll_t *t2 = &arc->lists[ARC_LIST_T2];
    const bool evict_t1 = (t1->count > 0u) &&
                          (t1->bytes > arc->p_target ||
                           (in_b2 && t1->bytes == arc->p_target) ||
                           t2->count == 0u);
    arc_node_t *victim = evict_t1 ? dll_pop_lru(t1) : dll_pop_lru(t2);
    if (!victim) return;
    if (out_evicted && out_n && *out_n < max_evicted) {
        out_evicted[*out_n] = victim->key_id;
    }
    if (out_n) (*out_n)++;
    dll_push_mru(&arc->lists[evict_t1 ? ARC_LIST_B1 : ARC_LIST_B2], victim,
                 evict_t1 ? ARC_LIST_B1 : ARC_LIST_B2);
}

static void arc_trim_ghosts(sioq_kv_arc_t *arc) {
    while (arc->lists[ARC_LIST_T1].bytes + arc->lists[ARC_LIST_B1].bytes > arc->max_bytes &&
           arc->lists[ARC_LIST_B1].count > 0u) {
        free(dll_pop_lru(&arc->lists[ARC_LIST_B1]));
    }
    while (arc->lists[ARC_LIST_T1].bytes + arc->lists[ARC_LIST_T2].bytes +
           arc->lists[ARC_LIST_B1].bytes + arc->lists[ARC_LIST_B2].bytes > 2ULL * arc->max_bytes &&
           arc->lists[ARC_LIST_B2].count > 0u) {
        free(dll_pop_lru(&arc->lists[ARC_LIST_B2]));
    }
}

sioq_kv_arc_t *sioq_kv_arc_create(uint64_t max_bytes) {
    if (max_bytes == 0ULL) return NULL;
    sioq_kv_arc_t *arc = (sioq_kv_arc_t *)calloc(1u, sizeof(sioq_kv_arc_t));
    if (!arc) return NULL;
    arc->max_bytes = max_bytes;
    arc->p_target = 0ULL; /* Canonical ARC starts at p=0 so one-time scans never evict T2 */
    return arc;
}

void sioq_kv_arc_destroy(sioq_kv_arc_t *arc) {
    if (!arc) return;
    for (int li = 0; li < 4; ++li) {
        arc_node_t *cur = arc->lists[li].head;
        while (cur) {
            arc_node_t *nxt = cur->next;
            free(cur);
            cur = nxt;
        }
    }
    free(arc);
}

bool sioq_kv_arc_touch(sioq_kv_arc_t *arc,
                       uint64_t key_id,
                       uint64_t entry_bytes,
                       uint64_t *out_evicted,
                       size_t max_evicted,
                       size_t *out_num_evicted) {
    if (out_num_evicted) *out_num_evicted = 0u;
    if (!arc || entry_bytes == 0ULL || entry_bytes > arc->max_bytes) return false;

    arc_node_t *n = arc_find(arc, key_id);
    if (n && (n->list_id == ARC_LIST_T1 || n->list_id == ARC_LIST_T2)) {
        /* Resident hit: promote/refresh to MRU of T2 */
        dll_unlink(&arc->lists[n->list_id], n);
        n->bytes = entry_bytes;
        dll_push_mru(&arc->lists[ARC_LIST_T2], n, ARC_LIST_T2);
        while (sioq_kv_arc_resident_bytes(arc) > arc->max_bytes &&
               (arc->lists[ARC_LIST_T1].count + arc->lists[ARC_LIST_T2].count) > 1u) {
            arc_replace_one(arc, false, out_evicted, max_evicted, out_num_evicted);
        }
        return true;
    }

    if (n && n->list_id == ARC_LIST_B1) {
        /* Ghost hit in B1 -> favor recency (increase p_target) */
        const uint64_t b1_b = arc->lists[ARC_LIST_B1].bytes;
        const uint64_t b2_b = arc->lists[ARC_LIST_B2].bytes;
        const uint64_t delta = (b1_b >= b2_b || b1_b == 0ULL) ? entry_bytes : ((b2_b / b1_b) * entry_bytes);
        arc->p_target = (arc->p_target + delta > arc->max_bytes) ? arc->max_bytes : (arc->p_target + delta);
        dll_unlink(&arc->lists[ARC_LIST_B1], n);
        n->bytes = entry_bytes;
        while (sioq_kv_arc_resident_bytes(arc) + entry_bytes > arc->max_bytes &&
               (arc->lists[ARC_LIST_T1].count + arc->lists[ARC_LIST_T2].count) > 0u) {
            arc_replace_one(arc, false, out_evicted, max_evicted, out_num_evicted);
        }
        dll_push_mru(&arc->lists[ARC_LIST_T2], n, ARC_LIST_T2);
        arc_trim_ghosts(arc);
        return false;
    }

    if (n && n->list_id == ARC_LIST_B2) {
        /* Ghost hit in B2 -> favor frequency (decrease p_target) */
        const uint64_t b1_b = arc->lists[ARC_LIST_B1].bytes;
        const uint64_t b2_b = arc->lists[ARC_LIST_B2].bytes;
        const uint64_t delta = (b2_b >= b1_b || b2_b == 0ULL) ? entry_bytes : ((b1_b / b2_b) * entry_bytes);
        arc->p_target = (delta >= arc->p_target) ? 0ULL : (arc->p_target - delta);
        dll_unlink(&arc->lists[ARC_LIST_B2], n);
        n->bytes = entry_bytes;
        while (sioq_kv_arc_resident_bytes(arc) + entry_bytes > arc->max_bytes &&
               (arc->lists[ARC_LIST_T1].count + arc->lists[ARC_LIST_T2].count) > 0u) {
            arc_replace_one(arc, true, out_evicted, max_evicted, out_num_evicted);
        }
        dll_push_mru(&arc->lists[ARC_LIST_T2], n, ARC_LIST_T2);
        arc_trim_ghosts(arc);
        return false;
    }

    /* Fresh miss -> insert into T1 */
    arc_node_t *fresh = (arc_node_t *)calloc(1u, sizeof(arc_node_t));
    if (!fresh) return false;
    fresh->key_id = key_id;
    fresh->bytes = entry_bytes;

    while (sioq_kv_arc_resident_bytes(arc) + entry_bytes > arc->max_bytes &&
           (arc->lists[ARC_LIST_T1].count + arc->lists[ARC_LIST_T2].count) > 0u) {
        arc_replace_one(arc, false, out_evicted, max_evicted, out_num_evicted);
    }
    dll_push_mru(&arc->lists[ARC_LIST_T1], fresh, ARC_LIST_T1);
    arc_trim_ghosts(arc);
    return false;
}

uint64_t sioq_kv_arc_resident_bytes(const sioq_kv_arc_t *arc) {
    return arc ? (arc->lists[ARC_LIST_T1].bytes + arc->lists[ARC_LIST_T2].bytes) : 0ULL;
}

uint64_t sioq_kv_arc_t1_bytes(const sioq_kv_arc_t *arc) {
    return arc ? arc->lists[ARC_LIST_T1].bytes : 0ULL;
}

uint64_t sioq_kv_arc_t2_bytes(const sioq_kv_arc_t *arc) {
    return arc ? arc->lists[ARC_LIST_T2].bytes : 0ULL;
}

bool sioq_kv_arc_contains(const sioq_kv_arc_t *arc, uint64_t key_id) {
    if (!arc) return false;
    arc_node_t *n = arc_find(arc, key_id);
    return n != NULL && (n->list_id == ARC_LIST_T1 || n->list_id == ARC_LIST_T2);
}

/* =========================================================================
 * Directory Hard Disk Quota Enforcement (Oldest-mtime LRU Eviction)
 * ========================================================================= */

typedef struct {
    char     path[1024];
    uint64_t size;
    int64_t  mtime_ns;
} kv_disk_entry_t;

static int cmp_disk_entry_oldest(const void *a, const void *b) {
    const kv_disk_entry_t *ea = (const kv_disk_entry_t *)a;
    const kv_disk_entry_t *eb = (const kv_disk_entry_t *)b;
    if (ea->mtime_ns < eb->mtime_ns) return -1;
    if (ea->mtime_ns > eb->mtime_ns) return 1;
    return strcmp(ea->path, eb->path);
}

static bool has_sioq_kv_suffix(const char *name) {
    const size_t len = strlen(name);
    const char *suf = ".sioq-kv";
    const size_t slen = 8u;
    return len > slen && strcmp(name + len - slen, suf) == 0;
}

sioq_status_t sioq_kv_enforce_disk_quota(const char *dir_path,
                                         uint64_t max_bytes,
                                         uint32_t *out_removed_files,
                                         uint64_t *out_remaining_bytes) {
    if (out_removed_files) *out_removed_files = 0u;
    if (out_remaining_bytes) *out_remaining_bytes = 0ULL;
    if (!dir_path || dir_path[0] == '\0') return SIOQ_ERR_INVALID_ARG;

    DIR *dp = opendir(dir_path);
    if (!dp) return SIOQ_ERR_IO;

    size_t cap = 32u, count = 0u;
    kv_disk_entry_t *entries = (kv_disk_entry_t *)malloc(cap * sizeof(kv_disk_entry_t));
    if (!entries) {
        closedir(dp);
        return SIOQ_ERR_OOM;
    }

    uint64_t total_bytes = 0ULL;
    struct dirent *de;
    while ((de = readdir(dp)) != NULL) {
        if (!has_sioq_kv_suffix(de->d_name)) continue;
        char full[1024];
        int n = snprintf(full, sizeof(full), "%s/%s", dir_path, de->d_name);
        if (n < 0 || (size_t)n >= sizeof(full)) continue;
        struct stat sb;
        if (stat(full, &sb) != 0 || !S_ISREG(sb.st_mode)) continue;
        if (count == cap) {
            cap *= 2u;
            kv_disk_entry_t *grown = (kv_disk_entry_t *)realloc(entries, cap * sizeof(kv_disk_entry_t));
            if (!grown) {
                free(entries);
                closedir(dp);
                return SIOQ_ERR_OOM;
            }
            entries = grown;
        }
        memcpy(entries[count].path, full, (size_t)n + 1u);
        entries[count].size = (uint64_t)sb.st_size;
#if defined(__APPLE__)
        entries[count].mtime_ns = (int64_t)sb.st_mtimespec.tv_sec * 1000000000LL + (int64_t)sb.st_mtimespec.tv_nsec;
#else
        entries[count].mtime_ns = (int64_t)sb.st_mtim.tv_sec * 1000000000LL + (int64_t)sb.st_mtim.tv_nsec;
#endif
        total_bytes += entries[count].size;
        count++;
    }
    closedir(dp);

    qsort(entries, count, sizeof(kv_disk_entry_t), cmp_disk_entry_oldest);

    uint32_t removed = 0u;
    for (size_t i = 0u; i < count && total_bytes > max_bytes; ++i) {
        if (unlink(entries[i].path) == 0) {
            total_bytes -= entries[i].size;
            removed++;
        }
    }
    free(entries);

    if (out_removed_files) *out_removed_files = removed;
    if (out_remaining_bytes) *out_remaining_bytes = total_bytes;
    return SIOQ_OK;
}
