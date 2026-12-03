#include "sioq_packers.h"

#include <stdlib.h>
#include <string.h>

sioq_status_t sioq_ue8m0_pack(const uint8_t *scales,
                              uint32_t num_scales,
                              const uint8_t *forced_dict,
                              sioq_ue8m0_packed_t *out_packed) {
    if (out_packed == NULL) {
        return SIOQ_ERR_INVALID_ARG;
    }
    memset(out_packed, 0, sizeof(*out_packed));

    if (num_scales == 0u) {
        return SIOQ_OK;
    }
    if (scales == NULL) {
        return SIOQ_ERR_INVALID_ARG;
    }

    uint8_t dict[3] = {0u, 1u, 2u};
    if (forced_dict != NULL) {
        dict[0] = forced_dict[0];
        dict[1] = forced_dict[1];
        dict[2] = forced_dict[2];
    } else {
        uint32_t hist[256];
        memset(hist, 0, sizeof(hist));
        for (uint32_t i = 0u; i < num_scales; i++) {
            hist[scales[i]]++;
        }

        uint8_t used[256];
        memset(used, 0, sizeof(used));
        for (uint32_t d = 0u; d < 3u; d++) {
            uint32_t best_val = 0u;
            uint32_t best_cnt = 0u;
            bool found = false;
            for (uint32_t v = 0u; v < 256u; v++) {
                if (used[v]) {
                    continue;
                }
                if (!found || hist[v] > best_cnt) {
                    best_val = v;
                    best_cnt = hist[v];
                    found = true;
                }
            }
            dict[d] = (uint8_t)best_val;
            used[best_val] = 1u;
        }
    }

    uint8_t code_lut[256];
    memset(code_lut, 3, sizeof(code_lut));
    code_lut[dict[2]] = 2u;
    code_lut[dict[1]] = 1u;
    code_lut[dict[0]] = 0u;

    uint32_t num_exceptions = 0u;
    for (uint32_t i = 0u; i < num_scales; i++) {
        if (code_lut[scales[i]] == 3u) {
            num_exceptions++;
        }
    }

    uint32_t num_words = (uint32_t)(((uint64_t)num_scales + 15ULL) / 16ULL);
    uint32_t num_superblocks = (uint32_t)(((uint64_t)num_scales +
                                           (uint64_t)SIOQ_UE8M0_SUPERBLOCK_SCALES - 1ULL) /
                                          (uint64_t)SIOQ_UE8M0_SUPERBLOCK_SCALES);

    uint64_t packed_bytes = 4ULL +
                            (uint64_t)num_words * 4ULL +
                            (uint64_t)num_superblocks * 4ULL +
                            (uint64_t)num_exceptions;

    out_packed->dict[0] = dict[0];
    out_packed->dict[1] = dict[1];
    out_packed->dict[2] = dict[2];
    out_packed->num_scales = num_scales;

    if (packed_bytes >= 4ULL + (uint64_t)num_scales) {
        uint8_t *raw_buf = (uint8_t *)malloc((size_t)num_scales);
        if (raw_buf == NULL) {
            memset(out_packed, 0, sizeof(*out_packed));
            return SIOQ_ERR_OOM;
        }
        memcpy(raw_buf, scales, (size_t)num_scales);
        out_packed->is_raw = 1u;
        out_packed->num_words = 0u;
        out_packed->num_superblocks = 0u;
        out_packed->num_exceptions = num_scales;
        out_packed->words = NULL;
        out_packed->sb_exc_offsets = NULL;
        out_packed->exceptions = raw_buf;
        return SIOQ_OK;
    }

    uint32_t *words = (uint32_t *)calloc((size_t)num_words, sizeof(uint32_t));
    uint32_t *sb_exc_offsets = (uint32_t *)malloc((size_t)num_superblocks * sizeof(uint32_t));
    uint8_t *exceptions = NULL;
    if (num_exceptions > 0u) {
        exceptions = (uint8_t *)malloc((size_t)num_exceptions);
    }

    if (words == NULL || sb_exc_offsets == NULL || (num_exceptions > 0u && exceptions == NULL)) {
        free(words);
        free(sb_exc_offsets);
        free(exceptions);
        memset(out_packed, 0, sizeof(*out_packed));
        return SIOQ_ERR_OOM;
    }

    uint32_t running_exc = 0u;
    for (uint32_t sb = 0u; sb < num_superblocks; sb++) {
        sb_exc_offsets[sb] = running_exc;
        uint32_t sb_start = sb * SIOQ_UE8M0_SUPERBLOCK_SCALES;
        uint32_t sb_end = sb_start + SIOQ_UE8M0_SUPERBLOCK_SCALES;
        if (sb_end > num_scales) {
            sb_end = num_scales;
        }

        for (uint32_t i = sb_start; i < sb_end; i++) {
            uint8_t val = scales[i];
            uint32_t code = (uint32_t)code_lut[val];
            uint32_t w_idx = i >> 4;
            uint32_t b = i & 15u;
            words[w_idx] |= (code << (2u * b));
            if (code == 3u) {
                exceptions[running_exc++] = val;
            }
        }
    }

    out_packed->is_raw = 0u;
    out_packed->num_words = num_words;
    out_packed->num_superblocks = num_superblocks;
    out_packed->num_exceptions = num_exceptions;
    out_packed->words = words;
    out_packed->sb_exc_offsets = sb_exc_offsets;
    out_packed->exceptions = exceptions;
    return SIOQ_OK;
}

uint8_t sioq_ue8m0_decode_one(const sioq_ue8m0_packed_t *p, uint32_t idx) {
    if (p == NULL || idx >= p->num_scales) {
        return 0u;
    }
    if (p->is_raw) {
        if (p->exceptions == NULL || idx >= p->num_exceptions) {
            return 0u;
        }
        return p->exceptions[idx];
    }

    uint32_t w_idx = idx >> 4;
    uint32_t b = idx & 15u;
    if (p->words == NULL || w_idx >= p->num_words) {
        return 0u;
    }
    uint32_t w = p->words[w_idx];
    uint32_t code = (w >> (2u * b)) & 3u;
    if (code < 3u) {
        return p->dict[code];
    }

    uint32_t sb = idx >> 7;
    if (p->sb_exc_offsets == NULL || sb >= p->num_superblocks) {
        return 0u;
    }
    uint32_t w_in_sb = w_idx & 7u;
    uint32_t sb_word_base = sb << 3;
    uint32_t prior = 0u;
    for (uint32_t k = 0u; k < w_in_sb; k++) {
        uint32_t pw = p->words[sb_word_base + k];
        prior += (uint32_t)__builtin_popcount((pw & (pw >> 1)) & 0x55555555u);
    }

    uint32_t esc_bits = (w & (w >> 1)) & 0x55555555u;
    uint32_t mask = (b == 0u) ? 0u : ((1u << (2u * b)) - 1u);
    uint32_t rank = prior + (uint32_t)__builtin_popcount(esc_bits & mask);
    uint64_t exc_pos = (uint64_t)p->sb_exc_offsets[sb] + (uint64_t)rank;
    if (p->exceptions == NULL || exc_pos >= (uint64_t)p->num_exceptions) {
        return 0u;
    }
    return p->exceptions[exc_pos];
}

sioq_status_t sioq_ue8m0_decode_all(const sioq_ue8m0_packed_t *p, uint8_t *out_scales) {
    if (p == NULL) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (p->num_scales == 0u) {
        return SIOQ_OK;
    }
    if (out_scales == NULL) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (p->is_raw) {
        if (p->exceptions == NULL || p->num_exceptions < p->num_scales) {
            return SIOQ_ERR_INVALID_ARG;
        }
        memcpy(out_scales, p->exceptions, (size_t)p->num_scales);
        return SIOQ_OK;
    }
    const uint32_t need_words = (uint32_t)(((uint64_t)p->num_scales + 15ULL) / 16ULL);
    if (p->words == NULL || p->num_words < need_words) {
        return SIOQ_ERR_INVALID_ARG;
    }

    const uint8_t d0 = p->dict[0];
    const uint8_t d1 = p->dict[1];
    const uint8_t d2 = p->dict[2];
    uint32_t exc_idx = 0u;

    for (uint32_t i = 0u; i < p->num_scales; ) {
        if (p->sb_exc_offsets != NULL && (i & 127u) == 0u) {
            uint32_t sb = i >> 7;
            if (sb < p->num_superblocks && p->sb_exc_offsets[sb] != exc_idx) {
                return SIOQ_ERR_INVALID_ARG;
            }
        }
        uint32_t w = p->words[i >> 4];
        uint32_t rem = p->num_scales - i;
        uint32_t cnt = (rem < 16u) ? rem : 16u;
        for (uint32_t b = 0u; b < cnt; b++, i++) {
            uint32_t code = w & 3u;
            w >>= 2;
            if (code == 0u) {
                out_scales[i] = d0;
            } else if (code == 1u) {
                out_scales[i] = d1;
            } else if (code == 2u) {
                out_scales[i] = d2;
            } else {
                if (p->exceptions == NULL || exc_idx >= p->num_exceptions) {
                    return SIOQ_ERR_INVALID_ARG;
                }
                out_scales[i] = p->exceptions[exc_idx++];
            }
        }
    }
    return SIOQ_OK;
}

size_t sioq_ue8m0_packed_bytes(const sioq_ue8m0_packed_t *p) {
    if (p == NULL || p->num_scales == 0u) {
        return 0u;
    }
    if (p->is_raw) {
        return 4u + (size_t)p->num_scales;
    }
    return 4u +
           (size_t)p->num_words * sizeof(uint32_t) +
           (size_t)p->num_superblocks * sizeof(uint32_t) +
           (size_t)p->num_exceptions;
}

void sioq_ue8m0_free(sioq_ue8m0_packed_t *p) {
    if (p == NULL) {
        return;
    }
    free(p->words);
    free(p->sb_exc_offsets);
    free(p->exceptions);
    memset(p, 0, sizeof(*p));
}
