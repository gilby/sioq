#include "sioq_packers.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

sioq_status_t sioq_tans_build_model(const uint8_t *sample, size_t sample_len,
                                    sioq_tans_model_t *out_model) {
    if (sample == NULL || sample_len == 0u || out_model == NULL) {
        return SIOQ_ERR_INVALID_ARG;
    }

    memset(out_model, 0, sizeof(*out_model));

    uint64_t cnt[256];
    memset(cnt, 0, sizeof(cnt));
    for (size_t i = 0u; i < sample_len; i++) {
        cnt[sample[i]]++;
    }

    /* Normalize counts to sum to exactly SIOQ_TANS_TABLE_SIZE (4096),
     * ensuring every observed symbol (cnt[s] > 0) gets freq[s] >= 1. */
    uint32_t sum = 0u;
    const double scale = (double)SIOQ_TANS_TABLE_SIZE / (double)sample_len;
    for (uint32_t s = 0u; s < 256u; s++) {
        if (cnt[s] == 0u) {
            out_model->freq[s] = 0u;
            continue;
        }
        uint32_t f = (uint32_t)((double)cnt[s] * scale);
        if (f == 0u) {
            f = 1u;
        }
        if (f > SIOQ_TANS_TABLE_SIZE) {
            f = SIOQ_TANS_TABLE_SIZE;
        }
        out_model->freq[s] = (uint16_t)f;
        sum += f;
    }

    /* Greedy KL-optimal adjustment so sum(freq) == SIOQ_TANS_TABLE_SIZE */
    while (sum < SIOQ_TANS_TABLE_SIZE) {
        uint32_t best_s = 0u;
        double best_gain = -1.0;
        for (uint32_t s = 0u; s < 256u; s++) {
            if (cnt[s] == 0u) {
                continue;
            }
            double f = (double)out_model->freq[s];
            double gain = (double)cnt[s] * log((f + 1.0) / f);
            if (gain > best_gain) {
                best_gain = gain;
                best_s = s;
            }
        }
        out_model->freq[best_s]++;
        sum++;
    }

    while (sum > SIOQ_TANS_TABLE_SIZE) {
        uint32_t best_s = 0u;
        double best_loss = 1e300;
        bool found = false;
        for (uint32_t s = 0u; s < 256u; s++) {
            if (out_model->freq[s] <= 1u) {
                continue;
            }
            double f = (double)out_model->freq[s];
            double loss = (double)cnt[s] * log(f / (f - 1.0));
            if (!found || loss < best_loss) {
                best_loss = loss;
                best_s = s;
                found = true;
            }
        }
        out_model->freq[best_s]--;
        sum--;
    }

    out_model->cum_freq[0] = 0u;
    for (uint32_t s = 0u; s < 256u; s++) {
        out_model->cum_freq[s + 1u] = (uint16_t)(out_model->cum_freq[s] + out_model->freq[s]);
    }

    /* Spread symbols across the 4096-state table using coprime step 2563 */
    const uint32_t step = (SIOQ_TANS_TABLE_SIZE >> 1) + (SIOQ_TANS_TABLE_SIZE >> 3) + 3u;
    const uint32_t mask = SIOQ_TANS_TABLE_SIZE - 1u;
    uint32_t pos = 0u;
    for (uint32_t s = 0u; s < 256u; s++) {
        uint32_t f = out_model->freq[s];
        for (uint32_t j = 0u; j < f; j++) {
            out_model->dec_sym[pos] = (uint8_t)s;
            pos = (pos + step) & mask;
        }
    }

    /* Build exact inverse encode/decode transition tables */
    uint16_t sym_occ[256];
    memset(sym_occ, 0, sizeof(sym_occ));

    for (uint32_t idx = 0u; idx < SIOQ_TANS_TABLE_SIZE; idx++) {
        uint8_t s = out_model->dec_sym[idx];
        uint32_t f = out_model->freq[s];
        uint32_t occ = sym_occ[s]++;

        out_model->enc_slot[out_model->cum_freq[s] + occ] = (uint16_t)idx;

        uint32_t x_pre = f + occ;
        uint32_t msb = 31u - (uint32_t)__builtin_clz(x_pre);
        uint32_t nb = SIOQ_TANS_TABLE_LOG - msb;
        out_model->dec_nbits[idx] = (uint8_t)nb;
        out_model->dec_new_x[idx] = (uint16_t)((x_pre << nb) - SIOQ_TANS_TABLE_SIZE);
    }

    return SIOQ_OK;
}

sioq_status_t sioq_tans_encode_rows(const uint8_t *rows_in,
                                    uint32_t num_rows, uint32_t row_len,
                                    const sioq_tans_model_t *model,
                                    sioq_tans_table_t *out_table) {
    if (out_table == NULL || model == NULL || row_len == 0u || row_len > 65534u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (model->cum_freq[256] != SIOQ_TANS_TABLE_SIZE) {
        return SIOQ_ERR_INVALID_ARG;
    }

    memset(out_table, 0, sizeof(*out_table));
    out_table->model = *model;
    out_table->num_rows = num_rows;
    out_table->row_len = row_len;

    if (num_rows == 0u) {
        return SIOQ_OK;
    }
    if (rows_in == NULL) {
        memset(out_table, 0, sizeof(*out_table));
        return SIOQ_ERR_INVALID_ARG;
    }

    uint32_t num_sbs = (uint32_t)(((uint64_t)num_rows + (uint64_t)SIOQ_TANS_SB_ROWS - 1ULL) /
                                  (uint64_t)SIOQ_TANS_SB_ROWS);
    uint64_t max_stream_bytes = (uint64_t)num_rows * (uint64_t)row_len;
    if (max_stream_bytes > (uint64_t)UINT32_MAX) {
        memset(out_table, 0, sizeof(*out_table));
        return SIOQ_ERR_OVERFLOW;
    }

    uint32_t *sb_byte_offsets = (uint32_t *)malloc((size_t)num_sbs * sizeof(uint32_t));
    uint16_t *row_byte_lens = (uint16_t *)malloc((size_t)num_rows * sizeof(uint16_t));
    uint8_t *stream = (uint8_t *)malloc((size_t)max_stream_bytes + 8u);
    uint16_t *em_bits = (uint16_t *)malloc((size_t)row_len * sizeof(uint16_t));
    uint8_t *em_nb = (uint8_t *)malloc((size_t)row_len);
    uint8_t *tmp_row = (uint8_t *)malloc((size_t)row_len * 2u + 16u);

    if (sb_byte_offsets == NULL || row_byte_lens == NULL || stream == NULL ||
        em_bits == NULL || em_nb == NULL || tmp_row == NULL) {
        free(sb_byte_offsets);
        free(row_byte_lens);
        free(stream);
        free(em_bits);
        free(em_nb);
        free(tmp_row);
        memset(out_table, 0, sizeof(*out_table));
        return SIOQ_ERR_OOM;
    }

    /* Precompute O(1) branchless encode thresholds per symbol */
    uint8_t sym_k[256];
    uint32_t sym_thresh[256];
    for (uint32_t s = 0u; s < 256u; s++) {
        uint32_t f = model->freq[s];
        if (f > 0u) {
            uint32_t msb = 31u - (uint32_t)__builtin_clz(f);
            uint32_t k = SIOQ_TANS_TABLE_LOG - msb;
            sym_k[s] = (uint8_t)k;
            sym_thresh[s] = f << k;
        } else {
            sym_k[s] = 0u;
            sym_thresh[s] = 0u;
        }
    }

    const uint16_t raw_flag = (uint16_t)(row_len + 1u);
    size_t stream_pos = 0u;

    for (uint32_t r = 0u; r < num_rows; r++) {
        if ((r & (SIOQ_TANS_SB_ROWS - 1u)) == 0u) {
            sb_byte_offsets[r >> 4] = (uint32_t)stream_pos;
        }

        const uint8_t *row = rows_in + (size_t)r * (size_t)row_len;

        /* 2-way interleaved tANS requires >= 4 bytes to beat 3-byte dual-state header */
        bool encodable = (row_len >= 4u);
        if (encodable) {
            for (uint32_t i = 0u; i < row_len; i++) {
                if (model->freq[row[i]] == 0u) {
                    encodable = false;
                    break;
                }
            }
        }

        size_t comp_bytes = row_len; /* >= row_len triggers raw fallback */
        if (encodable) {
            /* 2-way interleaved reverse ANS pass:
             * Stream A encodes even positions (0, 2, 4, ...).
             * Stream B encodes odd  positions (1, 3, 5, ...).
             * The final two positions (row_len - 2, row_len - 1) seed the two states
             * without emitting bits. */
            uint32_t last_even = ((row_len - 1u) & ~1u);
            uint32_t last_odd  = (((row_len - 2u) | 1u));
            uint32_t xA = SIOQ_TANS_TABLE_SIZE +
                          (uint32_t)model->enc_slot[model->cum_freq[row[last_even]]];
            uint32_t xB = SIOQ_TANS_TABLE_SIZE +
                          (uint32_t)model->enc_slot[model->cum_freq[row[last_odd]]];

            for (uint32_t i = last_even; i >= 2u; i -= 2u) {
                uint32_t idx = i - 2u;
                uint8_t s = row[idx];
                uint32_t f = model->freq[s];
                uint32_t nb = (uint32_t)sym_k[s] - (uint32_t)(xA < sym_thresh[s]);
                em_bits[idx] = (uint16_t)(xA & ((1u << nb) - 1u));
                em_nb[idx] = (uint8_t)nb;
                xA >>= nb;
                xA = SIOQ_TANS_TABLE_SIZE +
                     (uint32_t)model->enc_slot[model->cum_freq[s] + (xA - f)];
            }

            for (uint32_t i = last_odd; i >= 3u; i -= 2u) {
                uint32_t idx = i - 2u;
                uint8_t s = row[idx];
                uint32_t f = model->freq[s];
                uint32_t nb = (uint32_t)sym_k[s] - (uint32_t)(xB < sym_thresh[s]);
                em_bits[idx] = (uint16_t)(xB & ((1u << nb) - 1u));
                em_nb[idx] = (uint8_t)nb;
                xB >>= nb;
                xB = SIOQ_TANS_TABLE_SIZE +
                     (uint32_t)model->enc_slot[model->cum_freq[s] + (xB - f)];
            }

            /* Serialize 24-bit (3-byte) dual initial state [stateA:12 | stateB:12],
             * followed by emitted bits in forward decode order i = 0 .. row_len - 3. */
            uint32_t stA = xA - SIOQ_TANS_TABLE_SIZE;
            uint32_t stB = xB - SIOQ_TANS_TABLE_SIZE;
            uint32_t hdr = stA | (stB << SIOQ_TANS_TABLE_LOG);
            tmp_row[0] = (uint8_t)(hdr & 0xFFu);
            tmp_row[1] = (uint8_t)((hdr >> 8) & 0xFFu);
            tmp_row[2] = (uint8_t)((hdr >> 16) & 0xFFu);

            uint64_t bitbuf = 0u;
            uint32_t bitcnt = 0u;
            size_t out_pos = 3u;

            const uint32_t n_steps = row_len - 2u;
            for (uint32_t i = 0u; i < n_steps; i++) {
                bitbuf |= (uint64_t)em_bits[i] << bitcnt;
                bitcnt += (uint32_t)em_nb[i];
                while (bitcnt >= 8u) {
                    tmp_row[out_pos++] = (uint8_t)(bitbuf & 0xFFu);
                    bitbuf >>= 8;
                    bitcnt -= 8u;
                }
            }
            if (bitcnt > 0u) {
                tmp_row[out_pos++] = (uint8_t)(bitbuf & 0xFFu);
            }

            comp_bytes = out_pos;
        }

        if (!encodable || comp_bytes >= (size_t)row_len) {
            memcpy(stream + stream_pos, row, (size_t)row_len);
            stream_pos += (size_t)row_len;
            row_byte_lens[r] = raw_flag;
        } else {
            memcpy(stream + stream_pos, tmp_row, comp_bytes);
            stream_pos += comp_bytes;
            row_byte_lens[r] = (uint16_t)comp_bytes;
        }
    }

    free(em_bits);
    free(em_nb);
    free(tmp_row);

    /* Shrink stream to exact size + 8 zero padding bytes for safe 64-bit loads */
    uint8_t *shrunk = (uint8_t *)realloc(stream, stream_pos + 8u);
    if (shrunk != NULL) {
        stream = shrunk;
    }
    memset(stream + stream_pos, 0, 8u);

    out_table->sb_byte_offsets = sb_byte_offsets;
    out_table->row_byte_lens = row_byte_lens;
    out_table->stream = stream;
    out_table->stream_bytes = stream_pos;
    return SIOQ_OK;
}

static inline uint64_t tans_load_u64_clamped(const uint8_t *p, const uint8_t *end) {
    if (p >= end) {
        return 0ULL;
    }
    size_t avail = (size_t)(end - p);
    uint64_t v = 0ULL;
    if (avail >= 8u) {
        memcpy(&v, p, 8u);
    } else {
        memcpy(&v, p, avail);
    }
    return v;
}

sioq_status_t sioq_tans_decode_row(const sioq_tans_table_t *t,
                                   uint32_t row_idx,
                                   uint8_t *out_row) {
    if (t == NULL || out_row == NULL || row_idx >= t->num_rows || t->row_len == 0u ||
        t->stream == NULL || t->row_byte_lens == NULL || t->sb_byte_offsets == NULL) {
        return SIOQ_ERR_INVALID_ARG;
    }

    const uint32_t row_len = t->row_len;
    const uint16_t raw_flag = (uint16_t)(row_len + 1u);
    const uint16_t * restrict lens = t->row_byte_lens;

    /* O(1) offset lookup: superblock base + at most 15 preceding row lengths */
    size_t offset = (size_t)t->sb_byte_offsets[row_idx >> 4];
    if (offset > t->stream_bytes) {
        return SIOQ_ERR_INVALID_ARG;
    }
    for (uint32_t r = row_idx & ~(SIOQ_TANS_SB_ROWS - 1u); r < row_idx; r++) {
        uint16_t l = lens[r];
        size_t step_len = (l == raw_flag) ? (size_t)row_len : (size_t)l;
        if (step_len > t->stream_bytes - offset) {
            return SIOQ_ERR_INVALID_ARG;
        }
        offset += step_len;
    }

    const uint16_t cur_len = lens[row_idx];
    const uint8_t * restrict p = t->stream + offset;
    if (cur_len == raw_flag) {
        if ((size_t)row_len > t->stream_bytes - offset) {
            return SIOQ_ERR_INVALID_ARG;
        }
        memcpy(out_row, p, (size_t)row_len);
        return SIOQ_OK;
    }

    /* Compressed rows require row_len >= 2 (prevents n_steps underflow),
     * 3-byte dual-state header, and byte_len <= row_len within stream bounds. */
    if (row_len < 2u || cur_len < 3u || cur_len > row_len ||
        (size_t)cur_len > t->stream_bytes - offset) {
        return SIOQ_ERR_INVALID_ARG;
    }
    const uint8_t * const row_end = p + (size_t)cur_len;

    const uint8_t * restrict dec_sym = t->model.dec_sym;
    const uint8_t * restrict dec_nbits = t->model.dec_nbits;
    const uint16_t * restrict dec_new_x = t->model.dec_new_x;

    /* Unpack 24-bit dual initial state (A = even lanes, B = odd lanes) */
    uint32_t hdr = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16);
    uint32_t stateA = hdr & (SIOQ_TANS_TABLE_SIZE - 1u);
    uint32_t stateB = (hdr >> SIOQ_TANS_TABLE_LOG) & (SIOQ_TANS_TABLE_SIZE - 1u);
    p += 3;

    uint32_t bitpos = 0u;
    const uint32_t n_steps = row_len - 2u;
    uint32_t i = 0u;
    uint64_t bits;

    /* 2-way interleaved x2 (4 symbols per 64-bit refill):
     * 4 symbols consume <= 48 bits; 64 - bitpos >= 57 valid bits always available. */
    for (; i + 4u <= n_steps; i += 4u) {
        bits = tans_load_u64_clamped(p, row_end) >> bitpos;

        out_row[i + 0u] = dec_sym[stateA];
        out_row[i + 1u] = dec_sym[stateB];
        uint32_t nbA0 = dec_nbits[stateA];
        uint32_t nbB0 = dec_nbits[stateB];
        uint32_t baseA0 = dec_new_x[stateA];
        uint32_t baseB0 = dec_new_x[stateB];

        stateA = baseA0 + (uint32_t)(bits & ((1u << nbA0) - 1u));
        bits >>= nbA0;
        stateB = baseB0 + (uint32_t)(bits & ((1u << nbB0) - 1u));
        bits >>= nbB0;
        if (stateA >= SIOQ_TANS_TABLE_SIZE || stateB >= SIOQ_TANS_TABLE_SIZE) {
            return SIOQ_ERR_INVALID_ARG;
        }

        out_row[i + 2u] = dec_sym[stateA];
        out_row[i + 3u] = dec_sym[stateB];
        uint32_t nbA1 = dec_nbits[stateA];
        uint32_t nbB1 = dec_nbits[stateB];
        uint32_t baseA1 = dec_new_x[stateA];
        uint32_t baseB1 = dec_new_x[stateB];

        stateA = baseA1 + (uint32_t)(bits & ((1u << nbA1) - 1u));
        bits >>= nbA1;
        stateB = baseB1 + (uint32_t)(bits & ((1u << nbB1) - 1u));
        if (stateA >= SIOQ_TANS_TABLE_SIZE || stateB >= SIOQ_TANS_TABLE_SIZE) {
            return SIOQ_ERR_INVALID_ARG;
        }

        bitpos += nbA0 + nbB0 + nbA1 + nbB1;
        size_t adv = (size_t)(bitpos >> 3);
        bitpos &= 7u;
        if (adv > (size_t)(row_end - p) || (adv == (size_t)(row_end - p) && bitpos > 0u)) {
            return SIOQ_ERR_INVALID_ARG;
        }
        p += adv;
    }

    if (i < n_steps) {
        bits = tans_load_u64_clamped(p, row_end) >> bitpos;
        uint32_t consumed = 0u;
        if (i + 2u <= n_steps) {
            out_row[i + 0u] = dec_sym[stateA];
            out_row[i + 1u] = dec_sym[stateB];
            uint32_t nbA = dec_nbits[stateA];
            uint32_t nbB = dec_nbits[stateB];
            stateA = (uint32_t)dec_new_x[stateA] + (uint32_t)(bits & ((1u << nbA) - 1u));
            bits >>= nbA;
            stateB = (uint32_t)dec_new_x[stateB] + (uint32_t)(bits & ((1u << nbB) - 1u));
            bits >>= nbB;
            if (stateA >= SIOQ_TANS_TABLE_SIZE || stateB >= SIOQ_TANS_TABLE_SIZE) {
                return SIOQ_ERR_INVALID_ARG;
            }
            consumed += nbA + nbB;
            i += 2u;
        }
        if (i < n_steps) {
            /* Odd row_len: one remaining even-lane step for stateA */
            out_row[i] = dec_sym[stateA];
            uint32_t nbA = dec_nbits[stateA];
            stateA = (uint32_t)dec_new_x[stateA] + (uint32_t)(bits & ((1u << nbA) - 1u));
            if (stateA >= SIOQ_TANS_TABLE_SIZE) {
                return SIOQ_ERR_INVALID_ARG;
            }
            consumed += nbA;
        }
        bitpos += consumed;
        size_t adv = (size_t)(bitpos >> 3);
        bitpos &= 7u;
        if (adv > (size_t)(row_end - p) || (adv == (size_t)(row_end - p) && bitpos > 0u)) {
            return SIOQ_ERR_INVALID_ARG;
        }
    }

    if ((row_len & 1u) == 0u) {
        out_row[row_len - 2u] = dec_sym[stateA];
        out_row[row_len - 1u] = dec_sym[stateB];
    } else {
        out_row[row_len - 2u] = dec_sym[stateB];
        out_row[row_len - 1u] = dec_sym[stateA];
    }

    return SIOQ_OK;
}

size_t sioq_tans_total_bytes(const sioq_tans_table_t *t) {
    if (t == NULL) {
        return 0u;
    }
    if (t->num_rows == 0u) {
        return sizeof(t->model.freq);
    }
    uint32_t num_sbs = (uint32_t)(((uint64_t)t->num_rows + (uint64_t)SIOQ_TANS_SB_ROWS - 1ULL) /
                                  (uint64_t)SIOQ_TANS_SB_ROWS);
    return sizeof(t->model.freq) +
           (size_t)num_sbs * sizeof(uint32_t) +
           (size_t)t->num_rows * sizeof(uint16_t) +
           t->stream_bytes;
}

void sioq_tans_free(sioq_tans_table_t *t) {
    if (t == NULL) {
        return;
    }
    free(t->sb_byte_offsets);
    free(t->row_byte_lens);
    free(t->stream);
    memset(t, 0, sizeof(*t));
}
