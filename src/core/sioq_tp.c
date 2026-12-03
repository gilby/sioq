#include "sioq_tp.h"
#include "sioq_math.h"

#include <stdlib.h>
#include <string.h>

static bool is_valid_world(uint32_t world) {
    return world == 1u || world == 2u || world == 4u || world == 8u;
}

sioq_status_t sioq_tp_plan_col(uint32_t rows,
                               uint32_t cols,
                               sioq_rate_q4_t uniform_rate_q4,
                               const sioq_rowblk_rate_entry_t *rb_entries,
                               uint32_t rank,
                               uint32_t world,
                               sioq_tp_slice_t *out_slice) {
    if (!out_slice || !is_valid_world(world) || rank >= world) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (rows == 0u || (rows & 127u) != 0u || cols == 0u || (cols & 127u) != 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    const uint32_t total_rb = rows >> 7u;
    const uint32_t rb_base  = total_rb / world;
    const uint32_t rb_rem   = total_rb % world;
    const uint32_t rb_count = rb_base + ((rank < rb_rem) ? 1u : 0u);
    const uint32_t rb_start = rank * rb_base + ((rank < rb_rem) ? rank : rb_rem);
    if (rb_count == 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    const uint32_t local_rows = rb_count << 7u;
    const uint32_t row_start  = rb_start << 7u;
    const uint32_t g128       = cols >> 7u;
    const uint64_t sc_off64   = (uint64_t)rb_start * (uint64_t)g128;
    const uint64_t sc_cnt64   = (uint64_t)rb_count * (uint64_t)g128;
    if (sc_off64 > (uint64_t)UINT32_MAX || sc_cnt64 > (uint64_t)UINT32_MAX) {
        return SIOQ_ERR_OVERFLOW;
    }

    memset(out_slice, 0, sizeof(*out_slice));
    out_slice->mode = SIOQ_TP_COL;
    out_slice->rank = rank;
    out_slice->world = world;
    out_slice->row_start = row_start;
    out_slice->row_count = local_rows;
    out_slice->col_start = 0u;
    out_slice->col_count = cols;
    out_slice->expert_start = 0u;
    out_slice->expert_count = 1u;
    out_slice->scale_idx_off = (uint32_t)sc_off64;
    out_slice->scale_count = (uint32_t)sc_cnt64;

    if (rb_entries != NULL) {
        uint64_t expected_off = 0ULL;
        uint64_t slice_off = 0ULL;
        uint64_t total_bytes = 0ULL;
        for (uint32_t b = 0u; b < total_rb; b++) {
            sioq_rowblk_rate_entry_t ent;
            memcpy(&ent, &rb_entries[b], sizeof(ent));
            if (ent.data_rel_off != expected_off) {
                return SIOQ_ERR_INVALID_ARG;
            }
            size_t grp_b = sioq_ring128_group_bytes((sioq_rate_q4_t)ent.rate_q4);
            if (grp_b == 0u) return SIOQ_ERR_INVALID_ARG;
            uint64_t blk_b = 4ULL * (uint64_t)g128 * (uint64_t)grp_b;
            if (blk_b > UINT64_MAX - expected_off) {
                return SIOQ_ERR_OVERFLOW;
            }
            if (b == rb_start) {
                slice_off = ent.data_rel_off;
            }
            if (b >= rb_start && b < rb_start + rb_count) {
                if (blk_b > UINT64_MAX - total_bytes) {
                    return SIOQ_ERR_OVERFLOW;
                }
                total_bytes += blk_b;
            }
            expected_off += blk_b;
        }
        out_slice->data_byte_off = slice_off;
        out_slice->data_byte_len = total_bytes;
    } else {
        size_t grp_b = sioq_ring128_group_bytes(uniform_rate_q4);
        if (grp_b == 0u) return SIOQ_ERR_INVALID_ARG;
        const uint64_t rb_bytes = 4ULL * (uint64_t)g128 * (uint64_t)grp_b;
        out_slice->data_byte_off = (uint64_t)rb_start * rb_bytes;
        out_slice->data_byte_len = (uint64_t)rb_count * rb_bytes;
    }
    return SIOQ_OK;
}

sioq_status_t sioq_tp_plan_row(uint32_t rows,
                               uint32_t cols,
                               sioq_rate_q4_t uniform_rate_q4,
                               uint32_t rank,
                               uint32_t world,
                               sioq_tp_slice_t *out_slice) {
    if (!out_slice || !is_valid_world(world) || rank >= world) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (rows == 0u || (rows & 127u) != 0u || cols == 0u || (cols & 127u) != 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    const uint32_t total_g128 = cols >> 7u;
    const uint32_t g_base     = total_g128 / world;
    const uint32_t g_rem      = total_g128 % world;
    const uint32_t local_g128 = g_base + ((rank < g_rem) ? 1u : 0u);
    const uint32_t g_start    = rank * g_base + ((rank < g_rem) ? rank : g_rem);
    if (local_g128 == 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    size_t grp_b = sioq_ring128_group_bytes(uniform_rate_q4);
    if (grp_b == 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }

    const uint32_t col_start  = g_start << 7u;
    const uint32_t local_cols = local_g128 << 7u;
    const uint32_t n_tiles32  = rows >> 5u;
    const uint32_t n_rb128    = rows >> 7u;
    const uint64_t sc_cnt64   = (uint64_t)n_rb128 * (uint64_t)local_g128;
    if (sc_cnt64 > (uint64_t)UINT32_MAX) {
        return SIOQ_ERR_OVERFLOW;
    }

    memset(out_slice, 0, sizeof(*out_slice));
    out_slice->mode = SIOQ_TP_ROW;
    out_slice->rank = rank;
    out_slice->world = world;
    out_slice->row_start = 0u;
    out_slice->row_count = rows;
    out_slice->col_start = col_start;
    out_slice->col_count = local_cols;
    out_slice->expert_start = 0u;
    out_slice->expert_count = 1u;
    out_slice->data_byte_off = (uint64_t)g_start * (uint64_t)grp_b;
    out_slice->data_byte_len = (uint64_t)n_tiles32 * (uint64_t)local_g128 * (uint64_t)grp_b;
    out_slice->scale_idx_off = g_start;
    out_slice->scale_count = (uint32_t)sc_cnt64;
    return SIOQ_OK;
}

sioq_status_t sioq_tp_plan_experts(uint32_t num_experts,
                                   const sioq_expert_tier_entry_t *expert_entries,
                                   uint64_t uniform_expert_bytes,
                                   uint32_t uniform_expert_scales,
                                   uint32_t rank,
                                   uint32_t world,
                                   sioq_tp_slice_t *out_slice) {
    if (!out_slice || !is_valid_world(world) || rank >= world) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (num_experts == 0u || (num_experts % world) != 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }

    const uint32_t local_e = num_experts / world;
    const uint32_t e_start = rank * local_e;

    memset(out_slice, 0, sizeof(*out_slice));
    out_slice->mode = SIOQ_TP_EP_IN_TP;
    out_slice->rank = rank;
    out_slice->world = world;
    out_slice->expert_start = e_start;
    out_slice->expert_count = local_e;

    if (expert_entries != NULL) {
        /* Scan full [e_start .. e_start + local_e) range to support non-monotone
         * physical layouts (HOT_COLD_SPLIT / L0_HOT_CLUSTERED) safely. */
        uint64_t min_d = UINT64_MAX;
        uint64_t max_d_end = 0ULL;
        uint64_t min_s = UINT64_MAX;
        uint64_t max_s_end = 0ULL;
        for (uint32_t i = 0u; i < local_e; i++) {
            sioq_expert_tier_entry_t ent;
            memcpy(&ent, &expert_entries[e_start + i], sizeof(ent));
            if ((uint64_t)ent.data_bytes > UINT64_MAX - ent.data_rel_off) {
                return SIOQ_ERR_OVERFLOW;
            }
            uint64_t d_end = ent.data_rel_off + (uint64_t)ent.data_bytes;
            if (ent.data_rel_off < min_d) min_d = ent.data_rel_off;
            if (d_end > max_d_end) max_d_end = d_end;

            uint64_t s_off = (uint64_t)ent.scale_rel_off;
            uint64_t s_end = s_off + (uint64_t)ent.scale_bytes;
            if (s_off < min_s) min_s = s_off;
            if (s_end > max_s_end) max_s_end = s_end;
        }
        if (min_s > (uint64_t)UINT32_MAX || (max_s_end - min_s) > (uint64_t)UINT32_MAX) {
            return SIOQ_ERR_OVERFLOW;
        }
        out_slice->data_byte_off = min_d;
        out_slice->data_byte_len = max_d_end - min_d;
        out_slice->scale_idx_off = (uint32_t)min_s;
        out_slice->scale_count   = (uint32_t)(max_s_end - min_s);
    } else {
        if (uniform_expert_bytes > 0ULL &&
            ((uint64_t)e_start > UINT64_MAX / uniform_expert_bytes ||
             (uint64_t)local_e > UINT64_MAX / uniform_expert_bytes)) {
            return SIOQ_ERR_OVERFLOW;
        }
        uint64_t s_off64 = (uint64_t)e_start * (uint64_t)uniform_expert_scales;
        uint64_t s_cnt64 = (uint64_t)local_e * (uint64_t)uniform_expert_scales;
        if (s_off64 > (uint64_t)UINT32_MAX || s_cnt64 > (uint64_t)UINT32_MAX) {
            return SIOQ_ERR_OVERFLOW;
        }
        out_slice->data_byte_off = (uint64_t)e_start * uniform_expert_bytes;
        out_slice->data_byte_len = (uint64_t)local_e * uniform_expert_bytes;
        out_slice->scale_idx_off = (uint32_t)s_off64;
        out_slice->scale_count   = (uint32_t)s_cnt64;
    }
    return SIOQ_OK;
}

sioq_status_t sioq_tp_slice_rowblk_table(const sioq_rowblk_rate_entry_t *src_entries,
                                         uint32_t total_rowblks,
                                         const sioq_tp_slice_t *col_slice,
                                         sioq_rowblk_rate_entry_t *out_entries) {
    if (!src_entries || !col_slice || !out_entries || col_slice->mode != SIOQ_TP_COL) {
        return SIOQ_ERR_INVALID_ARG;
    }
    const uint32_t rb_start = col_slice->row_start >> 7u;
    const uint32_t rb_count = col_slice->row_count >> 7u;
    if (rb_start + rb_count > total_rowblks) {
        return SIOQ_ERR_INVALID_ARG;
    }
    const uint64_t base_off = col_slice->data_byte_off;
    for (uint32_t b = 0u; b < rb_count; b++) {
        sioq_rowblk_rate_entry_t ent;
        memcpy(&ent, &src_entries[rb_start + b], sizeof(ent));
        if (ent.data_rel_off < base_off) {
            return SIOQ_ERR_INVALID_ARG;
        }
        ent.rowblk_id = b;
        ent.data_rel_off -= base_off;
        memcpy(&out_entries[b], &ent, sizeof(ent));
    }
    return SIOQ_OK;
}

sioq_status_t sioq_tp_slice_expert_bank(const sioq_expert_tier_entry_t *src_entries,
                                        uint32_t total_experts,
                                        const sioq_tp_slice_t *ep_slice,
                                        sioq_expert_tier_entry_t *out_entries,
                                        uint32_t *out_scale_base_off,
                                        uint32_t *out_scale_total_bytes) {
    if (!src_entries || !ep_slice || !out_entries || ep_slice->mode != SIOQ_TP_EP_IN_TP) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (ep_slice->expert_start + ep_slice->expert_count > total_experts) {
        return SIOQ_ERR_INVALID_ARG;
    }
    const uint64_t base_data = ep_slice->data_byte_off;
    const uint32_t base_scale = ep_slice->scale_idx_off;
    for (uint32_t i = 0u; i < ep_slice->expert_count; i++) {
        sioq_expert_tier_entry_t ent;
        memcpy(&ent, &src_entries[ep_slice->expert_start + i], sizeof(ent));
        if (ent.data_rel_off < base_data || ent.scale_rel_off < base_scale) {
            return SIOQ_ERR_INVALID_ARG;
        }
        ent.expert_id = i;
        ent.data_rel_off -= base_data;
        ent.scale_rel_off -= base_scale;
        memcpy(&out_entries[i], &ent, sizeof(ent));
    }
    if (out_scale_base_off) *out_scale_base_off = base_scale;
    if (out_scale_total_bytes) *out_scale_total_bytes = ep_slice->scale_count;
    return SIOQ_OK;
}

sioq_status_t sioq_tp_gen_signs_slice(uint64_t seed,
                                      size_t total_len,
                                      size_t start,
                                      size_t len,
                                      float *out_signs) {
    if (!out_signs || start > total_len || len > total_len - start) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (len == 0u) return SIOQ_OK;
    float *full = (float *)malloc(total_len * sizeof(float));
    if (!full) return SIOQ_ERR_OOM;
    sioq_gen_signs(seed, total_len, full);
    memcpy(out_signs, full + start, len * sizeof(float));
    free(full);
    return SIOQ_OK;
}
