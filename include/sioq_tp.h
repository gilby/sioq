#ifndef SIOQ_TP_H
#define SIOQ_TP_H

#include <stdint.h>
#include <stddef.h>
#include "sioq_format.h"

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * SIOQ v6.1 128-Aligned Tensor-Parallel & EP-in-TP Sharding (TP = 1/2/4/8)
 * -------------------------------------------------------------------------
 * Adopted from TensorFold TFQ5 (#5632/#5636) for Tier-3 (2x 256 GiB TB5
 * RDMA TP=2) and 4/8-node clusters:
 *   - Col-TP:   128-aligned slice of output rows N -> [row_start, row_end)
 *               slices row-blocks, tile scales, per-rowblk rate tables, and
 *               left FWHT-128 sign vector D_L[row_start..row_end).
 *   - Row-TP:   128-aligned slice of input cols K -> [col_start, col_end)
 *               slices K-groups per 32-row tile, tile scales, and right
 *               FWHT-128 sign vector D_R[col_start..col_end).
 *   - EP-in-TP: even expert range sharding [e_start, e_end) over stacked
 *               uniform banks OR heterogeneous SIOQ_TIER_MIXED_EXPERT_BANK.
 * ========================================================================= */

typedef enum {
    SIOQ_TP_REPLICATE = 0,
    SIOQ_TP_COL       = 1,
    SIOQ_TP_ROW       = 2,
    SIOQ_TP_EP_IN_TP  = 3
} sioq_tp_mode_t;

typedef struct {
    sioq_tp_mode_t mode;
    uint32_t       rank;
    uint32_t       world;
    uint32_t       row_start;      /* output row start (multiple of 128 for Col-TP) */
    uint32_t       row_count;      /* local output rows */
    uint32_t       col_start;      /* input col start (multiple of 128 for Row-TP) */
    uint32_t       col_count;      /* local input cols */
    uint32_t       expert_start;   /* expert range start (EP-in-TP) */
    uint32_t       expert_count;   /* local experts */
    uint64_t       data_byte_off;  /* contiguous byte offset for Col-TP / EP-in-TP */
    uint64_t       data_byte_len;  /* local data payload bytes */
    uint32_t       scale_idx_off;  /* starting tile-scale index (Col-TP) */
    uint32_t       scale_count;    /* local tile-scale elements */
} sioq_tp_slice_t;

/* Compute 128-aligned Col-TP slice (slices output rows N across world ranks).
 * For SIOQ_TIER_MIXED_ROWBLK_BANK, pass rb_entries[N/128] to compute exact
 * byte offsets across heterogeneous row-block widths; pass NULL for uniform rate. */
sioq_status_t sioq_tp_plan_col(uint32_t rows,
                               uint32_t cols,
                               sioq_rate_q4_t uniform_rate_q4,
                               const sioq_rowblk_rate_entry_t *rb_entries,
                               uint32_t rank,
                               uint32_t world,
                               sioq_tp_slice_t *out_slice);

/* Compute 128-aligned Row-TP slice (slices input cols K across world ranks). */
sioq_status_t sioq_tp_plan_row(uint32_t rows,
                               uint32_t cols,
                               sioq_rate_q4_t uniform_rate_q4,
                               uint32_t rank,
                               uint32_t world,
                               sioq_tp_slice_t *out_slice);

/* Compute even EP-in-TP expert range slice over E experts (supports heterogeneous
 * SIOQ_TIER_MIXED_EXPERT_BANK when expert_entries != NULL). */
sioq_status_t sioq_tp_plan_experts(uint32_t num_experts,
                                   const sioq_expert_tier_entry_t *expert_entries,
                                   uint64_t uniform_expert_bytes,
                                   uint32_t uniform_expert_scales,
                                   uint32_t rank,
                                   uint32_t world,
                                   sioq_tp_slice_t *out_slice);

/* Slice & rebase a per-128-row-block rate table for a Col-TP rank.
 * out_entries must hold (slice->row_count / 128) entries. */
sioq_status_t sioq_tp_slice_rowblk_table(const sioq_rowblk_rate_entry_t *src_entries,
                                         uint32_t total_rowblks,
                                         const sioq_tp_slice_t *col_slice,
                                         sioq_rowblk_rate_entry_t *out_entries);

/* Slice & rebase a SIOQ_TIER_MIXED_EXPERT_BANK descriptor array for an EP-in-TP rank.
 * out_entries must hold slice->expert_count entries. */
sioq_status_t sioq_tp_slice_expert_bank(const sioq_expert_tier_entry_t *src_entries,
                                        uint32_t total_experts,
                                        const sioq_tp_slice_t *ep_slice,
                                        sioq_expert_tier_entry_t *out_entries,
                                        uint32_t *out_scale_base_off,
                                        uint32_t *out_scale_total_bytes);

/* Extract deterministic FWHT-128 sign slice [start .. start + len) matching
 * sioq_gen_signs(seed, total_len)[start .. start + len) bit-for-bit. */
sioq_status_t sioq_tp_gen_signs_slice(uint64_t seed,
                                      size_t total_len,
                                      size_t start,
                                      size_t len,
                                      float *out_signs);

#ifdef __cplusplus
}
#endif

#endif /* SIOQ_TP_H */
