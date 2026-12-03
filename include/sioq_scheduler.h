#ifndef SIOQ_SCHEDULER_H
#define SIOQ_SCHEDULER_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * SIOQ Concurrency-First Scheduler, Decode Expert-Grouper & Draft Pricer
 * -------------------------------------------------------------------------
 * 1. Decode Row-by-Expert Grouper (Single M=16 NAX Indirect Dispatch):
 *    Groups concurrent seats' (row, top-k expert) picks by expert_id in
 *    address-sorted order so each active expert's weights are read ONCE
 *    across all seats sharing it (>= +16% format-free at R=16 on GLM-5.3-Flash).
 *
 * 2. Dual-Mode Prefill/Decode Co-Scheduler:
 *    - Strict Interactive ITL (p99 <= 80-100 ms): P = 64-96 Ultra (32-48 Max/Pro)
 *    - Throughput / Batch-Agentic (T_fleet optimal): P = 256 Ultra (128 Max / 64 Pro)
 *    - Enforces byte-based prompt pass cap (PF_PASS_CEIL) to prevent allocator thrash.
 *
 * 3. Cost-Priced Adaptive Draft Depth r_verify(c):
 *    Uses measured T(R) = T_trunk + T_row * R + T_draft and rolling acceptance /
 *    confidence head to choose optimal draft depth (0 .. max_block) per concurrency c,
 *    preventing the c >= 3..4 MoE drafting regression cliff.
 * ========================================================================= */

#define SIOQ_MAX_EXPERTS       512u
#define SIOQ_MAX_TOPK          16u
#define SIOQ_MOE_TILE_M        16u  /* Single M=16 NAX shape everywhere (M=8 cut in Pass 3) */

typedef struct {
    uint32_t expert_id;        /* Sorted ascending for contiguous weight DRAM access */
    uint32_t token_offset;     /* Start index into grouped_rows[] */
    uint32_t token_count;      /* Number of active rows routed to this expert (1..R) */
    uint32_t m_tiles;          /* ceil(token_count / 16) NAX M=16 tiles */
} sioq_moe_job_t;

typedef struct {
    uint32_t num_active_experts;
    uint32_t total_assignments;   /* R * topk */
    uint32_t total_m16_tiles;     /* sum(ceil(token_count / 16)) */
    double   weight_read_saving;  /* 1.0 - (num_active_experts / total_assignments) */
    sioq_moe_job_t *jobs;         /* [num_active_experts], sorted by expert_id */
    uint32_t *grouped_rows;       /* [total_assignments] source row index in X_packed */
    float    *grouped_weights;    /* [total_assignments] router gate weight */
} sioq_moe_plan_t;

/* Group [num_rows x topk] router picks into address-sorted single-M=16 NAX jobs.
 * Caller provides pre-allocated buffers (jobs[num_experts], grouped_rows[R*topk], grouped_weights[R*topk]). */
void sioq_moe_group_decode(const uint32_t *picks,
                           const float *weights,
                           uint32_t num_rows,
                           uint32_t topk,
                           uint32_t num_experts,
                           sioq_moe_job_t *jobs_buf,
                           uint32_t *grouped_rows_buf,
                           float *grouped_weights_buf,
                           sioq_moe_plan_t *out_plan);

/* SKU hardware profile for scheduler & draft pricing */
typedef enum {
    SIOQ_SKU_M5_PRO   = 0,  /* 20c NAX, 307.2 GB/s, 64 GiB */
    SIOQ_SKU_M5_MAX   = 1,  /* 40c NAX, 614.4 GB/s, 48-128 GiB */
    SIOQ_SKU_M5_ULTRA = 2   /* 80c NAX, 1229  GB/s, 256-512 GiB */
} sioq_sku_t;

typedef enum {
    SIOQ_SCHED_INTERACTIVE = 0, /* Strict p99 ITL <= 80-100 ms */
    SIOQ_SCHED_THROUGHPUT  = 1  /* T_fleet-optimal batch-agentic mode */
} sioq_sched_mode_t;

typedef struct {
    sioq_sku_t        sku;
    sioq_sched_mode_t mode;
    uint64_t          pass_ceil_bytes;      /* Working-set byte cap (PF_PASS_CEIL) */
    uint64_t          bytes_per_prompt_row; /* Activation + index working bytes per prompt row */
    double            trunk_ms;             /* Fixed trunk round time (e.g. 12.61 ms GLM Ultra) */
    double            expert_row_ms;        /* Marginal expert row time (e.g. 4.73 ms ungrouped) */
    double            draft_pass_ms;        /* Single batched drafter pass time (e.g. 2.1 ms) */
    double            itl_budget_ms;        /* Target p99 ITL (e.g. 90 ms interactive, 250 ms throughput) */
} sioq_sched_cfg_t;

typedef struct {
    uint32_t prefill_chunk_rows;   /* P rows for next chunk */
    uint32_t piggyback_decode_rows;/* Active decode/verify rows fused into X_packed */
    uint32_t decode_interleave;    /* Decode rounds per prefill chunk (1 or 2) */
    double   est_step_ms;
} sioq_sched_decision_t;

/* Compute next co-scheduler quantum respecting ITL target and byte ceiling */
sioq_sched_decision_t sioq_sched_plan_step(const sioq_sched_cfg_t *cfg,
                                           uint32_t active_decode_rows,
                                           uint32_t pending_prefill_tokens,
                                           double est_prefill_tok_per_s);

/* Compute cost-priced optimal draft depth d in [0 .. max_draft] for c concurrent seats.
 * pos_accept_probs[k] = estimated survival probability that at least k+1 draft tokens are accepted
 * (i.e. E[accepted] = 1 + sum_{k=0}^{d-1} pos_accept_probs[k]).
 * Incorporates expected expert-grouping reuse factor (0 < reuse_factor <= 1.0). */
uint32_t sioq_choose_draft_depth(const sioq_sched_cfg_t *cfg,
                                 uint32_t active_seats,
                                 uint32_t max_draft,
                                 const double *pos_accept_probs,
                                 double expert_reuse_factor,
                                 double *out_best_tok_per_s);

/* Compute cache-conditioned fleet wall-clock time T_fleet(c, h) and speedup S_fleet */
double sioq_t_fleet(double w_dec, double s_dec, double w_pre, double s_pre);

#ifdef __cplusplus
}
#endif

#endif /* SIOQ_SCHEDULER_H */
