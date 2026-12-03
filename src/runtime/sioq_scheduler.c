#include "sioq_scheduler.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

void sioq_moe_group_decode(const uint32_t *picks,
                           const float *weights,
                           uint32_t num_rows,
                           uint32_t topk,
                           uint32_t num_experts,
                           sioq_moe_job_t *jobs_buf,
                           uint32_t *grouped_rows_buf,
                           float *grouped_weights_buf,
                           sioq_moe_plan_t *out_plan) {
    if (!out_plan) {
        return;
    }
    memset(out_plan, 0, sizeof(*out_plan));
    out_plan->jobs = jobs_buf;
    out_plan->grouped_rows = grouped_rows_buf;
    out_plan->grouped_weights = grouped_weights_buf;

    if (!picks || !weights || !jobs_buf || !grouped_rows_buf || !grouped_weights_buf ||
        num_rows == 0u || topk == 0u || num_experts == 0u) {
        return;
    }

    uint32_t stack_counts[SIOQ_MAX_EXPERTS];
    uint32_t stack_cursor[SIOQ_MAX_EXPERTS];
    uint32_t *counts = stack_counts;
    uint32_t *cursor = stack_cursor;
    bool heap_alloc = false;

    if (num_experts <= SIOQ_MAX_EXPERTS) {
        memset(counts, 0, (size_t)num_experts * sizeof(uint32_t));
    } else {
        counts = (uint32_t *)calloc((size_t)num_experts, sizeof(uint32_t));
        cursor = (uint32_t *)malloc((size_t)num_experts * sizeof(uint32_t));
        if (!counts || !cursor) {
            free(counts);
            free(cursor);
            return;
        }
        heap_alloc = true;
    }

    /* Pass 1: histogram assignments per expert_id */
    const uint64_t total_slots = (uint64_t)num_rows * (uint64_t)topk;
    for (uint64_t i = 0; i < total_slots; i++) {
        uint32_t eid = picks[i];
        if (eid < num_experts) {
            counts[eid]++;
        }
    }

    /* Pass 2: build ascending-expert_id job list and prefix-sum offsets */
    uint32_t num_active = 0u;
    uint32_t running_off = 0u;
    uint32_t total_tiles = 0u;

    for (uint32_t e = 0u; e < num_experts; e++) {
        uint32_t c = counts[e];
        if (c == 0u) {
            cursor[e] = 0u;
            continue;
        }
        cursor[e] = running_off;
        uint32_t tiles = (c + SIOQ_MOE_TILE_M - 1u) / SIOQ_MOE_TILE_M;

        jobs_buf[num_active].expert_id = e;
        jobs_buf[num_active].token_offset = running_off;
        jobs_buf[num_active].token_count = c;
        jobs_buf[num_active].m_tiles = tiles;

        num_active++;
        running_off += c;
        total_tiles += tiles;
    }

    /* Pass 3: scatter (row_idx, gate_weight) into expert-grouped contiguous buffers */
    for (uint32_t r = 0u; r < num_rows; r++) {
        const uint64_t row_base = (uint64_t)r * (uint64_t)topk;
        for (uint32_t k = 0u; k < topk; k++) {
            uint32_t eid = picks[row_base + k];
            if (eid < num_experts) {
                uint32_t pos = cursor[eid]++;
                grouped_rows_buf[pos] = r;
                grouped_weights_buf[pos] = weights[row_base + k];
            }
        }
    }

    out_plan->num_active_experts = num_active;
    out_plan->total_assignments = running_off;
    out_plan->total_m16_tiles = total_tiles;
    out_plan->weight_read_saving = (running_off > 0u)
                                   ? (1.0 - (double)num_active / (double)running_off)
                                   : 0.0;

    if (heap_alloc) {
        free(counts);
        free(cursor);
    }
}

sioq_sched_decision_t sioq_sched_plan_step(const sioq_sched_cfg_t *cfg,
                                           uint32_t active_decode_rows,
                                           uint32_t pending_prefill_tokens,
                                           double est_prefill_tok_per_s) {
    sioq_sched_decision_t dec;
    memset(&dec, 0, sizeof(dec));
    dec.decode_interleave = 1u;

    if (!cfg) {
        return dec;
    }

    uint32_t cap_p = 64u;
    uint32_t min_p = 16u;

    if (cfg->mode == SIOQ_SCHED_INTERACTIVE) {
        switch (cfg->sku) {
            case SIOQ_SKU_M5_ULTRA:
                cap_p = 96u;
                min_p = 64u;
                break;
            case SIOQ_SKU_M5_MAX:
                cap_p = 48u;
                min_p = 32u;
                break;
            case SIOQ_SKU_M5_PRO:
            default:
                cap_p = 32u;
                min_p = 16u;
                break;
        }
        dec.piggyback_decode_rows = active_decode_rows;
        dec.decode_interleave = 2u;
    } else {
        switch (cfg->sku) {
            case SIOQ_SKU_M5_ULTRA:
                cap_p = 256u;
                break;
            case SIOQ_SKU_M5_MAX:
                cap_p = 128u;
                break;
            case SIOQ_SKU_M5_PRO:
            default:
                cap_p = 64u;
                break;
        }
        min_p = 16u;
        dec.piggyback_decode_rows = 0u;
        dec.decode_interleave = 1u;
    }

    double decode_ms = (active_decode_rows > 0u)
                       ? (cfg->trunk_ms + cfg->expert_row_ms * (double)active_decode_rows)
                       : 0.0;

    uint32_t p = 0u;
    if (pending_prefill_tokens > 0u) {
        p = cap_p;

        /* 1. Apply ITL budget constraint (only apply min_p floor when decode_ms < itl_budget_ms) */
        if (cfg->itl_budget_ms > 0.0 && est_prefill_tok_per_s > 0.0) {
            double rem_ms = cfg->itl_budget_ms - decode_ms;
            uint32_t itl_p = 0u;
            if (rem_ms > 0.0) {
                double raw_p = (rem_ms * est_prefill_tok_per_s) / 1000.0;
                if (raw_p > (double)UINT32_MAX) {
                    raw_p = (double)UINT32_MAX;
                }
                itl_p = ((uint32_t)raw_p) & ~15u;
                if (itl_p < min_p) {
                    itl_p = min_p;
                }
            }
            if (itl_p < p) {
                p = itl_p;
            }
        }

        /* 2. Apply hard byte working-set cap PF_PASS_CEIL (rounded down to multiple of 16) */
        if (cfg->pass_ceil_bytes > 0ULL && cfg->bytes_per_prompt_row > 0ULL) {
            uint64_t ceil_rows = cfg->pass_ceil_bytes / cfg->bytes_per_prompt_row;
            ceil_rows &= ~15ULL;
            if (ceil_rows < (uint64_t)p) {
                p = (uint32_t)ceil_rows;
            }
        }

        /* 3. Never schedule more prompt rows than pending */
        if (p > pending_prefill_tokens) {
            p = pending_prefill_tokens;
        }
    }

    double prefill_ms = (p > 0u && est_prefill_tok_per_s > 0.0)
                        ? (((double)p / est_prefill_tok_per_s) * 1000.0)
                        : 0.0;

    dec.prefill_chunk_rows = p;
    /* Amortized per-decode-step latency accounting for decode_interleave */
    dec.est_step_ms = decode_ms + prefill_ms / (double)dec.decode_interleave;
    return dec;
}

uint32_t sioq_choose_draft_depth(const sioq_sched_cfg_t *cfg,
                                 uint32_t active_seats,
                                 uint32_t max_draft,
                                 const double *pos_accept_probs,
                                 double expert_reuse_factor,
                                 double *out_best_tok_per_s) {
    if (out_best_tok_per_s) {
        *out_best_tok_per_s = 0.0;
    }
    if (!cfg || active_seats == 0u) {
        return 0u;
    }

    double reuse = (expert_reuse_factor > 0.0) ? expert_reuse_factor : 1.0;
    if (reuse > 1.0) reuse = 1.0;
    uint32_t best_d = 0u;
    double best_tps = -1.0;
    double expected_tokens = 1.0;

    for (uint32_t d = 0u; d <= max_draft; d++) {
        if (d > 0u) {
            if (!pos_accept_probs) {
                break;
            }
            double p = pos_accept_probs[d - 1u];
            if (p < 0.0) p = 0.0;
            if (p > 1.0) p = 1.0;
            expected_tokens += p;
        }

        uint64_t verify_rows = (uint64_t)active_seats * (uint64_t)(d + 1u);
        double round_ms;
        if (d == 0u) {
            round_ms = cfg->trunk_ms + cfg->expert_row_ms * (double)active_seats;
        } else {
            round_ms = cfg->trunk_ms + cfg->expert_row_ms * (double)verify_rows * reuse + cfg->draft_pass_ms;
        }

        double agg_tps = (round_ms > 0.0)
                         ? (((double)active_seats * expected_tokens) / (round_ms / 1000.0))
                         : 0.0;

        if (agg_tps > best_tps) {
            best_tps = agg_tps;
            best_d = d;
        }
    }

    if (out_best_tok_per_s) {
        *out_best_tok_per_s = (best_tps > 0.0) ? best_tps : 0.0;
    }
    return best_d;
}

double sioq_t_fleet(double w_dec, double s_dec, double w_pre, double s_pre) {
    double t_dec = (w_dec == 0.0) ? 0.0 : ((s_dec > 0.0) ? (w_dec / s_dec) : INFINITY);
    double t_pre = (w_pre == 0.0) ? 0.0 : ((s_pre > 0.0) ? (w_pre / s_pre) : INFINITY);
    return t_dec + t_pre;
}
