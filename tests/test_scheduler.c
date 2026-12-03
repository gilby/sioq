#include "sioq_scheduler.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

static double rand_u01(uint64_t *s) {
    return ((double)(xorshift64(s) >> 11)) * (1.0 / 9007199254740992.0);
}

/* Verify structural invariants & exact 1-to-1 (row, expert, weight) preservation */
static void verify_moe_plan(const uint32_t *picks,
                            const float *weights,
                            uint32_t num_rows,
                            uint32_t topk,
                            uint32_t num_experts,
                            const sioq_moe_plan_t *plan) {
    const uint32_t total = num_rows * topk;
    CHECK(plan->total_assignments == total,
          "total_assignments=%u != %u", plan->total_assignments, total);
    CHECK(plan->num_active_experts > 0u && plan->num_active_experts <= num_experts,
          "invalid num_active_experts=%u", plan->num_active_experts);

    double expected_saving = 1.0 - (double)plan->num_active_experts / (double)total;
    CHECK(fabs(plan->weight_read_saving - expected_saving) < 1e-12,
          "weight_read_saving=%.6f != %.6f", plan->weight_read_saving, expected_saving);

    uint8_t *matched = (uint8_t *)calloc(total, 1u);
    uint32_t expected_off = 0u;
    uint32_t sum_tiles = 0u;

    for (uint32_t j = 0; j < plan->num_active_experts; j++) {
        const sioq_moe_job_t *job = &plan->jobs[j];
        if (j > 0u) {
            CHECK(job->expert_id > plan->jobs[j - 1u].expert_id,
                  "jobs not strictly ascending: jobs[%u].expert_id=%u <= %u",
                  j, job->expert_id, plan->jobs[j - 1u].expert_id);
        }
        CHECK(job->expert_id < num_experts, "expert_id=%u >= %u", job->expert_id, num_experts);
        CHECK(job->token_offset == expected_off,
              "jobs[%u].token_offset=%u != %u", j, job->token_offset, expected_off);
        CHECK(job->token_count > 0u, "jobs[%u].token_count == 0", j);

        uint32_t exp_tiles = (job->token_count + SIOQ_MOE_TILE_M - 1u) / SIOQ_MOE_TILE_M;
        CHECK(job->m_tiles == exp_tiles,
              "jobs[%u].m_tiles=%u != %u", j, job->m_tiles, exp_tiles);
        sum_tiles += job->m_tiles;

        for (uint32_t t = 0; t < job->token_count; t++) {
            uint32_t pos = job->token_offset + t;
            uint32_t r = plan->grouped_rows[pos];
            float w = plan->grouped_weights[pos];
            CHECK(r < num_rows, "grouped_rows[%u]=%u >= %u", pos, r, num_rows);

            /* Match against an unclaimed slot in row r with same expert_id and exact weight */
            int found = 0;
            for (uint32_t k = 0; k < topk; k++) {
                uint32_t slot = r * topk + k;
                if (!matched[slot] && picks[slot] == job->expert_id && weights[slot] == w) {
                    matched[slot] = 1u;
                    found = 1;
                    break;
                }
            }
            CHECK(found == 1,
                  "grouped entry (row=%u, expert=%u, weight=%g) not found in input",
                  r, job->expert_id, w);
        }

        expected_off += job->token_count;
    }

    CHECK(expected_off == total, "sum of token_count=%u != %u", expected_off, total);
    CHECK(sum_tiles == plan->total_m16_tiles,
          "total_m16_tiles=%u != sum=%u", plan->total_m16_tiles, sum_tiles);

    for (uint32_t i = 0; i < total; i++) {
        CHECK(matched[i] == 1u, "input slot %u missing from grouped output", i);
    }
    free(matched);
}

static void test_moe_group_uniform(void) {
    const uint32_t R = 16u;
    const uint32_t topk = 8u;
    const uint32_t E = 288u;

    uint32_t picks[16 * 8];
    float weights[16 * 8];
    sioq_moe_job_t jobs[288];
    uint32_t grouped_rows[16 * 8];
    float grouped_weights[16 * 8];

    uint64_t rng = 0x2026112700000001ULL;
    double sum_saving = 0.0;
    const int trials = 64;

    for (int tr = 0; tr < trials; tr++) {
        for (uint32_t r = 0; r < R; r++) {
            uint8_t used[288] = {0};
            float wsum = 0.0f;
            for (uint32_t k = 0; k < topk; k++) {
                uint32_t eid;
                do {
                    eid = (uint32_t)(xorshift64(&rng) % E);
                } while (used[eid]);
                used[eid] = 1u;
                picks[r * topk + k] = eid;
                float gw = 0.05f + (float)rand_u01(&rng);
                weights[r * topk + k] = gw;
                wsum += gw;
            }
            for (uint32_t k = 0; k < topk; k++) {
                weights[r * topk + k] /= wsum;
            }
        }

        sioq_moe_plan_t plan;
        sioq_moe_group_decode(picks, weights, R, topk, E,
                              jobs, grouped_rows, grouped_weights, &plan);
        verify_moe_plan(picks, weights, R, topk, E, &plan);
        sum_saving += plan.weight_read_saving;
    }

    double avg_saving = sum_saving / (double)trials;
    CHECK(avg_saving >= 0.16,
          "Uniform MoE (R=16, topk=8, E=288) avg weight_read_saving=%.4f < 0.16",
          avg_saving);
    printf("[PASS] MoE group uniform (R=%u, topk=%u, E=%u, %d trials): avg weight_read_saving = %.2f%% (>= 16%%)\n",
           R, topk, E, trials, avg_saving * 100.0);
}

static void test_moe_group_zipfian(void) {
    const uint32_t R = 64u;
    const uint32_t topk = 8u;
    const uint32_t E = 288u;

    /* Build Zipf(s=1.15) CDF over 288 experts */
    double cdf[288];
    double norm = 0.0;
    for (uint32_t e = 0; e < E; e++) {
        norm += 1.0 / pow((double)(e + 1u), 1.15);
        cdf[e] = norm;
    }
    for (uint32_t e = 0; e < E; e++) {
        cdf[e] /= norm;
    }

    uint32_t picks[64 * 8];
    float weights[64 * 8];
    sioq_moe_job_t jobs[288];
    uint32_t grouped_rows[64 * 8];
    float grouped_weights[64 * 8];

    uint64_t rng = 0x5A1DF00DBABE1234ULL;
    for (uint32_t r = 0; r < R; r++) {
        uint8_t used[288] = {0};
        for (uint32_t k = 0; k < topk; k++) {
            uint32_t eid = 0u;
            for (int tries = 0; tries < 100; tries++) {
                double u = rand_u01(&rng);
                uint32_t lo = 0u, hi = E - 1u;
                while (lo < hi) {
                    uint32_t mid = lo + ((hi - lo) >> 1);
                    if (cdf[mid] < u) lo = mid + 1u;
                    else hi = mid;
                }
                if (!used[lo]) {
                    eid = lo;
                    break;
                }
                eid = (lo + (uint32_t)tries) % E;
                while (used[eid]) eid = (eid + 1u) % E;
            }
            used[eid] = 1u;
            picks[r * topk + k] = eid;
            weights[r * topk + k] = 1.0f / (float)(k + 1u);
        }
    }

    sioq_moe_plan_t plan;
    sioq_moe_group_decode(picks, weights, R, topk, E,
                          jobs, grouped_rows, grouped_weights, &plan);
    verify_moe_plan(picks, weights, R, topk, E, &plan);

    uint32_t max_tiles = 0u;
    for (uint32_t j = 0; j < plan.num_active_experts; j++) {
        if (plan.jobs[j].m_tiles > max_tiles) {
            max_tiles = plan.jobs[j].m_tiles;
        }
    }
    CHECK(max_tiles >= 2u, "Expected hot Zipfian expert with m_tiles >= 2, got %u", max_tiles);
    CHECK(plan.weight_read_saving > 0.50,
          "Expected Zipfian weight_read_saving > 50%%, got %.2f%%",
          plan.weight_read_saving * 100.0);

    printf("[PASS] MoE group Zipfian (R=%u, topk=%u, E=%u): active=%u/%u, max_m16_tiles=%u, saving=%.2f%%\n",
           R, topk, E, plan.num_active_experts, plan.total_assignments,
           max_tiles, plan.weight_read_saving * 100.0);
}

static void test_coscheduler_modes_and_ceil(void) {
    sioq_sched_cfg_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.pass_ceil_bytes = 64ULL << 20;     /* 64 MiB generous ceiling */
    cfg.bytes_per_prompt_row = 64ULL << 10;/* 64 KiB/row -> 1024 rows */
    cfg.trunk_ms = 12.61;
    cfg.expert_row_ms = 4.73;
    cfg.draft_pass_ms = 2.10;
    cfg.itl_budget_ms = 120.0;

    /* 1. Interactive default caps across SKUs (Ultra=96, Max=48, Pro=32) */
    cfg.mode = SIOQ_SCHED_INTERACTIVE;

    cfg.sku = SIOQ_SKU_M5_ULTRA;
    sioq_sched_decision_t d_iu = sioq_sched_plan_step(&cfg, 4u, 2048u, 2000.0);
    CHECK(d_iu.prefill_chunk_rows == 96u, "Interactive Ultra P=%u != 96", d_iu.prefill_chunk_rows);
    CHECK(d_iu.piggyback_decode_rows == 4u, "Interactive piggyback=%u != 4", d_iu.piggyback_decode_rows);
    CHECK(d_iu.decode_interleave == 2u, "Interactive interleave=%u != 2", d_iu.decode_interleave);

    cfg.sku = SIOQ_SKU_M5_MAX;
    sioq_sched_decision_t d_im = sioq_sched_plan_step(&cfg, 2u, 2048u, 2000.0);
    CHECK(d_im.prefill_chunk_rows == 48u, "Interactive Max P=%u != 48", d_im.prefill_chunk_rows);
    CHECK(d_im.piggyback_decode_rows == 2u, "Interactive Max piggyback=%u != 2", d_im.piggyback_decode_rows);
    CHECK(d_im.decode_interleave == 2u, "Interactive Max interleave=%u != 2", d_im.decode_interleave);

    cfg.sku = SIOQ_SKU_M5_PRO;
    sioq_sched_decision_t d_ip = sioq_sched_plan_step(&cfg, 1u, 2048u, 2000.0);
    CHECK(d_ip.prefill_chunk_rows == 32u, "Interactive Pro P=%u != 32", d_ip.prefill_chunk_rows);
    CHECK(d_ip.piggyback_decode_rows == 1u, "Interactive Pro piggyback=%u != 1", d_ip.piggyback_decode_rows);
    CHECK(d_ip.decode_interleave == 2u, "Interactive Pro interleave=%u != 2", d_ip.decode_interleave);

    /* 2. Interactive ITL throttling on Ultra: rem_ms = 90 - 31.53 = 58.47 ms @ 1400 tok/s = 81.8 -> 80 */
    cfg.sku = SIOQ_SKU_M5_ULTRA;
    cfg.itl_budget_ms = 90.0;
    sioq_sched_decision_t d_itl = sioq_sched_plan_step(&cfg, 4u, 2048u, 1400.0);
    CHECK(d_itl.prefill_chunk_rows == 80u, "ITL-throttled Ultra P=%u != 80", d_itl.prefill_chunk_rows);
    CHECK(d_itl.est_step_ms <= 90.0, "ITL-throttled est_step_ms=%.2f > 90.0", d_itl.est_step_ms);

    /* Ultra Interactive min=64 floor under tighter ITL */
    sioq_sched_decision_t d_itl_floor = sioq_sched_plan_step(&cfg, 4u, 2048u, 600.0);
    CHECK(d_itl_floor.prefill_chunk_rows == 64u,
          "Ultra Interactive ITL min floor P=%u != 64", d_itl_floor.prefill_chunk_rows);

    /* 3. Throughput default caps across SKUs (Ultra=256, Max=128, Pro=64) */
    cfg.mode = SIOQ_SCHED_THROUGHPUT;
    cfg.itl_budget_ms = 300.0;

    cfg.sku = SIOQ_SKU_M5_ULTRA;
    sioq_sched_decision_t d_tu = sioq_sched_plan_step(&cfg, 8u, 4096u, 2000.0);
    CHECK(d_tu.prefill_chunk_rows == 256u, "Throughput Ultra P=%u != 256", d_tu.prefill_chunk_rows);
    CHECK(d_tu.piggyback_decode_rows == 0u, "Throughput piggyback=%u != 0", d_tu.piggyback_decode_rows);
    CHECK(d_tu.decode_interleave == 1u, "Throughput interleave=%u != 1", d_tu.decode_interleave);

    cfg.sku = SIOQ_SKU_M5_MAX;
    sioq_sched_decision_t d_tm = sioq_sched_plan_step(&cfg, 8u, 4096u, 2000.0);
    CHECK(d_tm.prefill_chunk_rows == 128u, "Throughput Max P=%u != 128", d_tm.prefill_chunk_rows);

    cfg.sku = SIOQ_SKU_M5_PRO;
    sioq_sched_decision_t d_tp = sioq_sched_plan_step(&cfg, 8u, 4096u, 2000.0);
    CHECK(d_tp.prefill_chunk_rows == 64u, "Throughput Pro P=%u != 64", d_tp.prefill_chunk_rows);

    /* 4. PF_PASS_CEIL hard byte ceiling clamping (55 rows -> rounded down to multiple of 16 = 48) */
    cfg.sku = SIOQ_SKU_M5_ULTRA;
    cfg.pass_ceil_bytes = 55ULL * (64ULL << 10);
    cfg.bytes_per_prompt_row = 64ULL << 10;
    sioq_sched_decision_t d_ceil_t = sioq_sched_plan_step(&cfg, 4u, 4096u, 2000.0);
    CHECK(d_ceil_t.prefill_chunk_rows == 48u,
          "PF_PASS_CEIL Throughput clamp P=%u != 48", d_ceil_t.prefill_chunk_rows);

    cfg.mode = SIOQ_SCHED_INTERACTIVE;
    sioq_sched_decision_t d_ceil_i = sioq_sched_plan_step(&cfg, 4u, 4096u, 2000.0);
    CHECK(d_ceil_i.prefill_chunk_rows == 48u,
          "PF_PASS_CEIL Interactive hard clamp P=%u != 48", d_ceil_i.prefill_chunk_rows);

    /* 5. Pending prefill tokens < chunk size & 0 pending */
    sioq_sched_decision_t d_tail = sioq_sched_plan_step(&cfg, 4u, 19u, 2000.0);
    CHECK(d_tail.prefill_chunk_rows == 19u, "Tail prefill P=%u != 19", d_tail.prefill_chunk_rows);

    sioq_sched_decision_t d_zero = sioq_sched_plan_step(&cfg, 4u, 0u, 2000.0);
    CHECK(d_zero.prefill_chunk_rows == 0u, "Zero pending P=%u != 0", d_zero.prefill_chunk_rows);

    printf("[PASS] Co-scheduler Interactive (U=96/M=48/P=32, ITL=80, floor=64) vs Throughput (U=256/M=128/P=64) & PF_PASS_CEIL=48\n");
}

static void test_draft_depth_and_t_fleet(void) {
    /* GLM-5.3-Flash measured timing model: T(R) = 12.61 + 4.73 * R ms (+ 2.1 ms drafter) */
    sioq_sched_cfg_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.sku = SIOQ_SKU_M5_ULTRA;
    cfg.mode = SIOQ_SCHED_INTERACTIVE;
    cfg.trunk_ms = 12.61;
    cfg.expert_row_ms = 4.73;
    cfg.draft_pass_ms = 2.10;

    /* Geometric token survival probabilities alpha = 0.75: p[k] = 0.75^(k+1) */
    double probs[6];
    for (int k = 0; k < 6; k++) {
        probs[k] = pow(0.75, (double)(k + 1));
    }

    double tps1 = 0.0, tps4 = 0.0, tps16 = 0.0;
    uint32_t d1  = sioq_choose_draft_depth(&cfg, 1u,  6u, probs, 1.0, &tps1);
    uint32_t d4  = sioq_choose_draft_depth(&cfg, 4u,  6u, probs, 1.0, &tps4);
    uint32_t d16 = sioq_choose_draft_depth(&cfg, 16u, 6u, probs, 1.0, &tps16);

    CHECK(d1 >= 2u, "Expected d(c=1) >= 2, got %u", d1);
    CHECK(d1 > d4, "Expected optimal depth to decrease from c=1 (%u) to c=4 (%u)", d1, d4);
    CHECK(d4 > d16, "Expected optimal depth to decrease from c=4 (%u) to c=16 (%u)", d4, d16);
    CHECK(d16 == 0u, "Expected drafting disabled at c=16 (d=0), got %u", d16);

    /* Verify exact analytical tok/s at c=16 (d=0) */
    double exp_tps16 = 16.0 / ((12.61 + 4.73 * 16.0) / 1000.0);
    CHECK(fabs(tps16 - exp_tps16) < 1e-6,
          "c=16 tok/s=%.4f != expected %.4f", tps16, exp_tps16);
    CHECK(tps16 > tps4 && tps4 > tps1,
          "Aggregate tok/s should grow with concurrency: %.1f -> %.1f -> %.1f",
          tps1, tps4, tps16);

    /* With expert-grouping reuse factor (0.82), throughput improves further */
    double tps16_grouped = 0.0;
    uint32_t d16_g = sioq_choose_draft_depth(&cfg, 16u, 6u, probs, 0.82, &tps16_grouped);
    CHECK(tps16_grouped > tps16,
          "Expert grouping should boost tok/s: %.2f vs %.2f", tps16_grouped, tps16);

    /* T_fleet(c, h) = w_dec / s_dec + w_pre / s_pre */
    double tf = sioq_t_fleet(4096.0, 200.0, 16384.0, 1600.0);
    double exp_tf = 4096.0 / 200.0 + 16384.0 / 1600.0; /* 20.48 + 10.24 = 30.72 */
    CHECK(fabs(tf - exp_tf) < 1e-12, "sioq_t_fleet=%.6f != %.6f", tf, exp_tf);

    printf("[PASS] Draft depth GLM-5.3-Flash T(R)=12.61+4.73*R: c=1->d=%u (%.1f tok/s), c=4->d=%u (%.1f tok/s), c=16->d=%u (%.1f tok/s, grouped=%.1f d=%u)\n",
           d1, tps1, d4, tps4, d16, tps16, tps16_grouped, d16_g);
    printf("[PASS] sioq_t_fleet = %.2f s\n", tf);
}

int main(void) {
    printf("=== SIOQ Scheduler, MoE Grouper & Draft Pricer Unit Tests ===\n");
    test_moe_group_uniform();
    test_moe_group_zipfian();
    test_coscheduler_modes_and_ceil();
    test_draft_depth_and_t_fleet();

    if (g_failures > 0) {
        fprintf(stderr, "FAILED with %d errors\n", g_failures);
        return 1;
    }
    printf("=== ALL SCHEDULER TESTS PASSED ===\n");
    return 0;
}
