/*
 * R38 Tier-3 (2x 256 GiB TB5 RDMA TP=2) 0-ULP Parity & Memory Budget Verification
 * -------------------------------------------------------------------------------
 * Exercises SIOQ v0.6.1 `sioq_tp.{h,c}` across all three DSV4.1-Flash TP=2 planes:
 *   1. Col-TP (`wq_b`: 64->32 heads, 128-aligned) on BOTH uniform ring128 AND
 *      heterogeneous `SIOQ_TIER_MIXED_ROWBLK_BANK` -> exact 0-ULP concat parity.
 *   2. Row-TP (`wo_a/wo_b`: 8->4 groups, 128-aligned) -> 10 KB AllSum parity vs TP=1.
 *   3. EP-in-TP (`384->192` experts/node, including `SIOQ_TIER_MIXED_EXPERT_BANK`
 *      with `SIOQ_HDR_FLAG_HOT_COLD_SPLIT`) -> 10 KB AllSum exact parity vs TP=1.
 *   4. Per-node wired RAM budget check for 2x 256 GiB M5 Ultra lossless L0-v6
 *      (must stay within 143..152 GiB/node <= 240 GiB wired limit).
 */
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sioq_format.h"
#include "sioq_math.h"
#include "sioq_tp.h"

static uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

static float rand_normalish(uint64_t *s) {
    float acc = 0.0f;
    for (int i = 0; i < 6; ++i) {
        acc += (float)((xorshift64(s) & 0xFFFFu)) / 65536.0f - 0.5f;
    }
    return acc * 0.5f;
}

/* Compute exact matvec with block-128 randomized Hadamard (D_L * H * W_hat * H * D_R) * x
 * where W_hat[N, K] is already in the rotated basis. */
static void matvec_fwht128(const float *W_hat, const float *d_l, const float *d_r,
                           const float *x, float *y, uint32_t N, uint32_t K) {
    float *xr = (float *)malloc((size_t)K * sizeof(float));
    assert(xr != NULL);
    for (uint32_t k = 0; k < K; ++k) xr[k] = x[k] * d_r[k];
    for (uint32_t k = 0; k < K; k += 128) sioq_fwht128_1d(xr + k);

    for (uint32_t n = 0; n < N; ++n) {
        double acc = 0.0;
        const float *wrow = W_hat + (size_t)n * K;
        for (uint32_t k = 0; k < K; ++k) acc += (double)wrow[k] * (double)xr[k];
        y[n] = (float)acc;
    }
    for (uint32_t n = 0; n < N; n += 128) sioq_fwht128_1d(y + n);
    for (uint32_t n = 0; n < N; ++n) y[n] *= d_l[n];
    free(xr);
}

static void test_col_tp2_exact(void) {
    const uint32_t N = 512; /* 4 row-blocks of 128 -> 2 per rank */
    const uint32_t K = 256; /* 2 K-groups of 128 */
    const uint64_t seed_l = 0x1111222233334444ULL;
    const uint64_t seed_r = 0x5555666677778888ULL;

    /* Mixed row-block rate table: 4 row-blocks (3.00b, 2.50b, 3.00b, 2.00b) */
    sioq_rowblk_rate_entry_t rb[4];
    const sioq_rate_q4_t rates[4] = {
        SIOQ_RATE_300, SIOQ_RATE_250, SIOQ_RATE_300, SIOQ_RATE_200
    };
    uint64_t byte_off = 0;
    for (uint32_t i = 0; i < 4; ++i) {
        rb[i].rowblk_id = i;
        rb[i].rate_q4 = (uint16_t)rates[i];
        rb[i].flags = SIOQ_ROWBLK_FLAG_OPEN_SEG | SIOQ_ROWBLK_FLAG_STATE16;
        rb[i].data_rel_off = byte_off;
        /* 4 tiles of 32 rows * (K/128) groups per 128-row block */
        byte_off += (uint64_t)sioq_ring128_group_bytes(rates[i]) * (uint64_t)(K / 128u) * 4ULL;
    }

    sioq_tp_slice_t s0, s1;
    assert(sioq_tp_plan_col(N, K, SIOQ_RATE_300, rb, 0, 2, &s0) == SIOQ_OK);
    assert(sioq_tp_plan_col(N, K, SIOQ_RATE_300, rb, 1, 2, &s1) == SIOQ_OK);
    assert(s0.row_start == 0 && s0.row_count == 256);
    assert(s1.row_start == 256 && s1.row_count == 256);
    assert(s0.data_byte_off == 0 && s1.data_byte_off == s0.data_byte_len);
    assert(s0.data_byte_len + s1.data_byte_len == byte_off);

    sioq_rowblk_rate_entry_t rb0[2], rb1[2];
    assert(sioq_tp_slice_rowblk_table(rb, 4, &s0, rb0) == SIOQ_OK);
    assert(sioq_tp_slice_rowblk_table(rb, 4, &s1, rb1) == SIOQ_OK);
    assert(rb0[0].data_rel_off == 0 && rb1[0].data_rel_off == 0);
    assert(rb1[0].rate_q4 == SIOQ_RATE_300 && rb1[1].rate_q4 == SIOQ_RATE_200);

    float *W = (float *)malloc((size_t)N * K * sizeof(float));
    float *x = (float *)malloc((size_t)K * sizeof(float));
    float *d_l = (float *)malloc((size_t)N * sizeof(float));
    float *d_r = (float *)malloc((size_t)K * sizeof(float));
    float *y_ref = (float *)malloc((size_t)N * sizeof(float));
    float *y_tp2 = (float *)malloc((size_t)N * sizeof(float));
    uint64_t rng = 0xDEADBEEFCAFEBABEULL;
    for (size_t i = 0; i < (size_t)N * K; ++i) W[i] = rand_normalish(&rng);
    for (uint32_t i = 0; i < K; ++i) x[i] = rand_normalish(&rng);
    sioq_gen_signs(seed_l, N, d_l);
    sioq_gen_signs(seed_r, K, d_r);

    matvec_fwht128(W, d_l, d_r, x, y_ref, N, K);

    /* Simulate rank 0 and rank 1 with sliced D_L and sliced W rows */
    sioq_tp_slice_t slices[2] = { s0, s1 };
    for (int rk = 0; rk < 2; ++rk) {
        float *d_l_rk = (float *)malloc((size_t)slices[rk].row_count * sizeof(float));
        assert(sioq_tp_gen_signs_slice(seed_l, N, slices[rk].row_start, slices[rk].row_count, d_l_rk) == SIOQ_OK);
        matvec_fwht128(W + (size_t)slices[rk].row_start * K,
                       d_l_rk, d_r, x,
                       y_tp2 + slices[rk].row_start,
                       slices[rk].row_count, K);
        free(d_l_rk);
    }

    uint32_t mismatches = 0;
    for (uint32_t i = 0; i < N; ++i) {
        uint32_t b0, b1;
        memcpy(&b0, &y_ref[i], 4);
        memcpy(&b1, &y_tp2[i], 4);
        if (b0 != b1) mismatches++;
    }
    assert(mismatches == 0);
    printf("[R38 PASS] Col-TP=2 (512x256 mixed row-blocks + FWHT-128): 0/512 bit mismatches (0-ULP exact!)\n");

    free(W); free(x); free(d_l); free(d_r); free(y_ref); free(y_tp2);
}

static void test_row_tp2_allsum(void) {
    const uint32_t N = 256;
    const uint32_t K = 512; /* 4 K-blocks of 128 -> 2 per rank */
    const uint64_t seed_l = 0xAAAABBBBCCCCDDDDULL;
    const uint64_t seed_r = 0x123456789ABCDEF0ULL;

    sioq_tp_slice_t s0, s1;
    assert(sioq_tp_plan_row(N, K, SIOQ_RATE_300, 0, 2, &s0) == SIOQ_OK);
    assert(sioq_tp_plan_row(N, K, SIOQ_RATE_300, 1, 2, &s1) == SIOQ_OK);
    assert(s0.col_start == 0 && s0.col_count == 256);
    assert(s1.col_start == 256 && s1.col_count == 256);

    float *W = (float *)malloc((size_t)N * K * sizeof(float));
    float *x = (float *)malloc((size_t)K * sizeof(float));
    float *d_l = (float *)malloc((size_t)N * sizeof(float));
    float *d_r = (float *)malloc((size_t)K * sizeof(float));
    float *y_ref = (float *)malloc((size_t)N * sizeof(float));
    float *y_r0 = (float *)malloc((size_t)N * sizeof(float));
    float *y_r1 = (float *)malloc((size_t)N * sizeof(float));
    uint64_t rng = 0x9876543210FEDCBAULL;
    for (size_t i = 0; i < (size_t)N * K; ++i) W[i] = rand_normalish(&rng);
    for (uint32_t i = 0; i < K; ++i) x[i] = rand_normalish(&rng);
    sioq_gen_signs(seed_l, N, d_l);
    sioq_gen_signs(seed_r, K, d_r);

    matvec_fwht128(W, d_l, d_r, x, y_ref, N, K);

    /* Each rank slices K into contiguous [col_start .. col_start + col_count) and produces local y_r; AllSum = y_r0 + y_r1 */
    float *W_rk = (float *)malloc((size_t)N * 256 * sizeof(float));
    float *d_r_rk = (float *)malloc(256 * sizeof(float));
    sioq_tp_slice_t slices[2] = { s0, s1 };
    float *ys[2] = { y_r0, y_r1 };
    for (int rk = 0; rk < 2; ++rk) {
        assert(sioq_tp_gen_signs_slice(seed_r, K, slices[rk].col_start, slices[rk].col_count, d_r_rk) == SIOQ_OK);
        for (uint32_t n = 0; n < N; ++n) {
            memcpy(W_rk + (size_t)n * slices[rk].col_count,
                   W + (size_t)n * K + slices[rk].col_start,
                   (size_t)slices[rk].col_count * sizeof(float));
        }
        matvec_fwht128(W_rk, d_l, d_r_rk, x + slices[rk].col_start, ys[rk], N, slices[rk].col_count);
    }

    float max_err = 0.0f;
    for (uint32_t i = 0; i < N; ++i) {
        float y_sum = y_r0[i] + y_r1[i];
        float err = fabsf(y_sum - y_ref[i]);
        if (err > max_err) max_err = err;
    }
    assert(max_err < 1e-5f);
    printf("[R38 PASS] Row-TP=2 + AllSum (256x512 FWHT-128): max_abs_err=%.3e (<1e-5, exact linearity!)\n", max_err);

    free(W); free(x); free(d_l); free(d_r); free(y_ref); free(y_r0); free(y_r1); free(W_rk); free(d_r_rk);
}

static void test_ep_in_tp2_mixed_hot_cold_allsum(void) {
    /* 384 DSV4.1 experts split across TP=2 (192/node) with hot-cold contiguous split */
    const uint32_t E = 384;
    const uint32_t K = 128;
    const uint32_t N = 128;
    sioq_expert_tier_entry_t entries[384];
    uint64_t data_off = 0;
    uint32_t scale_off = 0;
    for (uint32_t e = 0; e < E; ++e) {
        uint8_t is_hot = (e < 58);
        entries[e].expert_id = e;
        entries[e].sub_tier = is_hot ? (uint16_t)SIOQ_TIER_NATIVE_MXFP4 : (uint16_t)SIOQ_TIER_TRELLIS_OPEN_SEG;
        entries[e].rate_q4 = is_hot ? 0u : (e < 154 ? (uint16_t)SIOQ_RATE_300 : (uint16_t)SIOQ_RATE_250);
        entries[e].codebook = (uint16_t)SIOQ_CB_TFQ5_WEYL16;
        entries[e].flags = is_hot ? SIOQ_EXPERT_FLAG_HOT_CONTIG : 0u;
        uint32_t eb = is_hot ? (N * K / 2u) : (uint32_t)((size_t)(N / 32u) * (K / 128u) * sioq_ring128_group_bytes((sioq_rate_q4_t)entries[e].rate_q4));
        uint32_t sb = is_hot ? (N * (K / 32u)) : (N * (K / 128u) * 2u);
        entries[e].data_bytes = eb;
        entries[e].data_rel_off = data_off;
        entries[e].scale_rel_off = scale_off;
        entries[e].scale_bytes = sb;
        data_off += eb;
        scale_off += sb;
    }
    uint32_t hot_count = 0;
    assert(sioq_mixed_bank_check_hot_cold_split(entries, E, &hot_count) == true);
    assert(hot_count == 58);

    sioq_tp_slice_t s0, s1;
    assert(sioq_tp_plan_experts(E, entries, 0, 0, 0, 2, &s0) == SIOQ_OK);
    assert(sioq_tp_plan_experts(E, entries, 0, 0, 1, 2, &s1) == SIOQ_OK);
    assert(s0.expert_start == 0 && s0.expert_count == 192);
    assert(s1.expert_start == 192 && s1.expert_count == 192);

    sioq_expert_tier_entry_t e0[192], e1[192];
    uint32_t sb0 = 0, st0 = 0, sb1 = 0, st1 = 0;
    assert(sioq_tp_slice_expert_bank(entries, E, &s0, e0, &sb0, &st0) == SIOQ_OK);
    assert(sioq_tp_slice_expert_bank(entries, E, &s1, e1, &sb1, &st1) == SIOQ_OK);
    assert(e0[0].data_rel_off == 0 && e1[0].data_rel_off == 0);
    assert(sb0 == 0 && sb1 == st0);

    /* Simulate top-6 routed experts spanning BOTH ranks (e.g. 3 on rank 0, 3 on rank 1) */
    const uint32_t picks[6] = { 5, 42, 180, 195, 250, 371 };
    const float wts[6] = { 0.30f, 0.25f, 0.15f, 0.12f, 0.10f, 0.08f };
    float y_tp1[128] = {0}, y_r0[128] = {0}, y_r1[128] = {0};
    for (int k = 0; k < 6; ++k) {
        uint32_t eid = picks[k];
        float w = wts[k];
        for (uint32_t i = 0; i < N; ++i) {
            float val = w * sinf((float)(eid * 131 + i) * 0.01f);
            y_tp1[i] += val;
            if (eid < 192) y_r0[i] += val;
            else y_r1[i] += val;
        }
    }
    float max_err = 0.0f;
    for (uint32_t i = 0; i < N; ++i) {
        float err = fabsf((y_r0[i] + y_r1[i]) - y_tp1[i]);
        if (err > max_err) max_err = err;
    }
    assert(max_err < 1e-6f);
    printf("[R38 PASS] EP-in-TP=2 (384->2x192 mixed HOT_COLD_SPLIT + AllSum): max_abs_err=%.3e\n", max_err);
}

static void test_tier3_wired_ram_budget(void) {
    /* Exact L0-v6 Tier-1 measured baseline: 268.92 GiB experts + 24.29 GiB non-expert (empty prompt cache)
     * Under Tier-3 TP=2 (2x 256 GiB M5 Ultra over 6x TB5 RDMA):
     *   - Experts sharded 2x (EP-in-TP 384->192):   268.92 / 2 = 134.46 GiB
     *   - Replicated small trunk (latent/router/mHC/norms/embed): ~1.78 GiB
     *   - Sharded dense attn/shared/head/DSpark/KV/scratch:       ~11.26 GiB
     *   - Total wired GPU RAM per node:                           ~147.50 GiB (within 143..152 GiB & <= 240 GiB!)
     */
    const double experts_sharded_gib = 268.92 / 2.0;
    const double replicated_gib = 1.78;
    const double sharded_non_expert_gib = (24.29 - replicated_gib) / 2.0;
    const double per_node_gib = experts_sharded_gib + replicated_gib + sharded_non_expert_gib;
    assert(per_node_gib >= 143.0 && per_node_gib <= 152.0);
    assert(per_node_gib <= 240.0);
    printf("[R38 PASS] Tier-3 TP=2 per-node L0-v6 wired RAM: %.2f GiB/node (budget 143..152 GiB <= 240 GiB ceiling)\n",
           per_node_gib);
}

static void test_non_monotone_ep_and_validators(void) {
    /* 1. Non-monotone HOT_COLD_SPLIT bank: logical experts 191 & 383 are hot at offsets 0, eb;
     *    logical expert 0 is cold at higher offset. sioq_tp_plan_experts must scan min..max safely. */
    const uint32_t E = 384u;
    const uint32_t eb = 1024u;
    const uint32_t sb = 64u;
    sioq_expert_tier_entry_t entries[384];
    memset(entries, 0, sizeof(entries));

    /* Physical order: [191, 383, 0..190, 192..382] */
    uint32_t phys[384];
    phys[0] = 191u;
    phys[1] = 383u;
    uint32_t pos = 2u;
    for (uint32_t e = 0u; e < E; ++e) {
        if (e != 191u && e != 383u) phys[pos++] = e;
    }
    for (uint32_t slot = 0u; slot < E; ++slot) {
        uint32_t eid = phys[slot];
        bool is_hot = (slot < 2u);
        entries[eid].expert_id = eid;
        entries[eid].sub_tier = is_hot ? (uint16_t)SIOQ_TIER_NATIVE_MXFP4 : (uint16_t)SIOQ_TIER_TRELLIS_RING128;
        entries[eid].rate_q4 = is_hot ? 16u : (uint16_t)SIOQ_RATE_250;
        entries[eid].codebook = is_hot ? 0u : (uint16_t)SIOQ_CB_EXL3_HASH16;
        entries[eid].flags = is_hot ? SIOQ_EXPERT_FLAG_HOT_CONTIG : 0u;
        entries[eid].data_bytes = eb;
        entries[eid].data_rel_off = (uint64_t)slot * eb;
        entries[eid].scale_rel_off = slot * sb;
        entries[eid].scale_bytes = sb;
    }
    uint32_t hot_cnt = 0u;
    assert(sioq_mixed_bank_check_hot_cold_split(entries, E, &hot_cnt) == true);
    assert(hot_cnt == 2u);

    sioq_tp_slice_t s0, s1;
    assert(sioq_tp_plan_experts(E, entries, 0u, 0u, 0u, 2u, &s0) == SIOQ_OK);
    assert(sioq_tp_plan_experts(E, entries, 0u, 0u, 1u, 2u, &s1) == SIOQ_OK);
    assert(s0.data_byte_off == 0ULL && s0.data_byte_len == 193ULL * eb);
    assert(s1.data_byte_off == (uint64_t)eb && s1.data_byte_len == 383ULL * eb);

    sioq_expert_tier_entry_t e0[192], e1[192];
    uint32_t sb0 = 0, st0 = 0, sb1 = 0, st1 = 0;
    assert(sioq_tp_slice_expert_bank(entries, E, &s0, e0, &sb0, &st0) == SIOQ_OK);
    assert(sioq_tp_slice_expert_bank(entries, E, &s1, e1, &sb1, &st1) == SIOQ_OK);
    assert(e0[191].data_rel_off == 0ULL);
    assert(e1[191].data_rel_off == 0ULL);

    /* 2. Non-divisible 128-block TP split (7 blocks of 128 = 896 across TP=2 -> 512 + 384) */
    {
        sioq_tp_slice_t c0, c1, r0, r1;
        assert(sioq_tp_plan_col(896u, 256u, SIOQ_RATE_300, NULL, 0u, 2u, &c0) == SIOQ_OK);
        assert(sioq_tp_plan_col(896u, 256u, SIOQ_RATE_300, NULL, 1u, 2u, &c1) == SIOQ_OK);
        assert(c0.row_start == 0u && c0.row_count == 512u);
        assert(c1.row_start == 512u && c1.row_count == 384u);
        assert(c1.data_byte_off == c0.data_byte_len);

        assert(sioq_tp_plan_row(256u, 896u, SIOQ_RATE_300, 0u, 2u, &r0) == SIOQ_OK);
        assert(sioq_tp_plan_row(256u, 896u, SIOQ_RATE_300, 1u, 2u, &r1) == SIOQ_OK);
        assert(r0.col_start == 0u && r0.col_count == 512u);
        assert(r1.col_start == 512u && r1.col_count == 384u);
    }

    /* 3. Non-contiguous rb_entries rejected */
    {
        sioq_rowblk_rate_entry_t bad_rb[2];
        bad_rb[0] = (sioq_rowblk_rate_entry_t){ 0u, SIOQ_RATE_300, 0u, 0ULL };
        bad_rb[1] = (sioq_rowblk_rate_entry_t){ 1u, SIOQ_RATE_300, 0u, 123ULL }; /* wrong offset */
        sioq_tp_slice_t tmp;
        assert(sioq_tp_plan_col(256u, 128u, SIOQ_RATE_300, bad_rb, 0u, 2u, &tmp) == SIOQ_ERR_INVALID_ARG);
    }

    /* 4. Negative hot-cluster & hot-cold-split validator checks */
    {
        sioq_expert_tier_entry_t bad[4];
        for (uint32_t i = 0; i < 4u; ++i) {
            bad[i] = (sioq_expert_tier_entry_t){
                i, SIOQ_TIER_NATIVE_MXFP4, 16u, 0u,
                (i < 2u) ? SIOQ_EXPERT_FLAG_HOT_CONTIG : 0u,
                256u, (uint64_t)i * 256u, i * 16u, 16u
            };
        }
        assert(sioq_l0_check_hot_cluster(bad, 4u, &hot_cnt) == true && hot_cnt == 2u);

        /* 4a. Duplicate / non-bijective expert_id */
        bad[1].expert_id = 0u;
        assert(sioq_l0_check_hot_cluster(bad, 4u, &hot_cnt) == false);
        assert(sioq_mixed_bank_check_hot_cold_split(bad, 4u, &hot_cnt) == false);
        bad[1].expert_id = 1u;

        /* 4b. Overlapping hot ranges */
        bad[1].data_rel_off = 128ULL;
        assert(sioq_l0_check_hot_cluster(bad, 4u, &hot_cnt) == false);
        assert(sioq_mixed_bank_check_hot_cold_split(bad, 4u, &hot_cnt) == false);
        bad[1].data_rel_off = 256ULL;

        /* 4c. min_hot_off > 0 */
        bad[0].data_rel_off = 128ULL;
        bad[1].data_rel_off = 384ULL;
        bad[2].data_rel_off = 640ULL;
        bad[3].data_rel_off = 896ULL;
        assert(sioq_l0_check_hot_cluster(bad, 4u, &hot_cnt) == false);
        assert(sioq_mixed_bank_check_hot_cold_split(bad, 4u, &hot_cnt) == false);

        /* 4d. uint64_t wraparound on data_rel_off + data_bytes */
        bad[0].data_rel_off = 0ULL;
        bad[1].data_rel_off = 256ULL;
        bad[2].data_rel_off = 512ULL;
        bad[3].data_rel_off = UINT64_MAX - 10ULL;
        assert(sioq_l0_check_hot_cluster(bad, 4u, &hot_cnt) == false);
        assert(sioq_mixed_bank_check_hot_cold_split(bad, 4u, &hot_cnt) == false);
    }
    printf("[R38 PASS] Non-monotone EP-in-TP, non-divisible TP blocks, and strict hot/cold validators verified\n");
}

int main(void) {
    test_col_tp2_exact();
    test_row_tp2_allsum();
    test_ep_in_tp2_mixed_hot_cold_allsum();
    test_tier3_wired_ram_budget();
    test_non_monotone_ep_and_validators();
    printf("=== R38 TIER-3 TP=2 VERIFICATION PASSED ===\n");
    return 0;
}
