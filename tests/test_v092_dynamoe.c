#include "sioq_format.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static sioq_hi_companion_header_t make_valid_hi(size_t *out_file_sz, uint8_t sha[32]) {
    memset(sha, 0xAB, 32u);
    sioq_hi_companion_header_t h;
    memset(&h, 0, sizeof(h));
    h.magic = SIOQ_HI_COMPANION_MAGIC;
    h.version_major = SIOQ_HI_HEADER_VERSION;
    h.version_minor = 0u;
    h.header_bytes = (uint32_t)sizeof(h);
    h.layout_abi = (uint32_t)SIOQ_ABI_NV_SM12X;
    h.payload_align_bytes = SIOQ_HI_ALIGN_UNIVERSAL;
    h.cold_tier = (uint32_t)SIOQ_TIER_NVFP4;
    h.hot_tier = (uint32_t)SIOQ_TIER_FP6_E2M3;
    h.companion_kind = (uint16_t)SIOQ_HI_KIND_NEURON_SUBSLAB;
    h.scale_mode = (uint16_t)SIOQ_SCALE_UE8M0_RAW;
    h.rotation = (uint16_t)SIOQ_ROT_NONE;
    h.group_size = 32u;
    h.flags = SIOQ_HI_FLAG_SEALED | SIOQ_HI_FLAG_DOWN_SPLIT_ALIGNED;
    h.num_model_layers = 4u;
    h.num_moe_layers = 2u;
    h.first_moe_layer = 2u;
    h.num_experts = 4u;
    h.hidden_dim = 2048u;
    h.moe_inter_dim = 512u;
    h.sub_n_cols = 128u;
    h.rot_seed_crc32 = 0x12345678u;
    h.payload_offset = SIOQ_HI_ALIGN_UNIVERSAL;
    h.up_bytes = 32768u;
    h.dn_bytes = 32768u;
    h.expert_stride = SIOQ_HI_ALIGN_UNIVERSAL;
    memcpy(h.target_weights_sha256, sha, 32u);
    h.file_bytes = h.payload_offset + (uint64_t)h.num_moe_layers * h.num_experts * h.expert_stride;
    h.header_crc32 = 0u;
    h.header_crc32 = sioq_crc32c(&h, sizeof(h), 0u);
    *out_file_sz = (size_t)h.file_bytes;
    return h;
}

static void test_hi_companion_validation(void) {
    size_t fsz = 0;
    uint8_t sha[32];
    sioq_hi_companion_header_t h = make_valid_hi(&fsz, sha);
    uint8_t *buf = (uint8_t *)calloc(1u, fsz);
    assert(buf != NULL);
    memcpy(buf, &h, sizeof(h));

    sioq_hi_companion_header_t parsed;
    assert(sioq_hi_companion_validate(buf, fsz, sha, &parsed) == SIOQ_OK);
    assert(parsed.sub_n_cols == 128u);
    assert(parsed.first_moe_layer == 2u);

    /* Fail closed on SHA mismatch */
    uint8_t bad_sha[32];
    memset(bad_sha, 0xCD, 32u);
    assert(sioq_hi_companion_validate(buf, fsz, bad_sha, NULL) == SIOQ_ERR_INVALID_ARG);

    /* Fail closed on truncation */
    assert(sioq_hi_companion_validate(buf, fsz - 4096u, sha, NULL) == SIOQ_ERR_INVALID_ARG);

    /* Fail closed on corrupted CRC */
    buf[20] ^= 0xFFu;
    assert(sioq_hi_companion_validate(buf, fsz, sha, NULL) == SIOQ_ERR_BAD_CRC);
    buf[20] ^= 0xFFu;

    /* Fail closed when UNSEALED */
    h.flags &= ~SIOQ_HI_FLAG_SEALED;
    h.header_crc32 = 0u;
    h.header_crc32 = sioq_crc32c(&h, sizeof(h), 0u);
    memcpy(buf, &h, sizeof(h));
    assert(sioq_hi_companion_validate(buf, fsz, sha, NULL) == SIOQ_ERR_INVALID_ARG);

    /* Fail closed on unknown tier ID (26) */
    h = make_valid_hi(&fsz, sha);
    h.hot_tier = 26u;
    h.header_crc32 = 0u;
    h.header_crc32 = sioq_crc32c(&h, sizeof(h), 0u);
    memcpy(buf, &h, sizeof(h));
    assert(sioq_hi_companion_validate(buf, fsz, sha, NULL) == SIOQ_ERR_UNSUPPORTED);

    /* Fail closed on sub-64K alignment (4096 breaks Apple 16K & ARM64 64K) */
    h = make_valid_hi(&fsz, sha);
    h.payload_align_bytes = 4096u;
    h.header_crc32 = 0u;
    h.header_crc32 = sioq_crc32c(&h, sizeof(h), 0u);
    memcpy(buf, &h, sizeof(h));
    assert(sioq_hi_companion_validate(buf, fsz, sha, NULL) == SIOQ_ERR_INVALID_ARG);

    free(buf);
    printf("  [PASS] test_hi_companion_validation (256B header, 64K align, CRC, SEALED, SHA pin, tier guard)\n");
}

static void test_expert_sens_validation(void) {
    const uint32_t L = 4u, E = 8u;
    const size_t n_floats = L + L * E;
    const size_t total = 64u + n_floats * 4u;
    uint8_t *blob = (uint8_t *)calloc(1u, total);
    assert(blob != NULL);

    sioq_expert_sens_header_t sh;
    memset(&sh, 0, sizeof(sh));
    sh.magic = SIOQ_SENS_MAGIC;
    sh.version = SIOQ_SENS_HEADER_VERSION;
    sh.metric_id = SIOQ_SENS_METRIC_EB_HESSIAN;
    sh.num_model_layers = L;
    sh.num_experts = E;
    sh.cold_tier = (uint32_t)SIOQ_TIER_NVFP4;
    sh.hot_tier = (uint32_t)SIOQ_TIER_FP6_E2M3;
    sh.shrinkage_kappa = 32.0f;
    sh.data_offset = 64u;
    sh.header_crc32 = 0u;
    sh.header_crc32 = sioq_crc32c(&sh, sizeof(sh), 0u);
    memcpy(blob, &sh, sizeof(sh));

    float *vals = (float *)(blob + 64u);
    for (size_t i = 0; i < n_floats; ++i) vals[i] = 1.0f + 0.1f * (float)i;

    sioq_expert_sens_header_t out;
    assert(sioq_expert_sens_validate(blob, total, &out));
    assert(out.num_experts == E);

    /* Reject NaN & negative sensitivity */
    vals[3] = -0.5f;
    assert(!sioq_expert_sens_validate(blob, total, NULL));
    vals[3] = NAN;
    assert(!sioq_expert_sens_validate(blob, total, NULL));
    vals[3] = 1.0f;

    /* Reject truncated payload */
    assert(!sioq_expert_sens_validate(blob, total - 4u, NULL));

    /* Verify subtype & known mask wiring */
    assert(SIOQ_AUX_SUBTYPE_EXPERT_SENSITIVITY == 3);
    assert(SIOQ_AUX_SUBTYPE_KV_CHANNEL_MEAN == 4);
    assert(SIOQ_AUX_SUBTYPE_MAX == 4u);
    assert((SIOQ_AUX_KNOWN_MASK_V092 & (1u << SIOQ_AUX_SUBTYPE_EXPERT_SENSITIVITY)) != 0u);
    assert((SIOQ_AUX_KNOWN_MASK_V097 & (1u << SIOQ_AUX_SUBTYPE_KV_CHANNEL_MEAN)) != 0u);
    assert((SIOQ_AUX_KNOWN_MASK_V092 & (1u << SIOQ_AUX_SUBTYPE_KV_CHANNEL_MEAN)) == 0u);
    assert((SIOQ_AUX_KNOWN_MASK_V9 & (1u << SIOQ_AUX_SUBTYPE_EXPERT_SENSITIVITY)) == 0u);

    free(blob);
    printf("  [PASS] test_expert_sens_validation (64B SIQSENS1 header, finiteness, v0.9.2 aux mask)\n");
}

int main(void) {
    printf("=== SIOQ v0.9.2 DynaMoE Wire Spec Tests ===\n");
    test_hi_companion_validation();
    test_expert_sens_validation();
    printf("=== ALL SIOQ v0.9.2 DYNAMOE TESTS PASSED ===\n");
    return 0;
}
