#include "sioq_vulkan.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SIOQ_SPIRV_MAGIC 0x07230203u

sioq_status_t sioq_vk_select_profile(
    sioq_layout_abi_t         target_abi,
    bool                      is_integrated_gpu,
    bool                      has_coop_matrix_i8,
    sioq_vk_device_profile_t *out_profile) {
    if (!out_profile) return SIOQ_ERR_INVALID_ARG;
    memset(out_profile, 0, sizeof(*out_profile));

    out_profile->layout_abi = target_abi;
    out_profile->use_coop_matrix = has_coop_matrix_i8;
    out_profile->supports_int8_dot = true;
    out_profile->staging_chunk_bytes = (uint32_t)SIOQ_VK_STAGING_CHUNK_BYTES;

    switch (target_abi) {
        case SIOQ_ABI_INTEL_XE2:
            /* Intel Arc Battlemage (B580/B60/B70) & integrated Xe2:
             * SIMD16 subgroups, XMX DPAS 8x16x32 int8 cooperative matrix.
             * Discrete PCIe GDDR6 MUST stage in 64 MiB chunks to avoid PCIe collapse. */
            out_profile->subgroup_size = 16u;
            out_profile->coop_m = 8u;
            out_profile->coop_n = 16u;
            out_profile->coop_k = 32u;
            out_profile->mem_policy = is_integrated_gpu
                ? SIOQ_VK_MEM_UMA_ZERO_COPY
                : SIOQ_VK_MEM_DISCRETE_STAGING_64M;
            snprintf(out_profile->profile_name, sizeof(out_profile->profile_name),
                     "%s", is_integrated_gpu ? "intel-xe2-uma-simd16" : "intel-xe2-discrete-simd16");
            return SIOQ_OK;

        case SIOQ_ABI_AMD_GFX115X:
        case SIOQ_ABI_AMD_RDNA4:
            /* AMD RDNA 3.5 (gfx1151) & RDNA 4 (gfx120x):
             * Wave32 subgroups, 16x16x16 iu8 WMMA cooperative matrix. */
            out_profile->subgroup_size = 32u;
            out_profile->coop_m = 16u;
            out_profile->coop_n = 16u;
            out_profile->coop_k = 16u;
            out_profile->mem_policy = is_integrated_gpu
                ? SIOQ_VK_MEM_UMA_ZERO_COPY
                : SIOQ_VK_MEM_DISCRETE_STAGING_64M;
            snprintf(out_profile->profile_name, sizeof(out_profile->profile_name),
                     "%s", (target_abi == SIOQ_ABI_AMD_RDNA4)
                         ? (is_integrated_gpu ? "amd-rdna4-uma-w32" : "amd-rdna4-discrete-w32")
                         : (is_integrated_gpu ? "amd-gfx115x-uma-w32" : "amd-gfx115x-discrete-w32"));
            return SIOQ_OK;

        case SIOQ_ABI_NV_SM8X:
        case SIOQ_ABI_NV_SM89:
        case SIOQ_ABI_NV_SM90:
        case SIOQ_ABI_NV_SM100:
        case SIOQ_ABI_NV_SM12X:
            /* NVIDIA Vulkan cooperative matrix: Warp32, 16x8x32 int8. */
            out_profile->subgroup_size = 32u;
            out_profile->coop_m = 16u;
            out_profile->coop_n = 8u;
            out_profile->coop_k = 32u;
            out_profile->mem_policy = is_integrated_gpu
                ? SIOQ_VK_MEM_UMA_ZERO_COPY
                : SIOQ_VK_MEM_DISCRETE_STAGING_64M;
            snprintf(out_profile->profile_name, sizeof(out_profile->profile_name),
                     "%s", is_integrated_gpu ? "nv-uma-w32-cm" : "nv-discrete-w32-cm");
            return SIOQ_OK;

        case SIOQ_ABI_CANONICAL:
        case SIOQ_ABI_DEFAULT:
            out_profile->subgroup_size = 32u;
            out_profile->coop_m = 16u;
            out_profile->coop_n = 16u;
            out_profile->coop_k = 16u;
            out_profile->mem_policy = is_integrated_gpu
                ? SIOQ_VK_MEM_UMA_ZERO_COPY
                : SIOQ_VK_MEM_DISCRETE_STAGING_64M;
            snprintf(out_profile->profile_name, sizeof(out_profile->profile_name),
                     "%s", "vk-generic-portable");
            return SIOQ_OK;

        default:
            return SIOQ_ERR_UNSUPPORTED;
    }
}

sioq_status_t sioq_vk_plan_shard_staging(
    const sioq_vk_device_profile_t *profile,
    uint64_t                        shard_bytes,
    sioq_vk_staging_plan_t         *out_plan) {
    if (!profile || !out_plan || shard_bytes == 0u) return SIOQ_ERR_INVALID_ARG;
    memset(out_plan, 0, sizeof(*out_plan));

    out_plan->total_bytes = shard_bytes;
    if (profile->mem_policy == SIOQ_VK_MEM_UMA_ZERO_COPY) {
        out_plan->chunk_bytes = 0u;
        out_plan->chunk_count = 1u;
        out_plan->last_chunk_bytes = (shard_bytes <= UINT32_MAX) ? (uint32_t)shard_bytes : 0u;
        out_plan->issue_madv_dontneed = false;
        return SIOQ_OK;
    }

    const uint32_t chunk = (profile->staging_chunk_bytes != 0u)
        ? profile->staging_chunk_bytes
        : (uint32_t)SIOQ_VK_STAGING_CHUNK_BYTES;
    const uint64_t count = (shard_bytes + (uint64_t)chunk - 1ULL) / (uint64_t)chunk;
    if (count > UINT32_MAX) return SIOQ_ERR_INVALID_ARG;

    const uint64_t rem = shard_bytes % (uint64_t)chunk;
    out_plan->chunk_bytes = chunk;
    out_plan->chunk_count = (uint32_t)count;
    out_plan->last_chunk_bytes = (rem == 0ULL) ? chunk : (uint32_t)rem;
    out_plan->issue_madv_dontneed = true;
    return SIOQ_OK;
}

sioq_status_t sioq_vk_validate_spirv_bytes(const void *bytes, size_t byte_len) {
    if (!bytes || byte_len < 20u || (byte_len & 3u) != 0u) {
        return SIOQ_ERR_BAD_MAGIC;
    }
    uint32_t magic = 0u;
    memcpy(&magic, bytes, sizeof(magic));
    if (magic != SIOQ_SPIRV_MAGIC) {
        return SIOQ_ERR_BAD_MAGIC;
    }
    return SIOQ_OK;
}

sioq_status_t sioq_vk_load_spirv_file(
    const char *path,
    uint32_t  **out_words,
    size_t     *out_word_count) {
    if (!path || !out_words || !out_word_count) return SIOQ_ERR_INVALID_ARG;
    *out_words = NULL;
    *out_word_count = 0u;

    FILE *fp = fopen(path, "rb");
    if (!fp) return SIOQ_ERR_IO;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return SIOQ_ERR_IO; }
    long sz = ftell(fp);
    if (sz < 20L || (sz & 3L) != 0L) { fclose(fp); return SIOQ_ERR_BAD_MAGIC; }
    if (fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return SIOQ_ERR_IO; }

    uint32_t *buf = (uint32_t *)malloc((size_t)sz);
    if (!buf) { fclose(fp); return SIOQ_ERR_OOM; }
    if (fread(buf, 1u, (size_t)sz, fp) != (size_t)sz) {
        free(buf);
        fclose(fp);
        return SIOQ_ERR_IO;
    }
    fclose(fp);

    sioq_status_t st = sioq_vk_validate_spirv_bytes(buf, (size_t)sz);
    if (st != SIOQ_OK) {
        free(buf);
        return st;
    }
    *out_words = buf;
    *out_word_count = (size_t)sz / sizeof(uint32_t);
    return SIOQ_OK;
}
