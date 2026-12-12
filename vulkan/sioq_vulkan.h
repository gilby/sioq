/*
 * SiOQ v0.9.0 Vulkan Cooperative Matrix & Cross-Vendor Memory Staging Host API
 *
 * Targets:
 *   - AMD RDNA 3.5 / RDNA 4 (gfx1151 / gfx120x): Wave32, 16x16x16 int8 coop-mat,
 *     UMA zero-copy (VK_EXT_external_memory_host) on APUs or 64 MiB staging on dGPUs.
 *   - Intel Arc Battlemage / Xe2 (B580 / B60 / B70 & Lunar/Panther Lake):
 *     SIMD16 subgroups, 8x16x32 XMX DPAS int8 coop-mat; strict 64 MiB-chunked
 *     PCIe VRAM staging + madvise(MADV_DONTNEED) on discrete GDDR6 cards,
 *     zero-copy UMA on integrated Xe2.
 *   - NVIDIA Ampere / Ada / Hopper / Blackwell (Vulkan path):
 *     Warp32, 16x8x32 int8 coop-mat, 64 MiB discrete staging (or UMA on GB10).
 *
 * Strictly portable C11 (zero compile-time dependency on Vulkan SDK headers).
 */

#ifndef SIOQ_VULKAN_H
#define SIOQ_VULKAN_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "sioq_format.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SIOQ_VK_STAGING_CHUNK_BYTES (64ULL << 20) /* 64 MiB PCIe VRAM staging chunk */

typedef enum {
    SIOQ_VK_MEM_UMA_ZERO_COPY       = 0, /* VK_EXT_external_memory_host (APU / UMA) */
    SIOQ_VK_MEM_DISCRETE_STAGING_64M = 1 /* 64 MiB-chunked mmap -> VRAM + MADV_DONTNEED */
} sioq_vk_mem_policy_t;

typedef struct {
    sioq_layout_abi_t    layout_abi;
    sioq_vk_mem_policy_t mem_policy;
    uint32_t             subgroup_size;
    uint32_t             coop_m;
    uint32_t             coop_n;
    uint32_t             coop_k;
    uint32_t             staging_chunk_bytes;
    bool                 use_coop_matrix;
    bool                 supports_int8_dot;
    char                 profile_name[64];
} sioq_vk_device_profile_t;

typedef struct {
    uint64_t total_bytes;
    uint32_t chunk_bytes;
    uint32_t chunk_count;
    uint32_t last_chunk_bytes;
    bool     issue_madv_dontneed;
} sioq_vk_staging_plan_t;

/* Select Vulkan cooperative-matrix tile geometry and memory policy for a target ABI. */
sioq_status_t sioq_vk_select_profile(
    sioq_layout_abi_t         target_abi,
    bool                      is_integrated_gpu,
    bool                      has_coop_matrix_i8,
    sioq_vk_device_profile_t *out_profile);

/* Plan 64 MiB-chunked PCIe VRAM staging (or single-shot UMA zero-copy attach). */
sioq_status_t sioq_vk_plan_shard_staging(
    const sioq_vk_device_profile_t *profile,
    uint64_t                        shard_bytes,
    sioq_vk_staging_plan_t         *out_plan);

/* Verify a compiled SPIR-V binary header (magic 0x07230203, 4-byte aligned). */
sioq_status_t sioq_vk_validate_spirv_bytes(const void *bytes, size_t byte_len);

/* Load and validate a SPIR-V shader binary from disk (caller frees *out_words). */
sioq_status_t sioq_vk_load_spirv_file(
    const char *path,
    uint32_t  **out_words,
    size_t     *out_word_count);

#ifdef __cplusplus
}
#endif

#endif /* SIOQ_VULKAN_H */
