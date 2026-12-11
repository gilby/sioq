#ifndef SIOQ_KV_CACHE_H
#define SIOQ_KV_CACHE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "sioq_format.h"

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * SiOQ v0.8 Decoupled Ephemeral .sioq-kv ("SIOQKV01") NVMe Prefix Cache
 * -------------------------------------------------------------------------
 * - Strictly separate from immutable .sioq weight shards.
 * - 4 KiB-aligned header binding:
 *     (target_weights_sha256[32], kv_profile_crc32c,
 *      engine_kv_abi_hash[32], tokenizer_template_hash[32], prefix_xxh3_128[16])
 * - Per-256 KiB stripe CRC32C for streaming/async verification.
 * - Supports side-contiguous per-token FP4 scale layout (E2M1 codes + E4M3
 *   per-16 scales contiguous per token).
 * - Owner-only 0600 file permissions + scan-resistant ARC (T1/T2 + B1/B2)
 *   and directory LRU quota enforcement helpers.
 * ========================================================================= */

#define SIOQ_KV_MAGIC               0x3130564B514F4953ULL /* "SIOQKV01" LE */
#define SIOQ_KV_VERSION             1u
#define SIOQ_KV_HEADER_BYTES        4096u
#define SIOQ_KV_STRIPE_BYTES        (256u * 1024u)        /* 256 KiB per CRC32C stripe */
#define SIOQ_KV_FILE_MODE           0600u                 /* Owner-only permissions */
#define SIOQ_KV_FLAG_HAS_TOKEN_IDS  (1u << 0)             /* Stores uint32_t[token_ids_count] for arbitrary LCP slicing */

typedef enum {
    SIOQ_KV_LAYOUT_STANDARD         = 0,  /* Engine-native contiguous K/V payload */
    SIOQ_KV_LAYOUT_SIDE_CONTIG_FP4  = 1   /* Token-major FP4 codes + side-contiguous per-16 E4M3 scales */
} sioq_kv_layout_t;

typedef enum {
    SIOQ_PARITY_CLASS_A = 0,
    SIOQ_PARITY_CLASS_B = 1,
    SIOQ_PARITY_CLASS_C = 2
} sioq_parity_class_t;

/* 5-part integrity key binding a .sioq-kv file to exact model, KV profile, engine ABI,
 * tokenizer/chat template, and prompt prefix. Any mismatch refuses load (SIOQ_ERR_KEY_MISMATCH). */
typedef struct {
    uint8_t  target_weights_sha256[32];
    uint32_t kv_profile_crc32c;
    uint8_t  engine_kv_abi_hash[32];
    uint8_t  tokenizer_template_hash[32];
    uint8_t  prefix_xxh3_128[16];
} sioq_kv_key_t;

/* Metadata parameters for writing a .sioq-kv prefix cache file */
typedef struct {
    sioq_kv_key_t      key;
    sioq_kv_profile_t  kv_profile;
    sioq_kv_layout_t   layout_kind;
    sioq_act_mode_t    act_mode;
    sioq_parity_class_t parity_class;
    uint32_t           num_layers;
    uint32_t           num_kv_heads;
    uint32_t           head_dim;
    uint32_t           seq_len;
    uint32_t           stripe_bytes;  /* 0 -> SIOQ_KV_STRIPE_BYTES (256 KiB) */
    uint32_t           flags;
} sioq_kv_meta_t;

/* Fixed-size 4096-byte (4 KiB) on-disk .sioq-kv file header (packed, little-endian) */
typedef struct __attribute__((packed)) {
    uint64_t          magic;                       /* SIOQ_KV_MAGIC ("SIOQKV01") */
    uint32_t          version;                     /* SIOQ_KV_VERSION (1) */
    uint32_t          header_bytes;                /* 4096 */
    uint32_t          flags;                       /* Format/feature flags */
    uint32_t          header_crc32c;               /* CRC32C over 4096B header with this field zeroed */
    uint8_t           target_weights_sha256[32];   /* Target .sioq weights_sha256 */
    uint32_t          kv_profile_crc32c;           /* Expected kv_profile.profile_crc32c */
    uint32_t          layout_kind;                 /* sioq_kv_layout_t */
    uint8_t           engine_kv_abi_hash[32];      /* Engine/kernel build & KV ABI hash */
    uint8_t           tokenizer_template_hash[32]; /* Tokenizer + chat template hash */
    uint8_t           prefix_xxh3_128[16];         /* 128-bit prefix token hash */
    sioq_kv_profile_t kv_profile;                  /* 16B embedded KV format profile */
    uint32_t          act_mode;                    /* sioq_act_mode_t */
    uint32_t          parity_class;                /* sioq_parity_class_t */
    uint32_t          num_layers;
    uint32_t          num_kv_heads;
    uint32_t          head_dim;
    uint32_t          seq_len;
    uint32_t          stripe_bytes;                /* Bytes per CRC32C stripe (default 256 KiB) */
    uint32_t          stripe_count;                /* Number of CRC32C stripes covering payload */
    uint64_t          payload_offset;              /* 4096 (4 KiB aligned) */
    uint64_t          payload_bytes;               /* Total payload bytes */
    uint64_t          stripe_crc_offset;           /* Offset of uint32_t[stripe_count] table */
    uint64_t          token_ids_offset;            /* 4B-aligned offset of uint32_t[token_ids_count] (0 if none) */
    uint32_t          token_ids_count;             /* Number of stored prompt token IDs for LCP slicing */
    uint32_t          token_ids_crc32c;            /* CRC32C over uint32_t[token_ids_count] (0 if none) */
    uint32_t          swa_window;                  /* 0 if pure global attention; >0 (e.g. 513) for SWA replay hint */
    uint8_t           reserved[3860];              /* Zero-filled padding to exact 4096 bytes */
} sioq_kv_file_header_t;

/* Side-contiguous per-token FP4 KV layout descriptor (codes followed by per-16 E4M3 scales) */
typedef struct {
    uint64_t codes_offset;       /* Byte offset of packed E2M1 codes (0) */
    uint64_t codes_bytes;        /* seq_len * num_layers * 2 * num_kv_heads * (head_dim / 2) */
    uint64_t scales_offset;      /* 64-byte-aligned byte offset of side-contiguous E4M3 scales */
    uint64_t scales_bytes;       /* seq_len * num_layers * 2 * num_kv_heads * (head_dim / 16) */
    uint64_t total_bytes;        /* scales_offset + scales_bytes */
    uint64_t token_codes_stride; /* Bytes of FP4 codes per token across all layers & K/V heads */
    uint64_t token_scale_stride; /* Bytes of E4M3 scales per token across all layers & K/V heads */
} sioq_kv_fp4_side_contig_layout_t;

sioq_status_t sioq_kv_fp4_side_contig_compute(uint32_t seq_len,
                                              uint32_t num_layers,
                                              uint32_t num_kv_heads,
                                              uint32_t head_dim,
                                              sioq_kv_fp4_side_contig_layout_t *out_layout);

/* Atomic 0600 file writer for .sioq-kv prefix cache */
sioq_status_t sioq_kv_cache_write_file(const char *file_path,
                                       const sioq_kv_meta_t *meta,
                                       const void *payload,
                                       size_t payload_bytes);

/* Atomic 0600 file writer storing optional prompt token_ids[] for Arbitrary LCP Slicing (0 extra RAM/SSD!) */
sioq_status_t sioq_kv_cache_write_file_with_tokens(const char *file_path,
                                                   const sioq_kv_meta_t *meta,
                                                   const void *payload,
                                                   size_t payload_bytes,
                                                   const uint32_t *token_ids,
                                                   uint32_t token_count,
                                                   uint32_t swa_window);

/* Zero-copy mmap reader for .sioq-kv */
typedef struct sioq_kv_reader sioq_kv_reader_t;

/* Opens and validates header CRC, key binding (if expected_key != NULL), and bounds.
 * Returns SIOQ_ERR_KEY_MISMATCH if any of the 5 binding key fields differ. */
sioq_status_t sioq_kv_cache_open_checked(const char *file_path,
                                         const sioq_kv_key_t *expected_key,
                                         sioq_kv_reader_t **out_reader);

/* Opens and validates header CRC, bounds, token_ids CRC (if present), and the 4 model/ABI/profile/tokenizer
 * fields of expected_model_key (ignoring prefix_xxh3_128 for arbitrary LCP prefix matching). */
sioq_status_t sioq_kv_cache_open_for_lcp(const char *file_path,
                                         const sioq_kv_key_t *expected_model_key,
                                         sioq_kv_reader_t **out_reader);

const sioq_kv_file_header_t *sioq_kv_reader_header(const sioq_kv_reader_t *r);
const void *sioq_kv_reader_payload(const sioq_kv_reader_t *r, uint64_t *out_bytes);
const uint32_t *sioq_kv_reader_token_ids(const sioq_kv_reader_t *r, uint32_t *out_count);

/* Arbitrary Longest-Common-Prefix (LCP) Slicing helpers:
 * - sioq_kv_compute_lcp(): returns L = longest_common_prefix(prompt, cached), capped at prompt_len - 1
 *   so at least 1 token is always prefilled for fresh final logits.
 * - sioq_kv_find_best_lcp(): scans *.sioq-kv in dir_path for best model/ABI-compatible LCP >= min_lcp.
 * - sioq_kv_reader_slice_fp4_side_contig(): zero-copy in-place prefix view of [0..lcp_len) FP4 KV. */
typedef struct {
    char     file_path[1024];
    uint32_t lcp_len;         /* Matched prefix length L <= min(cached_len, prompt_len - 1) */
    uint32_t cached_seq_len;  /* Original seq_len of the winning .sioq-kv file */
    uint32_t swa_replay_len;  /* min(L, swa_window) when L < cached_seq_len && swa_window > 0; 0 on exact hit */
    bool     exact_hit;       /* true iff L == cached_seq_len */
} sioq_kv_lcp_match_t;

uint32_t sioq_kv_compute_lcp(const uint32_t *prompt_ids, uint32_t prompt_len,
                             const uint32_t *cached_ids, uint32_t cached_len);

sioq_status_t sioq_kv_find_best_lcp(const char *dir_path,
                                    const sioq_kv_key_t *expected_model_key,
                                    const uint32_t *prompt_ids,
                                    uint32_t prompt_len,
                                    uint32_t min_lcp,
                                    sioq_kv_lcp_match_t *out_match);

sioq_status_t sioq_kv_reader_slice_fp4_side_contig(const sioq_kv_reader_t *r,
                                                   uint32_t lcp_len,
                                                   const void **out_codes,
                                                   uint64_t *out_codes_bytes,
                                                   const void **out_scales,
                                                   uint64_t *out_scales_bytes);

/* Verify a single 256 KiB stripe or all stripes via CRC32C */
sioq_status_t sioq_kv_cache_verify_stripe(const sioq_kv_reader_t *r, uint32_t stripe_idx);
sioq_status_t sioq_kv_cache_verify_all_stripes(const sioq_kv_reader_t *r);
void          sioq_kv_cache_close(sioq_kv_reader_t *r);

/* =========================================================================
 * Scan-Resistant ARC (T1/T2 + B1/B2) & Directory LRU Quota Enforcement
 * ========================================================================= */

typedef struct sioq_kv_arc sioq_kv_arc_t;

sioq_kv_arc_t *sioq_kv_arc_create(uint64_t max_bytes);
void           sioq_kv_arc_destroy(sioq_kv_arc_t *arc);

/* Record access or insertion of entry key_id with byte size.
 * Returns true on resident cache hit (T1/T2), false on miss (inserted into T1 or promoted from B1/B2 -> T2).
 * Evicted resident key_ids (to keep resident_bytes <= max_bytes) are written to out_evicted. */
bool sioq_kv_arc_touch(sioq_kv_arc_t *arc,
                       uint64_t key_id,
                       uint64_t entry_bytes,
                       uint64_t *out_evicted,
                       size_t max_evicted,
                       size_t *out_num_evicted);

uint64_t sioq_kv_arc_resident_bytes(const sioq_kv_arc_t *arc);
uint64_t sioq_kv_arc_t1_bytes(const sioq_kv_arc_t *arc);
uint64_t sioq_kv_arc_t2_bytes(const sioq_kv_arc_t *arc);
bool     sioq_kv_arc_contains(const sioq_kv_arc_t *arc, uint64_t key_id);

/* Enforces a hard byte ceiling on *.sioq-kv files in dir_path by evicting oldest-mtime files first. */
sioq_status_t sioq_kv_enforce_disk_quota(const char *dir_path,
                                         uint64_t max_bytes,
                                         uint32_t *out_removed_files,
                                         uint64_t *out_remaining_bytes);

#ifdef __cplusplus
}
#endif

#endif /* SIOQ_KV_CACHE_H */
