#ifndef SIOQ_PACKERS_H
#define SIOQ_PACKERS_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include "sioq_format.h"

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * SIOQ L0 Lossless Packers
 * -------------------------------------------------------------------------
 * 1. UE8M0 Scale Packer: Top-3 Dictionary + 0b11 Escape + Prefix-Masked Popcount
 *    - 16 scales per uint32_t word (2 bits/scale); 128 scales (8 words) per superblock
 *      with a uint32_t exception base offset.
 *    - Branchless O(1) random-access decode for any block index i:
 *        uint32_t esc_bits = (w & (w >> 1)) & 0x55555555u;
 *        uint32_t rank = popcount(esc_bits & ((1u << (2u * b)) - 1u));
 *    - Automatic raw-byte fallback if exception rate > raw_fallback_threshold (e.g. 25%).
 *
 * 2. 256-Byte Row-Framed Shared-Table tANS Compressor (Engram FP8 Tables)
 *    - Shared 12-bit (L = 4096) tANS probability table across the entire table.
 *    - Independent per-256B-row bitstreams with compact superblock + byte-length index
 *      for O(1) random row access in < 50 us per 48-row lookup batch.
 * ========================================================================= */

#define SIOQ_UE8M0_SUPERBLOCK_SCALES  128u
#define SIOQ_UE8M0_WORDS_PER_SB       8u

typedef struct {
    uint8_t   dict[3];            /* Top-3 most frequent UE8M0 bytes (e.g. {120, 121, 122}) */
    uint8_t   is_raw;             /* 1 if fell back to raw uncompressed bytes */
    uint32_t  num_scales;
    uint32_t  num_words;          /* ceil(num_scales / 16) */
    uint32_t  num_superblocks;    /* ceil(num_scales / 128) */
    uint32_t  num_exceptions;
    uint32_t *words;              /* [num_words] 2-bit packed codes (NULL if is_raw) */
    uint32_t *sb_exc_offsets;     /* [num_superblocks] base offset into exceptions[] */
    uint8_t  *exceptions;         /* [num_exceptions] literal UE8M0 bytes (or raw scales if is_raw) */
} sioq_ue8m0_packed_t;

/* Pack UE8M0 scale array losslessly.
 * If forced_dict != NULL, uses that global Top-3 dictionary; otherwise computes optimal per-tensor Top-3.
 * Falls back to raw if packed_bytes >= num_scales (e.g. outlier tensor with 61.26% coverage). */
sioq_status_t sioq_ue8m0_pack(const uint8_t *scales,
                              uint32_t num_scales,
                              const uint8_t *forced_dict,
                              sioq_ue8m0_packed_t *out_packed);

/* Branchless O(1) single-scale decode (matches Metal kernel prefix-masked popcount exact formula) */
uint8_t sioq_ue8m0_decode_one(const sioq_ue8m0_packed_t *p, uint32_t idx);

/* Bulk decode into out_scales[num_scales] */
sioq_status_t sioq_ue8m0_decode_all(const sioq_ue8m0_packed_t *p, uint8_t *out_scales);

/* Total serialized byte footprint of packed representation */
size_t sioq_ue8m0_packed_bytes(const sioq_ue8m0_packed_t *p);

void sioq_ue8m0_free(sioq_ue8m0_packed_t *p);

/* =========================================================================
 * Row-Framed Shared-Table tANS (L = 4096, 12-bit state) for 256B Engram Rows
 * ========================================================================= */

#define SIOQ_TANS_TABLE_LOG   12u
#define SIOQ_TANS_TABLE_SIZE  (1u << SIOQ_TANS_TABLE_LOG) /* 4096 */
#define SIOQ_TANS_ROW_BYTES   256u
#define SIOQ_TANS_SB_ROWS     16u                         /* 16 rows per superblock index */

typedef struct {
    uint16_t freq[256];           /* Normalized symbol frequencies summing to 4096 */
    uint16_t cum_freq[257];       /* Cumulative frequencies */
    /* Decode table: for each state s in [0..4095] */
    uint8_t  dec_sym[SIOQ_TANS_TABLE_SIZE];
    uint16_t dec_new_x[SIOQ_TANS_TABLE_SIZE];
    uint8_t  dec_nbits[SIOQ_TANS_TABLE_SIZE];
    /* Encode tables */
    uint16_t enc_slot[SIOQ_TANS_TABLE_SIZE]; /* Maps (cum_freq[s] + occ) -> state in [0..4095] */
} sioq_tans_model_t;

typedef struct {
    sioq_tans_model_t model;
    uint32_t  num_rows;
    uint32_t  row_len;            /* default 256 */
    uint32_t *sb_byte_offsets;    /* [ceil(num_rows / 16)] base byte offset into stream */
    uint16_t *row_byte_lens;      /* [num_rows] compressed byte length of each row (<= 256 -> raw flag if == row_len+1) */
    uint8_t  *stream;             /* concatenated row-framed tANS bitstreams */
    size_t    stream_bytes;
} sioq_tans_table_t;

/* Build shared 12-bit tANS probability model from byte sample */
sioq_status_t sioq_tans_build_model(const uint8_t *sample, size_t sample_len,
                                    sioq_tans_model_t *out_model);

/* Compress num_rows independent rows of row_len bytes (e.g. 256B) using shared model */
sioq_status_t sioq_tans_encode_rows(const uint8_t *rows_in,
                                    uint32_t num_rows, uint32_t row_len,
                                    const sioq_tans_model_t *model,
                                    sioq_tans_table_t *out_table);

/* Random-access decode of a single row `row_idx` into out_row[row_len] */
sioq_status_t sioq_tans_decode_row(const sioq_tans_table_t *t,
                                   uint32_t row_idx,
                                   uint8_t *out_row);

/* Total compressed footprint including superblock + length index */
size_t sioq_tans_total_bytes(const sioq_tans_table_t *t);

void sioq_tans_free(sioq_tans_table_t *t);

#ifdef __cplusplus
}
#endif

#endif /* SIOQ_PACKERS_H */
