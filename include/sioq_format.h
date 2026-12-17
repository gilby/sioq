#ifndef SIOQ_FORMAT_H
#define SIOQ_FORMAT_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * SiOQ v0.9 Binary Container & Multi-Buffer Shard Specification
 * -------------------------------------------------------------------------
 * Zero-copy mmap weight format and mixed-precision packaging/kernel spec.
 * - Backward-compatible reader for v0.5 ("SIOQ0000") and v0.6..v0.9 ("SIOQ0001").
 * - Page-aligned zero-copy tensor payloads across multiple shard files
 *   (16 KiB for Apple Silicon nax/msimd; 4 KiB for Canonical, CUDA, ROCm/HIP,
 *   and Intel Xe2; default shard cap 16 GiB).
 * - Two-Family Canonical Quantization Stack (v0.9.0):
 *     Family H (4.0-8.25 bpw) : Block-Hadamard direct-INT8 (HI8, HI6, HI4 with
 *                               MSE-clipped HI4_G128_U4 & zero-drain HI4_ROW_U4)
 *                               + Native OCP microscaling (MXFP4, NVFP4, FP6_E2M3, FP8_E4M3)
 *     Family T (0.75-3.00 bpw): Direct-INT8 closed ring128 trellis (POP25)
 *                               for capacity/fit tiers
 * - Strict Two-Layer Separation: canonical unswizzled distribution (SIOQ_ABI_CANONICAL=16)
 *   + single-pass lossless tile repack (sioq_repack_abi) preserving library-computed
 *   logical identity (sioq_compute_weights_sha256).
 * - Clean-room standalone container format; strictly hardware- and model-agnostic
 *   at the binary container layer; zero external engine lock-in.
 * ========================================================================= */

#define SIOQ_MAGIC_V5           0x30303030514F4953ULL /* "SIOQ0000" LE (v0.5 compat) */
#define SIOQ_MAGIC_V6           0x31303030514F4953ULL /* "SIOQ0001" LE (v0.6..v0.9 native) */
#define SIOQ_MAGIC_V7           SIOQ_MAGIC_V6
#define SIOQ_MAGIC_V8           SIOQ_MAGIC_V6
#define SIOQ_MAGIC_V9           SIOQ_MAGIC_V6
#define SIOQ_MAGIC              SIOQ_MAGIC_V9
#define SIOQ_VERSION_STR        "0.9.7"               /* Pre-1.0 semantic version (wire header encodes 0.{major}.{minor}) */
#define SIOQ_VERSION_MAJOR_V5   5u
#define SIOQ_VERSION_MAJOR_V6   6u
#define SIOQ_VERSION_MAJOR_V7   7u
#define SIOQ_VERSION_MAJOR_V8   8u
#define SIOQ_VERSION_MAJOR_V9   9u
#define SIOQ_VERSION_MAJOR      SIOQ_VERSION_MAJOR_V9
#define SIOQ_VERSION_MINOR      7u                    /* v0.9.7: SLAB_TRELLIS_I8 (tier 19), ROW_CONTIG_RING sparse ReLU2 down_proj, PLE_ENC_I8_ROW (3), AUX_SUBTYPE_KV_CHANNEL_MEAN (4) */
#define SIOQ_STATE_BITS_DEFAULT_V61 16u               /* Default 16-bit trellis state for Tier-2 v0.6.1 (+0.3-0.4 dB) */
#define SIOQ_PAGE_ALIGN         16384ULL              /* 16 KiB Apple Silicon VM page */
#define SIOQ_PAGE_ALIGN_4K      4096ULL               /* 4 KiB Linux/CUDA/ROCm VM page */
#define SIOQ_STRIPE_ALIGN       128ULL                /* 128-byte coalesced 32-lane stripe */
#define SIOQ_MAX_NAME_LEN       128u
#define SIOQ_MAX_SHARDS         64u
#define SIOQ_INT8_K_MAX         131008u               /* Exact int32 overflow safety guard */
#define SIOQ_DEFAULT_SHARD_CAP  (16ULL << 30)         /* 16 GiB per shard buffer */

/* Container header flags (sioq_file_header_t.flags) — NORMATIVE bit assignments
 * Unassigned bits (4, 10, 17, 18) are freed for future reuse. */
#define SIOQ_HDR_FLAG_ZERO_ULP            (1u << 0)   /* 0-ULP contract enforced */
#define SIOQ_HDR_FLAG_K64_ASC             (1u << 1)   /* K=64 ascending-K fp32 joins */
#define SIOQ_HDR_FLAG_PER_EXPERT_TIER     (1u << 2)   /* Histogram-guided per-expert mixed banks */
#define SIOQ_HDR_FLAG_PAIR_MAJOR          (1u << 3)   /* [OT/2][IT][2][n] pair-major tile layout */
/* bit 4: unassigned (available for future reuse) */
#define SIOQ_HDR_FLAG_I8_HEAD             (1u << 5)   /* Symmetric INT8 certified LM head (SIOQ_TIER_I8_HEAD) */
#define SIOQ_HDR_FLAG_DRAFT_FP4           (1u << 6)   /* Class-A target-exact MXFP4 speculative drafter weights */
#define SIOQ_HDR_FLAG_WOA_MXFP8_EXACT     (1u << 7)   /* Exact round-trip FP8 projection weights */
#define SIOQ_HDR_FLAG_EP_IN_TP            (1u << 8)   /* 128-aligned Col/Row/EP-in-TP sharding */
#define SIOQ_HDR_FLAG_LAYER_MAJOR_HESSIAN (1u << 9)   /* Calibrated via layer-major Hessian/imatrix capture */
/* bit 10: unassigned (available for future reuse) */
#define SIOQ_HDR_FLAG_FUSED_SV_FWHT       (1u << 11)  /* v0.6.1: fused sv * FWHT-128 prefill/decode epilogue */
#define SIOQ_HDR_FLAG_HOT_COLD_SPLIT      (1u << 12)  /* v0.6.1: contiguous hot fast-tier experts before cold experts */
#define SIOQ_HDR_FLAG_FP4_HEAD            (1u << 13)  /* v0.6.2: zero-copy E2M1 + f16-g32 + err_l2 LM head (SIOQ_TIER_FP4_HEAD) */
#define SIOQ_HDR_FLAG_A8_PREFILL          (1u << 14)  /* v0.6.2: optional zero-copy W_i8 dense prefill companion */
#define SIOQ_HDR_FLAG_INLINE_NON_EXPERT   (1u << 15)  /* v0.6.2: static non-expert weights stored page-aligned in .sioq */
#define SIOQ_HDR_FLAG_L0_HOT_CLUSTERED    (1u << 16)  /* v0.6.2: lossless L0 fast-tier experts clustered hot-first (0-ULP) */
/* bits 17..18: unassigned (available for future reuse) */
#define SIOQ_HDR_FLAG_WIDE_FWHT           (1u << 19)  /* Wide 2-sided Sylvester FWHT (rot_in<=4096, rot_out<=128) */
#define SIOQ_HDR_FLAG_WEIGHTS_SHA256      (1u << 20)  /* v0.6.3: provenance-independent weights_sha256 & drafter pairing */
#define SIOQ_HDR_FLAG_HAS_KV_PROFILE      (1u << 21)  /* v0.8.0: header embeds 16-byte sioq_kv_profile_t at reserved[0..15] */
#define SIOQ_HDR_FLAG_HAS_AUX_REQUIRED    (1u << 22)  /* v0.8.0: container carries >=1 required AUX_BLOB (reserved[10] bit0=1) */
#define SIOQ_HDR_FLAG_HAS_AUX_OPTIONAL    (1u << 23)  /* v0.8.0: container carries >=1 optional AUX_BLOB (reserved[10] bit0=0) */
#define SIOQ_HDR_FLAG_CANONICAL           (1u << 24)  /* v0.9.0: portable unswizzled canonical distribution container */
#define SIOQ_HDR_FLAG_HOT_COMPANION       (1u << 25)  /* v0.9.2: page-aligned hot-expert companion shard (SIOQHI01) */

/* Per-tensor descriptor flags (sioq_tensor_desc_t.reserved[0]) */
#define SIOQ_TFLAG_CLASS_B_A16_DECODE     (1u << 0)   /* v0.9.0: opt-in Class-B W4A16 decode / W4A8 prefill switching */
#define SIOQ_TFLAG_MSE_CLIPPED            (1u << 1)   /* v0.9.0: super-scale chosen via MSE clipping */
#define SIOQ_TFLAG_SHARED_MOE_SEED        (1u << 2)   /* v0.9.0: MoE experts share per-layer FWHT sign seed */
#define SIOQ_TFLAG_CURVETQ_NOROT          (1u << 3)   /* v0.9.3: rotation-free CurveTQ trellis (rotation=ROT_NONE, zero runtime FWHT) */
#define SIOQ_TFLAG_SINQ_NORM              (1u << 4)   /* v0.9.3: calibration-free Sinkhorn-Knopp dual-axis variance norm (cold MoE) */
#define SIOQ_TFLAG_ROW_CONTIG_RING        (1u << 5)   /* v0.9.7: neuron-major row-contiguous ring128 layout (no 32-row interleave, sparse ReLU2 down_proj) */

/* v0.9.3 optimization goal selector for packing/planning (Speed / Quality / Both) */
typedef enum {
    SIOQ_OPT_BOTH               = 0,   /* Pareto-optimal balanced Speed + Quality (default) */
    SIOQ_OPT_BALANCED           = 0,   /* Alias for SIOQ_OPT_BOTH */
    SIOQ_OPT_SPEED              = 1,   /* Maximum decode/prefill throughput & minimal compute overhead */
    SIOQ_OPT_QUALITY            = 2    /* Maximum KL/SQNR fidelity per bit budget */
} sioq_opt_goal_t;

/* Silicon-ABI header flags (sioq_file_header_t.abi_flags) */
#define SIOQ_ABI_FLAG_CDNA3_FNUZ          (1u << 0)   /* v0.9.0: FP8 E4M3FN scrubbed (0x80->0x00) & re-biased for gfx942 E4M3FNUZ */
#define SIOQ_ABI_FLAG_DISCRETE_STAGING    (1u << 1)   /* v0.9.0: discrete PCIe VRAM chunked staging recommended (e.g. Xe2) */
#define SIOQ_ABI_FLAG_FP6_SPLIT_4_2       (1u << 2)   /* v0.9.6: bijective row-planar 4+2 split-plane FP6 payload permutation */
#define SIOQ_ABI_FLAGS_KNOWN_MASK         (SIOQ_ABI_FLAG_CDNA3_FNUZ | \
                                           SIOQ_ABI_FLAG_DISCRETE_STAGING | \
                                           SIOQ_ABI_FLAG_FP6_SPLIT_4_2)

typedef enum {
    SIOQ_PROFILE_L0_LOSSLESS    = 0,
    SIOQ_PROFILE_P1_TRELLIS     = 1,
    SIOQ_PROFILE_P2_FAST_PROMPT = 2,
    SIOQ_PROFILE_P3_INT8_EXACT  = 3,   /* Family H direct-INT8 (HI8/HI6/HI4) */
    SIOQ_PROFILE_P1_MIXED_V6    = 4    /* Histogram-guided mixed-tier MoE profile */
} sioq_profile_t;

/* Active tensor tiers (numeric wire IDs 0..25 are active; slots >= 26
 * are rejected fail-closed). */
typedef enum {
    SIOQ_TIER_NATIVE_BF16       = 0,
    SIOQ_TIER_NATIVE_FP16       = 1,
    SIOQ_TIER_NATIVE_FP32       = 2,
    SIOQ_TIER_FP8_E4M3          = 3,   /* Native OCP FP8 E4M3 (8.25 bpw) */
    SIOQ_TIER_MXFP4             = 4,   /* Native OCP MXFP4 K=32 E2M1 + UE8M0 (4.25 bpw) */
    SIOQ_TIER_NVFP4             = 5,   /* Native NVFP4 K=16 E2M1 + E4M3 + FP32 global scale (4.50 bpw) */
    SIOQ_TIER_TRELLIS_I8        = 6,   /* 32x128 closed circular ring trellis (0.75..5.00 bpw; POP25, CPT_I8, CPT_FP8) */
    SIOQ_TIER_PRQ_I8            = 7,   /* v0.9.3: Stateless 16-bit seed -> 8 int8 PRQ (2.00 bpw, static-NPU exportable) */
    SIOQ_TIER_PRQ_FP4           = 8,   /* v0.9.3: Stateless 16-bit seed -> 8 E2M1 FP4 PRQ (2.00 bpw) */
    SIOQ_TIER_ENGRAM_TANS_FP8   = 9,   /* 256B row-framed tANS FP8 + packed E8M0 scales */
    SIOQ_TIER_L0_BF16_TOP3      = 10,  /* v0.9.3: Bit-exact 0-diff lossless BF16 Top-3 exponent packing (~10.9-12.6 bpw) */
    SIOQ_TIER_FP6_E3M2          = 11,  /* v0.9.4: Native OCP 6-bit FP6 E3M2 + per-32 UE8M0 scales (6.25 bpw, +/-28 range) */
    SIOQ_TIER_I8_HEAD           = 12,  /* Symmetric per-32 INT8 + f16 scale CERT_HEAD */
    SIOQ_TIER_DRAFT_MXFP4       = 13,  /* Class-A target-exact MXFP4 drafter weights */
    SIOQ_TIER_MIXED_EXPERT_BANK = 14,  /* Heterogeneous per-expert bank (aux = expert_tier_entry_t[]) */
    SIOQ_TIER_AFFINE_Q8_G64     = 15,  /* v0.9.4: 8-bit affine g64 s*q+b (8.50 bpw; unrotated embed/kv_b/msimd/gfx115x) */
    SIOQ_TIER_FP4_HEAD          = 16,  /* v0.6.2: zero-copy E2M1 + f16-g32 + err_l2 draft/cert head (lm_head.fp4h) */
    SIOQ_TIER_HI8               = 17,  /* v0.9.0 (wire 17): Hadamard direct-INT8 8-bit (8.0-8.125 bpw) */
    SIOQ_TIER_HSQ4              = 18,  /* v0.9.3: Hierarchical sub-scale 4-bit direct-INT8 (HSQ4-Unif-G8 / HSQ4-Gauss-G16) */
    SIOQ_TIER_SLAB_TRELLIS_I8   = 19,  /* v0.9.7: 128-neuron variable-rate ring128 trellis slabs (aux = sioq_slab_desc_t[rows/128]) */
    SIOQ_TIER_FP6_E2M3          = 20,  /* v0.7.0: Native OCP 6-bit FP6 E2M3 + per-32 UE8M0 scales (6.25 bpw) */
    SIOQ_TIER_AFFINE_Q4_G64     = 21,  /* v0.7.0: 4-bit affine g64 s*q+b (4.50 bpw) */
    SIOQ_TIER_AFFINE_Q6_G64     = 22,  /* v0.7.0: 6-bit affine g64 s*q+b (6.50 bpw) */
    SIOQ_TIER_HI6               = 23,  /* v0.9.0 (wire 23): Hadamard direct-INT8 6-bit 4+2 split-plane (6.0-6.125 bpw) */
    SIOQ_TIER_HI4               = 24,  /* v0.9.0 (wire 24): Hadamard direct-INT8 4-bit + per-16 U4 sub-scale (4.25-4.375 bpw) */
    SIOQ_TIER_AUX_BLOB          = 25   /* v0.8.0: non-weight aligned auxiliary payload (reserved[8..11] metadata) */
} sioq_tier_t;

#define SIOQ_TIER_MAX_V7        ((uint32_t)SIOQ_TIER_AFFINE_Q6_G64)
#define SIOQ_TIER_MAX           ((uint32_t)SIOQ_TIER_AUX_BLOB)

/* v0.8.0..v0.9.7 auxiliary blob subtypes (stored in sioq_tensor_desc_t.reserved[8] when tier == SIOQ_TIER_AUX_BLOB) */
typedef enum {
    SIOQ_AUX_SUBTYPE_NONE               = 0,
    SIOQ_AUX_SUBTYPE_DRAFT_VOCAB_MAP    = 1,  /* Frequency-ordered draft vocab -> target token_id map */
    SIOQ_AUX_SUBTYPE_PLE_TABLE          = 2,  /* 2-tier hot/cold PLE / Engram lookup table */
    SIOQ_AUX_SUBTYPE_EXPERT_SENSITIVITY = 3,  /* v0.9.2: SIQSENS1 layer & per-expert conditional sensitivity table */
    SIOQ_AUX_SUBTYPE_KV_CHANNEL_MEAN    = 4   /* v0.9.7: SIQKVMN1 optional per-layer per-KV-head channel mean vectors (mu_k, mu_v) */
} sioq_aux_subtype_t;

#define SIOQ_AUX_EXPERT_SENSITIVITY ((uint8_t)SIOQ_AUX_SUBTYPE_EXPERT_SENSITIVITY)
#define SIOQ_AUX_SUBTYPE_MAX        ((uint8_t)SIOQ_AUX_SUBTYPE_KV_CHANNEL_MEAN)
#define SIOQ_AUX_FLAG_REQUIRED      (1u << 0)  /* reserved[10] bit0: 1 = reader MUST understand subtype or fail closed */
#define SIOQ_AUX_KNOWN_MASK_V8      ((1u << SIOQ_AUX_SUBTYPE_DRAFT_VOCAB_MAP) | \
                                     (1u << SIOQ_AUX_SUBTYPE_PLE_TABLE))
#define SIOQ_AUX_KNOWN_MASK_V9      SIOQ_AUX_KNOWN_MASK_V8
#define SIOQ_AUX_KNOWN_MASK_V092    (SIOQ_AUX_KNOWN_MASK_V9 | \
                                     (1u << SIOQ_AUX_SUBTYPE_EXPERT_SENSITIVITY))
#define SIOQ_AUX_KNOWN_MASK_V097    (SIOQ_AUX_KNOWN_MASK_V092 | \
                                     (1u << SIOQ_AUX_SUBTYPE_KV_CHANNEL_MEAN))

/* v0.9.1 / v0.9.7 Host PLE table encodings (stored in sioq_tensor_desc_t.reserved[11] when
 * tier == SIOQ_TIER_AUX_BLOB && aux_subtype == SIOQ_AUX_SUBTYPE_PLE_TABLE, and in
 * sioq_ple_table_header_t.encoding). */
typedef enum {
    SIOQ_PLE_ENC_BF16    = 0,  /* Raw BF16 rows: 2 * dim B/row (256 B/row for dim=128) */
    SIOQ_PLE_ENC_FP16    = 1,  /* Raw FP16 rows: 2 * dim B/row (256 B/row for dim=128) */
    SIOQ_PLE_ENC_NF4_ROW = 2,  /* v0.9.1: 2 B BF16 per-row absmax + (dim/2) B packed NF4 nibbles (66 B/row for dim=128) */
    SIOQ_PLE_ENC_I8_ROW  = 3   /* v0.9.7: 2 B BF16 per-row absmax + dim B signed int8 codes [-127..127] (130 B/row for dim=128) */
} sioq_ple_enc_t;

#define SIOQ_PLE_ENC_MAX        ((uint8_t)SIOQ_PLE_ENC_I8_ROW)
#define SIOQ_PLE_MAGIC          0x31454C50514F4953ULL /* "SIOQPLE1" LE */
#define SIOQ_PLE_HEADER_VERSION 1u

/* Fixed-size 64-byte self-describing header for SIOQ_AUX_SUBTYPE_PLE_TABLE payloads
 * and standalone host-mmap'd PLE tables. */
typedef struct __attribute__((packed)) {
    uint64_t magic;            /* SIOQ_PLE_MAGIC ("SIOQPLE1") */
    uint32_t version;          /* SIOQ_PLE_HEADER_VERSION (1) */
    uint32_t encoding;         /* sioq_ple_enc_t (0=BF16, 1=FP16, 2=NF4_ROW) */
    uint64_t num_rows;         /* total lookup rows */
    uint32_t row_dim;          /* embedding dimension per row (even for NF4_ROW) */
    uint32_t row_stride_bytes; /* bytes per row (>= sioq_ple_row_bytes(encoding, row_dim)) */
    uint64_t data_offset;      /* byte offset from start of blob to row 0 (>= 64, 64B-aligned) */
    uint32_t flags;            /* reserved (0) */
    uint32_t header_crc32;     /* CRC32C over 64-byte header with this field zeroed */
    uint8_t  reserved[16];     /* zero-filled, pads header to exact 64 bytes */
} sioq_ple_table_header_t;

static inline uint32_t sioq_ple_row_bytes(sioq_ple_enc_t enc, uint32_t row_dim) {
    if (row_dim == 0u) return 0u;
    switch (enc) {
        case SIOQ_PLE_ENC_BF16:
        case SIOQ_PLE_ENC_FP16:
            return (row_dim > (UINT32_MAX / 2u)) ? 0u : (row_dim * 2u);
        case SIOQ_PLE_ENC_NF4_ROW:
            if ((row_dim & 1u) != 0u) return 0u;
            return 2u + (row_dim >> 1u);
        case SIOQ_PLE_ENC_I8_ROW:
            return (row_dim > (UINT32_MAX - 2u)) ? 0u : (2u + row_dim);
        default:
            return 0u;
    }
}

/* v0.9.1 Decoupled Scale-Only Calibration Sidecar Overlay ("SIOQSC01", .sioq-scales)
 * Replaces ONLY per-channel/per-block/per-row scale buffers of verified immutable
 * .sioq containers, cryptographically pinned to target_weights_sha256. Never modifies
 * quantized code payloads or auxiliary blobs. */
#define SIOQ_SCALE_OVERLAY_MAGIC  0x31304353514F4953ULL /* "SIOQSC01" LE */
#define SIOQ_SCALE_OVERLAY_ALIGN  4096ULL
#define SIOQ_SCALE_OVERLAY_ENTRY_ALIGN 64ULL
#define SIOQ_SCALE_OVERLAY_FLAG_REQUIRE_BASE_CRC (1u << 0) /* Require full base container CRC verification */

typedef enum {
    SIOQ_SCALE_DTYPE_RAW   = 0,  /* Opaque/composite scales (auto-checks leading FP16 super-scales for HI4) */
    SIOQ_SCALE_DTYPE_FP16  = 1,  /* IEEE-754 binary16 array: finite values only (no NaN/Inf) */
    SIOQ_SCALE_DTYPE_BF16  = 2,  /* bfloat16 array: finite values only (no NaN/Inf) */
    SIOQ_SCALE_DTYPE_FP32  = 3,  /* IEEE-754 binary32 array: finite values only (no NaN/Inf) */
    SIOQ_SCALE_DTYPE_E4M3  = 4,  /* OCP FP8 E4M3FN array: no 0x7F/0xFF NaN bytes */
    SIOQ_SCALE_DTYPE_UE8M0 = 5   /* OCP UE8M0 exponent array: no 0xFF NaN bytes */
} sioq_scale_dtype_t;

#define SIOQ_SCALE_DTYPE_MAX ((uint32_t)SIOQ_SCALE_DTYPE_UE8M0)

/* Fixed-size 128-byte header for .sioq-scales sidecar overlay files */
typedef struct __attribute__((packed)) {
    uint64_t magic;                     /* SIOQ_SCALE_OVERLAY_MAGIC ("SIOQSC01") */
    uint16_t version_major;             /* 9 */
    uint16_t version_minor;             /* 1 */
    uint32_t header_bytes;              /* 128 */
    uint32_t entry_count;               /* number of patched tensors */
    uint32_t flags;                     /* SIOQ_SCALE_OVERLAY_FLAG_* */
    uint64_t entry_table_offset;        /* byte offset of sioq_scale_overlay_entry_t[entry_count] */
    uint64_t payload_offset;            /* 4096-aligned start of replacement scale buffers */
    uint64_t payload_bytes;             /* total payload bytes */
    uint8_t  target_weights_sha256[32]; /* REQUIRED non-zero logical identity pin */
    uint8_t  target_source_sha256[32];  /* OPTIONAL source checkpoint pin (0 if unset) */
    uint32_t header_crc32;              /* CRC32C over 128-byte header with this field zeroed */
    uint8_t  reserved[12];              /* zero-filled, pads header to exact 128 bytes */
} sioq_scale_overlay_header_t;

/* Fixed-size 192-byte per-tensor scale patch entry in .sioq-scales */
typedef struct __attribute__((packed)) {
    char     name[SIOQ_MAX_NAME_LEN];   /* Exact base tensor name */
    uint32_t expected_tier;             /* Must match base desc->tier (never AUX_BLOB) */
    uint32_t expected_scale_mode;       /* Must match base desc->scale_mode */
    uint32_t scale_dtype;               /* sioq_scale_dtype_t for finite-value enforcement */
    uint32_t expected_base_scale_crc32; /* Optional (0=skip, non-zero=must match base scale CRC32C) */
    uint64_t data_offset;               /* 64B-aligned byte offset within sidecar file */
    uint64_t data_bytes;                /* Must match base desc->scale_bytes (> 0) */
    uint32_t payload_crc32;             /* CRC32C of replacement scale payload */
    uint32_t flags;                     /* reserved (0) */
    uint8_t  reserved[24];              /* zero-filled, pads entry to exact 192 bytes */
} sioq_scale_overlay_entry_t;

/* Writer input struct for sioq_scale_overlay_write() */
typedef struct {
    const char        *name;
    uint32_t           expected_tier;
    uint32_t           expected_scale_mode;
    sioq_scale_dtype_t scale_dtype;
    uint32_t           expected_base_scale_crc32;
    const void        *scales;
    size_t             scale_bytes;
} sioq_scale_overlay_patch_t;

typedef struct sioq_scale_overlay sioq_scale_overlay_t;

typedef enum {
    SIOQ_ACT_FP16               = 0,   /* Static FP16 activations */
    SIOQ_ACT_BF16               = 1,   /* Static BF16 activations */
    SIOQ_ACT_I8_ROT             = 2,   /* Static Hadamard-rotated symmetric per-token INT8 activations */
    SIOQ_ACT_I8_BLK128          = 3    /* v0.9.5: Hadamard-rotated symmetric per-K=128 block INT8 activations (TP-invariant) */
} sioq_act_mode_t;

#define SIOQ_ACT_MODE_MAX       ((uint32_t)SIOQ_ACT_I8_BLK128)

typedef enum {
    SIOQ_ROT_NONE               = 0,
    SIOQ_ROT_H128               = 1,   /* Block-128 Hadamard rotation: H_128 * D_L * W * D_R * H_128 */
    SIOQ_ROT_HWIDE              = 2    /* Wide Hadamard rotation: H_{rot_out} * D_L * W * D_R * H_{rot_in} (rot_in<=4096) */
} sioq_rotation_t;

/* Active scale modes (numeric wire IDs kept stable; slots > 17 fail closed). */
typedef enum {
    SIOQ_SCALE_NONE                 = 0,
    SIOQ_SCALE_TILE128_FP16         = 1,   /* 1 fp16 scale per 128x128 tile (0.001 bpw) */
    SIOQ_SCALE_UE8M0_RAW            = 2,   /* 1 byte per 32 weights */
    SIOQ_SCALE_UE8M0_TOP3_PACK      = 3,   /* Global or per-tensor Top-3 + 0b11 escape + popcount */
    SIOQ_SCALE_L0_TOP3_EXP          = 4,   /* v0.9.3: Top-3 BF16 exponent + 2b code + escape stream (L0_BF16_TOP3) */
    SIOQ_SCALE_G32_FP16_I8HEAD      = 5,   /* Per-32 f16 scale + Cauchy-Schwarz err_l2 (I8Head) */
    SIOQ_SCALE_G32_FP16_FP4HEAD     = 6,   /* v0.6.2: Per-32 f16 scale + Cauchy-Schwarz err_l2 (FP4Head) */
    SIOQ_SCALE_G32_FP16_A8          = 7,   /* v0.6.2: Per-32 f16 / per-row f32 scale for HI8/A8 prefill weights */
    SIOQ_SCALE_HSQ4_ROW_U4_G16      = 8,   /* v0.9.3: Per-row f16 super + per-16 U4 sub-scale + 16B Gauss LUT (HSQ4 Quality) */
    SIOQ_SCALE_G16_E4M3_TENSOR      = 9,   /* v0.7.0: Per-16 FP8 E4M3FN scale + global fp32 tensor scale (NVFP4) */
    SIOQ_SCALE_G64_AFFINE_SB16      = 10,  /* v0.7.0: Per-64 affine (fp16/bf16 scale, fp16/bf16 bias) pairs (Q4/Q6/Q8 g64) */
    SIOQ_SCALE_HI_ROW_F16           = 11,  /* v0.9.0 (wire 11): Per-row fp16 scale for uninterrupted one-GEMM HI8/HI6 */
    SIOQ_SCALE_HI_G128_F16          = 12,  /* v0.9.0 (wire 12): Per-128-element fp16 block scale for HI8/HI6 */
    SIOQ_SCALE_HI4_G128_U4          = 13,  /* v0.9.0 (wire 13): Per-128 fp16 super + per-16 linear U4 sub-scale (MSE-clipped HI4) */
    SIOQ_SCALE_HSQ4_ROW_U2_G8       = 14,  /* v0.9.3: Zero-LUT per-row f16 super + per-8 U2 sub-scale (HSQ4-Unif-G8 Speed/Both) */
    SIOQ_SCALE_HI4_ROW_U4           = 15,  /* v0.9.0: Per-row fp16 super + per-16 linear U4 sub-scale (zero-drain MSE-clipped HI4) */
    SIOQ_SCALE_TRELLIS_G128_F16     = 16,  /* v0.9.5: One fp16 scale per 1x128 trellis K-block (+0.125 bpw) */
    SIOQ_SCALE_TRELLIS_ROW_U4_G128  = 17   /* v0.9.5: Per-row fp16 super + per-128 U4 micro-scale m in [1..16] (+0.03125 bpw, contiguous) */
} sioq_scale_mode_t;

#define SIOQ_SCALE_MAX_V8       ((uint32_t)SIOQ_SCALE_HI4_G128_U4)
#define SIOQ_SCALE_MAX          ((uint32_t)SIOQ_SCALE_TRELLIS_ROW_U4_G128)

/* Active trellis codebooks (numeric wire IDs kept stable; unassigned slots
 * 3..7 and >=9 are rejected fail-closed and available for future reuse).
 * Non-trellis tiers set codebook = SIOQ_CB_NONE (0); TRELLIS_I8 requires POP25, CPT_I8, or CPT_FP8. */
typedef enum {
    SIOQ_CB_NONE                = 0,   /* Non-trellis tensors (no trellis codebook) */
    SIOQ_CB_CPT_I8              = 1,   /* v0.9.3: 2-mul top-5-bit sum 64B Gaussian INT8 LUT ([-120..+120]) */
    SIOQ_CB_CPT_FP8             = 2,   /* v0.9.3: 2-mul top-5-bit sum 64B Gaussian FP8 E4M3 LUT */
    /* 3..7: unassigned (available for future reuse) */
    SIOQ_CB_POP25               = 8    /* v0.9.0: Universal 25-level popcount(mix16(s) >> 8) - 12 in {-12..+12} (0.75-3.00 bpw) */
} sioq_codebook_t;

/* Quarter-step trellis rates (bpw * 4) */
typedef enum {
    SIOQ_RATE_075 = 3,   /* 0.75 bpw {0,1,1,1} ->   384 B/group (3  x 128B) (sub-1-bit POP25) */
    SIOQ_RATE_100 = 4,   /* 1.00 bpw {1,1,1,1} ->   512 B/group (4  x 128B) (1-bit POP25) */
    SIOQ_RATE_125 = 5,   /* 1.25 bpw {1,1,1,2} ->   640 B/group (5  x 128B) (1.25-bit POP25) */
    SIOQ_RATE_150 = 6,   /* 1.50 bpw {1,2,1,2} ->   768 B/group (6  x 128B) */
    SIOQ_RATE_175 = 7,   /* 1.75 bpw {1,2,2,2} ->   896 B/group (7  x 128B) */
    SIOQ_RATE_200 = 8,   /* 2.00 bpw {2,2,2,2} -> 1,024 B/group (8  x 128B) */
    SIOQ_RATE_225 = 9,   /* 2.25 bpw {2,2,2,3} -> 1,152 B/group (9  x 128B) */
    SIOQ_RATE_250 = 10,  /* 2.50 bpw {2,3,2,3} -> 1,280 B/group (10 x 128B) */
    SIOQ_RATE_275 = 11,  /* 2.75 bpw {2,3,3,3} -> 1,408 B/group (11 x 128B) */
    SIOQ_RATE_300 = 12,  /* 3.00 bpw {3,3,3,3} -> 1,536 B/group (12 x 128B) */
    SIOQ_RATE_325 = 13,  /* 3.25 bpw {3,3,3,4} -> 1,664 B/group (13 x 128B) */
    SIOQ_RATE_350 = 14,  /* 3.50 bpw {3,4,3,4} -> 1,792 B/group (14 x 128B) */
    SIOQ_RATE_400 = 16,  /* 4.00 bpw {4,4,4,4} -> 2,048 B/group (16 x 128B) */
    SIOQ_RATE_500 = 20   /* 5.00 bpw {5,5,5,5} -> 2,560 B/group (20 x 128B) */
} sioq_rate_q4_t;

/* Per-expert heterogeneous tier entry flags (sioq_expert_tier_entry_t.flags) */
#define SIOQ_EXPERT_FLAG_PAIR_MAJOR          (1u << 0)
/* bit 1: unassigned (available for future reuse) */
#define SIOQ_EXPERT_FLAG_DIRICHLET_FLOORED   (1u << 2)
#define SIOQ_EXPERT_FLAG_HOT_CONTIG          (1u << 3) /* Contiguous hot fast-tier prefix */

/* Fixed-size 32-byte per-expert descriptor stored in `aux` for SIOQ_TIER_MIXED_EXPERT_BANK */
typedef struct __attribute__((packed)) {
    uint32_t expert_id;            /* 0 .. num_experts - 1 */
    uint16_t sub_tier;             /* SIOQ_TIER_MXFP4, NVFP4, AFFINE_Q4_G64, HI4, TRELLIS_I8 */
    uint16_t rate_q4;              /* 0 for native/Family H; 3..20 for trellis tiers */
    uint16_t codebook;             /* sioq_codebook_t (NONE for non-trellis; POP25 for TRELLIS_I8) */
    uint16_t flags;                /* SIOQ_EXPERT_FLAG_* */
    uint32_t data_bytes;           /* byte size of this expert's code slice */
    uint64_t data_rel_off;         /* 128B-aligned byte offset relative to tensor data_offset */
    uint32_t scale_rel_off;        /* byte offset relative to tensor scale_offset */
    uint32_t scale_bytes;          /* byte size of this expert's scale slice */
} sioq_expert_tier_entry_t;

/* v0.9.7 CVQ W5: Fixed-size 16-byte per-128-neuron slab descriptor stored in `aux`
 * for SIOQ_TIER_SLAB_TRELLIS_I8 (19) (aux_bytes == (rows / 128) * 16). */
typedef struct __attribute__((packed)) {
    uint16_t rate_q4;              /* 8..16 (2.0..4.0 bpw; uniform inside 128-neuron slab, valid ring128 rate) */
    uint16_t codebook;             /* SIOQ_CB_CPT_I8, SIOQ_CB_CPT_FP8, or SIOQ_CB_POP25 */
    uint32_t data_bytes;           /* exact byte length of this 128-row slab */
    uint64_t data_rel_off;         /* 128B-aligned offset relative to desc.data_offset */
} sioq_slab_desc_t;                /* 16 bytes packed */

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(sioq_slab_desc_t) == 16u, "sioq_slab_desc_t must be 16 bytes");
#endif

/* Silicon-generation tile layout ABI (sioq_file_header_t.layout_abi) */
typedef enum {
    SIOQ_ABI_DEFAULT     = 0,  /* Default/implicit Apple M5 NAX (16 KiB aligned) */
    SIOQ_ABI_APPLE_NAX   = 1,  /* Apple M5 Pro/Max/Ultra Metal 4.1 NAX (g17+) */
    SIOQ_ABI_APPLE_MSIMD = 2,  /* Apple M1-M4 Metal 3.2 SIMD (g13-g15) */
    SIOQ_ABI_NV_SM12X    = 3,  /* NVIDIA Blackwell Workstation/Edge (DGX Spark sm_121, RTX Pro 6000 / 5090 sm_120) */
    SIOQ_ABI_AMD_GFX115X = 4,  /* AMD RDNA 3.5 WMMA (Strix Halo gfx1151) */
    SIOQ_ABI_NV_SM8X     = 5,  /* NVIDIA Ampere (sm_80, sm_86; INT8/BF16 Tensor Cores) */
    SIOQ_ABI_NV_SM70     = 6,  /* NVIDIA Volta FP16-only (V100 sm_70, HMMA.884 FP16) */
    SIOQ_ABI_NV_SM100    = 7,  /* NVIDIA Datacenter Blackwell (B200 / GB200 sm_100) */
    SIOQ_ABI_NV_SM90     = 8,  /* v0.9.0: NVIDIA Hopper WGMMA (H100 / H200 sm_90a, 4 KiB align) */
    SIOQ_ABI_AMD_CDNA3   = 9,  /* v0.9.0: AMD Instinct CDNA 3 MFMA (MI300X / MI325X gfx942, 4 KiB align) */
    SIOQ_ABI_AMD_CDNA4   = 10, /* v0.9.0: AMD Instinct CDNA 4 MXFP MFMA (MI350X / MI355X gfx950, 4 KiB align) */
    SIOQ_ABI_AMD_RDNA4   = 11, /* v0.9.0: AMD RDNA 4 Wave32 WMMA (gfx120x, 4 KiB align) */
    SIOQ_ABI_INTEL_XE2   = 12, /* v0.9.0: Intel Arc Battlemage / Workstation Xe2 DPAS (4 KiB align, 64 MiB staging on discrete) */
    SIOQ_ABI_NV_SM89     = 13, /* v0.9.4: NVIDIA Ada Lovelace (RTX 4090 / L40S sm_89, native FP8 Tensor Cores, 4 KiB align) */
    SIOQ_ABI_CANONICAL   = 16  /* v0.9.0: Portable unswizzled canonical row-major distribution ABI (4 KiB align) */
} sioq_layout_abi_t;

/* Default page alignment (bytes) for each silicon layout ABI */
static inline uint32_t sioq_abi_default_align(sioq_layout_abi_t abi) {
    switch (abi) {
        case SIOQ_ABI_DEFAULT:
        case SIOQ_ABI_APPLE_NAX:
        case SIOQ_ABI_APPLE_MSIMD:
            return 16384u;
        case SIOQ_ABI_NV_SM12X:
        case SIOQ_ABI_AMD_GFX115X:
        case SIOQ_ABI_NV_SM8X:
        case SIOQ_ABI_NV_SM70:
        case SIOQ_ABI_NV_SM100:
        case SIOQ_ABI_NV_SM90:
        case SIOQ_ABI_AMD_CDNA3:
        case SIOQ_ABI_AMD_CDNA4:
        case SIOQ_ABI_AMD_RDNA4:
        case SIOQ_ABI_INTEL_XE2:
        case SIOQ_ABI_NV_SM89:
        case SIOQ_ABI_CANONICAL:
            return 4096u;
        default:
            return 4096u;
    }
}

/* v0.8.0 embedded KV cache format identifiers (sioq_kv_profile_t) */
typedef enum {
    SIOQ_KV_FMT_NONE           = 0,
    SIOQ_KV_FMT_BF16           = 1,
    SIOQ_KV_FMT_FP16           = 2,
    SIOQ_KV_FMT_FP8_E4M3       = 3,
    SIOQ_KV_FMT_Q8_G32         = 4,
    SIOQ_KV_FMT_FP4_E4M3_BLK16 = 5,
    SIOQ_KV_FMT_FWHT128_FP4    = 6,
    SIOQ_KV_FMT_Q4_G32         = 7
} sioq_kv_fmt_t;

#define SIOQ_KV_PROFILE_FLAG_FWHT_ROTATED    (1u << 0) /* Post-RoPE FWHT-128 applied to Q at query & K on write */
#define SIOQ_KV_PROFILE_FLAG_SIDE_CONTIG_FP4 (1u << 1) /* Side-contiguous per-token FP4 scale layout */
#define SIOQ_KV_PROFILE_FLAG_ASYM_KV         (1u << 2) /* Asymmetric K/V formats (global_k_fmt != global_v_fmt) */
#define SIOQ_KV_PROFILE_FLAG_SPARSE_INDEXED  (1u << 3) /* Sparse indexer / block-selection compatible KV */
#define SIOQ_KV_PROFILE_FLAG_DAMP_STATE      (1u << 4) /* v0.9.3: Decay-aware Q8/Q6/Q4 recurrent state quantization (DAMP) */

/* Fixed-size 16-byte KV profile embedded in sioq_file_header_t.reserved[0..15] (bytes 184..199)
 * when SIOQ_HDR_FLAG_HAS_KV_PROFILE is set. Bytes 200..255 (reserved[16..71], 56 B) remain zeroed. */
typedef struct __attribute__((packed)) {
    uint8_t  global_k_fmt;         /* sioq_kv_fmt_t for global attention K */
    uint8_t  global_v_fmt;         /* sioq_kv_fmt_t for global attention V */
    uint8_t  swa_kv_fmt;           /* sioq_kv_fmt_t for sliding-window / local attention KV */
    uint8_t  flags;                /* SIOQ_KV_PROFILE_FLAG_* */
    uint32_t auto_q8_ctx_thr;      /* Context threshold (tokens) for auto-Q8 KV switch (0 = unset) */
    uint32_t swa_window;           /* Sliding-window length in tokens (0 = full attention) */
    uint32_t profile_crc32c;       /* CRC32C over bytes 0..11 of sioq_kv_profile_t */
} sioq_kv_profile_t;

/* Fixed-size 256-byte container header (shard 0 carries index; shards 1..N carry payloads) */
typedef struct __attribute__((packed)) {
    uint64_t magic;
    uint16_t version_major;
    uint16_t version_minor;
    uint32_t header_bytes;
    uint32_t profile;              /* sioq_profile_t */
    uint32_t shard_index;          /* 0 .. shard_count - 1 */
    uint32_t shard_count;
    uint32_t tensor_count;         /* total tensors across all shards (in shard 0) */
    uint64_t max_shard_bytes;      /* <= target runtime max buffer mapping size */
    uint64_t tensor_table_offset;  /* byte offset of sioq_tensor_desc_t array */
    uint64_t payload_offset;       /* page-aligned start of payload in this shard */
    uint64_t payload_bytes;        /* total payload bytes in this shard */
    uint32_t flags;                /* SIOQ_HDR_FLAG_* */
    uint32_t header_crc32;         /* CRC32C over header with this field zeroed */
    uint8_t  source_sha256[32];    /* optional source checkpoint SHA-256 (0 if unset) */
    uint8_t  weights_sha256[32];   /* provenance-independent weights identity SHA-256 (0 if unset) */
    uint8_t  drafter_target_sha256[32]; /* companion drafter binding (target source_sha256 or weights_sha256) */
    uint32_t layout_abi;           /* sioq_layout_abi_t */
    uint32_t payload_align_bytes;  /* 0 -> sioq_abi_default_align(layout_abi); or 64 / 4096 / 16384 */
    uint16_t tile_m;               /* native tile M */
    uint16_t tile_n;               /* native tile N */
    uint16_t tile_k;               /* native tile K */
    uint16_t abi_flags;            /* silicon-ABI flags */
    /* reserved[0..15] (bytes 184..199): sioq_kv_profile_t when SIOQ_HDR_FLAG_HAS_KV_PROFILE is set.
     * reserved[16..71] (bytes 200..255, 56 B): zero-filled and reserved for future versions. */
    uint8_t  reserved[72];
} sioq_file_header_t;

/* Fixed-size 256-byte tensor descriptor */
typedef struct __attribute__((packed)) {
    char     name[SIOQ_MAX_NAME_LEN];
    uint32_t shard_index;          /* which shard file holds payload */
    uint32_t tier;                 /* sioq_tier_t */
    uint32_t act_mode;             /* sioq_act_mode_t */
    uint32_t rotation;             /* sioq_rotation_t */
    uint32_t scale_mode;           /* sioq_scale_mode_t */
    uint32_t codebook;             /* sioq_codebook_t */
    uint16_t rate_q4;              /* sioq_rate_q4_t or bits*4 */
    uint16_t state_bits;           /* 12, 16, 24, or 32 for trellis, 0 otherwise */
    uint32_t rows;                 /* N (output channels) or expert_count * N */
    uint32_t cols;                 /* K (input channels) */
    uint32_t num_experts;          /* 1 for dense, E for stacked MoE bank */
    uint32_t split_k_groups;       /* TF_SK (default 4) */
    uint64_t data_offset;          /* 16 KiB-aligned offset within shard_index */
    uint64_t data_bytes;           /* payload bytes (codes) */
    uint64_t scale_offset;         /* 16 KiB-aligned offset for scales (0 if none) */
    uint64_t scale_bytes;
    uint64_t aux_offset;           /* rotation seeds / exceptions / row offsets */
    uint64_t aux_bytes;
    uint64_t rot_seed_left;        /* deterministic PRNG seed for D_L signs */
    uint64_t rot_seed_right;       /* deterministic PRNG seed for D_R signs */
    uint32_t payload_crc32;        /* CRC32C of data + scale + aux */
    /* reserved[0]=tensor_flags; [1]=rot_in_log2 (0..12), [2]=rot_out_log2 (0..7),
     * [3..7]=reserved (0);
     * v0.8.0+ (only when tier == SIOQ_TIER_AUX_BLOB; NEVER overwrite [0..7]):
     * [8]=aux_subtype (sioq_aux_subtype_t), [9]=aux_version, [10]=aux_flags (bit0=required),
     * [11]=ple_encoding (sioq_ple_enc_t for PLE_TABLE), [12..15]=0 */
    uint8_t  reserved[16];         /* Pads descriptor to exact 256 bytes */
} sioq_tensor_desc_t;

typedef enum {
    SIOQ_OK               = 0,
    SIOQ_ERR_INVALID_ARG  = -1,
    SIOQ_ERR_IO           = -2,
    SIOQ_ERR_BAD_MAGIC    = -3,
    SIOQ_ERR_BAD_CRC      = -4,
    SIOQ_ERR_OOM          = -5,
    SIOQ_ERR_SHARD_LIMIT  = -6,
    SIOQ_ERR_OVERFLOW     = -7,
    SIOQ_ERR_NOT_FOUND    = -8,
    SIOQ_ERR_UNSUPPORTED  = -9,
    SIOQ_ERR_KEY_MISMATCH = -10
} sioq_status_t;

/* Writer & Reader handles */
typedef struct sioq_writer sioq_writer_t;
typedef struct sioq_reader sioq_reader_t;

/* Utility: CRC32C (Castagnoli) */
uint32_t sioq_crc32c(const void *data, size_t len, uint32_t init_crc);

/* Utility: clean-room standalone FIPS 180-4 SHA-256 */
void sioq_sha256(const void *data, size_t len, uint8_t out_digest[32]);

/* Utility: group bytes for a 32x128 ring128 super-group at quarter-step rate */
size_t sioq_ring128_group_bytes(sioq_rate_q4_t rate_q4);

/* Utility: returns true if a sub-tier is a fast 4-bit hot-expert tier eligible for
 * contiguous hot-first clustering (MXFP4, NVFP4, AFFINE_Q4_G64, HI4, or HSQ4). */
static inline bool sioq_tier_is_hot_fast(uint16_t sub_tier) {
    return sub_tier == (uint16_t)SIOQ_TIER_MXFP4 ||
           sub_tier == (uint16_t)SIOQ_TIER_NVFP4 ||
           sub_tier == (uint16_t)SIOQ_TIER_AFFINE_Q4_G64 ||
           sub_tier == (uint16_t)SIOQ_TIER_HI4 ||
           sub_tier == (uint16_t)SIOQ_TIER_HSQ4;
}

/* Utility: returns true if a tier enum ID is active (rejects unassigned/freed slots fail-closed). */
static inline bool sioq_tier_supported_by_version(uint32_t tier, uint16_t max_version_major) {
    switch (tier) {
        case SIOQ_TIER_NATIVE_BF16:
        case SIOQ_TIER_NATIVE_FP16:
        case SIOQ_TIER_NATIVE_FP32:
        case SIOQ_TIER_FP8_E4M3:
        case SIOQ_TIER_MXFP4:
        case SIOQ_TIER_NVFP4:
        case SIOQ_TIER_TRELLIS_I8:
        case SIOQ_TIER_ENGRAM_TANS_FP8:
        case SIOQ_TIER_I8_HEAD:
        case SIOQ_TIER_DRAFT_MXFP4:
        case SIOQ_TIER_MIXED_EXPERT_BANK:
        case SIOQ_TIER_FP4_HEAD:
        case SIOQ_TIER_HI8:
        case SIOQ_TIER_FP6_E2M3:
        case SIOQ_TIER_AFFINE_Q4_G64:
        case SIOQ_TIER_AFFINE_Q6_G64:
            return true;
        case SIOQ_TIER_HI6:
        case SIOQ_TIER_HI4:
        case SIOQ_TIER_AUX_BLOB:
            return max_version_major > SIOQ_VERSION_MAJOR_V7;
        case SIOQ_TIER_PRQ_I8:
        case SIOQ_TIER_PRQ_FP4:
        case SIOQ_TIER_L0_BF16_TOP3:
        case SIOQ_TIER_FP6_E3M2:
        case SIOQ_TIER_AFFINE_Q8_G64:
        case SIOQ_TIER_HSQ4:
        case SIOQ_TIER_SLAB_TRELLIS_I8:
            return max_version_major >= SIOQ_VERSION_MAJOR_V9;
        default:
            return false;
    }
}

/* Utility: minor-version-aware tier gate (v0.9.6 readers fail closed on v0.9.7 tier 19). */
static inline bool sioq_tier_supported_by_version_minor(uint32_t tier,
                                                        uint16_t max_version_major,
                                                        uint16_t max_version_minor) {
    if (!sioq_tier_supported_by_version(tier, max_version_major)) return false;
    if (tier == (uint32_t)SIOQ_TIER_SLAB_TRELLIS_I8 &&
        max_version_major == SIOQ_VERSION_MAJOR_V9 &&
        max_version_minor < 7u) {
        return false;
    }
    return true;
}

/* Utility: returns true if a codebook ID is active for trellis tiers (POP25, CPT_I8, CPT_FP8). */
static inline bool sioq_codebook_is_trellis(uint32_t cb) {
    return cb == (uint32_t)SIOQ_CB_POP25 ||
           cb == (uint32_t)SIOQ_CB_CPT_I8 ||
           cb == (uint32_t)SIOQ_CB_CPT_FP8;
}

/* Utility: returns true if a codebook ID is active (NONE, POP25, CPT_I8, or CPT_FP8). */
static inline bool sioq_codebook_is_valid(uint32_t cb) {
    return cb == (uint32_t)SIOQ_CB_NONE || sioq_codebook_is_trellis(cb);
}

/* Utility: returns true if an activation mode ID is active (0..3; rejects >3 fail-closed). */
static inline bool sioq_act_mode_is_valid(uint32_t act_mode) {
    return act_mode <= SIOQ_ACT_MODE_MAX;
}

/* Utility: returns true if a scale mode ID is active (0..17; rejects >17 fail-closed). */
static inline bool sioq_scale_mode_is_valid(uint32_t sm) {
    return sm <= SIOQ_SCALE_MAX;
}

/* Utility: compute CRC32C over the 12 payload bytes of sioq_kv_profile_t. */
static inline uint32_t sioq_kv_profile_compute_crc(const sioq_kv_profile_t *p) {
    if (!p) return 0u;
    return sioq_crc32c(p, 12u, 0u);
}

/* Utility: validate sioq_kv_profile_t format enums and embedded CRC32C. */
static inline bool sioq_kv_profile_validate(const sioq_kv_profile_t *p) {
    if (!p) return false;
    if (p->global_k_fmt > (uint8_t)SIOQ_KV_FMT_Q4_G32 ||
        p->global_v_fmt > (uint8_t)SIOQ_KV_FMT_Q4_G32 ||
        p->swa_kv_fmt > (uint8_t)SIOQ_KV_FMT_Q4_G32) {
        return false;
    }
    return p->profile_crc32c == sioq_kv_profile_compute_crc(p);
}

/* Utility: verify that hot fast-tier experts occupy a contiguous payload prefix [0 .. max_hot_end)
 * before cold experts, with bijective expert_id == i, overflow-safe bounds, and pairwise non-overlap.
 * Returns true if split is valid and writes hot expert count to *out_hot_count. */
static inline bool sioq_mixed_bank_check_hot_cold_split(
    const sioq_expert_tier_entry_t *entries,
    uint32_t num_experts,
    uint32_t *out_hot_count) {
    if (!entries || num_experts == 0u) {
        if (out_hot_count) *out_hot_count = 0u;
        return false;
    }
    bool has_explicit_hot_flag = false;
    for (uint32_t i = 0u; i < num_experts; ++i) {
        if ((entries[i].flags & SIOQ_EXPERT_FLAG_HOT_CONTIG) != 0u) {
            has_explicit_hot_flag = true;
            break;
        }
    }
    uint32_t hot_count = 0u;
    uint64_t min_hot_off = ~0ULL;
    uint64_t max_hot_end = 0ULL;
    uint64_t sum_hot_bytes = 0ULL;
    uint64_t min_cold_off = ~0ULL;
    for (uint32_t i = 0u; i < num_experts; ++i) {
        if (entries[i].expert_id != i) {
            if (out_hot_count) *out_hot_count = 0u;
            return false;
        }
        const uint64_t off_i = entries[i].data_rel_off;
        const uint64_t len_i = (uint64_t)entries[i].data_bytes;
        if (len_i > (~0ULL) - off_i) {
            if (out_hot_count) *out_hot_count = 0u;
            return false;
        }
        const uint64_t end_i = off_i + len_i;
        for (uint32_t j = 0u; j < i; ++j) {
            const uint64_t off_j = entries[j].data_rel_off;
            const uint64_t end_j = off_j + (uint64_t)entries[j].data_bytes;
            if (off_i < end_j && off_j < end_i) {
                if (out_hot_count) *out_hot_count = 0u;
                return false;
            }
        }
        const bool is_hot = has_explicit_hot_flag
            ? (sioq_tier_is_hot_fast(entries[i].sub_tier) &&
               ((entries[i].flags & SIOQ_EXPERT_FLAG_HOT_CONTIG) != 0u))
            : sioq_tier_is_hot_fast(entries[i].sub_tier);
        if (is_hot) {
            hot_count++;
            if (off_i < min_hot_off) min_hot_off = off_i;
            if (end_i > max_hot_end) max_hot_end = end_i;
            if (len_i > (~0ULL) - sum_hot_bytes) {
                if (out_hot_count) *out_hot_count = 0u;
                return false;
            }
            sum_hot_bytes += len_i;
        } else {
            if (off_i < min_cold_off) min_cold_off = off_i;
        }
    }
    if (out_hot_count) *out_hot_count = hot_count;
    if (hot_count == 0u) return true;
    return (min_hot_off == 0ULL &&
            sum_hot_bytes == max_hot_end &&
            (min_cold_off == ~0ULL || max_hot_end <= min_cold_off));
}

/* Utility (v0.6.2 N5, generalized v0.8.0): verify a hot-clustered fast-tier bank where every
 * expert satisfies sioq_tier_is_hot_fast(sub_tier), expert_id == i, ranges are pairwise
 * non-overlapping & overflow-safe, and hot-flagged experts (SIOQ_EXPERT_FLAG_HOT_CONTIG)
 * occupy a strictly contiguous prefix [0 .. max_hot_end) ahead of all non-hot experts. */
static inline bool sioq_l0_check_hot_cluster(
    const sioq_expert_tier_entry_t *entries,
    uint32_t num_experts,
    uint32_t *out_hot_count) {
    if (!entries || num_experts == 0u) {
        if (out_hot_count) *out_hot_count = 0u;
        return false;
    }
    uint32_t hot_count = 0u;
    uint64_t min_hot_off = ~0ULL;
    uint64_t max_hot_end = 0ULL;
    uint64_t sum_hot_bytes = 0ULL;
    uint64_t min_cold_off = ~0ULL;
    for (uint32_t i = 0u; i < num_experts; ++i) {
        if (entries[i].expert_id != i ||
            !sioq_tier_is_hot_fast(entries[i].sub_tier)) {
            if (out_hot_count) *out_hot_count = 0u;
            return false;
        }
        const uint64_t off_i = entries[i].data_rel_off;
        const uint64_t len_i = (uint64_t)entries[i].data_bytes;
        if (len_i > (~0ULL) - off_i) {
            if (out_hot_count) *out_hot_count = 0u;
            return false;
        }
        const uint64_t end_i = off_i + len_i;
        for (uint32_t j = 0u; j < i; ++j) {
            const uint64_t off_j = entries[j].data_rel_off;
            const uint64_t end_j = off_j + (uint64_t)entries[j].data_bytes;
            if (off_i < end_j && off_j < end_i) {
                if (out_hot_count) *out_hot_count = 0u;
                return false;
            }
        }
        if ((entries[i].flags & SIOQ_EXPERT_FLAG_HOT_CONTIG) != 0u) {
            hot_count++;
            if (off_i < min_hot_off) min_hot_off = off_i;
            if (end_i > max_hot_end) max_hot_end = end_i;
            if (len_i > (~0ULL) - sum_hot_bytes) {
                if (out_hot_count) *out_hot_count = 0u;
                return false;
            }
            sum_hot_bytes += len_i;
        } else {
            if (off_i < min_cold_off) min_cold_off = off_i;
        }
    }
    if (out_hot_count) *out_hot_count = hot_count;
    if (hot_count == 0u) return true;
    return (min_hot_off == 0ULL &&
            sum_hot_bytes == max_hot_end &&
            (min_cold_off == ~0ULL || max_hot_end <= min_cold_off));
}

/* Utility: align value up to alignment (power of 2), saturating on near-UINT64_MAX wrap */
static inline uint64_t sioq_align_up(uint64_t v, uint64_t align) {
    if (align <= 1ULL) return v;
    const uint64_t mask = align - 1ULL;
    if (v > (~0ULL) - mask) return ~0ULL;
    return (v + mask) & ~mask;
}

/* Multi-shard writer API: writes <dir>/model-00000.sioq, model-00001.sioq, ... */
sioq_status_t sioq_writer_open(const char *dir_path,
                               sioq_profile_t profile,
                               uint64_t max_shard_bytes,
                               sioq_writer_t **out_writer);

/* Set SIOQ v0.6 header flags (SIOQ_HDR_FLAG_*) before sioq_writer_finalize(). */
sioq_status_t sioq_writer_set_flags(sioq_writer_t *w, uint32_t flags);

/* Set optional v0.6.2 32-byte source checkpoint SHA-256 before sioq_writer_finalize(). */
sioq_status_t sioq_writer_set_source_sha256(sioq_writer_t *w, const uint8_t sha256[32]);

/* Set optional v0.6.3 provenance-independent weights SHA-256 and drafter target SHA-256. */
sioq_status_t sioq_writer_set_weights_sha256(sioq_writer_t *w, const uint8_t sha256[32]);
sioq_status_t sioq_writer_set_drafter_target_sha256(sioq_writer_t *w, const uint8_t sha256[32]);

/* v0.8.0: Set embedded 16-byte KV cache profile (header bytes 184..199, sets SIOQ_HDR_FLAG_HAS_KV_PROFILE).
 * Pass NULL to clear. Computes profile_crc32c automatically. */
sioq_status_t sioq_writer_set_kv_profile(sioq_writer_t *w, const sioq_kv_profile_t *profile);

/* v0.8.0 auxiliary blob metadata helpers (stored strictly in reserved[8..10]; never touches [0..7]) */
static inline void sioq_desc_set_aux_meta(sioq_tensor_desc_t *d,
                                          uint8_t aux_subtype,
                                          uint8_t aux_version,
                                          uint8_t aux_flags) {
    if (!d) return;
    d->reserved[8]  = aux_subtype;
    d->reserved[9]  = aux_version;
    d->reserved[10] = aux_flags;
}

static inline uint8_t sioq_desc_aux_subtype(const sioq_tensor_desc_t *d) {
    return d ? d->reserved[8] : 0u;
}

static inline uint8_t sioq_desc_aux_version(const sioq_tensor_desc_t *d) {
    return d ? d->reserved[9] : 0u;
}

static inline uint8_t sioq_desc_aux_flags(const sioq_tensor_desc_t *d) {
    return d ? d->reserved[10] : 0u;
}

static inline bool sioq_desc_aux_is_required(const sioq_tensor_desc_t *d) {
    return d && ((d->reserved[10] & SIOQ_AUX_FLAG_REQUIRED) != 0u);
}

/* v0.9.1 PLE encoding metadata helpers (stored in reserved[11] for SIOQ_AUX_SUBTYPE_PLE_TABLE) */
static inline void sioq_desc_set_ple_enc(sioq_tensor_desc_t *d, sioq_ple_enc_t enc) {
    if (!d) return;
    d->reserved[11] = (uint8_t)enc;
}

static inline sioq_ple_enc_t sioq_desc_ple_enc(const sioq_tensor_desc_t *d) {
    return d ? (sioq_ple_enc_t)d->reserved[11] : SIOQ_PLE_ENC_BF16;
}

/* Wide-FWHT rotation block metadata helpers (stored in reserved[1..2]) */
static inline void sioq_desc_set_rot_blocks(sioq_tensor_desc_t *d,
                                            uint8_t rot_in_log2,
                                            uint8_t rot_out_log2) {
    if (!d) return;
    d->reserved[1] = rot_in_log2;
    d->reserved[2] = rot_out_log2;
}

static inline uint32_t sioq_desc_rot_in_block(const sioq_tensor_desc_t *d) {
    if (!d || d->reserved[1] > 12u) return 1u;
    return 1u << d->reserved[1];
}

static inline uint32_t sioq_desc_rot_out_block(const sioq_tensor_desc_t *d) {
    if (!d || d->reserved[2] > 7u) return 1u;
    return 1u << d->reserved[2];
}

/* Optionally write legacy v0.5 ("SIOQ0000"), v0.6, or v0.7 ("SIOQ0001") header instead of default v0.8. */
sioq_status_t sioq_writer_set_version(sioq_writer_t *w, uint16_t version_major);

/* v0.7.0: Set target silicon layout ABI & payload alignment (0 -> sioq_abi_default_align(abi)).
 * Must be called before adding any tensors. */
sioq_status_t sioq_writer_set_layout_abi(sioq_writer_t *w,
                                         sioq_layout_abi_t layout_abi,
                                         uint32_t payload_align_bytes);

/* v0.7.0: Optionally override native tile geometry and ABI flags in file header. */
sioq_status_t sioq_writer_set_tile_geometry(sioq_writer_t *w,
                                            uint16_t tile_m,
                                            uint16_t tile_n,
                                            uint16_t tile_k,
                                            uint16_t abi_flags);

sioq_status_t sioq_writer_add_tensor(sioq_writer_t *w,
                                     const sioq_tensor_desc_t *desc_template,
                                     const void *data, size_t data_bytes,
                                     const void *scales, size_t scale_bytes,
                                     const void *aux, size_t aux_bytes);

sioq_status_t sioq_writer_finalize(sioq_writer_t *w);
void          sioq_writer_close(sioq_writer_t *w);

/* Zero-copy mmap multi-shard reader API (accepts v0.5, v0.6, v0.7, and v0.8 containers) */
sioq_status_t sioq_reader_open(const char *dir_path, sioq_reader_t **out_reader);
/* v0.8.0: Capability-scoped reader open (enforces fail-closed tier/aux checks for older readers
 * or custom aux subtype support masks; max_version_major=0 defaults to SIOQ_VERSION_MAJOR). */
sioq_status_t sioq_reader_open_ex(const char *dir_path,
                                  uint16_t max_version_major,
                                  uint32_t known_aux_subtype_mask,
                                  sioq_reader_t **out_reader);
uint16_t      sioq_reader_version_major(const sioq_reader_t *r);
uint16_t      sioq_reader_version_minor(const sioq_reader_t *r);
uint32_t      sioq_reader_flags(const sioq_reader_t *r);
uint16_t      sioq_reader_abi_flags(const sioq_reader_t *r);
sioq_layout_abi_t sioq_reader_layout_abi(const sioq_reader_t *r);
uint32_t      sioq_reader_payload_align(const sioq_reader_t *r);
/* v0.8.0: Copies embedded 16-byte KV profile to out_profile; returns true if present & valid. */
bool          sioq_reader_kv_profile(const sioq_reader_t *r, sioq_kv_profile_t *out_profile);
/* v0.7.0: Return raw mmap base pointer and byte size of shard_idx for GPU host-register binding
 * (e.g., cudaHostRegisterMapped / hipHostRegisterMapped / MTLDevice newBufferWithBytesNoCopy). */
sioq_status_t sioq_reader_shard_mapping(const sioq_reader_t *r,
                                        uint32_t shard_idx,
                                        const void **out_base,
                                        uint64_t *out_size);
/* Copies 32-byte source SHA-256 to out_sha256; returns true if non-zero (present). */
bool          sioq_reader_source_sha256(const sioq_reader_t *r, uint8_t out_sha256[32]);
/* v0.6.3: provenance-independent weights_sha256 & drafter pairing check */
bool          sioq_reader_weights_sha256(const sioq_reader_t *r, uint8_t out_sha256[32]);
bool          sioq_reader_drafter_target_sha256(const sioq_reader_t *r, uint8_t out_sha256[32]);
/* Returns true if drafter binds to target (matching either target's source_sha256 for generic
 * base-model pairing, or target's weights_sha256 for pinned quantized-target pairing). */
bool          sioq_drafter_matches_target(const sioq_reader_t *drafter, const sioq_reader_t *target);
uint32_t      sioq_reader_tensor_count(const sioq_reader_t *r);
uint32_t      sioq_reader_shard_count(const sioq_reader_t *r);
sioq_profile_t sioq_reader_profile(const sioq_reader_t *r);
const sioq_tensor_desc_t *sioq_reader_tensor_at(const sioq_reader_t *r, uint32_t idx);
const sioq_tensor_desc_t *sioq_reader_find_tensor(const sioq_reader_t *r, const char *name);

/* Returns zero-copy mmap pointers into the aligned shard buffer */
sioq_status_t sioq_reader_tensor_views(const sioq_reader_t *r,
                                       const sioq_tensor_desc_t *desc,
                                       const void **out_data,
                                       const void **out_scales,
                                       const void **out_aux);

/* Verifies CRC32C of all tensors in the container */
sioq_status_t sioq_reader_verify_all(const sioq_reader_t *r);

/* v0.9.0: Library-computed deterministic logical identity digest ("SIOQ-WEIGHTS-V9\0").
 * Hashes lexicographically sorted weight descriptors + canonical quantized payloads +
 * REQUIRED auxiliary blobs, excluding layout_abi, offsets, and alignment padding.
 * Invariant across lossless sioq_repack_abi(). */
sioq_status_t sioq_compute_weights_sha256(const sioq_reader_t *r, uint8_t out_sha256[32]);

/* v0.9.6: Bijective FP6 3-byte packed <-> row-planar 4+2 split-plane ([lo4 (cols/2) | hi2 (cols/4)]) */
sioq_status_t sioq_fp6_pack_split_4_2(const uint8_t *src_packed_3b,
                                      uint32_t rows,
                                      uint32_t cols,
                                      uint8_t *dst_split_4_2);

sioq_status_t sioq_fp6_unpack_split_4_2(const uint8_t *src_split_4_2,
                                        uint32_t rows,
                                        uint32_t cols,
                                        uint8_t *dst_packed_3b);

/* v0.9.0 / v0.9.6: Single-pass lossless tile/ABI repack (zero re-quantization).
 * Preserves and cryptographically verifies canonical logical weights_sha256,
 * source_sha256, drafter_target_sha256, and kv_profile. Enforces AMD CDNA 3
 * FP8 E4M3FN -> E4M3FNUZ NaN scrub & exact scale re-bias guard automatically,
 * and bijective FP6 4+2 split-plane permutation on sm12x/sm100. */
sioq_status_t sioq_repack_abi(const char *src_dir,
                              const char *dst_dir,
                              sioq_layout_abi_t dst_abi,
                              uint32_t dst_align_bytes,
                              uint64_t max_shard_bytes);

void          sioq_reader_close(sioq_reader_t *r);

/* v0.9.1: Scale-Only Calibration Sidecar Overlay ("SIOQSC01", .sioq-scales) API */
bool          sioq_scale_buffer_is_finite(sioq_scale_dtype_t dtype,
                                          const void *buf,
                                          size_t bytes);

sioq_status_t sioq_scale_overlay_write(const char *path,
                                       const uint8_t target_weights_sha256[32],
                                       const uint8_t target_source_sha256[32],
                                       uint32_t flags,
                                       const sioq_scale_overlay_patch_t *patches,
                                       uint32_t patch_count);

sioq_status_t sioq_scale_overlay_open(const char *path,
                                      sioq_scale_overlay_t **out_overlay);

uint32_t      sioq_scale_overlay_entry_count(const sioq_scale_overlay_t *ov);
const sioq_scale_overlay_entry_t *sioq_scale_overlay_entry_at(const sioq_scale_overlay_t *ov,
                                                              uint32_t idx);
const sioq_scale_overlay_entry_t *sioq_scale_overlay_find(const sioq_scale_overlay_t *ov,
                                                          const char *name);
bool          sioq_scale_overlay_target_weights_sha256(const sioq_scale_overlay_t *ov,
                                                       uint8_t out_sha256[32]);

/* Fail-closed verification of overlay against base container:
 * checks weights_sha256 (and optional source_sha256), base CRC32C integrity,
 * tensor existence, non-AUX tier/scale_mode/scale_bytes match, optional base-scale CRC,
 * and strict finiteness of replacement scales (including HI4 leading FP16 super-scales). */
sioq_status_t sioq_scale_overlay_validate_against(const sioq_scale_overlay_t *ov,
                                                  const sioq_reader_t *base);

/* Zero-copy mmap view with scale-only overlay substitution (leaves data & aux untouched). */
sioq_status_t sioq_reader_tensor_views_healed(const sioq_reader_t *r,
                                              const sioq_scale_overlay_t *ov,
                                              const sioq_tensor_desc_t *desc,
                                              const void **out_data,
                                              const void **out_scales,
                                              const void **out_aux);

void          sioq_scale_overlay_close(sioq_scale_overlay_t *ov);

/* =========================================================================
 * SiOQ v0.9.2 Hot-Expert Companion ("SIOQHI01") & Sensitivity Aux ("SIQSENS1")
 * -------------------------------------------------------------------------
 * Canonical wire spec for SiOQ-DynaMoE adaptive runtime MoE precision.
 * Universal 65,536-byte alignment satisfies 4 KiB (CUDA/HIP), 16 KiB (Apple
 * Silicon), and 64 KiB (ARM64 large-page) VM boundaries simultaneously.
 * ========================================================================= */
#define SIOQ_HI_COMPANION_MAGIC           0x31304948514F4953ULL /* "SIOQHI01" LE */
#define SIOQ_HI_HEADER_VERSION            1u
#define SIOQ_HI_ALIGN_UNIVERSAL           65536u

typedef enum {
    SIOQ_HI_KIND_FULL_REPLACE     = 0, /* Full replacement expert weights (FP6_E2M3, HI8) */
    SIOQ_HI_KIND_REFINEMENT_PLANE = 1, /* Additive nested bit-plane (E2M1+2b->E2M3, HI4+2b->HI6, HI4+4b->HI8) */
    SIOQ_HI_KIND_NEURON_SUBSLAB   = 2, /* Sensitivity-permuted top sub_n_cols <= moe_inter_dim outlier slab */
    SIOQ_HI_KIND_RM13_HALFBIT     = 3  /* v0.9.3: Any-rate +0.50 bpw RM(1,3) [8,4] residual refinement plane */
} sioq_hi_kind_t;

#define SIOQ_HI_KIND_MAX                  ((uint16_t)SIOQ_HI_KIND_RM13_HALFBIT)

#define SIOQ_HI_FLAG_SEALED               (1u << 0) /* Written LAST after fsync + atomic rename; REQUIRED */
#define SIOQ_HI_FLAG_SCALE_SHARED         (1u << 1) /* Refinement plane reuses cold base block scales */
#define SIOQ_HI_FLAG_DOWN_SPLIT_ALIGNED   (1u << 2) /* dn_bytes starts on page boundary inside expert_stride */
#define SIOQ_HI_FLAG_HAS_LAYER_MAP        (1u << 3) /* int32_t[num_model_layers] -> moe_idx (-1=dense) */
#define SIOQ_HI_FLAG_HAS_EXPERT_CRC32     (1u << 4) /* uint32_t crc32c[num_moe_layers * num_experts] table */

/* Fixed-size 256-byte header at offset 0 of .sioq-hi companion file */
typedef struct __attribute__((packed)) {
    uint64_t magic;                     /* SIOQ_HI_COMPANION_MAGIC ("SIOQHI01") */
    uint16_t version_major;             /* SIOQ_HI_HEADER_VERSION (1) */
    uint16_t version_minor;             /* 0 */
    uint32_t header_bytes;              /* 256 */
    uint32_t layout_abi;                /* sioq_layout_abi_t (MUST match active silicon ABI) */
    uint32_t payload_align_bytes;       /* >= 65536 (power of 2) */
    uint32_t cold_tier;                 /* Expected cold sioq_tier_t (REQUIRED for REFINEMENT_PLANE) */
    uint32_t hot_tier;                  /* Target hot sioq_tier_t */
    uint16_t companion_kind;            /* sioq_hi_kind_t (0..2) */
    uint16_t scale_mode;                /* sioq_scale_mode_t */
    uint16_t rotation;                  /* sioq_rotation_t */
    uint16_t group_size;                /* Quantization group size (16, 32, 64, 128) */
    uint32_t flags;                     /* SIOQ_HI_FLAG_* (MUST include SIOQ_HI_FLAG_SEALED) */
    uint32_t num_model_layers;          /* Total transformer layers L (incl. dense layers) */
    uint32_t num_moe_layers;            /* Count of MoE layers in payload (<= L) */
    uint32_t first_moe_layer;           /* Fast path when MoE layers are contiguous */
    uint32_t num_experts;               /* Routed experts per MoE layer E (supports E > 256) */
    uint32_t hidden_dim;                /* D */
    uint32_t moe_inter_dim;             /* Full expert intermediate width W */
    uint32_t sub_n_cols;                /* Promoted neuron cols (== W for full; < W for NEURON_SUBSLAB) */
    uint32_t rot_seed_crc32;            /* CRC32C over base [num_moe_layers] (rot_up_seed, rot_dn_seed) */
    uint32_t _pad0;                     /* Zero-filled -> aligns subsequent uint64_t fields to 8 B */
    uint64_t file_bytes;                /* Exact expected total file size (truncation guard) */
    uint64_t payload_offset;            /* Multiple of payload_align_bytes */
    uint64_t up_bytes;                  /* Packed gate+up bytes per expert record */
    uint64_t dn_bytes;                  /* Packed down bytes per expert record */
    uint64_t expert_stride;             /* Multiple of payload_align_bytes (>= up_bytes + dn_bytes) */
    uint64_t layer_map_offset;          /* Optional int32_t[L] offset (0 if contiguous) */
    uint64_t expert_crc_offset;         /* Optional uint32_t[num_moe_layers * E] CRC32C table offset */
    uint8_t  target_weights_sha256[32]; /* REQUIRED non-zero logical pin to base weights_sha256 */
    uint32_t header_crc32;              /* REQUIRED CRC32C over 256 B with this field zeroed */
    uint8_t  reserved[84];              /* Zero-filled -> exact 256 bytes */
} sioq_hi_companion_header_t;

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(sioq_hi_companion_header_t) == 256u, "sioq_hi_companion_header_t must be 256 bytes");
#endif

/* Optional AUX_BLOB subtype 3 ("SIQSENS1", 64-byte header + [L] FP32 layer_psi + [L][E] FP32 sens) */
#define SIOQ_SENS_MAGIC                   0x31534E4553514953ULL /* "SIQSENS1" LE */
#define SIOQ_SENS_HEADER_VERSION          1u
#define SIOQ_SENS_METRIC_EB_HESSIAN       1u /* Empirical-Bayes conditional Hessian * layer_psi */
#define SIOQ_SENS_METRIC_LAYER_ONLY       2u /* Layer-only propagation gain lambda_l */

typedef struct __attribute__((packed)) {
    uint64_t magic;                     /* SIOQ_SENS_MAGIC ("SIQSENS1") */
    uint32_t version;                   /* SIOQ_SENS_HEADER_VERSION (1) */
    uint32_t metric_id;                 /* SIOQ_SENS_METRIC_* */
    uint32_t num_model_layers;          /* L */
    uint32_t num_experts;               /* E */
    uint32_t cold_tier;                 /* sioq_tier_t */
    uint32_t hot_tier;                  /* sioq_tier_t */
    float    shrinkage_kappa;           /* Empirical-Bayes kappa (finite >= 0) */
    uint32_t flags;                     /* reserved (0) */
    uint64_t data_offset;               /* >= 64, 64B-aligned */
    uint32_t header_crc32;              /* CRC32C over 64 B with this field zeroed */
    uint8_t  reserved[12];              /* Zero-filled -> exact 64 bytes */
} sioq_expert_sens_header_t;

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(sioq_expert_sens_header_t) == 64u, "sioq_expert_sens_header_t must be 64 bytes");
#endif

/* Fail-closed validators for SIOQHI01 companion headers and SIQSENS1 aux blobs */
sioq_status_t sioq_hi_companion_validate(const void *buf,
                                         size_t file_size,
                                         const uint8_t *expected_base_weights_sha256,
                                         sioq_hi_companion_header_t *out_hdr);

bool          sioq_expert_sens_validate(const void *blob,
                                        size_t blob_bytes,
                                        sioq_expert_sens_header_t *out_hdr);

/* =========================================================================
 * SiOQ v0.9.7 Optional AUX_BLOB Subtype 4 ("SIQKVMN1", KV Channel Means)
 * -------------------------------------------------------------------------
 * Optional (SIOQ_AUX_FLAG_REQUIRED = 0) per-layer, per-KV-head channel mean
 * vectors mu_k[L][H_kv][D] and/or mu_v[L][H_kv][D] (FP16 or FP32) sealed by
 * CRC32C over both the 64-byte header and payload.
 * ========================================================================= */
#define SIOQ_KV_MEAN_MAGIC           0x314E4D564B514953ULL /* "SIQKVMN1" LE */
#define SIOQ_KV_MEAN_HEADER_VERSION  1u
#define SIOQ_KV_MEAN_DTYPE_FP16      1u /* IEEE-754 binary16 (2 B/elem) */
#define SIOQ_KV_MEAN_DTYPE_FP32      2u /* IEEE-754 binary32 (4 B/elem) */
#define SIOQ_KV_MEAN_FLAG_HAS_MU_K   (1u << 0)
#define SIOQ_KV_MEAN_FLAG_HAS_MU_V   (1u << 1)
#define SIOQ_KV_MEAN_FLAGS_KNOWN     (SIOQ_KV_MEAN_FLAG_HAS_MU_K | SIOQ_KV_MEAN_FLAG_HAS_MU_V)

typedef struct __attribute__((packed)) {
    uint64_t magic;              /* SIOQ_KV_MEAN_MAGIC ("SIQKVMN1") */
    uint32_t version;            /* SIOQ_KV_MEAN_HEADER_VERSION (1) */
    uint32_t dtype;              /* SIOQ_KV_MEAN_DTYPE_FP16 (1) or SIOQ_KV_MEAN_DTYPE_FP32 (2) */
    uint32_t num_layers;         /* L (> 0) */
    uint32_t num_kv_heads;       /* H_kv (> 0) */
    uint32_t head_dim;           /* D (> 0) */
    uint32_t flags;              /* SIOQ_KV_MEAN_FLAG_HAS_MU_K / HAS_MU_V */
    uint64_t data_offset;        /* >= 64, 64B-aligned byte offset to payload */
    uint32_t payload_crc32;      /* CRC32C over payload [data_offset .. data_offset + payload_bytes) */
    uint32_t header_crc32;       /* CRC32C over 64 B header with this field zeroed */
    uint8_t  reserved[16];       /* Zero-filled -> exact 64 bytes */
} sioq_kv_channel_mean_header_t;

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(sioq_kv_channel_mean_header_t) == 64u, "sioq_kv_channel_mean_header_t must be 64 bytes");
#endif

sioq_status_t sioq_kv_channel_mean_pack(uint32_t dtype,
                                        uint32_t num_layers,
                                        uint32_t num_kv_heads,
                                        uint32_t head_dim,
                                        const void *mu_k,
                                        const void *mu_v,
                                        void *out_blob,
                                        size_t out_cap,
                                        size_t *out_bytes);

bool          sioq_kv_channel_mean_validate(const void *blob,
                                            size_t blob_bytes,
                                            sioq_kv_channel_mean_header_t *out_hdr);

/* Fail-closed validator for SIOQ_TIER_SLAB_TRELLIS_I8 (19) 16-byte slab descriptor table */
sioq_status_t sioq_slab_trellis_validate(const sioq_slab_desc_t *slabs,
                                         uint32_t num_slabs,
                                         uint32_t rows,
                                         uint32_t cols,
                                         uint64_t data_bytes);

#ifdef __cplusplus
}
#endif

#endif /* SIOQ_FORMAT_H */
