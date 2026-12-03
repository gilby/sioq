#ifndef SIOQ_FORMAT_H
#define SIOQ_FORMAT_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * SIOQ v0.6 Binary Container & Multi-Buffer Shard Specification
 * -------------------------------------------------------------------------
 * - Backward-compatible reader for SIOQ v0.5 ("SIOQ0000") and v0.6 ("SIOQ0001").
 * - 16 KiB-aligned zero-copy tensor payloads across multiple shard files
 *   (each shard <= max_shard_bytes, default 16 GiB, respecting macOS Metal
 *   maxBufferLength = 75% of recommendedMaxWorkingSetSize).
 * - Supports all 6 SIOQ v0.6 profiles:
 *     L0           : Lossless Native (FP8 E4M3 / MXFP4 + packed UE8M0 / NVFP4
 *                    + permanent I8Head + Class-A DRAFT_FP4 + exact wo_a MXFP8)
 *     P1           : Float-Act Two-Sided Rotated ring128 / open_seg / TFQ5 / STQ
 *     P2-Fast      : Extended Opt-In A8 Prompt (dense W_i8 + >=16K MoE A8 + int8 QK^T MLA)
 *     P3           : Static All-Rows Uniform-4b SWAR INT8 (217 TOPS, portable 0-ULP, K<=131,008)
 *     P1-Mixed-v6  : Histogram-Guided 3/4-Tier Mixed MoE (MXFP4 hot + 3.00b/2.50b/1.75b trellis)
 *     C-MaxTPS     : Opt-In Class-C Max-TPS (STQ-4b/DEC_FP4 trunk L2..L38 + MOE_PRUNE + RELAX_P)
 * - Clean-room standalone container format; zero external engine lock-in.
 * ========================================================================= */

#define SIOQ_MAGIC_V5           0x30303030514F4953ULL /* "SIOQ0000" LE (v0.5 compat) */
#define SIOQ_MAGIC_V6           0x31303030514F4953ULL /* "SIOQ0001" LE (v0.6 native) */
#define SIOQ_MAGIC              SIOQ_MAGIC_V6
#define SIOQ_VERSION_STR        "0.6.3"               /* Pre-1.0 semantic version (wire header encodes 0.{major}.{minor}) */
#define SIOQ_VERSION_MAJOR_V5   5u
#define SIOQ_VERSION_MAJOR_V6   6u
#define SIOQ_VERSION_MAJOR      SIOQ_VERSION_MAJOR_V6
#define SIOQ_VERSION_MINOR      3u                    /* v0.6.3: SyAv/split-trellis direct-INT8, packedrow, wide FWHT, weights_sha256 */
#define SIOQ_STATE_BITS_DEFAULT_V61 16u               /* Default 16-bit trellis state for Tier-2 v0.6.1 (+0.3-0.4 dB) */
#define SIOQ_PAGE_ALIGN         16384ULL              /* 16 KiB Apple Silicon VM page */
#define SIOQ_STRIPE_ALIGN       128ULL                /* 128-byte coalesced 32-lane stripe */
#define SIOQ_MAX_NAME_LEN       128u
#define SIOQ_MAX_SHARDS         64u
#define SIOQ_INT8_K_MAX         131008u               /* Exact int32 overflow safety guard */
#define SIOQ_DEFAULT_SHARD_CAP  (16ULL << 30)         /* 16 GiB per MTLBuffer shard */

/* Container header flags (sioq_file_header_t.flags) */
#define SIOQ_HDR_FLAG_ZERO_ULP            (1u << 0)   /* 0-ULP contract enforced */
#define SIOQ_HDR_FLAG_K64_ASC             (1u << 1)   /* K=64 ascending-K fp32 joins */
#define SIOQ_HDR_FLAG_PER_EXPERT_TIER     (1u << 2)   /* Histogram-guided per-expert mixed banks */
#define SIOQ_HDR_FLAG_PAIR_MAJOR          (1u << 3)   /* [OT/2][IT][2][n] pair-major tile layout */
#define SIOQ_HDR_FLAG_SUBNORMAL_4096_FOLD (1u << 4)   /* Subnormal MMA * 4096.0f epilogue fold */
#define SIOQ_HDR_FLAG_I8_HEAD             (1u << 5)   /* Permanent I8Head CERT_HEAD (703 MiB) */
#define SIOQ_HDR_FLAG_DRAFT_FP4           (1u << 6)   /* Class-A target-exact MXFP4 DSpark drafter */
#define SIOQ_HDR_FLAG_WOA_MXFP8_EXACT     (1u << 7)   /* Exact round-trip wo_a MXFP8 (-1.29 GiB) */
#define SIOQ_HDR_FLAG_EP_IN_TP            (1u << 8)   /* 128-aligned Col/Row/EP-in-TP sharding */
#define SIOQ_HDR_FLAG_LAYER_MAJOR_HESSIAN (1u << 9)   /* Calibrated via --layer-major Hessian pass */
#define SIOQ_HDR_FLAG_PER_ROWBLK_RATE     (1u << 10)  /* v0.6.1: per-128-row-block mixed rates (TFQ5-style) */
#define SIOQ_HDR_FLAG_FUSED_SV_FWHT       (1u << 11)  /* v0.6.1: fused sv * FWHT-128 prefill/decode epilogue */
#define SIOQ_HDR_FLAG_HOT_COLD_SPLIT      (1u << 12)  /* v0.6.1: contiguous hot MXFP4 experts before cold trellis / cold MXFP4 */
#define SIOQ_HDR_FLAG_FP4_HEAD            (1u << 13)  /* v0.6.2: zero-copy 355 MiB lm_head.fp4h (E2M1 + f16-g32 + err_l2) */
#define SIOQ_HDR_FLAG_A8_PREFILL          (1u << 14)  /* v0.6.2: optional zero-copy W_i8 dense prefill companion */
#define SIOQ_HDR_FLAG_INLINE_NON_EXPERT   (1u << 15)  /* v0.6.2: static non_expert weights stored 16 KiB-aligned in .sioq */
#define SIOQ_HDR_FLAG_L0_HOT_CLUSTERED    (1u << 16)  /* v0.6.2: lossless L0 MXFP4 experts clustered hot-first (0-ULP) */
#define SIOQ_HDR_FLAG_SYAV_INT8           (1u << 17)  /* v0.6.3: direct-INT8 SyAv / split-trellis Q2/Q3 (4x u8/step) */
#define SIOQ_HDR_FLAG_PACKED_ROW_TABLE    (1u << 18)  /* v0.6.3: row-wise trellis lookup tables (SIOQ_TIER_TRELLIS_ROW_TABLE) */
#define SIOQ_HDR_FLAG_WIDE_FWHT           (1u << 19)  /* v0.6.3: wide 2-sided Sylvester FWHT (rot_in<=4096, rot_out<=128) */
#define SIOQ_HDR_FLAG_WEIGHTS_SHA256      (1u << 20)  /* v0.6.3: provenance-independent weights_sha256 & drafter pairing */

typedef enum {
    SIOQ_PROFILE_L0_LOSSLESS    = 0,
    SIOQ_PROFILE_P1_TRELLIS     = 1,
    SIOQ_PROFILE_P2_FAST_PROMPT = 2,
    SIOQ_PROFILE_P3_INT8_EXACT  = 3,
    SIOQ_PROFILE_P1_MIXED_V6    = 4,   /* Histogram-guided 3/4-tier mixed 256 GiB profile */
    SIOQ_PROFILE_C_MAX_TPS      = 5    /* Opt-in Class-C STQ-4b/DEC_FP4 trunk + MOE_PRUNE */
} sioq_profile_t;

typedef enum {
    SIOQ_TIER_NATIVE_BF16       = 0,
    SIOQ_TIER_NATIVE_FP16       = 1,
    SIOQ_TIER_NATIVE_FP32       = 2,
    SIOQ_TIER_NATIVE_FP8_E4M3   = 3,
    SIOQ_TIER_NATIVE_MXFP4      = 4,   /* K=32 E2M1 + UE8M0 (raw or Top-3 popcount packed) */
    SIOQ_TIER_NATIVE_NVFP4      = 5,   /* K=16 E2M1 + E4M3 + FP32 global scale */
    SIOQ_TIER_TRELLIS_RING128   = 6,   /* 32x128 closed circular ring (1.50..5.00 bpw) */
    SIOQ_TIER_TRELLIS_OPEN_SEG  = 7,   /* 1-pass per-split-K-segment open chain (+2B seed) */
    SIOQ_TIER_UNIFORM4_INT8_P3  = 8,   /* Uniform 4-bit 2-op SWAR INT8 (portable 0-ULP) */
    SIOQ_TIER_ENGRAM_TANS_FP8   = 9,   /* 256B row-framed tANS FP8 + packed E8M0 scales */
    SIOQ_TIER_TRELLIS_TFQ5_WEYL = 10,  /* TFQ5 Weyl Golden-Angle 16-bit trellis (1.5..5.0 bpw) */
    SIOQ_TIER_TRELLIS_STQ_PAIR  = 11,  /* STQ pair_major [OT/2][IT][2][n] + *4096 fold */
    SIOQ_TIER_I8_HEAD           = 12,  /* Symmetric per-32 INT8 + f16 scale CERT_HEAD */
    SIOQ_TIER_DRAFT_MXFP4       = 13,  /* Class-A target-exact MXFP4 DSpark drafter weights */
    SIOQ_TIER_MIXED_EXPERT_BANK = 14,  /* Heterogeneous per-expert bank (aux = expert_tier_entry_t[]) */
    SIOQ_TIER_MIXED_ROWBLK_BANK = 15,  /* v0.6.1: per-128-row-block mixed rate matrix (aux = rowblk_rate_entry_t[]) */
    SIOQ_TIER_FP4_HEAD          = 16,  /* v0.6.2: zero-copy E2M1 + f16-g32 + err_l2 draft/cert head (lm_head.fp4h) */
    SIOQ_TIER_A8_PREFILL        = 17,  /* v0.6.2: zero-copy W_i8 symmetric INT8 dense prefill companion */
    SIOQ_TIER_TRELLIS_SYAV_INT8 = 18,  /* v0.6.3: direct-INT8 16x16 trellis matrix (SyAv t2..t3, split Q2/Q3 t3p5..t6) */
    SIOQ_TIER_TRELLIS_ROW_TABLE = 19   /* v0.6.3: row-wise trellis lookup table (d % 32 == 0, fp16 row scale) */
} sioq_tier_t;

typedef enum {
    SIOQ_ACT_HALF               = 0,
    SIOQ_ACT_BF16               = 1,
    SIOQ_ACT_INT8_ROT           = 2
} sioq_act_mode_t;

typedef enum {
    SIOQ_ROT_NONE               = 0,
    SIOQ_ROT_FWHT128_2D_SIGNS   = 1,   /* H_128 * D_L * W * D_R * H_128 */
    SIOQ_ROT_FWHT_2D_WIDE       = 2    /* v0.6.3: H_{rot_out} * D_L * W * D_R * H_{rot_in} (rot_in<=4096, rot_out<=128) */
} sioq_rotation_t;

typedef enum {
    SIOQ_SCALE_NONE             = 0,
    SIOQ_SCALE_TILE128_FP16     = 1,   /* 1 fp16 scale per 128x128 tile (0.001 bpw) */
    SIOQ_SCALE_UE8M0_RAW        = 2,   /* 1 byte per 32 weights */
    SIOQ_SCALE_UE8M0_TOP3_PACK  = 3,   /* Global or per-tensor Top-3 + 0b11 escape + popcount */
    SIOQ_SCALE_ROW_FP32         = 4,   /* Per-row fp32 scale for P3 uniform-4b INT8 */
    SIOQ_SCALE_G32_FP16_I8HEAD  = 5,   /* Per-32 f16 scale + Cauchy-Schwarz err_l2 (I8Head) */
    SIOQ_SCALE_G32_FP16_FP4HEAD = 6,   /* v0.6.2: Per-32 f16 scale + Cauchy-Schwarz err_l2 (FP4Head) */
    SIOQ_SCALE_G32_FP16_A8      = 7,   /* v0.6.2: Per-32 f16 / per-row f32 scale for A8 prefill weights */
    SIOQ_SCALE_ROW_FP16_UNIT    = 8    /* v0.6.3: Per-row fp16 scale + per-tensor fp32 unit (direct-INT8 trellis) */
} sioq_scale_mode_t;

typedef enum {
    SIOQ_CB_EXL3_HASH16         = 0,   /* Procedural 16-bit hash -> fp16 */
    SIOQ_CB_EXLR8_E4M3_HASH16   = 1,   /* Procedural 16-bit hash rounded to E4M3 -> fp16 */
    SIOQ_CB_TFQ5_WEYL16         = 2,   /* Weyl Golden-Angle (0x61C88647, seed 0x5A5A) -> fp16 */
    SIOQ_CB_STQ_SUBNORMAL4096   = 3,   /* Subnormal 1/4096 scaled fp16 codebook (* 4096.0f epilogue) */
    SIOQ_CB_SYAV_U8             = 4,   /* v0.6.3: 3-op V=4 SyAv direct-u8 (t2, t2p5, t3; c256=32347) */
    SIOQ_CB_SPLIT_Q2_U8         = 5,   /* v0.6.3: V=4 split-trellis Q2 coarse + planar fine (t3p5; c256=5376) */
    SIOQ_CB_SPLIT_Q3_U8         = 6    /* v0.6.3: V=4 split-trellis Q3 coarse + planar fine (t4, t5, t6) */
} sioq_codebook_t;

/* v0.6.3 direct-INT8 trellis code IDs (stored in sioq_tensor_desc_t.reserved[3]) */
typedef enum {
    SIOQ_U8_CODE_NONE = 0,
    SIOQ_U8_CODE_T2   = 1,  /* 2.0 bpw SyAv monolithic (L=32, kS=8,  W=16, c256=32347) */
    SIOQ_U8_CODE_T2P5 = 2,  /* 2.5 bpw SyAv monolithic (L=32, kS=10, W=20, c256=32347) */
    SIOQ_U8_CODE_T3   = 3,  /* 3.0 bpw SyAv monolithic (L=32, kS=12, W=24, c256=32347) */
    SIOQ_U8_CODE_T3P5 = 4,  /* 3.5 bpw Split Q2+f2     (L=24, kS=6+8, W=12+16, c256=5376) */
    SIOQ_U8_CODE_T4   = 5,  /* 4.0 bpw Split Q3+f2     (L=32, kS=8+8, W=16+16, c256=7296) */
    SIOQ_U8_CODE_T5   = 6,  /* 5.0 bpw Split Q3+f3     (L=32, kS=8+12, W=16+24, c256=29312) */
    SIOQ_U8_CODE_T6   = 7   /* 6.0 bpw Split Q3+f4     (L=32, kS=8+16, W=16+32, c256=28800) */
} sioq_u8_code_id_t;

/* Quarter-step trellis rates (bpw * 4) */
typedef enum {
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
    SIOQ_RATE_500 = 20,  /* 5.00 bpw {5,5,5,5} -> 2,560 B/group (20 x 128B) */
    SIOQ_RATE_600 = 24   /* 6.00 bpw (v0.6.3 split-trellis t6 drafters & sensitive layers) */
} sioq_rate_q4_t;

/* Per-expert heterogeneous tier entry flags (sioq_expert_tier_entry_t.flags) */
#define SIOQ_EXPERT_FLAG_PAIR_MAJOR          (1u << 0)
#define SIOQ_EXPERT_FLAG_SUBNORMAL_4096_FOLD (1u << 1)
#define SIOQ_EXPERT_FLAG_DIRICHLET_FLOORED   (1u << 2)
#define SIOQ_EXPERT_FLAG_HOT_CONTIG          (1u << 3) /* Contiguous hot MXFP4 prefix (hot-only fast path) */

/* Fixed-size 32-byte per-expert descriptor stored in `aux` for SIOQ_TIER_MIXED_EXPERT_BANK */
typedef struct __attribute__((packed)) {
    uint32_t expert_id;            /* 0 .. num_experts - 1 */
    uint16_t sub_tier;             /* SIOQ_TIER_NATIVE_MXFP4, RING128, OPEN_SEG, TFQ5_WEYL, STQ_PAIR */
    uint16_t rate_q4;              /* 0 for native MXFP4; 6..20 for trellis tiers */
    uint16_t codebook;             /* sioq_codebook_t */
    uint16_t flags;                /* SIOQ_EXPERT_FLAG_* */
    uint32_t data_bytes;           /* byte size of this expert's code slice */
    uint64_t data_rel_off;         /* 128B-aligned byte offset relative to tensor data_offset */
    uint32_t scale_rel_off;        /* byte offset relative to tensor scale_offset */
    uint32_t scale_bytes;          /* byte size of this expert's scale slice */
} sioq_expert_tier_entry_t;

/* SIOQ v0.6.1 per-128-row-block flags (sioq_rowblk_rate_entry_t.flags) */
#define SIOQ_ROWBLK_FLAG_OPEN_SEG            (1u << 0)
#define SIOQ_ROWBLK_FLAG_STATE16             (1u << 1)
#define SIOQ_ROWBLK_FLAG_PAIR_MAJOR          (1u << 2)
#define SIOQ_ROWBLK_FLAG_SUBNORMAL_4096_FOLD (1u << 3)

/* Fixed-size 16-byte per-128-row-block descriptor stored in `aux` for SIOQ_TIER_MIXED_ROWBLK_BANK */
typedef struct __attribute__((packed)) {
    uint32_t rowblk_id;            /* 0 .. (rows / 128) - 1 */
    uint16_t rate_q4;              /* quarter-step rate in SIOQ_RATE_200..500 */
    uint16_t flags;                /* SIOQ_ROWBLK_FLAG_* */
    uint64_t data_rel_off;         /* 128B-aligned byte offset relative to tensor data_offset */
} sioq_rowblk_rate_entry_t;

/* Silicon-generation tile layout ABI (sioq_file_header_t.layout_abi) */
typedef enum {
    SIOQ_ABI_DEFAULT     = 0,  /* Default/implicit Apple M5 NAX (16 KiB aligned) */
    SIOQ_ABI_APPLE_NAX   = 1,  /* Apple M5 Pro/Max/Ultra Metal 4.1 NAX (g17+) */
    SIOQ_ABI_APPLE_MSIMD = 2,  /* Apple M1-M4 Metal 3.2 SIMD (g13-g15) */
    SIOQ_ABI_NV_SM12X    = 3,  /* NVIDIA Blackwell Workstation/Edge (DGX Spark sm_121, RTX Pro 6000 / 5090 sm_120) */
    SIOQ_ABI_AMD_GFX115X = 4,  /* AMD RDNA 3.5 WMMA (Strix Halo gfx1151) */
    SIOQ_ABI_NV_SM8X     = 5,  /* NVIDIA Ampere (A40 sm_86, A100 sm_80) */
    SIOQ_ABI_NV_SM70     = 6,  /* NVIDIA Volta FP16-only (V100 sm_70) */
    SIOQ_ABI_NV_SM100    = 7   /* NVIDIA Datacenter Blackwell (B200 / GB200 sm_100) */
} sioq_layout_abi_t;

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
    uint64_t max_shard_bytes;      /* <= MTLDevice.maxBufferLength */
    uint64_t tensor_table_offset;  /* byte offset of sioq_tensor_desc_t array */
    uint64_t payload_offset;       /* 16 KiB-aligned start of payload in this shard */
    uint64_t payload_bytes;        /* total payload bytes in this shard */
    uint32_t flags;                /* SIOQ_HDR_FLAG_* */
    uint32_t header_crc32;         /* CRC32C over header with this field zeroed */
    uint8_t  source_sha256[32];    /* optional source checkpoint SHA-256 (0 if unset) */
    uint8_t  weights_sha256[32];   /* provenance-independent weights identity SHA-256 (0 if unset) */
    uint8_t  drafter_target_sha256[32]; /* drafter binding (target source_sha256 or weights_sha256) */
    uint32_t layout_abi;           /* sioq_layout_abi_t */
    uint32_t payload_align_bytes;  /* 0 -> 16384; or 64 / 4096 / 16384 */
    uint16_t tile_m;               /* native tile M */
    uint16_t tile_n;               /* native tile N */
    uint16_t tile_k;               /* native tile K */
    uint16_t abi_flags;            /* silicon-ABI flags */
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
    /* reserved[0]=tensor_flags; v0.6.3: [1]=rot_in_log2 (0..12), [2]=rot_out_log2 (0..7),
     * [3]=sioq_u8_code_id_t (0..7), [4..7]=fp32 unit LE, [8..15]=0 */
    uint8_t  reserved[16];         /* Pads descriptor to exact 256 bytes */
} sioq_tensor_desc_t;

typedef enum {
    SIOQ_OK              = 0,
    SIOQ_ERR_INVALID_ARG = -1,
    SIOQ_ERR_IO          = -2,
    SIOQ_ERR_BAD_MAGIC   = -3,
    SIOQ_ERR_BAD_CRC     = -4,
    SIOQ_ERR_OOM         = -5,
    SIOQ_ERR_SHARD_LIMIT = -6,
    SIOQ_ERR_OVERFLOW    = -7,
    SIOQ_ERR_NOT_FOUND   = -8
} sioq_status_t;

/* Writer & Reader handles */
typedef struct sioq_writer sioq_writer_t;
typedef struct sioq_reader sioq_reader_t;

/* Utility: CRC32C (Castagnoli) */
uint32_t sioq_crc32c(const void *data, size_t len, uint32_t init_crc);

/* Utility: group bytes for a 32x128 ring128 super-group at quarter-step rate */
size_t sioq_ring128_group_bytes(sioq_rate_q4_t rate_q4);

/* Utility: verify that hot MXFP4 experts occupy a contiguous payload prefix [0 .. max_hot_end)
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
            ? ((entries[i].sub_tier == (uint16_t)SIOQ_TIER_NATIVE_MXFP4) &&
               ((entries[i].flags & SIOQ_EXPERT_FLAG_HOT_CONTIG) != 0u))
            : (entries[i].sub_tier == (uint16_t)SIOQ_TIER_NATIVE_MXFP4);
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

/* Utility (v0.6.2 N5): verify a lossless L0 hot-clustered MXFP4 bank where every expert is
 * SIOQ_TIER_NATIVE_MXFP4, expert_id == i, ranges are pairwise non-overlapping & overflow-safe,
 * and hot-flagged experts (SIOQ_EXPERT_FLAG_HOT_CONTIG) occupy a strictly contiguous prefix
 * [0 .. max_hot_end) ahead of all non-hot experts. */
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
            entries[i].sub_tier != (uint16_t)SIOQ_TIER_NATIVE_MXFP4) {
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

/* v0.6.3 descriptor metadata helpers (stored in reserved[1..7] without moving any v5/v6 fields) */
static inline void sioq_desc_set_v63_meta(sioq_tensor_desc_t *d,
                                          uint8_t rot_in_log2,
                                          uint8_t rot_out_log2,
                                          sioq_u8_code_id_t code_id,
                                          float cb_unit) {
    if (!d) return;
    d->reserved[1] = rot_in_log2;
    d->reserved[2] = rot_out_log2;
    d->reserved[3] = (uint8_t)code_id;
    union { float f; uint32_t u; } cvt;
    cvt.f = cb_unit;
    d->reserved[4] = (uint8_t)(cvt.u & 0xFFu);
    d->reserved[5] = (uint8_t)((cvt.u >> 8u) & 0xFFu);
    d->reserved[6] = (uint8_t)((cvt.u >> 16u) & 0xFFu);
    d->reserved[7] = (uint8_t)((cvt.u >> 24u) & 0xFFu);
}

static inline uint32_t sioq_desc_rot_in_block(const sioq_tensor_desc_t *d) {
    if (!d || d->reserved[1] > 12u) return 1u;
    return 1u << d->reserved[1];
}

static inline uint32_t sioq_desc_rot_out_block(const sioq_tensor_desc_t *d) {
    if (!d || d->reserved[2] > 7u) return 1u;
    return 1u << d->reserved[2];
}

static inline sioq_u8_code_id_t sioq_desc_u8_code_id(const sioq_tensor_desc_t *d) {
    return d ? (sioq_u8_code_id_t)d->reserved[3] : SIOQ_U8_CODE_NONE;
}

static inline float sioq_desc_cb_unit(const sioq_tensor_desc_t *d) {
    if (!d) return 0.0f;
    union { float f; uint32_t u; } cvt;
    cvt.u = (uint32_t)d->reserved[4] |
            ((uint32_t)d->reserved[5] << 8u) |
            ((uint32_t)d->reserved[6] << 16u) |
            ((uint32_t)d->reserved[7] << 24u);
    return cvt.f;
}

/* Optionally write legacy v0.5 ("SIOQ0000") container header instead of default v0.6 ("SIOQ0001"). */
sioq_status_t sioq_writer_set_version(sioq_writer_t *w, uint16_t version_major);

sioq_status_t sioq_writer_add_tensor(sioq_writer_t *w,
                                     const sioq_tensor_desc_t *desc_template,
                                     const void *data, size_t data_bytes,
                                     const void *scales, size_t scale_bytes,
                                     const void *aux, size_t aux_bytes);

sioq_status_t sioq_writer_finalize(sioq_writer_t *w);
void          sioq_writer_close(sioq_writer_t *w);

/* Zero-copy mmap multi-shard reader API (accepts both v0.5 and v0.6 containers) */
sioq_status_t sioq_reader_open(const char *dir_path, sioq_reader_t **out_reader);
uint16_t      sioq_reader_version_major(const sioq_reader_t *r);
uint16_t      sioq_reader_version_minor(const sioq_reader_t *r);
uint32_t      sioq_reader_flags(const sioq_reader_t *r);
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
void          sioq_reader_close(sioq_reader_t *r);

#ifdef __cplusplus
}
#endif

#endif /* SIOQ_FORMAT_H */
