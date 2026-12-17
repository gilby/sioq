#ifndef SIOQ_MATH_H
#define SIOQ_MATH_H

#include <stdint.h>
#include <stddef.h>
#include "sioq_format.h"

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * SIOQ Core Math Primitives
 * - Orthonormal 1D / 2D FWHT-128 & Wide FWHT (<=4096) with deterministic signs
 * - Procedural 16-bit codebook: POP25 (universal direct-INT8)
 * - Pre-M5 layout remap S(l) = (l & ~9) | ((l >> 3) & 1) | ((l & 1) << 3)
 * - Coalesced 32-lane uint4/uint2/uint stripe packer & unpacker
 * ========================================================================= */

/* Deterministic sign vector generation (+1.0f or -1.0f) from 64-bit seed */
void sioq_gen_signs(uint64_t seed, size_t len, float *out_signs);

/* In-place orthonormal 1D FWHT of length 128 (divides by sqrt(128)) */
void sioq_fwht128_1d(float *x);

/* Out-of-place/in-place 1D FWHT-128 with pre-multiplication by signs (+1/-1) */
void sioq_fwht128_1d_signed(const float *in, const float *signs, float *out);

/* In-place orthonormal 2D FWHT-128 on a 128x128 row-major tile:
 *   W_rot = H_128 * diag(signs_L) * W * diag(signs_R) * H_128
 * Inverse:
 *   W     = diag(signs_L) * H_128 * W_rot * H_128 * diag(signs_R) */
void sioq_fwht128_2d_forward(float *tile_128x128,
                             const float *signs_left_128,
                             const float *signs_right_128);

void sioq_fwht128_2d_inverse(float *tile_128x128,
                             const float *signs_left_128,
                             const float *signs_right_128);

/* Excess kurtosis (Fisher definition: E[(x-mu)^4]/sigma^4 - 3) */
double sioq_excess_kurtosis(const float *x, size_t n);

/* Procedural 16-bit state -> float codebook value (POP25). */
float sioq_codebook_eval(uint16_t state16, sioq_codebook_t cb);

/* Direct-to-INT8 universal 25-level POP25 codebook (SIOQ_CB_POP25, v0.9.0):
 *   m = ((uint32_t)state16 * 0xCBAC1FEDu + 0x9E3779B9u) >> 8u   (24 mixed bits)
 *   q = popcount(m) - 12 in {-12..+12} (Binomial(24, 0.5) - 12, RMS = sqrt(6) ~= 2.4495)
 * Zero-LUT, 1-IMAD + 1-popcount; universal across 0.75..3.00 bpw. */
static inline int8_t sioq_pop25_eval_i8(uint16_t state16) {
    const uint32_t m = ((uint32_t)state16 * 0xCBAC1FEDu + 0x9E3779B9u) >> 8u;
#if defined(__GNUC__) || defined(__clang__)
    return (int8_t)((int)__builtin_popcount(m) - 12);
#else
    uint32_t c = m - ((m >> 1u) & 0x55555555u);
    c = (c & 0x33333333u) + ((c >> 2u) & 0x33333333u);
    c = (c + (c >> 4u)) & 0x0F0F0F0Fu;
    c = c + (c >> 8u);
    c = (c + (c >> 16u)) & 0x3Fu;
    return (int8_t)((int)c - 12);
#endif
}

/* v0.9.3 SiOQ-CPT (Computed Permutation Trellis) 64-byte Gaussian-optimal LUTs:
 *   idx = ((s * 0x9E3779B1u + 0x243F6A88u) >> 27) + ((s * 0x85EBCA77u + 0xB7E15162u) >> 27) in [0..62]
 * Symmetric zero-mean Gaussian quantiles around idx=31 (value 0), range [-120..+120] (INT8) / E4M3 (FP8). */
extern const int8_t  SIOQ_CPT_LUT_I8[64];
extern const uint8_t SIOQ_CPT_LUT_FP8[64];

static inline uint32_t sioq_cpt_state_idx(uint16_t state16) {
    const uint32_t u1 = ((uint32_t)state16 * 0x9E3779B1u + 0x243F6A88u) >> 27u;
    const uint32_t u2 = ((uint32_t)state16 * 0x85EBCA77u + 0xB7E15162u) >> 27u;
    return u1 + u2; /* 0..62 */
}

static inline int8_t sioq_cpt_eval_i8(uint16_t state16) {
    return SIOQ_CPT_LUT_I8[sioq_cpt_state_idx(state16)];
}

static inline uint8_t sioq_cpt_eval_fp8_bits(uint16_t state16) {
    return SIOQ_CPT_LUT_FP8[sioq_cpt_state_idx(state16)];
}

float sioq_e4m3_to_f32(uint8_t bits);
uint8_t sioq_f32_to_e4m3(float x);

static inline float sioq_cpt_eval_fp8_f32(uint16_t state16) {
    return sioq_e4m3_to_f32(sioq_cpt_eval_fp8_bits(state16));
}

/* Direct-INT8 codebook evaluator (POP25 or CPT_I8). */
static inline int8_t sioq_cb_eval_i8(uint16_t state16, sioq_codebook_t cb) {
    if (cb == SIOQ_CB_POP25)  return sioq_pop25_eval_i8(state16);
    if (cb == SIOQ_CB_CPT_I8) return sioq_cpt_eval_i8(state16);
    return 0;
}

/* Fill 65536-entry LUT (or 4096-entry for 12-bit state shifted left by 4) */
void sioq_codebook_fill_lut16(sioq_codebook_t cb, float *lut_65536);
void sioq_codebook_fill_lut12(sioq_codebook_t cb, float *lut_4096);

/* IEEE 754 binary16 <-> float32 exact conversion */
uint16_t sioq_f32_to_f16(float x);
float    sioq_f16_to_f32(uint16_t h);

/* Pre-M5 lane remap permutation S(l) */
static inline uint32_t sioq_lane_remap_m1_m4(uint32_t lane) {
    return (lane & ~9u) | ((lane >> 3u) & 1u) | ((lane & 1u) << 3u);
}

/* Coalesced 32-lane stripe packing for a 32x128 super-group.
 * Input:  lane_words[32][nw], where nw = (128 * rate_q4 / 4) / 32 = rate_q4 (3..20 uint32 words/lane).
 * Output: striped_out[nw * 32] laid out in coalesced uint4/uint2/uint stripes across 32 lanes
 *         so lane l reads contiguous 128B/64B/32B cache lines with zero stride waste. */
void sioq_stripe_pack_32x128(const uint32_t *lane_words,
                             sioq_rate_q4_t rate_q4,
                             uint32_t *striped_out);

void sioq_stripe_unpack_32x128(const uint32_t *striped_in,
                               sioq_rate_q4_t rate_q4,
                               uint32_t *lane_words_out);

/* SIOQ pair_major tile reorder: [IT][OT][n] <-> [OT/2][IT][2][n] (halfword units) */
sioq_status_t sioq_tile_to_pair_major(const uint16_t *src_it_ot_n,
                                      uint32_t it, uint32_t ot, uint32_t n_words,
                                      uint16_t *dst_pair_major);

sioq_status_t sioq_tile_from_pair_major(const uint16_t *src_pair_major,
                                        uint32_t it, uint32_t ot, uint32_t n_words,
                                        uint16_t *dst_it_ot_n);

/* =========================================================================
 * Wide 2-Sided Sylvester FWHT (<=4096)
 * ========================================================================= */

/* Generalized orthonormal 1D Sylvester FWHT for any power-of-two block b in [1, 4096] */
sioq_status_t sioq_fwht_1d(float *x, size_t b);

/* Generalized 2-sided block Hadamard rotation (rot_in <= 4096 dividing cols, rot_out <= 128 dividing rows):
 *   Forward: W_rot = H_{rot_out} * diag(signs_out) * W * diag(signs_in) * H_{rot_in}
 *   Inverse: W     = diag(signs_out) * H_{rot_out} * W_rot * H_{rot_in} * diag(signs_in) */
sioq_status_t sioq_fwht_2d_wide_forward(float *W, uint32_t rows, uint32_t cols,
                                        uint32_t rot_in, uint32_t rot_out,
                                        const float *signs_in, const float *signs_out);

sioq_status_t sioq_fwht_2d_wide_inverse(float *W, uint32_t rows, uint32_t cols,
                                        uint32_t rot_in, uint32_t rot_out,
                                        const float *signs_in, const float *signs_out);

/* v0.9.0 standardized rotation APIs (H128 & HWIDE) */
static inline uint32_t sioq_rot_wide_width(uint32_t cols) {
    uint32_t w = 4096u;
    while (w > 1u && (w > cols || (cols % w) != 0u)) {
        w >>= 1u;
    }
    return w;
}

static inline void sioq_rot_h128_1d(float *x) {
    sioq_fwht128_1d(x);
}

static inline sioq_status_t sioq_rot_hwide_1d(float *x, size_t rot_width) {
    return sioq_fwht_1d(x, rot_width);
}

static inline sioq_status_t sioq_rot_hwide_2d_forward(float *W, uint32_t rows, uint32_t cols,
                                                      uint32_t rot_in, uint32_t rot_out,
                                                      const float *rot_signs_in,
                                                      const float *rot_signs_out) {
    return sioq_fwht_2d_wide_forward(W, rows, cols, rot_in, rot_out, rot_signs_in, rot_signs_out);
}

static inline sioq_status_t sioq_rot_hwide_2d_inverse(float *W, uint32_t rows, uint32_t cols,
                                                      uint32_t rot_in, uint32_t rot_out,
                                                      const float *rot_signs_in,
                                                      const float *rot_signs_out) {
    return sioq_fwht_2d_wide_inverse(W, rows, cols, rot_in, rot_out, rot_signs_in, rot_signs_out);
}

/* =========================================================================
 * SIOQ v0.9.0: Unified Direct-to-INT8 Hadamard Codecs (HI8, HI6, HI4)
 * -------------------------------------------------------------------------
 * - HI8 : Hadamard (H128 or HWIDE) + symmetric int8 in [-127..+127] +
 *         per-row (HI_ROW_F16) or per-128 (HI_G128_F16) FP16 scale (8.0-8.125 bpw).
 * - HI6 : Hadamard (H128 or HWIDE) + 4+2 split-plane u6 in [1..63] ->
 *         (u6 << 2) ^ 0x80 gives symmetric signed int8 in [-124..+124]
 *         (step 4, exact zero at u6=32, zero center-offset bias, 6.0-6.125 bpw).
 * - HI4 : Hadamard (H128 or HWIDE) + sym int4 q in [-7..+7] (nibble q+8 in [1..15])
 *         + per-16 linear U4 sub-scale m_g in [1..16] (q_i8 = q * m_g in [-112..+112])
 *         + MSE-clipped FP16 super-scale:
 *           * HI4_G128_U4 (13): per-128 FP16 super-scale (4.375 bpw, max quality)
 *           * HI4_ROW_U4  (15): per-row FP16 super-scale (4.25+16/K bpw, zero-drain!)
 *         In v0.9 packed layout, scales = [hi_super_f16 | hi4_sub_u4] (aux_bytes = 0).
 * ========================================================================= */

/* HI6 1-op scalar & 2-op SWAR u6 [1..63] -> signed int8 [-124..+124] */
static inline int8_t sioq_hi6_u6_to_i8(uint8_t u6) {
    return (int8_t)(((uint32_t)(u6 & 0x3Fu) << 2u) ^ 0x80u);
}

static inline uint32_t sioq_hi6_u6x4_to_i8x4(uint32_t u6_in_bytes) {
    return ((u6_in_bytes << 2u) & 0xFCFCFCFCu) ^ 0x80808080u;
}

/* HI8 encode/decode/GEMM (cols % 128 == 0, cols <= SIOQ_INT8_K_MAX).
 * scale_mode: SIOQ_SCALE_HI_ROW_F16 or SIOQ_SCALE_HI_G128_F16.
 * rot_mode: SIOQ_ROT_NONE, SIOQ_ROT_H128, or SIOQ_ROT_HWIDE. */
sioq_status_t sioq_hi8_encode(const float *W, uint32_t rows, uint32_t cols,
                              sioq_scale_mode_t scale_mode,
                              sioq_rotation_t rot_mode, uint64_t rot_seed,
                              int8_t *hi_codes, uint16_t *hi_super_f16);

sioq_status_t sioq_hi8_decode(const int8_t *hi_codes, const uint16_t *hi_super_f16,
                              uint32_t rows, uint32_t cols,
                              sioq_scale_mode_t scale_mode,
                              sioq_rotation_t rot_mode, uint64_t rot_seed,
                              float *out_W);

sioq_status_t sioq_hi8_gemm_i8_ref(const int8_t *act_i8, const float *act_scale,
                                   const int8_t *hi_codes, const uint16_t *hi_super_f16,
                                   sioq_scale_mode_t scale_mode,
                                   uint32_t M, uint32_t N, uint32_t K,
                                   float *out_C);

/* HI6 encode/unpack/decode/GEMM (cols % 128 == 0, cols <= SIOQ_INT8_K_MAX). */
sioq_status_t sioq_hi6_encode(const float *W, uint32_t rows, uint32_t cols,
                              sioq_scale_mode_t scale_mode,
                              sioq_rotation_t rot_mode, uint64_t rot_seed,
                              uint8_t *hi_codes, uint16_t *hi_super_f16);

sioq_status_t sioq_hi6_unpack_i8(const uint8_t *hi_codes, uint32_t rows, uint32_t cols,
                                 int8_t *out_w_i8);

sioq_status_t sioq_hi6_decode(const uint8_t *hi_codes, const uint16_t *hi_super_f16,
                              uint32_t rows, uint32_t cols,
                              sioq_scale_mode_t scale_mode,
                              sioq_rotation_t rot_mode, uint64_t rot_seed,
                              float *out_W);

sioq_status_t sioq_hi6_gemm_i8_ref(const int8_t *act_i8, const float *act_scale,
                                   const uint8_t *hi_codes, const uint16_t *hi_super_f16,
                                   sioq_scale_mode_t scale_mode,
                                   uint32_t M, uint32_t N, uint32_t K,
                                   float *out_C);

/* HI4 sub-scale & packed scales sizing helpers */
int8_t sioq_hi4_subscale_to_i8(int8_t q4, uint8_t sub_code4, sioq_scale_mode_t scale_mode);

static inline size_t sioq_hi4_super_count(uint32_t rows, uint32_t cols, sioq_scale_mode_t scale_mode) {
    if (scale_mode == SIOQ_SCALE_HI4_ROW_U4 || scale_mode == SIOQ_SCALE_HI_ROW_F16) {
        return (size_t)rows;
    }
    return (size_t)rows * (size_t)(cols >> 7u);
}

/* Total byte length of v0.9 contiguous packed HI4 scales = [hi_super_f16 | hi4_sub_u4] (aux_bytes = 0). */
static inline size_t sioq_hi4_scales_bytes(uint32_t rows, uint32_t cols, sioq_scale_mode_t scale_mode) {
    return sioq_hi4_super_count(rows, cols, scale_mode) * sizeof(uint16_t) +
           (size_t)rows * (size_t)(cols >> 5u);
}

/* HI4 encode/unpack/decode/GEMM (supports HI4_G128_U4 and HI4_ROW_U4).
 * mse_clip=true runs MSE-optimal super-scale clipping (mandatory for v0.9 writers). */
sioq_status_t sioq_hi4_encode(const float *W, uint32_t rows, uint32_t cols,
                              sioq_scale_mode_t scale_mode,
                              sioq_rotation_t rot_mode, uint64_t rot_seed,
                              bool mse_clip,
                              uint8_t *hi_codes, uint8_t *hi4_sub_u4,
                              uint16_t *hi_super_f16);

sioq_status_t sioq_hi4_encode_packed(const float *W, uint32_t rows, uint32_t cols,
                                     sioq_scale_mode_t scale_mode,
                                     sioq_rotation_t rot_mode, uint64_t rot_seed,
                                     bool mse_clip,
                                     uint8_t *hi_codes, uint8_t *hi4_scales);

sioq_status_t sioq_hi4_unpack_i8(const uint8_t *hi_codes, const uint8_t *hi4_sub_u4,
                                 uint32_t rows, uint32_t cols,
                                 sioq_scale_mode_t scale_mode,
                                 int8_t *out_w_i8);

sioq_status_t sioq_hi4_decode(const uint8_t *hi_codes, const uint8_t *hi4_sub_u4,
                              const uint16_t *hi_super_f16,
                              uint32_t rows, uint32_t cols,
                              sioq_scale_mode_t scale_mode,
                              sioq_rotation_t rot_mode, uint64_t rot_seed,
                              float *out_W);

sioq_status_t sioq_hi4_decode_packed(const uint8_t *hi_codes, const uint8_t *hi4_scales,
                                     uint32_t rows, uint32_t cols,
                                     sioq_scale_mode_t scale_mode,
                                     sioq_rotation_t rot_mode, uint64_t rot_seed,
                                     float *out_W);

sioq_status_t sioq_hi4_gemm_i8_ref(const int8_t *act_i8, const float *act_scale,
                                   const uint8_t *hi_codes, const uint8_t *hi4_sub_u4,
                                   const uint16_t *hi_super_f16,
                                   sioq_scale_mode_t scale_mode,
                                   uint32_t M, uint32_t N, uint32_t K,
                                   float *out_C);

sioq_status_t sioq_hi4_gemm_i8_ref_packed(const int8_t *act_i8, const float *act_scale,
                                          const uint8_t *hi_codes, const uint8_t *hi4_scales,
                                          sioq_scale_mode_t scale_mode,
                                          uint32_t M, uint32_t N, uint32_t K,
                                          float *out_C);

/* =========================================================================
 * SIOQ v0.9.1: nf4_row Host PLE Table Codec (66 B/row for dim=128)
 * -------------------------------------------------------------------------
 * Per-row 2 B BF16 absmax scale + (dim / 2) B packed 4-bit NormalFloat4
 * nibbles (low nibble = even element, high nibble = odd element).
 * ========================================================================= */

extern const float SIOQ_NF4_LUT[16];

sioq_status_t sioq_ple_nf4_encode_row(const float *row_f32,
                                      uint32_t dim,
                                      uint8_t *out_row);

sioq_status_t sioq_ple_nf4_decode_row(const uint8_t *enc_row,
                                      uint32_t dim,
                                      float *out_f32);

sioq_status_t sioq_ple_nf4_decode_row_bf16(const uint8_t *enc_row,
                                           uint32_t dim,
                                           uint16_t *out_bf16);

/* v0.9.7 Curvature W5: i8_row Host PLE Table Codec (2 + dim B/row: LE BF16 absmax + signed int8 [-127..127]) */
sioq_status_t sioq_ple_i8_encode_row(const float *row_f32,
                                     uint32_t dim,
                                     uint8_t *out_row);

sioq_status_t sioq_ple_i8_decode_row(const uint8_t *enc_row,
                                     uint32_t dim,
                                     float *out_f32);

sioq_status_t sioq_ple_i8_decode_row_bf16(const uint8_t *enc_row,
                                          uint32_t dim,
                                          uint16_t *out_bf16);

sioq_status_t sioq_ple_table_init_header(sioq_ple_table_header_t *hdr,
                                         sioq_ple_enc_t enc,
                                         uint64_t num_rows,
                                         uint32_t row_dim,
                                         uint32_t row_stride_bytes,
                                         uint64_t data_offset);

bool sioq_ple_table_validate(const void *blob,
                             size_t blob_bytes,
                             sioq_ple_table_header_t *out_hdr);

sioq_status_t sioq_ple_table_lookup_f32(const void *blob,
                                        size_t blob_bytes,
                                        uint64_t row_idx,
                                        float *out_f32);

/* =========================================================================
 * SIOQ v0.9.3: Speed / Quality / Both Codecs
 * -------------------------------------------------------------------------
 * 1. HSQ4 (SIOQ_TIER_HSQ4 = 18):
 *      - Speed/Both (SIOQ_SCALE_HSQ4_ROW_U2_G8 = 14): 0-LUT, 0-shift exact INT8
 *        w_i8 = (2*q - 15) * (2*(4 - cg)) in [-120..+120] (4.25 bpw).
 *      - Quality    (SIOQ_SCALE_HSQ4_ROW_U4_G16 = 8): 16B Gaussian INT8 LUT +
 *        per-16 linear U4 sub-scale m in [1..16] (4.25 bpw).
 *      Packed scales layout: [rows FP16 super-scales | rows*(cols/32) sub-scale bytes].
 * 2. PRQ  (SIOQ_TIER_PRQ_I8 = 7, SIOQ_TIER_PRQ_FP4 = 8):
 *      Stateless 16-bit seed -> 8 int8 or 8 E2M1 FP4 weights (2.00 bpw).
 * 3. RM(1,3) Half-Bit Refinement Plane (SIOQ_HI_KIND_RM13_HALFBIT = 3):
 *      +0.50 bpw extended-Hamming [8,4] residual refinement (4 bits per 8 weights).
 * 4. Lossless L0 BF16 Top-3 Exponent Packing (SIOQ_TIER_L0_BF16_TOP3 = 10):
 *      Bit-exact 0-diff BF16 compression (~10.9-12.6 bpw).
 * 5. DAMP Decay-Aware Recurrent-State Quantization (SIOQ_KV_PROFILE_FLAG_DAMP_STATE):
 *      Per-head Q8/Q6/Q4 selector based on decay alpha.
 * 6. Unified Speed / Quality / Both Packing Policy Selector.
 * ========================================================================= */

extern const int8_t SIOQ_HSQ4_LUT_GAUSS[16];

static inline int8_t sioq_hsq4_unif_g8_to_i8(uint8_t q4, uint8_t cg2) {
    const int u = 2 * (int)(q4 & 0x0Fu) - 15;       /* {-15,-13,..,-1,+1,..,+15} */
    const int m2 = 2 * (4 - (int)(cg2 & 0x03u));    /* {8, 6, 4, 2} */
    return (int8_t)(u * m2);                        /* [-120..+120], 0-LUT, 0-shift */
}

static inline int8_t sioq_hsq4_gauss_g16_to_i8(uint8_t q4, uint8_t mg4) {
    const int p = (int)SIOQ_HSQ4_LUT_GAUSS[q4 & 0x0Fu] * ((int)(mg4 & 0x0Fu) + 1);
    return (int8_t)((p >= 0) ? ((p + 8) >> 4) : -((-p + 8) >> 4));
}

static inline size_t sioq_hsq4_scales_bytes(uint32_t rows, uint32_t cols, sioq_scale_mode_t scale_mode) {
    (void)scale_mode;
    return (size_t)rows * sizeof(uint16_t) + (size_t)rows * (size_t)(cols >> 5u);
}

sioq_status_t sioq_hsq4_encode_packed(const float *W, uint32_t rows, uint32_t cols,
                                      sioq_scale_mode_t scale_mode,
                                      sioq_rotation_t rot_mode, uint64_t rot_seed,
                                      uint8_t *out_codes, uint8_t *out_scales);

sioq_status_t sioq_hsq4_unpack_i8(const uint8_t *codes, const uint8_t *scales,
                                  uint32_t rows, uint32_t cols,
                                  sioq_scale_mode_t scale_mode,
                                  int8_t *out_w_i8);

sioq_status_t sioq_hsq4_decode_packed(const uint8_t *codes, const uint8_t *scales,
                                      uint32_t rows, uint32_t cols,
                                      sioq_scale_mode_t scale_mode,
                                      sioq_rotation_t rot_mode, uint64_t rot_seed,
                                      float *out_W);

sioq_status_t sioq_hsq4_gemm_i8_ref_packed(const int8_t *act_i8, const float *act_scale,
                                           const uint8_t *codes, const uint8_t *scales,
                                           sioq_scale_mode_t scale_mode,
                                           uint32_t M, uint32_t N, uint32_t K,
                                           float *out_C);

/* PRQ stateless 16-bit seed -> 8 weights (2.00 bpw) */
void sioq_prq_decode_8_i8(uint16_t seed, int8_t out8[8]);
void sioq_prq_decode_8_fp4_f32(uint16_t seed, float out8[8]);

sioq_status_t sioq_prq_encode_i8(const float *W, uint32_t rows, uint32_t cols,
                                 sioq_rotation_t rot_mode, uint64_t rot_seed,
                                 uint32_t search_seeds,
                                 uint16_t *out_seeds, uint16_t *out_row_scales_f16);

sioq_status_t sioq_prq_unpack_i8(const uint16_t *seeds, uint32_t rows, uint32_t cols,
                                 int8_t *out_w_i8);

sioq_status_t sioq_prq_decode_i8(const uint16_t *seeds, const uint16_t *row_scales_f16,
                                 uint32_t rows, uint32_t cols,
                                 sioq_rotation_t rot_mode, uint64_t rot_seed,
                                 float *out_W);

sioq_status_t sioq_prq_gemm_i8_ref(const int8_t *act_i8, const float *act_scale,
                                   const uint16_t *seeds, const uint16_t *row_scales_f16,
                                   uint32_t M, uint32_t N, uint32_t K,
                                   float *out_C);

sioq_status_t sioq_prq_encode_fp4(const float *W, uint32_t rows, uint32_t cols,
                                  sioq_rotation_t rot_mode, uint64_t rot_seed,
                                  uint32_t search_seeds,
                                  uint16_t *out_seeds, uint16_t *out_row_scales_f16);

sioq_status_t sioq_prq_decode_fp4(const uint16_t *seeds, const uint16_t *row_scales_f16,
                                  uint32_t rows, uint32_t cols,
                                  sioq_rotation_t rot_mode, uint64_t rot_seed,
                                  float *out_W);

/* Any-Rate RM(1,3) [8,4] +0.50 bpw extended-Hamming residual refinement plane */
sioq_status_t sioq_rm13_encode_plane(const float *W_ref, const float *W_base,
                                     uint32_t rows, uint32_t cols,
                                     uint8_t *out_nibbles, uint16_t *out_row_delta_f16);

sioq_status_t sioq_rm13_apply_plane_f32(const uint8_t *nibbles, const uint16_t *row_delta_f16,
                                        uint32_t rows, uint32_t cols,
                                        float *W_inout);

sioq_status_t sioq_rm13_apply_plane_i8(const uint8_t *nibbles, const int8_t *row_delta_i8,
                                       uint32_t rows, uint32_t cols,
                                       int8_t *W_i8_inout);

/* Lossless L0 BF16 Top-3 Exponent Packing (SIOQ_TIER_L0_BF16_TOP3 = 10, 0-bit exact) */
size_t sioq_l0_bf16_top3_max_exp_bytes(size_t n_elems);

sioq_status_t sioq_l0_bf16_top3_encode(const uint16_t *bf16_in, size_t n_elems,
                                       uint8_t *out_raw_sm,
                                       uint8_t *out_exp_stream, size_t exp_cap,
                                       size_t *out_exp_bytes);

sioq_status_t sioq_l0_bf16_top3_decode(const uint8_t *raw_sm,
                                       const uint8_t *exp_stream, size_t exp_bytes,
                                       size_t n_elems,
                                       uint16_t *out_bf16);

/* DAMP Decay-Aware Recurrent-State Quantization (Q8 / Q6 / Q4 by head decay alpha) */
static inline uint8_t sioq_damp_select_bits(float alpha) {
    if (alpha >= 0.985f) return 8u;
    if (alpha >= 0.935f) return 6u;
    return 4u;
}

sioq_status_t sioq_damp_quantize_head(const float *state_in, uint32_t n_elems,
                                      float alpha,
                                      uint8_t *out_bits, float *out_scale,
                                      int8_t *out_q);

sioq_status_t sioq_damp_dequantize_head(const int8_t *q_in, uint32_t n_elems,
                                        float scale, float *out_state);

/* Unified Speed / Quality / Both packing tier name selector (v0.9.4 hardware-exact presets) */
const char *sioq_select_packing_name(sioq_opt_goal_t goal,
                                     uint32_t target_bpw_q4,
                                     sioq_layout_abi_t abi);

/* v0.9.4: OCP MX v1.0 FP6 E3M2 (SIOQ_TIER_FP6_E3M2 = 11, 6.25 bpw, +/-28 range, L2-optimal UE8M0) */
sioq_status_t sioq_fp6_e3m2_encode(const float *W, uint32_t rows, uint32_t cols,
                                   uint8_t *out_codes, uint8_t *out_ue8m0);

sioq_status_t sioq_fp6_e3m2_decode(const uint8_t *codes, const uint8_t *ue8m0,
                                   uint32_t rows, uint32_t cols, float *out_W);

/* v0.9.4: 8-bit Affine group-64 (SIOQ_TIER_AFFINE_Q8_G64 = 15, 8.50 bpw: uint8 q + packed fp16 (scale, bias)) */
sioq_status_t sioq_affine_q8_g64_encode(const float *W, uint32_t rows, uint32_t cols,
                                        uint8_t *out_codes, uint32_t *out_sb_f16x2);

sioq_status_t sioq_affine_q8_g64_decode(const uint8_t *codes, const uint32_t *sb_f16x2,
                                        uint32_t rows, uint32_t cols, float *out_W);

/* v0.9.4: Automatic CurveTQ (ROT_NONE) vs CPT (ROT_H128) Kurtosis + Row-RMS-Ratio Gate.
 * Selects SIOQ_ROT_H128 whenever excess_kurtosis > kurtosis_thr (default 8.0) OR
 * max_row_rms / median_row_rms > row_ratio_thr (default 64.0); otherwise SIOQ_ROT_NONE. */
#define SIOQ_CPT_KURTOSIS_THR_DEFAULT   8.0f
#define SIOQ_CPT_ROW_RATIO_THR_DEFAULT 64.0f

sioq_rotation_t sioq_cpt_auto_rotation(const float *W, uint32_t rows, uint32_t cols,
                                       float kurtosis_thr, float row_ratio_thr,
                                       float *out_excess_kurtosis,
                                       float *out_row_rms_ratio);

/* v0.9.5: Block-128 A8 Activation Quantization (SIOQ_ACT_I8_BLK128 = 3, TP-invariant, 0-ULP).
 * Applies input Hadamard rotation (ROT_NONE, ROT_H128, or ROT_HWIDE), then computes one FP32
 * scale per 128-element K-block: act_scale[m * (K/128) + kb] = (amax > 1e-12f) ? amax / 127.0f : 0.0f. */
sioq_status_t sioq_act_quant_rot_i8_blk128(const float *X, uint32_t M, uint32_t K,
                                           sioq_rotation_t rot_mode, uint64_t rot_seed,
                                           int8_t *out_act_i8, float *out_act_scales_blk128);

/* v0.9.5: Class A 0-ULP reference GEMM with ascending-kb FP32 accumulation for SIOQ_ACT_I8_BLK128.
 * If w_per_blk128 is true, w_scales has [N, K/128] FP32 block scales; else [N] FP32 row scales. */
sioq_status_t sioq_gemm_i8_blk128_ref(const int8_t *act_i8, const float *act_scales_blk128,
                                      const int8_t *w_i8, const float *w_scales,
                                      bool w_per_blk128,
                                      uint32_t M, uint32_t N, uint32_t K,
                                      float *out_C);

/* =========================================================================
 * SIOQ v0.9.6 (W7): Gated Breakthrough Primitives
 *   - W7.1: Warp-Indexed Lossless L0_BF16_TOP3 GEMV reference (0-bit exact BF16)
 *   - W7.2: FP8 E4M3FN Exponent-Folded MXFP4 Pre-Shift (spread <= 11, 4-op SWAR, 0-ULP)
 *   - W7.3: ROT_H128 + MXFP4 + RM(1,3) (4.78 bpw) Encoder / Decoder for Dual-QMMA.SF
 * ========================================================================= */

/* W7.1: Exact tile-indexed L0_BF16_TOP3 M=1 GEMV CPU reference (K % 128 == 0). */
sioq_status_t sioq_l0_bf16_top3_gemv_ref(const float   *x_f32,
                                         const uint8_t *raw_sm,
                                         const uint8_t *exp_stream,
                                         size_t         exp_bytes,
                                         uint32_t       N,
                                         uint32_t       K,
                                         float         *out_y);

/* W7.2: 4-op SWAR E2M1x4 -> E4M3FNx4 with folded sub-block UE8M0 shift (shift <= 11, 0-ULP).
 *       u4_in_bytes: 4 E2M1 nibbles placed in the low 4 bits of each byte. */
static inline uint32_t sioq_e2m1x4_to_e4m3x4_shifted(uint32_t u4_in_bytes, uint32_t shift_sb) {
    const uint32_t sign   = (u4_in_bytes & 0x08080808u) << 4u;
    const uint32_t mag    = (u4_in_bytes & 0x07070707u);
    const uint32_t is_sub = (mag & ~((mag >> 1u) | (mag >> 2u))) & 0x01010101u;
    const uint32_t nz     = (mag | (mag >> 1u) | (mag >> 2u)) & 0x01010101u;
    const uint32_t base   = 0x60u - (shift_sb << 3u);
    return sign | ((nz * base) + (mag << 2u) - (is_sub << 2u));
}

/* Fold a 128-weight MXFP4 block (64B nibbles + 4 UE8M0 scales) into 128 E4M3FN bytes
 * sharing ONE super-block scale 2^(e_max - 127 - 6). Returns SIOQ_ERR_OVERFLOW if spread > 11. */
sioq_status_t sioq_mxfp4_preshift_fp8_e4m3_block128(const uint8_t *w_e2m1_64b,
                                                    const uint8_t  ue8m0_4[4],
                                                    uint8_t        out_e4m3_128[128],
                                                    uint8_t       *out_super_ue8m0,
                                                    float         *out_super_scale);

/* W7.3: ROT_H128 + MXFP4 (4.25 bpw) + RM(1,3) (+0.50 bpw) -> 4.78 bpw Encoder / Decoder.
 *       Dual-QMMA.SF compatible: W_rot ~= W_mxfp4 + row_delta_f16[r] * H_rm13. */
sioq_status_t sioq_mxfp4_rm13_encode(const float     *W,
                                     uint32_t         rows,
                                     uint32_t         cols,
                                     sioq_rotation_t  rot_mode,
                                     uint64_t         rot_seed,
                                     uint8_t         *out_e2m1,
                                     uint8_t         *out_ue8m0,
                                     uint8_t         *out_rm13_nibbles,
                                     uint16_t        *out_row_delta_f16);

sioq_status_t sioq_mxfp4_rm13_decode(const uint8_t   *w_e2m1,
                                     const uint8_t   *w_ue8m0,
                                     const uint8_t   *rm13_nibbles,
                                     const uint16_t  *row_delta_f16,
                                     uint32_t         rows,
                                     uint32_t         cols,
                                     sioq_rotation_t  rot_mode,
                                     uint64_t         rot_seed,
                                     float           *out_W);

/* =========================================================================
 * P5 Offline Packer Upgrades:
 *   - Symmetric INT8-g32 Dense Trunk Codec (SIOQ_TIER_HI8 + SIOQ_SCALE_G32_FP16_A8,
 *     ROT_NONE, symmetric [-127..+127] with optional 8-cand scale search & FP64 imatrix-ALS)
 *   - Lossless C12 12.25-bit BF16 Exponent-Mantissa Packing (0-ULP bit-exact, -23.4% bytes)
 *   - NVFP4 8-Candidate Scale Search (1.0-1.5x) + FP64 imatrix-ALS
 * ========================================================================= */

sioq_status_t sioq_int8_g32_encode(const float  *W,
                                   const double *imatrix_diag,
                                   uint32_t      rows,
                                   uint32_t      cols,
                                   uint32_t      scale_search_cands,
                                   uint32_t      als_iters,
                                   int8_t       *out_codes,
                                   uint16_t     *out_scales_f16);

sioq_status_t sioq_int8_g32_decode(const int8_t   *codes,
                                   const uint16_t *scales_f16,
                                   uint32_t        rows,
                                   uint32_t        cols,
                                   float          *out_W);

/* Lossless C12 12.25-bit BF16 Packing (0-ULP bit-exact for every uint16 BF16 pattern) */
#define SIOQ_BF16_C12_MAGIC 0x32314353u /* "SC12" LE */

size_t sioq_bf16_c12_max_bytes(size_t n_elems);

sioq_status_t sioq_bf16_c12_encode(const uint16_t *bf16_in,
                                   size_t          n_elems,
                                   uint8_t        *out_blob,
                                   size_t          out_cap,
                                   size_t         *out_bytes);

sioq_status_t sioq_bf16_c12_decode(const uint8_t  *blob,
                                   size_t          blob_bytes,
                                   size_t          n_elems,
                                   uint16_t       *out_bf16);

/* Wire-compatible OCP NVFP4 encoder with 8-candidate 1.0-1.5x scale search + FP64 imatrix-ALS */
sioq_status_t sioq_nvfp4_imatrix_als_encode(const float  *W,
                                            const double *imatrix_diag,
                                            uint32_t      rows,
                                            uint32_t      cols,
                                            uint32_t      scale_search_cands,
                                            uint32_t      als_iters,
                                            uint8_t      *out_codes,
                                            uint8_t      *out_scales_e4m3,
                                            float        *out_tensor_scale);

#ifdef __cplusplus
}
#endif

#endif /* SIOQ_MATH_H */
