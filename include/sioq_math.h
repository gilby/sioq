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
 * - Procedural 16-bit codebooks: POP25 (universal direct-INT8) & EXL3_HASH16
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

/* Procedural 16-bit state -> float codebook value (POP25 or EXL3_HASH16). */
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

/* Direct-INT8 codebook evaluator (POP25). */
static inline int8_t sioq_cb_eval_i8(uint16_t state16, sioq_codebook_t cb) {
    if (cb == SIOQ_CB_POP25) return sioq_pop25_eval_i8(state16);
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

#ifdef __cplusplus
}
#endif

#endif /* SIOQ_MATH_H */
