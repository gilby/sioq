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
 * - Orthonormal 1D / 2D FWHT-128 with deterministic random diagonal signs
 * - Procedural 16-bit hash codebooks (EXL3 / EXLR8-E4M3) -> fp16 / fp32
 * - Verified 2-op SWAR uniform 4-bit -> int8 unpack: (n + 0x78) ^ 0x80 == n - 8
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

/* Procedural 16-bit state -> normalized float codebook value (RMS ~= 1.0)
 * Uses clean-room Irwin-Hall / Gaussian-shaped 16-bit mixing hash, or
 * SIOQ_CB_POP7_I8 septenary popcount(mix16(s) >> 26) - 3 in {-3..+3}. */
float sioq_codebook_eval(uint16_t state16, sioq_codebook_t cb);

/* Direct-to-INT8 septenary POP7 codebook (SIOQ_CB_POP7):
 *   m = ((uint32_t)state16 * 0xCBAC1FEDu + 0x9E3779B9u) >> 26u  (6 mixed bits)
 *   q = popcount(m) - 3 in {-3, -2, -1, 0, +1, +2, +3} (Binomial(6, 0.5) - 3, RMS = sqrt(1.5))
 * Zero-LUT, 1-IMAD + popcount across Metal, CUDA, HIP, and Vulkan. */
static inline int8_t sioq_pop7_eval_i8(uint16_t state16) {
    const uint32_t m = ((uint32_t)state16 * 0xCBAC1FEDu + 0x9E3779B9u) >> 26u;
#if defined(__GNUC__) || defined(__clang__)
    return (int8_t)((int)__builtin_popcount(m) - 3);
#else
    uint32_t c = m - ((m >> 1u) & 0x55u);
    c = (c & 0x33u) + ((c >> 2u) & 0x33u);
    return (int8_t)((int)((c + (c >> 4u)) & 0x0Fu) - 3);
#endif
}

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

/* Unified direct-INT8 codebook evaluator (POP25 / POP7). */
static inline int8_t sioq_cb_eval_i8(uint16_t state16, sioq_codebook_t cb) {
    if (cb == SIOQ_CB_POP25) return sioq_pop25_eval_i8(state16);
    if (cb == SIOQ_CB_POP7)  return sioq_pop7_eval_i8(state16);
    return 0;
}

/* Fill 65536-entry LUT (or 4096-entry for 12-bit state shifted left by 4) */
void sioq_codebook_fill_lut16(sioq_codebook_t cb, float *lut_65536);
void sioq_codebook_fill_lut12(sioq_codebook_t cb, float *lut_4096);

/* IEEE 754 binary16 <-> float32 exact conversion */
uint16_t sioq_f32_to_f16(float x);
float    sioq_f16_to_f32(uint16_t h);

/* Verified 2-op SWAR 4-bit unsigned [0..15] -> signed int8 [-8..+7] across 4 packed lanes */
static inline uint32_t sioq_swar_u4_to_i8x4(uint32_t nibbles_in_bytes) {
    /* Each byte in nibbles_in_bytes holds a value in 0..15.
     * (x + 0x78) ^ 0x80 maps 0..15 -> 0xF8..0xFF, 0x00..0x07 == (int8_t)(x - 8). */
    return (nibbles_in_bytes + 0x78787878u) ^ 0x80808080u;
}

/* Pre-M5 lane remap permutation S(l) */
static inline uint32_t sioq_lane_remap_m1_m4(uint32_t lane) {
    return (lane & ~9u) | ((lane >> 3u) & 1u) | ((lane & 1u) << 3u);
}

/* Coalesced 32-lane stripe packing for a 32x128 super-group.
 * Input:  lane_words[32][nw], where nw = (128 * rate_q4 / 4) / 32 = rate_q4 (8..16 uint32 words/lane).
 * Output: striped_out[nw * 32] laid out in coalesced uint4/uint2/uint stripes across 32 lanes
 *         so lane l reads contiguous 128B/64B/32B cache lines with zero stride waste. */
void sioq_stripe_pack_32x128(const uint32_t *lane_words,
                             sioq_rate_q4_t rate_q4,
                             uint32_t *striped_out);

void sioq_stripe_unpack_32x128(const uint32_t *striped_in,
                               sioq_rate_q4_t rate_q4,
                               uint32_t *lane_words_out);

/* Reference P3 uniform 4-bit quantization (per-row symmetric [-8..+7] with row fp32 scale) */
sioq_status_t sioq_quantize_p3_uniform4(const float *W, uint32_t rows, uint32_t cols,
                                        uint8_t *out_packed_u4, float *out_row_scales);

void sioq_dequantize_p3_uniform4(const uint8_t *packed_u4, const float *row_scales,
                                 uint32_t rows, uint32_t cols, float *out_W);

/* Two-sided 2D FWHT-128 rotated Profile P3 uniform-4b quantizer/dequantizer
 * (rows % 128 == 0, cols % 128 == 0). Crushes outlier kurtosis before 4-bit
 * uniform row scaling, lifting outlier-layer SNR from ~10 dB to >16.5 dB. */
sioq_status_t sioq_quantize_p3_uniform4_rot(const float *W, uint32_t rows, uint32_t cols,
                                            uint64_t seed_left, uint64_t seed_right,
                                            uint8_t *out_packed_u4, float *out_row_scales);

void sioq_dequantize_p3_uniform4_rot(const uint8_t *packed_u4, const float *row_scales,
                                     uint32_t rows, uint32_t cols,
                                     uint64_t seed_left, uint64_t seed_right,
                                     float *out_W);

/* SIOQ v6 pair_major tile reorder: [IT][OT][n] <-> [OT/2][IT][2][n] (halfword units)
 * Matches Sushi STQ / EXL3 pair_major so an output tile pair's full K run is contiguous. */
sioq_status_t sioq_tile_to_pair_major(const uint16_t *src_it_ot_n,
                                      uint32_t it, uint32_t ot, uint32_t n_words,
                                      uint16_t *dst_pair_major);

sioq_status_t sioq_tile_from_pair_major(const uint16_t *src_pair_major,
                                        uint32_t it, uint32_t ot, uint32_t n_words,
                                        uint16_t *dst_it_ot_n);

/* SIOQ v6 subnormal MMA *4096 epilogue fold helper (0-ULP exact across normal fp16 range):
 * encodes w_sub = (fp16)(w * 2^-12) so MMA accumulates w_sub and fp32 epilogue restores * 4096.0f. */
static inline uint16_t sioq_subnormal4096_encode_f16(float w) {
    return sioq_f32_to_f16(w * (1.0f / 4096.0f));
}

static inline float sioq_subnormal4096_epilogue_f32(float acc_sub) {
    return acc_sub * 4096.0f;
}

/* =========================================================================
 * SIOQ v6.3: Direct-INT8 Trellis (SyAv t2..t3 + Split-Trellis Q2/Q3 t3p5..t6),
 *            Row-Wise Trellis Tables (packedrow), & Wide 2-Sided FWHT (<=4096)
 * ========================================================================= */

typedef struct {
    sioq_u8_code_id_t code_id;
    const char       *name;
    sioq_rate_q4_t    rate_q4;
    sioq_codebook_t   codebook;
    uint32_t          L;           /* state window bits (24 or 32) */
    uint32_t          kS;          /* total bits per 4-weight step */
    uint32_t          W;           /* uint32 words per 256-value (16x16) tile */
    int32_t           centre256;   /* centre c = centre256 / 256 */
    uint32_t          kS_c;        /* coarse bits/step (0 for monolithic SyAv) */
    uint32_t          f_bits;      /* fine bits/weight (0, 2, 3, or 4) */
    uint32_t          is_q2;       /* 1 for Q2 (t3p5), 0 for Q3 (t4..t6) */
    uint32_t          sc;          /* coarse scale multiplier */
    uint32_t          delta;       /* fine scale multiplier */
    float             default_unit;/* default fp32 unit */
} sioq_u8_trellis_spec_t;

const sioq_u8_trellis_spec_t *sioq_u8_trellis_spec(sioq_u8_code_id_t code_id);

/* 3-op SyAv direct-u8 word decoder (4 packed uint8 weights per step; t2, t2p5, t3) */
static inline uint32_t sioq_syav_word(uint32_t x, uint32_t phase) {
    static const uint32_t K[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
    const uint32_t r1 = x * K[phase & 3u];
    return (r1 & 0x87878787u) * 0x11u + r1;
}

/* Split-trellis coarse Q2 (1 mul, 0..30) and Q3 (2 muls, 0..45) decoders */
static inline uint32_t sioq_split_q2_coarse(uint32_t x, uint32_t phase) {
    static const uint32_t K0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
    const uint32_t A = x * K0[phase & 3u];
    return (A & 0x0F0F0F0Fu) + ((A >> 4u) & 0x0F0F0F0Fu);
}

static inline uint32_t sioq_split_q3_coarse(uint32_t x, uint32_t phase) {
    static const uint32_t K0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
    static const uint32_t K1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};
    const uint32_t A = x * K0[phase & 3u];
    const uint32_t B = x * K1[phase & 3u];
    return (A & 0x0F0F0F0Fu) + ((A >> 4u) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
}

/* Verify zero unused pad bits for any ring of nvals = 32*m values */
bool sioq_u8_trellis_check_pad_bits(sioq_u8_code_id_t code_id,
                                    const uint32_t *words,
                                    uint32_t nvals);

/* Decode one circular ring of nvals = 32*m values (256 for 16x16 tile) -> q[nvals] uint8 */
sioq_status_t sioq_u8_trellis_decode_ring(sioq_u8_code_id_t code_id,
                                          const uint32_t *words,
                                          uint32_t nvals,
                                          uint8_t *out_q);

/* Row word count & row-wise lookup table decoder (packedrow, d % 32 == 0) */
uint32_t sioq_u8_trellis_row_words(sioq_u8_code_id_t code_id, uint32_t d);

sioq_status_t sioq_u8_trellis_decode_packed_rows(sioq_u8_code_id_t code_id,
                                                 const uint32_t *row_streams,
                                                 const uint16_t *row_scales_f16,
                                                 float unit,
                                                 uint32_t rows,
                                                 uint32_t d,
                                                 float *out_f32);

/* Exact A8 integer GEMM reference (matches M5 Metal 4.1 int8xint8 NAX kernel 0-ULP):
 *   qs = (int8_t)(q ^ 0x80) = q - 128
 *   acc_s = sum_j a_j * qs_j
 *   y_tilde[r, n] = ((256 * acc_s + (32768 - c256) * sum_a) / 256) * a_sc[r] * unit * s_row[n] */
sioq_status_t sioq_u8_trellis_gemm_a8_ref(sioq_u8_code_id_t code_id,
                                          const int8_t *A_i8,
                                          const float *act_row_scales,
                                          const int32_t *act_row_sums,
                                          const uint32_t *W_tiles,
                                          const uint16_t *w_row_scales_f16,
                                          float unit,
                                          uint32_t M, uint32_t N, uint32_t K,
                                          float *out_C);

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

/* Legacy v0.8 inline aliases */
static inline int8_t sioq_hint6_u6_to_i8(uint8_t u6) {
    return sioq_hi6_u6_to_i8(u6);
}
static inline uint32_t sioq_hint6_u6x4_to_i8x4(uint32_t u6_in_bytes) {
    return sioq_hi6_u6x4_to_i8x4(u6_in_bytes);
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
float  sioq_hint4_log4_subscale(uint8_t code4);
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

/* HI4 encode/unpack/decode/GEMM (supports HI4_G128_U4, HI4_ROW_U4, and legacy LOG4_SUB16).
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

/* Legacy v0.8 HINT6/HINT4 compatibility wrappers (delegating to sioq_hi6_* / sioq_hi4_*) */
int8_t sioq_hint4_subscale_to_i8(int8_t q4, uint8_t sub_code4, sioq_scale_mode_t scale_mode);

sioq_status_t sioq_hint6_encode(const float *W, uint32_t rows, uint32_t cols,
                                sioq_scale_mode_t scale_mode, uint64_t rot_seed,
                                uint8_t *out_codes, uint16_t *out_scales_f16);

sioq_status_t sioq_hint6_unpack_i8(const uint8_t *codes, uint32_t rows, uint32_t cols,
                                   int8_t *out_w_i8);

sioq_status_t sioq_hint6_decode(const uint8_t *codes, const uint16_t *scales_f16,
                                uint32_t rows, uint32_t cols,
                                sioq_scale_mode_t scale_mode, uint64_t rot_seed,
                                float *out_W);

sioq_status_t sioq_hint6_gemm_a8_ref(const int8_t *A_i8, const float *act_row_scales,
                                     const uint8_t *codes, const uint16_t *scales_f16,
                                     sioq_scale_mode_t scale_mode,
                                     uint32_t M, uint32_t N, uint32_t K,
                                     float *out_C);

sioq_status_t sioq_hint4_encode(const float *W, uint32_t rows, uint32_t cols,
                                sioq_scale_mode_t scale_mode, uint64_t rot_seed,
                                uint8_t *out_codes, uint8_t *out_subscales,
                                uint16_t *out_super_f16);

sioq_status_t sioq_hint4_unpack_i8(const uint8_t *codes, const uint8_t *subscales,
                                   uint32_t rows, uint32_t cols,
                                   sioq_scale_mode_t scale_mode,
                                   int8_t *out_w_i8);

sioq_status_t sioq_hint4_decode(const uint8_t *codes, const uint8_t *subscales,
                                const uint16_t *super_f16,
                                uint32_t rows, uint32_t cols,
                                sioq_scale_mode_t scale_mode, uint64_t rot_seed,
                                float *out_W);

sioq_status_t sioq_hint4_gemm_a8_ref(const int8_t *A_i8, const float *act_row_scales,
                                     const uint8_t *codes, const uint8_t *subscales,
                                     const uint16_t *super_f16,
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
