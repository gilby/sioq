#include "sioq_math.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* SplitMix64 deterministic PRNG for reproducible 2D FWHT diagonal signs */
static inline uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

void sioq_gen_signs(uint64_t seed, size_t len, float *out_signs) {
    uint64_t st = seed;
    uint64_t bits = 0;
    for (size_t i = 0; i < len; i++) {
        if ((i & 63u) == 0u) {
            bits = splitmix64_next(&st);
        }
        out_signs[i] = ((bits >> (i & 63u)) & 1ULL) ? 1.0f : -1.0f;
    }
}

/* Orthonormal 1D Fast Walsh-Hadamard Transform of length 128 (7 butterfly stages).
 * Normalization factor = 1 / sqrt(128) = 0.088388347648318443f. */
void sioq_fwht128_1d(float *x) {
    const float inv_sqrt128 = 0.088388347648318443f;
    for (uint32_t h = 1; h < 128; h <<= 1) {
        const uint32_t step = h << 1;
        for (uint32_t i = 0; i < 128; i += step) {
            for (uint32_t j = 0; j < h; j++) {
                float u = x[i + j];
                float v = x[i + j + h];
                x[i + j]     = u + v;
                x[i + j + h] = u - v;
            }
        }
    }
    for (uint32_t i = 0; i < 128; i++) {
        x[i] *= inv_sqrt128;
    }
}

void sioq_fwht128_1d_signed(const float *in, const float *signs, float *out) {
    for (uint32_t i = 0; i < 128; i++) {
        out[i] = in[i] * signs[i];
    }
    sioq_fwht128_1d(out);
}

/* Forward: W_rot = H_128 * diag(D_L) * W * diag(D_R) * H_128 */
void sioq_fwht128_2d_forward(float *tile,
                             const float *signs_left,
                             const float *signs_right) {
    /* Step 1: Multiply columns by D_R and apply H_128 across each row */
    for (uint32_t r = 0; r < 128; r++) {
        float *row = tile + (size_t)r * 128u;
        for (uint32_t c = 0; c < 128; c++) {
            row[c] *= signs_right[c];
        }
        sioq_fwht128_1d(row);
    }
    /* Step 2: Multiply rows by D_L and apply H_128 across each column */
    float col[128];
    for (uint32_t c = 0; c < 128; c++) {
        for (uint32_t r = 0; r < 128; r++) {
            col[r] = tile[(size_t)r * 128u + c] * signs_left[r];
        }
        sioq_fwht128_1d(col);
        for (uint32_t r = 0; r < 128; r++) {
            tile[(size_t)r * 128u + c] = col[r];
        }
    }
}

/* Inverse: W = diag(D_L) * H_128 * W_rot * H_128 * diag(D_R)
 * Since H_128 is symmetric and orthonormal (H_128^2 = I) and D^2 = I. */
void sioq_fwht128_2d_inverse(float *tile,
                             const float *signs_left,
                             const float *signs_right) {
    /* Step 1: Apply H_128 across each column and multiply by D_L */
    float col[128];
    for (uint32_t c = 0; c < 128; c++) {
        for (uint32_t r = 0; r < 128; r++) {
            col[r] = tile[(size_t)r * 128u + c];
        }
        sioq_fwht128_1d(col);
        for (uint32_t r = 0; r < 128; r++) {
            tile[(size_t)r * 128u + c] = col[r] * signs_left[r];
        }
    }
    /* Step 2: Apply H_128 across each row and multiply by D_R */
    for (uint32_t r = 0; r < 128; r++) {
        float *row = tile + (size_t)r * 128u;
        sioq_fwht128_1d(row);
        for (uint32_t c = 0; c < 128; c++) {
            row[c] *= signs_right[c];
        }
    }
}

double sioq_excess_kurtosis(const float *x, size_t n) {
    if (n < 2) return 0.0;
    double mean = 0.0;
    for (size_t i = 0; i < n; i++) mean += (double)x[i];
    mean /= (double)n;
    double m2 = 0.0, m4 = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d = (double)x[i] - mean;
        double d2 = d * d;
        m2 += d2;
        m4 += d2 * d2;
    }
    m2 /= (double)n;
    m4 /= (double)n;
    if (m2 <= 1e-30) return 0.0;
    return (m4 / (m2 * m2)) - 3.0;
}

/* Round float to E4M3FN representable value (for EXLR8-E4M3 codebook mode) */
static float round_to_e4m3(float v) {
    float av = fabsf(v);
    if (av == 0.0f) return 0.0f;
    if (av > 448.0f) return copysignf(448.0f, v);
    int exp;
    float mant = frexpf(av, &exp); /* av = mant * 2^exp, mant in [0.5, 1.0) */
    int e = exp - 1;               /* unbiased exponent: av = (2*mant) * 2^e */
    if (e < -6) {
        /* Subnormal E4M3: step = 2^-9 */
        float q = roundf(av * 512.0f) * (1.0f / 512.0f);
        return copysignf(q, v);
    }
    /* Normal E4M3: 3 mantissa bits (8 steps between 1.0 and 2.0) */
    float m = mant * 2.0f; /* in [1.0, 2.0) */
    float mq = roundf((m - 1.0f) * 8.0f) * 0.125f + 1.0f;
    return copysignf(ldexpf(mq, e), v);
}

uint16_t sioq_f32_to_f16(float x) {
#if defined(__aarch64__) || defined(__ARM_FP16_FORMAT_IEEE)
    __fp16 h = (__fp16)x;
    uint16_t bits;
    memcpy(&bits, &h, sizeof(bits));
    return bits;
#else
    uint32_t f;
    memcpy(&f, &x, sizeof(f));
    uint32_t sign = (f >> 16u) & 0x8000u;
    int32_t  exp  = (int32_t)((f >> 23u) & 0xFFu) - 127 + 15;
    uint32_t frac = f & 0x007FFFFFu;
    if ((f & 0x7FFFFFFFu) == 0u) return (uint16_t)sign;
    if (((f >> 23u) & 0xFFu) == 0xFFu) {
        return (uint16_t)(sign | 0x7C00u | (frac ? ((frac >> 13u) | 1u) : 0u));
    }
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        uint32_t m = frac | 0x00800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t round_bit = 1u << (shift - 1u);
        uint32_t rem = m & ((1u << shift) - 1u);
        uint32_t q = m >> shift;
        if (rem > round_bit || (rem == round_bit && (q & 1u))) q++;
        return (uint16_t)(sign | q);
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    uint32_t round_bit = 0x00001000u;
    uint32_t rem = frac & 0x00001FFFu;
    uint32_t q = frac >> 13u;
    if (rem > round_bit || (rem == round_bit && (q & 1u))) {
        q++;
        if (q == 0x0400u) {
            q = 0u;
            exp++;
            if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
        }
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10u) | q);
#endif
}

float sioq_f16_to_f32(uint16_t bits) {
#if defined(__aarch64__) || defined(__ARM_FP16_FORMAT_IEEE)
    __fp16 h;
    memcpy(&h, &bits, sizeof(h));
    return (float)h;
#else
    uint32_t sign = (uint32_t)(bits & 0x8000u) << 16u;
    uint32_t exp  = (bits >> 10u) & 0x1Fu;
    uint32_t frac = bits & 0x03FFu;
    uint32_t out;
    if (exp == 0u) {
        if (frac == 0u) {
            out = sign;
        } else {
            int32_t e = -14;
            while ((frac & 0x0400u) == 0u) {
                frac <<= 1u;
                e--;
            }
            frac &= 0x03FFu;
            out = sign | ((uint32_t)(e + 127) << 23u) | (frac << 13u);
        }
    } else if (exp == 31u) {
        out = sign | 0x7F800000u | (frac << 13u);
    } else {
        out = sign | ((exp + 112u) << 23u) | (frac << 13u);
    }
    float f;
    memcpy(&f, &out, sizeof(f));
    return f;
#endif
}

/* Clean-room 1-multiply half2 sum procedural 16-bit codebook (mean ~= 0, RMS = 1.24411, max/rms = 3.174).
 * Exact same 4-instruction arithmetic as metal/sioq_common.h:sioq_hash16_to_half().
 * SIOQ v6 also supports:
 *   - SIOQ_CB_TFQ5_WEYL16       : Weyl Golden-Angle (mul = 0x61C88647, seed = 0x5A5A) Gaussian mix -> fp16
 *   - SIOQ_CB_STQ_SUBNORMAL4096 : Subnormal 1/4096 scaled fp16 codebook (exact *4096.0f epilogue fold) */
float sioq_codebook_eval(uint16_t state16, sioq_codebook_t cb) {
    if (cb == SIOQ_CB_POP25) {
        /* Exact universal 25-level binomial codebook: popcount(mix16(state16) >> 8) - 12 in {-12..+12}. */
        return (float)sioq_pop25_eval_i8(state16);
    }
    if (cb == SIOQ_CB_POP7) {
        /* Exact septenary binomial codebook: popcount(mix16(state16) >> 26) - 3 in {-3..+3}.
         * Exact integer values (0-ULP in fp16/fp32 and direct-int8 for NAX/WMMA/dp4a). */
        return (float)sioq_pop7_eval_i8(state16);
    }
    if (cb == SIOQ_CB_TFQ5_WEYL16) {
        uint32_t x = ((uint32_t)(state16 ^ 0x5A5Au) * 0x61C88647u) + 0x9E3779B9u;
        x = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
        float h0 = sioq_f16_to_f32((uint16_t)(x & 0xFFFFu));
        float h1 = sioq_f16_to_f32((uint16_t)(x >> 16));
        return sioq_f16_to_f32(sioq_f32_to_f16(h0 + h1));
    }
    if (cb == SIOQ_CB_STQ_SUBNORMAL4096) {
        /* Exact bit-identical subnormal binary16 formula matching
         * metal/sioq_common.h:sioq_stq_subnormal4096_to_half2() * 4096.0f.
         * Each lane is (-1)^s * mant * 2^-24; sum is exact in binary16;
         * post-4096 value is in [-0.49951171875, +0.49951171875] (RMS ~= 0.2041). */
        uint32_t x = ((uint32_t)state16 * 0xCBAC1FEDu) & 0x83FF83FFu;
        float h0 = sioq_f16_to_f32((uint16_t)(x & 0xFFFFu));
        float h1 = sioq_f16_to_f32((uint16_t)(x >> 16));
        float sub_sum = sioq_f16_to_f32(sioq_f32_to_f16(h0 + h1));
        return sub_sum * 4096.0f;
    }
    uint32_t x = (uint32_t)state16 * 0xCBAC1FEDu;
    x = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
    float h0 = sioq_f16_to_f32((uint16_t)(x & 0xFFFFu));
    float h1 = sioq_f16_to_f32((uint16_t)(x >> 16));
    float val = sioq_f16_to_f32(sioq_f32_to_f16(h0 + h1));
    if (cb == SIOQ_CB_EXLR8_E4M3_HASH16) {
        val = sioq_f16_to_f32(sioq_f32_to_f16(round_to_e4m3(val)));
    }
    return val;
}

void sioq_codebook_fill_lut16(sioq_codebook_t cb, float *lut_65536) {
    for (uint32_t s = 0; s < 65536u; s++) {
        lut_65536[s] = sioq_codebook_eval((uint16_t)s, cb);
    }
}

void sioq_codebook_fill_lut12(sioq_codebook_t cb, float *lut_4096) {
    for (uint32_t s = 0; s < 4096u; s++) {
        lut_4096[s] = sioq_codebook_eval((uint16_t)(s << 4), cb);
    }
}

/* Coalesced 32-lane uint4 / uint2 / uint stripe packing for 32x128 super-groups */
void sioq_stripe_pack_32x128(const uint32_t *lane_words,
                             sioq_rate_q4_t rate_q4,
                             uint32_t *striped_out) {
    const uint32_t nw = (uint32_t)rate_q4; /* 8..16 words per lane */
    uint32_t w_off = 0;
    uint32_t out_off = 0;

    /* 1. Full uint4 stripes (4 words per lane = 512 bytes per stripe) */
    while (w_off + 4u <= nw) {
        for (uint32_t lane = 0; lane < 32u; lane++) {
            const uint32_t *src = lane_words + lane * nw + w_off;
            striped_out[out_off + lane * 4u + 0u] = src[0];
            striped_out[out_off + lane * 4u + 1u] = src[1];
            striped_out[out_off + lane * 4u + 2u] = src[2];
            striped_out[out_off + lane * 4u + 3u] = src[3];
        }
        w_off += 4u;
        out_off += 128u;
    }
    /* 2. Optional uint2 stripe (2 words per lane = 256 bytes) */
    if (w_off + 2u <= nw) {
        for (uint32_t lane = 0; lane < 32u; lane++) {
            const uint32_t *src = lane_words + lane * nw + w_off;
            striped_out[out_off + lane * 2u + 0u] = src[0];
            striped_out[out_off + lane * 2u + 1u] = src[1];
        }
        w_off += 2u;
        out_off += 64u;
    }
    /* 3. Optional uint stripe (1 word per lane = 128 bytes) */
    if (w_off + 1u <= nw) {
        for (uint32_t lane = 0; lane < 32u; lane++) {
            striped_out[out_off + lane] = lane_words[lane * nw + w_off];
        }
    }
}

void sioq_stripe_unpack_32x128(const uint32_t *striped_in,
                               sioq_rate_q4_t rate_q4,
                               uint32_t *lane_words_out) {
    const uint32_t nw = (uint32_t)rate_q4;
    uint32_t w_off = 0;
    uint32_t in_off = 0;

    while (w_off + 4u <= nw) {
        for (uint32_t lane = 0; lane < 32u; lane++) {
            uint32_t *dst = lane_words_out + lane * nw + w_off;
            dst[0] = striped_in[in_off + lane * 4u + 0u];
            dst[1] = striped_in[in_off + lane * 4u + 1u];
            dst[2] = striped_in[in_off + lane * 4u + 2u];
            dst[3] = striped_in[in_off + lane * 4u + 3u];
        }
        w_off += 4u;
        in_off += 128u;
    }
    if (w_off + 2u <= nw) {
        for (uint32_t lane = 0; lane < 32u; lane++) {
            uint32_t *dst = lane_words_out + lane * nw + w_off;
            dst[0] = striped_in[in_off + lane * 2u + 0u];
            dst[1] = striped_in[in_off + lane * 2u + 1u];
        }
        w_off += 2u;
        in_off += 64u;
    }
    if (w_off + 1u <= nw) {
        for (uint32_t lane = 0; lane < 32u; lane++) {
            lane_words_out[lane * nw + w_off] = striped_in[in_off + lane];
        }
    }
}

sioq_status_t sioq_quantize_p3_uniform4(const float *W, uint32_t rows, uint32_t cols,
                                        uint8_t *out_packed_u4, float *out_row_scales) {
    if (!W || !out_packed_u4 || !out_row_scales || (cols & 1u) != 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (cols > SIOQ_INT8_K_MAX) {
        return SIOQ_ERR_OVERFLOW;
    }
    const size_t row_bytes = cols / 2u;
    for (uint32_t r = 0; r < rows; r++) {
        const float *row = W + (size_t)r * cols;
        float amax = 0.0f;
        for (uint32_t c = 0; c < cols; c++) {
            if (!isfinite(row[c])) continue;
            float av = fabsf(row[c]);
            if (av > amax) amax = av;
        }
        float scale = (amax > 0.0f) ? (amax / 7.0f) : 1.0f;
        float inv_scale = 1.0f / scale;
        out_row_scales[r] = scale;
        uint8_t *dst = out_packed_u4 + (size_t)r * row_bytes;
        for (uint32_t c = 0; c < cols; c += 2u) {
            float v0 = isfinite(row[c]) ? (row[c] * inv_scale) : 0.0f;
            float v1 = isfinite(row[c + 1u]) ? (row[c + 1u] * inv_scale) : 0.0f;
            if (!isfinite(v0)) v0 = 0.0f;
            if (!isfinite(v1)) v1 = 0.0f;
            if (v0 < -8.0f) v0 = -8.0f; else if (v0 > 7.0f) v0 = 7.0f;
            if (v1 < -8.0f) v1 = -8.0f; else if (v1 > 7.0f) v1 = 7.0f;
            int q0 = (int)lrintf(v0);
            int q1 = (int)lrintf(v1);
            if (q0 < -8) q0 = -8; else if (q0 > 7) q0 = 7;
            if (q1 < -8) q1 = -8; else if (q1 > 7) q1 = 7;
            uint8_t n0 = (uint8_t)(q0 + 8);
            uint8_t n1 = (uint8_t)(q1 + 8);
            dst[c >> 1] = (uint8_t)((n0 & 0x0Fu) | ((n1 & 0x0Fu) << 4));
        }
    }
    return SIOQ_OK;
}

void sioq_dequantize_p3_uniform4(const uint8_t *packed_u4, const float *row_scales,
                                 uint32_t rows, uint32_t cols, float *out_W) {
    const size_t row_bytes = cols / 2u;
    for (uint32_t r = 0; r < rows; r++) {
        const uint8_t *src = packed_u4 + (size_t)r * row_bytes;
        float *dst = out_W + (size_t)r * cols;
        const float sc = row_scales[r];
        uint32_t c = 0;
        /* Process 8 weights (4 bytes) at a time using verified 2-op SWAR unpack */
        for (; c + 8u <= cols; c += 8u) {
            uint32_t word;
            memcpy(&word, src + (c >> 1), 4);
            uint32_t lo_nib = word & 0x0F0F0F0Fu;
            uint32_t hi_nib = (word >> 4) & 0x0F0F0F0Fu;
            uint32_t lo_i8 = sioq_swar_u4_to_i8x4(lo_nib);
            uint32_t hi_i8 = sioq_swar_u4_to_i8x4(hi_nib);
            for (uint32_t k = 0; k < 4u; k++) {
                int8_t v0 = (int8_t)((lo_i8 >> (8u * k)) & 0xFFu);
                int8_t v1 = (int8_t)((hi_i8 >> (8u * k)) & 0xFFu);
                dst[c + 2u * k]      = (float)v0 * sc;
                dst[c + 2u * k + 1u] = (float)v1 * sc;
            }
        }
        for (; c < cols; c += 2u) {
            uint8_t byte = src[c >> 1];
            int8_t v0 = (int8_t)((byte & 0x0Fu) - 8);
            int8_t v1 = (int8_t)(((byte >> 4) & 0x0Fu) - 8);
            dst[c]      = (float)v0 * sc;
            dst[c + 1u] = (float)v1 * sc;
        }
    }
}

sioq_status_t sioq_quantize_p3_uniform4_rot(const float *W, uint32_t rows, uint32_t cols,
                                            uint64_t seed_left, uint64_t seed_right,
                                            uint8_t *out_packed_u4, float *out_row_scales) {
    if (!W || !out_packed_u4 || !out_row_scales ||
        (rows & 127u) != 0u || (cols & 127u) != 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (cols > SIOQ_INT8_K_MAX) {
        return SIOQ_ERR_OVERFLOW;
    }
    float *rot   = (float *)malloc((size_t)rows * (size_t)cols * sizeof(float));
    float *sgn_l = (float *)malloc((size_t)rows * sizeof(float));
    float *sgn_r = (float *)malloc((size_t)cols * sizeof(float));
    if (!rot || !sgn_l || !sgn_r) {
        free(rot);
        free(sgn_l);
        free(sgn_r);
        return SIOQ_ERR_OOM;
    }
    float tile[128 * 128];
    sioq_gen_signs(seed_left,  rows, sgn_l);
    sioq_gen_signs(seed_right, cols, sgn_r);
    for (uint32_t br = 0; br < rows; br += 128u) {
        for (uint32_t bc = 0; bc < cols; bc += 128u) {
            for (uint32_t r = 0; r < 128u; r++) {
                memcpy(tile + r * 128u, W + (size_t)(br + r) * cols + bc, 128u * sizeof(float));
            }
            sioq_fwht128_2d_forward(tile, sgn_l + br, sgn_r + bc);
            for (uint32_t r = 0; r < 128u; r++) {
                memcpy(rot + (size_t)(br + r) * cols + bc, tile + r * 128u, 128u * sizeof(float));
            }
        }
    }
    sioq_status_t st = sioq_quantize_p3_uniform4(rot, rows, cols, out_packed_u4, out_row_scales);
    free(rot);
    free(sgn_l);
    free(sgn_r);
    return st;
}

void sioq_dequantize_p3_uniform4_rot(const uint8_t *packed_u4, const float *row_scales,
                                     uint32_t rows, uint32_t cols,
                                     uint64_t seed_left, uint64_t seed_right,
                                     float *out_W) {
    if (!packed_u4 || !row_scales || !out_W ||
        (rows & 127u) != 0u || (cols & 127u) != 0u ||
        rows == 0u || cols == 0u) {
        return;
    }
    float *sgn_l = (float *)malloc((size_t)rows * sizeof(float));
    float *sgn_r = (float *)malloc((size_t)cols * sizeof(float));
    if (!sgn_l || !sgn_r) {
        free(sgn_l);
        free(sgn_r);
        return;
    }
    sioq_dequantize_p3_uniform4(packed_u4, row_scales, rows, cols, out_W);
    float tile[128 * 128];
    sioq_gen_signs(seed_left,  rows, sgn_l);
    sioq_gen_signs(seed_right, cols, sgn_r);
    for (uint32_t br = 0; br < rows; br += 128u) {
        for (uint32_t bc = 0; bc < cols; bc += 128u) {
            for (uint32_t r = 0; r < 128u; r++) {
                memcpy(tile + r * 128u, out_W + (size_t)(br + r) * cols + bc, 128u * sizeof(float));
            }
            sioq_fwht128_2d_inverse(tile, sgn_l + br, sgn_r + bc);
            for (uint32_t r = 0; r < 128u; r++) {
                memcpy(out_W + (size_t)(br + r) * cols + bc, tile + r * 128u, 128u * sizeof(float));
            }
        }
    }
    free(sgn_l);
    free(sgn_r);
}

sioq_status_t sioq_tile_to_pair_major(const uint16_t *src_it_ot_n,
                                      uint32_t it, uint32_t ot, uint32_t n_words,
                                      uint16_t *dst_pair_major) {
    if (!src_it_ot_n || !dst_pair_major || it == 0u || ot == 0u || (ot & 1u) != 0u || n_words == 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    const uint32_t pairs = ot >> 1u;
    for (uint32_t p = 0u; p < pairs; p++) {
        for (uint32_t i = 0u; i < it; i++) {
            for (uint32_t j = 0u; j < 2u; j++) {
                const uint32_t o = (p << 1u) + j;
                const size_t src_off = ((size_t)i * ot + o) * n_words;
                const size_t dst_off = (((size_t)p * it + i) * 2u + j) * n_words;
                memcpy(dst_pair_major + dst_off, src_it_ot_n + src_off, (size_t)n_words * sizeof(uint16_t));
            }
        }
    }
    return SIOQ_OK;
}

sioq_status_t sioq_tile_from_pair_major(const uint16_t *src_pair_major,
                                        uint32_t it, uint32_t ot, uint32_t n_words,
                                        uint16_t *dst_it_ot_n) {
    if (!src_pair_major || !dst_it_ot_n || it == 0u || ot == 0u || (ot & 1u) != 0u || n_words == 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    const uint32_t pairs = ot >> 1u;
    for (uint32_t p = 0u; p < pairs; p++) {
        for (uint32_t i = 0u; i < it; i++) {
            for (uint32_t j = 0u; j < 2u; j++) {
                const uint32_t o = (p << 1u) + j;
                const size_t src_off = (((size_t)p * it + i) * 2u + j) * n_words;
                const size_t dst_off = ((size_t)i * ot + o) * n_words;
                memcpy(dst_it_ot_n + dst_off, src_pair_major + src_off, (size_t)n_words * sizeof(uint16_t));
            }
        }
    }
    return SIOQ_OK;
}

/* =========================================================================
 * SIOQ v6.3: Direct-INT8 Trellis (SyAv t2..t3 + Split-Trellis Q2/Q3 t3p5..t6),
 *            Row-Wise Trellis Tables (packedrow), & Wide 2-Sided FWHT (<=4096)
 * ========================================================================= */

static const sioq_u8_trellis_spec_t g_u8_trellis_specs[7] = {
    { SIOQ_U8_CODE_T2,   "t2",   SIOQ_RATE_200, SIOQ_CB_SYAV_U8,     32u,  8u, 16u, 32347, 0u, 0u, 0u, 0u, 0u, 0.01878814958035946f },
    { SIOQ_U8_CODE_T2P5, "t2p5", SIOQ_RATE_250, SIOQ_CB_SYAV_U8,     32u, 10u, 20u, 32347, 0u, 0u, 0u, 0u, 0u, 0.020539404824376106f },
    { SIOQ_U8_CODE_T3,   "t3",   SIOQ_RATE_300, SIOQ_CB_SYAV_U8,     32u, 12u, 24u, 32347, 0u, 0u, 0u, 0u, 0u, 0.02089974470436573f },
    { SIOQ_U8_CODE_T3P5, "t3p5", SIOQ_RATE_350, SIOQ_CB_SPLIT_Q2_U8, 24u, 14u, 28u,  5376, 6u, 2u, 1u, 1u, 4u, 0.14546477794647217f },
    { SIOQ_U8_CODE_T4,   "t4",   SIOQ_RATE_400, SIOQ_CB_SPLIT_Q3_U8, 32u, 16u, 32u,  7296, 8u, 2u, 0u, 1u, 4u, 0.12019883841276169f },
    { SIOQ_U8_CODE_T5,   "t5",   SIOQ_RATE_500, SIOQ_CB_SPLIT_Q3_U8, 32u, 20u, 40u, 29312, 8u, 3u, 0u, 4u, 7u, 0.033017490059137344f },
    { SIOQ_U8_CODE_T6,   "t6",   SIOQ_RATE_600, SIOQ_CB_SPLIT_Q3_U8, 32u, 24u, 48u, 28800, 8u, 4u, 0u, 4u, 3u, 0.036778420209884644f },
};

const sioq_u8_trellis_spec_t *sioq_u8_trellis_spec(sioq_u8_code_id_t code_id) {
    if ((uint32_t)code_id < 1u || (uint32_t)code_id > 7u) return NULL;
    return &g_u8_trellis_specs[(uint32_t)code_id - 1u];
}

static inline uint32_t u8_stream_bit(const uint32_t *w, int64_t B, int64_t x) {
    x %= B;
    if (x < 0) x += B;
    return (w[x >> 5] >> (31u - (uint32_t)(x & 31))) & 1u;
}

static inline uint32_t u8_stream_window(const uint32_t *w, int64_t B, int64_t e, uint32_t L) {
    uint32_t s = 0u;
    for (uint32_t i = 0u; i < L; ++i) {
        s = (s << 1u) | u8_stream_bit(w, B, e - (int64_t)L + (int64_t)i);
    }
    return s;
}

static inline uint32_t u8_fine_word(const uint32_t *wf, uint32_t t, uint32_t f_bits) {
    if (f_bits == 2u) {
        return (wf[t >> 2u] >> (2u * (t & 3u))) & 0x03030303u;
    }
    if (f_bits == 3u) {
        const uint32_t g = t >> 3u;
        const uint32_t s = t & 7u;
        switch (s) {
            case 0u: return wf[3u * g + 0u] & 0x07070707u;
            case 1u: return (wf[3u * g + 0u] >> 3u) & 0x07070707u;
            case 2u: return wf[3u * g + 1u] & 0x07070707u;
            case 3u: return (wf[3u * g + 1u] >> 3u) & 0x07070707u;
            case 4u: return wf[3u * g + 2u] & 0x07070707u;
            case 5u: return (wf[3u * g + 2u] >> 3u) & 0x07070707u;
            case 6u: return ((wf[3u * g + 0u] >> 6u) & 0x03030303u) |
                            ((wf[3u * g + 1u] >> 4u) & 0x04040404u);
            default: return ((wf[3u * g + 1u] >> 7u) & 0x01010101u) |
                            ((wf[3u * g + 2u] >> 5u) & 0x06060606u);
        }
    }
    if (f_bits == 4u) {
        const uint32_t u = wf[t >> 1u];
        return (t & 1u) ? ((u >> 4u) & 0x0F0F0F0Fu) : (u & 0x0F0F0F0Fu);
    }
    return 0u;
}

bool sioq_u8_trellis_check_pad_bits(sioq_u8_code_id_t code_id,
                                    const uint32_t *words,
                                    uint32_t nvals) {
    const sioq_u8_trellis_spec_t *sp = sioq_u8_trellis_spec(code_id);
    if (!sp || !words || nvals == 0u || (nvals & 31u) != 0u) return false;
    const uint32_t n_steps = nvals >> 2u;
    if (sp->f_bits > 0u) {
        const uint64_t B_c = (uint64_t)n_steps * (uint64_t)sp->kS_c;
        const uint32_t W_c = (uint32_t)((B_c + 31ULL) >> 5u);
        const uint32_t cpad = (uint32_t)(32ULL * (uint64_t)W_c - B_c);
        return !(cpad > 0u && (words[W_c - 1u] & ((1u << cpad) - 1u)) != 0u);
    }
    const uint64_t B = (uint64_t)n_steps * (uint64_t)sp->kS;
    const uint32_t nw = (uint32_t)((B + 31ULL) >> 5u);
    const uint32_t pad = (uint32_t)(32ULL * (uint64_t)nw - B);
    return !(pad > 0u && (words[nw - 1u] & ((1u << pad) - 1u)) != 0u);
}

sioq_status_t sioq_u8_trellis_decode_ring(sioq_u8_code_id_t code_id,
                                          const uint32_t *words,
                                          uint32_t nvals,
                                          uint8_t *out_q) {
    const sioq_u8_trellis_spec_t *sp = sioq_u8_trellis_spec(code_id);
    if (!sp || !words || !out_q || nvals == 0u || (nvals & 31u) != 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    const uint32_t n_steps = nvals >> 2u;
    if (sp->f_bits > 0u) {
        const int64_t B_c = (int64_t)n_steps * (int64_t)sp->kS_c;
        const uint32_t W_c = (uint32_t)((B_c + 31) >> 5);
        const uint32_t *wf = words + W_c;
        for (uint32_t t = 0u; t < n_steps; ++t) {
            const uint32_t x = u8_stream_window(words, B_c, (int64_t)(t + 1u) * (int64_t)sp->kS_c, sp->L);
            const uint32_t cv = sp->is_q2 ? sioq_split_q2_coarse(x, t) : sioq_split_q3_coarse(x, t);
            const uint32_t fv = u8_fine_word(wf, t, sp->f_bits);
            const uint32_t r = sp->sc * cv + sp->delta * fv;
            out_q[4u * t + 0u] = (uint8_t)(r & 0xFFu);
            out_q[4u * t + 1u] = (uint8_t)((r >> 8u) & 0xFFu);
            out_q[4u * t + 2u] = (uint8_t)((r >> 16u) & 0xFFu);
            out_q[4u * t + 3u] = (uint8_t)((r >> 24u) & 0xFFu);
        }
        return SIOQ_OK;
    }
    const int64_t B = (int64_t)n_steps * (int64_t)sp->kS;
    for (uint32_t t = 0u; t < n_steps; ++t) {
        const uint32_t x = u8_stream_window(words, B, (int64_t)(t + 1u) * (int64_t)sp->kS, sp->L);
        const uint32_t r = sioq_syav_word(x, t);
        out_q[4u * t + 0u] = (uint8_t)(r & 0xFFu);
        out_q[4u * t + 1u] = (uint8_t)((r >> 8u) & 0xFFu);
        out_q[4u * t + 2u] = (uint8_t)((r >> 16u) & 0xFFu);
        out_q[4u * t + 3u] = (uint8_t)((r >> 24u) & 0xFFu);
    }
    return SIOQ_OK;
}

uint32_t sioq_u8_trellis_row_words(sioq_u8_code_id_t code_id, uint32_t d) {
    const sioq_u8_trellis_spec_t *sp = sioq_u8_trellis_spec(code_id);
    if (!sp || d == 0u || (d & 31u) != 0u) return 0u;
    const uint32_t nfull = d / 256u;
    const uint32_t rem = d % 256u;
    const uint32_t tail_w = rem ? (((rem >> 2u) * sp->kS + 31u) >> 5u) : 0u;
    return nfull * sp->W + tail_w;
}

sioq_status_t sioq_u8_trellis_decode_packed_rows(sioq_u8_code_id_t code_id,
                                                 const uint32_t *row_streams,
                                                 const uint16_t *row_scales_f16,
                                                 float unit,
                                                 uint32_t rows,
                                                 uint32_t d,
                                                 float *out_f32) {
    const sioq_u8_trellis_spec_t *sp = sioq_u8_trellis_spec(code_id);
    if (!sp || !row_streams || !row_scales_f16 || !out_f32 || rows == 0u || d == 0u || (d & 31u) != 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    const uint32_t nfull = d / 256u;
    const uint32_t rem = d % 256u;
    const uint32_t stride_w = sioq_u8_trellis_row_words(code_id, d);
    const float centre = (float)sp->centre256 / 256.0f;
    uint8_t qbuf[256];

    for (uint32_t r = 0u; r < rows; ++r) {
        const uint32_t *rw = row_streams + (size_t)r * stride_w;
        const float srow = sioq_f16_to_f32(row_scales_f16[r]);
        float *dst = out_f32 + (size_t)r * d;
        for (uint32_t p = 0u; p < nfull; ++p) {
            sioq_status_t st = sioq_u8_trellis_decode_ring(code_id, rw + (size_t)p * sp->W, 256u, qbuf);
            if (st != SIOQ_OK) return st;
            for (uint32_t i = 0u; i < 256u; ++i) {
                dst[(size_t)p * 256u + i] = (((float)qbuf[i] - centre) * unit) * srow;
            }
        }
        if (rem > 0u) {
            const uint32_t *tw = rw + (size_t)nfull * sp->W;
            if (!sioq_u8_trellis_check_pad_bits(code_id, tw, rem)) {
                return SIOQ_ERR_INVALID_ARG;
            }
            sioq_status_t st = sioq_u8_trellis_decode_ring(code_id, tw, rem, qbuf);
            if (st != SIOQ_OK) return st;
            for (uint32_t i = 0u; i < rem; ++i) {
                dst[(size_t)nfull * 256u + i] = (((float)qbuf[i] - centre) * unit) * srow;
            }
        }
    }
    return SIOQ_OK;
}

sioq_status_t sioq_u8_trellis_gemm_a8_ref(sioq_u8_code_id_t code_id,
                                          const int8_t *A_i8,
                                          const float *act_row_scales,
                                          const int32_t *act_row_sums,
                                          const uint32_t *W_tiles,
                                          const uint16_t *w_row_scales_f16,
                                          float unit,
                                          uint32_t M, uint32_t N, uint32_t K,
                                          float *out_C) {
    const sioq_u8_trellis_spec_t *sp = sioq_u8_trellis_spec(code_id);
    if (!sp || !A_i8 || !act_row_scales || !act_row_sums || !W_tiles || !w_row_scales_f16 || !out_C) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (M == 0u || N == 0u || K == 0u || (N & 15u) != 0u || (K & 15u) != 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (K > SIOQ_INT8_K_MAX) return SIOQ_ERR_OVERFLOW;

    int8_t *Ws = (int8_t *)malloc((size_t)N * (size_t)K);
    if (!Ws) return SIOQ_ERR_OOM;

    const uint32_t n_tiles_n = N >> 4u;
    const uint32_t n_tiles_k = K >> 4u;
    uint8_t qbuf[256];
    for (uint32_t ti = 0u; ti < n_tiles_n; ++ti) {
        for (uint32_t tj = 0u; tj < n_tiles_k; ++tj) {
            const uint32_t *tw = W_tiles + ((size_t)ti * n_tiles_k + tj) * sp->W;
            sioq_status_t st = sioq_u8_trellis_decode_ring(code_id, tw, 256u, qbuf);
            if (st != SIOQ_OK) {
                free(Ws);
                return st;
            }
            for (uint32_t rr = 0u; rr < 16u; ++rr) {
                int8_t *dst = Ws + ((size_t)(ti * 16u + rr) * K + (size_t)(tj * 16u));
                for (uint32_t cc = 0u; cc < 16u; ++cc) {
                    dst[cc] = (int8_t)(qbuf[rr * 16u + cc] ^ 0x80u);
                }
            }
        }
    }

    const float c_shift = (float)(32768 - sp->centre256) * (1.0f / 256.0f);
    for (uint32_t r = 0u; r < M; ++r) {
        const int8_t *arow = A_i8 + (size_t)r * K;
        const float a_sc = act_row_scales[r];
        const float sum_a = (float)act_row_sums[r];
        for (uint32_t n = 0u; n < N; ++n) {
            const int8_t *wrow = Ws + (size_t)n * K;
            int32_t acc_s = 0;
            for (uint32_t k = 0u; k < K; ++k) {
                acc_s += (int32_t)arow[k] * (int32_t)wrow[k];
            }
            const float centered = (float)acc_s + c_shift * sum_a;
            const float w_sc = sioq_f16_to_f32(w_row_scales_f16[n]);
            out_C[(size_t)r * N + n] = ((centered * a_sc) * unit) * w_sc;
        }
    }
    free(Ws);
    return SIOQ_OK;
}

static bool is_pow2_size(size_t n) {
    return n >= 1u && (n & (n - 1u)) == 0u;
}

sioq_status_t sioq_fwht_1d(float *x, size_t b) {
    if (!x || !is_pow2_size(b) || b > 4096u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (b == 1u) return SIOQ_OK;
    for (size_t len = 1u; len < b; len <<= 1u) {
        const size_t step = len << 1u;
        for (size_t i = 0u; i < b; i += step) {
            for (size_t j = 0u; j < len; ++j) {
                const float u = x[i + j];
                const float v = x[i + j + len];
                x[i + j]       = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    const float inv_sqrt = 1.0f / sqrtf((float)b);
    for (size_t i = 0u; i < b; ++i) {
        x[i] *= inv_sqrt;
    }
    return SIOQ_OK;
}

sioq_status_t sioq_fwht_2d_wide_forward(float *W, uint32_t rows, uint32_t cols,
                                        uint32_t rot_in, uint32_t rot_out,
                                        const float *signs_in, const float *signs_out) {
    if (!W || rows == 0u || cols == 0u ||
        !is_pow2_size(rot_in) || rot_in > 4096u || (cols % rot_in) != 0u ||
        !is_pow2_size(rot_out) || rot_out > 128u || (rows % rot_out) != 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (rot_in > 1u) {
        if (!signs_in) return SIOQ_ERR_INVALID_ARG;
        for (uint32_t r = 0u; r < rows; ++r) {
            float *row = W + (size_t)r * cols;
            for (uint32_t c = 0u; c < cols; ++c) row[c] *= signs_in[c];
            for (uint32_t c = 0u; c < cols; c += rot_in) {
                sioq_status_t st = sioq_fwht_1d(row + c, rot_in);
                if (st != SIOQ_OK) return st;
            }
        }
    }
    if (rot_out > 1u) {
        if (!signs_out) return SIOQ_ERR_INVALID_ARG;
        float col_buf[128];
        for (uint32_t c = 0u; c < cols; ++c) {
            for (uint32_t rb = 0u; rb < rows; rb += rot_out) {
                for (uint32_t i = 0u; i < rot_out; ++i) {
                    col_buf[i] = W[(size_t)(rb + i) * cols + c] * signs_out[rb + i];
                }
                sioq_status_t st = sioq_fwht_1d(col_buf, rot_out);
                if (st != SIOQ_OK) return st;
                for (uint32_t i = 0u; i < rot_out; ++i) {
                    W[(size_t)(rb + i) * cols + c] = col_buf[i];
                }
            }
        }
    }
    return SIOQ_OK;
}

sioq_status_t sioq_fwht_2d_wide_inverse(float *W, uint32_t rows, uint32_t cols,
                                        uint32_t rot_in, uint32_t rot_out,
                                        const float *signs_in, const float *signs_out) {
    if (!W || rows == 0u || cols == 0u ||
        !is_pow2_size(rot_in) || rot_in > 4096u || (cols % rot_in) != 0u ||
        !is_pow2_size(rot_out) || rot_out > 128u || (rows % rot_out) != 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (rot_out > 1u) {
        if (!signs_out) return SIOQ_ERR_INVALID_ARG;
        float col_buf[128];
        for (uint32_t c = 0u; c < cols; ++c) {
            for (uint32_t rb = 0u; rb < rows; rb += rot_out) {
                for (uint32_t i = 0u; i < rot_out; ++i) {
                    col_buf[i] = W[(size_t)(rb + i) * cols + c];
                }
                sioq_status_t st = sioq_fwht_1d(col_buf, rot_out);
                if (st != SIOQ_OK) return st;
                for (uint32_t i = 0u; i < rot_out; ++i) {
                    W[(size_t)(rb + i) * cols + c] = col_buf[i] * signs_out[rb + i];
                }
            }
        }
    }
    if (rot_in > 1u) {
        if (!signs_in) return SIOQ_ERR_INVALID_ARG;
        for (uint32_t r = 0u; r < rows; ++r) {
            float *row = W + (size_t)r * cols;
            for (uint32_t c = 0u; c < cols; c += rot_in) {
                sioq_status_t st = sioq_fwht_1d(row + c, rot_in);
                if (st != SIOQ_OK) return st;
            }
            for (uint32_t c = 0u; c < cols; ++c) row[c] *= signs_in[c];
        }
    }
    return SIOQ_OK;
}

/* =========================================================================
 * SIOQ v0.9.0: Unified Direct-to-INT8 Hadamard Codecs (HI8, HI6, HI4)
 * ========================================================================= */

static const int32_t k_hint4_log4_x16[16] = {
    8, 10, 13, 16, 20, 25, 32, 40, 51, 64, 81, 102, 128, 161, 203, 256
};

float sioq_hint4_log4_subscale(uint8_t code4) {
    return (float)k_hint4_log4_x16[code4 & 0xFu] * (1.0f / 16.0f);
}

int8_t sioq_hi4_subscale_to_i8(int8_t q4, uint8_t sub_code4, sioq_scale_mode_t scale_mode) {
    int32_t q = (int32_t)q4;
    if (q < -7) q = -7;
    if (q > 7)  q = 7;
    if (scale_mode == SIOQ_SCALE_G128_LOG4_SUB16) {
        const int32_t num = q * k_hint4_log4_x16[sub_code4 & 0xFu];
        int32_t v = (num >= 0) ? ((num + 8) / 16) : -((-num + 8) / 16);
        if (v < -112) v = -112;
        if (v > 112)  v = 112;
        return (int8_t)v;
    }
    const int32_t m = (int32_t)(sub_code4 & 0xFu) + 1; /* 1..16 */
    return (int8_t)(q * m); /* exact in [-112..+112] */
}

int8_t sioq_hint4_subscale_to_i8(int8_t q4, uint8_t sub_code4, sioq_scale_mode_t scale_mode) {
    return sioq_hi4_subscale_to_i8(q4, sub_code4, scale_mode);
}

static bool hi_rot_mode_valid(sioq_rotation_t rot_mode) {
    return rot_mode == SIOQ_ROT_NONE ||
           rot_mode == SIOQ_ROT_H128 ||
           rot_mode == SIOQ_ROT_HWIDE;
}

static sioq_status_t hi_apply_row_rot_fwd(float *row, uint32_t cols,
                                          sioq_rotation_t rot_mode,
                                          const float *rot_signs) {
    for (uint32_t k = 0u; k < cols; ++k) {
        float v = isfinite(row[k]) ? row[k] : 0.0f;
        row[k] = (rot_mode != SIOQ_ROT_NONE && rot_signs) ? (v * rot_signs[k]) : v;
    }
    if (rot_mode == SIOQ_ROT_H128 && rot_signs) {
        for (uint32_t k = 0u; k < cols; k += 128u) {
            sioq_rot_h128_1d(row + k);
        }
    } else if (rot_mode == SIOQ_ROT_HWIDE && rot_signs) {
        const uint32_t rot_width = sioq_rot_wide_width(cols);
        for (uint32_t k = 0u; k < cols; k += rot_width) {
            sioq_status_t st = sioq_rot_hwide_1d(row + k, rot_width);
            if (st != SIOQ_OK) return st;
        }
    }
    return SIOQ_OK;
}

static sioq_status_t hi_apply_row_rot_inv(float *row, uint32_t cols,
                                          sioq_rotation_t rot_mode,
                                          const float *rot_signs) {
    if (rot_mode == SIOQ_ROT_NONE || !rot_signs) return SIOQ_OK;
    if (rot_mode == SIOQ_ROT_H128) {
        for (uint32_t k = 0u; k < cols; k += 128u) {
            sioq_rot_h128_1d(row + k);
        }
    } else if (rot_mode == SIOQ_ROT_HWIDE) {
        const uint32_t rot_width = sioq_rot_wide_width(cols);
        for (uint32_t k = 0u; k < cols; k += rot_width) {
            sioq_status_t st = sioq_rot_hwide_1d(row + k, rot_width);
            if (st != SIOQ_OK) return st;
        }
    }
    for (uint32_t k = 0u; k < cols; ++k) {
        row[k] *= rot_signs[k];
    }
    return SIOQ_OK;
}

/* ---------------- HI8 (SIOQ_TIER_HI8 = 17) ---------------- */

sioq_status_t sioq_hi8_encode(const float *W, uint32_t rows, uint32_t cols,
                              sioq_scale_mode_t scale_mode,
                              sioq_rotation_t rot_mode, uint64_t rot_seed,
                              int8_t *hi_codes, uint16_t *hi_super_f16) {
    if (!W || !hi_codes || !hi_super_f16 || rows == 0u || cols == 0u || (cols & 127u) != 0u ||
        !hi_rot_mode_valid(rot_mode)) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (cols > SIOQ_INT8_K_MAX) {
        return SIOQ_ERR_OVERFLOW;
    }
    if (scale_mode != SIOQ_SCALE_HI_ROW_F16 && scale_mode != SIOQ_SCALE_HI_G128_F16) {
        return SIOQ_ERR_INVALID_ARG;
    }

    const bool use_rot = (rot_mode != SIOQ_ROT_NONE && rot_seed != 0ULL);
    float *row_buf = (float *)malloc((size_t)cols * sizeof(float));
    float *rot_signs = use_rot ? (float *)malloc((size_t)cols * sizeof(float)) : NULL;
    if (!row_buf || (use_rot && !rot_signs)) {
        free(row_buf);
        free(rot_signs);
        return SIOQ_ERR_OOM;
    }
    if (rot_signs) {
        sioq_gen_signs(rot_seed, cols, rot_signs);
    }

    const uint32_t n_blk = cols >> 7u;
    for (uint32_t r = 0u; r < rows; ++r) {
        memcpy(row_buf, W + (size_t)r * cols, (size_t)cols * sizeof(float));
        sioq_status_t st = hi_apply_row_rot_fwd(row_buf, cols, use_rot ? rot_mode : SIOQ_ROT_NONE, rot_signs);
        if (st != SIOQ_OK) {
            free(row_buf);
            free(rot_signs);
            return st;
        }
        int8_t *dst = hi_codes + (size_t)r * cols;
        if (scale_mode == SIOQ_SCALE_HI_ROW_F16) {
            float amax = 0.0f;
            for (uint32_t k = 0u; k < cols; ++k) {
                float a = fabsf(row_buf[k]);
                if (a > amax) amax = a;
            }
            const uint16_t sf16 = sioq_f32_to_f16(amax > 1e-12f ? (amax / 127.0f) : 1.0f);
            hi_super_f16[r] = sf16;
            const float step = sioq_f16_to_f32(sf16);
            const float inv_step = (step > 1e-20f) ? (1.0f / step) : 0.0f;
            for (uint32_t k = 0u; k < cols; ++k) {
                long q = lroundf(row_buf[k] * inv_step);
                if (q < -127) q = -127;
                if (q > 127)  q = 127;
                dst[k] = (int8_t)q;
            }
        } else {
            for (uint32_t b = 0u; b < n_blk; ++b) {
                const uint32_t k0 = b << 7u;
                float amax = 0.0f;
                for (uint32_t j = 0u; j < 128u; ++j) {
                    float a = fabsf(row_buf[k0 + j]);
                    if (a > amax) amax = a;
                }
                const uint16_t sf16 = sioq_f32_to_f16(amax > 1e-12f ? (amax / 127.0f) : 1.0f);
                hi_super_f16[(size_t)r * n_blk + b] = sf16;
                const float step = sioq_f16_to_f32(sf16);
                const float inv_step = (step > 1e-20f) ? (1.0f / step) : 0.0f;
                for (uint32_t j = 0u; j < 128u; ++j) {
                    long q = lroundf(row_buf[k0 + j] * inv_step);
                    if (q < -127) q = -127;
                    if (q > 127)  q = 127;
                    dst[k0 + j] = (int8_t)q;
                }
            }
        }
    }

    free(row_buf);
    free(rot_signs);
    return SIOQ_OK;
}

sioq_status_t sioq_hi8_decode(const int8_t *hi_codes, const uint16_t *hi_super_f16,
                              uint32_t rows, uint32_t cols,
                              sioq_scale_mode_t scale_mode,
                              sioq_rotation_t rot_mode, uint64_t rot_seed,
                              float *out_W) {
    if (!hi_codes || !hi_super_f16 || !out_W || rows == 0u || cols == 0u || (cols & 127u) != 0u ||
        !hi_rot_mode_valid(rot_mode)) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (scale_mode != SIOQ_SCALE_HI_ROW_F16 && scale_mode != SIOQ_SCALE_HI_G128_F16) {
        return SIOQ_ERR_INVALID_ARG;
    }

    const bool use_rot = (rot_mode != SIOQ_ROT_NONE && rot_seed != 0ULL);
    float *rot_signs = use_rot ? (float *)malloc((size_t)cols * sizeof(float)) : NULL;
    if (use_rot && !rot_signs) {
        return SIOQ_ERR_OOM;
    }
    if (rot_signs) {
        sioq_gen_signs(rot_seed, cols, rot_signs);
    }

    const uint32_t n_blk = cols >> 7u;
    for (uint32_t r = 0u; r < rows; ++r) {
        const int8_t *src = hi_codes + (size_t)r * cols;
        float *dst = out_W + (size_t)r * cols;
        if (scale_mode == SIOQ_SCALE_HI_ROW_F16) {
            const float s = sioq_f16_to_f32(hi_super_f16[r]);
            for (uint32_t k = 0u; k < cols; ++k) {
                dst[k] = (float)src[k] * s;
            }
        } else {
            for (uint32_t b = 0u; b < n_blk; ++b) {
                const float s = sioq_f16_to_f32(hi_super_f16[(size_t)r * n_blk + b]);
                const uint32_t k0 = b << 7u;
                for (uint32_t j = 0u; j < 128u; ++j) {
                    dst[k0 + j] = (float)src[k0 + j] * s;
                }
            }
        }
        sioq_status_t st = hi_apply_row_rot_inv(dst, cols, use_rot ? rot_mode : SIOQ_ROT_NONE, rot_signs);
        if (st != SIOQ_OK) {
            free(rot_signs);
            return st;
        }
    }

    free(rot_signs);
    return SIOQ_OK;
}

sioq_status_t sioq_hi8_gemm_i8_ref(const int8_t *act_i8, const float *act_scale,
                                   const int8_t *hi_codes, const uint16_t *hi_super_f16,
                                   sioq_scale_mode_t scale_mode,
                                   uint32_t M, uint32_t N, uint32_t K,
                                   float *out_C) {
    if (!act_i8 || !act_scale || !hi_codes || !hi_super_f16 || !out_C ||
        M == 0u || N == 0u || K == 0u || (K & 127u) != 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (K > SIOQ_INT8_K_MAX) {
        return SIOQ_ERR_OVERFLOW;
    }
    if (scale_mode != SIOQ_SCALE_HI_ROW_F16 && scale_mode != SIOQ_SCALE_HI_G128_F16) {
        return SIOQ_ERR_INVALID_ARG;
    }
    const uint32_t n_blk = K >> 7u;
    for (uint32_t m = 0u; m < M; ++m) {
        const int8_t *arow = act_i8 + (size_t)m * K;
        const float a_sc = act_scale[m];
        for (uint32_t n = 0u; n < N; ++n) {
            const int8_t *wrow = hi_codes + (size_t)n * K;
            if (scale_mode == SIOQ_SCALE_HI_ROW_F16) {
                int32_t acc = 0;
                for (uint32_t k = 0u; k < K; ++k) {
                    acc += (int32_t)arow[k] * (int32_t)wrow[k];
                }
                const float w_sc = sioq_f16_to_f32(hi_super_f16[n]);
                out_C[(size_t)m * N + n] = ((float)acc * a_sc) * w_sc;
            } else {
                float acc_f32 = 0.0f;
                for (uint32_t b = 0u; b < n_blk; ++b) {
                    const uint32_t k0 = b << 7u;
                    int32_t blk_acc = 0;
                    for (uint32_t j = 0u; j < 128u; ++j) {
                        blk_acc += (int32_t)arow[k0 + j] * (int32_t)wrow[k0 + j];
                    }
                    const float w_sc = sioq_f16_to_f32(hi_super_f16[(size_t)n * n_blk + b]);
                    acc_f32 += (float)blk_acc * w_sc;
                }
                out_C[(size_t)m * N + n] = acc_f32 * a_sc;
            }
        }
    }
    return SIOQ_OK;
}

/* ---------------- HI6 (SIOQ_TIER_HI6 = 23) ---------------- */

sioq_status_t sioq_hi6_encode(const float *W, uint32_t rows, uint32_t cols,
                              sioq_scale_mode_t scale_mode,
                              sioq_rotation_t rot_mode, uint64_t rot_seed,
                              uint8_t *hi_codes, uint16_t *hi_super_f16) {
    if (!W || !hi_codes || !hi_super_f16 || rows == 0u || cols == 0u || (cols & 127u) != 0u ||
        !hi_rot_mode_valid(rot_mode)) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (cols > SIOQ_INT8_K_MAX) {
        return SIOQ_ERR_OVERFLOW;
    }
    if (scale_mode != SIOQ_SCALE_HI_ROW_F16 && scale_mode != SIOQ_SCALE_HI_G128_F16) {
        return SIOQ_ERR_INVALID_ARG;
    }

    const bool use_rot = (rot_mode != SIOQ_ROT_NONE && rot_seed != 0ULL);
    float *row_buf = (float *)malloc((size_t)cols * sizeof(float));
    float *rot_signs = use_rot ? (float *)malloc((size_t)cols * sizeof(float)) : NULL;
    if (!row_buf || (use_rot && !rot_signs)) {
        free(row_buf);
        free(rot_signs);
        return SIOQ_ERR_OOM;
    }
    if (rot_signs) {
        sioq_gen_signs(rot_seed, cols, rot_signs);
    }

    const size_t lo_bytes = (size_t)(cols >> 1u);
    const size_t hi_bytes = (size_t)(cols >> 2u);
    const size_t row_code_bytes = lo_bytes + hi_bytes;
    const uint32_t n_blk = cols >> 7u;

    for (uint32_t r = 0u; r < rows; ++r) {
        memcpy(row_buf, W + (size_t)r * cols, (size_t)cols * sizeof(float));
        sioq_status_t st = hi_apply_row_rot_fwd(row_buf, cols, use_rot ? rot_mode : SIOQ_ROT_NONE, rot_signs);
        if (st != SIOQ_OK) {
            free(row_buf);
            free(rot_signs);
            return st;
        }

        uint8_t *lo4 = hi_codes + (size_t)r * row_code_bytes;
        uint8_t *hi2 = lo4 + lo_bytes;
        memset(lo4, 0, row_code_bytes);

        if (scale_mode == SIOQ_SCALE_HI_ROW_F16) {
            float amax = 0.0f;
            for (uint32_t k = 0u; k < cols; ++k) {
                float a = fabsf(row_buf[k]);
                if (a > amax) amax = a;
            }
            const uint16_t sf16 = sioq_f32_to_f16(amax > 1e-12f ? (amax / 124.0f) : 1.0f);
            hi_super_f16[r] = sf16;
            const float step = 4.0f * sioq_f16_to_f32(sf16);
            const float inv_step = (step > 1e-20f) ? (1.0f / step) : 0.0f;
            for (uint32_t k = 0u; k < cols; ++k) {
                long q = lroundf(row_buf[k] * inv_step);
                if (q < -31) q = -31;
                if (q > 31)  q = 31;
                const uint8_t u6 = (uint8_t)(q + 32);
                lo4[k >> 1u] |= (uint8_t)((u6 & 0x0Fu) << ((k & 1u) ? 4u : 0u));
                hi2[k >> 2u] |= (uint8_t)(((u6 >> 4u) & 0x03u) << (2u * (k & 3u)));
            }
        } else {
            for (uint32_t b = 0u; b < n_blk; ++b) {
                const uint32_t k0 = b << 7u;
                float amax = 0.0f;
                for (uint32_t j = 0u; j < 128u; ++j) {
                    float a = fabsf(row_buf[k0 + j]);
                    if (a > amax) amax = a;
                }
                const uint16_t sf16 = sioq_f32_to_f16(amax > 1e-12f ? (amax / 124.0f) : 1.0f);
                hi_super_f16[(size_t)r * n_blk + b] = sf16;
                const float step = 4.0f * sioq_f16_to_f32(sf16);
                const float inv_step = (step > 1e-20f) ? (1.0f / step) : 0.0f;
                for (uint32_t j = 0u; j < 128u; ++j) {
                    const uint32_t k = k0 + j;
                    long q = lroundf(row_buf[k] * inv_step);
                    if (q < -31) q = -31;
                    if (q > 31)  q = 31;
                    const uint8_t u6 = (uint8_t)(q + 32);
                    lo4[k >> 1u] |= (uint8_t)((u6 & 0x0Fu) << ((k & 1u) ? 4u : 0u));
                    hi2[k >> 2u] |= (uint8_t)(((u6 >> 4u) & 0x03u) << (2u * (k & 3u)));
                }
            }
        }
    }

    free(row_buf);
    free(rot_signs);
    return SIOQ_OK;
}

sioq_status_t sioq_hi6_unpack_i8(const uint8_t *hi_codes, uint32_t rows, uint32_t cols,
                                 int8_t *out_w_i8) {
    if (!hi_codes || !out_w_i8 || rows == 0u || cols == 0u || (cols & 127u) != 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    const size_t lo_bytes = (size_t)(cols >> 1u);
    const size_t row_code_bytes = lo_bytes + (size_t)(cols >> 2u);
    for (uint32_t r = 0u; r < rows; ++r) {
        const uint8_t *lo4 = hi_codes + (size_t)r * row_code_bytes;
        const uint8_t *hi2 = lo4 + lo_bytes;
        int8_t *dst = out_w_i8 + (size_t)r * cols;
        for (uint32_t k = 0u; k < cols; k += 4u) {
            const uint8_t b0 = lo4[k >> 1u];
            const uint8_t b1 = lo4[(k >> 1u) + 1u];
            const uint8_t h  = hi2[k >> 2u];
            const uint32_t u0 = (uint32_t)(b0 & 0x0Fu) | (((uint32_t)(h >> 0u) & 3u) << 4u);
            const uint32_t u1 = (uint32_t)(b0 >> 4u)   | (((uint32_t)(h >> 2u) & 3u) << 4u);
            const uint32_t u2 = (uint32_t)(b1 & 0x0Fu) | (((uint32_t)(h >> 4u) & 3u) << 4u);
            const uint32_t u3 = (uint32_t)(b1 >> 4u)   | (((uint32_t)(h >> 6u) & 3u) << 4u);
            const uint32_t packed_u6 = u0 | (u1 << 8u) | (u2 << 16u) | (u3 << 24u);
            const uint32_t packed_i8 = sioq_hi6_u6x4_to_i8x4(packed_u6);
            dst[k + 0u] = (int8_t)(packed_i8 & 0xFFu);
            dst[k + 1u] = (int8_t)((packed_i8 >> 8u) & 0xFFu);
            dst[k + 2u] = (int8_t)((packed_i8 >> 16u) & 0xFFu);
            dst[k + 3u] = (int8_t)((packed_i8 >> 24u) & 0xFFu);
        }
    }
    return SIOQ_OK;
}

sioq_status_t sioq_hi6_decode(const uint8_t *hi_codes, const uint16_t *hi_super_f16,
                              uint32_t rows, uint32_t cols,
                              sioq_scale_mode_t scale_mode,
                              sioq_rotation_t rot_mode, uint64_t rot_seed,
                              float *out_W) {
    if (!hi_codes || !hi_super_f16 || !out_W || rows == 0u || cols == 0u || (cols & 127u) != 0u ||
        !hi_rot_mode_valid(rot_mode)) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (scale_mode != SIOQ_SCALE_HI_ROW_F16 && scale_mode != SIOQ_SCALE_HI_G128_F16) {
        return SIOQ_ERR_INVALID_ARG;
    }
    const bool use_rot = (rot_mode != SIOQ_ROT_NONE && rot_seed != 0ULL);
    int8_t *w_i8 = (int8_t *)malloc((size_t)rows * (size_t)cols);
    float *rot_signs = use_rot ? (float *)malloc((size_t)cols * sizeof(float)) : NULL;
    if (!w_i8 || (use_rot && !rot_signs)) {
        free(w_i8);
        free(rot_signs);
        return SIOQ_ERR_OOM;
    }
    if (rot_signs) {
        sioq_gen_signs(rot_seed, cols, rot_signs);
    }
    sioq_status_t st = sioq_hi6_unpack_i8(hi_codes, rows, cols, w_i8);
    if (st != SIOQ_OK) {
        free(w_i8);
        free(rot_signs);
        return st;
    }
    const uint32_t n_blk = cols >> 7u;
    for (uint32_t r = 0u; r < rows; ++r) {
        float *dst = out_W + (size_t)r * cols;
        const int8_t *src = w_i8 + (size_t)r * cols;
        if (scale_mode == SIOQ_SCALE_HI_ROW_F16) {
            const float s = sioq_f16_to_f32(hi_super_f16[r]);
            for (uint32_t k = 0u; k < cols; ++k) {
                dst[k] = (float)src[k] * s;
            }
        } else {
            for (uint32_t b = 0u; b < n_blk; ++b) {
                const float s = sioq_f16_to_f32(hi_super_f16[(size_t)r * n_blk + b]);
                const uint32_t k0 = b << 7u;
                for (uint32_t j = 0u; j < 128u; ++j) {
                    dst[k0 + j] = (float)src[k0 + j] * s;
                }
            }
        }
        st = hi_apply_row_rot_inv(dst, cols, use_rot ? rot_mode : SIOQ_ROT_NONE, rot_signs);
        if (st != SIOQ_OK) {
            free(w_i8);
            free(rot_signs);
            return st;
        }
    }
    free(w_i8);
    free(rot_signs);
    return SIOQ_OK;
}

sioq_status_t sioq_hi6_gemm_i8_ref(const int8_t *act_i8, const float *act_scale,
                                   const uint8_t *hi_codes, const uint16_t *hi_super_f16,
                                   sioq_scale_mode_t scale_mode,
                                   uint32_t M, uint32_t N, uint32_t K,
                                   float *out_C) {
    if (!act_i8 || !act_scale || !hi_codes || !hi_super_f16 || !out_C ||
        M == 0u || N == 0u || K == 0u || (K & 127u) != 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (K > SIOQ_INT8_K_MAX) {
        return SIOQ_ERR_OVERFLOW;
    }
    if (scale_mode != SIOQ_SCALE_HI_ROW_F16 && scale_mode != SIOQ_SCALE_HI_G128_F16) {
        return SIOQ_ERR_INVALID_ARG;
    }
    int8_t *W_i8 = (int8_t *)malloc((size_t)N * (size_t)K);
    if (!W_i8) return SIOQ_ERR_OOM;
    sioq_status_t st = sioq_hi6_unpack_i8(hi_codes, N, K, W_i8);
    if (st != SIOQ_OK) {
        free(W_i8);
        return st;
    }
    st = sioq_hi8_gemm_i8_ref(act_i8, act_scale, W_i8, hi_super_f16, scale_mode, M, N, K, out_C);
    free(W_i8);
    return st;
}

/* ---------------- HI4 (SIOQ_TIER_HI4 = 24) ---------------- */

static bool hi4_scale_mode_valid(sioq_scale_mode_t scale_mode) {
    return scale_mode == SIOQ_SCALE_HI4_G128_U4 ||
           scale_mode == SIOQ_SCALE_HI4_ROW_U4 ||
           scale_mode == SIOQ_SCALE_G128_LOG4_SUB16;
}

/* Evaluate total squared error of quantizing seg[0..seg_len-1] (seg_len % 16 == 0)
 * under candidate FP16 super-scale sup_f16. If emit_codes/emit_subs are non-NULL,
 * writes exact globally optimal sub-scales & int4 codes (searching all 16 sub-scale codes). */
static double hi4_eval_or_pack_segment(const float *seg, uint32_t seg_len,
                                       uint16_t sup_f16, sioq_scale_mode_t scale_mode,
                                       bool fast_bracket,
                                       uint8_t *emit_codes, uint8_t *emit_subs,
                                       uint32_t seg_k_off) {
    const float sup = sioq_f16_to_f32(sup_f16);
    const uint32_t n_sg = seg_len >> 4u;
    double total_err = 0.0;

    for (uint32_t sg = 0u; sg < n_sg; ++sg) {
        const float *w16 = seg + (sg << 4u);
        uint32_t c_lo = 0u;
        uint32_t c_hi = 15u;
        if (fast_bracket && scale_mode != SIOQ_SCALE_G128_LOG4_SUB16 && sup > 1e-20f) {
            float samax = 0.0f;
            for (uint32_t i = 0u; i < 16u; ++i) {
                float a = fabsf(w16[i]);
                if (a > samax) samax = a;
            }
            int32_t nom = (int32_t)ceilf(samax / (7.0f * sup)) - 1;
            if (nom < 0) nom = 0;
            if (nom > 15) nom = 15;
            c_lo = (nom > 4) ? (uint32_t)(nom - 4) : 0u;
            c_hi = (nom < 14) ? (uint32_t)(nom + 1) : 15u;
        }

        uint8_t best_c = (uint8_t)c_lo;
        double best_err = 1e300;
        int8_t best_q[16];
        memset(best_q, 0, sizeof(best_q));

        for (uint32_t c = c_lo; c <= c_hi; ++c) {
            const float m = (scale_mode == SIOQ_SCALE_G128_LOG4_SUB16)
                                ? sioq_hint4_log4_subscale((uint8_t)c)
                                : (float)(c + 1u);
            const float step = m * sup;
            const float inv_step = (step > 1e-20f) ? (1.0f / step) : 0.0f;
            double err = 0.0;
            int8_t cand_q[16];
            for (uint32_t i = 0u; i < 16u; ++i) {
                const float wv = w16[i];
                long q = lroundf(wv * inv_step);
                if (q < -7) q = -7;
                if (q > 7)  q = 7;
                cand_q[i] = (int8_t)q;
                const int8_t wi8 = sioq_hi4_subscale_to_i8((int8_t)q, (uint8_t)c, scale_mode);
                const double diff = (double)wv - (double)wi8 * (double)sup;
                err += diff * diff;
            }
            if (err < best_err) {
                best_err = err;
                best_c = (uint8_t)c;
                if (emit_codes) {
                    memcpy(best_q, cand_q, sizeof(best_q));
                }
            }
        }

        total_err += best_err;
        if (emit_codes && emit_subs) {
            const uint32_t global_sg = (seg_k_off >> 4u) + sg;
            emit_subs[global_sg >> 1u] |= (uint8_t)((best_c & 0x0Fu) << ((global_sg & 1u) ? 4u : 0u));
            for (uint32_t i = 0u; i < 16u; ++i) {
                const uint32_t k = seg_k_off + (sg << 4u) + i;
                const uint8_t nib = (uint8_t)(best_q[i] + 8); /* 1..15 */
                emit_codes[k >> 1u] |= (uint8_t)((nib & 0x0Fu) << ((k & 1u) ? 4u : 0u));
            }
        }
    }
    return total_err;
}

static uint16_t hi4_choose_super_f16(const float *seg, uint32_t seg_len,
                                     sioq_scale_mode_t scale_mode, bool mse_clip) {
    float amax = 0.0f;
    for (uint32_t i = 0u; i < seg_len; ++i) {
        float a = fabsf(seg[i]);
        if (a > amax) amax = a;
    }
    if (amax <= 1e-12f) {
        return sioq_f32_to_f16(1.0f);
    }
    const float sup0 = amax / 112.0f;
    if (!mse_clip) {
        return sioq_f32_to_f16(sup0);
    }

    static const float k_alphas[7] = {1.00f, 0.94f, 0.88f, 0.82f, 0.76f, 0.70f, 0.64f};
    float best_alpha = 1.00f;
    uint16_t best_sup_f16 = sioq_f32_to_f16(sup0);
    double best_err = 1e300;
    for (size_t a = 0u; a < 7u; ++a) {
        uint16_t cand = sioq_f32_to_f16(sup0 * k_alphas[a]);
        if (sioq_f16_to_f32(cand) <= 1e-12f) continue;
        double err = hi4_eval_or_pack_segment(seg, seg_len, cand, scale_mode, true, NULL, NULL, 0u);
        if (err < best_err) {
            best_err = err;
            best_alpha = k_alphas[a];
            best_sup_f16 = cand;
        }
    }
    /* Local +/-0.03 refinement around best coarse alpha */
    const float refine[2] = {best_alpha - 0.03f, best_alpha + 0.03f};
    for (size_t r = 0u; r < 2u; ++r) {
        float al = refine[r];
        if (al < 0.55f || al > 1.00f) continue;
        uint16_t cand = sioq_f32_to_f16(sup0 * al);
        if (cand == best_sup_f16 || sioq_f16_to_f32(cand) <= 1e-12f) continue;
        double err = hi4_eval_or_pack_segment(seg, seg_len, cand, scale_mode, true, NULL, NULL, 0u);
        if (err < best_err) {
            best_err = err;
            best_sup_f16 = cand;
        }
    }
    return best_sup_f16;
}

sioq_status_t sioq_hi4_encode(const float *W, uint32_t rows, uint32_t cols,
                              sioq_scale_mode_t scale_mode,
                              sioq_rotation_t rot_mode, uint64_t rot_seed,
                              bool mse_clip,
                              uint8_t *hi_codes, uint8_t *hi4_sub_u4,
                              uint16_t *hi_super_f16) {
    if (!W || !hi_codes || !hi4_sub_u4 || !hi_super_f16 ||
        rows == 0u || cols == 0u || (cols & 127u) != 0u ||
        !hi4_scale_mode_valid(scale_mode) || !hi_rot_mode_valid(rot_mode)) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (cols > SIOQ_INT8_K_MAX) {
        return SIOQ_ERR_OVERFLOW;
    }

    const bool use_rot = (rot_mode != SIOQ_ROT_NONE && rot_seed != 0ULL);
    float *row_buf = (float *)malloc((size_t)cols * sizeof(float));
    float *rot_signs = use_rot ? (float *)malloc((size_t)cols * sizeof(float)) : NULL;
    if (!row_buf || (use_rot && !rot_signs)) {
        free(row_buf);
        free(rot_signs);
        return SIOQ_ERR_OOM;
    }
    if (rot_signs) {
        sioq_gen_signs(rot_seed, cols, rot_signs);
    }

    const uint32_t n_blk = cols >> 7u;
    const size_t row_code_bytes = (size_t)(cols >> 1u);
    const size_t row_sub_bytes = (size_t)(cols >> 5u);

    for (uint32_t r = 0u; r < rows; ++r) {
        memcpy(row_buf, W + (size_t)r * cols, (size_t)cols * sizeof(float));
        sioq_status_t st = hi_apply_row_rot_fwd(row_buf, cols, use_rot ? rot_mode : SIOQ_ROT_NONE, rot_signs);
        if (st != SIOQ_OK) {
            free(row_buf);
            free(rot_signs);
            return st;
        }

        uint8_t *rcodes = hi_codes + (size_t)r * row_code_bytes;
        uint8_t *rsubs  = hi4_sub_u4 + (size_t)r * row_sub_bytes;
        memset(rcodes, 0, row_code_bytes);
        memset(rsubs, 0, row_sub_bytes);

        if (scale_mode == SIOQ_SCALE_HI4_ROW_U4) {
            const uint16_t sup_f16 = hi4_choose_super_f16(row_buf, cols, scale_mode, mse_clip);
            hi_super_f16[r] = sup_f16;
            (void)hi4_eval_or_pack_segment(row_buf, cols, sup_f16, scale_mode, false, rcodes, rsubs, 0u);
        } else {
            for (uint32_t b = 0u; b < n_blk; ++b) {
                const uint32_t k0 = b << 7u;
                const uint16_t sup_f16 = hi4_choose_super_f16(row_buf + k0, 128u, scale_mode, mse_clip);
                hi_super_f16[(size_t)r * n_blk + b] = sup_f16;
                (void)hi4_eval_or_pack_segment(row_buf + k0, 128u, sup_f16, scale_mode, false, rcodes, rsubs, k0);
            }
        }
    }

    free(row_buf);
    free(rot_signs);
    return SIOQ_OK;
}

sioq_status_t sioq_hi4_encode_packed(const float *W, uint32_t rows, uint32_t cols,
                                     sioq_scale_mode_t scale_mode,
                                     sioq_rotation_t rot_mode, uint64_t rot_seed,
                                     bool mse_clip,
                                     uint8_t *hi_codes, uint8_t *hi4_scales) {
    if (!hi4_scales || !hi4_scale_mode_valid(scale_mode)) {
        return SIOQ_ERR_INVALID_ARG;
    }
    const size_t sup_count = sioq_hi4_super_count(rows, cols, scale_mode);
    const size_t sup_bytes = sup_count * sizeof(uint16_t);
    uint16_t *sup_tmp = (uint16_t *)malloc(sup_bytes);
    if (!sup_tmp) return SIOQ_ERR_OOM;
    sioq_status_t st = sioq_hi4_encode(W, rows, cols, scale_mode, rot_mode, rot_seed, mse_clip,
                                       hi_codes, hi4_scales + sup_bytes, sup_tmp);
    if (st == SIOQ_OK) {
        memcpy(hi4_scales, sup_tmp, sup_bytes);
    }
    free(sup_tmp);
    return st;
}

sioq_status_t sioq_hi4_unpack_i8(const uint8_t *hi_codes, const uint8_t *hi4_sub_u4,
                                 uint32_t rows, uint32_t cols,
                                 sioq_scale_mode_t scale_mode,
                                 int8_t *out_w_i8) {
    if (!hi_codes || !hi4_sub_u4 || !out_w_i8 || rows == 0u || cols == 0u || (cols & 127u) != 0u ||
        !hi4_scale_mode_valid(scale_mode)) {
        return SIOQ_ERR_INVALID_ARG;
    }
    const size_t row_code_bytes = (size_t)(cols >> 1u);
    const size_t row_sub_bytes = (size_t)(cols >> 5u);
    const uint32_t n_sub = cols >> 4u;
    for (uint32_t r = 0u; r < rows; ++r) {
        const uint8_t *rcodes = hi_codes + (size_t)r * row_code_bytes;
        const uint8_t *rsubs  = hi4_sub_u4 + (size_t)r * row_sub_bytes;
        int8_t *dst = out_w_i8 + (size_t)r * cols;
        for (uint32_t sg = 0u; sg < n_sub; ++sg) {
            const uint8_t sb = rsubs[sg >> 1u];
            const uint8_t c4 = (uint8_t)((sg & 1u) ? (sb >> 4u) : (sb & 0x0Fu));
            const uint32_t k0 = sg << 4u;
            for (uint32_t i = 0u; i < 16u; ++i) {
                const uint32_t k = k0 + i;
                const uint8_t cb = rcodes[k >> 1u];
                const uint8_t nib = (uint8_t)((k & 1u) ? (cb >> 4u) : (cb & 0x0Fu));
                const int8_t q4 = (int8_t)((int32_t)nib - 8);
                dst[k] = sioq_hi4_subscale_to_i8(q4, c4, scale_mode);
            }
        }
    }
    return SIOQ_OK;
}

sioq_status_t sioq_hi4_decode(const uint8_t *hi_codes, const uint8_t *hi4_sub_u4,
                              const uint16_t *hi_super_f16,
                              uint32_t rows, uint32_t cols,
                              sioq_scale_mode_t scale_mode,
                              sioq_rotation_t rot_mode, uint64_t rot_seed,
                              float *out_W) {
    if (!hi_codes || !hi4_sub_u4 || !hi_super_f16 || !out_W ||
        rows == 0u || cols == 0u || (cols & 127u) != 0u ||
        !hi4_scale_mode_valid(scale_mode) || !hi_rot_mode_valid(rot_mode)) {
        return SIOQ_ERR_INVALID_ARG;
    }
    const bool use_rot = (rot_mode != SIOQ_ROT_NONE && rot_seed != 0ULL);
    int8_t *w_i8 = (int8_t *)malloc((size_t)rows * (size_t)cols);
    float *rot_signs = use_rot ? (float *)malloc((size_t)cols * sizeof(float)) : NULL;
    if (!w_i8 || (use_rot && !rot_signs)) {
        free(w_i8);
        free(rot_signs);
        return SIOQ_ERR_OOM;
    }
    if (rot_signs) {
        sioq_gen_signs(rot_seed, cols, rot_signs);
    }
    sioq_status_t st = sioq_hi4_unpack_i8(hi_codes, hi4_sub_u4, rows, cols, scale_mode, w_i8);
    if (st != SIOQ_OK) {
        free(w_i8);
        free(rot_signs);
        return st;
    }
    const uint32_t n_blk = cols >> 7u;
    for (uint32_t r = 0u; r < rows; ++r) {
        float *dst = out_W + (size_t)r * cols;
        const int8_t *src = w_i8 + (size_t)r * cols;
        if (scale_mode == SIOQ_SCALE_HI4_ROW_U4) {
            const float sup = sioq_f16_to_f32(hi_super_f16[r]);
            for (uint32_t k = 0u; k < cols; ++k) {
                dst[k] = (float)src[k] * sup;
            }
        } else {
            for (uint32_t b = 0u; b < n_blk; ++b) {
                const float sup = sioq_f16_to_f32(hi_super_f16[(size_t)r * n_blk + b]);
                const uint32_t k0 = b << 7u;
                for (uint32_t j = 0u; j < 128u; ++j) {
                    dst[k0 + j] = (float)src[k0 + j] * sup;
                }
            }
        }
        st = hi_apply_row_rot_inv(dst, cols, use_rot ? rot_mode : SIOQ_ROT_NONE, rot_signs);
        if (st != SIOQ_OK) {
            free(w_i8);
            free(rot_signs);
            return st;
        }
    }
    free(w_i8);
    free(rot_signs);
    return SIOQ_OK;
}

sioq_status_t sioq_hi4_decode_packed(const uint8_t *hi_codes, const uint8_t *hi4_scales,
                                     uint32_t rows, uint32_t cols,
                                     sioq_scale_mode_t scale_mode,
                                     sioq_rotation_t rot_mode, uint64_t rot_seed,
                                     float *out_W) {
    if (!hi4_scales || !hi4_scale_mode_valid(scale_mode)) {
        return SIOQ_ERR_INVALID_ARG;
    }
    const size_t sup_count = sioq_hi4_super_count(rows, cols, scale_mode);
    const size_t sup_bytes = sup_count * sizeof(uint16_t);
    uint16_t *sup_tmp = (uint16_t *)malloc(sup_bytes);
    if (!sup_tmp) return SIOQ_ERR_OOM;
    memcpy(sup_tmp, hi4_scales, sup_bytes);
    sioq_status_t st = sioq_hi4_decode(hi_codes, hi4_scales + sup_bytes, sup_tmp,
                                       rows, cols, scale_mode, rot_mode, rot_seed, out_W);
    free(sup_tmp);
    return st;
}

sioq_status_t sioq_hi4_gemm_i8_ref(const int8_t *act_i8, const float *act_scale,
                                   const uint8_t *hi_codes, const uint8_t *hi4_sub_u4,
                                   const uint16_t *hi_super_f16,
                                   sioq_scale_mode_t scale_mode,
                                   uint32_t M, uint32_t N, uint32_t K,
                                   float *out_C) {
    if (!act_i8 || !act_scale || !hi_codes || !hi4_sub_u4 || !hi_super_f16 || !out_C ||
        M == 0u || N == 0u || K == 0u || (K & 127u) != 0u ||
        !hi4_scale_mode_valid(scale_mode)) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (K > SIOQ_INT8_K_MAX) {
        return SIOQ_ERR_OVERFLOW;
    }
    int8_t *W_i8 = (int8_t *)malloc((size_t)N * (size_t)K);
    if (!W_i8) return SIOQ_ERR_OOM;
    sioq_status_t st = sioq_hi4_unpack_i8(hi_codes, hi4_sub_u4, N, K, scale_mode, W_i8);
    if (st != SIOQ_OK) {
        free(W_i8);
        return st;
    }
    const sioq_scale_mode_t gemm_sm = (scale_mode == SIOQ_SCALE_HI4_ROW_U4)
                                          ? SIOQ_SCALE_HI_ROW_F16
                                          : SIOQ_SCALE_HI_G128_F16;
    st = sioq_hi8_gemm_i8_ref(act_i8, act_scale, W_i8, hi_super_f16, gemm_sm, M, N, K, out_C);
    free(W_i8);
    return st;
}

sioq_status_t sioq_hi4_gemm_i8_ref_packed(const int8_t *act_i8, const float *act_scale,
                                          const uint8_t *hi_codes, const uint8_t *hi4_scales,
                                          sioq_scale_mode_t scale_mode,
                                          uint32_t M, uint32_t N, uint32_t K,
                                          float *out_C) {
    if (!hi4_scales || !hi4_scale_mode_valid(scale_mode)) {
        return SIOQ_ERR_INVALID_ARG;
    }
    const size_t sup_count = sioq_hi4_super_count(N, K, scale_mode);
    const size_t sup_bytes = sup_count * sizeof(uint16_t);
    uint16_t *sup_tmp = (uint16_t *)malloc(sup_bytes);
    if (!sup_tmp) return SIOQ_ERR_OOM;
    memcpy(sup_tmp, hi4_scales, sup_bytes);
    sioq_status_t st = sioq_hi4_gemm_i8_ref(act_i8, act_scale, hi_codes, hi4_scales + sup_bytes,
                                           sup_tmp, scale_mode, M, N, K, out_C);
    free(sup_tmp);
    return st;
}

/* ---------------- Legacy v0.8 HINT6/HINT4 compatibility wrappers ---------------- */

sioq_status_t sioq_hint6_encode(const float *W, uint32_t rows, uint32_t cols,
                                sioq_scale_mode_t scale_mode, uint64_t rot_seed,
                                uint8_t *out_codes, uint16_t *out_scales_f16) {
    return sioq_hi6_encode(W, rows, cols, scale_mode,
                           rot_seed ? SIOQ_ROT_H128 : SIOQ_ROT_NONE, rot_seed,
                           out_codes, out_scales_f16);
}

sioq_status_t sioq_hint6_unpack_i8(const uint8_t *codes, uint32_t rows, uint32_t cols,
                                   int8_t *out_w_i8) {
    return sioq_hi6_unpack_i8(codes, rows, cols, out_w_i8);
}

sioq_status_t sioq_hint6_decode(const uint8_t *codes, const uint16_t *scales_f16,
                                uint32_t rows, uint32_t cols,
                                sioq_scale_mode_t scale_mode, uint64_t rot_seed,
                                float *out_W) {
    return sioq_hi6_decode(codes, scales_f16, rows, cols, scale_mode,
                           rot_seed ? SIOQ_ROT_H128 : SIOQ_ROT_NONE, rot_seed, out_W);
}

sioq_status_t sioq_hint6_gemm_a8_ref(const int8_t *A_i8, const float *act_row_scales,
                                     const uint8_t *codes, const uint16_t *scales_f16,
                                     sioq_scale_mode_t scale_mode,
                                     uint32_t M, uint32_t N, uint32_t K,
                                     float *out_C) {
    return sioq_hi6_gemm_i8_ref(A_i8, act_row_scales, codes, scales_f16, scale_mode, M, N, K, out_C);
}

sioq_status_t sioq_hint4_encode(const float *W, uint32_t rows, uint32_t cols,
                                sioq_scale_mode_t scale_mode, uint64_t rot_seed,
                                uint8_t *out_codes, uint8_t *out_subscales,
                                uint16_t *out_super_f16) {
    return sioq_hi4_encode(W, rows, cols, scale_mode,
                           rot_seed ? SIOQ_ROT_H128 : SIOQ_ROT_NONE, rot_seed,
                           true, out_codes, out_subscales, out_super_f16);
}

sioq_status_t sioq_hint4_unpack_i8(const uint8_t *codes, const uint8_t *subscales,
                                   uint32_t rows, uint32_t cols,
                                   sioq_scale_mode_t scale_mode,
                                   int8_t *out_w_i8) {
    return sioq_hi4_unpack_i8(codes, subscales, rows, cols, scale_mode, out_w_i8);
}

sioq_status_t sioq_hint4_decode(const uint8_t *codes, const uint8_t *subscales,
                                const uint16_t *super_f16,
                                uint32_t rows, uint32_t cols,
                                sioq_scale_mode_t scale_mode, uint64_t rot_seed,
                                float *out_W) {
    return sioq_hi4_decode(codes, subscales, super_f16, rows, cols, scale_mode,
                           rot_seed ? SIOQ_ROT_H128 : SIOQ_ROT_NONE, rot_seed, out_W);
}

sioq_status_t sioq_hint4_gemm_a8_ref(const int8_t *A_i8, const float *act_row_scales,
                                     const uint8_t *codes, const uint8_t *subscales,
                                     const uint16_t *super_f16,
                                     sioq_scale_mode_t scale_mode,
                                     uint32_t M, uint32_t N, uint32_t K,
                                     float *out_C) {
    return sioq_hi4_gemm_i8_ref(A_i8, act_row_scales, codes, subscales, super_f16,
                                scale_mode, M, N, K, out_C);
}

/* =========================================================================
 * SIOQ v0.9.1: nf4_row Host PLE Table Codec (66 B/row for dim=128)
 * ========================================================================= */

const float SIOQ_NF4_LUT[16] = {
    -1.0000000000000000f,
    -0.6961928009986877f,
    -0.5250730514526367f,
    -0.39491748809814453f,
    -0.28444138169288635f,
    -0.18477343022823334f,
    -0.09105003625154495f,
     0.0000000000000000f,
     0.07958029955625534f,
     0.16093020141124725f,
     0.24611230194568634f,
     0.33791524171829224f,
     0.44070982933044434f,
     0.5626170039176941f,
     0.7229568362236023f,
     1.0000000000000000f
};

static inline uint16_t ple_f32_to_bf16_rne(float x) {
    uint32_t u = 0u;
    memcpy(&u, &x, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return (uint16_t)((u >> 16u) | 0x0040u); /* quiet NaN */
    }
    const uint32_t lsb = (u >> 16u) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16u);
}

static inline float ple_bf16_to_f32(uint16_t b) {
    const uint32_t u = ((uint32_t)b) << 16u;
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint8_t ple_nf4_nearest(float v) {
    if (v <= -1.0f) return 0u;
    if (v >=  1.0f) return 15u;
    uint8_t best = 7u;
    float best_err = fabsf(v - SIOQ_NF4_LUT[7]);
    for (uint8_t i = 0u; i < 16u; ++i) {
        const float err = fabsf(v - SIOQ_NF4_LUT[i]);
        if (err < best_err) {
            best_err = err;
            best = i;
        }
    }
    return best;
}

sioq_status_t sioq_ple_nf4_encode_row(const float *row_f32,
                                      uint32_t dim,
                                      uint8_t *out_row) {
    if (!row_f32 || !out_row || dim == 0u || (dim & 1u) != 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    float amax = 0.0f;
    for (uint32_t i = 0u; i < dim; ++i) {
        if (!isfinite(row_f32[i])) return SIOQ_ERR_INVALID_ARG;
        const float a = fabsf(row_f32[i]);
        if (a > amax) amax = a;
    }
    const uint16_t scale_bf16 = (amax > 0.0f) ? ple_f32_to_bf16_rne(amax) : 0u;
    out_row[0] = (uint8_t)(scale_bf16 & 0xFFu);
    out_row[1] = (uint8_t)((scale_bf16 >> 8u) & 0xFFu);

    const float scale_f32 = ple_bf16_to_f32(scale_bf16);
    const float inv = (scale_f32 > 0.0f) ? (1.0f / scale_f32) : 0.0f;
    uint8_t *nibbles = out_row + 2u;
    for (uint32_t j = 0u; j < (dim >> 1u); ++j) {
        const uint8_t q0 = (inv > 0.0f) ? ple_nf4_nearest(row_f32[2u * j] * inv) : 7u;
        const uint8_t q1 = (inv > 0.0f) ? ple_nf4_nearest(row_f32[2u * j + 1u] * inv) : 7u;
        nibbles[j] = (uint8_t)((q0 & 0x0Fu) | ((q1 & 0x0Fu) << 4u));
    }
    return SIOQ_OK;
}

sioq_status_t sioq_ple_nf4_decode_row(const uint8_t *enc_row,
                                      uint32_t dim,
                                      float *out_f32) {
    if (!enc_row || !out_f32 || dim == 0u || (dim & 1u) != 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    const uint16_t scale_bf16 = (uint16_t)enc_row[0] | ((uint16_t)enc_row[1] << 8u);
    if ((scale_bf16 & 0x7F80u) == 0x7F80u) return SIOQ_ERR_INVALID_ARG;
    const float scale = ple_bf16_to_f32(scale_bf16);
    const uint8_t *nibbles = enc_row + 2u;
    for (uint32_t j = 0u; j < (dim >> 1u); ++j) {
        const uint8_t b = nibbles[j];
        out_f32[2u * j]      = scale * SIOQ_NF4_LUT[b & 0x0Fu];
        out_f32[2u * j + 1u] = scale * SIOQ_NF4_LUT[(b >> 4u) & 0x0Fu];
    }
    return SIOQ_OK;
}

sioq_status_t sioq_ple_nf4_decode_row_bf16(const uint8_t *enc_row,
                                           uint32_t dim,
                                           uint16_t *out_bf16) {
    if (!enc_row || !out_bf16 || dim == 0u || (dim & 1u) != 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    const uint16_t scale_bf16 = (uint16_t)enc_row[0] | ((uint16_t)enc_row[1] << 8u);
    if ((scale_bf16 & 0x7F80u) == 0x7F80u) return SIOQ_ERR_INVALID_ARG;
    const float scale = ple_bf16_to_f32(scale_bf16);
    const uint8_t *nibbles = enc_row + 2u;
    for (uint32_t j = 0u; j < (dim >> 1u); ++j) {
        const uint8_t b = nibbles[j];
        out_bf16[2u * j]      = ple_f32_to_bf16_rne(scale * SIOQ_NF4_LUT[b & 0x0Fu]);
        out_bf16[2u * j + 1u] = ple_f32_to_bf16_rne(scale * SIOQ_NF4_LUT[(b >> 4u) & 0x0Fu]);
    }
    return SIOQ_OK;
}

sioq_status_t sioq_ple_table_init_header(sioq_ple_table_header_t *hdr,
                                         sioq_ple_enc_t enc,
                                         uint64_t num_rows,
                                         uint32_t row_dim,
                                         uint32_t row_stride_bytes,
                                         uint64_t data_offset) {
    if (!hdr || num_rows == 0ULL || (uint32_t)enc > (uint32_t)SIOQ_PLE_ENC_MAX) {
        return SIOQ_ERR_INVALID_ARG;
    }
    const uint32_t min_stride = sioq_ple_row_bytes(enc, row_dim);
    if (min_stride == 0u) return SIOQ_ERR_INVALID_ARG;
    const uint32_t eff_stride = (row_stride_bytes == 0u) ? min_stride : row_stride_bytes;
    if (eff_stride < min_stride) return SIOQ_ERR_INVALID_ARG;
    const uint64_t eff_off = (data_offset == 0ULL) ? (uint64_t)sizeof(sioq_ple_table_header_t) : data_offset;
    if (eff_off < (uint64_t)sizeof(sioq_ple_table_header_t) || (eff_off & 63ULL) != 0ULL) {
        return SIOQ_ERR_INVALID_ARG;
    }
    memset(hdr, 0, sizeof(*hdr));
    hdr->magic = SIOQ_PLE_MAGIC;
    hdr->version = SIOQ_PLE_HEADER_VERSION;
    hdr->encoding = (uint32_t)enc;
    hdr->num_rows = num_rows;
    hdr->row_dim = row_dim;
    hdr->row_stride_bytes = eff_stride;
    hdr->data_offset = eff_off;
    hdr->flags = 0u;
    hdr->header_crc32 = 0u;
    hdr->header_crc32 = sioq_crc32c(hdr, sizeof(*hdr), 0u);
    return SIOQ_OK;
}

bool sioq_ple_table_validate(const void *blob,
                             size_t blob_bytes,
                             sioq_ple_table_header_t *out_hdr) {
    if (!blob || blob_bytes < sizeof(sioq_ple_table_header_t)) return false;
    sioq_ple_table_header_t hdr;
    memcpy(&hdr, blob, sizeof(hdr));
    if (hdr.magic != SIOQ_PLE_MAGIC || hdr.version != SIOQ_PLE_HEADER_VERSION) return false;
    if (hdr.encoding > (uint32_t)SIOQ_PLE_ENC_MAX) return false;
    const uint32_t stored_crc = hdr.header_crc32;
    hdr.header_crc32 = 0u;
    if (sioq_crc32c(&hdr, sizeof(hdr), 0u) != stored_crc) return false;
    hdr.header_crc32 = stored_crc;

    const uint32_t min_stride = sioq_ple_row_bytes((sioq_ple_enc_t)hdr.encoding, hdr.row_dim);
    if (min_stride == 0u || hdr.num_rows == 0ULL || hdr.row_stride_bytes < min_stride) return false;
    if (hdr.data_offset < (uint64_t)sizeof(hdr) || (hdr.data_offset & 63ULL) != 0ULL) return false;
    if (hdr.data_offset > (uint64_t)blob_bytes) return false;
    if (hdr.num_rows > ((uint64_t)blob_bytes - hdr.data_offset) / (uint64_t)hdr.row_stride_bytes) {
        return false;
    }
    if (out_hdr) *out_hdr = hdr;
    return true;
}

sioq_status_t sioq_ple_table_lookup_f32(const void *blob,
                                        size_t blob_bytes,
                                        uint64_t row_idx,
                                        float *out_f32) {
    if (!blob || !out_f32) return SIOQ_ERR_INVALID_ARG;
    sioq_ple_table_header_t hdr;
    if (!sioq_ple_table_validate(blob, blob_bytes, &hdr)) return SIOQ_ERR_BAD_MAGIC;
    if (row_idx >= hdr.num_rows) return SIOQ_ERR_INVALID_ARG;

    const uint8_t *row_ptr = (const uint8_t *)blob + hdr.data_offset + row_idx * (uint64_t)hdr.row_stride_bytes;
    switch ((sioq_ple_enc_t)hdr.encoding) {
        case SIOQ_PLE_ENC_NF4_ROW:
            return sioq_ple_nf4_decode_row(row_ptr, hdr.row_dim, out_f32);
        case SIOQ_PLE_ENC_BF16:
            for (uint32_t i = 0u; i < hdr.row_dim; ++i) {
                const uint16_t b = (uint16_t)row_ptr[2u * i] | ((uint16_t)row_ptr[2u * i + 1u] << 8u);
                out_f32[i] = ple_bf16_to_f32(b);
            }
            return SIOQ_OK;
        case SIOQ_PLE_ENC_FP16:
            for (uint32_t i = 0u; i < hdr.row_dim; ++i) {
                const uint16_t h = (uint16_t)row_ptr[2u * i] | ((uint16_t)row_ptr[2u * i + 1u] << 8u);
                out_f32[i] = sioq_f16_to_f32(h);
            }
            return SIOQ_OK;
        default:
            return SIOQ_ERR_UNSUPPORTED;
    }
}
