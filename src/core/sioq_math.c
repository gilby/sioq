#include "sioq_math.h"
#include "sioq_hardening.h"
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

/* v0.9.3 SiOQ-CPT symmetric zero-mean 64-byte Gaussian-optimal LUTs (center idx=31 -> 0) */
const int8_t SIOQ_CPT_LUT_I8[64] = {
    -120, -105, -95, -88, -82, -77, -72, -68,
     -64,  -60, -57, -54, -51, -48, -45, -42,
     -39,  -36, -34, -31, -29, -26, -24, -21,
     -19,  -16, -13, -11,  -8,  -6,  -3,   0,
       3,    6,   8,  11,  13,  16,  19,  21,
      24,   26,  29,  31,  34,  36,  39,  42,
      45,   48,  51,  54,  57,  60,  64,  68,
      72,   77,  82,  88,  95, 105, 120,   0
};

const uint8_t SIOQ_CPT_LUT_FP8[64] = {
    0xDDu, 0xDCu, 0xDAu, 0xDAu, 0xD9u, 0xD8u, 0xD8u, 0xD7u,
    0xD6u, 0xD5u, 0xD5u, 0xD4u, 0xD3u, 0xD2u, 0xD2u, 0xD1u,
    0xD1u, 0xD0u, 0xCFu, 0xCEu, 0xCDu, 0xCBu, 0xCAu, 0xC9u,
    0xC8u, 0xC6u, 0xC4u, 0xC2u, 0xBEu, 0xBAu, 0xB2u, 0x00u,
    0x32u, 0x3Au, 0x3Eu, 0x42u, 0x44u, 0x46u, 0x48u, 0x49u,
    0x4Au, 0x4Bu, 0x4Du, 0x4Eu, 0x4Fu, 0x50u, 0x51u, 0x51u,
    0x52u, 0x52u, 0x53u, 0x54u, 0x55u, 0x55u, 0x56u, 0x57u,
    0x58u, 0x58u, 0x59u, 0x5Au, 0x5Au, 0x5Cu, 0x5Du, 0x00u
};

float sioq_e4m3_to_f32(uint8_t bits) {
    const float sgn = (bits & 0x80u) ? -1.0f : 1.0f;
    const uint32_t e = (bits >> 3u) & 0x0Fu;
    const uint32_t m = bits & 0x07u;
    if (e == 15u && m == 7u) return 0.0f; /* NaN -> 0 */
    if (e == 0u) return sgn * ((float)m * 0.125f) * ldexpf(1.0f, -6);
    return sgn * (1.0f + (float)m * 0.125f) * ldexpf(1.0f, (int)e - 7);
}

uint8_t sioq_f32_to_e4m3(float x) {
    if (!isfinite(x) || x == 0.0f) return 0u;
    const uint8_t sgn = (x < 0.0f) ? 0x80u : 0x00u;
    const float ax = fabsf(x);
    if (ax >= 448.0f) return (uint8_t)(sgn | 0x7Eu);
    if (ax < ldexpf(1.0f, -6)) {
        int m = (int)lrintf(ax * 512.0f);
        if (m <= 0) return 0u;
        if (m >= 8) return (uint8_t)(sgn | (1u << 3u));
        return (uint8_t)(sgn | (uint8_t)m);
    }
    int exp = 0;
    float mant = frexpf(ax, &exp); /* ax = mant * 2^exp, mant in [0.5, 1.0) */
    int e = exp - 1;
    int m = (int)lrintf((mant * 2.0f - 1.0f) * 8.0f);
    if (m >= 8) { m = 0; e += 1; }
    int biased = e + 7;
    if (biased >= 15 && m >= 7) return (uint8_t)(sgn | 0x7Eu);
    if (biased > 15) return (uint8_t)(sgn | 0x7Eu);
    if (biased <= 0) return (uint8_t)(sgn | (uint8_t)(m > 0 ? m : 1));
    return (uint8_t)(sgn | ((uint8_t)biased << 3u) | ((uint8_t)m & 7u));
}

/* Procedural 16-bit codebook evaluator:
 *   - SIOQ_CB_POP25   : Universal direct-INT8 25-level popcount(mix16(s) >> 8) - 12 in {-12..+12}
 *   - SIOQ_CB_CPT_I8  : 2-mul top-5-bit sum Gaussian-optimal 64B INT8 LUT in [-120..+120]
 *   - SIOQ_CB_CPT_FP8 : 2-mul top-5-bit sum Gaussian-optimal 64B FP8 E4M3 LUT */
float sioq_codebook_eval(uint16_t state16, sioq_codebook_t cb) {
    if (cb == SIOQ_CB_POP25) {
        return (float)sioq_pop25_eval_i8(state16);
    }
    if (cb == SIOQ_CB_CPT_I8) {
        return (float)sioq_cpt_eval_i8(state16);
    }
    if (cb == SIOQ_CB_CPT_FP8) {
        return sioq_cpt_eval_fp8_f32(state16);
    }
    return 0.0f;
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
 * Wide 2-Sided Sylvester FWHT (<=4096)
 * ========================================================================= */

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

int8_t sioq_hi4_subscale_to_i8(int8_t q4, uint8_t sub_code4, sioq_scale_mode_t scale_mode) {
    (void)scale_mode;
    int32_t q = (int32_t)q4;
    if (q < -7) q = -7;
    if (q > 7)  q = 7;
    const int32_t m = (int32_t)(sub_code4 & 0xFu) + 1; /* 1..16 */
    return (int8_t)(q * m); /* exact in [-112..+112] */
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
        if (!isfinite(row[k])) return SIOQ_ERR_INVALID_ARG;
        row[k] = (rot_mode != SIOQ_ROT_NONE && rot_signs) ? (row[k] * rot_signs[k]) : row[k];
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
    for (uint32_t k = 0u; k < cols; ++k) {
        if (!isfinite(row[k])) return SIOQ_ERR_OVERFLOW;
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
            uint16_t sf16 = 0u;
            st = sioq_encode_scale_f16(amax / 127.0f, &sf16);
            if (st != SIOQ_OK) {
                free(row_buf);
                free(rot_signs);
                return st;
            }
            hi_super_f16[r] = sf16;
            const float step = sioq_f16_to_f32(sf16);
            if (sf16 == 0u || step == 0.0f) {
                memset(dst, 0, cols);
            } else {
                for (uint32_t k = 0u; k < cols; ++k) {
                    dst[k] = (int8_t)sioq_rne_clamp_i32(row_buf[k] / step, -127, 127);
                }
            }
        } else {
            for (uint32_t b = 0u; b < n_blk; ++b) {
                const uint32_t k0 = b << 7u;
                float amax = 0.0f;
                for (uint32_t j = 0u; j < 128u; ++j) {
                    float a = fabsf(row_buf[k0 + j]);
                    if (a > amax) amax = a;
                }
                uint16_t sf16 = 0u;
                st = sioq_encode_scale_f16(amax / 127.0f, &sf16);
                if (st != SIOQ_OK) {
                    free(row_buf);
                    free(rot_signs);
                    return st;
                }
                hi_super_f16[(size_t)r * n_blk + b] = sf16;
                const float step = sioq_f16_to_f32(sf16);
                if (sf16 == 0u || step == 0.0f) {
                    memset(dst + k0, 0, 128u);
                } else {
                    for (uint32_t j = 0u; j < 128u; ++j) {
                        dst[k0 + j] = (int8_t)sioq_rne_clamp_i32(row_buf[k0 + j] / step, -127, 127);
                    }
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
    const uint32_t n_blk = cols >> 7u;
    const size_t n_scales = (scale_mode == SIOQ_SCALE_HI_ROW_F16)
                                ? (size_t)rows
                                : ((size_t)rows * (size_t)n_blk);
    sioq_status_t vst = sioq_validate_scales_f16_nonneg(hi_super_f16, n_scales);
    if (vst != SIOQ_OK) return vst;

    const bool use_rot = (rot_mode != SIOQ_ROT_NONE && rot_seed != 0ULL);
    float *rot_signs = use_rot ? (float *)malloc((size_t)cols * sizeof(float)) : NULL;
    if (use_rot && !rot_signs) {
        return SIOQ_ERR_OOM;
    }
    if (rot_signs) {
        sioq_gen_signs(rot_seed, cols, rot_signs);
    }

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
    const size_t n_scales = (scale_mode == SIOQ_SCALE_HI_ROW_F16)
                                ? (size_t)N
                                : ((size_t)N * (size_t)n_blk);
    sioq_status_t vst = sioq_validate_scales_f16_nonneg(hi_super_f16, n_scales);
    if (vst != SIOQ_OK) return vst;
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
            uint16_t sf16 = 0u;
            st = sioq_encode_scale_f16(amax / 124.0f, &sf16);
            if (st != SIOQ_OK) {
                free(row_buf);
                free(rot_signs);
                return st;
            }
            hi_super_f16[r] = sf16;
            const float step = 4.0f * sioq_f16_to_f32(sf16);
            for (uint32_t k = 0u; k < cols; ++k) {
                const int32_t q = (sf16 == 0u || step == 0.0f)
                                      ? 0
                                      : sioq_rne_clamp_i32(row_buf[k] / step, -31, 31);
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
                uint16_t sf16 = 0u;
                st = sioq_encode_scale_f16(amax / 124.0f, &sf16);
                if (st != SIOQ_OK) {
                    free(row_buf);
                    free(rot_signs);
                    return st;
                }
                hi_super_f16[(size_t)r * n_blk + b] = sf16;
                const float step = 4.0f * sioq_f16_to_f32(sf16);
                for (uint32_t j = 0u; j < 128u; ++j) {
                    const uint32_t k = k0 + j;
                    const int32_t q = (sf16 == 0u || step == 0.0f)
                                          ? 0
                                          : sioq_rne_clamp_i32(row_buf[k] / step, -31, 31);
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
    const uint32_t n_blk = cols >> 7u;
    const size_t n_scales = (scale_mode == SIOQ_SCALE_HI_ROW_F16)
                                ? (size_t)rows
                                : ((size_t)rows * (size_t)n_blk);
    sioq_status_t vst = sioq_validate_scales_f16_nonneg(hi_super_f16, n_scales);
    if (vst != SIOQ_OK) return vst;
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
           scale_mode == SIOQ_SCALE_HI4_ROW_U4;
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
        if (fast_bracket && sup > 1e-20f) {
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
            const float m = (float)(c + 1u);
            const float step = m * sup;
            double err = 0.0;
            int8_t cand_q[16];
            for (uint32_t i = 0u; i < 16u; ++i) {
                const float wv = w16[i];
                const int32_t q = (step > 0.0f) ? sioq_rne_clamp_i32(wv / step, -7, 7) : 0;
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

static sioq_status_t hi4_choose_super_f16(const float *seg, uint32_t seg_len,
                                          sioq_scale_mode_t scale_mode, bool mse_clip,
                                          uint16_t *out_sup_f16) {
    float amax = 0.0f;
    for (uint32_t i = 0u; i < seg_len; ++i) {
        if (!isfinite(seg[i])) return SIOQ_ERR_INVALID_ARG;
        float a = fabsf(seg[i]);
        if (a > amax) amax = a;
    }
    if (amax == 0.0f) {
        *out_sup_f16 = 0x0000u;
        return SIOQ_OK;
    }
    const float sup0 = amax / 112.0f;
    uint16_t unclipped = 0u;
    sioq_status_t st = sioq_encode_scale_f16(sup0, &unclipped);
    if (st != SIOQ_OK) return st;
    if (!mse_clip) {
        *out_sup_f16 = unclipped;
        return SIOQ_OK;
    }

    static const float k_alphas[7] = {1.00f, 0.94f, 0.88f, 0.82f, 0.76f, 0.70f, 0.64f};
    float best_alpha = 1.00f;
    uint16_t best_sup_f16 = unclipped;
    double best_err = 1e300;
    for (size_t a = 0u; a < 7u; ++a) {
        uint16_t cand = 0u;
        if (sioq_encode_scale_f16(sup0 * k_alphas[a], &cand) != SIOQ_OK || cand == 0u) continue;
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
        uint16_t cand = 0u;
        if (sioq_encode_scale_f16(sup0 * al, &cand) != SIOQ_OK || cand == 0u || cand == best_sup_f16) continue;
        double err = hi4_eval_or_pack_segment(seg, seg_len, cand, scale_mode, true, NULL, NULL, 0u);
        if (err < best_err) {
            best_err = err;
            best_sup_f16 = cand;
        }
    }
    *out_sup_f16 = best_sup_f16;
    return SIOQ_OK;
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
            uint16_t sup_f16 = 0u;
            st = hi4_choose_super_f16(row_buf, cols, scale_mode, mse_clip, &sup_f16);
            if (st != SIOQ_OK) {
                free(row_buf);
                free(rot_signs);
                return st;
            }
            hi_super_f16[r] = sup_f16;
            (void)hi4_eval_or_pack_segment(row_buf, cols, sup_f16, scale_mode, false, rcodes, rsubs, 0u);
        } else {
            for (uint32_t b = 0u; b < n_blk; ++b) {
                const uint32_t k0 = b << 7u;
                uint16_t sup_f16 = 0u;
                st = hi4_choose_super_f16(row_buf + k0, 128u, scale_mode, mse_clip, &sup_f16);
                if (st != SIOQ_OK) {
                    free(row_buf);
                    free(rot_signs);
                    return st;
                }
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
    const uint32_t n_blk = cols >> 7u;
    const size_t n_scales = (scale_mode == SIOQ_SCALE_HI4_ROW_U4)
                                ? (size_t)rows
                                : ((size_t)rows * (size_t)n_blk);
    sioq_status_t vst = sioq_validate_scales_f16_nonneg(hi_super_f16, n_scales);
    if (vst != SIOQ_OK) return vst;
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

sioq_status_t sioq_ple_i8_encode_row(const float *row_f32,
                                     uint32_t dim,
                                     uint8_t *out_row) {
    if (!row_f32 || !out_row || dim == 0u || dim > (UINT32_MAX - 2u)) {
        return SIOQ_ERR_INVALID_ARG;
    }
    float amax = 0.0f;
    for (uint32_t i = 0u; i < dim; ++i) {
        if (!isfinite(row_f32[i])) return SIOQ_ERR_INVALID_ARG;
        const float a = fabsf(row_f32[i]);
        if (a > amax) amax = a;
    }
    const uint16_t scale_bf16 = (amax > 0.0f) ? ple_f32_to_bf16_rne(amax) : 0u;
    if ((scale_bf16 & 0x7F80u) == 0x7F80u) return SIOQ_ERR_OVERFLOW;
    out_row[0] = (uint8_t)(scale_bf16 & 0xFFu);
    out_row[1] = (uint8_t)((scale_bf16 >> 8u) & 0xFFu);

    const float scale_f32 = ple_bf16_to_f32(scale_bf16);
    const float inv_step = (scale_f32 > 0.0f) ? (127.0f / scale_f32) : 0.0f;
    int8_t *codes = (int8_t *)(out_row + 2u);
    for (uint32_t i = 0u; i < dim; ++i) {
        if (inv_step > 0.0f) {
            int q = (int)rintf(row_f32[i] * inv_step);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            codes[i] = (int8_t)q;
        } else {
            codes[i] = 0;
        }
    }
    return SIOQ_OK;
}

sioq_status_t sioq_ple_i8_decode_row(const uint8_t *enc_row,
                                     uint32_t dim,
                                     float *out_f32) {
    if (!enc_row || !out_f32 || dim == 0u || dim > (UINT32_MAX - 2u)) {
        return SIOQ_ERR_INVALID_ARG;
    }
    const uint16_t scale_bf16 = (uint16_t)enc_row[0] | ((uint16_t)enc_row[1] << 8u);
    if ((scale_bf16 & 0x7F80u) == 0x7F80u) return SIOQ_ERR_INVALID_ARG;
    const float step = ple_bf16_to_f32(scale_bf16) / 127.0f;
    const int8_t *codes = (const int8_t *)(enc_row + 2u);
    for (uint32_t i = 0u; i < dim; ++i) {
        out_f32[i] = step * (float)codes[i];
    }
    return SIOQ_OK;
}

sioq_status_t sioq_ple_i8_decode_row_bf16(const uint8_t *enc_row,
                                          uint32_t dim,
                                          uint16_t *out_bf16) {
    if (!enc_row || !out_bf16 || dim == 0u || dim > (UINT32_MAX - 2u)) {
        return SIOQ_ERR_INVALID_ARG;
    }
    const uint16_t scale_bf16 = (uint16_t)enc_row[0] | ((uint16_t)enc_row[1] << 8u);
    if ((scale_bf16 & 0x7F80u) == 0x7F80u) return SIOQ_ERR_INVALID_ARG;
    const float step = ple_bf16_to_f32(scale_bf16) / 127.0f;
    const int8_t *codes = (const int8_t *)(enc_row + 2u);
    for (uint32_t i = 0u; i < dim; ++i) {
        out_bf16[i] = ple_f32_to_bf16_rne(step * (float)codes[i]);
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
        case SIOQ_PLE_ENC_I8_ROW:
            return sioq_ple_i8_decode_row(row_ptr, hdr.row_dim, out_f32);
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
