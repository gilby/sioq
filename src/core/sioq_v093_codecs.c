#include "sioq_math.h"
#include "sioq_trellis.h"
#include "sioq_hardening.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * SIOQ v0.9.3: Speed / Quality / Both Codecs
 *   - HSQ4 (Zero-LUT HSQ4-Unif-G8 & 16B-LUT HSQ4-Gauss-G16-U4)
 *   - PRQ  (Stateless 16-bit seed -> 8 int8 or 8 E2M1 FP4)
 *   - RM(1,3) [8,4] +0.50 bpw extended-Hamming refinement plane
 *   - Lossless L0 BF16 Top-3 Exponent Packing (0-bit exact)
 *   - DAMP Decay-Aware Recurrent-State Quantization (Q8/Q6/Q4)
 *   - Unified Speed / Quality / Both Packing Selector
 * ========================================================================= */

const int8_t SIOQ_HSQ4_LUT_GAUSS[16] = {
    -124, -100, -80, -63, -48, -34, -20, -7,
       7,   20,  34,  48,  63,  80, 100, 124
};

static inline uint8_t f32_to_e2m1_code(float x) {
    const uint8_t sgn = (x < 0.0f) ? 8u : 0u;
    const float ax = fabsf(x);
    uint8_t c;
    if      (ax < 0.25f) c = 0u;
    else if (ax < 0.75f) c = 1u;
    else if (ax < 1.25f) c = 2u;
    else if (ax < 1.75f) c = 3u;
    else if (ax < 2.50f) c = 4u;
    else if (ax < 3.50f) c = 5u;
    else if (ax < 5.00f) c = 6u;
    else                 c = 7u;
    return (c == 0u) ? 0u : (uint8_t)(sgn | c);
}

static inline float e2m1_code_to_f32(uint8_t c) {
    static const float k_e2m1_pos[8] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f
    };
    const float v = k_e2m1_pos[c & 7u];
    return (c & 8u) ? -v : v;
}

static sioq_status_t apply_row_rotation(float *buf, uint32_t rows, uint32_t cols,
                                        sioq_rotation_t rot_mode, uint64_t rot_seed,
                                        bool forward) {
    if (forward) {
        sioq_status_t vst = sioq_validate_finite_f32(buf, (size_t)rows * (size_t)cols);
        if (vst != SIOQ_OK) return vst;
    }
    if (rot_mode == SIOQ_ROT_NONE) return SIOQ_OK;
    uint32_t rw = 128u;
    if (rot_mode == SIOQ_ROT_HWIDE) {
        rw = sioq_rot_wide_width(cols);
    } else if (rot_mode != SIOQ_ROT_H128) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if ((cols % rw) != 0u) return SIOQ_ERR_INVALID_ARG;

    float *signs = (float *)malloc((size_t)cols * sizeof(float));
    if (!signs) return SIOQ_ERR_OOM;
    sioq_gen_signs(rot_seed, (size_t)cols, signs);

    for (uint32_t r = 0u; r < rows; ++r) {
        float *row = buf + (size_t)r * cols;
        if (forward) {
            for (uint32_t c = 0u; c < cols; ++c) row[c] *= signs[c];
            for (uint32_t b = 0u; b < cols; b += rw) {
                if (rw == 128u) sioq_fwht128_1d(row + b);
                else            (void)sioq_fwht_1d(row + b, rw);
            }
            for (uint32_t c = 0u; c < cols; ++c) {
                if (!isfinite(row[c])) {
                    free(signs);
                    return SIOQ_ERR_OVERFLOW;
                }
            }
        } else {
            for (uint32_t b = 0u; b < cols; b += rw) {
                if (rw == 128u) sioq_fwht128_1d(row + b);
                else            (void)sioq_fwht_1d(row + b, rw);
            }
            for (uint32_t c = 0u; c < cols; ++c) row[c] *= signs[c];
        }
    }
    free(signs);
    return SIOQ_OK;
}

/* =========================================================================
 * 1. HSQ4 (SIOQ_TIER_HSQ4 = 18)
 *    - SIOQ_SCALE_HSQ4_ROW_U2_G8  (14): Speed & Both — 0-LUT, 0-shift INT8
 *    - SIOQ_SCALE_HSQ4_ROW_U4_G16 (8) : Quality — 16B Gaussian LUT + G16 U4
 * ========================================================================= */

static inline uint8_t hsq4_find_best_q_unif(float target_i8, uint8_t cg2) {
    /* Levels are (2*q - 15) * (2*(4 - cg2)).
     * Invert analytically: q_cont = (target / (4*(4 - cg2))) + 7.5 */
    const float step = (float)(4 * (4 - (int)(cg2 & 3u)));
    return (uint8_t)sioq_rne_clamp_i32(target_i8 / step + 7.5f, 0, 15);
}

static inline uint8_t hsq4_find_best_q_gauss(float target_i8, uint8_t mg4) {
    uint8_t best_q = 0u;
    float best_d = 1e30f;
    for (uint8_t q = 0u; q < 16u; ++q) {
        const float v = (float)sioq_hsq4_gauss_g16_to_i8(q, mg4);
        const float d = fabsf(target_i8 - v);
        if (d < best_d) {
            best_d = d;
            best_q = q;
        }
    }
    return best_q;
}

sioq_status_t sioq_hsq4_encode_packed(const float *W, uint32_t rows, uint32_t cols,
                                      sioq_scale_mode_t scale_mode,
                                      sioq_rotation_t rot_mode, uint64_t rot_seed,
                                      uint8_t *out_codes, uint8_t *out_scales) {
    if (!W || !out_codes || !out_scales || rows == 0u || cols == 0u || (cols & 127u) != 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (cols > SIOQ_INT8_K_MAX) {
        return SIOQ_ERR_OVERFLOW;
    }
    const bool is_g8 = (scale_mode == SIOQ_SCALE_HSQ4_ROW_U2_G8);
    const bool is_g16 = (scale_mode == SIOQ_SCALE_HSQ4_ROW_U4_G16);
    if (!is_g8 && !is_g16) {
        return SIOQ_ERR_INVALID_ARG;
    }

    float *Wr = (float *)malloc((size_t)rows * cols * sizeof(float));
    if (!Wr) return SIOQ_ERR_OOM;
    memcpy(Wr, W, (size_t)rows * cols * sizeof(float));

    sioq_status_t st = apply_row_rotation(Wr, rows, cols, rot_mode, rot_seed, true);
    if (st != SIOQ_OK) {
        free(Wr);
        return st;
    }

    uint16_t *super_f16 = (uint16_t *)out_scales;
    uint8_t  *sub_bytes = out_scales + (size_t)rows * sizeof(uint16_t);
    const size_t sub_row_bytes = (size_t)(cols >> 5u); /* 1 B per 32 weights for both G8-U2 and G16-U4 */
    const size_t code_row_bytes = (size_t)(cols >> 1u);
    const uint32_t gsize = is_g8 ? 8u : 16u;
    const uint32_t n_sc  = is_g8 ? 4u : 16u;
    const float max_lut  = is_g8 ? 120.0f : 124.0f;

    uint8_t *best_q   = (uint8_t *)calloc((size_t)cols, 1u);
    uint8_t *tmp_q    = (uint8_t *)calloc((size_t)cols, 1u);
    uint8_t *best_sub = (uint8_t *)calloc((size_t)(cols / gsize), 1u);
    uint8_t *tmp_sub  = (uint8_t *)calloc((size_t)(cols / gsize), 1u);
    if (!best_q || !tmp_q || !best_sub || !tmp_sub) {
        free(best_q); free(tmp_q); free(best_sub); free(tmp_sub); free(Wr);
        return SIOQ_ERR_OOM;
    }

    for (uint32_t r = 0u; r < rows; ++r) {
        const float *wr = Wr + (size_t)r * cols;
        float amax = 0.0f;
        for (uint32_t c = 0u; c < cols; ++c) {
            if (!isfinite(wr[c])) {
                free(best_q); free(tmp_q); free(best_sub); free(tmp_sub); free(Wr);
                return SIOQ_ERR_INVALID_ARG;
            }
            const float a = fabsf(wr[c]);
            if (a > amax) amax = a;
        }
        if (amax <= 0.0f) {
            super_f16[r] = 0u;
            memset(out_codes + (size_t)r * code_row_bytes, 0x88, code_row_bytes);
            memset(sub_bytes + (size_t)r * sub_row_bytes, 0, sub_row_bytes);
            continue;
        }

        uint16_t unclipped_f16 = 0u;
        sioq_status_t sst = sioq_encode_scale_f16(amax / max_lut, &unclipped_f16);
        if (sst != SIOQ_OK) {
            free(best_q); free(tmp_q); free(best_sub); free(tmp_sub); free(Wr);
            return sst;
        }

        double best_re = 1e300;
        uint16_t best_sup_f16 = unclipped_f16;
        bool found = false;

        /* MSE-optimal per-row super-scale search over 7 clipping ratios + guaranteed unclipped fallback */
        for (int t = 0; t <= 7; ++t) {
            uint16_t sf16 = 0u;
            if (t <= 6) {
                const float clip = 0.72f + 0.05f * (float)t;
                if (sioq_encode_scale_f16((amax * clip) / max_lut, &sf16) != SIOQ_OK) continue;
            } else {
                if (found) break;
                sf16 = unclipped_f16;
            }
            const float sup = sioq_f16_to_f32(sf16);
            if (!(sup > 0.0f) || !isfinite(sup)) continue;

            double re = 0.0;
            const uint32_t ng = cols / gsize;
            for (uint32_t g = 0u; g < ng; ++g) {
                const float *wg = wr + (size_t)g * gsize;
                double bge = 1e300;
                uint8_t bsc = 0u;
                uint8_t bqg[16];
                memset(bqg, 0, sizeof(bqg));
                for (uint32_t sc = 0u; sc < n_sc; ++sc) {
                    double ge = 0.0;
                    uint8_t qg[16];
                    for (uint32_t i = 0u; i < gsize; ++i) {
                        const float target = wg[i] / sup;
                        const uint8_t q = is_g8
                            ? hsq4_find_best_q_unif(target, (uint8_t)sc)
                            : hsq4_find_best_q_gauss(target, (uint8_t)sc);
                        const int8_t wi8 = is_g8
                            ? sioq_hsq4_unif_g8_to_i8(q, (uint8_t)sc)
                            : sioq_hsq4_gauss_g16_to_i8(q, (uint8_t)sc);
                        const double d = (double)wg[i] - (double)wi8 * (double)sup;
                        ge += d * d;
                        qg[i] = q;
                    }
                    if (ge < bge) {
                        bge = ge;
                        bsc = (uint8_t)sc;
                        memcpy(bqg, qg, gsize);
                    }
                }
                tmp_sub[g] = bsc;
                memcpy(tmp_q + (size_t)g * gsize, bqg, gsize);
                re += bge;
            }
            if (!found || re < best_re) {
                found = true;
                best_re = re;
                best_sup_f16 = sf16;
                memcpy(best_q, tmp_q, (size_t)cols);
                memcpy(best_sub, tmp_sub, (size_t)(cols / gsize));
            }
        }
        if (!found) {
            free(best_q); free(tmp_q); free(best_sub); free(tmp_sub); free(Wr);
            return SIOQ_ERR_INVALID_ARG;
        }

        /* Closed-form LS refit of row super-scale holding codes fixed */
        double num = 0.0, den = 0.0;
        for (uint32_t c = 0u; c < cols; ++c) {
            const uint32_t g = c / gsize;
            const int8_t wi8 = is_g8
                ? sioq_hsq4_unif_g8_to_i8(best_q[c], best_sub[g])
                : sioq_hsq4_gauss_g16_to_i8(best_q[c], best_sub[g]);
            num += (double)wr[c] * (double)wi8;
            den += (double)wi8 * (double)wi8;
        }
        if (den > 0.0 && num > 0.0) {
            uint16_t ls_f16 = 0u;
            if (sioq_encode_scale_f16((float)(num / den), &ls_f16) == SIOQ_OK && ls_f16 != 0u) {
                best_sup_f16 = ls_f16;
            }
        }
        super_f16[r] = best_sup_f16;

        /* Pack 4-bit nibbles (low = even col, high = odd col) */
        uint8_t *cdst = out_codes + (size_t)r * code_row_bytes;
        for (uint32_t c = 0u; c < cols; c += 2u) {
            cdst[c >> 1u] = (uint8_t)((best_q[c] & 0x0Fu) | ((best_q[c + 1u] & 0x0Fu) << 4u));
        }

        /* Pack sub-scales:
         *   G8-U2  : 4 x 2-bit codes per byte (32 weights per byte)
         *   G16-U4 : 2 x 4-bit codes per byte (32 weights per byte) */
        uint8_t *sdst = sub_bytes + (size_t)r * sub_row_bytes;
        if (is_g8) {
            const uint32_t ng = cols >> 3u;
            for (uint32_t b = 0u; b < ng; b += 4u) {
                sdst[b >> 2u] = (uint8_t)(
                    ((best_sub[b + 0u] & 3u) << 0u) |
                    ((best_sub[b + 1u] & 3u) << 2u) |
                    ((best_sub[b + 2u] & 3u) << 4u) |
                    ((best_sub[b + 3u] & 3u) << 6u));
            }
        } else {
            const uint32_t ng = cols >> 4u;
            for (uint32_t b = 0u; b < ng; b += 2u) {
                sdst[b >> 1u] = (uint8_t)(
                    (best_sub[b + 0u] & 0x0Fu) |
                    ((best_sub[b + 1u] & 0x0Fu) << 4u));
            }
        }
    }

    free(best_q); free(tmp_q); free(best_sub); free(tmp_sub); free(Wr);
    return SIOQ_OK;
}

sioq_status_t sioq_hsq4_unpack_i8(const uint8_t *codes, const uint8_t *scales,
                                  uint32_t rows, uint32_t cols,
                                  sioq_scale_mode_t scale_mode,
                                  int8_t *out_w_i8) {
    if (!codes || !scales || !out_w_i8 || rows == 0u || cols == 0u || (cols & 127u) != 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    const bool is_g8 = (scale_mode == SIOQ_SCALE_HSQ4_ROW_U2_G8);
    const bool is_g16 = (scale_mode == SIOQ_SCALE_HSQ4_ROW_U4_G16);
    if (!is_g8 && !is_g16) {
        return SIOQ_ERR_INVALID_ARG;
    }

    const uint8_t *sub_bytes = scales + (size_t)rows * sizeof(uint16_t);
    const size_t sub_row_bytes = (size_t)(cols >> 5u);
    const size_t code_row_bytes = (size_t)(cols >> 1u);

    for (uint32_t r = 0u; r < rows; ++r) {
        const uint8_t *crow = codes + (size_t)r * code_row_bytes;
        const uint8_t *srow = sub_bytes + (size_t)r * sub_row_bytes;
        int8_t *orow = out_w_i8 + (size_t)r * cols;
        if (is_g8) {
            for (uint32_t b32 = 0u; b32 < (cols >> 5u); ++b32) {
                const uint8_t sp = srow[b32];
                for (uint32_t g4 = 0u; g4 < 4u; ++g4) {
                    const uint8_t cg = (uint8_t)((sp >> (g4 * 2u)) & 3u);
                    const uint32_t c0 = (b32 << 5u) + (g4 << 3u);
                    for (uint32_t i = 0u; i < 4u; ++i) {
                        const uint8_t pk = crow[(c0 >> 1u) + i];
                        orow[c0 + 2u * i + 0u] = sioq_hsq4_unif_g8_to_i8((uint8_t)(pk & 0x0Fu), cg);
                        orow[c0 + 2u * i + 1u] = sioq_hsq4_unif_g8_to_i8((uint8_t)(pk >> 4u), cg);
                    }
                }
            }
        } else {
            for (uint32_t b32 = 0u; b32 < (cols >> 5u); ++b32) {
                const uint8_t sp = srow[b32];
                for (uint32_t g2 = 0u; g2 < 2u; ++g2) {
                    const uint8_t mg = (uint8_t)((sp >> (g2 * 4u)) & 0x0Fu);
                    const uint32_t c0 = (b32 << 5u) + (g2 << 4u);
                    for (uint32_t i = 0u; i < 8u; ++i) {
                        const uint8_t pk = crow[(c0 >> 1u) + i];
                        orow[c0 + 2u * i + 0u] = sioq_hsq4_gauss_g16_to_i8((uint8_t)(pk & 0x0Fu), mg);
                        orow[c0 + 2u * i + 1u] = sioq_hsq4_gauss_g16_to_i8((uint8_t)(pk >> 4u), mg);
                    }
                }
            }
        }
    }
    return SIOQ_OK;
}

sioq_status_t sioq_hsq4_decode_packed(const uint8_t *codes, const uint8_t *scales,
                                      uint32_t rows, uint32_t cols,
                                      sioq_scale_mode_t scale_mode,
                                      sioq_rotation_t rot_mode, uint64_t rot_seed,
                                      float *out_W) {
    if (!codes || !scales || !out_W || rows == 0u || cols == 0u || (cols & 127u) != 0u) return SIOQ_ERR_INVALID_ARG;
    const uint16_t *super_f16 = (const uint16_t *)scales;
    sioq_status_t vst = sioq_validate_scales_f16_nonneg(super_f16, rows);
    if (vst != SIOQ_OK) return vst;
    int8_t *wi8 = (int8_t *)malloc((size_t)rows * cols);
    if (!wi8) return SIOQ_ERR_OOM;

    sioq_status_t st = sioq_hsq4_unpack_i8(codes, scales, rows, cols, scale_mode, wi8);
    if (st != SIOQ_OK) {
        free(wi8);
        return st;
    }

    for (uint32_t r = 0u; r < rows; ++r) {
        const float sup = sioq_f16_to_f32(super_f16[r]);
        const int8_t *wrow = wi8 + (size_t)r * cols;
        float *orow = out_W + (size_t)r * cols;
        for (uint32_t c = 0u; c < cols; ++c) {
            orow[c] = (float)wrow[c] * sup;
        }
    }
    free(wi8);
    return apply_row_rotation(out_W, rows, cols, rot_mode, rot_seed, false);
}

sioq_status_t sioq_hsq4_gemm_i8_ref_packed(const int8_t *act_i8, const float *act_scale,
                                           const uint8_t *codes, const uint8_t *scales,
                                           sioq_scale_mode_t scale_mode,
                                           uint32_t M, uint32_t N, uint32_t K,
                                           float *out_C) {
    if (!act_i8 || !act_scale || !codes || !scales || !out_C || M == 0u || N == 0u || K == 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (K > SIOQ_INT8_K_MAX) return SIOQ_ERR_OVERFLOW;
    const uint16_t *super_f16 = (const uint16_t *)scales;
    sioq_status_t vst = sioq_validate_scales_f16_nonneg(super_f16, N);
    if (vst != SIOQ_OK) return vst;

    int8_t *wi8 = (int8_t *)malloc((size_t)N * K);
    if (!wi8) return SIOQ_ERR_OOM;
    sioq_status_t st = sioq_hsq4_unpack_i8(codes, scales, N, K, scale_mode, wi8);
    if (st != SIOQ_OK) {
        free(wi8);
        return st;
    }

    for (uint32_t m = 0u; m < M; ++m) {
        const int8_t *ar = act_i8 + (size_t)m * K;
        const float as = act_scale[m];
        for (uint32_t n = 0u; n < N; ++n) {
            const int8_t *wr = wi8 + (size_t)n * K;
            int32_t acc = 0;
            for (uint32_t k = 0u; k < K; ++k) {
                acc += (int32_t)ar[k] * (int32_t)wr[k];
            }
            const float ws = sioq_f16_to_f32(super_f16[n]);
            out_C[(size_t)m * N + n] = ((float)acc * as) * ws;
        }
    }
    free(wi8);
    return SIOQ_OK;
}

/* =========================================================================
 * 2. PRQ (SIOQ_TIER_PRQ_I8 = 7, SIOQ_TIER_PRQ_FP4 = 8)
 *    Stateless 16-bit seed -> 8 weights (2.00 bpw)
 * ========================================================================= */

void sioq_prq_decode_8_i8(uint16_t seed, int8_t out8[8]) {
    const uint32_t base = (uint32_t)(seed & 0x7FFFu);
    const int sign = (seed & 0x8000u) ? -1 : 1;
    uint32_t h0 = base * 0x9E3779B1u + 0x85EBCA77u;
    h0 ^= h0 >> 16u;
    h0 *= 0x7FEB352Du;
    h0 ^= h0 >> 15u;
    uint32_t h1 = base * 0xC2B2AE3Du + 0x27D4EB2Fu;
    h1 ^= h1 >> 15u;
    h1 *= 0x165667B1u;
    h1 ^= h1 >> 16u;
    out8[0] = (int8_t)(sign * (int)SIOQ_CPT_LUT_I8[(h0 >>  0u) & 63u]);
    out8[1] = (int8_t)(sign * (int)SIOQ_CPT_LUT_I8[(h0 >>  6u) & 63u]);
    out8[2] = (int8_t)(sign * (int)SIOQ_CPT_LUT_I8[(h0 >> 12u) & 63u]);
    out8[3] = (int8_t)(sign * (int)SIOQ_CPT_LUT_I8[(h0 >> 18u) & 63u]);
    out8[4] = (int8_t)(sign * (int)SIOQ_CPT_LUT_I8[(h1 >>  0u) & 63u]);
    out8[5] = (int8_t)(sign * (int)SIOQ_CPT_LUT_I8[(h1 >>  6u) & 63u]);
    out8[6] = (int8_t)(sign * (int)SIOQ_CPT_LUT_I8[(h1 >> 12u) & 63u]);
    out8[7] = (int8_t)(sign * (int)SIOQ_CPT_LUT_I8[(h1 >> 18u) & 63u]);
}

void sioq_prq_decode_8_fp4_f32(uint16_t seed, float out8[8]) {
    int8_t v8[8];
    sioq_prq_decode_8_i8(seed, v8);
    for (int i = 0; i < 8; ++i) {
        const uint8_t c = f32_to_e2m1_code((float)v8[i] * (4.5f / 120.0f));
        out8[i] = e2m1_code_to_f32(c);
    }
}

static sioq_status_t prq_encode_common(const float *W, uint32_t rows, uint32_t cols,
                                       sioq_rotation_t rot_mode, uint64_t rot_seed,
                                       uint32_t search_seeds, bool fp4_mode,
                                       uint16_t *out_seeds, uint16_t *out_row_scales_f16) {
    if (!W || !out_seeds || !out_row_scales_f16 || rows == 0u || cols == 0u || (cols & 7u) != 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    const uint32_t n_seeds_req = (search_seeds == 0u || search_seeds > 65536u) ? 65536u : search_seeds;
    const uint32_t n_base = (n_seeds_req >= 2u) ? ((n_seeds_req + 1u) >> 1u) : 1u;

    float *Wr = (float *)malloc((size_t)rows * cols * sizeof(float));
    float *cb = (float *)malloc((size_t)n_base * 8u * sizeof(float));
    float *cb_n2 = (float *)malloc((size_t)n_base * sizeof(float));
    float *unit = (float *)malloc((size_t)cols * sizeof(float));
    if (!Wr || !cb || !cb_n2 || !unit) {
        free(Wr); free(cb); free(cb_n2); free(unit);
        return SIOQ_ERR_OOM;
    }
    memcpy(Wr, W, (size_t)rows * cols * sizeof(float));
    sioq_status_t st = apply_row_rotation(Wr, rows, cols, rot_mode, rot_seed, true);
    if (st != SIOQ_OK) {
        free(Wr); free(cb); free(cb_n2); free(unit);
        return st;
    }

    double ss_all = 0.0;
    for (uint32_t s = 0u; s < n_base; ++s) {
        float *cv = cb + (size_t)s * 8u;
        float n2 = 0.0f;
        if (fp4_mode) {
            sioq_prq_decode_8_fp4_f32((uint16_t)s, cv);
        } else {
            int8_t v8[8];
            sioq_prq_decode_8_i8((uint16_t)s, v8);
            for (int i = 0; i < 8; ++i) cv[i] = (float)v8[i];
        }
        for (int i = 0; i < 8; ++i) n2 += cv[i] * cv[i];
        cb_n2[s] = n2;
        ss_all += (double)n2;
    }
    const float cb_rms = (float)sqrt(ss_all / ((double)n_base * 8.0) + 1e-12);
    const uint32_t n_blocks = cols >> 3u;

    for (uint32_t r = 0u; r < rows; ++r) {
        const float *wr = Wr + (size_t)r * cols;
        double ss = 0.0;
        for (uint32_t c = 0u; c < cols; ++c) {
            if (!isfinite(wr[c])) {
                free(Wr); free(cb); free(cb_n2); free(unit);
                return SIOQ_ERR_INVALID_ARG;
            }
            ss += (double)wr[c] * (double)wr[c];
        }
        const double s_row_d = sqrt(ss / (double)cols) / (double)cb_rms;
        if (!isfinite(s_row_d)) {
            free(Wr); free(cb); free(cb_n2); free(unit);
            return SIOQ_ERR_OVERFLOW;
        }
        if (s_row_d <= 0.0) {
            out_row_scales_f16[r] = 0u;
            memset(out_seeds + (size_t)r * n_blocks, 0, (size_t)n_blocks * sizeof(uint16_t));
            continue;
        }
        const double s2 = s_row_d * s_row_d;
        uint16_t *sdst = out_seeds + (size_t)r * n_blocks;
        for (uint32_t b = 0u; b < n_blocks; ++b) {
            const float *w8 = wr + (size_t)b * 8u;
            double best_sc = 1e300;
            uint32_t best_s = 0u;
            for (uint32_t s = 0u; s < n_base; ++s) {
                const float *cv = cb + (size_t)s * 8u;
                const double dot = (double)w8[0]*(double)cv[0] + (double)w8[1]*(double)cv[1]
                                 + (double)w8[2]*(double)cv[2] + (double)w8[3]*(double)cv[3]
                                 + (double)w8[4]*(double)cv[4] + (double)w8[5]*(double)cv[5]
                                 + (double)w8[6]*(double)cv[6] + (double)w8[7]*(double)cv[7];
                const double adot = (dot >= 0.0) ? dot : -dot;
                const double sc = s2 * (double)cb_n2[s] - 2.0 * s_row_d * adot;
                if (sc < best_sc) {
                    best_sc = sc;
                    best_s = (dot >= 0.0) ? s : (s | 0x8000u);
                }
            }
            sdst[b] = (uint16_t)best_s;
            const float *bcv = cb + (size_t)(best_s & 0x7FFFu) * 8u;
            const float bsgn = (best_s & 0x8000u) ? -1.0f : 1.0f;
            for (int i = 0; i < 8; ++i) unit[(size_t)b * 8u + (size_t)i] = bsgn * bcv[i];
        }
        double num = 0.0, den = 0.0;
        for (uint32_t c = 0u; c < cols; ++c) {
            num += (double)wr[c] * (double)unit[c];
            den += (double)unit[c] * (double)unit[c];
        }
        const double raw_sc_d = (den > 0.0 && num > 0.0) ? (num / den) : s_row_d;
        uint16_t sc_f16 = 0u;
        sioq_status_t sst = sioq_encode_scale_f16((float)raw_sc_d, &sc_f16);
        if (sst != SIOQ_OK) {
            free(Wr); free(cb); free(cb_n2); free(unit);
            return sst;
        }
        out_row_scales_f16[r] = sc_f16;
    }

    free(Wr); free(cb); free(cb_n2); free(unit);
    return SIOQ_OK;
}

sioq_status_t sioq_prq_encode_i8(const float *W, uint32_t rows, uint32_t cols,
                                 sioq_rotation_t rot_mode, uint64_t rot_seed,
                                 uint32_t search_seeds,
                                 uint16_t *out_seeds, uint16_t *out_row_scales_f16) {
    if (cols > SIOQ_INT8_K_MAX) return SIOQ_ERR_OVERFLOW;
    return prq_encode_common(W, rows, cols, rot_mode, rot_seed, search_seeds, false,
                             out_seeds, out_row_scales_f16);
}

sioq_status_t sioq_prq_encode_fp4(const float *W, uint32_t rows, uint32_t cols,
                                  sioq_rotation_t rot_mode, uint64_t rot_seed,
                                  uint32_t search_seeds,
                                  uint16_t *out_seeds, uint16_t *out_row_scales_f16) {
    return prq_encode_common(W, rows, cols, rot_mode, rot_seed, search_seeds, true,
                             out_seeds, out_row_scales_f16);
}

sioq_status_t sioq_prq_unpack_i8(const uint16_t *seeds, uint32_t rows, uint32_t cols,
                                 int8_t *out_w_i8) {
    if (!seeds || !out_w_i8 || rows == 0u || cols == 0u || (cols & 7u) != 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    const uint32_t n_blocks = cols >> 3u;
    for (uint32_t r = 0u; r < rows; ++r) {
        const uint16_t *srow = seeds + (size_t)r * n_blocks;
        int8_t *orow = out_w_i8 + (size_t)r * cols;
        for (uint32_t b = 0u; b < n_blocks; ++b) {
            sioq_prq_decode_8_i8(srow[b], orow + (size_t)b * 8u);
        }
    }
    return SIOQ_OK;
}

sioq_status_t sioq_prq_decode_i8(const uint16_t *seeds, const uint16_t *row_scales_f16,
                                 uint32_t rows, uint32_t cols,
                                 sioq_rotation_t rot_mode, uint64_t rot_seed,
                                 float *out_W) {
    if (!seeds || !row_scales_f16 || !out_W || rows == 0u || cols == 0u || (cols & 7u) != 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    sioq_status_t vst = sioq_validate_scales_f16_nonneg(row_scales_f16, rows);
    if (vst != SIOQ_OK) return vst;
    const uint32_t n_blocks = cols >> 3u;
    for (uint32_t r = 0u; r < rows; ++r) {
        const float sc = sioq_f16_to_f32(row_scales_f16[r]);
        const uint16_t *srow = seeds + (size_t)r * n_blocks;
        float *orow = out_W + (size_t)r * cols;
        for (uint32_t b = 0u; b < n_blocks; ++b) {
            int8_t v8[8];
            sioq_prq_decode_8_i8(srow[b], v8);
            for (int i = 0; i < 8; ++i) orow[(size_t)b * 8u + (size_t)i] = (float)v8[i] * sc;
        }
    }
    return apply_row_rotation(out_W, rows, cols, rot_mode, rot_seed, false);
}

sioq_status_t sioq_prq_decode_fp4(const uint16_t *seeds, const uint16_t *row_scales_f16,
                                  uint32_t rows, uint32_t cols,
                                  sioq_rotation_t rot_mode, uint64_t rot_seed,
                                  float *out_W) {
    if (!seeds || !row_scales_f16 || !out_W || rows == 0u || cols == 0u || (cols & 7u) != 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    sioq_status_t vst = sioq_validate_scales_f16_nonneg(row_scales_f16, rows);
    if (vst != SIOQ_OK) return vst;
    const uint32_t n_blocks = cols >> 3u;
    for (uint32_t r = 0u; r < rows; ++r) {
        const float sc = sioq_f16_to_f32(row_scales_f16[r]);
        const uint16_t *srow = seeds + (size_t)r * n_blocks;
        float *orow = out_W + (size_t)r * cols;
        for (uint32_t b = 0u; b < n_blocks; ++b) {
            float v8[8];
            sioq_prq_decode_8_fp4_f32(srow[b], v8);
            for (int i = 0; i < 8; ++i) orow[(size_t)b * 8u + (size_t)i] = v8[i] * sc;
        }
    }
    return apply_row_rotation(out_W, rows, cols, rot_mode, rot_seed, false);
}

sioq_status_t sioq_prq_gemm_i8_ref(const int8_t *act_i8, const float *act_scale,
                                   const uint16_t *seeds, const uint16_t *row_scales_f16,
                                   uint32_t M, uint32_t N, uint32_t K,
                                   float *out_C) {
    if (!act_i8 || !act_scale || !seeds || !row_scales_f16 || !out_C || M == 0u || N == 0u || K == 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if ((K & 7u) != 0u) return SIOQ_ERR_INVALID_ARG;
    if (K > SIOQ_INT8_K_MAX) return SIOQ_ERR_OVERFLOW;
    sioq_status_t vst = sioq_validate_scales_f16_nonneg(row_scales_f16, N);
    if (vst != SIOQ_OK) return vst;

    int8_t *wi8 = (int8_t *)malloc((size_t)N * K);
    if (!wi8) return SIOQ_ERR_OOM;
    sioq_status_t st = sioq_prq_unpack_i8(seeds, N, K, wi8);
    if (st != SIOQ_OK) {
        free(wi8);
        return st;
    }
    for (uint32_t m = 0u; m < M; ++m) {
        const int8_t *ar = act_i8 + (size_t)m * K;
        const float as = act_scale[m];
        for (uint32_t n = 0u; n < N; ++n) {
            const int8_t *wr = wi8 + (size_t)n * K;
            int32_t acc = 0;
            for (uint32_t k = 0u; k < K; ++k) acc += (int32_t)ar[k] * (int32_t)wr[k];
            out_C[(size_t)m * N + n] = ((float)acc * as) * sioq_f16_to_f32(row_scales_f16[n]);
        }
    }
    free(wi8);
    return SIOQ_OK;
}

/* =========================================================================
 * 3. Any-Rate RM(1,3) [8,4] +0.50 bpw Residual Refinement Plane
 *    Each 8-weight block encodes 4 bits: bits[2:0] = k (H_8 row), bit[3] = sign (1 => -1)
 *    Two 4-bit codes packed per byte -> cols / 16 bytes per row.
 * ========================================================================= */

static inline int rm13_parity3(uint32_t x) {
    x ^= x >> 2u;
    x ^= x >> 1u;
    return (int)(x & 1u);
}

sioq_status_t sioq_rm13_encode_plane(const float *W_ref, const float *W_base,
                                     uint32_t rows, uint32_t cols,
                                     uint8_t *out_nibbles, uint16_t *out_row_delta_f16) {
    if (!W_ref || !W_base || !out_nibbles || !out_row_delta_f16 ||
        rows == 0u || cols == 0u || (cols & 15u) != 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    const uint32_t n_blk = cols >> 3u;
    const size_t nib_row_bytes = (size_t)(cols >> 4u);

    for (uint32_t r = 0u; r < rows; ++r) {
        const float *wr = W_ref + (size_t)r * cols;
        const float *wb = W_base + (size_t)r * cols;
        uint8_t *ndst = out_nibbles + (size_t)r * nib_row_bytes;
        memset(ndst, 0, nib_row_bytes);

        double sum_proj = 0.0;
        for (uint32_t b = 0u; b < n_blk; ++b) {
            float y[8];
            for (uint32_t i = 0u; i < 8u; ++i) {
                y[i] = wr[(size_t)b * 8u + i] - wb[(size_t)b * 8u + i];
            }
            /* 8-point unnormalized FWHT (3 butterfly stages) */
            for (uint32_t h = 1u; h < 8u; h <<= 1u) {
                for (uint32_t i = 0u; i < 8u; i += (h << 1u)) {
                    for (uint32_t j = 0u; j < h; ++j) {
                        const float u = y[i + j];
                        const float v = y[i + j + h];
                        y[i + j]     = u + v;
                        y[i + j + h] = u - v;
                    }
                }
            }
            uint32_t best_k = 0u;
            float best_a = fabsf(y[0]);
            for (uint32_t k = 1u; k < 8u; ++k) {
                const float a = fabsf(y[k]);
                if (a > best_a) { best_a = a; best_k = k; }
            }
            const uint8_t sbit = (y[best_k] < 0.0f) ? 8u : 0u;
            const uint8_t code4 = (uint8_t)(sbit | (best_k & 7u));
            if ((b & 1u) == 0u) ndst[b >> 1u] |= code4;
            else                ndst[b >> 1u] |= (uint8_t)(code4 << 4u);
            sum_proj += (double)best_a;
        }
        /* Optimal LS delta = sum(|y[best_k]|) / cols */
        out_row_delta_f16[r] = sioq_f32_to_f16((float)(sum_proj / (double)cols));
    }
    return SIOQ_OK;
}

sioq_status_t sioq_rm13_apply_plane_f32(const uint8_t *nibbles, const uint16_t *row_delta_f16,
                                        uint32_t rows, uint32_t cols,
                                        float *W_inout) {
    if (!nibbles || !row_delta_f16 || !W_inout || rows == 0u || cols == 0u || (cols & 15u) != 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    const uint32_t n_blk = cols >> 3u;
    const size_t nib_row_bytes = (size_t)(cols >> 4u);

    for (uint32_t r = 0u; r < rows; ++r) {
        const float delta = sioq_f16_to_f32(row_delta_f16[r]);
        const uint8_t *nsrc = nibbles + (size_t)r * nib_row_bytes;
        float *wrow = W_inout + (size_t)r * cols;
        for (uint32_t b = 0u; b < n_blk; ++b) {
            const uint8_t pk = nsrc[b >> 1u];
            const uint8_t code4 = (b & 1u) ? (uint8_t)(pk >> 4u) : (uint8_t)(pk & 0x0Fu);
            const uint32_t k = code4 & 7u;
            const float sgn = (code4 & 8u) ? -delta : delta;
            for (uint32_t j = 0u; j < 8u; ++j) {
                const float hval = rm13_parity3(j & k) ? -1.0f : 1.0f;
                wrow[(size_t)b * 8u + j] += sgn * hval;
            }
        }
    }
    return SIOQ_OK;
}

sioq_status_t sioq_rm13_apply_plane_i8(const uint8_t *nibbles, const int8_t *row_delta_i8,
                                       uint32_t rows, uint32_t cols,
                                       int8_t *W_i8_inout) {
    if (!nibbles || !row_delta_i8 || !W_i8_inout || rows == 0u || cols == 0u || (cols & 15u) != 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    const uint32_t n_blk = cols >> 3u;
    const size_t nib_row_bytes = (size_t)(cols >> 4u);

    for (uint32_t r = 0u; r < rows; ++r) {
        const int delta = (int)row_delta_i8[r];
        const uint8_t *nsrc = nibbles + (size_t)r * nib_row_bytes;
        int8_t *wrow = W_i8_inout + (size_t)r * cols;
        for (uint32_t b = 0u; b < n_blk; ++b) {
            const uint8_t pk = nsrc[b >> 1u];
            const uint8_t code4 = (b & 1u) ? (uint8_t)(pk >> 4u) : (uint8_t)(pk & 0x0Fu);
            const uint32_t k = code4 & 7u;
            const int sgn = (code4 & 8u) ? -delta : delta;
            for (uint32_t j = 0u; j < 8u; ++j) {
                const int adj = rm13_parity3(j & k) ? -sgn : sgn;
                int v = (int)wrow[(size_t)b * 8u + j] + adj;
                if (v < -127) v = -127;
                if (v >  127) v =  127;
                wrow[(size_t)b * 8u + j] = (int8_t)v;
            }
        }
    }
    return SIOQ_OK;
}

/* =========================================================================
 * 4. Lossless L0 BF16 Top-3 Exponent Packing (SIOQ_TIER_L0_BF16_TOP3 = 10)
 *    Wire layout:
 *      data   : raw_sm[n_elems] (sign bit7 | mantissa bits6..0 per BF16)
 *      scales : [top3[3], pad=0] (4B)
 *               + [n_tiles_u32] (4B, tiles of 128 elements, ceiling)
 *               + [tile_esc_off[n_tiles + 1] uint32_t]
 *               + [code2b[n_tiles * 32] uint8_t]
 *               + [esc_bytes[tile_esc_off[n_tiles]] uint8_t]
 *    Bit-exact 0-diff reconstruction for arbitrary n_elems > 0!
 * ========================================================================= */

size_t sioq_l0_bf16_top3_max_exp_bytes(size_t n_elems) {
    if (n_elems == 0u) return 0u;
    const size_t n_tiles = (n_elems + 127u) / 128u;
    return 8u + (n_tiles + 1u) * sizeof(uint32_t) + n_tiles * 32u + n_elems;
}

sioq_status_t sioq_l0_bf16_top3_encode(const uint16_t *bf16_in, size_t n_elems,
                                       uint8_t *out_raw_sm,
                                       uint8_t *out_exp_stream, size_t exp_cap,
                                       size_t *out_exp_bytes) {
    if (!bf16_in || !out_raw_sm || !out_exp_stream || !out_exp_bytes || n_elems == 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    const size_t n_tiles = (n_elems + 127u) / 128u;
    const size_t hdr_and_codes = 8u + (n_tiles + 1u) * sizeof(uint32_t) + n_tiles * 32u;
    if (exp_cap < hdr_and_codes) {
        return SIOQ_ERR_INVALID_ARG;
    }

    uint32_t hist[256];
    memset(hist, 0, sizeof(hist));
    for (size_t i = 0u; i < n_elems; ++i) {
        hist[(bf16_in[i] >> 7u) & 0xFFu]++;
    }
    uint8_t top3[3] = {0u, 0u, 0u};
    for (int k = 0; k < 3; ++k) {
        uint32_t best_e = 0u;
        for (uint32_t e = 1u; e < 256u; ++e) {
            if (hist[e] > hist[best_e]) best_e = e;
        }
        top3[k] = (uint8_t)best_e;
        hist[best_e] = 0u;
    }

    out_exp_stream[0] = top3[0];
    out_exp_stream[1] = top3[1];
    out_exp_stream[2] = top3[2];
    out_exp_stream[3] = 0u;
    const uint32_t nt_u32 = (uint32_t)n_tiles;
    memcpy(out_exp_stream + 4u, &nt_u32, sizeof(uint32_t));

    uint8_t *off_ptr  = out_exp_stream + 8u;
    uint8_t *code_ptr = off_ptr + (n_tiles + 1u) * sizeof(uint32_t);
    uint8_t *esc_ptr  = code_ptr + n_tiles * 32u;
    const size_t esc_cap = exp_cap - hdr_and_codes;

    size_t esc_pos = 0u;
    for (size_t t = 0u; t < n_tiles; ++t) {
        const uint32_t ep32 = (uint32_t)esc_pos;
        memcpy(off_ptr + t * sizeof(uint32_t), &ep32, sizeof(uint32_t));
        uint8_t *c2 = code_ptr + t * 32u;
        memset(c2, 0, 32u);

        const size_t base = t * 128u;
        const size_t lim = (base + 128u <= n_elems) ? 128u : (n_elems - base);
        for (size_t i = 0u; i < lim; ++i) {
            const uint16_t w = bf16_in[base + i];
            const uint8_t exp = (uint8_t)((w >> 7u) & 0xFFu);
            out_raw_sm[base + i] = (uint8_t)(((w >> 8u) & 0x80u) | (w & 0x7Fu));
            uint8_t c;
            if      (exp == top3[0]) c = 0u;
            else if (exp == top3[1]) c = 1u;
            else if (exp == top3[2]) c = 2u;
            else {
                c = 3u;
                if (esc_pos >= esc_cap) return SIOQ_ERR_OVERFLOW;
                esc_ptr[esc_pos++] = exp;
            }
            c2[i >> 2u] |= (uint8_t)(c << ((i & 3u) * 2u));
        }
    }
    const uint32_t ep_end = (uint32_t)esc_pos;
    memcpy(off_ptr + n_tiles * sizeof(uint32_t), &ep_end, sizeof(uint32_t));
    *out_exp_bytes = hdr_and_codes + esc_pos;
    return SIOQ_OK;
}

sioq_status_t sioq_l0_bf16_top3_decode(const uint8_t *raw_sm,
                                       const uint8_t *exp_stream, size_t exp_bytes,
                                       size_t n_elems,
                                       uint16_t *out_bf16) {
    if (!raw_sm || !exp_stream || !out_bf16 || n_elems == 0u || exp_bytes < 8u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    const uint8_t top3[3] = { exp_stream[0], exp_stream[1], exp_stream[2] };
    uint32_t n_tiles_u32 = 0u;
    memcpy(&n_tiles_u32, exp_stream + 4u, sizeof(uint32_t));
    const size_t n_tiles = (n_elems + 127u) / 128u;
    if ((size_t)n_tiles_u32 != n_tiles) return SIOQ_ERR_INVALID_ARG;

    const size_t hdr_and_codes = 8u + (n_tiles + 1u) * sizeof(uint32_t) + n_tiles * 32u;
    if (exp_bytes < hdr_and_codes) return SIOQ_ERR_INVALID_ARG;

    const uint8_t *off_ptr  = exp_stream + 8u;
    const uint8_t *code_ptr = off_ptr + (n_tiles + 1u) * sizeof(uint32_t);
    const uint8_t *esc_ptr  = code_ptr + n_tiles * 32u;
    const size_t esc_avail  = exp_bytes - hdr_and_codes;

    uint32_t total_esc = 0u;
    memcpy(&total_esc, off_ptr + n_tiles * sizeof(uint32_t), sizeof(uint32_t));
    if ((size_t)total_esc > esc_avail) return SIOQ_ERR_INVALID_ARG;

    for (size_t t = 0u; t < n_tiles; ++t) {
        uint32_t e0 = 0u, e1 = 0u;
        memcpy(&e0, off_ptr + t * sizeof(uint32_t), sizeof(uint32_t));
        memcpy(&e1, off_ptr + (t + 1u) * sizeof(uint32_t), sizeof(uint32_t));
        if (e0 > e1 || (size_t)e1 > esc_avail) return SIOQ_ERR_INVALID_ARG;

        const uint8_t *c2 = code_ptr + t * 32u;
        const uint8_t *eb = esc_ptr + e0;
        const size_t ep_lim = (size_t)(e1 - e0);
        size_t ep = 0u;

        const size_t base = t * 128u;
        const size_t lim = (base + 128u <= n_elems) ? 128u : (n_elems - base);
        for (size_t i = 0u; i < lim; ++i) {
            const uint8_t c = (uint8_t)((c2[i >> 2u] >> ((i & 3u) * 2u)) & 3u);
            uint8_t exp;
            if (c < 3u) {
                exp = top3[c];
            } else {
                if (ep >= ep_lim) return SIOQ_ERR_INVALID_ARG;
                exp = eb[ep++];
            }
            const uint8_t sm = raw_sm[base + i];
            out_bf16[base + i] = (uint16_t)((((uint16_t)(sm & 0x80u)) << 8u) |
                                            ((uint16_t)exp << 7u) |
                                            (uint16_t)(sm & 0x7Fu));
        }
    }
    return SIOQ_OK;
}

/* =========================================================================
 * 5. DAMP Decay-Aware Recurrent-State Quantization (Q8 / Q6 / Q4)
 * ========================================================================= */

sioq_status_t sioq_damp_quantize_head(const float *state_in, uint32_t n_elems,
                                      float alpha,
                                      uint8_t *out_bits, float *out_scale,
                                      int8_t *out_q) {
    if (!state_in || !out_bits || !out_scale || !out_q || n_elems == 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    const uint8_t bits = sioq_damp_select_bits(alpha);
    const int qmax = (bits == 8u) ? 127 : ((bits == 6u) ? 31 : 7);
    float amax = 0.0f;
    for (uint32_t i = 0u; i < n_elems; ++i) {
        if (!isfinite(state_in[i])) return SIOQ_ERR_INVALID_ARG;
        const float a = fabsf(state_in[i]);
        if (a > amax) amax = a;
    }
    const float sc = amax / (float)qmax;
    if (sc < 1e-20f) {
        *out_bits = bits;
        *out_scale = 0.0f;
        memset(out_q, 0, n_elems);
        return SIOQ_OK;
    }
    for (uint32_t i = 0u; i < n_elems; ++i) {
        out_q[i] = (int8_t)sioq_rne_clamp_i32(state_in[i] / sc, -qmax, qmax);
    }
    *out_bits = bits;
    *out_scale = sc;
    return SIOQ_OK;
}

sioq_status_t sioq_damp_dequantize_head(const int8_t *q_in, uint32_t n_elems,
                                        float scale, float *out_state) {
    if (!q_in || !out_state || n_elems == 0u || !isfinite(scale) || scale < 0.0f) {
        return SIOQ_ERR_INVALID_ARG;
    }
    for (uint32_t i = 0u; i < n_elems; ++i) {
        out_state[i] = (float)q_in[i] * scale;
    }
    return SIOQ_OK;
}

/* =========================================================================
 * 6. Unified Speed / Quality / Both Packing Policy Selector (v0.9.4)
 *    Hardware-exact FP & INT mapping across all silicon ABIs:
 *      - sm12x / sm100 (Blackwell): native NVFP4 + FP6_E2M3 + MXFP8 + CPT_FP8 + PRQ_FP4
 *      - cdna4 (MI350X/355X):       native OCP MXFP4 (not NVFP4!) + FP6_E2M3 + MXFP8 + CPT_FP8
 *      - sm90 / sm89 / cdna3 / rdna4: native FP8 TC (no FP4 TC) -> MXFP8 + CPT_FP8 + HSQ4
 *      - sm70 (Volta V100):         HMMA.884 FP16-only (no INT8/FP4/FP6 TC) -> Q4_g64 / Q6_g64 / Q8_g64
 *      - msimd (Apple M1-M4):       FP16 SIMD (no INT8 NAX) -> Q4_g64 / Q6_g64 / Q8_g64
 *      - nax / gfx115x / sm8x / xe2 / canonical: native INT8 matrix units -> HI8 / HI6 / HSQ4 / CPT_I8 / PRQ_I8
 *    target_bpw_q4: 64=L0/16b, 32=8b, 24=6b, 16=4b, 12=3b, 10=2.5b, 8=2b, 6=1.5b
 * ========================================================================= */

const char *sioq_select_packing_name(sioq_opt_goal_t goal,
                                     uint32_t target_bpw_q4,
                                     sioq_layout_abi_t abi) {
    const bool has_nv_fp4 = (abi == SIOQ_ABI_NV_SM12X || abi == SIOQ_ABI_NV_SM100);
    const bool has_mxfp4  = (abi == SIOQ_ABI_AMD_CDNA4);
    const bool has_fp4_tc = (has_nv_fp4 || has_mxfp4);
    const bool has_fp8_tc = (has_fp4_tc ||
                             abi == SIOQ_ABI_NV_SM90 ||
                             abi == SIOQ_ABI_NV_SM89 ||
                             abi == SIOQ_ABI_AMD_CDNA3 ||
                             abi == SIOQ_ABI_AMD_RDNA4);
    const bool is_volta   = (abi == SIOQ_ABI_NV_SM70);
    const bool is_msimd   = (abi == SIOQ_ABI_APPLE_MSIMD);

    if (target_bpw_q4 >= 48u) {
        /* Lossless L0 */
        return (goal == SIOQ_OPT_SPEED) ? "BF16" : "L0_BF16_TOP3";
    }
    if (target_bpw_q4 >= 30u) {
        /* 8-bit */
        if (has_fp8_tc)           return "MXFP8";
        if (is_volta || is_msimd) return "Q8_g64";
        return "HI8";
    }
    if (target_bpw_q4 >= 22u) {
        /* 6-bit */
        if (has_fp4_tc)           return "E2M3";
        if (is_volta || is_msimd) return "Q6_g64";
        return (goal == SIOQ_OPT_QUALITY) ? "Q6_g64" : "HI6";
    }
    if (target_bpw_q4 >= 15u) {
        /* 4-bit */
        if (has_nv_fp4)           return "NVFP4";
        if (has_mxfp4)            return "MXFP4";
        if (is_volta || is_msimd) return "Q4_g64";
        if (goal == SIOQ_OPT_QUALITY) return "HSQ4_GAUSS_G16";
        return "HSQ4_UNIF_G8"; /* Both Speed AND Pareto Both winner! */
    }
    if (target_bpw_q4 >= 11u) {
        /* 3.0-bit */
        if (goal == SIOQ_OPT_SPEED) return "POP25_300";
        return has_fp8_tc ? "CPT_FP8_300" : "CPT_I8_300";
    }
    if (target_bpw_q4 >= 9u) {
        /* 2.5-bit */
        if (goal == SIOQ_OPT_SPEED) return "POP25_250";
        return has_fp8_tc ? "CPT_FP8_250" : "CPT_I8_250";
    }
    /* 1.5 - 2.0-bit */
    if (goal == SIOQ_OPT_SPEED) {
        return has_fp4_tc ? "PRQ_FP4" : "PRQ_I8";
    }
    if (target_bpw_q4 <= 6u) {
        return has_fp8_tc ? "CPT_FP8_150" : "CPT_I8_150";
    }
    return has_fp8_tc ? "CPT_FP8_200" : "CPT_I8_200";
}

/* =========================================================================
 * 7. OCP MX v1.0 FP6 E3M2 (SIOQ_TIER_FP6_E3M2 = 11, 6.25 bpw, +/-28 range)
 *    Bit layout: [sign:1][exp:3 (bias=3)][mant:2], packed 4x6b -> 3B + per-32 UE8M0
 * ========================================================================= */

static inline float fp6_e3m2_code_to_f32(uint8_t c) {
    const float sgn = (c & 32u) ? -1.0f : 1.0f;
    const uint32_t e = (c >> 2u) & 7u;
    const uint32_t m = c & 3u;
    if (e == 0u) {
        return sgn * ((float)m * 0.0625f); /* 2^-2 * (m/4) = m * 2^-4 */
    }
    const float mant = 1.0f + (float)m * 0.25f;
    return sgn * ldexpf(mant, (int)e - 3);
}

static inline uint8_t f32_to_fp6_e3m2_code(float x) {
    /* Exhaustive nearest over 32 non-negative E3M2 levels (branchless-friendly & exact) */
    static const float k_pos[32] = {
        0.0f, 0.0625f, 0.125f, 0.1875f,
        0.25f, 0.3125f, 0.375f, 0.4375f,
        0.5f, 0.625f, 0.75f, 0.875f,
        1.0f, 1.25f, 1.5f, 1.75f,
        2.0f, 2.5f, 3.0f, 3.5f,
        4.0f, 5.0f, 6.0f, 7.0f,
        8.0f, 10.0f, 12.0f, 14.0f,
        16.0f, 20.0f, 24.0f, 28.0f
    };
    const uint8_t sgn = (x < 0.0f) ? 32u : 0u;
    const float ax = fabsf(x);
    if (ax >= 28.0f) return (uint8_t)(sgn | 31u);
    if (ax <= 0.03125f) return 0u;
    /* Binary search on 32 sorted levels */
    uint32_t lo = 0u, hi = 31u;
    while (lo < hi) {
        const uint32_t mid = (lo + hi) >> 1u;
        if (k_pos[mid] < ax) lo = mid + 1u;
        else                 hi = mid;
    }
    uint32_t best = lo;
    if (lo > 0u) {
        const float d_lo = fabsf(ax - k_pos[lo]);
        const float d_pr = fabsf(ax - k_pos[lo - 1u]);
        if (d_pr < d_lo || (d_pr == d_lo && ((lo - 1u) & 1u) == 0u)) {
            best = lo - 1u;
        }
    }
    return (best == 0u) ? 0u : (uint8_t)(sgn | best);
}

static inline float ue8m0_to_f32_v94(uint8_t u) {
    if (u == 0u) return ldexpf(1.0f, -127);
    if (u == 255u) return 0.0f;
    uint32_t bits = (uint32_t)u << 23u;
    float f = 0.0f;
    memcpy(&f, &bits, 4u);
    return f;
}

sioq_status_t sioq_fp6_e3m2_encode(const float *W, uint32_t rows, uint32_t cols,
                                   uint8_t *out_codes, uint8_t *out_ue8m0) {
    if (!W || !out_codes || !out_ue8m0 || rows == 0u || cols == 0u || (cols & 31u) != 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    const uint32_t n_blk_row = cols >> 5u;
    const size_t row_code_bytes = (size_t)(cols >> 2u) * 3u;

    for (uint32_t r = 0u; r < rows; ++r) {
        const float *w_row = W + (size_t)r * cols;
        uint8_t *c_row = out_codes + (size_t)r * row_code_bytes;
        uint8_t *s_row = out_ue8m0 + (size_t)r * n_blk_row;

        for (uint32_t b = 0u; b < n_blk_row; ++b) {
            const float *blk = w_row + (size_t)b * 32u;
            float amax = 0.0f;
            for (uint32_t i = 0u; i < 32u; ++i) {
                const float a = fabsf(blk[i]);
                if (a > amax) amax = a;
            }
            uint8_t best_u = 127u;
            uint8_t best_q[32];
            if (amax <= 1e-30f) {
                best_u = 0u;
                memset(best_q, 0, sizeof(best_q));
            } else {
                /* L2-optimal UE8M0 selection over {e_ceil, e_ceil - 1} for E3M2 max = 28.0 */
                const int e_ceil_i = (int)ceilf(log2f(amax / 28.0f)) + 127;
                const int cand[2] = { e_ceil_i, e_ceil_i - 1 };
                double best_err = 1e300;
                for (int ci = 0; ci < 2; ++ci) {
                    int u_i = cand[ci];
                    if (u_i < 1) u_i = 1;
                    if (u_i > 254) u_i = 254;
                    const float sc = ue8m0_to_f32_v94((uint8_t)u_i);
                    const float inv_sc = 1.0f / sc;
                    double err = 0.0;
                    uint8_t tmp_q[32];
                    for (uint32_t i = 0u; i < 32u; ++i) {
                        const uint8_t q = f32_to_fp6_e3m2_code(blk[i] * inv_sc);
                        tmp_q[i] = q;
                        const double d = (double)blk[i] - (double)(fp6_e3m2_code_to_f32(q) * sc);
                        err += d * d;
                    }
                    if (err < best_err) {
                        best_err = err;
                        best_u = (uint8_t)u_i;
                        memcpy(best_q, tmp_q, sizeof(best_q));
                    }
                }
            }
            s_row[b] = best_u;
            uint8_t *dst = c_row + (size_t)b * 24u; /* 32 * 6 / 8 = 24 B */
            for (uint32_t g = 0u; g < 8u; ++g) {
                const uint8_t c0 = best_q[g * 4u + 0u] & 63u;
                const uint8_t c1 = best_q[g * 4u + 1u] & 63u;
                const uint8_t c2 = best_q[g * 4u + 2u] & 63u;
                const uint8_t c3 = best_q[g * 4u + 3u] & 63u;
                dst[g * 3u + 0u] = (uint8_t)(c0 | (c1 << 6u));
                dst[g * 3u + 1u] = (uint8_t)((c1 >> 2u) | (c2 << 4u));
                dst[g * 3u + 2u] = (uint8_t)((c2 >> 4u) | (c3 << 2u));
            }
        }
    }
    return SIOQ_OK;
}

sioq_status_t sioq_fp6_e3m2_decode(const uint8_t *codes, const uint8_t *ue8m0,
                                   uint32_t rows, uint32_t cols, float *out_W) {
    if (!codes || !ue8m0 || !out_W || rows == 0u || cols == 0u || (cols & 31u) != 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    const uint32_t n_blk_row = cols >> 5u;
    const size_t row_code_bytes = (size_t)(cols >> 2u) * 3u;

    for (uint32_t r = 0u; r < rows; ++r) {
        const uint8_t *c_row = codes + (size_t)r * row_code_bytes;
        const uint8_t *s_row = ue8m0 + (size_t)r * n_blk_row;
        float *w_row = out_W + (size_t)r * cols;
        for (uint32_t b = 0u; b < n_blk_row; ++b) {
            const float sc = ue8m0_to_f32_v94(s_row[b]);
            const uint8_t *src = c_row + (size_t)b * 24u;
            float *dst = w_row + (size_t)b * 32u;
            for (uint32_t g = 0u; g < 8u; ++g) {
                const uint8_t b0 = src[g * 3u + 0u];
                const uint8_t b1 = src[g * 3u + 1u];
                const uint8_t b2 = src[g * 3u + 2u];
                const uint8_t c0 = b0 & 63u;
                const uint8_t c1 = (uint8_t)(((b0 >> 6u) | (b1 << 2u)) & 63u);
                const uint8_t c2 = (uint8_t)(((b1 >> 4u) | (b2 << 4u)) & 63u);
                const uint8_t c3 = (uint8_t)((b2 >> 2u) & 63u);
                dst[g * 4u + 0u] = fp6_e3m2_code_to_f32(c0) * sc;
                dst[g * 4u + 1u] = fp6_e3m2_code_to_f32(c1) * sc;
                dst[g * 4u + 2u] = fp6_e3m2_code_to_f32(c2) * sc;
                dst[g * 4u + 3u] = fp6_e3m2_code_to_f32(c3) * sc;
            }
        }
    }
    return SIOQ_OK;
}

/* =========================================================================
 * 8. 8-Bit Affine Group-64 (SIOQ_TIER_AFFINE_Q8_G64 = 15, 8.50 bpw)
 *    w = s_f16 * q_u8 + b_f16, packed sb_f16x2 = f16(s) | (f16(b) << 16)
 * ========================================================================= */

sioq_status_t sioq_affine_q8_g64_encode(const float *W, uint32_t rows, uint32_t cols,
                                        uint8_t *out_codes, uint32_t *out_sb_f16x2) {
    if (!W || !out_codes || !out_sb_f16x2 || rows == 0u || cols == 0u || (cols & 63u) != 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    const uint32_t n_grp_row = cols >> 6u;
    for (uint32_t r = 0u; r < rows; ++r) {
        const float *w_row = W + (size_t)r * cols;
        uint8_t *c_row = out_codes + (size_t)r * cols;
        uint32_t *sb_row = out_sb_f16x2 + (size_t)r * n_grp_row;
        for (uint32_t g = 0u; g < n_grp_row; ++g) {
            const float *grp = w_row + (size_t)g * 64u;
            uint8_t *dst = c_row + (size_t)g * 64u;
            if (!isfinite(grp[0])) return SIOQ_ERR_INVALID_ARG;
            float wmin = grp[0], wmax = grp[0];
            for (uint32_t i = 1u; i < 64u; ++i) {
                if (!isfinite(grp[i])) return SIOQ_ERR_INVALID_ARG;
                if (grp[i] < wmin) wmin = grp[i];
                if (grp[i] > wmax) wmax = grp[i];
            }
            const double range_d = (double)wmax - (double)wmin;
            if (!isfinite(range_d)) return SIOQ_ERR_OVERFLOW;
            uint16_t b_h = 0u;
            sioq_status_t bst = sioq_encode_signed_f16(wmin, &b_h);
            if (bst != SIOQ_OK) return bst;
            const float b_q = sioq_f16_to_f32(b_h);
            uint16_t s_h = 0u;
            sioq_status_t sst = sioq_encode_scale_f16((range_d > 0.0) ? (float)(range_d / 255.0) : 0.0f, &s_h);
            if (sst != SIOQ_OK) return sst;
            const float s_q = sioq_f16_to_f32(s_h);
            sb_row[g] = (uint32_t)s_h | ((uint32_t)b_h << 16u);
            if (s_h == 0u || s_q == 0.0f) {
                memset(dst, 0, 64u);
            } else {
                for (uint32_t i = 0u; i < 64u; ++i) {
                    dst[i] = (uint8_t)sioq_rne_clamp_i32((grp[i] - b_q) / s_q, 0, 255);
                }
            }
        }
    }
    return SIOQ_OK;
}

sioq_status_t sioq_affine_q8_g64_decode(const uint8_t *codes, const uint32_t *sb_f16x2,
                                        uint32_t rows, uint32_t cols, float *out_W) {
    if (!codes || !sb_f16x2 || !out_W || rows == 0u || cols == 0u || (cols & 63u) != 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    const uint32_t n_grp_row = cols >> 6u;
    for (uint32_t r = 0u; r < rows; ++r) {
        const uint32_t *sb_row = sb_f16x2 + (size_t)r * n_grp_row;
        for (uint32_t g = 0u; g < n_grp_row; ++g) {
            const uint32_t sb = sb_row[g];
            const uint16_t s_h = (uint16_t)(sb & 0xFFFFu);
            const uint16_t b_h = (uint16_t)(sb >> 16u);
            if (!sioq_f16_is_finite_nonneg(s_h) || !sioq_f16_is_finite(b_h)) {
                return SIOQ_ERR_INVALID_ARG;
            }
        }
    }
    for (uint32_t r = 0u; r < rows; ++r) {
        const uint8_t *c_row = codes + (size_t)r * cols;
        const uint32_t *sb_row = sb_f16x2 + (size_t)r * n_grp_row;
        float *w_row = out_W + (size_t)r * cols;
        for (uint32_t g = 0u; g < n_grp_row; ++g) {
            const uint32_t sb = sb_row[g];
            const float s = sioq_f16_to_f32((uint16_t)(sb & 0xFFFFu));
            const float b = sioq_f16_to_f32((uint16_t)(sb >> 16u));
            const uint8_t *src = c_row + (size_t)g * 64u;
            float *dst = w_row + (size_t)g * 64u;
            for (uint32_t i = 0u; i < 64u; ++i) {
                dst[i] = s * (float)src[i] + b;
            }
        }
    }
    return SIOQ_OK;
}

/* =========================================================================
 * 9. Automatic CurveTQ (ROT_NONE) vs CPT (ROT_H128) Kurtosis Gate (v0.9.4)
 * ========================================================================= */

static int cmp_f32_asc(const void *a, const void *b) {
    const float fa = *(const float *)a;
    const float fb = *(const float *)b;
    return (fa > fb) - (fa < fb);
}

sioq_rotation_t sioq_cpt_auto_rotation(const float *W, uint32_t rows, uint32_t cols,
                                       float kurtosis_thr, float row_ratio_thr,
                                       float *out_excess_kurtosis,
                                       float *out_row_rms_ratio) {
    if (out_excess_kurtosis) *out_excess_kurtosis = 0.0f;
    if (out_row_rms_ratio)   *out_row_rms_ratio   = 1.0f;
    if (!W || rows == 0u || cols == 0u) return SIOQ_ROT_NONE;

    const float k_thr = (kurtosis_thr > 0.0f) ? kurtosis_thr : SIOQ_CPT_KURTOSIS_THR_DEFAULT;
    const float r_thr = (row_ratio_thr > 0.0f) ? row_ratio_thr : SIOQ_CPT_ROW_RATIO_THR_DEFAULT;

    const size_t n = (size_t)rows * (size_t)cols;
    double mean = 0.0;
    for (size_t i = 0u; i < n; ++i) mean += (double)W[i];
    mean /= (double)n;

    double m2 = 0.0, m4 = 0.0;
    float *row_rms = (float *)malloc((size_t)rows * sizeof(float));
    uint32_t nz_rows = 0u;
    for (uint32_t r = 0u; r < rows; ++r) {
        const float *row = W + (size_t)r * cols;
        double r_ss = 0.0;
        for (uint32_t c = 0u; c < cols; ++c) {
            const double v = (double)row[c];
            r_ss += v * v;
            const double d = v - mean;
            const double d2 = d * d;
            m2 += d2;
            m4 += d2 * d2;
        }
        const float rms = (float)sqrt(r_ss / (double)cols);
        if (row_rms && rms > 1e-12f) {
            row_rms[nz_rows++] = rms;
        }
    }
    m2 /= (double)n;
    m4 /= (double)n;
    const float excess_kurt = (m2 > 1e-24) ? (float)((m4 / (m2 * m2)) - 3.0) : 0.0f;

    float row_ratio = 1.0f;
    if (row_rms && nz_rows >= 2u) {
        qsort(row_rms, nz_rows, sizeof(float), cmp_f32_asc);
        const float med = row_rms[nz_rows >> 1u];
        const float mx  = row_rms[nz_rows - 1u];
        if (med > 1e-12f) row_ratio = mx / med;
    }
    free(row_rms);

    if (out_excess_kurtosis) *out_excess_kurtosis = excess_kurt;
    if (out_row_rms_ratio)   *out_row_rms_ratio   = row_ratio;

    return (excess_kurt > k_thr || row_ratio > r_thr) ? SIOQ_ROT_H128 : SIOQ_ROT_NONE;
}

/* =========================================================================
 * 10. Block-128 A8 Activation Quantization & 0-ULP Reference GEMM (v0.9.5)
 *     SIOQ_ACT_I8_BLK128 = 3: TP-invariant (TP=1 == TP=2 == TP=4 == TP=8)
 * ========================================================================= */

sioq_status_t sioq_act_quant_rot_i8_blk128(const float *X, uint32_t M, uint32_t K,
                                           sioq_rotation_t rot_mode, uint64_t rot_seed,
                                           int8_t *out_act_i8, float *out_act_scales_blk128) {
    if (!X || !out_act_i8 || !out_act_scales_blk128 || M == 0u || K == 0u || (K & 127u) != 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (rot_mode != SIOQ_ROT_NONE && rot_mode != SIOQ_ROT_H128 && rot_mode != SIOQ_ROT_HWIDE) {
        return SIOQ_ERR_INVALID_ARG;
    }
    const size_t n = (size_t)M * (size_t)K;
    float *rot = (float *)malloc(n * sizeof(float));
    if (!rot) return SIOQ_ERR_OOM;
    memcpy(rot, X, n * sizeof(float));

    if (rot_mode != SIOQ_ROT_NONE) {
        sioq_status_t st = apply_row_rotation(rot, M, K, rot_mode, rot_seed, true);
        if (st != SIOQ_OK) {
            free(rot);
            return st;
        }
    }

    const uint32_t nb = K >> 7u;
    for (uint32_t m = 0u; m < M; ++m) {
        const float *xrow = rot + (size_t)m * K;
        int8_t *qrow = out_act_i8 + (size_t)m * K;
        float *srow = out_act_scales_blk128 + (size_t)m * nb;
        for (uint32_t kb = 0u; kb < nb; ++kb) {
            const float *xb = xrow + (size_t)kb * 128u;
            int8_t *qb = qrow + (size_t)kb * 128u;
            float amax = 0.0f;
            for (uint32_t j = 0u; j < 128u; ++j) {
                const float a = fabsf(xb[j]);
                if (isfinite(a) && a > amax) amax = a;
            }
            const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
            const float inv_sc = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
            srow[kb] = sc;
            for (uint32_t j = 0u; j < 128u; ++j) {
                int q = (amax > 1e-12f) ? (int)rintf(xb[j] * inv_sc) : 0;
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                qb[j] = (int8_t)q;
            }
        }
    }
    free(rot);
    return SIOQ_OK;
}

sioq_status_t sioq_gemm_i8_blk128_ref(const int8_t *act_i8, const float *act_scales_blk128,
                                      const int8_t *w_i8, const float *w_scales,
                                      bool w_per_blk128,
                                      uint32_t M, uint32_t N, uint32_t K,
                                      float *out_C) {
    if (!act_i8 || !act_scales_blk128 || !w_i8 || !w_scales || !out_C ||
        M == 0u || N == 0u || K == 0u || (K & 127u) != 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    const uint32_t nb = K >> 7u;
    for (uint32_t m = 0u; m < M; ++m) {
        const int8_t *ar = act_i8 + (size_t)m * K;
        const float *as = act_scales_blk128 + (size_t)m * nb;
        for (uint32_t n = 0u; n < N; ++n) {
            const int8_t *wr = w_i8 + (size_t)n * K;
            float acc = 0.0f;
            if (w_per_blk128) {
                const float *ws = w_scales + (size_t)n * nb;
                for (uint32_t kb = 0u; kb < nb; ++kb) {
                    int32_t dot = 0;
                    const int8_t *ab = ar + (size_t)kb * 128u;
                    const int8_t *wb = wr + (size_t)kb * 128u;
                    for (uint32_t j = 0u; j < 128u; ++j) {
                        dot += (int32_t)ab[j] * (int32_t)wb[j];
                    }
                    acc += ((float)dot * as[kb]) * ws[kb];
                }
            } else {
                for (uint32_t kb = 0u; kb < nb; ++kb) {
                    int32_t dot = 0;
                    const int8_t *ab = ar + (size_t)kb * 128u;
                    const int8_t *wb = wr + (size_t)kb * 128u;
                    for (uint32_t j = 0u; j < 128u; ++j) {
                        dot += (int32_t)ab[j] * (int32_t)wb[j];
                    }
                    acc += (float)dot * as[kb];
                }
                acc *= w_scales[n];
            }
            out_C[(size_t)m * N + n] = acc;
        }
    }
    return SIOQ_OK;
}

/* =========================================================================
 * 11. Per-K=128 Block-Scaled Trellis Codecs (v0.9.5, Workstream 3)
 *     - SIOQ_SCALE_TRELLIS_G128_F16 (16):     +0.125 bpw (rows * nb * 2 B)
 *     - SIOQ_SCALE_TRELLIS_ROW_U4_G128 (17):  +0.03125 bpw (rows * 2 + rows * ceil(nb/2) B)
 * ========================================================================= */

size_t sioq_trellis_g128_scale_bytes(uint32_t rows, uint32_t cols, sioq_scale_mode_t scale_mode) {
    if (rows == 0u || cols == 0u || (cols & 127u) != 0u) return 0u;
    const size_t nb = (size_t)(cols >> 7u);
    if (scale_mode == SIOQ_SCALE_TRELLIS_G128_F16) {
        return (size_t)rows * nb * sizeof(uint16_t);
    }
    if (scale_mode == SIOQ_SCALE_TRELLIS_ROW_U4_G128) {
        return (size_t)rows * sizeof(uint16_t) + (size_t)rows * ((nb + 1u) >> 1u);
    }
    return 0u;
}

sioq_status_t sioq_trellis_encode_matrix_g128(const float *W,
                                              const float *h_diag,
                                              uint32_t rows, uint32_t cols,
                                              const sioq_trellis_cfg_t *cfg,
                                              sioq_scale_mode_t scale_mode,
                                              sioq_rotation_t rot_mode,
                                              uint64_t rot_seed_left,
                                              uint64_t rot_seed_right,
                                              uint8_t *out_striped,
                                              uint8_t *out_scales,
                                              sioq_trellis_stats_t *out_stats) {
    if (!W || !cfg || !out_striped || !out_scales ||
        rows == 0u || cols == 0u || (rows & 127u) != 0u || (cols & 127u) != 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (scale_mode != SIOQ_SCALE_TRELLIS_G128_F16 &&
        scale_mode != SIOQ_SCALE_TRELLIS_ROW_U4_G128) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (rot_mode != SIOQ_ROT_NONE && rot_mode != SIOQ_ROT_H128) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (!sioq_codebook_is_trellis((uint32_t)cfg->codebook) ||
        (cfg->state_bits != 12u && cfg->state_bits != 16u)) {
        return SIOQ_ERR_UNSUPPORTED;
    }

    const uint32_t nb = cols >> 7u;
    const uint32_t tr_cnt = rows >> 7u;
    const uint32_t nw = (uint32_t)cfg->rate_q4;
    const size_t sg_bytes = sioq_ring128_group_bytes(cfg->rate_q4);
    const uint32_t n_states = 1u << cfg->state_bits;

    float *lut = (float *)malloc((size_t)n_states * sizeof(float));
    float *W_work = (float *)malloc((size_t)rows * cols * sizeof(float));
    float *blk_sc = (float *)malloc((size_t)rows * nb * sizeof(float));
    if (!lut || !W_work || !blk_sc) {
        free(lut); free(W_work); free(blk_sc);
        return SIOQ_ERR_OOM;
    }
    if (cfg->state_bits == 12u) sioq_codebook_fill_lut12(cfg->codebook, lut);
    else                        sioq_codebook_fill_lut16(cfg->codebook, lut);

    double cb_sq = 0.0;
    uint32_t cb_cnt = 0u;
    for (uint32_t i = 0u; i < n_states; i += 16u) {
        cb_sq += (double)lut[i] * (double)lut[i];
        cb_cnt++;
    }
    const float cb_rms = (cb_cnt > 0u && cb_sq > 0.0) ? (float)sqrt(cb_sq / (double)cb_cnt) : 1.0f;

    memcpy(W_work, W, (size_t)rows * cols * sizeof(float));
    if (rot_mode == SIOQ_ROT_H128) {
        float *sL = (float *)malloc((size_t)rows * sizeof(float));
        float *sR = (float *)malloc((size_t)cols * sizeof(float));
        float *tile = (float *)malloc((size_t)(128u * 128u) * sizeof(float));
        if (!sL || !sR || !tile) {
            free(sL); free(sR); free(tile); free(lut); free(W_work); free(blk_sc);
            return SIOQ_ERR_OOM;
        }
        sioq_gen_signs(rot_seed_left, rows, sL);
        sioq_gen_signs(rot_seed_right, cols, sR);
        for (uint32_t tr = 0u; tr < tr_cnt; ++tr) {
            for (uint32_t tc = 0u; tc < nb; ++tc) {
                for (uint32_t r = 0u; r < 128u; ++r) {
                    memcpy(tile + (size_t)r * 128u,
                           W_work + (size_t)(tr * 128u + r) * cols + (size_t)tc * 128u,
                           128u * sizeof(float));
                }
                sioq_fwht128_2d_forward(tile, sL + (size_t)tr * 128u, sR + (size_t)tc * 128u);
                for (uint32_t r = 0u; r < 128u; ++r) {
                    memcpy(W_work + (size_t)(tr * 128u + r) * cols + (size_t)tc * 128u,
                           tile + (size_t)r * 128u,
                           128u * sizeof(float));
                }
            }
        }
        free(sL); free(sR); free(tile);
    }

    /* Step 1: Compute per-(row, kb) RMS scales and quantize scale buffer */
    const size_t sub_row_bytes = (nb + 1u) >> 1u;
    uint16_t *out_f16 = (uint16_t *)out_scales;
    uint8_t  *out_u4  = out_scales + (size_t)rows * sizeof(uint16_t);
    if (scale_mode == SIOQ_SCALE_TRELLIS_ROW_U4_G128) {
        memset(out_u4, 0, (size_t)rows * sub_row_bytes);
    }

    for (uint32_t r = 0u; r < rows; ++r) {
        float max_b = 0.0f;
        for (uint32_t kb = 0u; kb < nb; ++kb) {
            const float *w128 = W_work + (size_t)r * cols + (size_t)kb * 128u;
            double ss = 0.0;
            for (uint32_t j = 0u; j < 128u; ++j) ss += (double)w128[j] * (double)w128[j];
            const float sc = (float)sqrt(ss / 128.0) / cb_rms;
            blk_sc[(size_t)r * nb + kb] = sc;
            if (sc > max_b) max_b = sc;
        }
        if (scale_mode == SIOQ_SCALE_TRELLIS_G128_F16) {
            for (uint32_t kb = 0u; kb < nb; ++kb) {
                const uint16_t h = sioq_f32_to_f16(blk_sc[(size_t)r * nb + kb]);
                out_f16[(size_t)r * nb + kb] = h;
                blk_sc[(size_t)r * nb + kb] = sioq_f16_to_f32(h);
            }
        } else {
            const uint16_t sup_h = sioq_f32_to_f16(max_b);
            const float sup = sioq_f16_to_f32(sup_h);
            out_f16[r] = sup_h;
            uint8_t *u4_row = out_u4 + (size_t)r * sub_row_bytes;
            for (uint32_t kb = 0u; kb < nb; ++kb) {
                int m = (sup > 1e-12f) ? (int)rintf(16.0f * blk_sc[(size_t)r * nb + kb] / sup) : 1;
                if (m < 1) m = 1;
                if (m > 16) m = 16;
                const uint8_t nib = (uint8_t)(m - 1);
                if (kb & 1u) u4_row[kb >> 1u] |= (uint8_t)(nib << 4u);
                else         u4_row[kb >> 1u] |= nib;
                blk_sc[(size_t)r * nb + kb] = sup * ((float)m * 0.0625f);
            }
        }
    }

    /* Step 2: Encode each 32x128 super-group into standard coalesced ring128 stripes + LS refit */
    uint32_t lane_words[32u * 20u];
    uint32_t striped_sg[32u * 20u];
    float dec128[128];
    double sig_e = 0.0, err_e = 0.0;
    uint32_t closed_cnt = 0u, total_cnt = 0u;
    const uint32_t sg_rows = rows >> 5u;

    for (uint32_t sg = 0u; sg < sg_rows; ++sg) {
        for (uint32_t kb = 0u; kb < nb; ++kb) {
            const float *h128 = (rot_mode == SIOQ_ROT_NONE && h_diag) ? (h_diag + (size_t)kb * 128u) : NULL;
            for (uint32_t lane = 0u; lane < 32u; ++lane) {
                const uint32_t r = sg * 32u + lane;
                const float *w128 = W_work + (size_t)r * cols + (size_t)kb * 128u;
                float sc = blk_sc[(size_t)r * nb + kb];
                uint16_t seed = 0u;
                bool closed = false;
                uint32_t *dst_w = lane_words + (size_t)lane * nw;
                sioq_status_t st = h128
                    ? sioq_trellis_encode_128_weighted(w128, h128, cfg, lut, sc, dst_w, &seed, &closed)
                    : sioq_trellis_encode_128(w128, cfg, lut, sc, dst_w, &seed, &closed);
                if (st != SIOQ_OK) {
                    free(lut); free(W_work); free(blk_sc);
                    return st;
                }
                if (closed) closed_cnt++;
                total_cnt++;

                /* Closed-form LS refit for G128_F16 (exact FP16 per 1x128 block) */
                if (sc > 0.0f) {
                    sioq_trellis_decode_128(dst_w, seed, cfg, lut, 1.0f, dec128);
                    double num = 0.0, den = 0.0;
                    for (uint32_t j = 0u; j < 128u; ++j) {
                        const double hw = h128 ? (double)h128[j] : 1.0;
                        num += hw * (double)w128[j] * (double)dec128[j];
                        den += hw * (double)dec128[j] * (double)dec128[j];
                    }
                    if (scale_mode == SIOQ_SCALE_TRELLIS_G128_F16 && den > 1e-24 && num > 0.0) {
                        const uint16_t rh = sioq_f32_to_f16((float)(num / den));
                        out_f16[(size_t)r * nb + kb] = rh;
                        sc = sioq_f16_to_f32(rh);
                    }
                    for (uint32_t j = 0u; j < 128u; ++j) {
                        const double d = (double)w128[j] - (double)(dec128[j] * sc);
                        sig_e += (double)w128[j] * (double)w128[j];
                        err_e += d * d;
                    }
                } else {
                    for (uint32_t j = 0u; j < 128u; ++j) sig_e += (double)w128[j] * (double)w128[j];
                }
            }
            sioq_stripe_pack_32x128(lane_words, cfg->rate_q4, striped_sg);
            memcpy(out_striped + ((size_t)sg * nb + kb) * sg_bytes, striped_sg, sg_bytes);
        }
    }

    if (out_stats) {
        const size_t n_el = (size_t)rows * cols;
        out_stats->mse = err_e / (double)n_el;
        out_stats->snr_db = (err_e > 1e-30 && sig_e > 0.0) ? 10.0 * log10(sig_e / err_e) : 99.0;
        out_stats->scale = blk_sc[0];
        out_stats->closed_rings = closed_cnt;
        out_stats->total_rings = total_cnt;
    }

    free(lut); free(W_work); free(blk_sc);
    return SIOQ_OK;
}

sioq_status_t sioq_trellis_decode_matrix_g128(const uint8_t *striped,
                                              const uint8_t *scales,
                                              uint32_t rows, uint32_t cols,
                                              const sioq_trellis_cfg_t *cfg,
                                              sioq_scale_mode_t scale_mode,
                                              sioq_rotation_t rot_mode,
                                              uint64_t rot_seed_left,
                                              uint64_t rot_seed_right,
                                              float *out_W) {
    if (!striped || !scales || !cfg || !out_W ||
        rows == 0u || cols == 0u || (rows & 127u) != 0u || (cols & 127u) != 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (scale_mode != SIOQ_SCALE_TRELLIS_G128_F16 &&
        scale_mode != SIOQ_SCALE_TRELLIS_ROW_U4_G128) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (rot_mode != SIOQ_ROT_NONE && rot_mode != SIOQ_ROT_H128) {
        return SIOQ_ERR_INVALID_ARG;
    }

    const uint32_t nb = cols >> 7u;
    const uint32_t tr_cnt = rows >> 7u;
    const uint32_t nw = (uint32_t)cfg->rate_q4;
    const size_t sg_bytes = sioq_ring128_group_bytes(cfg->rate_q4);
    const uint32_t n_states = 1u << cfg->state_bits;
    const size_t sub_row_bytes = (nb + 1u) >> 1u;

    float *lut = (float *)malloc((size_t)n_states * sizeof(float));
    if (!lut) return SIOQ_ERR_OOM;
    if (cfg->state_bits == 12u) sioq_codebook_fill_lut12(cfg->codebook, lut);
    else                        sioq_codebook_fill_lut16(cfg->codebook, lut);

    const uint16_t *in_f16 = (const uint16_t *)scales;
    const uint8_t  *in_u4  = scales + (size_t)rows * sizeof(uint16_t);
    uint32_t lane_words[32u * 20u];
    uint32_t striped_sg[32u * 20u];
    const uint32_t sg_rows = rows >> 5u;

    for (uint32_t sg = 0u; sg < sg_rows; ++sg) {
        for (uint32_t kb = 0u; kb < nb; ++kb) {
            memcpy(striped_sg, striped + ((size_t)sg * nb + kb) * sg_bytes, sg_bytes);
            sioq_stripe_unpack_32x128(striped_sg, cfg->rate_q4, lane_words);
            for (uint32_t lane = 0u; lane < 32u; ++lane) {
                const uint32_t r = sg * 32u + lane;
                float sc = 0.0f;
                if (scale_mode == SIOQ_SCALE_TRELLIS_G128_F16) {
                    sc = sioq_f16_to_f32(in_f16[(size_t)r * nb + kb]);
                } else {
                    const float sup = sioq_f16_to_f32(in_f16[r]);
                    const uint8_t by = in_u4[(size_t)r * sub_row_bytes + (kb >> 1u)];
                    const uint32_t nib = (kb & 1u) ? (by >> 4u) : (by & 0x0Fu);
                    sc = sup * ((float)(nib + 1u) * 0.0625f);
                }
                sioq_trellis_decode_128(lane_words + (size_t)lane * nw, 0u, cfg, lut, sc,
                                        out_W + (size_t)r * cols + (size_t)kb * 128u);
            }
        }
    }

    if (rot_mode == SIOQ_ROT_H128) {
        float *sL = (float *)malloc((size_t)rows * sizeof(float));
        float *sR = (float *)malloc((size_t)cols * sizeof(float));
        float *tile = (float *)malloc((size_t)(128u * 128u) * sizeof(float));
        if (!sL || !sR || !tile) {
            free(sL); free(sR); free(tile); free(lut);
            return SIOQ_ERR_OOM;
        }
        sioq_gen_signs(rot_seed_left, rows, sL);
        sioq_gen_signs(rot_seed_right, cols, sR);
        for (uint32_t tr = 0u; tr < tr_cnt; ++tr) {
            for (uint32_t tc = 0u; tc < nb; ++tc) {
                for (uint32_t r = 0u; r < 128u; ++r) {
                    memcpy(tile + (size_t)r * 128u,
                           out_W + (size_t)(tr * 128u + r) * cols + (size_t)tc * 128u,
                           128u * sizeof(float));
                }
                sioq_fwht128_2d_inverse(tile, sL + (size_t)tr * 128u, sR + (size_t)tc * 128u);
                for (uint32_t r = 0u; r < 128u; ++r) {
                    memcpy(out_W + (size_t)(tr * 128u + r) * cols + (size_t)tc * 128u,
                           tile + (size_t)r * 128u,
                           128u * sizeof(float));
                }
            }
        }
        free(sL); free(sR); free(tile);
    }

    free(lut);
    return SIOQ_OK;
}

/* =========================================================================
 * SIOQ v0.9.6 (W7): Gated Breakthrough Primitives
 * ========================================================================= */

sioq_status_t sioq_l0_bf16_top3_gemv_ref(const float   *x_f32,
                                         const uint8_t *raw_sm,
                                         const uint8_t *exp_stream,
                                         size_t         exp_bytes,
                                         uint32_t       N,
                                         uint32_t       K,
                                         float         *out_y) {
    if (!x_f32 || !raw_sm || !exp_stream || !out_y || N == 0u || K == 0u || (K & 127u) != 0u || exp_bytes < 8u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    const size_t n_elems = (size_t)N * (size_t)K;
    const size_t n_tiles = n_elems >> 7u;
    const uint8_t top3[3] = { exp_stream[0], exp_stream[1], exp_stream[2] };
    uint32_t nt_u32 = 0u;
    memcpy(&nt_u32, exp_stream + 4u, sizeof(uint32_t));
    if ((size_t)nt_u32 != n_tiles) return SIOQ_ERR_INVALID_ARG;

    const size_t hdr_and_codes = 8u + (n_tiles + 1u) * sizeof(uint32_t) + n_tiles * 32u;
    if (exp_bytes < hdr_and_codes) return SIOQ_ERR_INVALID_ARG;
    const uint8_t *off_ptr  = exp_stream + 8u;
    const uint8_t *code_ptr = off_ptr + (n_tiles + 1u) * sizeof(uint32_t);
    const uint8_t *esc_ptr  = code_ptr + n_tiles * 32u;
    const size_t esc_avail  = exp_bytes - hdr_and_codes;

    const uint32_t nb = K >> 7u;
    for (uint32_t n = 0u; n < N; ++n) {
        double acc = 0.0;
        for (uint32_t kb = 0u; kb < nb; ++kb) {
            const size_t t = (size_t)n * nb + kb;
            uint32_t e0 = 0u, e1 = 0u;
            memcpy(&e0, off_ptr + t * sizeof(uint32_t), sizeof(uint32_t));
            memcpy(&e1, off_ptr + (t + 1u) * sizeof(uint32_t), sizeof(uint32_t));
            if (e0 > e1 || (size_t)e1 > esc_avail) return SIOQ_ERR_INVALID_ARG;
            const uint8_t *c2 = code_ptr + t * 32u;
            const uint8_t *eb = esc_ptr + e0;
            const size_t ep_lim = (size_t)(e1 - e0);
            size_t ep = 0u;
            const uint8_t *sm_tile = raw_sm + t * 128u;
            const float *x_tile = x_f32 + (size_t)kb * 128u;
            for (uint32_t i = 0u; i < 128u; ++i) {
                const uint8_t c = (uint8_t)((c2[i >> 2u] >> ((i & 3u) * 2u)) & 3u);
                uint8_t exp;
                if (c < 3u) {
                    exp = top3[c];
                } else {
                    if (ep >= ep_lim) return SIOQ_ERR_INVALID_ARG;
                    exp = eb[ep++];
                }
                const uint8_t sm = sm_tile[i];
                const uint32_t f32_bits = (((uint32_t)(sm & 0x80u)) << 24u) |
                                          ((uint32_t)exp << 23u) |
                                          (((uint32_t)(sm & 0x7Fu)) << 16u);
                float w_f32 = 0.0f;
                memcpy(&w_f32, &f32_bits, sizeof(float));
                acc += (double)x_tile[i] * (double)w_f32;
            }
        }
        out_y[n] = (float)acc;
    }
    return SIOQ_OK;
}

static inline float ue8m0_to_f32_w7(uint8_t e) {
    if (e == 0u || e == 255u) return 0.0f;
    const uint32_t bits = (uint32_t)e << 23u;
    float f = 0.0f;
    memcpy(&f, &bits, sizeof(float));
    return f;
}

sioq_status_t sioq_mxfp4_preshift_fp8_e4m3_block128(const uint8_t *w_e2m1_64b,
                                                    const uint8_t  ue8m0_4[4],
                                                    uint8_t        out_e4m3_128[128],
                                                    uint8_t       *out_super_ue8m0,
                                                    float         *out_super_scale) {
    if (!w_e2m1_64b || !ue8m0_4 || !out_e4m3_128) return SIOQ_ERR_INVALID_ARG;

    uint32_t e_max = 0u;
    uint32_t e_min = 255u;
    bool has_nonzero_sb = false;
    for (uint32_t sb = 0u; sb < 4u; ++sb) {
        if (ue8m0_4[sb] == 255u) return SIOQ_ERR_INVALID_ARG;
        if (ue8m0_4[sb] > 0u) {
            has_nonzero_sb = true;
            if (ue8m0_4[sb] > e_max) e_max = ue8m0_4[sb];
            if (ue8m0_4[sb] < e_min) e_min = ue8m0_4[sb];
        }
    }
    if (!has_nonzero_sb) {
        memset(out_e4m3_128, 0, 128u);
        if (out_super_ue8m0) *out_super_ue8m0 = 0u;
        if (out_super_scale) *out_super_scale = 0.0f;
        return SIOQ_OK;
    }
    if (e_max - e_min > 11u) {
        return SIOQ_ERR_OVERFLOW;
    }
    /* Super scale = 2^(e_max - 127 - 6). Requires e_max >= 7 to keep UE8M0 >= 1. */
    const int super_exp_i = (int)e_max - 6;
    if (out_super_ue8m0) *out_super_ue8m0 = (super_exp_i >= 1) ? (uint8_t)super_exp_i : 0u;
    if (out_super_scale) *out_super_scale = ldexpf(1.0f, super_exp_i - 127);

    for (uint32_t sb = 0u; sb < 4u; ++sb) {
        const uint8_t *src = w_e2m1_64b + (size_t)sb * 16u;
        uint8_t *dst = out_e4m3_128 + (size_t)sb * 32u;
        if (ue8m0_4[sb] == 0u) {
            memset(dst, 0, 32u);
            continue;
        }
        const uint32_t shift_sb = e_max - (uint32_t)ue8m0_4[sb]; /* 0..11 */
        for (uint32_t g = 0u; g < 8u; ++g) {
            const uint8_t b0 = src[g * 2u + 0u];
            const uint8_t b1 = src[g * 2u + 1u];
            const uint32_t u4x4 = ((uint32_t)(b0 & 0x0Fu))
                                | ((uint32_t)(b0 >> 4u) << 8u)
                                | ((uint32_t)(b1 & 0x0Fu) << 16u)
                                | ((uint32_t)(b1 >> 4u) << 24u);
            const uint32_t e4m3x4 = sioq_e2m1x4_to_e4m3x4_shifted(u4x4, shift_sb);
            memcpy(dst + g * 4u, &e4m3x4, sizeof(uint32_t));
        }
    }
    return SIOQ_OK;
}

sioq_status_t sioq_mxfp4_rm13_encode(const float     *W,
                                     uint32_t         rows,
                                     uint32_t         cols,
                                     sioq_rotation_t  rot_mode,
                                     uint64_t         rot_seed,
                                     uint8_t         *out_e2m1,
                                     uint8_t         *out_ue8m0,
                                     uint8_t         *out_rm13_nibbles,
                                     uint16_t        *out_row_delta_f16) {
    if (!W || !out_e2m1 || !out_ue8m0 || !out_rm13_nibbles || !out_row_delta_f16 ||
        rows == 0u || cols == 0u || (cols & 31u) != 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    const size_t n_el = (size_t)rows * cols;
    float *W_rot = (float *)malloc(n_el * sizeof(float));
    float *W_base = (float *)malloc(n_el * sizeof(float));
    if (!W_rot || !W_base) {
        free(W_rot); free(W_base);
        return SIOQ_ERR_OOM;
    }
    memcpy(W_rot, W, n_el * sizeof(float));
    sioq_status_t st = apply_row_rotation(W_rot, rows, cols, rot_mode, rot_seed, true);
    if (st != SIOQ_OK) {
        free(W_rot); free(W_base);
        return st;
    }

    const uint32_t kb32 = cols >> 5u;
    for (uint32_t r = 0u; r < rows; ++r) {
        const float *wrow = W_rot + (size_t)r * cols;
        float *brow = W_base + (size_t)r * cols;
        uint8_t *cdst = out_e2m1 + (size_t)r * (cols >> 1u);
        uint8_t *sdst = out_ue8m0 + (size_t)r * kb32;
        for (uint32_t kb = 0u; kb < kb32; ++kb) {
            const float *blk = wrow + (size_t)kb * 32u;
            float amax = 0.0f;
            for (uint32_t j = 0u; j < 32u; ++j) {
                const float a = fabsf(blk[j]);
                if (a > amax) amax = a;
            }
            if (amax < 1e-30f) {
                sdst[kb] = 0u;
                memset(cdst + (size_t)kb * 16u, 0, 16u);
                memset(brow + (size_t)kb * 32u, 0, 32u * sizeof(float));
                continue;
            }
            /* L2-optimal UE8M0 selection around ceil(log2(amax / 6.0)) */
            const int e_ceil = (int)ceilf(log2f(amax / 6.0f));
            int best_e = e_ceil;
            double best_mse = 1e300;
            for (int de = -1; de <= 1; ++de) {
                const int e = e_ceil + de;
                const int e_u8 = e + 127;
                if (e_u8 < 1 || e_u8 > 254) continue;
                const float sc = ldexpf(1.0f, e);
                const float inv_sc = 1.0f / sc;
                double mse = 0.0;
                for (uint32_t j = 0u; j < 32u; ++j) {
                    const uint8_t c = f32_to_e2m1_code(blk[j] * inv_sc);
                    const double d = (double)blk[j] - (double)(e2m1_code_to_f32(c) * sc);
                    mse += d * d;
                }
                if (mse < best_mse) { best_mse = mse; best_e = e; }
            }
            const int e_u8 = best_e + 127;
            const uint8_t u8 = (uint8_t)(e_u8 < 1 ? 1 : (e_u8 > 254 ? 254 : e_u8));
            sdst[kb] = u8;
            const float sc = ue8m0_to_f32_w7(u8);
            const float inv_sc = 1.0f / sc;
            for (uint32_t j = 0u; j < 32u; j += 2u) {
                const uint8_t c0 = f32_to_e2m1_code(blk[j] * inv_sc);
                const uint8_t c1 = f32_to_e2m1_code(blk[j + 1u] * inv_sc);
                cdst[(size_t)kb * 16u + (j >> 1u)] = (uint8_t)((c0 & 0x0Fu) | ((c1 & 0x0Fu) << 4u));
                brow[(size_t)kb * 32u + j]      = e2m1_code_to_f32(c0) * sc;
                brow[(size_t)kb * 32u + j + 1u] = e2m1_code_to_f32(c1) * sc;
            }
        }
    }

    st = sioq_rm13_encode_plane(W_rot, W_base, rows, cols, out_rm13_nibbles, out_row_delta_f16);
    free(W_rot);
    free(W_base);
    return st;
}

sioq_status_t sioq_mxfp4_rm13_decode(const uint8_t   *w_e2m1,
                                     const uint8_t   *w_ue8m0,
                                     const uint8_t   *rm13_nibbles,
                                     const uint16_t  *row_delta_f16,
                                     uint32_t         rows,
                                     uint32_t         cols,
                                     sioq_rotation_t  rot_mode,
                                     uint64_t         rot_seed,
                                     float           *out_W) {
    if (!w_e2m1 || !w_ue8m0 || !rm13_nibbles || !row_delta_f16 || !out_W ||
        rows == 0u || cols == 0u || (cols & 31u) != 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    const uint32_t kb32 = cols >> 5u;
    for (uint32_t r = 0u; r < rows; ++r) {
        const uint8_t *csrc = w_e2m1 + (size_t)r * (cols >> 1u);
        const uint8_t *ssrc = w_ue8m0 + (size_t)r * kb32;
        float *dst = out_W + (size_t)r * cols;
        for (uint32_t kb = 0u; kb < kb32; ++kb) {
            const float sc = ue8m0_to_f32_w7(ssrc[kb]);
            for (uint32_t j = 0u; j < 32u; j += 2u) {
                const uint8_t by = csrc[(size_t)kb * 16u + (j >> 1u)];
                dst[(size_t)kb * 32u + j]      = e2m1_code_to_f32((uint8_t)(by & 0x0Fu)) * sc;
                dst[(size_t)kb * 32u + j + 1u] = e2m1_code_to_f32((uint8_t)(by >> 4u)) * sc;
            }
        }
    }
    sioq_status_t st = sioq_rm13_apply_plane_f32(rm13_nibbles, row_delta_f16, rows, cols, out_W);
    if (st != SIOQ_OK) return st;
    return apply_row_rotation(out_W, rows, cols, rot_mode, rot_seed, false);
}
