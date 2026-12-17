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

sioq_status_t sioq_trellis_encode_matrix_g128_ex(const float *W,
                                                 const float *h_diag,
                                                 uint32_t rows, uint32_t cols,
                                                 const sioq_trellis_cfg_t *cfg,
                                                 sioq_scale_mode_t scale_mode,
                                                 sioq_rotation_t rot_mode,
                                                 uint8_t rot_in_log2,
                                                 uint8_t rot_out_log2,
                                                 uint64_t rot_seed_left,
                                                 uint64_t rot_seed_right,
                                                 bool row_contig_ring,
                                                 uint8_t *out_codes,
                                                 uint8_t *out_scales,
                                                 sioq_trellis_stats_t *out_stats) {
    if (!W || !cfg || !out_codes || !out_scales ||
        rows == 0u || cols == 0u || (rows & 127u) != 0u || (cols & 127u) != 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (scale_mode != SIOQ_SCALE_TRELLIS_G128_F16 &&
        scale_mode != SIOQ_SCALE_TRELLIS_ROW_U4_G128) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (rot_mode != SIOQ_ROT_NONE && rot_mode != SIOQ_ROT_H128 && rot_mode != SIOQ_ROT_HWIDE) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (rot_mode == SIOQ_ROT_HWIDE && (rot_in_log2 > 12u || rot_out_log2 > 7u)) {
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
    if (sg_bytes == 0u) return SIOQ_ERR_UNSUPPORTED;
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
    } else if (rot_mode == SIOQ_ROT_HWIDE) {
        const uint32_t rot_in  = 1u << rot_in_log2;
        const uint32_t rot_out = 1u << rot_out_log2;
        if ((cols % rot_in) != 0u || (rows % rot_out) != 0u) {
            free(lut); free(W_work); free(blk_sc);
            return SIOQ_ERR_INVALID_ARG;
        }
        float *sL = (rot_out > 1u) ? (float *)malloc((size_t)rows * sizeof(float)) : NULL;
        float *sR = (rot_in  > 1u) ? (float *)malloc((size_t)cols * sizeof(float)) : NULL;
        if ((rot_out > 1u && !sL) || (rot_in > 1u && !sR)) {
            free(sL); free(sR); free(lut); free(W_work); free(blk_sc);
            return SIOQ_ERR_OOM;
        }
        if (sL) sioq_gen_signs(rot_seed_left, rows, sL);
        if (sR) sioq_gen_signs(rot_seed_right, cols, sR);
        sioq_status_t rst = sioq_fwht_2d_wide_forward(W_work, rows, cols, rot_in, rot_out, sR, sL);
        free(sL); free(sR);
        if (rst != SIOQ_OK) {
            free(lut); free(W_work); free(blk_sc);
            return rst;
        }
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

    /* Step 2: Encode each 32x128 super-group into stripe32 OR row-contiguous ring128 + LS refit */
    const bool col_unrotated = (rot_mode == SIOQ_ROT_NONE) || (rot_mode == SIOQ_ROT_HWIDE && rot_in_log2 == 0u);
    uint32_t lane_words[32u * 20u];
    uint32_t striped_sg[32u * 20u];
    float dec128[128];
    double sig_e = 0.0, err_e = 0.0;
    uint32_t closed_cnt = 0u, total_cnt = 0u;
    const uint32_t sg_rows = rows >> 5u;

    for (uint32_t sg = 0u; sg < sg_rows; ++sg) {
        for (uint32_t kb = 0u; kb < nb; ++kb) {
            const float *h128 = (col_unrotated && h_diag) ? (h_diag + (size_t)kb * 128u) : NULL;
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
                if (row_contig_ring) {
                    memcpy(out_codes + ((size_t)r * nb + kb) * (size_t)nw * sizeof(uint32_t),
                           dst_w, (size_t)nw * sizeof(uint32_t));
                }
            }
            if (!row_contig_ring) {
                sioq_stripe_pack_32x128(lane_words, cfg->rate_q4, striped_sg);
                memcpy(out_codes + ((size_t)sg * nb + kb) * sg_bytes, striped_sg, sg_bytes);
            }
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
    /* Default HWIDE to 1-sided output-only rotation (rot_in_log2=0, rot_out_log2=7) */
    const uint8_t rin  = (rot_mode == SIOQ_ROT_H128) ? 7u : 0u;
    const uint8_t rout = (rot_mode == SIOQ_ROT_NONE) ? 0u : 7u;
    return sioq_trellis_encode_matrix_g128_ex(
        W, h_diag, rows, cols, cfg, scale_mode, rot_mode, rin, rout,
        rot_seed_left, rot_seed_right, false, out_striped, out_scales, out_stats);
}

sioq_status_t sioq_trellis_decode_matrix_g128_ex(const uint8_t *codes,
                                                 const uint8_t *scales,
                                                 uint32_t rows, uint32_t cols,
                                                 const sioq_trellis_cfg_t *cfg,
                                                 sioq_scale_mode_t scale_mode,
                                                 sioq_rotation_t rot_mode,
                                                 uint8_t rot_in_log2,
                                                 uint8_t rot_out_log2,
                                                 uint64_t rot_seed_left,
                                                 uint64_t rot_seed_right,
                                                 bool row_contig_ring,
                                                 float *out_W) {
    if (!codes || !scales || !cfg || !out_W ||
        rows == 0u || cols == 0u || (rows & 127u) != 0u || (cols & 127u) != 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (scale_mode != SIOQ_SCALE_TRELLIS_G128_F16 &&
        scale_mode != SIOQ_SCALE_TRELLIS_ROW_U4_G128) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (rot_mode != SIOQ_ROT_NONE && rot_mode != SIOQ_ROT_H128 && rot_mode != SIOQ_ROT_HWIDE) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (rot_mode == SIOQ_ROT_HWIDE && (rot_in_log2 > 12u || rot_out_log2 > 7u)) {
        return SIOQ_ERR_INVALID_ARG;
    }

    const uint32_t nb = cols >> 7u;
    const uint32_t tr_cnt = rows >> 7u;
    const uint32_t nw = (uint32_t)cfg->rate_q4;
    const size_t sg_bytes = sioq_ring128_group_bytes(cfg->rate_q4);
    if (sg_bytes == 0u) return SIOQ_ERR_UNSUPPORTED;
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

    if (row_contig_ring) {
        uint32_t rw[20u];
        for (uint32_t r = 0u; r < rows; ++r) {
            for (uint32_t kb = 0u; kb < nb; ++kb) {
                float sc = 0.0f;
                if (scale_mode == SIOQ_SCALE_TRELLIS_G128_F16) {
                    sc = sioq_f16_to_f32(in_f16[(size_t)r * nb + kb]);
                } else {
                    const float sup = sioq_f16_to_f32(in_f16[r]);
                    const uint8_t by = in_u4[(size_t)r * sub_row_bytes + (kb >> 1u)];
                    const uint32_t nib = (kb & 1u) ? (by >> 4u) : (by & 0x0Fu);
                    sc = sup * ((float)(nib + 1u) * 0.0625f);
                }
                memcpy(rw, codes + ((size_t)r * nb + kb) * (size_t)nw * sizeof(uint32_t),
                       (size_t)nw * sizeof(uint32_t));
                sioq_trellis_decode_128(rw, 0u, cfg, lut, sc,
                                        out_W + (size_t)r * cols + (size_t)kb * 128u);
            }
        }
    } else {
        for (uint32_t sg = 0u; sg < sg_rows; ++sg) {
            for (uint32_t kb = 0u; kb < nb; ++kb) {
                memcpy(striped_sg, codes + ((size_t)sg * nb + kb) * sg_bytes, sg_bytes);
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
    } else if (rot_mode == SIOQ_ROT_HWIDE) {
        const uint32_t rot_in  = 1u << rot_in_log2;
        const uint32_t rot_out = 1u << rot_out_log2;
        if ((cols % rot_in) != 0u || (rows % rot_out) != 0u) {
            free(lut);
            return SIOQ_ERR_INVALID_ARG;
        }
        float *sL = (rot_out > 1u) ? (float *)malloc((size_t)rows * sizeof(float)) : NULL;
        float *sR = (rot_in  > 1u) ? (float *)malloc((size_t)cols * sizeof(float)) : NULL;
        if ((rot_out > 1u && !sL) || (rot_in > 1u && !sR)) {
            free(sL); free(sR); free(lut);
            return SIOQ_ERR_OOM;
        }
        if (sL) sioq_gen_signs(rot_seed_left, rows, sL);
        if (sR) sioq_gen_signs(rot_seed_right, cols, sR);
        sioq_status_t rst = sioq_fwht_2d_wide_inverse(out_W, rows, cols, rot_in, rot_out, sR, sL);
        free(sL); free(sR);
        if (rst != SIOQ_OK) {
            free(lut);
            return rst;
        }
    }

    free(lut);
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
    const uint8_t rin  = (rot_mode == SIOQ_ROT_H128) ? 7u : 0u;
    const uint8_t rout = (rot_mode == SIOQ_ROT_NONE) ? 0u : 7u;
    return sioq_trellis_decode_matrix_g128_ex(
        striped, scales, rows, cols, cfg, scale_mode, rot_mode, rin, rout,
        rot_seed_left, rot_seed_right, false, out_W);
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

/* =========================================================================
 * SIOQ v0.9.7 CVQ W4: Row-Contiguous Ring128 & Sparse ReLU^2 down_proj
 * ========================================================================= */

sioq_status_t sioq_ring128_stripe32_to_row_contig(const uint8_t *striped,
                                                  uint32_t rows, uint32_t cols,
                                                  sioq_rate_q4_t rate_q4,
                                                  uint8_t *out_row_contig) {
    if (!striped || !out_row_contig || rows == 0u || cols == 0u ||
        (rows & 31u) != 0u || (cols & 127u) != 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    const size_t sg_bytes = sioq_ring128_group_bytes(rate_q4);
    if (sg_bytes == 0u) return SIOQ_ERR_UNSUPPORTED;
    const uint32_t nw = (uint32_t)rate_q4;
    const uint32_t nb = cols >> 7u;
    const uint32_t sg_rows = rows >> 5u;

    uint32_t striped_sg[32u * 20u];
    uint32_t lane_words[32u * 20u];
    for (uint32_t sg = 0u; sg < sg_rows; ++sg) {
        for (uint32_t kb = 0u; kb < nb; ++kb) {
            memcpy(striped_sg, striped + ((size_t)sg * nb + kb) * sg_bytes, sg_bytes);
            sioq_stripe_unpack_32x128(striped_sg, rate_q4, lane_words);
            for (uint32_t lane = 0u; lane < 32u; ++lane) {
                const uint32_t r = sg * 32u + lane;
                memcpy(out_row_contig + ((size_t)r * nb + kb) * (size_t)nw * sizeof(uint32_t),
                       lane_words + (size_t)lane * nw,
                       (size_t)nw * sizeof(uint32_t));
            }
        }
    }
    return SIOQ_OK;
}

sioq_status_t sioq_ring128_row_contig_to_stripe32(const uint8_t *row_contig,
                                                  uint32_t rows, uint32_t cols,
                                                  sioq_rate_q4_t rate_q4,
                                                  uint8_t *out_striped) {
    if (!row_contig || !out_striped || rows == 0u || cols == 0u ||
        (rows & 31u) != 0u || (cols & 127u) != 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    const size_t sg_bytes = sioq_ring128_group_bytes(rate_q4);
    if (sg_bytes == 0u) return SIOQ_ERR_UNSUPPORTED;
    const uint32_t nw = (uint32_t)rate_q4;
    const uint32_t nb = cols >> 7u;
    const uint32_t sg_rows = rows >> 5u;

    uint32_t lane_words[32u * 20u];
    uint32_t striped_sg[32u * 20u];
    for (uint32_t sg = 0u; sg < sg_rows; ++sg) {
        for (uint32_t kb = 0u; kb < nb; ++kb) {
            for (uint32_t lane = 0u; lane < 32u; ++lane) {
                const uint32_t r = sg * 32u + lane;
                memcpy(lane_words + (size_t)lane * nw,
                       row_contig + ((size_t)r * nb + kb) * (size_t)nw * sizeof(uint32_t),
                       (size_t)nw * sizeof(uint32_t));
            }
            sioq_stripe_pack_32x128(lane_words, rate_q4, striped_sg);
            memcpy(out_striped + ((size_t)sg * nb + kb) * sg_bytes, striped_sg, sg_bytes);
        }
    }
    return SIOQ_OK;
}

static inline void cpt_i8_decode_ring128_words(const uint32_t *words,
                                               uint32_t nw,
                                               const uint8_t pat[4],
                                               uint16_t state_bits,
                                               int8_t out_i8[128]) {
    const uint32_t total_bits = nw * 32u;
    const uint32_t s_bits = (uint32_t)state_bits;
    const uint32_t s_mask = (1u << s_bits) - 1u;
    const uint32_t s_shift = 16u - s_bits; /* 4 for 12-bit, 0 for 16-bit */
    const uint32_t xmask = 0xA5A5u & s_mask;
    uint32_t end_bit = 0u;
    for (uint32_t t = 0u; t < 128u; ++t) {
        const uint32_t k = pat[t & 3u];
        end_bit += k;
        const uint32_t rev_pos = (end_bit == 0u) ? 0u : (total_bits - end_bit);
        const uint32_t wi = rev_pos >> 5u;
        const uint32_t bo = rev_pos & 31u;
        uint32_t val = words[wi] >> bo;
        if (bo + s_bits > 32u) {
            const uint32_t wi1 = (wi + 1u < nw) ? (wi + 1u) : 0u;
            val |= words[wi1] << (32u - bo);
        }
        uint32_t s = val & s_mask;
        if (k == 0u) s ^= xmask;
        out_i8[t] = sioq_cpt_eval_i8((uint16_t)(s << s_shift));
    }
}

static inline void load_ring128_row_words(const uint8_t *w_codes,
                                          uint32_t row,
                                          uint32_t kb,
                                          uint32_t nb,
                                          uint32_t nw,
                                          bool row_contig_ring,
                                          uint32_t *out_w) {
    if (row_contig_ring) {
        memcpy(out_w, w_codes + ((size_t)row * nb + kb) * (size_t)nw * sizeof(uint32_t),
               (size_t)nw * sizeof(uint32_t));
        return;
    }
    const uint32_t sg = row >> 5u;
    const uint32_t lane = row & 31u;
    const uint32_t *sg_ptr = (const uint32_t *)w_codes + ((size_t)sg * nb + kb) * (size_t)nw * 32u;
    uint32_t off = 0u;
    const uint32_t n4 = nw >> 2u;
    for (uint32_t s = 0u; s < n4; ++s) {
        const uint32_t *p = sg_ptr + off + lane * 4u;
        out_w[s * 4u + 0u] = p[0];
        out_w[s * 4u + 1u] = p[1];
        out_w[s * 4u + 2u] = p[2];
        out_w[s * 4u + 3u] = p[3];
        off += 128u;
    }
    if ((nw & 2u) != 0u) {
        const uint32_t *p = sg_ptr + off + lane * 2u;
        out_w[(nw & ~3u) + 0u] = p[0];
        out_w[(nw & ~3u) + 1u] = p[1];
        off += 64u;
    }
    if ((nw & 1u) != 0u) {
        out_w[nw - 1u] = sg_ptr[off + lane];
    }
}

sioq_status_t sioq_cpt_i8_sparse_down_f32(const float *pre_act,
                                          const uint8_t *w_codes,
                                          const uint16_t *neuron_scale_f16,
                                          uint32_t M,
                                          uint32_t inter,
                                          uint32_t hidden,
                                          sioq_rate_q4_t rate_q4,
                                          uint16_t state_bits,
                                          bool row_contig_ring,
                                          bool apply_relu2,
                                          bool use_int8_act,
                                          bool rot_out_h128,
                                          uint64_t rot_seed_out,
                                          float *out_y,
                                          uint64_t *out_active_total) {
    if (!pre_act || !w_codes || !neuron_scale_f16 || !out_y ||
        M == 0u || inter == 0u || hidden == 0u || (hidden & 127u) != 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (!row_contig_ring && (inter & 31u) != 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (sioq_ring128_group_bytes(rate_q4) == 0u || (state_bits != 12u && state_bits != 16u)) {
        return SIOQ_ERR_UNSUPPORTED;
    }
    sioq_status_t vst = sioq_validate_scales_f16_nonneg(neuron_scale_f16, inter);
    if (vst != SIOQ_OK) return vst;

    const uint32_t nw = (uint32_t)rate_q4;
    const uint32_t nb = hidden >> 7u;
    uint8_t pat[4];
    sioq_rate_pattern(rate_q4, pat);

    uint32_t *active_idx = (uint32_t *)malloc((size_t)inter * sizeof(uint32_t));
    float    *act_scaled = (float    *)malloc((size_t)inter * sizeof(float));
    int8_t   *act_q      = use_int8_act ? (int8_t *)malloc((size_t)inter * sizeof(int8_t)) : NULL;
    int32_t  *acc_i32    = use_int8_act ? (int32_t *)malloc((size_t)hidden * sizeof(int32_t)) : NULL;
    float    *signs_out  = rot_out_h128 ? (float *)malloc((size_t)hidden * sizeof(float)) : NULL;
    if (!active_idx || !act_scaled || (use_int8_act && (!act_q || !acc_i32)) || (rot_out_h128 && !signs_out)) {
        free(active_idx); free(act_scaled); free(act_q); free(acc_i32); free(signs_out);
        return SIOQ_ERR_OOM;
    }
    if (signs_out) sioq_gen_signs(rot_seed_out, hidden, signs_out);

    uint64_t total_active = 0ULL;
    uint32_t rw[20u];
    int8_t   w_i8[128];

    for (uint32_t m = 0u; m < M; ++m) {
        const float *xrow = pre_act + (size_t)m * inter;
        float *yrow = out_y + (size_t)m * hidden;
        memset(yrow, 0, (size_t)hidden * sizeof(float));

        /* Stage 1: Deterministic ascending active-row scan + per-neuron scale fold */
        uint32_t n_act = 0u;
        float amax = 0.0f;
        for (uint32_t i = 0u; i < inter; ++i) {
            const float raw = xrow[i];
            if (!(raw > 0.0f)) continue;
            const float a_val = apply_relu2 ? (raw * raw) : raw;
            if (!(a_val > 0.0f)) continue;
            const float s_i = sioq_f16_to_f32(neuron_scale_f16[i]);
            const float v = a_val * s_i;
            active_idx[n_act] = i;
            act_scaled[n_act] = v;
            const float av = fabsf(v);
            if (av > amax) amax = av;
            n_act++;
        }
        total_active += (uint64_t)n_act;

        if (n_act == 0u) {
            continue; /* 100% sparse: zero weight traffic, exact 0.0f output */
        }

        if (use_int8_act) {
            if (!(amax > 1e-12f)) continue;
            const float a_scale = amax / 127.0f;
            const float inv_sc  = 127.0f / amax;
            for (uint32_t a = 0u; a < n_act; ++a) {
                int q = (int)rintf(act_scaled[a] * inv_sc);
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                act_q[a] = (int8_t)q;
            }
            memset(acc_i32, 0, (size_t)hidden * sizeof(int32_t));
            /* Stage 2 & 3: Compacted active-row gather & INT8xINT8->INT32 in ascending active_idx order */
            for (uint32_t a = 0u; a < n_act; ++a) {
                const uint32_t row = active_idx[a];
                const int32_t aq = (int32_t)act_q[a];
                for (uint32_t kb = 0u; kb < nb; ++kb) {
                    load_ring128_row_words(w_codes, row, kb, nb, nw, row_contig_ring, rw);
                    cpt_i8_decode_ring128_words(rw, nw, pat, state_bits, w_i8);
                    int32_t *dst = acc_i32 + (size_t)kb * 128u;
                    for (uint32_t h = 0u; h < 128u; ++h) {
                        dst[h] += aq * (int32_t)w_i8[h];
                    }
                }
            }
            for (uint32_t h = 0u; h < hidden; ++h) {
                yrow[h] = (float)acc_i32[h] * a_scale;
            }
        } else {
            /* Exact FP32 activation-folded ascending active-row accumulation */
            for (uint32_t a = 0u; a < n_act; ++a) {
                const uint32_t row = active_idx[a];
                const float av = act_scaled[a];
                for (uint32_t kb = 0u; kb < nb; ++kb) {
                    load_ring128_row_words(w_codes, row, kb, nb, nw, row_contig_ring, rw);
                    cpt_i8_decode_ring128_words(rw, nw, pat, state_bits, w_i8);
                    float *dst = yrow + (size_t)kb * 128u;
                    for (uint32_t h = 0u; h < 128u; ++h) {
                        dst[h] += av * (float)w_i8[h];
                    }
                }
            }
        }

        /* Optional 1-sided output-only inverse FWHT-128 on hidden axis (applied once per token) */
        if (rot_out_h128) {
            for (uint32_t kb = 0u; kb < nb; ++kb) {
                sioq_fwht128_1d(yrow + (size_t)kb * 128u);
            }
            for (uint32_t h = 0u; h < hidden; ++h) {
                const float v = yrow[h] * signs_out[h];
                yrow[h] = (v == 0.0f) ? 0.0f : v;
            }
        }
    }

    if (out_active_total) *out_active_total = total_active;
    free(active_idx); free(act_scaled); free(act_q); free(acc_i32); free(signs_out);
    return SIOQ_OK;
}

/* =========================================================================
 * SIOQ v0.9.7 CVQ W5: 128-Neuron Variable-Rate Slab Trellis (Tier 19)
 * ========================================================================= */

size_t sioq_slab_trellis_total_data_bytes(uint32_t rows, uint32_t cols,
                                          const uint16_t *slab_rates_q4) {
    if (!slab_rates_q4 || rows == 0u || cols == 0u || (rows & 127u) != 0u || (cols & 127u) != 0u) {
        return 0u;
    }
    const uint32_t num_slabs = rows >> 7u;
    const uint64_t nb = (uint64_t)(cols >> 7u);
    uint64_t total = 0ULL;
    for (uint32_t s = 0u; s < num_slabs; ++s) {
        const uint16_t r = slab_rates_q4[s];
        if (r < 8u || r > 16u) return 0u;
        const size_t grp_b = sioq_ring128_group_bytes((sioq_rate_q4_t)r);
        if (grp_b == 0u) return 0u;
        uint64_t tmp = 0ULL, slab_b = 0ULL;
        if (!sioq_mul_u64_checked(4ULL, nb, &tmp) ||
            !sioq_mul_u64_checked(tmp, (uint64_t)grp_b, &slab_b) ||
            slab_b > (uint64_t)UINT32_MAX ||
            slab_b > (~0ULL) - total) {
            return 0u;
        }
        total += slab_b;
    }
    return (size_t)total;
}

static sioq_status_t apply_matrix_rot_ex(float *W_work,
                                         uint32_t rows, uint32_t cols,
                                         sioq_rotation_t rot_mode,
                                         uint8_t rot_in_log2,
                                         uint8_t rot_out_log2,
                                         uint64_t rot_seed_left,
                                         uint64_t rot_seed_right,
                                         bool forward) {
    if (rot_mode == SIOQ_ROT_NONE) return SIOQ_OK;
    if (rot_mode == SIOQ_ROT_H128) {
        const uint32_t tr_cnt = rows >> 7u;
        const uint32_t nb = cols >> 7u;
        float *sL = (float *)malloc((size_t)rows * sizeof(float));
        float *sR = (float *)malloc((size_t)cols * sizeof(float));
        float *tile = (float *)malloc((size_t)(128u * 128u) * sizeof(float));
        if (!sL || !sR || !tile) {
            free(sL); free(sR); free(tile);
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
                if (forward) sioq_fwht128_2d_forward(tile, sL + (size_t)tr * 128u, sR + (size_t)tc * 128u);
                else         sioq_fwht128_2d_inverse(tile, sL + (size_t)tr * 128u, sR + (size_t)tc * 128u);
                for (uint32_t r = 0u; r < 128u; ++r) {
                    memcpy(W_work + (size_t)(tr * 128u + r) * cols + (size_t)tc * 128u,
                           tile + (size_t)r * 128u,
                           128u * sizeof(float));
                }
            }
        }
        free(sL); free(sR); free(tile);
        return SIOQ_OK;
    }
    if (rot_mode == SIOQ_ROT_HWIDE) {
        if (rot_in_log2 > 12u || rot_out_log2 > 7u) return SIOQ_ERR_INVALID_ARG;
        const uint32_t rot_in  = 1u << rot_in_log2;
        const uint32_t rot_out = 1u << rot_out_log2;
        if ((cols % rot_in) != 0u || (rows % rot_out) != 0u) return SIOQ_ERR_INVALID_ARG;
        float *sL = (rot_out > 1u) ? (float *)malloc((size_t)rows * sizeof(float)) : NULL;
        float *sR = (rot_in  > 1u) ? (float *)malloc((size_t)cols * sizeof(float)) : NULL;
        if ((rot_out > 1u && !sL) || (rot_in > 1u && !sR)) {
            free(sL); free(sR);
            return SIOQ_ERR_OOM;
        }
        if (sL) sioq_gen_signs(rot_seed_left, rows, sL);
        if (sR) sioq_gen_signs(rot_seed_right, cols, sR);
        sioq_status_t rst = forward
            ? sioq_fwht_2d_wide_forward(W_work, rows, cols, rot_in, rot_out, sR, sL)
            : sioq_fwht_2d_wide_inverse(W_work, rows, cols, rot_in, rot_out, sR, sL);
        free(sL); free(sR);
        return rst;
    }
    return SIOQ_ERR_INVALID_ARG;
}

sioq_status_t sioq_slab_trellis_encode(const float *W,
                                       uint32_t rows, uint32_t cols,
                                       const uint16_t *slab_rates_q4,
                                       const uint16_t *slab_codebooks,
                                       uint16_t state_bits,
                                       sioq_scale_mode_t scale_mode,
                                       sioq_rotation_t rot_mode,
                                       uint8_t rot_in_log2,
                                       uint8_t rot_out_log2,
                                       uint64_t rot_seed_left,
                                       uint64_t rot_seed_right,
                                       bool row_contig_ring,
                                       uint8_t *out_data,
                                       size_t out_data_cap,
                                       uint8_t *out_scales,
                                       sioq_slab_desc_t *out_slabs,
                                       sioq_trellis_stats_t *out_stats) {
    if (!W || !slab_rates_q4 || !slab_codebooks || !out_data || !out_scales || !out_slabs ||
        rows == 0u || cols == 0u || (rows & 127u) != 0u || (cols & 127u) != 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (state_bits != 12u && state_bits != 16u) return SIOQ_ERR_UNSUPPORTED;
    if (scale_mode != SIOQ_SCALE_TILE128_FP16 &&
        scale_mode != SIOQ_SCALE_TRELLIS_G128_F16 &&
        scale_mode != SIOQ_SCALE_TRELLIS_ROW_U4_G128) {
        return SIOQ_ERR_UNSUPPORTED;
    }
    const size_t total_data = sioq_slab_trellis_total_data_bytes(rows, cols, slab_rates_q4);
    if (total_data == 0u) return SIOQ_ERR_UNSUPPORTED;
    if (total_data > out_data_cap) return SIOQ_ERR_INVALID_ARG;

    const uint32_t num_slabs = rows >> 7u;
    const uint32_t nb = cols >> 7u;
    for (uint32_t s = 0u; s < num_slabs; ++s) {
        if (!sioq_codebook_is_trellis((uint32_t)slab_codebooks[s])) return SIOQ_ERR_UNSUPPORTED;
    }

    float *W_rot = (float *)malloc((size_t)rows * cols * sizeof(float));
    const uint32_t n_states = 1u << state_bits;
    float *lut = (float *)malloc((size_t)n_states * sizeof(float));
    if (!W_rot || !lut) {
        free(W_rot); free(lut);
        return SIOQ_ERR_OOM;
    }
    memcpy(W_rot, W, (size_t)rows * cols * sizeof(float));
    sioq_status_t st = apply_matrix_rot_ex(W_rot, rows, cols, rot_mode, rot_in_log2, rot_out_log2,
                                           rot_seed_left, rot_seed_right, true);
    if (st != SIOQ_OK) {
        free(W_rot); free(lut);
        return st;
    }

    const size_t sub_row_bytes = (nb + 1u) >> 1u;
    uint16_t *out_f16 = (uint16_t *)out_scales;
    uint8_t  *out_u4  = out_scales + (size_t)rows * sizeof(uint16_t);
    if (scale_mode == SIOQ_SCALE_TRELLIS_ROW_U4_G128) {
        memset(out_u4, 0, (size_t)rows * sub_row_bytes);
    }

    uint64_t rel_off = 0ULL;
    double sig_e = 0.0, err_e = 0.0;
    uint32_t closed_cnt = 0u, total_cnt = 0u;
    uint32_t lane_words[32u * 20u];
    uint32_t striped_sg[32u * 20u];
    float dec128[128];

    for (uint32_t s = 0u; s < num_slabs; ++s) {
        const sioq_rate_q4_t rate_q4 = (sioq_rate_q4_t)slab_rates_q4[s];
        const sioq_codebook_t cb     = (sioq_codebook_t)slab_codebooks[s];
        const uint32_t nw            = (uint32_t)rate_q4;
        const size_t sg_bytes        = sioq_ring128_group_bytes(rate_q4);
        const uint32_t slab_bytes    = (uint32_t)(4ULL * (uint64_t)nb * (uint64_t)sg_bytes);

        if (state_bits == 12u) sioq_codebook_fill_lut12(cb, lut);
        else                   sioq_codebook_fill_lut16(cb, lut);

        double cb_sq = 0.0;
        uint32_t cb_cnt = 0u;
        for (uint32_t i = 0u; i < n_states; i += 16u) {
            cb_sq += (double)lut[i] * (double)lut[i];
            cb_cnt++;
        }
        const float cb_rms = (cb_cnt > 0u && cb_sq > 0.0) ? (float)sqrt(cb_sq / (double)cb_cnt) : 1.0f;

        sioq_trellis_cfg_t tcfg;
        memset(&tcfg, 0, sizeof(tcfg));
        tcfg.rate_q4 = rate_q4;
        tcfg.state_bits = state_bits;
        tcfg.codebook = cb;
        tcfg.open_chain = false;
        tcfg.max_closures = 3u;

        const uint32_t r0 = s * 128u;
        uint8_t *slab_dst = out_data + rel_off;

        /* Precompute scales for this 128-row slab */
        float *blk_sc = (float *)malloc((size_t)(128u * nb) * sizeof(float));
        if (!blk_sc) {
            free(W_rot); free(lut);
            return SIOQ_ERR_OOM;
        }
        if (scale_mode == SIOQ_SCALE_TILE128_FP16) {
            for (uint32_t kb = 0u; kb < nb; ++kb) {
                double ss = 0.0;
                for (uint32_t lr = 0u; lr < 128u; ++lr) {
                    const float *w128 = W_rot + (size_t)(r0 + lr) * cols + (size_t)kb * 128u;
                    for (uint32_t j = 0u; j < 128u; ++j) ss += (double)w128[j] * (double)w128[j];
                }
                const float raw_sc = (float)sqrt(ss / (128.0 * 128.0)) / cb_rms;
                const uint16_t th = sioq_f32_to_f16(raw_sc);
                const float tsc = sioq_f16_to_f32(th);
                out_f16[(size_t)s * nb + kb] = th;
                for (uint32_t lr = 0u; lr < 128u; ++lr) blk_sc[(size_t)lr * nb + kb] = tsc;
            }
        } else {
            for (uint32_t lr = 0u; lr < 128u; ++lr) {
                const uint32_t r = r0 + lr;
                float max_b = 0.0f;
                for (uint32_t kb = 0u; kb < nb; ++kb) {
                    const float *w128 = W_rot + (size_t)r * cols + (size_t)kb * 128u;
                    double ss = 0.0;
                    for (uint32_t j = 0u; j < 128u; ++j) ss += (double)w128[j] * (double)w128[j];
                    const float sc = (float)sqrt(ss / 128.0) / cb_rms;
                    blk_sc[(size_t)lr * nb + kb] = sc;
                    if (sc > max_b) max_b = sc;
                }
                if (scale_mode == SIOQ_SCALE_TRELLIS_G128_F16) {
                    for (uint32_t kb = 0u; kb < nb; ++kb) {
                        const uint16_t h = sioq_f32_to_f16(blk_sc[(size_t)lr * nb + kb]);
                        out_f16[(size_t)r * nb + kb] = h;
                        blk_sc[(size_t)lr * nb + kb] = sioq_f16_to_f32(h);
                    }
                } else {
                    const uint16_t sup_h = sioq_f32_to_f16(max_b);
                    const float sup = sioq_f16_to_f32(sup_h);
                    out_f16[r] = sup_h;
                    uint8_t *u4_row = out_u4 + (size_t)r * sub_row_bytes;
                    for (uint32_t kb = 0u; kb < nb; ++kb) {
                        int m = (sup > 1e-12f) ? (int)rintf(16.0f * blk_sc[(size_t)lr * nb + kb] / sup) : 1;
                        if (m < 1) m = 1;
                        if (m > 16) m = 16;
                        const uint8_t nib = (uint8_t)(m - 1);
                        if (kb & 1u) u4_row[kb >> 1u] |= (uint8_t)(nib << 4u);
                        else         u4_row[kb >> 1u] |= nib;
                        blk_sc[(size_t)lr * nb + kb] = sup * ((float)m * 0.0625f);
                    }
                }
            }
        }

        for (uint32_t sg = 0u; sg < 4u; ++sg) {
            for (uint32_t kb = 0u; kb < nb; ++kb) {
                for (uint32_t lane = 0u; lane < 32u; ++lane) {
                    const uint32_t lr = sg * 32u + lane;
                    const uint32_t r = r0 + lr;
                    const float *w128 = W_rot + (size_t)r * cols + (size_t)kb * 128u;
                    float sc = blk_sc[(size_t)lr * nb + kb];
                    uint16_t seed = 0u;
                    bool closed = false;
                    uint32_t *dst_w = lane_words + (size_t)lane * nw;
                    st = sioq_trellis_encode_128(w128, &tcfg, lut, sc, dst_w, &seed, &closed);
                    if (st != SIOQ_OK) {
                        free(blk_sc); free(W_rot); free(lut);
                        return st;
                    }
                    if (closed) closed_cnt++;
                    total_cnt++;
                    if (sc > 0.0f) {
                        sioq_trellis_decode_128(dst_w, seed, &tcfg, lut, sc, dec128);
                        for (uint32_t j = 0u; j < 128u; ++j) {
                            const double d = (double)w128[j] - (double)dec128[j];
                            sig_e += (double)w128[j] * (double)w128[j];
                            err_e += d * d;
                        }
                    } else {
                        for (uint32_t j = 0u; j < 128u; ++j) sig_e += (double)w128[j] * (double)w128[j];
                    }
                    if (row_contig_ring) {
                        memcpy(slab_dst + ((size_t)lr * nb + kb) * (size_t)nw * sizeof(uint32_t),
                               dst_w, (size_t)nw * sizeof(uint32_t));
                    }
                }
                if (!row_contig_ring) {
                    sioq_stripe_pack_32x128(lane_words, rate_q4, striped_sg);
                    memcpy(slab_dst + ((size_t)sg * nb + kb) * sg_bytes, striped_sg, sg_bytes);
                }
            }
        }
        free(blk_sc);

        out_slabs[s].rate_q4 = (uint16_t)rate_q4;
        out_slabs[s].codebook = (uint16_t)cb;
        out_slabs[s].data_bytes = slab_bytes;
        out_slabs[s].data_rel_off = rel_off;
        rel_off += (uint64_t)slab_bytes;
    }

    if (out_stats) {
        const size_t n_el = (size_t)rows * cols;
        out_stats->mse = err_e / (double)n_el;
        out_stats->snr_db = (err_e > 1e-30 && sig_e > 0.0) ? 10.0 * log10(sig_e / err_e) : 99.0;
        out_stats->scale = 1.0f;
        out_stats->closed_rings = closed_cnt;
        out_stats->total_rings = total_cnt;
    }

    free(W_rot); free(lut);
    return SIOQ_OK;
}

sioq_status_t sioq_slab_trellis_decode(const uint8_t *data,
                                       size_t data_bytes,
                                       const uint8_t *scales,
                                       const sioq_slab_desc_t *slabs,
                                       uint32_t num_slabs,
                                       uint32_t rows, uint32_t cols,
                                       uint16_t state_bits,
                                       sioq_scale_mode_t scale_mode,
                                       sioq_rotation_t rot_mode,
                                       uint8_t rot_in_log2,
                                       uint8_t rot_out_log2,
                                       uint64_t rot_seed_left,
                                       uint64_t rot_seed_right,
                                       bool row_contig_ring,
                                       float *out_W) {
    if (!data || !scales || !slabs || !out_W) return SIOQ_ERR_INVALID_ARG;
    if (state_bits != 12u && state_bits != 16u) return SIOQ_ERR_UNSUPPORTED;
    if (scale_mode != SIOQ_SCALE_TILE128_FP16 &&
        scale_mode != SIOQ_SCALE_TRELLIS_G128_F16 &&
        scale_mode != SIOQ_SCALE_TRELLIS_ROW_U4_G128) {
        return SIOQ_ERR_UNSUPPORTED;
    }
    sioq_status_t vst = sioq_slab_trellis_validate(slabs, num_slabs, rows, cols, (uint64_t)data_bytes);
    if (vst != SIOQ_OK) return vst;

    const uint32_t nb = cols >> 7u;
    const size_t sub_row_bytes = (nb + 1u) >> 1u;
    const uint32_t n_states = 1u << state_bits;
    float *lut = (float *)malloc((size_t)n_states * sizeof(float));
    if (!lut) return SIOQ_ERR_OOM;

    const uint16_t *in_f16 = (const uint16_t *)scales;
    const uint8_t  *in_u4  = scales + (size_t)rows * sizeof(uint16_t);
    uint32_t lane_words[32u * 20u];
    uint32_t striped_sg[32u * 20u];
    uint32_t rw[20u];

    for (uint32_t s = 0u; s < num_slabs; ++s) {
        sioq_slab_desc_t sd;
        memcpy(&sd, &slabs[s], sizeof(sd));
        const sioq_rate_q4_t rate_q4 = (sioq_rate_q4_t)sd.rate_q4;
        const sioq_codebook_t cb     = (sioq_codebook_t)sd.codebook;
        const uint32_t nw            = (uint32_t)rate_q4;
        const size_t sg_bytes        = sioq_ring128_group_bytes(rate_q4);

        if (state_bits == 12u) sioq_codebook_fill_lut12(cb, lut);
        else                   sioq_codebook_fill_lut16(cb, lut);

        sioq_trellis_cfg_t tcfg;
        memset(&tcfg, 0, sizeof(tcfg));
        tcfg.rate_q4 = rate_q4;
        tcfg.state_bits = state_bits;
        tcfg.codebook = cb;
        tcfg.open_chain = false;

        const uint32_t r0 = s * 128u;
        const uint8_t *slab_src = data + sd.data_rel_off;

        if (row_contig_ring) {
            for (uint32_t lr = 0u; lr < 128u; ++lr) {
                const uint32_t r = r0 + lr;
                for (uint32_t kb = 0u; kb < nb; ++kb) {
                    float sc = 0.0f;
                    if (scale_mode == SIOQ_SCALE_TILE128_FP16) {
                        sc = sioq_f16_to_f32(in_f16[(size_t)s * nb + kb]);
                    } else if (scale_mode == SIOQ_SCALE_TRELLIS_G128_F16) {
                        sc = sioq_f16_to_f32(in_f16[(size_t)r * nb + kb]);
                    } else {
                        const float sup = sioq_f16_to_f32(in_f16[r]);
                        const uint8_t by = in_u4[(size_t)r * sub_row_bytes + (kb >> 1u)];
                        const uint32_t nib = (kb & 1u) ? (by >> 4u) : (by & 0x0Fu);
                        sc = sup * ((float)(nib + 1u) * 0.0625f);
                    }
                    memcpy(rw, slab_src + ((size_t)lr * nb + kb) * (size_t)nw * sizeof(uint32_t),
                           (size_t)nw * sizeof(uint32_t));
                    sioq_trellis_decode_128(rw, 0u, &tcfg, lut, sc,
                                            out_W + (size_t)r * cols + (size_t)kb * 128u);
                }
            }
        } else {
            for (uint32_t sg = 0u; sg < 4u; ++sg) {
                for (uint32_t kb = 0u; kb < nb; ++kb) {
                    memcpy(striped_sg, slab_src + ((size_t)sg * nb + kb) * sg_bytes, sg_bytes);
                    sioq_stripe_unpack_32x128(striped_sg, rate_q4, lane_words);
                    for (uint32_t lane = 0u; lane < 32u; ++lane) {
                        const uint32_t r = r0 + sg * 32u + lane;
                        float sc = 0.0f;
                        if (scale_mode == SIOQ_SCALE_TILE128_FP16) {
                            sc = sioq_f16_to_f32(in_f16[(size_t)s * nb + kb]);
                        } else if (scale_mode == SIOQ_SCALE_TRELLIS_G128_F16) {
                            sc = sioq_f16_to_f32(in_f16[(size_t)r * nb + kb]);
                        } else {
                            const float sup = sioq_f16_to_f32(in_f16[r]);
                            const uint8_t by = in_u4[(size_t)r * sub_row_bytes + (kb >> 1u)];
                            const uint32_t nib = (kb & 1u) ? (by >> 4u) : (by & 0x0Fu);
                            sc = sup * ((float)(nib + 1u) * 0.0625f);
                        }
                        sioq_trellis_decode_128(lane_words + (size_t)lane * nw, 0u, &tcfg, lut, sc,
                                                out_W + (size_t)r * cols + (size_t)kb * 128u);
                    }
                }
            }
        }
    }

    free(lut);
    return apply_matrix_rot_ex(out_W, rows, cols, rot_mode, rot_in_log2, rot_out_log2,
                               rot_seed_left, rot_seed_right, false);
}

/* =========================================================================
 * P5 Offline Packer Upgrades:
 *   1. Symmetric INT8-g32 Dense Trunk Codec (SIOQ_TIER_HI8 + SIOQ_SCALE_G32_FP16_A8)
 *   2. Lossless C12 12.25-bit BF16 Packing (0-ULP bit-exact, -23.4% bytes)
 *   3. NVFP4 8-Candidate 1.0-1.5x Scale Search + FP64 imatrix-ALS
 *   4. CPT/POP25 Trellis G128 8-Candidate Scale Search + FP64 imatrix-ALS
 * ========================================================================= */

static inline uint8_t p5_f32_to_e4m3fn(float x) {
    if (!isfinite(x) || x == 0.0f) return 0u;
    const uint8_t sgn = (x < 0.0f) ? 0x80u : 0x00u;
    const float ax = fabsf(x);
    if (ax >= 448.0f) return (uint8_t)(sgn | 0x7Eu);
    if (ax < 0.015625f) { /* < 2^-6 */
        int m = (int)rintf(ax * 512.0f);
        if (m <= 0) return 0u;
        if (m >= 8) return (uint8_t)(sgn | (1u << 3u));
        return (uint8_t)(sgn | (uint8_t)m);
    }
    int exp = 0;
    float mant = frexpf(ax, &exp); /* ax = mant * 2^exp, mant in [0.5, 1.0) */
    int e = exp - 1;
    int m = (int)rintf((mant * 2.0f - 1.0f) * 8.0f);
    if (m >= 8) { m = 0; e += 1; }
    int biased = e + 7;
    if (biased >= 15 && m >= 7) return (uint8_t)(sgn | 0x7Eu);
    if (biased > 15) return (uint8_t)(sgn | 0x7Eu);
    if (biased <= 0) return (uint8_t)(sgn | (uint8_t)(m > 0 ? m : 1));
    return (uint8_t)(sgn | ((uint8_t)biased << 3u) | ((uint8_t)m & 7u));
}

static inline float p5_e4m3fn_to_f32(uint8_t b) {
    const float sgn = (b & 0x80u) ? -1.0f : 1.0f;
    const uint32_t e = (b >> 3u) & 0x0Fu;
    const uint32_t m = b & 0x07u;
    if (e == 0u) return sgn * ((float)m * (1.0f / 512.0f));
    if (e == 15u && m == 7u) return 0.0f;
    return sgn * ldexpf(1.0f + (float)m * 0.125f, (int)e - 7);
}

sioq_status_t sioq_int8_g32_encode(const float  *W,
                                   const double *imatrix_diag,
                                   uint32_t      rows,
                                   uint32_t      cols,
                                   uint32_t      scale_search_cands,
                                   uint32_t      als_iters,
                                   int8_t       *out_codes,
                                   uint16_t     *out_scales_f16) {
    if (!W || !out_codes || !out_scales_f16 || rows == 0u || cols == 0u || (cols & 31u) != 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (cols > SIOQ_INT8_K_MAX) {
        return SIOQ_ERR_OVERFLOW;
    }
    sioq_status_t vst = sioq_validate_finite_f32(W, (size_t)rows * (size_t)cols);
    if (vst != SIOQ_OK) return vst;
    if (imatrix_diag) {
        for (uint32_t c = 0u; c < cols; ++c) {
            if (!isfinite(imatrix_diag[c]) || imatrix_diag[c] < 0.0) {
                return SIOQ_ERR_INVALID_ARG;
            }
        }
    }

    const uint32_t n_grp = cols >> 5u;
    const uint32_t n_cands = (scale_search_cands == 0u) ? 1u : (scale_search_cands > 16u ? 16u : scale_search_cands);
    const uint32_t n_als = (als_iters > 16u) ? 16u : als_iters;

    for (uint32_t r = 0u; r < rows; ++r) {
        const float *w_row = W + (size_t)r * cols;
        int8_t *q_row = out_codes + (size_t)r * cols;
        uint16_t *s_row = out_scales_f16 + (size_t)r * n_grp;

        for (uint32_t g = 0u; g < n_grp; ++g) {
            const uint32_t k0 = g << 5u;
            const float *wg = w_row + k0;
            const double *dg = imatrix_diag ? (imatrix_diag + k0) : NULL;

            double amax = 0.0;
            for (uint32_t i = 0u; i < 32u; ++i) {
                const double a = fabs((double)wg[i]);
                if (a > amax) amax = a;
            }
            if (amax <= 0.0) {
                s_row[g] = 0u;
                memset(q_row + k0, 0, 32u);
                continue;
            }

            /* Symmetric INT8 [-127..+127]: nominal scale = amax / 127.0 (never 128 mismatch) */
            const double base_sc = amax / 127.0;
            uint16_t best_sf16 = 0u;
            sioq_status_t sst = sioq_encode_scale_f16((float)base_sc, &best_sf16);
            if (sst != SIOQ_OK) return sst;
            double best_err = 1e300;
            int8_t best_q[32];
            memset(best_q, 0, sizeof(best_q));

            /* Candidate scale search: inv_scale multiplier m in [1.0, 1.5] (clipping factor 1/m) */
            for (uint32_t ci = 0u; ci < n_cands; ++ci) {
                const double m = (n_cands == 1u)
                    ? 1.0
                    : (1.0 + 0.5 * ((double)ci / (double)(n_cands - 1u)));
                uint16_t cand_h = 0u;
                if (sioq_encode_scale_f16((float)(base_sc / m), &cand_h) != SIOQ_OK || cand_h == 0u) {
                    continue;
                }
                const double sc = (double)sioq_f16_to_f32(cand_h);
                if (!(sc > 0.0) || !isfinite(sc)) continue;

                double err = 0.0;
                int8_t cand_q[32];
                for (uint32_t i = 0u; i < 32u; ++i) {
                    const int32_t qv = sioq_rne_clamp_i32((float)((double)wg[i] / sc), -127, 127);
                    cand_q[i] = (int8_t)qv;
                    const double diff = (double)wg[i] - sc * (double)qv;
                    const double hw = dg ? dg[i] : 1.0;
                    err += hw * diff * diff;
                }
                if (err < best_err) {
                    best_err = err;
                    best_sf16 = cand_h;
                    memcpy(best_q, cand_q, 32u);
                }
            }

            /* FP64 imatrix-ALS alternating least-squares refinement (monotone rollback) */
            for (uint32_t it = 0u; it < n_als; ++it) {
                double num = 0.0, den = 0.0;
                for (uint32_t i = 0u; i < 32u; ++i) {
                    const double hw = dg ? dg[i] : 1.0;
                    const double qd = (double)best_q[i];
                    num += hw * (double)wg[i] * qd;
                    den += hw * qd * qd;
                }
                if (!(den > 1e-30) || !(num > 0.0)) break;
                uint16_t new_h = 0u;
                if (sioq_encode_scale_f16((float)(num / den), &new_h) != SIOQ_OK || new_h == 0u) {
                    break;
                }
                const double sc = (double)sioq_f16_to_f32(new_h);
                double err = 0.0;
                int8_t cand_q[32];
                for (uint32_t i = 0u; i < 32u; ++i) {
                    const int32_t qv = sioq_rne_clamp_i32((float)((double)wg[i] / sc), -127, 127);
                    cand_q[i] = (int8_t)qv;
                    const double diff = (double)wg[i] - sc * (double)qv;
                    const double hw = dg ? dg[i] : 1.0;
                    err += hw * diff * diff;
                }
                if (err < best_err - 1e-24) {
                    best_err = err;
                    best_sf16 = new_h;
                    memcpy(best_q, cand_q, 32u);
                } else {
                    break;
                }
            }

            s_row[g] = best_sf16;
            memcpy(q_row + k0, best_q, 32u);
        }
    }
    return SIOQ_OK;
}

sioq_status_t sioq_int8_g32_decode(const int8_t   *codes,
                                   const uint16_t *scales_f16,
                                   uint32_t        rows,
                                   uint32_t        cols,
                                   float          *out_W) {
    if (!codes || !scales_f16 || !out_W || rows == 0u || cols == 0u || (cols & 31u) != 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    const uint32_t n_grp = cols >> 5u;
    for (uint32_t r = 0u; r < rows; ++r) {
        const int8_t *q_row = codes + (size_t)r * cols;
        const uint16_t *s_row = scales_f16 + (size_t)r * n_grp;
        float *w_row = out_W + (size_t)r * cols;
        for (uint32_t g = 0u; g < n_grp; ++g) {
            const float sc = sioq_f16_to_f32(s_row[g]);
            if (!isfinite(sc) || sc < 0.0f) return SIOQ_ERR_INVALID_ARG;
            const uint32_t k0 = g << 5u;
            for (uint32_t i = 0u; i < 32u; ++i) {
                w_row[k0 + i] = (float)q_row[k0 + i] * sc;
            }
        }
    }
    return SIOQ_OK;
}

/* ---------------- Lossless C12 12.25-bit BF16 Packing (gufo #2002) ----------------
 * Format:
 *   [0..3]   uint32_t magic = SIOQ_BF16_C12_MAGIC ("SC12" LE)
 *   [4..5]   uint16_t version = 1
 *   [6..7]   uint16_t flags = 0
 *   [8..15]  uint64_t n_elems
 *   [16 .. 16 + n_blocks - 1]                  uint8_t base_exp[n_blocks]
 *   [.. + n_blocks * 16]                       uint8_t delta4[n_blocks * 16] (4b per elem)
 *   [.. + n_elems]                             uint8_t sign_mant[n_elems] (bit7=sign, bits6..0=mant)
 *   [.. + 4]                                   uint32_t esc_count
 *   [.. + esc_count]                           uint8_t esc_exps[esc_count]
 *
 * Nibble encoding for element exponent `exp`:
 *   - 0..13 : exp = base_exp - nibble (covers 14 consecutive exponents = 2^13 dynamic range)
 *   - 14    : exp = 0 (exact +/-0.0 and BF16 subnormals with 0 escape bytes!)
 *   - 15    : exact 8-bit escape exponent read sequentially from esc_exps[]
 * Bit-exact 0-ULP roundtrip for EVERY uint16_t in [0x0000..0xFFFF].
 * ---------------------------------------------------------------------------------- */

size_t sioq_bf16_c12_max_bytes(size_t n_elems) {
    if (n_elems == 0u) return 20u;
    const size_t n_blocks = (n_elems + 31u) / 32u;
    return 16u + n_blocks + (n_blocks * 16u) + n_elems + 4u + n_elems;
}

sioq_status_t sioq_bf16_c12_encode(const uint16_t *bf16_in,
                                   size_t          n_elems,
                                   uint8_t        *out_blob,
                                   size_t          out_cap,
                                   size_t         *out_bytes) {
    if (!bf16_in || !out_blob || !out_bytes || n_elems == 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    const size_t n_blocks = (n_elems + 31u) / 32u;
    const size_t fixed_prefix = 16u + n_blocks + (n_blocks * 16u) + n_elems + 4u;
    if (out_cap < fixed_prefix) {
        return SIOQ_ERR_OVERFLOW;
    }

    const uint32_t magic = SIOQ_BF16_C12_MAGIC;
    const uint16_t version = 1u;
    const uint16_t flags = 0u;
    const uint64_t ne64 = (uint64_t)n_elems;
    memcpy(out_blob + 0u, &magic, 4u);
    memcpy(out_blob + 4u, &version, 2u);
    memcpy(out_blob + 6u, &flags, 2u);
    memcpy(out_blob + 8u, &ne64, 8u);

    uint8_t *base_exps = out_blob + 16u;
    uint8_t *delta4    = base_exps + n_blocks;
    uint8_t *sign_mant = delta4 + n_blocks * 16u;
    uint8_t *esc_cnt_p = sign_mant + n_elems;
    uint8_t *esc_buf   = esc_cnt_p + 4u;
    const size_t esc_cap = out_cap - fixed_prefix;

    size_t esc_pos = 0u;
    for (size_t b = 0u; b < n_blocks; ++b) {
        const size_t i0 = b * 32u;
        const size_t lim = (i0 + 32u <= n_elems) ? 32u : (n_elems - i0);

        /* Choose base_exp = max finite non-zero exponent (1..254) so Inf/NaN doesn't spoil the block */
        uint8_t max_e = 0u;
        for (size_t i = 0u; i < lim; ++i) {
            const uint8_t e = (uint8_t)((bf16_in[i0 + i] >> 7u) & 0xFFu);
            if (e > max_e && e < 255u) max_e = e;
        }
        base_exps[b] = max_e;

        uint8_t *d4_blk = delta4 + b * 16u;
        memset(d4_blk, 0, 16u);
        for (size_t i = 0u; i < lim; ++i) {
            const uint16_t w = bf16_in[i0 + i];
            const uint8_t e = (uint8_t)((w >> 7u) & 0xFFu);
            sign_mant[i0 + i] = (uint8_t)(((w >> 8u) & 0x80u) | (w & 0x7Fu));

            uint8_t nib;
            if (e == 0u) {
                nib = 14u;
            } else if (e <= max_e && (uint32_t)(max_e - e) <= 13u) {
                nib = (uint8_t)(max_e - e);
            } else {
                nib = 15u;
                if (esc_pos >= esc_cap) return SIOQ_ERR_OVERFLOW;
                esc_buf[esc_pos++] = e;
            }
            if (i & 1u) d4_blk[i >> 1u] |= (uint8_t)(nib << 4u);
            else        d4_blk[i >> 1u] |= nib;
        }
    }

    const uint32_t esc_u32 = (uint32_t)esc_pos;
    memcpy(esc_cnt_p, &esc_u32, 4u);
    *out_bytes = fixed_prefix + esc_pos;
    return SIOQ_OK;
}

sioq_status_t sioq_bf16_c12_decode(const uint8_t  *blob,
                                   size_t          blob_bytes,
                                   size_t          n_elems,
                                   uint16_t       *out_bf16) {
    if (!blob || !out_bf16 || n_elems == 0u || blob_bytes < 20u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    uint32_t magic = 0u;
    uint16_t version = 0u;
    uint16_t flags = 0u;
    uint64_t ne64 = 0ULL;
    memcpy(&magic, blob + 0u, 4u);
    memcpy(&version, blob + 4u, 2u);
    memcpy(&flags, blob + 6u, 2u);
    memcpy(&ne64, blob + 8u, 8u);
    if (magic != SIOQ_BF16_C12_MAGIC || version != 1u || flags != 0u || (size_t)ne64 != n_elems) {
        return SIOQ_ERR_BAD_MAGIC;
    }

    const size_t n_blocks = (n_elems + 31u) / 32u;
    const size_t fixed_prefix = 16u + n_blocks + (n_blocks * 16u) + n_elems + 4u;
    if (blob_bytes < fixed_prefix) {
        return SIOQ_ERR_INVALID_ARG;
    }

    const uint8_t *base_exps = blob + 16u;
    const uint8_t *delta4    = base_exps + n_blocks;
    const uint8_t *sign_mant = delta4 + n_blocks * 16u;
    const uint8_t *esc_cnt_p = sign_mant + n_elems;
    const uint8_t *esc_buf   = esc_cnt_p + 4u;

    uint32_t esc_count = 0u;
    memcpy(&esc_count, esc_cnt_p, 4u);
    if (fixed_prefix + (size_t)esc_count > blob_bytes) {
        return SIOQ_ERR_INVALID_ARG;
    }

    size_t esc_pos = 0u;
    for (size_t b = 0u; b < n_blocks; ++b) {
        const size_t i0 = b * 32u;
        const size_t lim = (i0 + 32u <= n_elems) ? 32u : (n_elems - i0);
        const uint8_t max_e = base_exps[b];
        const uint8_t *d4_blk = delta4 + b * 16u;

        for (size_t i = 0u; i < lim; ++i) {
            const uint8_t byte_d = d4_blk[i >> 1u];
            const uint8_t nib = (i & 1u) ? (byte_d >> 4u) : (byte_d & 0x0Fu);
            uint8_t exp;
            if (nib <= 13u) {
                exp = (uint8_t)(max_e - nib);
            } else if (nib == 14u) {
                exp = 0u;
            } else {
                if (esc_pos >= (size_t)esc_count) return SIOQ_ERR_INVALID_ARG;
                exp = esc_buf[esc_pos++];
            }
            const uint8_t sm = sign_mant[i0 + i];
            out_bf16[i0 + i] = (uint16_t)((((uint16_t)(sm & 0x80u)) << 8u) |
                                          ((uint16_t)exp << 7u) |
                                          (uint16_t)(sm & 0x7Fu));
        }
    }
    if (esc_pos != (size_t)esc_count) {
        return SIOQ_ERR_INVALID_ARG;
    }
    return SIOQ_OK;
}

/* ---------------- NVFP4 8-Cand Scale Search (1.0-1.5x) + FP64 imatrix-ALS ---------------- */

sioq_status_t sioq_nvfp4_imatrix_als_encode(const float  *W,
                                            const double *imatrix_diag,
                                            uint32_t      rows,
                                            uint32_t      cols,
                                            uint32_t      scale_search_cands,
                                            uint32_t      als_iters,
                                            uint8_t      *out_codes,
                                            uint8_t      *out_scales_e4m3,
                                            float        *out_tensor_scale) {
    if (!W || !out_codes || !out_scales_e4m3 || !out_tensor_scale ||
        rows == 0u || cols == 0u || (cols & 15u) != 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    sioq_status_t vst = sioq_validate_finite_f32(W, (size_t)rows * (size_t)cols);
    if (vst != SIOQ_OK) return vst;
    if (imatrix_diag) {
        for (uint32_t c = 0u; c < cols; ++c) {
            if (!isfinite(imatrix_diag[c]) || imatrix_diag[c] < 0.0) {
                return SIOQ_ERR_INVALID_ARG;
            }
        }
    }

    double global_max = 0.0;
    const size_t n_el = (size_t)rows * cols;
    for (size_t i = 0u; i < n_el; ++i) {
        const double a = fabs((double)W[i]);
        if (a > global_max) global_max = a;
    }
    float t_scale = (global_max > 0.0) ? (float)(global_max / (6.0 * 256.0)) : 1.0f;
    if (t_scale < 1e-12f) t_scale = 1.0f;
    *out_tensor_scale = t_scale;

    const uint32_t n_blk = cols >> 4u;
    const uint32_t n_cands = (scale_search_cands == 0u) ? 1u : (scale_search_cands > 16u ? 16u : scale_search_cands);
    const uint32_t n_als = (als_iters > 16u) ? 16u : als_iters;

    for (uint32_t r = 0u; r < rows; ++r) {
        const float *w_row = W + (size_t)r * cols;
        uint8_t *c_row = out_codes + (size_t)r * (cols >> 1u);
        uint8_t *s_row = out_scales_e4m3 + (size_t)r * n_blk;

        for (uint32_t b = 0u; b < n_blk; ++b) {
            const uint32_t k0 = b << 4u;
            const float *wb = w_row + k0;
            const double *db = imatrix_diag ? (imatrix_diag + k0) : NULL;

            double bmax = 0.0;
            for (uint32_t i = 0u; i < 16u; ++i) {
                const double a = fabs((double)wb[i]);
                if (a > bmax) bmax = a;
            }
            if (bmax <= 0.0) {
                s_row[b] = 0u;
                memset(c_row + (size_t)b * 8u, 0, 8u);
                continue;
            }

            const double base_sc = bmax / 6.0;
            uint8_t best_sc_b = p5_f32_to_e4m3fn((float)(base_sc / (double)t_scale));
            double best_err = 1e300;
            uint8_t best_q[16];
            memset(best_q, 0, sizeof(best_q));

            /* 8-candidate scale search spanning 1.0x..1.5x inv_scale (ling-32-flash-spark 025cdbe) */
            for (uint32_t ci = 0u; ci < n_cands; ++ci) {
                const double m = (n_cands == 1u)
                    ? 1.0
                    : (1.0 + 0.5 * ((double)ci / (double)(n_cands - 1u)));
                const uint8_t cand_b = p5_f32_to_e4m3fn((float)((base_sc / m) / (double)t_scale));
                const double sc_eff = (double)p5_e4m3fn_to_f32(cand_b) * (double)t_scale;
                if (!(sc_eff > 0.0)) continue;

                double err = 0.0;
                uint8_t cand_q[16];
                for (uint32_t i = 0u; i < 16u; ++i) {
                    const uint8_t qn = f32_to_e2m1_code((float)((double)wb[i] / sc_eff));
                    cand_q[i] = qn;
                    const double qv = (double)e2m1_code_to_f32(qn);
                    const double diff = (double)wb[i] - sc_eff * qv;
                    const double hw = db ? db[i] : 1.0;
                    err += hw * diff * diff;
                }
                if (err < best_err) {
                    best_err = err;
                    best_sc_b = cand_b;
                    memcpy(best_q, cand_q, 16u);
                }
            }

            /* FP64 imatrix-ALS refinement (warpgrid #117): alternate exact FP64 LS scale & E2M1 codes */
            for (uint32_t it = 0u; it < n_als; ++it) {
                double num = 0.0, den = 0.0;
                for (uint32_t i = 0u; i < 16u; ++i) {
                    const double hw = db ? db[i] : 1.0;
                    const double qv = (double)e2m1_code_to_f32(best_q[i]);
                    num += hw * (double)wb[i] * qv;
                    den += hw * qv * qv;
                }
                if (!(den > 1e-30) || !(num > 0.0)) break;
                const uint8_t new_b = p5_f32_to_e4m3fn((float)((num / den) / (double)t_scale));
                const double sc_eff = (double)p5_e4m3fn_to_f32(new_b) * (double)t_scale;
                if (!(sc_eff > 0.0)) break;

                double err = 0.0;
                uint8_t cand_q[16];
                for (uint32_t i = 0u; i < 16u; ++i) {
                    const uint8_t qn = f32_to_e2m1_code((float)((double)wb[i] / sc_eff));
                    cand_q[i] = qn;
                    const double qv = (double)e2m1_code_to_f32(qn);
                    const double diff = (double)wb[i] - sc_eff * qv;
                    const double hw = db ? db[i] : 1.0;
                    err += hw * diff * diff;
                }
                if (err < best_err - 1e-24) {
                    best_err = err;
                    best_sc_b = new_b;
                    memcpy(best_q, cand_q, 16u);
                } else {
                    break;
                }
            }

            s_row[b] = best_sc_b;
            uint8_t *dst_c = c_row + (size_t)b * 8u;
            for (uint32_t i = 0u; i < 8u; ++i) {
                dst_c[i] = (uint8_t)((best_q[2u * i] & 0x0Fu) | ((best_q[2u * i + 1u] & 0x0Fu) << 4u));
            }
        }
    }
    return SIOQ_OK;
}

/* ---------------- CPT/POP25 Trellis G128 8-Cand Scale Search + FP64 imatrix-ALS ---------------- */

sioq_status_t sioq_trellis_encode_matrix_g128_als(const float *W,
                                                  const double *imatrix_diag,
                                                  uint32_t rows, uint32_t cols,
                                                  const sioq_trellis_cfg_t *cfg,
                                                  sioq_scale_mode_t scale_mode,
                                                  sioq_rotation_t rot_mode,
                                                  uint64_t rot_seed_left,
                                                  uint64_t rot_seed_right,
                                                  uint32_t scale_search_cands,
                                                  uint32_t als_iters,
                                                  bool strict_even_only,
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
    /* Hard Quantization Guardrail: strictly even rate_q4 & never unweighted 1.00 bpw */
    if (strict_even_only) {
        const uint32_t rq = (uint32_t)cfg->rate_q4;
        if ((rq & 1u) != 0u || rq < 4u || rq > 16u) {
            return SIOQ_ERR_INVALID_ARG;
        }
        if (rq == 4u && imatrix_diag == NULL) {
            return SIOQ_ERR_INVALID_ARG;
        }
    }
    sioq_status_t vst = sioq_validate_finite_f32(W, (size_t)rows * (size_t)cols);
    if (vst != SIOQ_OK) return vst;
    if (imatrix_diag) {
        for (uint32_t c = 0u; c < cols; ++c) {
            if (!isfinite(imatrix_diag[c]) || imatrix_diag[c] < 0.0) {
                return SIOQ_ERR_INVALID_ARG;
            }
        }
    }

    const uint32_t nb = cols >> 7u;
    const uint32_t tr_cnt = rows >> 7u;
    const uint32_t nw = (uint32_t)cfg->rate_q4;
    const size_t sg_bytes = sioq_ring128_group_bytes(cfg->rate_q4);
    if (sg_bytes == 0u) return SIOQ_ERR_UNSUPPORTED;
    const uint32_t n_states = 1u << cfg->state_bits;
    const uint32_t n_cands = (scale_search_cands == 0u) ? 1u : (scale_search_cands > 16u ? 16u : scale_search_cands);
    const uint32_t n_als = (als_iters > 8u) ? 8u : als_iters;

    float *lut = (float *)malloc((size_t)n_states * sizeof(float));
    float *W_work = (float *)malloc((size_t)rows * cols * sizeof(float));
    float *h_f32 = imatrix_diag ? (float *)malloc((size_t)cols * sizeof(float)) : NULL;
    double *blk_sc = (double *)malloc((size_t)rows * nb * sizeof(double));
    uint32_t *all_words = (uint32_t *)malloc((size_t)rows * nb * nw * sizeof(uint32_t));
    float *all_dec = (float *)malloc((size_t)rows * cols * sizeof(float));
    if (!lut || !W_work || (imatrix_diag && !h_f32) || !blk_sc || !all_words || !all_dec) {
        free(lut); free(W_work); free(h_f32); free(blk_sc); free(all_words); free(all_dec);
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
    const double cb_rms = (cb_cnt > 0u && cb_sq > 0.0) ? sqrt(cb_sq / (double)cb_cnt) : 1.0;

    memcpy(W_work, W, (size_t)rows * cols * sizeof(float));
    if (rot_mode == SIOQ_ROT_H128) {
        float *sL = (float *)malloc((size_t)rows * sizeof(float));
        float *sR = (float *)malloc((size_t)cols * sizeof(float));
        float *tile = (float *)malloc((size_t)(128u * 128u) * sizeof(float));
        if (!sL || !sR || !tile) {
            free(sL); free(sR); free(tile);
            free(lut); free(W_work); free(h_f32); free(blk_sc); free(all_words); free(all_dec);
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

    const bool use_imatrix = (rot_mode == SIOQ_ROT_NONE && imatrix_diag != NULL);
    if (use_imatrix) {
        for (uint32_t c = 0u; c < cols; ++c) {
            h_f32[c] = (float)imatrix_diag[c];
        }
    }

    const size_t sub_row_bytes = (nb + 1u) >> 1u;
    uint16_t *out_f16 = (uint16_t *)out_scales;
    uint8_t  *out_u4  = out_scales + (size_t)rows * sizeof(uint16_t);
    if (scale_mode == SIOQ_SCALE_TRELLIS_ROW_U4_G128) {
        memset(out_u4, 0, (size_t)rows * sub_row_bytes);
    }

    uint32_t closed_cnt = 0u, total_cnt = 0u;
    double sig_w = 0.0, err_w = 0.0;

    for (uint32_t r = 0u; r < rows; ++r) {
        /* Step 1: Per-block 8-candidate scale search (1.0x..1.5x inv_scale around imatrix-weighted RMS) */
        for (uint32_t kb = 0u; kb < nb; ++kb) {
            const float *w128 = W_work + (size_t)r * cols + (size_t)kb * 128u;
            const double *d128 = use_imatrix ? (imatrix_diag + (size_t)kb * 128u) : NULL;
            const float *h128 = use_imatrix ? (h_f32 + (size_t)kb * 128u) : NULL;

            double num_ss = 0.0, den_ss = 0.0;
            for (uint32_t j = 0u; j < 128u; ++j) {
                const double hw = d128 ? d128[j] : 1.0;
                num_ss += hw * (double)w128[j] * (double)w128[j];
                den_ss += hw;
            }
            const double base_sc = (den_ss > 1e-30 && num_ss > 0.0)
                ? (sqrt(num_ss / den_ss) / cb_rms)
                : 0.0;

            uint32_t *dst_w = all_words + ((size_t)r * nb + kb) * nw;
            float *dst_dec = all_dec + (size_t)r * cols + (size_t)kb * 128u;

            if (!(base_sc > 1e-12)) {
                memset(dst_w, 0, nw * sizeof(uint32_t));
                memset(dst_dec, 0, 128u * sizeof(float));
                blk_sc[(size_t)r * nb + kb] = 0.0;
                total_cnt++;
                closed_cnt++;
                continue;
            }

            double best_err = 1e300;
            double best_sc = base_sc;
            uint32_t best_w[20];
            float best_dec[128];
            bool best_closed = false;
            uint32_t tmp_w[20];
            float tmp_dec[128];
            memset(best_w, 0, sizeof(best_w));
            memset(best_dec, 0, sizeof(best_dec));

            /* Search scale multipliers spanning [1.0..1.5] around nominal scale (ling-32-flash-spark 025cdbe)
             * Note: for Gaussian trellises, optimal step spans both slight expansion and slight clipping;
             * searching m in [1.0, 1.5] mapped symmetrically onto [0.75, 1.35] when n_cands >= 4 or
             * directly [1.0, 1.5] inv-scale ensures coverage of both heavy-tailed and light-tailed blocks. */
            for (uint32_t ci = 0u; ci < n_cands; ++ci) {
                const double m = (n_cands == 1u)
                    ? 1.0
                    : (1.0 + 0.5 * ((double)ci / (double)(n_cands - 1u)));
                /* Evaluate candidate scale = base_sc * (1.20 / m) -> spans [0.80x .. 1.20x] of weighted RMS */
                const double cand_sc = (n_cands == 1u) ? base_sc : (base_sc * (1.20 / m));
                uint16_t seed = 0u;
                bool closed = false;
                sioq_status_t st = h128
                    ? sioq_trellis_encode_128_weighted(w128, h128, cfg, lut, (float)cand_sc, tmp_w, &seed, &closed)
                    : sioq_trellis_encode_128(w128, cfg, lut, (float)cand_sc, tmp_w, &seed, &closed);
                if (st != SIOQ_OK) {
                    free(lut); free(W_work); free(h_f32); free(blk_sc); free(all_words); free(all_dec);
                    return st;
                }
                sioq_trellis_decode_128(tmp_w, seed, cfg, lut, 1.0f, tmp_dec);

                /* Exact FP64 closed-form LS scale refit for this candidate code sequence */
                double num = 0.0, den = 0.0;
                for (uint32_t j = 0u; j < 128u; ++j) {
                    const double hw = d128 ? d128[j] : 1.0;
                    num += hw * (double)w128[j] * (double)tmp_dec[j];
                    den += hw * (double)tmp_dec[j] * (double)tmp_dec[j];
                }
                double eff_sc = (den > 1e-30 && num > 0.0) ? (num / den) : cand_sc;
                if (scale_mode == SIOQ_SCALE_TRELLIS_G128_F16) {
                    eff_sc = (double)sioq_f16_to_f32(sioq_f32_to_f16((float)eff_sc));
                }
                double err = 0.0;
                for (uint32_t j = 0u; j < 128u; ++j) {
                    const double hw = d128 ? d128[j] : 1.0;
                    const double diff = (double)w128[j] - eff_sc * (double)tmp_dec[j];
                    err += hw * diff * diff;
                }
                if (err < best_err) {
                    best_err = err;
                    best_sc = eff_sc;
                    best_closed = closed;
                    memcpy(best_w, tmp_w, nw * sizeof(uint32_t));
                    memcpy(best_dec, tmp_dec, 128u * sizeof(float));
                }
            }

            /* Step 2 (per-block FP64 imatrix-ALS): alternate Viterbi code update & FP64 LS scale */
            for (uint32_t it = 0u; it < n_als; ++it) {
                uint16_t seed = 0u;
                bool closed = false;
                sioq_status_t st = h128
                    ? sioq_trellis_encode_128_weighted(w128, h128, cfg, lut, (float)best_sc, tmp_w, &seed, &closed)
                    : sioq_trellis_encode_128(w128, cfg, lut, (float)best_sc, tmp_w, &seed, &closed);
                if (st != SIOQ_OK) {
                    free(lut); free(W_work); free(h_f32); free(blk_sc); free(all_words); free(all_dec);
                    return st;
                }
                sioq_trellis_decode_128(tmp_w, seed, cfg, lut, 1.0f, tmp_dec);
                double num = 0.0, den = 0.0;
                for (uint32_t j = 0u; j < 128u; ++j) {
                    const double hw = d128 ? d128[j] : 1.0;
                    num += hw * (double)w128[j] * (double)tmp_dec[j];
                    den += hw * (double)tmp_dec[j] * (double)tmp_dec[j];
                }
                double eff_sc = (den > 1e-30 && num > 0.0) ? (num / den) : best_sc;
                if (scale_mode == SIOQ_SCALE_TRELLIS_G128_F16) {
                    eff_sc = (double)sioq_f16_to_f32(sioq_f32_to_f16((float)eff_sc));
                }
                double err = 0.0;
                for (uint32_t j = 0u; j < 128u; ++j) {
                    const double hw = d128 ? d128[j] : 1.0;
                    const double diff = (double)w128[j] - eff_sc * (double)tmp_dec[j];
                    err += hw * diff * diff;
                }
                if (err < best_err - 1e-24) {
                    best_err = err;
                    best_sc = eff_sc;
                    best_closed = closed;
                    memcpy(best_w, tmp_w, nw * sizeof(uint32_t));
                    memcpy(best_dec, tmp_dec, 128u * sizeof(float));
                } else {
                    break;
                }
            }

            memcpy(dst_w, best_w, nw * sizeof(uint32_t));
            memcpy(dst_dec, best_dec, 128u * sizeof(float));
            blk_sc[(size_t)r * nb + kb] = best_sc;
            if (best_closed) closed_cnt++;
            total_cnt++;
        }

        /* Step 3: Quantize row scales & run joint FP64 ROW_U4_G128 super+micro ALS if needed */
        if (scale_mode == SIOQ_SCALE_TRELLIS_G128_F16) {
            for (uint32_t kb = 0u; kb < nb; ++kb) {
                const uint16_t h = sioq_f32_to_f16((float)blk_sc[(size_t)r * nb + kb]);
                out_f16[(size_t)r * nb + kb] = h;
                blk_sc[(size_t)r * nb + kb] = (double)sioq_f16_to_f32(h);
            }
        } else {
            double max_b = 0.0;
            for (uint32_t kb = 0u; kb < nb; ++kb) {
                if (blk_sc[(size_t)r * nb + kb] > max_b) max_b = blk_sc[(size_t)r * nb + kb];
            }
            uint16_t best_sup_h = sioq_f32_to_f16((float)max_b);
            double best_sup = (double)sioq_f16_to_f32(best_sup_h);
            uint8_t best_m[1024]; /* supports cols up to 131,072 (nb <= 1024) */
            if (nb > 1024u) {
                free(lut); free(W_work); free(h_f32); free(blk_sc); free(all_words); free(all_dec);
                return SIOQ_ERR_OVERFLOW;
            }
            for (uint32_t kb = 0u; kb < nb; ++kb) {
                int m = (best_sup > 1e-12) ? (int)rintf((float)(16.0 * blk_sc[(size_t)r * nb + kb] / best_sup)) : 1;
                if (m < 1) m = 1;
                if (m > 16) m = 16;
                best_m[kb] = (uint8_t)m;
            }

            /* Joint FP64 ALS over (row_sup_f16, u4_micro[kb]) */
            if (best_sup > 1e-12) {
                for (uint32_t it = 0u; it < 4u; ++it) {
                    /* (a) Exact FP64 closed-form row super-scale given u4_micro[] */
                    double num = 0.0, den = 0.0;
                    for (uint32_t kb = 0u; kb < nb; ++kb) {
                        const float *w128 = W_work + (size_t)r * cols + (size_t)kb * 128u;
                        const float *u128 = all_dec + (size_t)r * cols + (size_t)kb * 128u;
                        const double *d128 = use_imatrix ? (imatrix_diag + (size_t)kb * 128u) : NULL;
                        const double mk = (double)best_m[kb] * 0.0625;
                        for (uint32_t j = 0u; j < 128u; ++j) {
                            const double hw = d128 ? d128[j] : 1.0;
                            const double v = mk * (double)u128[j];
                            num += hw * (double)w128[j] * v;
                            den += hw * v * v;
                        }
                    }
                    if (!(den > 1e-30) || !(num > 0.0)) break;
                    const uint16_t cand_h = sioq_f32_to_f16((float)(num / den));
                    const double cand_sup = (double)sioq_f16_to_f32(cand_h);
                    if (!(cand_sup > 1e-12)) break;
                    best_sup_h = cand_h;
                    best_sup = cand_sup;

                    /* (b) Exact optimal discrete m in [1..16] per K=128 block given cand_sup */
                    bool changed = false;
                    for (uint32_t kb = 0u; kb < nb; ++kb) {
                        const float *w128 = W_work + (size_t)r * cols + (size_t)kb * 128u;
                        const float *u128 = all_dec + (size_t)r * cols + (size_t)kb * 128u;
                        const double *d128 = use_imatrix ? (imatrix_diag + (size_t)kb * 128u) : NULL;
                        double bn = 0.0, bd = 0.0;
                        for (uint32_t j = 0u; j < 128u; ++j) {
                            const double hw = d128 ? d128[j] : 1.0;
                            bn += hw * (double)w128[j] * (double)u128[j];
                            bd += hw * (double)u128[j] * (double)u128[j];
                        }
                        int m_opt = (bd > 1e-30 && bn > 0.0)
                            ? (int)rintf((float)(16.0 * (bn / bd) / best_sup))
                            : (int)best_m[kb];
                        if (m_opt < 1) m_opt = 1;
                        if (m_opt > 16) m_opt = 16;
                        if ((uint8_t)m_opt != best_m[kb]) {
                            best_m[kb] = (uint8_t)m_opt;
                            changed = true;
                        }
                    }
                    if (!changed) break;
                }
            }

            out_f16[r] = best_sup_h;
            uint8_t *u4_row = out_u4 + (size_t)r * sub_row_bytes;
            for (uint32_t kb = 0u; kb < nb; ++kb) {
                const uint8_t nib = (uint8_t)(best_m[kb] - 1u);
                if (kb & 1u) u4_row[kb >> 1u] |= (uint8_t)(nib << 4u);
                else         u4_row[kb >> 1u] |= nib;
                blk_sc[(size_t)r * nb + kb] = best_sup * ((double)best_m[kb] * 0.0625);
            }
        }

        /* Accumulate final weighted error & signal energy in FP64 */
        for (uint32_t kb = 0u; kb < nb; ++kb) {
            const float *w128 = W_work + (size_t)r * cols + (size_t)kb * 128u;
            const float *u128 = all_dec + (size_t)r * cols + (size_t)kb * 128u;
            const double *d128 = use_imatrix ? (imatrix_diag + (size_t)kb * 128u) : NULL;
            const double sc = blk_sc[(size_t)r * nb + kb];
            for (uint32_t j = 0u; j < 128u; ++j) {
                const double hw = d128 ? d128[j] : 1.0;
                const double wv = (double)w128[j];
                const double diff = wv - sc * (double)u128[j];
                sig_w += hw * wv * wv;
                err_w += hw * diff * diff;
            }
        }
    }

    /* Pack final 32x128 striped layout */
    uint32_t lane_words[32u * 20u];
    uint32_t striped_sg[32u * 20u];
    const uint32_t sg_rows = rows >> 5u;
    for (uint32_t sg = 0u; sg < sg_rows; ++sg) {
        for (uint32_t kb = 0u; kb < nb; ++kb) {
            for (uint32_t lane = 0u; lane < 32u; ++lane) {
                const uint32_t r = sg * 32u + lane;
                memcpy(lane_words + (size_t)lane * nw,
                       all_words + ((size_t)r * nb + kb) * nw,
                       nw * sizeof(uint32_t));
            }
            sioq_stripe_pack_32x128(lane_words, cfg->rate_q4, striped_sg);
            memcpy(out_striped + ((size_t)sg * nb + kb) * sg_bytes, striped_sg, sg_bytes);
        }
    }

    if (out_stats) {
        const size_t n_el = (size_t)rows * cols;
        out_stats->mse = err_w / (double)n_el;
        out_stats->snr_db = (err_w > 1e-30 && sig_w > 0.0) ? 10.0 * log10(sig_w / err_w) : 99.0;
        out_stats->scale = (float)blk_sc[0];
        out_stats->closed_rings = closed_cnt;
        out_stats->total_rings = total_cnt;
    }

    free(lut); free(W_work); free(h_f32); free(blk_sc); free(all_words); free(all_dec);
    return SIOQ_OK;
}
