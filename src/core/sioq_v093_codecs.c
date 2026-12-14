#include "sioq_math.h"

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
    int q = (int)lrintf(target_i8 / step + 7.5f);
    if (q < 0)  q = 0;
    if (q > 15) q = 15;
    return (uint8_t)q;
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

    uint8_t *best_q   = (uint8_t *)malloc((size_t)cols);
    uint8_t *tmp_q    = (uint8_t *)malloc((size_t)cols);
    uint8_t *best_sub = (uint8_t *)malloc((size_t)(cols / gsize));
    uint8_t *tmp_sub  = (uint8_t *)malloc((size_t)(cols / gsize));
    if (!best_q || !tmp_q || !best_sub || !tmp_sub) {
        free(best_q); free(tmp_q); free(best_sub); free(tmp_sub); free(Wr);
        return SIOQ_ERR_OOM;
    }

    for (uint32_t r = 0u; r < rows; ++r) {
        const float *wr = Wr + (size_t)r * cols;
        float amax = 0.0f;
        for (uint32_t c = 0u; c < cols; ++c) {
            const float a = fabsf(wr[c]);
            if (isfinite(a) && a > amax) amax = a;
        }
        if (amax <= 0.0f) {
            super_f16[r] = 0u;
            memset(out_codes + (size_t)r * code_row_bytes, 0x88, code_row_bytes);
            memset(sub_bytes + (size_t)r * sub_row_bytes, 0, sub_row_bytes);
            continue;
        }

        double best_re = 1e300;
        uint16_t best_sup_f16 = sioq_f32_to_f16(amax / max_lut);

        /* MSE-optimal per-row super-scale search over 7 clipping ratios */
        for (int t = 0; t <= 6; ++t) {
            const float clip = 0.72f + 0.05f * (float)t;
            const uint16_t sf16 = sioq_f32_to_f16((amax * clip) / max_lut);
            const float sup = sioq_f16_to_f32(sf16);
            if (sup <= 1e-12f) continue;
            const float inv_sup = 1.0f / sup;

            double re = 0.0;
            const uint32_t ng = cols / gsize;
            for (uint32_t g = 0u; g < ng; ++g) {
                const float *wg = wr + (size_t)g * gsize;
                double bge = 1e300;
                uint8_t bsc = 0u;
                uint8_t bqg[16];
                for (uint32_t sc = 0u; sc < n_sc; ++sc) {
                    double ge = 0.0;
                    uint8_t qg[16];
                    for (uint32_t i = 0u; i < gsize; ++i) {
                        const float target = wg[i] * inv_sup;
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
            if (re < best_re) {
                best_re = re;
                best_sup_f16 = sf16;
                memcpy(best_q, tmp_q, (size_t)cols);
                memcpy(best_sub, tmp_sub, (size_t)(cols / gsize));
            }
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
            const uint16_t ls_f16 = sioq_f32_to_f16((float)(num / den));
            const float ls_s = sioq_f16_to_f32(ls_f16);
            if (ls_s > 0.0f && isfinite(ls_s)) {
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
    if (!codes || !scales || !out_W) return SIOQ_ERR_INVALID_ARG;
    int8_t *wi8 = (int8_t *)malloc((size_t)rows * cols);
    if (!wi8) return SIOQ_ERR_OOM;

    sioq_status_t st = sioq_hsq4_unpack_i8(codes, scales, rows, cols, scale_mode, wi8);
    if (st != SIOQ_OK) {
        free(wi8);
        return st;
    }

    const uint16_t *super_f16 = (const uint16_t *)scales;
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

    int8_t *wi8 = (int8_t *)malloc((size_t)N * K);
    if (!wi8) return SIOQ_ERR_OOM;
    sioq_status_t st = sioq_hsq4_unpack_i8(codes, scales, N, K, scale_mode, wi8);
    if (st != SIOQ_OK) {
        free(wi8);
        return st;
    }

    const uint16_t *super_f16 = (const uint16_t *)scales;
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
        for (uint32_t c = 0u; c < cols; ++c) ss += (double)wr[c] * (double)wr[c];
        const float s_row = (float)sqrt(ss / (double)cols) / cb_rms;
        if (s_row <= 0.0f) {
            out_row_scales_f16[r] = 0u;
            memset(out_seeds + (size_t)r * n_blocks, 0, (size_t)n_blocks * sizeof(uint16_t));
            continue;
        }
        const float s2 = s_row * s_row;
        uint16_t *sdst = out_seeds + (size_t)r * n_blocks;
        for (uint32_t b = 0u; b < n_blocks; ++b) {
            const float *w8 = wr + (size_t)b * 8u;
            float best_sc = 1e30f;
            uint32_t best_s = 0u;
            for (uint32_t s = 0u; s < n_base; ++s) {
                const float *cv = cb + (size_t)s * 8u;
                const float dot = w8[0]*cv[0] + w8[1]*cv[1] + w8[2]*cv[2] + w8[3]*cv[3]
                                + w8[4]*cv[4] + w8[5]*cv[5] + w8[6]*cv[6] + w8[7]*cv[7];
                const float adot = (dot >= 0.0f) ? dot : -dot;
                const float sc = s2 * cb_n2[s] - 2.0f * s_row * adot;
                if (sc < best_sc) {
                    best_sc = sc;
                    best_s = (dot >= 0.0f) ? s : (s | 0x8000u);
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
        out_row_scales_f16[r] = sioq_f32_to_f16((den > 0.0) ? (float)(num / den) : s_row);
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
        const float a = fabsf(state_in[i]);
        if (isfinite(a) && a > amax) amax = a;
    }
    const float sc = (amax > 0.0f) ? (amax / (float)qmax) : 1.0f;
    const float inv_sc = (amax > 0.0f) ? (1.0f / sc) : 0.0f;
    for (uint32_t i = 0u; i < n_elems; ++i) {
        int q = (int)lrintf(state_in[i] * inv_sc);
        if (q < -qmax) q = -qmax;
        if (q >  qmax) q =  qmax;
        out_q[i] = (int8_t)q;
    }
    *out_bits = bits;
    *out_scale = sc;
    return SIOQ_OK;
}

sioq_status_t sioq_damp_dequantize_head(const int8_t *q_in, uint32_t n_elems,
                                        float scale, float *out_state) {
    if (!q_in || !out_state || n_elems == 0u || !isfinite(scale)) {
        return SIOQ_ERR_INVALID_ARG;
    }
    for (uint32_t i = 0u; i < n_elems; ++i) {
        out_state[i] = (float)q_in[i] * scale;
    }
    return SIOQ_OK;
}

/* =========================================================================
 * 6. Unified Speed / Quality / Both Packing Policy Selector (v0.9.3)
 *    target_bpw_q4: 64=L0/16b, 32=8b, 24=6b, 16=4b, 12=3b, 10=2.5b, 8=2b, 6=1.5b
 * ========================================================================= */

const char *sioq_select_packing_name(sioq_opt_goal_t goal,
                                     uint32_t target_bpw_q4,
                                     sioq_layout_abi_t abi) {
    const bool is_nv_fp4 = (abi == SIOQ_ABI_NV_SM12X || abi == SIOQ_ABI_NV_SM100 ||
                            abi == SIOQ_ABI_AMD_CDNA4);
    if (target_bpw_q4 >= 48u) {
        /* Lossless L0 */
        return (goal == SIOQ_OPT_SPEED) ? "BF16" : "L0_BF16_TOP3";
    }
    if (target_bpw_q4 >= 30u) {
        /* 8-bit */
        if (is_nv_fp4) return "MXFP8";
        return "HI8";
    }
    if (target_bpw_q4 >= 22u) {
        /* 6-bit */
        if (is_nv_fp4) return "E2M3";
        return (goal == SIOQ_OPT_QUALITY) ? "Q6_g64" : "HI6";
    }
    if (target_bpw_q4 >= 15u) {
        /* 4-bit */
        if (is_nv_fp4) return "NVFP4";
        if (goal == SIOQ_OPT_QUALITY) return "HSQ4_GAUSS_G16";
        return "HSQ4_UNIF_G8"; /* Both Speed AND Pareto Both winner! */
    }
    if (target_bpw_q4 >= 11u) {
        /* 3.0-bit */
        if (goal == SIOQ_OPT_SPEED) return "POP25_300";
        return is_nv_fp4 ? "CPT_FP8_300" : "CPT_I8_300";
    }
    if (target_bpw_q4 >= 9u) {
        /* 2.5-bit */
        if (goal == SIOQ_OPT_SPEED) return "POP25_250";
        return is_nv_fp4 ? "CPT_FP8_250" : "CPT_I8_250";
    }
    /* 1.5 - 2.0-bit */
    if (goal == SIOQ_OPT_SPEED) {
        return is_nv_fp4 ? "PRQ_FP4" : "PRQ_I8";
    }
    if (target_bpw_q4 <= 6u) {
        return is_nv_fp4 ? "CPT_FP8_150" : "CPT_I8_150";
    }
    return is_nv_fp4 ? "CPT_FP8_200" : "CPT_I8_200";
}
