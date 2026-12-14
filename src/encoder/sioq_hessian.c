#if defined(__APPLE__) && !defined(SIOQ_NO_ACCELERATE)
#define SIOQ_USE_ACCELERATE 1
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#else
#define SIOQ_USE_ACCELERATE 0
#endif

#include "sioq_trellis.h"
#include "sioq_math.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#if !SIOQ_USE_ACCELERATE
/* Portable pure-C BLAS/LAPACK fallbacks for non-Apple platforms (Linux/BSD/Windows). */
static void sioq_dsyrk_ut(uint32_t n, uint32_t k,
                          const double *A, uint32_t lda,
                          double *C, uint32_t ldc) {
    for (uint32_t p = 0; p < k; p++) {
        const double *ap = A + (size_t)p * lda;
        for (uint32_t i = 0; i < n; i++) {
            const double api = ap[i];
            double *ci = C + (size_t)i * ldc;
            for (uint32_t j = i; j < n; j++) {
                ci[j] += api * ap[j];
            }
        }
    }
}

static void sioq_dgemm_nn(uint32_t m, uint32_t n, uint32_t k,
                          const double *A, uint32_t lda,
                          const double *B, uint32_t ldb,
                          double *C, uint32_t ldc) {
    for (uint32_t i = 0; i < m; i++) {
        double *ci = C + (size_t)i * ldc;
        memset(ci, 0, (size_t)n * sizeof(double));
        const double *ai = A + (size_t)i * lda;
        for (uint32_t p = 0; p < k; p++) {
            const double aip = ai[p];
            const double *bp = B + (size_t)p * ldb;
            for (uint32_t j = 0; j < n; j++) {
                ci[j] += aip * bp[j];
            }
        }
    }
}

static int sioq_dpotrf_lower(uint32_t n, double *L, uint32_t ldl) {
    for (uint32_t i = 0; i < n; i++) {
        double *li = L + (size_t)i * ldl;
        for (uint32_t j = 0; j <= i; j++) {
            const double *lj = L + (size_t)j * ldl;
            double sum = li[j];
            for (uint32_t p = 0; p < j; p++) {
                sum -= li[p] * lj[p];
            }
            if (i == j) {
                if (!(sum > 0.0)) return (int)(i + 1u);
                li[i] = sqrt(sum);
            } else {
                li[j] = sum / lj[j];
            }
        }
    }
    return 0;
}

static void sioq_dtrsm_right_lower(uint32_t m, uint32_t n,
                                   const double *L, uint32_t ldl,
                                   double *B, uint32_t ldb) {
    for (uint32_t r = 0; r < m; r++) {
        double *br = B + (size_t)r * ldb;
        for (int ji = (int)n - 1; ji >= 0; ji--) {
            const uint32_t j = (uint32_t)ji;
            double sum = br[j];
            for (uint32_t p = j + 1u; p < n; p++) {
                sum -= br[p] * L[(size_t)p * ldl + j];
            }
            br[j] = sum / L[(size_t)j * ldl + j];
        }
    }
}
#endif

/* =========================================================================
 * SIOQ v5 Router-Weighted Hessian Accumulation & Block-LDL^T Quantization
 * ========================================================================= */

static inline size_t hessian_group_bytes(sioq_rate_q4_t rate_q4) {
    return (size_t)rate_q4 * 128u;
}

static bool hessian_rate_valid(sioq_rate_q4_t rate_q4) {
    uint8_t pat[4] = {0, 0, 0, 0};
    sioq_rate_pattern(rate_q4, pat);
    return pat[0] != 0u;
}

/* Orthonormal 1D FWHT-128 in double precision (for exact H_rot symmetry) */
static void fwht128_1d_f64(double *x) {
    const double inv_sqrt128 = 0.08838834764831844298645463;
    for (uint32_t h = 1u; h < 128u; h <<= 1) {
        const uint32_t step = h << 1;
        for (uint32_t i = 0; i < 128u; i += step) {
            for (uint32_t j = 0; j < h; j++) {
                double u = x[i + j];
                double v = x[i + j + h];
                x[i + j]     = u + v;
                x[i + j + h] = u - v;
            }
        }
    }
    for (uint32_t i = 0; i < 128u; i++) {
        x[i] *= inv_sqrt128;
    }
}

/* Double-precision 2D FWHT-128 block transform:
 *   B_out = H_128 * diag(sL) * B * diag(sR) * H_128 */
static void fwht128_2d_forward_f64(double *tile,
                                   const float *sL,
                                   const float *sR) {
    for (uint32_t r = 0; r < 128u; r++) {
        double *row = tile + (size_t)r * 128u;
        for (uint32_t c = 0; c < 128u; c++) {
            row[c] *= (double)sR[c];
        }
        fwht128_1d_f64(row);
    }
    double col[128];
    for (uint32_t c = 0; c < 128u; c++) {
        for (uint32_t r = 0; r < 128u; r++) {
            col[r] = tile[(size_t)r * 128u + c] * (double)sL[r];
        }
        fwht128_1d_f64(col);
        for (uint32_t r = 0; r < 128u; r++) {
            tile[(size_t)r * 128u + c] = col[r];
        }
    }
}

sioq_status_t sioq_hessian_accumulate(const float *X,
                                      const float *router_w,
                                      uint32_t batch, uint32_t cols,
                                      double *H_inout) {
    if (!X || !H_inout || cols == 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (batch == 0u) {
        return SIOQ_OK;
    }

    if (router_w) {
        for (uint32_t b = 0; b < batch; b++) {
            float rw = router_w[b];
            if (!isfinite(rw) || rw < 0.0f) {
                return SIOQ_ERR_INVALID_ARG;
            }
        }
    }

    const uint32_t chunk_max = 1024u;
    const uint32_t alloc_b = (batch < chunk_max) ? batch : chunk_max;
    double *Xd = (double *)malloc((size_t)alloc_b * cols * sizeof(double));
    if (!Xd) {
        return SIOQ_ERR_OOM;
    }

    for (uint32_t b0 = 0; b0 < batch; b0 += chunk_max) {
        uint32_t cb = batch - b0;
        if (cb > chunk_max) cb = chunk_max;

        for (uint32_t b = 0; b < cb; b++) {
            double w = router_w ? sqrt((double)router_w[b0 + b]) : 1.0;
            const float *src = X + (size_t)(b0 + b) * cols;
            double *dst = Xd + (size_t)b * cols;
            for (uint32_t c = 0; c < cols; c++) {
                dst[c] = w * (double)src[c];
            }
        }
#if SIOQ_USE_ACCELERATE
        cblas_dsyrk(CblasRowMajor, CblasUpper, CblasTrans,
                    (int)cols, (int)cb,
                    1.0, Xd, (int)cols,
                    1.0, H_inout, (int)cols);
#else
        sioq_dsyrk_ut(cols, cb, Xd, cols, H_inout, cols);
#endif
    }

    /* Symmetrize lower triangle from upper triangle */
    for (uint32_t i = 0; i < cols; i++) {
        for (uint32_t j = i + 1u; j < cols; j++) {
            H_inout[(size_t)j * cols + i] = H_inout[(size_t)i * cols + j];
        }
    }

    free(Xd);
    return SIOQ_OK;
}

/* Compute v = d * Lbb (128-vec * lower-triangular 128x128) and return ||v||_2^2 */
static double lbb_quad_loss(const float w_tgt[128],
                            const float q[128],
                            const double Lbb[128 * 128],
                            double out_v[128]) {
    double d[128];
    for (uint32_t i = 0; i < 128u; i++) {
        d[i] = (double)w_tgt[i] - (double)q[i];
    }
    double loss = 0.0;
    for (uint32_t c = 0; c < 128u; c++) {
        double sum = 0.0;
        for (uint32_t i = c; i < 128u; i++) {
            sum += d[i] * Lbb[(size_t)i * 128u + c];
        }
        out_v[c] = sum;
        loss += sum * sum;
    }
    return loss;
}

/* Compute g = v * Lbb^T (where v = d * Lbb, so g = d * Lbb * Lbb^T = d * S_b) */
static void lbb_grad_from_v(const double v[128],
                            const double Lbb[128 * 128],
                            double out_g[128]) {
    for (uint32_t i = 0; i < 128u; i++) {
        const double *lrow = Lbb + (size_t)i * 128u;
        double sum = 0.0;
        for (uint32_t c = 0; c <= i; c++) {
            sum += v[c] * lrow[c];
        }
        out_g[i] = sum;
    }
}

/* Estimate lambda_max(Lbb * Lbb^T) via 16 steps of power iteration */
static double lbb_spectral_norm_sq(const double Lbb[128 * 128]) {
    double u[128], v[128], g[128];
    double norm = 0.0;
    for (uint32_t i = 0; i < 128u; i++) {
        u[i] = 1.0 + 0.0078125 * (double)i;
        norm += u[i] * u[i];
    }
    norm = sqrt(norm);
    for (uint32_t i = 0; i < 128u; i++) u[i] /= norm;

    double rayleigh = 0.0;
    for (int it = 0; it < 16; it++) {
        for (uint32_t c = 0; c < 128u; c++) {
            double sum = 0.0;
            for (uint32_t i = c; i < 128u; i++) {
                sum += u[i] * Lbb[(size_t)i * 128u + c];
            }
            v[c] = sum;
        }
        rayleigh = 0.0;
        for (uint32_t c = 0; c < 128u; c++) rayleigh += v[c] * v[c];
        lbb_grad_from_v(v, Lbb, g);
        double gn = 0.0;
        for (uint32_t i = 0; i < 128u; i++) gn += g[i] * g[i];
        gn = sqrt(gn);
        if (gn <= 1e-30) break;
        for (uint32_t i = 0; i < 128u; i++) u[i] = g[i] / gn;
    }
    return rayleigh;
}

static uint16_t choose_block_tile_scale_f16(const float *block_rows,
                                            uint32_t stride,
                                            const sioq_trellis_cfg_t *cfg,
                                            const float *lut) {
    if (cfg->scale_override > 0.0f) {
        return sioq_f32_to_f16(cfg->scale_override);
    }

    double sum_sq = 0.0;
    for (uint32_t r = 0; r < 128u; r++) {
        const float *row = block_rows + (size_t)r * stride;
        for (uint32_t c = 0; c < 128u; c++) {
            double v = (double)row[c];
            sum_sq += v * v;
        }
    }
    float rms = (float)sqrt(sum_sq / (double)(128u * 128u));
    if (rms <= 0.0f) {
        return sioq_f32_to_f16(0.0f);
    }

    /* Normalize initial scale by codebook RMS (matching sioq_trellis.c). */
    uint32_t lut_n = 1u << (uint32_t)cfg->state_bits;
    double cb_sq = 0.0;
    uint32_t cb_cnt = 0;
    for (uint32_t i = 0; i < lut_n; i += 16u) {
        double v = (double)lut[i];
        cb_sq += v * v;
        cb_cnt++;
    }
    float cb_rms = (cb_cnt > 0 && cb_sq > 0.0) ? (float)sqrt(cb_sq / (double)cb_cnt) : 1.0f;
    float base_sc = rms / cb_rms;

    static const float cand_mult[3] = { 0.94f, 1.02f, 1.12f };
    sioq_trellis_cfg_t probe_cfg = *cfg;
    probe_cfg.open_chain = true;

    uint16_t best_f16 = sioq_f32_to_f16(base_sc);
    double best_err = 1e300;
    uint32_t tmp_words[20];
    float dec[128];

    for (int ci = 0; ci < 3; ci++) {
        uint16_t sc_f16 = sioq_f32_to_f16(base_sc * cand_mult[ci]);
        float sc = sioq_f16_to_f32(sc_f16);
        if (sc <= 0.0f) continue;

        double err = 0.0;
        for (uint32_t sr = 0; sr < 4u; sr++) {
            const float *row = block_rows + (size_t)(sr * 32u) * stride;
            uint16_t seed = 0;
            bool closed = false;
            if (sioq_trellis_encode_128(row, &probe_cfg, lut, sc, tmp_words, &seed, &closed) != SIOQ_OK) {
                continue;
            }
            sioq_trellis_decode_128(tmp_words, seed, &probe_cfg, lut, sc, dec);
            for (uint32_t c = 0; c < 128u; c++) {
                double d = (double)row[c] - (double)dec[c];
                err += d * d;
            }
        }
        if (err < best_err) {
            best_err = err;
            best_f16 = sc_f16;
        }
    }
    return best_f16;
}

/* Compute tr(A * H * A^T) where A is [rows x cols] and H is [cols x cols] */
static double trace_AHA(const double *A, const double *H,
                        uint32_t rows, uint32_t cols,
                        double *scratch_rows_x_cols) {
#if SIOQ_USE_ACCELERATE
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                (int)rows, (int)cols, (int)cols,
                1.0, A, (int)cols,
                H, (int)cols,
                0.0, scratch_rows_x_cols, (int)cols);
#else
    sioq_dgemm_nn(rows, cols, cols, A, cols, H, cols, scratch_rows_x_cols, cols);
#endif
    double tr = 0.0;
    const size_t n = (size_t)rows * cols;
    for (size_t i = 0; i < n; i++) {
        tr += scratch_rows_x_cols[i] * A[i];
    }
    return tr;
}

sioq_status_t sioq_hessian_quantize_matrix(const float *W,
                                           const double *H_cols_x_cols,
                                           uint32_t rows, uint32_t cols,
                                           const sioq_trellis_cfg_t *tcfg,
                                           const sioq_hessian_cfg_t *hcfg,
                                           uint64_t rot_seed_left,
                                           uint64_t rot_seed_right,
                                           uint8_t *out_striped,
                                           uint16_t *out_tile_scales_f16,
                                           uint16_t *out_open_seeds,
                                           sioq_hessian_stats_t *out_stats) {
    if (!W || !H_cols_x_cols || !tcfg || !out_striped || !out_tile_scales_f16) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (rows == 0u || cols == 0u || (rows & 127u) != 0u || (cols & 127u) != 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (!hessian_rate_valid(tcfg->rate_q4) || (tcfg->state_bits != 12u && tcfg->state_bits != 16u)) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (!sioq_codebook_is_trellis((uint32_t)tcfg->codebook)) {
        return SIOQ_ERR_UNSUPPORTED;
    }
    if (tcfg->open_chain && !out_open_seeds) {
        return SIOQ_ERR_INVALID_ARG;
    }

    const uint32_t tr_count = rows >> 7;
    const uint32_t tc_count = cols >> 7;
    const uint32_t nw = (uint32_t)tcfg->rate_q4;
    const size_t sg_bytes = hessian_group_bytes(tcfg->rate_q4);
    const uint32_t n_states = 1u << tcfg->state_bits;

    const double damp_ratio = (hcfg && hcfg->damp_ratio > 0.0f) ? (double)hcfg->damp_ratio : 0.01;
    const bool use_block_ldl = hcfg ? hcfg->use_block_ldl : true;

    float  *lut          = (float  *)malloc((size_t)n_states * sizeof(float));
    float  *signs_left   = (float  *)malloc((size_t)rows * sizeof(float));
    float  *signs_right  = (float  *)malloc((size_t)cols * sizeof(float));
    float  *W_rot        = (float  *)malloc((size_t)rows * cols * sizeof(float));
    double *H_rot_orig   = (double *)malloc((size_t)cols * cols * sizeof(double));
    double *L            = (double *)malloc((size_t)cols * cols * sizeof(double));
    double *E_rot        = (double *)calloc((size_t)rows * cols, sizeof(double));
    double *R_block      = (double *)malloc((size_t)rows * 128u * sizeof(double));
    float  *W_tgt_block  = (float  *)malloc((size_t)rows * 128u * sizeof(float));
    double *h_tile       = (double *)malloc((size_t)(128u * 128u) * sizeof(double));
    float  *w_tile       = (float  *)malloc((size_t)(128u * 128u) * sizeof(float));

    if (!lut || !signs_left || !signs_right || !W_rot || !H_rot_orig ||
        !L || !E_rot || !R_block || !W_tgt_block || !h_tile || !w_tile) {
        free(lut); free(signs_left); free(signs_right); free(W_rot);
        free(H_rot_orig); free(L); free(E_rot); free(R_block);
        free(W_tgt_block); free(h_tile); free(w_tile);
        return SIOQ_ERR_OOM;
    }

    if (tcfg->state_bits == 12u) {
        sioq_codebook_fill_lut12(tcfg->codebook, lut);
    } else {
        sioq_codebook_fill_lut16(tcfg->codebook, lut);
    }

    sioq_gen_signs(rot_seed_left,  rows, signs_left);
    sioq_gen_signs(rot_seed_right, cols, signs_right);

    /* Step 1: Rotate W into W_rot = Q_L * W * Q_R (2D FWHT-128 per 128x128 tile) */
    for (uint32_t tr = 0; tr < tr_count; tr++) {
        const float *sL = signs_left + (size_t)tr * 128u;
        for (uint32_t tc = 0; tc < tc_count; tc++) {
            const float *sR = signs_right + (size_t)tc * 128u;
            for (uint32_t r = 0; r < 128u; r++) {
                memcpy(w_tile + (size_t)r * 128u,
                       W + (size_t)(tr * 128u + r) * cols + (size_t)tc * 128u,
                       128u * sizeof(float));
            }
            sioq_fwht128_2d_forward(w_tile, sL, sR);
            for (uint32_t r = 0; r < 128u; r++) {
                memcpy(W_rot + (size_t)(tr * 128u + r) * cols + (size_t)tc * 128u,
                       w_tile + (size_t)r * 128u,
                       128u * sizeof(float));
            }
        }
    }

    /* Step 2: Rotate H into H_rot = Q_R^T * H * Q_R (block-diagonal FWHT-128) */
    for (uint32_t bi = 0; bi < tc_count; bi++) {
        const float *sBi = signs_right + (size_t)bi * 128u;
        for (uint32_t bj = 0; bj < tc_count; bj++) {
            const float *sBj = signs_right + (size_t)bj * 128u;
            for (uint32_t r = 0; r < 128u; r++) {
                memcpy(h_tile + (size_t)r * 128u,
                       H_cols_x_cols + (size_t)(bi * 128u + r) * cols + (size_t)bj * 128u,
                       128u * sizeof(double));
            }
            fwht128_2d_forward_f64(h_tile, sBi, sBj);
            for (uint32_t r = 0; r < 128u; r++) {
                memcpy(H_rot_orig + (size_t)(bi * 128u + r) * cols + (size_t)bj * 128u,
                       h_tile + (size_t)r * 128u,
                       128u * sizeof(double));
            }
        }
    }
    /* Enforce exact symmetry of H_rot_orig */
    for (uint32_t i = 0; i < cols; i++) {
        for (uint32_t j = i + 1u; j < cols; j++) {
            double avg = 0.5 * (H_rot_orig[(size_t)i * cols + j] + H_rot_orig[(size_t)j * cols + i]);
            H_rot_orig[(size_t)i * cols + j] = avg;
            H_rot_orig[(size_t)j * cols + i] = avg;
        }
    }

    /* Step 3: Damped Cholesky H_rot_damped = L * L^T (row-major lower-triangular L).
     * Fortran dpotrf_("U", ...) on symmetric row-major matrix produces row-major lower L. */
    double mean_diag = 0.0;
    for (uint32_t i = 0; i < cols; i++) {
        mean_diag += H_rot_orig[(size_t)i * cols + i];
    }
    mean_diag /= (double)cols;

    bool has_hessian = (mean_diag > 1e-30);
    if (has_hessian) {
        double damp = damp_ratio * mean_diag;
        if (damp < 1e-12) damp = 1e-12;
        int info = -1;
        for (int attempt = 0; attempt < 10; attempt++) {
            memcpy(L, H_rot_orig, (size_t)cols * cols * sizeof(double));
            for (uint32_t i = 0; i < cols; i++) {
                L[(size_t)i * cols + i] += damp;
            }
#if SIOQ_USE_ACCELERATE
            __LAPACK_int n_lap = (__LAPACK_int)cols;
            __LAPACK_int info_lap = -1;
            dpotrf_("U", &n_lap, L, &n_lap, &info_lap);
            info = (int)info_lap;
#else
            info = sioq_dpotrf_lower(cols, L, cols);
#endif
            if (info == 0) break;
            damp *= 4.0;
        }
        if (info == 0) {
            /* Zero strict upper triangle so L is exact lower-triangular */
            for (uint32_t i = 0; i < cols; i++) {
                for (uint32_t j = i + 1u; j < cols; j++) {
                    L[(size_t)i * cols + j] = 0.0;
                }
            }
        } else {
            has_hessian = false;
        }
    }

    /* Step 4: Reverse block-128 LDL^T quantization (tc = tc_count - 1 down to 0).
     * Minimizes || E_rot * L ||_F^2 = sum_b || E_b * L_{bb} + sum_{j>b} E_j * L_{jb} ||_F^2
     * via exact Schur-complement cross-block feedback + intra-block proximal Hessian refinement. */
    double Lbb[128u * 128u];
    uint32_t lane_words[32u * 20u];
    uint32_t striped_sg[32u * 20u];
    uint32_t cand_words[20];
    float q_best[128], q_cand[128], z_prox[128];
    double v_cur[128], v_cand[128], g_cur[128];

    sioq_status_t st = SIOQ_OK;

    for (int tc_i = (int)tc_count - 1; tc_i >= 0 && st == SIOQ_OK; tc_i--) {
        const uint32_t tc = (uint32_t)tc_i;

        /* 4a. Cross-block error compensation:
         *     W_tgt[:, tc] = W_rot[:, tc] + (sum_{j > tc} E_rot[:, j] * L_{j, tc}) * L_{tc, tc}^{-1} */
        if (use_block_ldl && has_hessian && tc + 1u < tc_count) {
            const uint32_t next_col = (tc + 1u) * 128u;
            const uint32_t rem_cols = cols - next_col;

#if SIOQ_USE_ACCELERATE
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        (int)rows, 128, (int)rem_cols,
                        1.0, E_rot + next_col, (int)cols,
                        L + (size_t)next_col * cols + (size_t)tc * 128u, (int)cols,
                        0.0, R_block, 128);

            cblas_dtrsm(CblasRowMajor, CblasRight, CblasLower, CblasNoTrans, CblasNonUnit,
                        (int)rows, 128, 1.0,
                        L + (size_t)(tc * 128u) * cols + (size_t)tc * 128u, (int)cols,
                        R_block, 128);
#else
            sioq_dgemm_nn(rows, 128u, rem_cols,
                          E_rot + next_col, cols,
                          L + (size_t)next_col * cols + (size_t)tc * 128u, cols,
                          R_block, 128u);

            sioq_dtrsm_right_lower(rows, 128u,
                                   L + (size_t)(tc * 128u) * cols + (size_t)tc * 128u, cols,
                                   R_block, 128u);
#endif

            for (uint32_t r = 0; r < rows; r++) {
                const float *w_src = W_rot + (size_t)r * cols + (size_t)tc * 128u;
                const double *r_src = R_block + (size_t)r * 128u;
                float *t_dst = W_tgt_block + (size_t)r * 128u;
                for (uint32_t c = 0; c < 128u; c++) {
                    t_dst[c] = w_src[c] + (float)r_src[c];
                }
            }
        } else {
            for (uint32_t r = 0; r < rows; r++) {
                memcpy(W_tgt_block + (size_t)r * 128u,
                       W_rot + (size_t)r * cols + (size_t)tc * 128u,
                       128u * sizeof(float));
            }
        }

        /* 4b. Extract contiguous diagonal block L_{tc, tc} and compute proximal step size */
        double step_alpha = 0.0;
        if (has_hessian) {
            for (uint32_t i = 0; i < 128u; i++) {
                memcpy(Lbb + (size_t)i * 128u,
                       L + (size_t)(tc * 128u + i) * cols + (size_t)tc * 128u,
                       128u * sizeof(double));
            }
            double lmax = lbb_spectral_norm_sq(Lbb);
            if (lmax > 1e-30) {
                step_alpha = 1.0 / (lmax * 1.02);
            }
        }

        /* 4c. Quantize all tile rows for column block tc */
        for (uint32_t tr = 0; tr < tr_count && st == SIOQ_OK; tr++) {
            const float *tile_base = W_tgt_block + (size_t)(tr * 128u) * 128u;
            uint16_t scale_f16 = choose_block_tile_scale_f16(tile_base, 128u, tcfg, lut);
            float scale = sioq_f16_to_f32(scale_f16);
            out_tile_scales_f16[(size_t)tr * tc_count + tc] = scale_f16;

            for (uint32_t r_sub = 0; r_sub < 4u && st == SIOQ_OK; r_sub++) {
                for (uint32_t lane = 0; lane < 32u; lane++) {
                    const uint32_t local_r = r_sub * 32u + lane;
                    const uint32_t global_r = tr * 128u + local_r;
                    const float *w_tgt = W_tgt_block + (size_t)global_r * 128u;
                    uint32_t *dst_w = lane_words + (size_t)lane * nw;
                    uint16_t best_seed = 0;
                    bool best_closed = false;

                    st = sioq_trellis_encode_128(w_tgt, tcfg, lut, scale, dst_w, &best_seed, &best_closed);
                    if (st != SIOQ_OK) break;
                    sioq_trellis_decode_128(dst_w, best_seed, tcfg, lut, scale, q_best);

                    /* Intra-block proximal-Hessian refinement (strictly monotonic on ||(w_tgt - q) Lbb||^2) */
                    if (use_block_ldl && has_hessian && step_alpha > 0.0 && scale > 0.0f) {
                        double f_best = lbb_quad_loss(w_tgt, q_best, Lbb, v_cur);
                        for (int pit = 0; pit < 2; pit++) {
                            lbb_grad_from_v(v_cur, Lbb, g_cur);
                            for (uint32_t c = 0; c < 128u; c++) {
                                z_prox[c] = q_best[c] + (float)(step_alpha * g_cur[c]);
                            }
                            uint16_t cand_seed = 0;
                            bool cand_closed = false;
                            if (sioq_trellis_encode_128(z_prox, tcfg, lut, scale, cand_words, &cand_seed, &cand_closed) != SIOQ_OK) {
                                break;
                            }
                            sioq_trellis_decode_128(cand_words, cand_seed, tcfg, lut, scale, q_cand);
                            double f_cand = lbb_quad_loss(w_tgt, q_cand, Lbb, v_cand);
                            if (f_cand < f_best) {
                                f_best = f_cand;
                                memcpy(dst_w, cand_words, (size_t)nw * sizeof(uint32_t));
                                memcpy(q_best, q_cand, sizeof(q_best));
                                memcpy(v_cur, v_cand, sizeof(v_cur));
                                best_seed = cand_seed;
                            } else {
                                break;
                            }
                        }
                    }

                    if (tcfg->open_chain) {
                        out_open_seeds[(size_t)global_r * tc_count + tc] = best_seed;
                    }

                    /* Record TRUE quantization error E_rot = W_rot - W_rot_hat (relative to ORIGINAL W_rot) */
                    const float *w_orig = W_rot + (size_t)global_r * cols + (size_t)tc * 128u;
                    double *e_dst = E_rot + (size_t)global_r * cols + (size_t)tc * 128u;
                    for (uint32_t c = 0; c < 128u; c++) {
                        e_dst[c] = (double)w_orig[c] - (double)q_best[c];
                    }
                }
                if (st != SIOQ_OK) break;

                sioq_stripe_pack_32x128(lane_words, tcfg->rate_q4, striped_sg);
                size_t sg_idx = ((size_t)tr * 4u + r_sub) * tc_count + tc;
                memcpy(out_striped + sg_idx * sg_bytes, striped_sg, sg_bytes);
            }
        }
    }

    /* Step 5: Optional Hessian-weighted & baseline statistics */
    if (st == SIOQ_OK && out_stats) {
        double *W_rot_d = (double *)malloc((size_t)rows * cols * sizeof(double));
        double *E_base  = (double *)malloc((size_t)rows * cols * sizeof(double));
        double *scratch = (double *)malloc((size_t)rows * cols * sizeof(double));
        if (!W_rot_d || !E_base || !scratch) {
            free(W_rot_d); free(E_base); free(scratch);
            st = SIOQ_ERR_OOM;
        } else {
            double unw_sig = 0.0, unw_err = 0.0;
            const size_t n_elems = (size_t)rows * cols;
            for (size_t i = 0; i < n_elems; i++) {
                double wv = (double)W_rot[i];
                double ev = E_rot[i];
                W_rot_d[i] = wv;
                unw_sig += wv * wv;
                unw_err += ev * ev;
            }

            /* Uncompensated trellis baseline on W_rot (same tcfg, no Hessian feedback) */
            for (uint32_t tr = 0; tr < tr_count; tr++) {
                for (uint32_t tc = 0; tc < tc_count; tc++) {
                    const float *tile_src = W_rot + (size_t)(tr * 128u) * cols + (size_t)tc * 128u;
                    uint16_t bsc_f16 = choose_block_tile_scale_f16(tile_src, cols, tcfg, lut);
                    float bsc = sioq_f16_to_f32(bsc_f16);
                    for (uint32_t lr = 0; lr < 128u; lr++) {
                        const uint32_t gr = tr * 128u + lr;
                        const float *w_row = W_rot + (size_t)gr * cols + (size_t)tc * 128u;
                        uint16_t bseed = 0;
                        bool bclosed = false;
                        sioq_trellis_encode_128(w_row, tcfg, lut, bsc, cand_words, &bseed, &bclosed);
                        sioq_trellis_decode_128(cand_words, bseed, tcfg, lut, bsc, q_cand);
                        double *eb = E_base + (size_t)gr * cols + (size_t)tc * 128u;
                        for (uint32_t c = 0; c < 128u; c++) {
                            eb[c] = (double)w_row[c] - (double)q_cand[c];
                        }
                    }
                }
            }

            double w_sig  = trace_AHA(W_rot_d, H_rot_orig, rows, cols, scratch);
            double w_err  = trace_AHA(E_rot,   H_rot_orig, rows, cols, scratch);
            double w_base = trace_AHA(E_base,  H_rot_orig, rows, cols, scratch);

            out_stats->unweighted_snr_db =
                (unw_sig <= 0.0) ? 0.0 : ((unw_err <= 0.0) ? 100.0 : 10.0 * log10(unw_sig / unw_err));
            out_stats->hessian_weighted_snr_db =
                (w_sig <= 0.0) ? 0.0 : ((w_err <= 0.0) ? 100.0 : 10.0 * log10(w_sig / w_err));
            out_stats->proxy_mse_ratio =
                (w_base > 0.0) ? (w_err / w_base) : 1.0;

            free(W_rot_d);
            free(E_base);
            free(scratch);
        }
    }

    free(lut);
    free(signs_left);
    free(signs_right);
    free(W_rot);
    free(H_rot_orig);
    free(L);
    free(E_rot);
    free(R_block);
    free(W_tgt_block);
    free(h_tile);
    free(w_tile);
    return st;
}

/* =========================================================================
 * SIOQ v0.9.3: Tier 0 Zero-Wire-Change Encoders
 *   1. sioq_qronos_quantize      (Cross-Gram past-error correction + Schur GPTQ)
 *   2. sioq_nvfp4_osfp4_encode   (OSFP4 smoothing + damped SoScale + Four-Over-Six)
 *   3. sioq_sinq_normalize       (12-iter calibration-free Sinkhorn-Knopp)
 *   4. sioq_gha_optimize         (Greedy block-balancing signed permutation)
 * ========================================================================= */

static int invert_spd_cholesky(const double *H_in, uint32_t n, double *Hinv_out) {
    double *L = (double *)calloc((size_t)n * n, sizeof(double));
    if (!L) return -1;
    for (uint32_t i = 0u; i < n; ++i) {
        for (uint32_t j = 0u; j <= i; ++j) {
            double s = H_in[(size_t)i * n + j];
            for (uint32_t k = 0u; k < j; ++k) s -= L[(size_t)i * n + k] * L[(size_t)j * n + k];
            if (i == j) {
                if (!(s > 1e-18)) { free(L); return -1; }
                L[(size_t)i * n + i] = sqrt(s);
            } else {
                L[(size_t)i * n + j] = s / L[(size_t)j * n + j];
            }
        }
    }
    /* Compute L^{-1} */
    double *Linv = (double *)calloc((size_t)n * n, sizeof(double));
    if (!Linv) { free(L); return -1; }
    for (uint32_t i = 0u; i < n; ++i) {
        Linv[(size_t)i * n + i] = 1.0 / L[(size_t)i * n + i];
        for (uint32_t j = 0u; j < i; ++j) {
            double s = 0.0;
            for (uint32_t k = j; k < i; ++k) s -= L[(size_t)i * n + k] * Linv[(size_t)k * n + j];
            Linv[(size_t)i * n + j] = s / L[(size_t)i * n + i];
        }
    }
    /* H^{-1} = L^{-T} L^{-1} */
    memset(Hinv_out, 0, (size_t)n * n * sizeof(double));
    for (uint32_t k = 0u; k < n; ++k) {
        const double *lk = Linv + (size_t)k * n;
        for (uint32_t i = 0u; i <= k; ++i) {
            const double lki = lk[i];
            double *hi = Hinv_out + (size_t)i * n;
            for (uint32_t j = i; j <= k; ++j) {
                hi[j] += lki * lk[j];
            }
        }
    }
    for (uint32_t i = 0u; i < n; ++i) {
        for (uint32_t j = i + 1u; j < n; ++j) {
            Hinv_out[(size_t)j * n + i] = Hinv_out[(size_t)i * n + j];
        }
    }
    free(L);
    free(Linv);
    return 0;
}

sioq_status_t sioq_qronos_quantize(const float *W,
                                   const float *X_ref,
                                   const float *X_tilde,
                                   uint32_t rows, uint32_t cols, uint32_t batch,
                                   uint32_t bits, uint32_t group_size,
                                   float damp_ratio,
                                   float *out_W_hat) {
    if (!W || !X_ref || !X_tilde || !out_W_hat ||
        rows == 0u || cols == 0u || batch == 0u ||
        bits < 2u || bits > 8u || group_size == 0u || (cols % group_size) != 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    const int qmax = (1 << (bits - 1u)) - 1;
    const uint32_t ng = cols / group_size;
    const double damp = (damp_ratio > 0.0f) ? (double)damp_ratio : 0.01;

    double *H = (double *)calloc((size_t)cols * cols, sizeof(double));
    double *G = (double *)calloc((size_t)cols * cols, sizeof(double));
    double *Hinv = (double *)malloc((size_t)cols * cols * sizeof(double));
    double *M = (double *)malloc((size_t)cols * cols * sizeof(double));
    double *P = (double *)calloc((size_t)cols * cols, sizeof(double));
    float  *W_work = (float *)malloc((size_t)rows * cols * sizeof(float));
    float  *scales = (float *)malloc((size_t)rows * ng * sizeof(float));
    double *u_vec = (double *)malloc((size_t)cols * sizeof(double));
    if (!H || !G || !Hinv || !M || !P || !W_work || !scales || !u_vec) {
        free(H); free(G); free(Hinv); free(M); free(P); free(W_work); free(scales); free(u_vec);
        return SIOQ_ERR_OOM;
    }

    /* H = (1/B) X_tilde^T X_tilde, G = (1/B) X_tilde^T X_ref */
    const double inv_b = 1.0 / (double)batch;
    for (uint32_t b = 0u; b < batch; ++b) {
        const float *xt = X_tilde + (size_t)b * cols;
        const float *xr = X_ref   + (size_t)b * cols;
        for (uint32_t i = 0u; i < cols; ++i) {
            const double xti = (double)xt[i] * inv_b;
            double *hi = H + (size_t)i * cols;
            double *gi = G + (size_t)i * cols;
            for (uint32_t j = i; j < cols; ++j) hi[j] += xti * (double)xt[j];
            for (uint32_t j = 0u; j < cols; ++j) gi[j] += xti * (double)xr[j];
        }
    }
    for (uint32_t i = 0u; i < cols; ++i) {
        for (uint32_t j = i + 1u; j < cols; ++j) {
            H[(size_t)j * cols + i] = H[(size_t)i * cols + j];
        }
    }
    double tr = 0.0;
    for (uint32_t i = 0u; i < cols; ++i) tr += H[(size_t)i * cols + i];
    const double d_add = (tr / (double)cols) * damp + 1e-8;
    for (uint32_t i = 0u; i < cols; ++i) {
        H[(size_t)i * cols + i] += d_add;
        G[(size_t)i * cols + i] += d_add;
    }

    if (invert_spd_cholesky(H, cols, Hinv) != 0) {
        /* Retry with heavier damping for ill-conditioned calibration batches */
        for (uint32_t i = 0u; i < cols; ++i) {
            H[(size_t)i * cols + i] += d_add * 10.0;
            G[(size_t)i * cols + i] += d_add * 10.0;
        }
        if (invert_spd_cholesky(H, cols, Hinv) != 0) {
            free(H); free(G); free(Hinv); free(M); free(P); free(W_work); free(scales); free(u_vec);
            return SIOQ_ERR_INVALID_ARG;
        }
    }

    /* Step 0 (Qronos): W_star = W * G^T * H_tilde^{-1} */
    for (uint32_t i = 0u; i < cols; ++i) {
        double *pi = P + (size_t)i * cols;
        for (uint32_t k = 0u; k < cols; ++k) {
            const double g_ki = G[(size_t)k * cols + i];
            const double *hk = Hinv + (size_t)k * cols;
            for (uint32_t j = 0u; j < cols; ++j) pi[j] += g_ki * hk[j];
        }
    }
    for (uint32_t r = 0u; r < rows; ++r) {
        const float *wr = W + (size_t)r * cols;
        float *ww = W_work + (size_t)r * cols;
        for (uint32_t j = 0u; j < cols; ++j) {
            double acc = 0.0;
            for (uint32_t i = 0u; i < cols; ++i) acc += (double)wr[i] * P[(size_t)i * cols + j];
            ww[j] = (float)acc;
        }
    }

    /* Step 1: Schur-complement GPTQ column-by-column rounding with dynamic group-entry scale refit */
    memcpy(M, Hinv, (size_t)cols * cols * sizeof(double));
    for (uint32_t j = 0u; j < cols; ++j) {
        if ((j % group_size) == 0u) {
            const uint32_t g = j / group_size;
            for (uint32_t r = 0u; r < rows; ++r) {
                const float *wr = W_work + (size_t)r * cols + j;
                float amax = 1e-12f;
                for (uint32_t i = 0u; i < group_size; ++i) {
                    const float a = fabsf(wr[i]);
                    if (a > amax) amax = a;
                }
                float best_s = amax / (float)qmax;
                float best_e = 1e30f;
                for (int t = 0; t <= 8; ++t) {
                    const float s = (amax * (0.76f + 0.03f * (float)t)) / (float)qmax;
                    const float inv_s = 1.0f / (s + 1e-20f);
                    float e = 0.0f;
                    for (uint32_t i = 0u; i < group_size; ++i) {
                        const float q = rintf(fmaxf(-(float)qmax, fminf((float)qmax, wr[i] * inv_s)));
                        const float d = wr[i] - q * s;
                        e += d * d;
                    }
                    if (e < best_e) { best_e = e; best_s = s; }
                }
                scales[(size_t)r * ng + g] = best_s;
            }
        }
        double mjj = M[(size_t)j * cols + j];
        if (mjj < 1e-12) mjj = 1e-12;
        const double inv_mjj = 1.0 / mjj;
        for (uint32_t k = j + 1u; k < cols; ++k) u_vec[k] = M[(size_t)j * cols + k] * inv_mjj;

        for (uint32_t r = 0u; r < rows; ++r) {
            const float s = scales[(size_t)r * ng + (j / group_size)];
            const float wval = W_work[(size_t)r * cols + j];
            const float q = rintf(fmaxf(-(float)qmax, fminf((float)qmax, wval / (s + 1e-20f))));
            const float qval = q * s;
            out_W_hat[(size_t)r * cols + j] = qval;
            const double err = (double)wval - (double)qval;
            float *ww = W_work + (size_t)r * cols;
            for (uint32_t k = j + 1u; k < cols; ++k) {
                ww[k] -= (float)(err * u_vec[k]);
            }
        }
        for (uint32_t k = j + 1u; k < cols; ++k) {
            const double uk = u_vec[k];
            double *mk = M + (size_t)k * cols;
            const double *mj = M + (size_t)j * cols;
            for (uint32_t l = k; l < cols; ++l) {
                const double v = mk[l] - uk * mj[l];
                mk[l] = v;
                M[(size_t)l * cols + k] = v;
            }
        }
    }

    free(H); free(G); free(Hinv); free(M); free(P); free(W_work); free(scales); free(u_vec);
    return SIOQ_OK;
}

static inline uint8_t nvfp4_f32_to_e2m1(float x) {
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

static inline float nvfp4_e2m1_to_f32(uint8_t c) {
    static const float k_pos[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };
    const float v = k_pos[c & 7u];
    return (c & 8u) ? -v : v;
}

sioq_status_t sioq_nvfp4_osfp4_encode(const float *W,
                                      const float *h_diag,
                                      uint32_t rows, uint32_t cols,
                                      bool use_osfp4_smooth,
                                      uint8_t *out_codes,
                                      uint8_t *out_scales_e4m3,
                                      float *out_tensor_scale,
                                      float *out_col_smooth) {
    if (!W || !out_codes || !out_scales_e4m3 || !out_tensor_scale ||
        rows == 0u || cols == 0u || (cols & 15u) != 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }

    float *W_work = (float *)malloc((size_t)rows * cols * sizeof(float));
    float *smooth = (float *)malloc((size_t)cols * sizeof(float));
    float *h_work = h_diag ? (float *)malloc((size_t)cols * sizeof(float)) : NULL;
    if (!W_work || !smooth || (h_diag && !h_work)) {
        free(W_work); free(smooth); free(h_work);
        return SIOQ_ERR_OOM;
    }

    for (uint32_t c = 0u; c < cols; ++c) smooth[c] = 1.0f;
    if (use_osfp4_smooth && h_diag) {
        for (uint32_t c = 0u; c < cols; ++c) {
            float wmax = 1e-8f;
            for (uint32_t r = 0u; r < rows; ++r) {
                const float a = fabsf(W[(size_t)r * cols + c]);
                if (a > wmax) wmax = a;
            }
            const float xrms = sqrtf(fmaxf(h_diag[c], 1e-10f));
            float s = powf(xrms / (wmax + 1e-6f), 0.35f);
            if (s < 0.25f) s = 0.25f;
            if (s > 4.0f)  s = 4.0f;
            smooth[c] = s;
        }
    }
    if (out_col_smooth) memcpy(out_col_smooth, smooth, (size_t)cols * sizeof(float));

    float amax_t = 0.0f;
    for (uint32_t r = 0u; r < rows; ++r) {
        for (uint32_t c = 0u; c < cols; ++c) {
            const float v = W[(size_t)r * cols + c] * smooth[c];
            W_work[(size_t)r * cols + c] = v;
            const float a = fabsf(v);
            if (isfinite(a) && a > amax_t) amax_t = a;
        }
    }

    if (h_work) {
        double h_mean = 0.0;
        for (uint32_t c = 0u; c < cols; ++c) {
            h_work[c] = fmaxf(h_diag[c], 1e-12f) / (smooth[c] * smooth[c]);
            h_mean += (double)h_work[c];
        }
        h_mean /= (double)cols;
        /* Shrinkage damping prevents a single massive outlier from starving 15 neighbors */
        for (uint32_t c = 0u; c < cols; ++c) {
            h_work[c] = 0.70f * h_work[c] + 0.30f * (float)h_mean;
        }
    }

    float g_scale = (amax_t > 0.0f) ? (amax_t / (6.0f * 256.0f)) : 1.0f;
    if (g_scale < 1e-12f) g_scale = 1.0f;
    *out_tensor_scale = g_scale;

    const uint32_t n_blk = cols >> 4u;
    for (uint32_t r = 0u; r < rows; ++r) {
        for (uint32_t b = 0u; b < n_blk; ++b) {
            const float *w16 = W_work + (size_t)r * cols + (size_t)b * 16u;
            const float *h16 = h_work ? (h_work + (size_t)b * 16u) : NULL;
            float bmax = 0.0f;
            for (uint32_t i = 0u; i < 16u; ++i) {
                const float a = fabsf(w16[i]);
                if (isfinite(a) && a > bmax) bmax = a;
            }
            if (bmax <= 0.0f) {
                out_scales_e4m3[(size_t)r * n_blk + b] = 0u;
                memset(out_codes + (size_t)r * (cols >> 1u) + (size_t)b * 8u, 0, 8u);
                continue;
            }
            const uint8_t c6 = sioq_f32_to_e4m3((bmax / 6.0f) / g_scale) & 0x7Fu;
            const uint8_t c4 = sioq_f32_to_e4m3((bmax / 4.0f) / g_scale) & 0x7Fu;
            int lo = (int)c6 - (h16 ? 6 : 0);
            int hi = ((int)c4 > (int)c6 ? (int)c4 : (int)c6) + (h16 ? 4 : 0);
            if (lo < 1) lo = 1;
            if (hi > 126) hi = 126;

            uint8_t best_sc = c6;
            double best_err = 1e300;
            uint8_t best_nib[16];
            memset(best_nib, 0, sizeof(best_nib));

            for (int cand = lo; cand <= hi; ++cand) {
                /* If no Hessian, evaluate Four-Over-Six {c6, c4} directly */
                if (!h16 && cand != (int)c6 && cand != (int)c4) continue;
                const float s_eff = sioq_e4m3_to_f32((uint8_t)cand) * g_scale;
                if (s_eff <= 1e-20f) continue;
                const float inv_s = 1.0f / s_eff;
                double err = 0.0;
                uint8_t nib[16];
                for (uint32_t i = 0u; i < 16u; ++i) {
                    const uint8_t code = nvfp4_f32_to_e2m1(w16[i] * inv_s);
                    const float rec = nvfp4_e2m1_to_f32(code) * s_eff;
                    const double d = (double)w16[i] - (double)rec;
                    err += (h16 ? (double)h16[i] : 1.0) * d * d;
                    nib[i] = code;
                }
                if (err < best_err) {
                    best_err = err;
                    best_sc = (uint8_t)cand;
                    memcpy(best_nib, nib, sizeof(best_nib));
                }
            }
            out_scales_e4m3[(size_t)r * n_blk + b] = best_sc;
            uint8_t *cdst = out_codes + (size_t)r * (cols >> 1u) + (size_t)b * 8u;
            for (uint32_t i = 0u; i < 8u; ++i) {
                cdst[i] = (uint8_t)((best_nib[2u * i] & 0x0Fu) | ((best_nib[2u * i + 1u] & 0x0Fu) << 4u));
            }
        }
    }

    free(W_work); free(smooth); free(h_work);
    return SIOQ_OK;
}

sioq_status_t sioq_sinq_normalize(const float *W,
                                  uint32_t rows, uint32_t cols,
                                  uint32_t iters,
                                  float *out_W_norm,
                                  float *out_row_scales,
                                  float *out_col_scales) {
    if (!W || !out_W_norm || !out_row_scales || !out_col_scales || rows == 0u || cols == 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    const uint32_t n_it = (iters == 0u) ? 12u : iters;
    memcpy(out_W_norm, W, (size_t)rows * cols * sizeof(float));
    for (uint32_t r = 0u; r < rows; ++r) out_row_scales[r] = 1.0f;
    for (uint32_t c = 0u; c < cols; ++c) out_col_scales[c] = 1.0f;

    for (uint32_t it = 0u; it < n_it; ++it) {
        for (uint32_t c = 0u; c < cols; ++c) {
            double ss = 0.0;
            for (uint32_t r = 0u; r < rows; ++r) {
                const double v = (double)out_W_norm[(size_t)r * cols + c];
                ss += v * v;
            }
            const float std = (float)sqrt(ss / (double)rows + 1e-12);
            out_col_scales[c] *= std;
            const float inv = 1.0f / std;
            for (uint32_t r = 0u; r < rows; ++r) out_W_norm[(size_t)r * cols + c] *= inv;
        }
        for (uint32_t r = 0u; r < rows; ++r) {
            double ss = 0.0;
            float *wrow = out_W_norm + (size_t)r * cols;
            for (uint32_t c = 0u; c < cols; ++c) ss += (double)wrow[c] * (double)wrow[c];
            const float std = (float)sqrt(ss / (double)cols + 1e-12);
            out_row_scales[r] *= std;
            const float inv = 1.0f / std;
            for (uint32_t c = 0u; c < cols; ++c) wrow[c] *= inv;
        }
    }
    return SIOQ_OK;
}

typedef struct {
    uint32_t col;
    double   energy;
} gha_col_t;

static int cmp_gha_col_desc(const void *a, const void *b) {
    const gha_col_t *ea = (const gha_col_t *)a;
    const gha_col_t *eb = (const gha_col_t *)b;
    if (eb->energy > ea->energy) return 1;
    if (eb->energy < ea->energy) return -1;
    return (ea->col < eb->col) ? -1 : 1;
}

sioq_status_t sioq_gha_optimize(const float *W,
                                uint32_t rows, uint32_t cols,
                                uint32_t block_size,
                                uint32_t *out_perm,
                                float *out_signs) {
    if (!W || !out_perm || !out_signs || rows == 0u || cols == 0u ||
        block_size == 0u || (cols % block_size) != 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    const uint32_t n_blk = cols / block_size;
    gha_col_t *col_e = (gha_col_t *)malloc((size_t)cols * sizeof(gha_col_t));
    double *blk_e = (double *)calloc((size_t)n_blk, sizeof(double));
    uint32_t *blk_cnt = (uint32_t *)calloc((size_t)n_blk, sizeof(uint32_t));
    if (!col_e || !blk_e || !blk_cnt) {
        free(col_e); free(blk_e); free(blk_cnt);
        return SIOQ_ERR_OOM;
    }

    /* Compute per-column L2 energy & sort descending */
    for (uint32_t c = 0u; c < cols; ++c) {
        double ss = 0.0;
        for (uint32_t r = 0u; r < rows; ++r) {
            const double v = (double)W[(size_t)r * cols + c];
            ss += v * v;
        }
        col_e[c].col = c;
        col_e[c].energy = ss;
    }
    qsort(col_e, (size_t)cols, sizeof(gha_col_t), cmp_gha_col_desc);

    /* Greedy Longest-Processing-Time (LPT) assignment across blocks so outlier columns
     * spread uniformly across Hadamard blocks rather than colliding in one block! */
    for (uint32_t i = 0u; i < cols; ++i) {
        uint32_t best_b = 0u;
        double min_e = 1e300;
        for (uint32_t b = 0u; b < n_blk; ++b) {
            if (blk_cnt[b] < block_size && blk_e[b] < min_e) {
                min_e = blk_e[b];
                best_b = b;
            }
        }
        const uint32_t dst_pos = best_b * block_size + blk_cnt[best_b];
        out_perm[dst_pos] = col_e[i].col;
        blk_cnt[best_b]++;
        blk_e[best_b] += col_e[i].energy;
    }

    /* Greedy sign balancing within each block to minimize DC / low-frequency Hadamard spikes */
    for (uint32_t b = 0u; b < n_blk; ++b) {
        double running = 0.0;
        for (uint32_t j = 0u; j < block_size; ++j) {
            const uint32_t pos = b * block_size + j;
            const uint32_t col = out_perm[pos];
            double col_sum = 0.0;
            for (uint32_t r = 0u; r < rows; ++r) col_sum += (double)W[(size_t)r * cols + col];
            if ((running >= 0.0 && col_sum >= 0.0) || (running < 0.0 && col_sum < 0.0)) {
                out_signs[pos] = -1.0f;
                running -= col_sum;
            } else {
                out_signs[pos] = 1.0f;
                running += col_sum;
            }
        }
    }

    free(col_e); free(blk_e); free(blk_cnt);
    return SIOQ_OK;
}
