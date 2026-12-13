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
    if (tcfg->codebook != SIOQ_CB_POP25) {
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
