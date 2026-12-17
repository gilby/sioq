#if defined(__APPLE__) && !defined(SIOQ_NO_ACCELERATE)
#define SIOQ_USE_ACCELERATE 1
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#else
#define SIOQ_USE_ACCELERATE 0
#endif

#include "sioq_trellis.h"
#include "sioq_math.h"
#include "../core/sioq_hardening.h"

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
    if (hcfg && (hcfg->num_passes >= 2u ||
                 (hcfg->scale_mode != SIOQ_SCALE_NONE && hcfg->scale_mode != SIOQ_SCALE_TILE128_FP16) ||
                 hcfg->no_rotation || hcfg->diag_h_out != NULL ||
                 hcfg->use_rot_blocks || hcfg->row_contig_ring)) {
        return sioq_hessian_quantize_matrix_ex(W, H_cols_x_cols, NULL, rows, cols, tcfg, hcfg,
                                               rot_seed_left, rot_seed_right, out_striped,
                                               (uint8_t *)out_tile_scales_f16, out_open_seeds, out_stats);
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

    /* Step 3: Live-diagonal damped Cholesky H_rot_damped = L * L^T with dead-column zeroing.
     * Dead columns (H_ii <= 1e-30) are decoupled (off-diagonals zeroed) so unrouted MoE
     * channels neither corrupt damping nor propagate spurious cross-column error. */
    double live_sum = 0.0;
    uint32_t live_cnt = 0u;
    for (uint32_t i = 0; i < cols; i++) {
        const double di = H_rot_orig[(size_t)i * cols + i];
        if (di > 1e-30) {
            live_sum += di;
            live_cnt++;
        } else {
            for (uint32_t j = 0; j < cols; j++) {
                H_rot_orig[(size_t)i * cols + j] = 0.0;
                H_rot_orig[(size_t)j * cols + i] = 0.0;
            }
        }
    }
    const double mean_diag = (live_cnt > 0u) ? (live_sum / (double)live_cnt) : 0.0;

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

/* =========================================================================
 * SIOQ v0.9.5: Two-Sided H_in / H_out LDLQ & Full-H_in HSQ4 Encoders (+0 B)
 * ========================================================================= */

static bool factor_damped_cholesky_live(double *H_sym_inout, uint32_t n, double damp_ratio, double *L_out) {
    /* Enforce symmetry + dead-column/row zeroing + live-diagonal damping */
    double live_sum = 0.0;
    uint32_t live_cnt = 0u;
    for (uint32_t i = 0u; i < n; ++i) {
        for (uint32_t j = i + 1u; j < n; ++j) {
            const double avg = 0.5 * (H_sym_inout[(size_t)i * n + j] + H_sym_inout[(size_t)j * n + i]);
            H_sym_inout[(size_t)i * n + j] = avg;
            H_sym_inout[(size_t)j * n + i] = avg;
        }
    }
    for (uint32_t i = 0u; i < n; ++i) {
        const double di = H_sym_inout[(size_t)i * n + i];
        if (di > 1e-30) {
            live_sum += di;
            live_cnt++;
        } else {
            for (uint32_t j = 0u; j < n; ++j) {
                H_sym_inout[(size_t)i * n + j] = 0.0;
                H_sym_inout[(size_t)j * n + i] = 0.0;
            }
        }
    }
    if (live_cnt == 0u) return false;
    double damp = damp_ratio * (live_sum / (double)live_cnt);
    if (damp < 1e-12) damp = 1e-12;

    int info = -1;
    for (int attempt = 0; attempt < 10; ++attempt) {
        memcpy(L_out, H_sym_inout, (size_t)n * n * sizeof(double));
        for (uint32_t i = 0u; i < n; ++i) L_out[(size_t)i * n + i] += damp;
#if SIOQ_USE_ACCELERATE
        __LAPACK_int n_lap = (__LAPACK_int)n;
        __LAPACK_int info_lap = -1;
        dpotrf_("U", &n_lap, L_out, &n_lap, &info_lap);
        info = (int)info_lap;
#else
        info = sioq_dpotrf_lower(n, L_out, n);
#endif
        if (info == 0) break;
        damp *= 4.0;
    }
    if (info != 0) return false;
    for (uint32_t i = 0u; i < n; ++i) {
        for (uint32_t j = i + 1u; j < n; ++j) L_out[(size_t)i * n + j] = 0.0;
    }
    return true;
}

/* Solve L^T * X = B in-place where L is [m x m] lower-triangular (upper-triangular L^T) and X is [m x n] */
static void solve_left_lower_T(uint32_t m, uint32_t n, const double *L, uint32_t ldl, double *B, uint32_t ldb) {
    for (int ii = (int)m - 1; ii >= 0; --ii) {
        const uint32_t i = (uint32_t)ii;
        const double lii = L[(size_t)i * ldl + i];
        const double inv_lii = (fabs(lii) > 1e-30) ? (1.0 / lii) : 0.0;
        double *bi = B + (size_t)i * ldb;
        for (uint32_t k = i + 1u; k < m; ++k) {
            const double lki = L[(size_t)k * ldl + i];
            const double *bk = B + (size_t)k * ldb;
            for (uint32_t c = 0u; c < n; ++c) bi[c] -= lki * bk[c];
        }
        for (uint32_t c = 0u; c < n; ++c) bi[c] *= inv_lii;
    }
}

/* Solve X * L = B in-place where L is [n x n] lower-triangular and X is [m x n] */
static void solve_right_lower(uint32_t m, uint32_t n, const double *L, uint32_t ldl, double *B, uint32_t ldb) {
    for (uint32_t r = 0u; r < m; ++r) {
        double *br = B + (size_t)r * ldb;
        for (int ji = (int)n - 1; ji >= 0; --ji) {
            const uint32_t j = (uint32_t)ji;
            double sum = br[j];
            for (uint32_t p = j + 1u; p < n; ++p) sum -= br[p] * L[(size_t)p * ldl + j];
            const double ljj = L[(size_t)j * ldl + j];
            br[j] = (fabs(ljj) > 1e-30) ? (sum / ljj) : 0.0;
        }
    }
}

/* Solve L * X = B in-place where L is [m x m] lower-triangular and X is [m x n] */
static void solve_left_lower(uint32_t m, uint32_t n, const double *L, uint32_t ldl, double *B, uint32_t ldb) {
    for (uint32_t i = 0u; i < m; ++i) {
        const double lii = L[(size_t)i * ldl + i];
        const double inv_lii = (fabs(lii) > 1e-30) ? (1.0 / lii) : 0.0;
        double *bi = B + (size_t)i * ldb;
        for (uint32_t k = 0u; k < i; ++k) {
            const double lik = L[(size_t)i * ldl + k];
            const double *bk = B + (size_t)k * ldb;
            for (uint32_t c = 0u; c < n; ++c) bi[c] -= lik * bk[c];
        }
        for (uint32_t c = 0u; c < n; ++c) bi[c] *= inv_lii;
    }
}

/* Solve X * L^T = B in-place where L is [n x n] lower-triangular (L^T upper) and X is [m x n] */
static void solve_right_lower_T(uint32_t m, uint32_t n, const double *L, uint32_t ldl, double *B, uint32_t ldb) {
    for (uint32_t r = 0u; r < m; ++r) {
        double *br = B + (size_t)r * ldb;
        for (uint32_t j = 0u; j < n; ++j) {
            double sum = br[j];
            const double *lj = L + (size_t)j * ldl;
            for (uint32_t p = 0u; p < j; ++p) sum -= br[p] * lj[p];
            const double ljj = lj[j];
            br[j] = (fabs(ljj) > 1e-30) ? (sum / ljj) : 0.0;
        }
    }
}

/* Cholesky factor of a dense [n x n] SPD matrix A into lower-triangular L (A = L * L^T). */
static bool factor_spd_block(const double *A, uint32_t lda, uint32_t n, double *L_out) {
    for (uint32_t i = 0u; i < n; ++i) {
        memcpy(L_out + (size_t)i * n, A + (size_t)i * lda, (size_t)n * sizeof(double));
    }
    int info = -1;
#if SIOQ_USE_ACCELERATE
    __LAPACK_int n_lap = (__LAPACK_int)n;
    __LAPACK_int info_lap = -1;
    dpotrf_("U", &n_lap, L_out, &n_lap, &info_lap);
    info = (int)info_lap;
#else
    info = sioq_dpotrf_lower(n, L_out, n);
#endif
    if (info != 0) return false;
    for (uint32_t i = 0u; i < n; ++i) {
        for (uint32_t j = i + 1u; j < n; ++j) L_out[(size_t)i * n + j] = 0.0;
    }
    return true;
}

/* Damped Cholesky returning exact damping applied (so caller can reconstruct H_damped = H + damp*I). */
static bool factor_damped_cholesky_live_ex(double *H_sym_inout, uint32_t n, double damp_ratio,
                                           double *L_out, double *out_damp) {
    double live_sum = 0.0;
    uint32_t live_cnt = 0u;
    for (uint32_t i = 0u; i < n; ++i) {
        for (uint32_t j = i + 1u; j < n; ++j) {
            const double avg = 0.5 * (H_sym_inout[(size_t)i * n + j] + H_sym_inout[(size_t)j * n + i]);
            H_sym_inout[(size_t)i * n + j] = avg;
            H_sym_inout[(size_t)j * n + i] = avg;
        }
    }
    for (uint32_t i = 0u; i < n; ++i) {
        const double di = H_sym_inout[(size_t)i * n + i];
        if (di > 1e-30) {
            live_sum += di;
            live_cnt++;
        } else {
            for (uint32_t j = 0u; j < n; ++j) {
                H_sym_inout[(size_t)i * n + j] = 0.0;
                H_sym_inout[(size_t)j * n + i] = 0.0;
            }
        }
    }
    if (live_cnt == 0u) {
        if (out_damp) *out_damp = 0.0;
        return false;
    }
    double damp = damp_ratio * (live_sum / (double)live_cnt);
    if (damp < 1e-12) damp = 1e-12;

    int info = -1;
    for (int attempt = 0; attempt < 10; ++attempt) {
        memcpy(L_out, H_sym_inout, (size_t)n * n * sizeof(double));
        for (uint32_t i = 0u; i < n; ++i) L_out[(size_t)i * n + i] += damp;
#if SIOQ_USE_ACCELERATE
        __LAPACK_int n_lap = (__LAPACK_int)n;
        __LAPACK_int info_lap = -1;
        dpotrf_("U", &n_lap, L_out, &n_lap, &info_lap);
        info = (int)info_lap;
#else
        info = sioq_dpotrf_lower(n, L_out, n);
#endif
        if (info == 0) break;
        damp *= 4.0;
    }
    if (info != 0) {
        if (out_damp) *out_damp = 0.0;
        return false;
    }
    for (uint32_t i = 0u; i < n; ++i) {
        for (uint32_t j = i + 1u; j < n; ++j) L_out[(size_t)i * n + j] = 0.0;
    }
    if (out_damp) *out_damp = damp;
    return true;
}

static inline void dgemm_nn_wrap(uint32_t m, uint32_t n, uint32_t k,
                                 const double *A, uint32_t lda,
                                 const double *B, uint32_t ldb,
                                 double *C, uint32_t ldc,
                                 double beta) {
#if SIOQ_USE_ACCELERATE
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                (int)m, (int)n, (int)k,
                1.0, A, (int)lda, B, (int)ldb, beta, C, (int)ldc);
#else
    for (uint32_t i = 0u; i < m; ++i) {
        double *ci = C + (size_t)i * ldc;
        if (beta == 0.0) {
            memset(ci, 0, (size_t)n * sizeof(double));
        } else if (beta != 1.0) {
            for (uint32_t j = 0u; j < n; ++j) ci[j] *= beta;
        }
        const double *ai = A + (size_t)i * lda;
        for (uint32_t p = 0u; p < k; ++p) {
            const double aip = ai[p];
            if (aip == 0.0) continue;
            const double *bp = B + (size_t)p * ldb;
            for (uint32_t j = 0u; j < n; ++j) ci[j] += aip * bp[j];
        }
    }
#endif
}

/* Encode one 128x128 target tile W_tgt into candidate striped bytes, scales, and residual E_cand = W_orig - Q.
 * Supports TILE128_FP16, TRELLIS_ROW_U4_G128 (using fixed row super_f16), and TRELLIS_G128_F16. */
static sioq_status_t encode_hessian_tile_128(const float *W_tgt,
                                             const float *W_orig_base, uint32_t cols,
                                             uint32_t r0, uint32_t tc,
                                             const sioq_trellis_cfg_t *tcfg,
                                             const float *lut, float cb_rms,
                                             sioq_scale_mode_t scale_mode,
                                             const float *row_super_f32,
                                             uint8_t *cand_striped_4sg,
                                             uint16_t *cand_tile_scale_f16,
                                             uint8_t *cand_u4_128,
                                             uint16_t *cand_g128_f16_128,
                                             uint16_t *cand_seeds_128,
                                             double *cand_E_128x128) {
    const uint32_t nw = (uint32_t)tcfg->rate_q4;
    const size_t sg_bytes = hessian_group_bytes(tcfg->rate_q4);
    uint32_t lane_words[32u * 20u];
    uint32_t striped_sg[32u * 20u];
    float q_dec[128];

    uint16_t tile_sc_f16 = 0u;
    float tile_sc = 0.0f;
    if (scale_mode == SIOQ_SCALE_TILE128_FP16) {
        tile_sc_f16 = choose_block_tile_scale_f16(W_tgt, 128u, tcfg, lut);
        tile_sc = sioq_f16_to_f32(tile_sc_f16);
        *cand_tile_scale_f16 = tile_sc_f16;
    }

    for (uint32_t r_sub = 0u; r_sub < 4u; ++r_sub) {
        for (uint32_t lane = 0u; lane < 32u; ++lane) {
            const uint32_t lr = r_sub * 32u + lane;
            const uint32_t gr = r0 + lr;
            const float *wt = W_tgt + (size_t)lr * 128u;
            uint32_t *dst_w = lane_words + (size_t)lane * nw;
            uint16_t seed = 0u;
            bool closed = false;
            float sc = tile_sc;
            uint8_t nib = 0u;
            uint16_t g128_h = 0u;

            if (scale_mode == SIOQ_SCALE_TRELLIS_ROW_U4_G128) {
                const float sup = row_super_f32[gr];
                double ss = 0.0;
                for (uint32_t c = 0u; c < 128u; ++c) ss += (double)wt[c] * (double)wt[c];
                const float raw_sc = (float)sqrt(ss / 128.0) / cb_rms;
                int32_t m = (sup > 1e-12f) ? sioq_rne_clamp_i32(16.0f * raw_sc / sup, 1, 16) : 1;
                nib = (uint8_t)(m - 1);
                sc = sup * ((float)m * 0.0625f);
            } else if (scale_mode == SIOQ_SCALE_TRELLIS_G128_F16) {
                double ss = 0.0;
                for (uint32_t c = 0u; c < 128u; ++c) ss += (double)wt[c] * (double)wt[c];
                const float raw_sc = (float)sqrt(ss / 128.0) / cb_rms;
                sioq_status_t sst = sioq_encode_scale_f16(raw_sc, &g128_h);
                if (sst != SIOQ_OK) return sst;
                sc = sioq_f16_to_f32(g128_h);
            }

            sioq_status_t st = sioq_trellis_encode_128(wt, tcfg, lut, sc, dst_w, &seed, &closed);
            if (st != SIOQ_OK) return st;

            /* Closed-form LS refit for per-1x128 scale modes (exact quantized U4 / FP16) */
            if (scale_mode != SIOQ_SCALE_TILE128_FP16 && sc > 0.0f) {
                sioq_trellis_decode_128(dst_w, seed, tcfg, lut, 1.0f, q_dec);
                double num = 0.0, den = 0.0;
                for (uint32_t c = 0u; c < 128u; ++c) {
                    num += (double)wt[c] * (double)q_dec[c];
                    den += (double)q_dec[c] * (double)q_dec[c];
                }
                if (den > 1e-24 && num > 0.0) {
                    const float ls_sc = (float)(num / den);
                    if (scale_mode == SIOQ_SCALE_TRELLIS_ROW_U4_G128) {
                        const float sup = row_super_f32[gr];
                        int32_t m_ls = (sup > 1e-12f) ? sioq_rne_clamp_i32(16.0f * ls_sc / sup, 1, 16) : 1;
                        const float sc_ls = sup * ((float)m_ls * 0.0625f);
                        double e_old = 0.0, e_new = 0.0;
                        for (uint32_t c = 0u; c < 128u; ++c) {
                            const double d0 = (double)wt[c] - (double)(q_dec[c] * sc);
                            const double d1 = (double)wt[c] - (double)(q_dec[c] * sc_ls);
                            e_old += d0 * d0;
                            e_new += d1 * d1;
                        }
                        if (e_new < e_old) {
                            nib = (uint8_t)(m_ls - 1);
                            sc = sc_ls;
                        }
                    } else if (scale_mode == SIOQ_SCALE_TRELLIS_G128_F16) {
                        uint16_t rh = 0u;
                        if (sioq_encode_scale_f16(ls_sc, &rh) == SIOQ_OK) {
                            g128_h = rh;
                            sc = sioq_f16_to_f32(rh);
                        }
                    }
                }
                for (uint32_t c = 0u; c < 128u; ++c) q_dec[c] *= sc;
            } else {
                sioq_trellis_decode_128(dst_w, seed, tcfg, lut, sc, q_dec);
            }

            if (scale_mode == SIOQ_SCALE_TRELLIS_ROW_U4_G128) cand_u4_128[lr] = nib;
            else if (scale_mode == SIOQ_SCALE_TRELLIS_G128_F16) cand_g128_f16_128[lr] = g128_h;
            if (cand_seeds_128) cand_seeds_128[lr] = seed;

            const float *w_orig = W_orig_base + (size_t)gr * cols + (size_t)tc * 128u;
            double *er = cand_E_128x128 + (size_t)lr * 128u;
            for (uint32_t c = 0u; c < 128u; ++c) er[c] = (double)w_orig[c] - (double)q_dec[c];
        }
        sioq_stripe_pack_32x128(lane_words, tcfg->rate_q4, striped_sg);
        memcpy(cand_striped_4sg + (size_t)r_sub * sg_bytes, striped_sg, sg_bytes);
    }
    return SIOQ_OK;
}

static inline void commit_hessian_tile_128(uint32_t tr, uint32_t tc,
                                           uint32_t rows, uint32_t cols, uint32_t tc_cnt,
                                           size_t sg_bytes, sioq_scale_mode_t scale_mode,
                                           bool open_chain,
                                           const uint8_t *cand_striped_4sg,
                                           uint16_t cand_tile_scale_f16,
                                           const uint8_t *cand_u4_128,
                                           const uint16_t *cand_g128_f16_128,
                                           const uint16_t *cand_seeds_128,
                                           const double *cand_E_128x128,
                                           uint8_t *out_striped,
                                           uint8_t *out_scales,
                                           uint16_t *out_open_seeds,
                                           double *E_rot) {
    const uint32_t r0 = tr * 128u;
    for (uint32_t r_sub = 0u; r_sub < 4u; ++r_sub) {
        const uint32_t sg_row = tr * 4u + r_sub;
        memcpy(out_striped + ((size_t)sg_row * tc_cnt + tc) * sg_bytes,
               cand_striped_4sg + (size_t)r_sub * sg_bytes, sg_bytes);
    }
    if (scale_mode == SIOQ_SCALE_TILE128_FP16) {
        ((uint16_t *)out_scales)[(size_t)tr * tc_cnt + tc] = cand_tile_scale_f16;
    } else if (scale_mode == SIOQ_SCALE_TRELLIS_ROW_U4_G128) {
        const size_t sub_row_bytes = (tc_cnt + 1u) >> 1u;
        uint8_t *out_u4 = out_scales + (size_t)rows * sizeof(uint16_t);
        for (uint32_t lr = 0u; lr < 128u; ++lr) {
            uint8_t *u4_row = out_u4 + (size_t)(r0 + lr) * sub_row_bytes;
            const uint8_t nib = cand_u4_128[lr] & 0x0Fu;
            if (tc & 1u) u4_row[tc >> 1u] = (uint8_t)((u4_row[tc >> 1u] & 0x0Fu) | (nib << 4u));
            else         u4_row[tc >> 1u] = (uint8_t)((u4_row[tc >> 1u] & 0xF0u) | nib);
        }
    } else if (scale_mode == SIOQ_SCALE_TRELLIS_G128_F16) {
        uint16_t *out_f16 = (uint16_t *)out_scales;
        for (uint32_t lr = 0u; lr < 128u; ++lr) {
            out_f16[(size_t)(r0 + lr) * tc_cnt + tc] = cand_g128_f16_128[lr];
        }
    }
    if (open_chain && out_open_seeds) {
        for (uint32_t lr = 0u; lr < 128u; ++lr) {
            out_open_seeds[(size_t)(r0 + lr) * tc_cnt + tc] = cand_seeds_128[lr];
        }
    }
    for (uint32_t lr = 0u; lr < 128u; ++lr) {
        memcpy(E_rot + (size_t)(r0 + lr) * cols + (size_t)tc * 128u,
               cand_E_128x128 + (size_t)lr * 128u, 128u * sizeof(double));
    }
}

sioq_status_t sioq_hessian_quantize_matrix_ex(const float *W,
                                              const double *H_in_cols_x_cols,
                                              const double *H_out_rows_x_rows,
                                              uint32_t rows, uint32_t cols,
                                              const sioq_trellis_cfg_t *tcfg,
                                              const sioq_hessian_cfg_t *hcfg,
                                              uint64_t rot_seed_left,
                                              uint64_t rot_seed_right,
                                              uint8_t *out_striped,
                                              uint8_t *out_scales,
                                              uint16_t *out_open_seeds,
                                              sioq_hessian_stats_t *out_stats) {
    if (!W || !H_in_cols_x_cols || !tcfg || !out_striped || !out_scales ||
        rows == 0u || cols == 0u || (rows & 127u) != 0u || (cols & 127u) != 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (!hessian_rate_valid(tcfg->rate_q4) || (tcfg->state_bits != 12u && tcfg->state_bits != 16u) ||
        !sioq_codebook_is_trellis((uint32_t)tcfg->codebook)) {
        return SIOQ_ERR_UNSUPPORTED;
    }
    if (tcfg->open_chain && !out_open_seeds) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (sioq_validate_finite_f32(W, (size_t)rows * cols) != SIOQ_OK) {
        return SIOQ_ERR_INVALID_ARG;
    }

    sioq_scale_mode_t scale_mode = (hcfg && hcfg->scale_mode != SIOQ_SCALE_NONE)
                                       ? hcfg->scale_mode
                                       : SIOQ_SCALE_TILE128_FP16;
    if (scale_mode != SIOQ_SCALE_TILE128_FP16 &&
        scale_mode != SIOQ_SCALE_TRELLIS_ROW_U4_G128 &&
        scale_mode != SIOQ_SCALE_TRELLIS_G128_F16) {
        return SIOQ_ERR_INVALID_ARG;
    }

    uint32_t num_passes = (hcfg && hcfg->num_passes > 0u) ? hcfg->num_passes : 1u;
    if (num_passes > 8u) num_passes = 8u;
    const double damp_ratio = (hcfg && hcfg->damp_ratio > 0.0f) ? (double)hcfg->damp_ratio : 0.01;
    const bool use_block_ldl = hcfg ? hcfg->use_block_ldl : true;
    const bool no_rot = hcfg ? hcfg->no_rotation : false;
    const bool use_rot_blocks = hcfg ? hcfg->use_rot_blocks : false;
    const bool row_contig_ring = hcfg ? hcfg->row_contig_ring : false;
    if (use_rot_blocks) {
        if ((hcfg->rot_in_log2 != 0u && hcfg->rot_in_log2 != 7u) ||
            (hcfg->rot_out_log2 != 0u && hcfg->rot_out_log2 != 7u)) {
            return SIOQ_ERR_INVALID_ARG;
        }
    }
    const bool rot_cols = use_rot_blocks ? (hcfg->rot_in_log2 == 7u)  : !no_rot;
    const bool rot_rows = use_rot_blocks ? (hcfg->rot_out_log2 == 7u) : !no_rot;
    const double *diag_h_out = (hcfg && !H_out_rows_x_rows) ? hcfg->diag_h_out : NULL;

    const uint32_t tr_cnt = rows >> 7u;
    const uint32_t tc_cnt = cols >> 7u;
    const size_t sg_bytes = hessian_group_bytes(tcfg->rate_q4);
    const uint32_t n_states = 1u << tcfg->state_bits;
    const bool has_full_hout = (H_out_rows_x_rows != NULL);
    const bool has_diag_hout = (!has_full_hout && diag_h_out != NULL);

    float  *lut       = (float  *)malloc((size_t)n_states * sizeof(float));
    float  *sL        = (float  *)malloc((size_t)rows * sizeof(float));
    float  *sR        = (float  *)malloc((size_t)cols * sizeof(float));
    float  *W_rot     = (float  *)malloc((size_t)rows * cols * sizeof(float));
    double *Hin_rot   = (double *)malloc((size_t)cols * cols * sizeof(double));
    double *Lin       = (double *)malloc((size_t)cols * cols * sizeof(double));
    double *Hout_rot  = has_full_hout ? (double *)malloc((size_t)rows * rows * sizeof(double)) : NULL;
    double *Lout      = has_full_hout ? (double *)malloc((size_t)rows * rows * sizeof(double)) : NULL;
    double *Hout_blk  = (has_diag_hout && rot_rows) ? (double *)calloc((size_t)tr_cnt * 128u * 128u, sizeof(double)) : NULL;
    double *Lout_blk  = (has_diag_hout && rot_rows) ? (double *)calloc((size_t)tr_cnt * 128u * 128u, sizeof(double)) : NULL;
    double *diag_out_clean = (has_diag_hout && !rot_rows) ? (double *)malloc((size_t)rows * sizeof(double)) : NULL;
    double *E_rot     = (double *)calloc((size_t)rows * cols, sizeof(double));
    double *F_col     = has_full_hout ? (double *)calloc((size_t)rows * 128u, sizeof(double)) : NULL;
    double *R_tile    = (double *)malloc((size_t)(128u * 128u) * sizeof(double));
    double *O_tile    = (double *)malloc((size_t)(128u * 128u) * sizeof(double));
    double *h_tile    = (double *)malloc((size_t)(128u * 128u) * sizeof(double));
    float  *w_tile    = (float  *)malloc((size_t)(128u * 128u) * sizeof(float));
    float  *W_tgt     = (float  *)malloc((size_t)(128u * 128u) * sizeof(float));
    float  *row_sup   = (scale_mode == SIOQ_SCALE_TRELLIS_ROW_U4_G128)
                            ? (float *)calloc((size_t)rows, sizeof(float)) : NULL;
    uint8_t *cand_str = (uint8_t *)malloc(4u * sg_bytes);
    double  *cand_E   = (double *)malloc((size_t)(128u * 128u) * sizeof(double));

    if (!lut || !sL || !sR || !W_rot || !Hin_rot || !Lin || !E_rot ||
        !R_tile || !O_tile || !h_tile || !w_tile || !W_tgt || !cand_str || !cand_E ||
        (has_full_hout && (!Hout_rot || !Lout || !F_col)) ||
        (has_diag_hout && rot_rows && (!Hout_blk || !Lout_blk)) ||
        (has_diag_hout && !rot_rows && !diag_out_clean) ||
        (scale_mode == SIOQ_SCALE_TRELLIS_ROW_U4_G128 && !row_sup)) {
        free(lut); free(sL); free(sR); free(W_rot); free(Hin_rot); free(Lin);
        free(Hout_rot); free(Lout); free(Hout_blk); free(Lout_blk); free(diag_out_clean);
        free(E_rot); free(F_col); free(R_tile); free(O_tile); free(h_tile);
        free(w_tile); free(W_tgt); free(row_sup); free(cand_str); free(cand_E);
        return SIOQ_ERR_OOM;
    }

    if (tcfg->state_bits == 12u) sioq_codebook_fill_lut12(tcfg->codebook, lut);
    else                         sioq_codebook_fill_lut16(tcfg->codebook, lut);

    double cb_sq = 0.0;
    uint32_t cb_cnt = 0u;
    for (uint32_t i = 0u; i < n_states; i += 16u) {
        cb_sq += (double)lut[i] * (double)lut[i];
        cb_cnt++;
    }
    const float cb_rms = (cb_cnt > 0u && cb_sq > 0.0) ? (float)sqrt(cb_sq / (double)cb_cnt) : 1.0f;

    if (rot_rows) sioq_gen_signs(rot_seed_left, rows, sL);
    if (rot_cols) sioq_gen_signs(rot_seed_right, cols, sR);

    /* Forward rotate W (supports 0-sided, 1-sided output-only, 1-sided input-only, or 2-sided FWHT-128) */
    memcpy(W_rot, W, (size_t)rows * cols * sizeof(float));
    if (rot_rows && rot_cols) {
        for (uint32_t tr = 0u; tr < tr_cnt; ++tr) {
            for (uint32_t tc = 0u; tc < tc_cnt; ++tc) {
                for (uint32_t r = 0u; r < 128u; ++r) {
                    memcpy(w_tile + (size_t)r * 128u,
                           W + (size_t)(tr * 128u + r) * cols + (size_t)tc * 128u, 128u * sizeof(float));
                }
                sioq_fwht128_2d_forward(w_tile, sL + (size_t)tr * 128u, sR + (size_t)tc * 128u);
                for (uint32_t r = 0u; r < 128u; ++r) {
                    memcpy(W_rot + (size_t)(tr * 128u + r) * cols + (size_t)tc * 128u,
                           w_tile + (size_t)r * 128u, 128u * sizeof(float));
                }
            }
        }
    } else if (rot_rows || rot_cols) {
        sioq_status_t rst = sioq_fwht_2d_wide_forward(
            W_rot, rows, cols, rot_cols ? 128u : 1u, rot_rows ? 128u : 1u,
            rot_cols ? sR : NULL, rot_rows ? sL : NULL);
        if (rst != SIOQ_OK) {
            free(lut); free(sL); free(sR); free(W_rot); free(Hin_rot); free(Lin);
            free(Hout_rot); free(Lout); free(Hout_blk); free(Lout_blk); free(diag_out_clean);
            free(E_rot); free(F_col); free(R_tile); free(O_tile); free(h_tile);
            free(w_tile); free(W_tgt); free(row_sup); free(cand_str); free(cand_E);
            return rst;
        }
    }

    /* Forward rotate H_in iff cols axis is rotated */
    if (rot_cols) {
        for (uint32_t bi = 0u; bi < tc_cnt; ++bi) {
            for (uint32_t bj = 0u; bj < tc_cnt; ++bj) {
                for (uint32_t r = 0u; r < 128u; ++r) {
                    memcpy(h_tile + (size_t)r * 128u,
                           H_in_cols_x_cols + (size_t)(bi * 128u + r) * cols + (size_t)bj * 128u, 128u * sizeof(double));
                }
                fwht128_2d_forward_f64(h_tile, sR + (size_t)bi * 128u, sR + (size_t)bj * 128u);
                for (uint32_t r = 0u; r < 128u; ++r) {
                    memcpy(Hin_rot + (size_t)(bi * 128u + r) * cols + (size_t)bj * 128u,
                           h_tile + (size_t)r * 128u, 128u * sizeof(double));
                }
            }
        }
    } else {
        memcpy(Hin_rot, H_in_cols_x_cols, (size_t)cols * cols * sizeof(double));
    }

    /* Forward rotate H_out / diag_h_out iff rows axis is rotated */
    if (has_full_hout) {
        if (rot_rows) {
            for (uint32_t bi = 0u; bi < tr_cnt; ++bi) {
                for (uint32_t bj = 0u; bj < tr_cnt; ++bj) {
                    for (uint32_t r = 0u; r < 128u; ++r) {
                        memcpy(h_tile + (size_t)r * 128u,
                               H_out_rows_x_rows + (size_t)(bi * 128u + r) * rows + (size_t)bj * 128u, 128u * sizeof(double));
                    }
                    fwht128_2d_forward_f64(h_tile, sL + (size_t)bi * 128u, sL + (size_t)bj * 128u);
                    for (uint32_t r = 0u; r < 128u; ++r) {
                        memcpy(Hout_rot + (size_t)(bi * 128u + r) * rows + (size_t)bj * 128u,
                               h_tile + (size_t)r * 128u, 128u * sizeof(double));
                    }
                }
            }
        } else {
            memcpy(Hout_rot, H_out_rows_x_rows, (size_t)rows * rows * sizeof(double));
        }
    } else if (has_diag_hout) {
        if (rot_rows) {
            double dsum = 0.0;
            uint32_t dcnt = 0u;
            for (uint32_t r = 0u; r < rows; ++r) {
                if (isfinite(diag_h_out[r]) && diag_h_out[r] > 1e-30) { dsum += diag_h_out[r]; dcnt++; }
            }
            const double dd = (dcnt > 0u) ? fmax(damp_ratio * (dsum / (double)dcnt), 1e-12) : 1.0;
            for (uint32_t tr = 0u; tr < tr_cnt; ++tr) {
                double *hb = Hout_blk + (size_t)tr * 128u * 128u;
                memset(hb, 0, (size_t)(128u * 128u) * sizeof(double));
                for (uint32_t r = 0u; r < 128u; ++r) {
                    const double dv = diag_h_out[tr * 128u + r];
                    hb[(size_t)r * 128u + r] = ((isfinite(dv) && dv > 1e-30) ? dv : 0.0) + dd;
                }
                fwht128_2d_forward_f64(hb, sL + (size_t)tr * 128u, sL + (size_t)tr * 128u);
                factor_spd_block(hb, 128u, 128u, Lout_blk + (size_t)tr * 128u * 128u);
            }
        } else {
            double dsum = 0.0;
            uint32_t dcnt = 0u;
            for (uint32_t r = 0u; r < rows; ++r) {
                const double v = (isfinite(diag_h_out[r]) && diag_h_out[r] > 1e-30) ? diag_h_out[r] : 0.0;
                diag_out_clean[r] = v;
                if (v > 0.0) { dsum += v; dcnt++; }
            }
            const double dd = (dcnt > 0u) ? fmax(damp_ratio * (dsum / (double)dcnt), 1e-12) : 1.0;
            for (uint32_t r = 0u; r < rows; ++r) diag_out_clean[r] += dd;
        }
    }

    double damp_in = 0.0, damp_out = 0.0;
    const bool has_hin  = factor_damped_cholesky_live_ex(Hin_rot, cols, damp_ratio, Lin, &damp_in);
    const bool has_hout = has_full_hout ? factor_damped_cholesky_live_ex(Hout_rot, rows, damp_ratio, Lout, &damp_out) : false;

    /* Initialize ROW_U4_G128 row super-scales with hardened FP16 encoding */
    if (scale_mode == SIOQ_SCALE_TRELLIS_ROW_U4_G128) {
        const size_t sub_row_bytes = (tc_cnt + 1u) >> 1u;
        uint16_t *out_f16 = (uint16_t *)out_scales;
        uint8_t  *out_u4  = out_scales + (size_t)rows * sizeof(uint16_t);
        memset(out_u4, 0, (size_t)rows * sub_row_bytes);
        for (uint32_t r = 0u; r < rows; ++r) {
            float max_b = 0.0f;
            for (uint32_t tc = 0u; tc < tc_cnt; ++tc) {
                const float *w128 = W_rot + (size_t)r * cols + (size_t)tc * 128u;
                double ss = 0.0;
                for (uint32_t c = 0u; c < 128u; ++c) ss += (double)w128[c] * (double)w128[c];
                const float sc = (float)sqrt(ss / 128.0) / cb_rms;
                if (sc > max_b) max_b = sc;
            }
            uint16_t sup_h = 0u;
            /* Small 1.03x headroom so LDLQ error-compensated targets do not clip at U4=16 */
            const float raw_sup = (max_b * 1.03f <= 65504.0f) ? (max_b * 1.03f) : max_b;
            sioq_status_t sst = sioq_encode_scale_f16(raw_sup, &sup_h);
            if (sst != SIOQ_OK) {
                free(lut); free(sL); free(sR); free(W_rot); free(Hin_rot); free(Lin);
                free(Hout_rot); free(Lout); free(Hout_blk); free(Lout_blk); free(diag_out_clean);
                free(E_rot); free(F_col); free(R_tile); free(O_tile); free(h_tile);
                free(w_tile); free(W_tgt); free(row_sup); free(cand_str); free(cand_E);
                return sst;
            }
            out_f16[r] = sup_h;
            row_sup[r] = sioq_f16_to_f32(sup_h);
        }
    }

    uint8_t  cand_u4[128];
    uint16_t cand_g128_h[128];
    uint16_t cand_seeds[128];
    uint16_t cand_tile_sc = 0u;
    sioq_status_t st = SIOQ_OK;

    /* Pass 1: Reverse 1-sided or 2-sided block-128 LDLQ sweep */
    for (int tc_i = (int)tc_cnt - 1; tc_i >= 0 && st == SIOQ_OK; --tc_i) {
        const uint32_t tc = (uint32_t)tc_i;
        const uint32_t next_col = (tc + 1u) * 128u;
        const uint32_t rem_cols = cols - next_col;
        const double *Lin_bb = Lin + (size_t)(tc * 128u) * cols + (size_t)tc * 128u;
        if (F_col) memset(F_col, 0, (size_t)rows * 128u * sizeof(double));

        for (int tr_i = (int)tr_cnt - 1; tr_i >= 0 && st == SIOQ_OK; --tr_i) {
            const uint32_t tr = (uint32_t)tr_i;
            const uint32_t r0 = tr * 128u;

            memset(R_tile, 0, (size_t)(128u * 128u) * sizeof(double));
            if (use_block_ldl && has_hin && rem_cols > 0u) {
                dgemm_nn_wrap(128u, 128u, rem_cols,
                              E_rot + (size_t)r0 * cols + next_col, cols,
                              Lin + (size_t)next_col * cols + (size_t)tc * 128u, cols,
                              R_tile, 128u, 0.0);
            }

            memset(O_tile, 0, (size_t)(128u * 128u) * sizeof(double));
            if (use_block_ldl && has_hout && tr + 1u < tr_cnt) {
                const uint32_t next_row = (tr + 1u) * 128u;
                for (uint32_t i = next_row; i < rows; ++i) {
                    const double *li = Lout + (size_t)i * rows + (size_t)r0;
                    const double *fi = F_col + (size_t)i * 128u;
                    for (uint32_t r = 0u; r < 128u; ++r) {
                        const double lv = li[r];
                        double *orow = O_tile + (size_t)r * 128u;
                        for (uint32_t c = 0u; c < 128u; ++c) orow[c] += lv * fi[c];
                    }
                }
                solve_left_lower_T(128u, 128u, Lout + (size_t)r0 * rows + (size_t)r0, rows, O_tile, 128u);
                if (has_hin) solve_right_lower(128u, 128u, Lin_bb, cols, O_tile, 128u);
            }

            double R_solved[128u * 128u];
            memcpy(R_solved, R_tile, sizeof(R_solved));
            if (use_block_ldl && has_hin && rem_cols > 0u) {
                solve_right_lower(128u, 128u, Lin_bb, cols, R_solved, 128u);
            }
            for (uint32_t r = 0u; r < 128u; ++r) {
                const float *wr = W_rot + (size_t)(r0 + r) * cols + (size_t)tc * 128u;
                for (uint32_t c = 0u; c < 128u; ++c) {
                    W_tgt[(size_t)r * 128u + c] = wr[c] + (float)(R_solved[(size_t)r * 128u + c] + O_tile[(size_t)r * 128u + c]);
                }
            }

            st = encode_hessian_tile_128(W_tgt, W_rot, cols, r0, tc, tcfg, lut, cb_rms,
                                         scale_mode, row_sup, cand_str, &cand_tile_sc,
                                         cand_u4, cand_g128_h, tcfg->open_chain ? cand_seeds : NULL, cand_E);
            if (st != SIOQ_OK) break;

            commit_hessian_tile_128(tr, tc, rows, cols, tc_cnt, sg_bytes, scale_mode, tcfg->open_chain,
                                    cand_str, cand_tile_sc, cand_u4, cand_g128_h, cand_seeds, cand_E,
                                    out_striped, out_scales, out_open_seeds, E_rot);

            if (F_col && has_hout) {
                for (uint32_t r = 0u; r < 128u; ++r) {
                    const double *er = E_rot + (size_t)(r0 + r) * cols + (size_t)tc * 128u;
                    double *fr = F_col + (size_t)(r0 + r) * 128u;
                    const double *rr = R_tile + (size_t)r * 128u;
                    for (uint32_t c = 0u; c < 128u; ++c) {
                        double acc = rr[c];
                        if (has_hin) {
                            for (uint32_t k = c; k < 128u; ++k) acc += er[k] * Lin_bb[(size_t)k * cols + c];
                        } else {
                            acc += er[c];
                        }
                        fr[c] = acc;
                    }
                }
            }
        }
    }

    /* Pass 2..num_passes: Exact Monotone Gauss-Seidel Coordinate Descent on damped two-sided loss
     * L(E) = tr(H_out_damped * E * H_in_damped * E^T).
     * Each (tr, tc) tile is re-solved conditioned on ALL other tiles' current errors (both < and >),
     * and accepted ONLY when exact global Delta_L < 0 (strictly monotone, never degrades!). */
    if (st == SIOQ_OK && num_passes >= 2u && use_block_ldl && has_hin) {
        /* Build H_in_damped (in-place on Hin_rot? Keep Hin_rot clean for stats, add damp on diagonal temporarily!) */
        for (uint32_t i = 0u; i < cols; ++i) Hin_rot[(size_t)i * cols + i] += damp_in;
        if (has_hout) {
            for (uint32_t i = 0u; i < rows; ++i) Hout_rot[(size_t)i * rows + i] += damp_out;
        }

        double *Lin_diag  = (double *)malloc((size_t)tc_cnt * 128u * 128u * sizeof(double));
        double *Lout_diag = has_hout ? (double *)malloc((size_t)tr_cnt * 128u * 128u * sizeof(double)) : NULL;
        double *M         = (double *)malloc((size_t)rows * cols * sizeof(double));
        double *G_full    = (double *)malloc((size_t)(128u * 128u) * sizeof(double));
        double *A_self    = (double *)malloc((size_t)(128u * 128u) * sizeof(double));
        double *dE        = (double *)malloc((size_t)(128u * 128u) * sizeof(double));
        double *tmp128    = (double *)malloc((size_t)(128u * 128u) * sizeof(double));

        if (Lin_diag && (!has_hout || Lout_diag) && M && G_full && A_self && dE && tmp128) {
            bool diag_ok = true;
            for (uint32_t b = 0u; b < tc_cnt && diag_ok; ++b) {
                diag_ok = factor_spd_block(Hin_rot + (size_t)(b * 128u) * cols + (size_t)b * 128u,
                                           cols, 128u, Lin_diag + (size_t)b * 128u * 128u);
            }
            if (has_hout) {
                for (uint32_t a = 0u; a < tr_cnt && diag_ok; ++a) {
                    diag_ok = factor_spd_block(Hout_rot + (size_t)(a * 128u) * rows + (size_t)a * 128u,
                                               rows, 128u, Lout_diag + (size_t)a * 128u * 128u);
                }
            }

            if (diag_ok) {
                /* M = E_rot * H_in_damped [rows x cols] */
                dgemm_nn_wrap(rows, cols, cols, E_rot, cols, Hin_rot, cols, M, cols, 0.0);

                for (uint32_t pass = 1u; pass < num_passes && st == SIOQ_OK; ++pass) {
                    uint32_t accepted = 0u;
                    for (int tc_i = (int)tc_cnt - 1; tc_i >= 0 && st == SIOQ_OK; --tc_i) {
                        const uint32_t tc = (uint32_t)tc_i;
                        const double *H_bb = Hin_rot + (size_t)(tc * 128u) * cols + (size_t)tc * 128u;
                        const double *L_b  = Lin_diag + (size_t)tc * 128u * 128u;

                        for (int tr_i = (int)tr_cnt - 1; tr_i >= 0 && st == SIOQ_OK; --tr_i) {
                            const uint32_t tr = (uint32_t)tr_i;
                            const uint32_t r0 = tr * 128u;

                            /* 1. G_full = (H_out_damped * E_rot * H_in_damped)_{tr, tc} */
                            if (has_hout) {
                                dgemm_nn_wrap(128u, 128u, rows,
                                              Hout_rot + (size_t)r0 * rows, rows,
                                              M + (size_t)tc * 128u, cols,
                                              G_full, 128u, 0.0);
                            } else if (has_diag_hout && rot_rows) {
                                dgemm_nn_wrap(128u, 128u, 128u,
                                              Hout_blk + (size_t)tr * 128u * 128u, 128u,
                                              M + (size_t)r0 * cols + (size_t)tc * 128u, cols,
                                              G_full, 128u, 0.0);
                            } else if (has_diag_hout && !rot_rows) {
                                for (uint32_t r = 0u; r < 128u; ++r) {
                                    const double dr = diag_out_clean[r0 + r];
                                    const double *mr = M + (size_t)(r0 + r) * cols + (size_t)tc * 128u;
                                    double *gr = G_full + (size_t)r * 128u;
                                    for (uint32_t c = 0u; c < 128u; ++c) gr[c] = dr * mr[c];
                                }
                            } else {
                                for (uint32_t r = 0u; r < 128u; ++r) {
                                    memcpy(G_full + (size_t)r * 128u,
                                           M + (size_t)(r0 + r) * cols + (size_t)tc * 128u, 128u * sizeof(double));
                                }
                            }

                            /* 2. A_self = H_out[tr,tr] * E[tr,tc] * H_in[tc,tc] */
                            dgemm_nn_wrap(128u, 128u, 128u,
                                          E_rot + (size_t)r0 * cols + (size_t)tc * 128u, cols,
                                          H_bb, cols, tmp128, 128u, 0.0);
                            if (has_hout) {
                                dgemm_nn_wrap(128u, 128u, 128u,
                                              Hout_rot + (size_t)r0 * rows + (size_t)r0, rows,
                                              tmp128, 128u, A_self, 128u, 0.0);
                            } else if (has_diag_hout && rot_rows) {
                                dgemm_nn_wrap(128u, 128u, 128u,
                                              Hout_blk + (size_t)tr * 128u * 128u, 128u,
                                              tmp128, 128u, A_self, 128u, 0.0);
                            } else if (has_diag_hout && !rot_rows) {
                                for (uint32_t r = 0u; r < 128u; ++r) {
                                    const double dr = diag_out_clean[r0 + r];
                                    for (uint32_t c = 0u; c < 128u; ++c) {
                                        A_self[(size_t)r * 128u + c] = dr * tmp128[(size_t)r * 128u + c];
                                    }
                                }
                            } else {
                                memcpy(A_self, tmp128, (size_t)(128u * 128u) * sizeof(double));
                            }

                            /* 3. G_other = G_full - A_self; solve delta_W = H_out[tr,tr]^{-1} * G_other * H_in[tc,tc]^{-1} */
                            for (size_t i = 0u; i < 128u * 128u; ++i) R_tile[i] = G_full[i] - A_self[i];

                            if (has_hout) {
                                const double *U_a = Lout_diag + (size_t)tr * 128u * 128u;
                                solve_left_lower(128u, 128u, U_a, 128u, R_tile, 128u);
                                solve_left_lower_T(128u, 128u, U_a, 128u, R_tile, 128u);
                            } else if (has_diag_hout && rot_rows) {
                                const double *U_a = Lout_blk + (size_t)tr * 128u * 128u;
                                solve_left_lower(128u, 128u, U_a, 128u, R_tile, 128u);
                                solve_left_lower_T(128u, 128u, U_a, 128u, R_tile, 128u);
                            } else if (has_diag_hout && !rot_rows) {
                                for (uint32_t r = 0u; r < 128u; ++r) {
                                    const double inv_dr = 1.0 / diag_out_clean[r0 + r];
                                    for (uint32_t c = 0u; c < 128u; ++c) R_tile[(size_t)r * 128u + c] *= inv_dr;
                                }
                            }
                            solve_right_lower_T(128u, 128u, L_b, 128u, R_tile, 128u);
                            solve_right_lower(128u, 128u, L_b, 128u, R_tile, 128u);

                            for (uint32_t r = 0u; r < 128u; ++r) {
                                const float *wr = W_rot + (size_t)(r0 + r) * cols + (size_t)tc * 128u;
                                for (uint32_t c = 0u; c < 128u; ++c) {
                                    W_tgt[(size_t)r * 128u + c] = wr[c] + (float)R_tile[(size_t)r * 128u + c];
                                }
                            }

                            /* 4. Encode candidate tile */
                            st = encode_hessian_tile_128(W_tgt, W_rot, cols, r0, tc, tcfg, lut, cb_rms,
                                                         scale_mode, row_sup, cand_str, &cand_tile_sc,
                                                         cand_u4, cand_g128_h, tcfg->open_chain ? cand_seeds : NULL, cand_E);
                            if (st != SIOQ_OK) break;

                            /* 5. Exact global loss delta: dL = tr(dE^T * (H_out[tr,tr] * dE * H_in[tc,tc] + 2 * G_full)) */
                            for (uint32_t r = 0u; r < 128u; ++r) {
                                const double *e_old = E_rot + (size_t)(r0 + r) * cols + (size_t)tc * 128u;
                                const double *e_new = cand_E + (size_t)r * 128u;
                                double *der = dE + (size_t)r * 128u;
                                for (uint32_t c = 0u; c < 128u; ++c) der[c] = e_new[c] - e_old[c];
                            }
                            dgemm_nn_wrap(128u, 128u, 128u, dE, 128u, H_bb, cols, tmp128, 128u, 0.0);
                            if (has_hout) {
                                dgemm_nn_wrap(128u, 128u, 128u,
                                              Hout_rot + (size_t)r0 * rows + (size_t)r0, rows,
                                              tmp128, 128u, A_self, 128u, 0.0);
                            } else if (has_diag_hout && rot_rows) {
                                dgemm_nn_wrap(128u, 128u, 128u,
                                              Hout_blk + (size_t)tr * 128u * 128u, 128u,
                                              tmp128, 128u, A_self, 128u, 0.0);
                            } else if (has_diag_hout && !rot_rows) {
                                for (uint32_t r = 0u; r < 128u; ++r) {
                                    const double dr = diag_out_clean[r0 + r];
                                    for (uint32_t c = 0u; c < 128u; ++c) A_self[(size_t)r * 128u + c] = dr * tmp128[(size_t)r * 128u + c];
                                }
                            } else {
                                memcpy(A_self, tmp128, (size_t)(128u * 128u) * sizeof(double));
                            }
                            double dL = 0.0;
                            for (size_t i = 0u; i < 128u * 128u; ++i) {
                                dL += dE[i] * (A_self[i] + 2.0 * G_full[i]);
                            }

                            /* 6. Monotone accept + incremental M update */
                            if (dL < -1e-18) {
                                commit_hessian_tile_128(tr, tc, rows, cols, tc_cnt, sg_bytes, scale_mode, tcfg->open_chain,
                                                        cand_str, cand_tile_sc, cand_u4, cand_g128_h, cand_seeds, cand_E,
                                                        out_striped, out_scales, out_open_seeds, E_rot);
                                dgemm_nn_wrap(128u, cols, 128u,
                                              dE, 128u,
                                              Hin_rot + (size_t)(tc * 128u) * cols, cols,
                                              M + (size_t)r0 * cols, cols, 1.0);
                                accepted++;
                            }
                        }
                    }
                    if (accepted == 0u) break;
                }
            }
        }
        /* Restore undamped Hin_rot / Hout_rot for clean stats reporting */
        for (uint32_t i = 0u; i < cols; ++i) Hin_rot[(size_t)i * cols + i] -= damp_in;
        if (has_hout) {
            for (uint32_t i = 0u; i < rows; ++i) Hout_rot[(size_t)i * rows + i] -= damp_out;
        }
        free(Lin_diag); free(Lout_diag); free(M); free(G_full); free(A_self); free(dE); free(tmp128);
    }

    if (st == SIOQ_OK && out_stats) {
        double unw_sig = 0.0, unw_err = 0.0;
        const size_t n_el = (size_t)rows * cols;
        double *W_d = (double *)malloc(n_el * sizeof(double));
        double *EH  = (double *)malloc(n_el * sizeof(double));
        double *WH  = (double *)malloc(n_el * sizeof(double));
        if (W_d && EH && WH) {
            for (size_t i = 0u; i < n_el; ++i) {
                const double wv = (double)W_rot[i];
                W_d[i] = wv;
                unw_sig += wv * wv;
                unw_err += E_rot[i] * E_rot[i];
            }
            dgemm_nn_wrap(rows, cols, cols, E_rot, cols, Hin_rot, cols, EH, cols, 0.0);
            dgemm_nn_wrap(rows, cols, cols, W_d,   cols, Hin_rot, cols, WH, cols, 0.0);
            double tr_err = 0.0, tr_sig = 0.0;
            if (has_full_hout) {
                double *HEH = (double *)malloc(n_el * sizeof(double));
                double *HWH = (double *)malloc(n_el * sizeof(double));
                if (HEH && HWH) {
                    dgemm_nn_wrap(rows, cols, rows, Hout_rot, rows, EH, cols, HEH, cols, 0.0);
                    dgemm_nn_wrap(rows, cols, rows, Hout_rot, rows, WH, cols, HWH, cols, 0.0);
                    for (size_t i = 0u; i < n_el; ++i) {
                        tr_err += HEH[i] * E_rot[i];
                        tr_sig += HWH[i] * W_d[i];
                    }
                }
                free(HEH); free(HWH);
            } else if (has_diag_hout && !rot_rows) {
                for (uint32_t r = 0u; r < rows; ++r) {
                    const double dr = diag_out_clean[r];
                    for (uint32_t c = 0u; c < cols; ++c) {
                        const size_t idx = (size_t)r * cols + c;
                        tr_err += dr * EH[idx] * E_rot[idx];
                        tr_sig += dr * WH[idx] * W_d[idx];
                    }
                }
            } else if (has_diag_hout && rot_rows) {
                double *HEH_b = (double *)malloc((size_t)(128u * cols) * sizeof(double));
                double *HWH_b = (double *)malloc((size_t)(128u * cols) * sizeof(double));
                if (HEH_b && HWH_b) {
                    for (uint32_t tr = 0u; tr < tr_cnt; ++tr) {
                        const uint32_t r0 = tr * 128u;
                        dgemm_nn_wrap(128u, cols, 128u, Hout_blk + (size_t)tr * 128u * 128u, 128u, EH + (size_t)r0 * cols, cols, HEH_b, cols, 0.0);
                        dgemm_nn_wrap(128u, cols, 128u, Hout_blk + (size_t)tr * 128u * 128u, 128u, WH + (size_t)r0 * cols, cols, HWH_b, cols, 0.0);
                        for (size_t i = 0u; i < (size_t)128u * cols; ++i) {
                            tr_err += HEH_b[i] * E_rot[(size_t)r0 * cols + i];
                            tr_sig += HWH_b[i] * W_d[(size_t)r0 * cols + i];
                        }
                    }
                }
                free(HEH_b); free(HWH_b);
            } else {
                for (size_t i = 0u; i < n_el; ++i) {
                    tr_err += EH[i] * E_rot[i];
                    tr_sig += WH[i] * W_d[i];
                }
            }
            out_stats->unweighted_snr_db = (unw_err > 1e-30) ? 10.0 * log10(unw_sig / unw_err) : 100.0;
            out_stats->hessian_weighted_snr_db = (tr_err > 1e-30 && tr_sig > 0.0) ? 10.0 * log10(tr_sig / tr_err) : 100.0;
            out_stats->proxy_mse_ratio = (tr_sig > 1e-30) ? (tr_err / tr_sig) : 1.0;
        }
        free(W_d); free(EH); free(WH);
    }

    /* Optional v0.9.7 W4: convert emitted stripe32 payload to neuron-major row-contiguous ring128 */
    if (st == SIOQ_OK && row_contig_ring) {
        const size_t total_code_bytes = (size_t)(rows >> 5u) * (size_t)tc_cnt * sg_bytes;
        uint8_t *rc_buf = (uint8_t *)malloc(total_code_bytes);
        if (!rc_buf) {
            st = SIOQ_ERR_OOM;
        } else {
            st = sioq_ring128_stripe32_to_row_contig(out_striped, rows, cols, tcfg->rate_q4, rc_buf);
            if (st == SIOQ_OK) {
                memcpy(out_striped, rc_buf, total_code_bytes);
            }
            free(rc_buf);
        }
    }

    free(lut); free(sL); free(sR); free(W_rot); free(Hin_rot); free(Lin);
    free(Hout_rot); free(Lout); free(Hout_blk); free(Lout_blk); free(diag_out_clean);
    free(E_rot); free(F_col); free(R_tile); free(O_tile); free(h_tile);
    free(w_tile); free(W_tgt); free(row_sup); free(cand_str); free(cand_E);
    return st;
}

sioq_status_t sioq_hessian_quantize_matrix_2sided(const float *W,
                                                  const double *H_in_cols_x_cols,
                                                  const double *H_out_rows_x_rows,
                                                  uint32_t rows, uint32_t cols,
                                                  const sioq_trellis_cfg_t *tcfg,
                                                  const sioq_hessian_cfg_t *hcfg,
                                                  uint64_t rot_seed_left,
                                                  uint64_t rot_seed_right,
                                                  uint8_t *out_striped,
                                                  uint16_t *out_tile_scales_f16,
                                                  uint16_t *out_open_seeds,
                                                  sioq_hessian_stats_t *out_stats) {
    if (!H_out_rows_x_rows && !(hcfg && (hcfg->num_passes >= 2u ||
                                         (hcfg->scale_mode != SIOQ_SCALE_NONE && hcfg->scale_mode != SIOQ_SCALE_TILE128_FP16) ||
                                         hcfg->no_rotation || hcfg->diag_h_out != NULL ||
                                         hcfg->use_rot_blocks || hcfg->row_contig_ring))) {
        return sioq_hessian_quantize_matrix(W, H_in_cols_x_cols, rows, cols, tcfg, hcfg,
                                            rot_seed_left, rot_seed_right, out_striped,
                                            out_tile_scales_f16, out_open_seeds, out_stats);
    }
    return sioq_hessian_quantize_matrix_ex(W, H_in_cols_x_cols, H_out_rows_x_rows, rows, cols, tcfg, hcfg,
                                           rot_seed_left, rot_seed_right, out_striped,
                                           (uint8_t *)out_tile_scales_f16, out_open_seeds, out_stats);
}

#if 0 /* legacy 1-pass 2-sided implementation superseded by sioq_hessian_quantize_matrix_ex */
sioq_status_t sioq_hessian_quantize_matrix_2sided_legacy(const float *W,
                                                  const double *H_in_cols_x_cols,
                                                  const double *H_out_rows_x_rows,
                                                  uint32_t rows, uint32_t cols,
                                                  const sioq_trellis_cfg_t *tcfg,
                                                  const sioq_hessian_cfg_t *hcfg,
                                                  uint64_t rot_seed_left,
                                                  uint64_t rot_seed_right,
                                                  uint8_t *out_striped,
                                                  uint16_t *out_tile_scales_f16,
                                                  uint16_t *out_open_seeds,
                                                  sioq_hessian_stats_t *out_stats) {
    if (!H_out_rows_x_rows) {
        return sioq_hessian_quantize_matrix(W, H_in_cols_x_cols, rows, cols, tcfg, hcfg,
                                            rot_seed_left, rot_seed_right, out_striped,
                                            out_tile_scales_f16, out_open_seeds, out_stats);
    }
    if (!W || !H_in_cols_x_cols || !tcfg || !out_striped || !out_tile_scales_f16 ||
        rows == 0u || cols == 0u || (rows & 127u) != 0u || (cols & 127u) != 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (!hessian_rate_valid(tcfg->rate_q4) || (tcfg->state_bits != 12u && tcfg->state_bits != 16u) ||
        !sioq_codebook_is_trellis((uint32_t)tcfg->codebook)) {
        return SIOQ_ERR_UNSUPPORTED;
    }

    const uint32_t tr_cnt = rows >> 7u;
    const uint32_t tc_cnt = cols >> 7u;
    const uint32_t nw = (uint32_t)tcfg->rate_q4;
    const size_t sg_bytes = hessian_group_bytes(tcfg->rate_q4);
    const uint32_t n_states = 1u << tcfg->state_bits;
    const double damp_ratio = (hcfg && hcfg->damp_ratio > 0.0f) ? (double)hcfg->damp_ratio : 0.01;
    const bool use_block_ldl = hcfg ? hcfg->use_block_ldl : true;

    float  *lut     = (float  *)malloc((size_t)n_states * sizeof(float));
    float  *sL      = (float  *)malloc((size_t)rows * sizeof(float));
    float  *sR      = (float  *)malloc((size_t)cols * sizeof(float));
    float  *W_rot   = (float  *)malloc((size_t)rows * cols * sizeof(float));
    double *Hin_rot = (double *)malloc((size_t)cols * cols * sizeof(double));
    double *Lin     = (double *)malloc((size_t)cols * cols * sizeof(double));
    double *Hout_rot = (double *)malloc((size_t)rows * rows * sizeof(double));
    double *Lout    = (double *)malloc((size_t)rows * rows * sizeof(double));
    double *E_rot   = (double *)calloc((size_t)rows * cols, sizeof(double));
    double *F_col   = (double *)calloc((size_t)rows * 128u, sizeof(double));
    double *R_tile  = (double *)malloc((size_t)(128u * 128u) * sizeof(double));
    double *O_tile  = (double *)malloc((size_t)(128u * 128u) * sizeof(double));
    double *h_tile  = (double *)malloc((size_t)(128u * 128u) * sizeof(double));
    float  *w_tile  = (float  *)malloc((size_t)(128u * 128u) * sizeof(float));
    float  *W_tgt   = (float  *)malloc((size_t)(128u * 128u) * sizeof(float));

    if (!lut || !sL || !sR || !W_rot || !Hin_rot || !Lin || !Hout_rot || !Lout ||
        !E_rot || !F_col || !R_tile || !O_tile || !h_tile || !w_tile || !W_tgt) {
        free(lut); free(sL); free(sR); free(W_rot); free(Hin_rot); free(Lin);
        free(Hout_rot); free(Lout); free(E_rot); free(F_col); free(R_tile);
        free(O_tile); free(h_tile); free(w_tile); free(W_tgt);
        return SIOQ_ERR_OOM;
    }

    if (tcfg->state_bits == 12u) sioq_codebook_fill_lut12(tcfg->codebook, lut);
    else                         sioq_codebook_fill_lut16(tcfg->codebook, lut);
    sioq_gen_signs(rot_seed_left, rows, sL);
    sioq_gen_signs(rot_seed_right, cols, sR);

    /* Rotate W_rot = Q_L * W * Q_R */
    for (uint32_t tr = 0u; tr < tr_cnt; ++tr) {
        for (uint32_t tc = 0u; tc < tc_cnt; ++tc) {
            for (uint32_t r = 0u; r < 128u; ++r) {
                memcpy(w_tile + (size_t)r * 128u,
                       W + (size_t)(tr * 128u + r) * cols + (size_t)tc * 128u, 128u * sizeof(float));
            }
            sioq_fwht128_2d_forward(w_tile, sL + (size_t)tr * 128u, sR + (size_t)tc * 128u);
            for (uint32_t r = 0u; r < 128u; ++r) {
                memcpy(W_rot + (size_t)(tr * 128u + r) * cols + (size_t)tc * 128u,
                       w_tile + (size_t)r * 128u, 128u * sizeof(float));
            }
        }
    }

    /* Rotate H_in_rot = Q_R^T * H_in * Q_R and H_out_rot = Q_L * H_out * Q_L^T */
    for (uint32_t bi = 0u; bi < tc_cnt; ++bi) {
        for (uint32_t bj = 0u; bj < tc_cnt; ++bj) {
            for (uint32_t r = 0u; r < 128u; ++r) {
                memcpy(h_tile + (size_t)r * 128u,
                       H_in_cols_x_cols + (size_t)(bi * 128u + r) * cols + (size_t)bj * 128u, 128u * sizeof(double));
            }
            fwht128_2d_forward_f64(h_tile, sR + (size_t)bi * 128u, sR + (size_t)bj * 128u);
            for (uint32_t r = 0u; r < 128u; ++r) {
                memcpy(Hin_rot + (size_t)(bi * 128u + r) * cols + (size_t)bj * 128u,
                       h_tile + (size_t)r * 128u, 128u * sizeof(double));
            }
        }
    }
    for (uint32_t bi = 0u; bi < tr_cnt; ++bi) {
        for (uint32_t bj = 0u; bj < tr_cnt; ++bj) {
            for (uint32_t r = 0u; r < 128u; ++r) {
                memcpy(h_tile + (size_t)r * 128u,
                       H_out_rows_x_rows + (size_t)(bi * 128u + r) * rows + (size_t)bj * 128u, 128u * sizeof(double));
            }
            fwht128_2d_forward_f64(h_tile, sL + (size_t)bi * 128u, sL + (size_t)bj * 128u);
            for (uint32_t r = 0u; r < 128u; ++r) {
                memcpy(Hout_rot + (size_t)(bi * 128u + r) * rows + (size_t)bj * 128u,
                       h_tile + (size_t)r * 128u, 128u * sizeof(double));
            }
        }
    }

    const bool has_hin  = factor_damped_cholesky_live(Hin_rot, cols, damp_ratio, Lin);
    const bool has_hout = factor_damped_cholesky_live(Hout_rot, rows, damp_ratio, Lout);

    uint32_t lane_words[32u * 20u];
    uint32_t striped_sg[32u * 20u];
    float q_dec[128];
    sioq_status_t st = SIOQ_OK;

    /* Reverse 2-sided block-128 LDLQ: tc = tc_cnt-1..0, tr = tr_cnt-1..0 */
    for (int tc_i = (int)tc_cnt - 1; tc_i >= 0 && st == SIOQ_OK; --tc_i) {
        const uint32_t tc = (uint32_t)tc_i;
        const uint32_t next_col = (tc + 1u) * 128u;
        const uint32_t rem_cols = cols - next_col;
        const double *Lin_bb = Lin + (size_t)(tc * 128u) * cols + (size_t)tc * 128u;
        memset(F_col, 0, (size_t)rows * 128u * sizeof(double));

        for (int tr_i = (int)tr_cnt - 1; tr_i >= 0 && st == SIOQ_OK; --tr_i) {
            const uint32_t tr = (uint32_t)tr_i;
            const uint32_t r0 = tr * 128u;

            /* 1. R_tile = sum_{j > tc} E_{tr, j} * Lin_{j, tc} */
            memset(R_tile, 0, (size_t)(128u * 128u) * sizeof(double));
            if (use_block_ldl && has_hin && rem_cols > 0u) {
                for (uint32_t r = 0u; r < 128u; ++r) {
                    const double *er = E_rot + (size_t)(r0 + r) * cols + next_col;
                    double *rr = R_tile + (size_t)r * 128u;
                    for (uint32_t k = 0u; k < rem_cols; ++k) {
                        const double ev = er[k];
                        const double *lk = Lin + (size_t)(next_col + k) * cols + (size_t)tc * 128u;
                        for (uint32_t c = 0u; c < 128u; ++c) rr[c] += ev * lk[c];
                    }
                }
            }

            /* 2. O_tile = Lout_{tr,tr}^{-T} * (sum_{i > tr} Lout_{i,tr}^T * F_col[i]) * Lin_{tc,tc}^{-1} */
            memset(O_tile, 0, (size_t)(128u * 128u) * sizeof(double));
            if (use_block_ldl && has_hout && tr + 1u < tr_cnt) {
                const uint32_t next_row = (tr + 1u) * 128u;
                for (uint32_t i = next_row; i < rows; ++i) {
                    const double *li = Lout + (size_t)i * rows + (size_t)r0;
                    const double *fi = F_col + (size_t)i * 128u;
                    for (uint32_t r = 0u; r < 128u; ++r) {
                        const double lv = li[r];
                        double *orow = O_tile + (size_t)r * 128u;
                        for (uint32_t c = 0u; c < 128u; ++c) orow[c] += lv * fi[c];
                    }
                }
                solve_left_lower_T(128u, 128u, Lout + (size_t)r0 * rows + (size_t)r0, rows, O_tile, 128u);
                if (has_hin) solve_right_lower(128u, 128u, Lin_bb, cols, O_tile, 128u);
            }

            /* Combine input + output Schur feedback into W_tgt */
            double R_solved[128u * 128u];
            memcpy(R_solved, R_tile, sizeof(R_solved));
            if (use_block_ldl && has_hin && rem_cols > 0u) {
                solve_right_lower(128u, 128u, Lin_bb, cols, R_solved, 128u);
            }
            for (uint32_t r = 0u; r < 128u; ++r) {
                const float *wr = W_rot + (size_t)(r0 + r) * cols + (size_t)tc * 128u;
                for (uint32_t c = 0u; c < 128u; ++c) {
                    W_tgt[(size_t)r * 128u + c] = wr[c] + (float)(R_solved[(size_t)r * 128u + c] + O_tile[(size_t)r * 128u + c]);
                }
            }

            uint16_t scale_f16 = choose_block_tile_scale_f16(W_tgt, 128u, tcfg, lut);
            const float scale = sioq_f16_to_f32(scale_f16);
            out_tile_scales_f16[(size_t)tr * tc_cnt + tc] = scale_f16;

            for (uint32_t r_sub = 0u; r_sub < 4u && st == SIOQ_OK; ++r_sub) {
                for (uint32_t lane = 0u; lane < 32u; ++lane) {
                    const uint32_t lr = r_sub * 32u + lane;
                    const uint32_t gr = r0 + lr;
                    uint32_t *dst_w = lane_words + (size_t)lane * nw;
                    uint16_t seed = 0u;
                    bool closed = false;
                    st = sioq_trellis_encode_128(W_tgt + (size_t)lr * 128u, tcfg, lut, scale, dst_w, &seed, &closed);
                    if (st != SIOQ_OK) break;
                    if (tcfg->open_chain && out_open_seeds) out_open_seeds[(size_t)gr * tc_cnt + tc] = seed;
                    sioq_trellis_decode_128(dst_w, seed, tcfg, lut, scale, q_dec);
                    const float *w_orig = W_rot + (size_t)gr * cols + (size_t)tc * 128u;
                    double *er = E_rot + (size_t)gr * cols + (size_t)tc * 128u;
                    for (uint32_t c = 0u; c < 128u; ++c) er[c] = (double)w_orig[c] - (double)q_dec[c];
                }
                if (st == SIOQ_OK) {
                    sioq_stripe_pack_32x128(lane_words, tcfg->rate_q4, striped_sg);
                    const uint32_t sg_row = tr * 4u + r_sub;
                    memcpy(out_striped + ((size_t)sg_row * tc_cnt + tc) * sg_bytes, striped_sg, sg_bytes);
                }
            }

            /* Update F_col[tr] = R_tile + E_{tr,tc} * Lin_{tc,tc} for subsequent tr' < tr */
            for (uint32_t r = 0u; r < 128u; ++r) {
                const double *er = E_rot + (size_t)(r0 + r) * cols + (size_t)tc * 128u;
                double *fr = F_col + (size_t)(r0 + r) * 128u;
                const double *rr = R_tile + (size_t)r * 128u;
                for (uint32_t c = 0u; c < 128u; ++c) {
                    double acc = rr[c];
                    if (has_hin) {
                        for (uint32_t k = c; k < 128u; ++k) acc += er[k] * Lin_bb[(size_t)k * cols + c];
                    } else {
                        acc += er[c];
                    }
                    fr[c] = acc;
                }
            }
        }
    }

    if (st == SIOQ_OK && out_stats) {
        /* Compute exact two-sided proxy loss tr(H_out_rot * E * H_in_rot * E^T) */
        double unw_sig = 0.0, unw_err = 0.0;
        const size_t n_el = (size_t)rows * cols;
        for (size_t i = 0u; i < n_el; ++i) {
            unw_sig += (double)W_rot[i] * (double)W_rot[i];
            unw_err += E_rot[i] * E_rot[i];
        }
        double *EH = (double *)calloc(n_el, sizeof(double));
        double *WH = (double *)calloc(n_el, sizeof(double));
        if (EH && WH) {
            for (uint32_t r = 0u; r < rows; ++r) {
                for (uint32_t c = 0u; c < cols; ++c) {
                    double se = 0.0, sw = 0.0;
                    const double *er = E_rot + (size_t)r * cols;
                    const float  *wr = W_rot + (size_t)r * cols;
                    for (uint32_t k = 0u; k < cols; ++k) {
                        const double hkc = Hin_rot[(size_t)k * cols + c];
                        se += er[k] * hkc;
                        sw += (double)wr[k] * hkc;
                    }
                    EH[(size_t)r * cols + c] = se;
                    WH[(size_t)r * cols + c] = sw;
                }
            }
            double tr_err = 0.0, tr_sig = 0.0;
            for (uint32_t i = 0u; i < rows; ++i) {
                for (uint32_t j = 0u; j < rows; ++j) {
                    const double ho = Hout_rot[(size_t)i * rows + j];
                    double de = 0.0, ds = 0.0;
                    const double *ehj = EH + (size_t)j * cols;
                    const double *ei  = E_rot + (size_t)i * cols;
                    const double *whj = WH + (size_t)j * cols;
                    const float  *wi  = W_rot + (size_t)i * cols;
                    for (uint32_t c = 0u; c < cols; ++c) {
                        de += ehj[c] * ei[c];
                        ds += whj[c] * (double)wi[c];
                    }
                    tr_err += ho * de;
                    tr_sig += ho * ds;
                }
            }
            out_stats->unweighted_snr_db = (unw_err > 1e-30) ? 10.0 * log10(unw_sig / unw_err) : 100.0;
            out_stats->hessian_weighted_snr_db = (tr_err > 1e-30 && tr_sig > 0.0) ? 10.0 * log10(tr_sig / tr_err) : 100.0;
            out_stats->proxy_mse_ratio = (tr_sig > 1e-30) ? (tr_err / tr_sig) : 1.0;
        }
        free(EH); free(WH);
    }

    free(lut); free(sL); free(sR); free(W_rot); free(Hin_rot); free(Lin);
    free(Hout_rot); free(Lout); free(E_rot); free(F_col); free(R_tile);
    free(O_tile); free(h_tile); free(w_tile); free(W_tgt);
    return st;
}
#endif /* legacy 1-pass 2-sided */

sioq_status_t sioq_hsq4_hessian_encode_packed(const float *W,
                                              const double *H_in_cols_x_cols,
                                              uint32_t rows, uint32_t cols,
                                              sioq_scale_mode_t scale_mode,
                                              sioq_rotation_t rot_mode,
                                              uint64_t rot_seed,
                                              float damp_ratio,
                                              uint8_t *out_codes,
                                              uint8_t *out_scales) {
    if (!W || !out_codes || !out_scales || rows == 0u || cols == 0u || (cols & 127u) != 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (!H_in_cols_x_cols) {
        return sioq_hsq4_encode_packed(W, rows, cols, scale_mode, rot_mode, rot_seed, out_codes, out_scales);
    }
    if (scale_mode != SIOQ_SCALE_HSQ4_ROW_U2_G8 && scale_mode != SIOQ_SCALE_HSQ4_ROW_U4_G16) {
        return SIOQ_ERR_INVALID_ARG;
    }

    /* Rotate W and H_in consistently into the HSQ4 rotation domain, run reverse block-128 LDLQ
     * error-feedback in float64, then emit exact wire-compatible HSQ4 codes + scales! */
    const uint32_t nb = cols >> 7u;
    float  *W_rot = (float  *)malloc((size_t)rows * cols * sizeof(float));
    double *H_rot = (double *)malloc((size_t)cols * cols * sizeof(double));
    double *L     = (double *)malloc((size_t)cols * cols * sizeof(double));
    double *E_rot = (double *)calloc((size_t)rows * cols, sizeof(double));
    float  *signs = (float  *)malloc((size_t)cols * sizeof(float));
    if (!W_rot || !H_rot || !L || !E_rot || !signs) {
        free(W_rot); free(H_rot); free(L); free(E_rot); free(signs);
        return SIOQ_ERR_OOM;
    }
    memcpy(W_rot, W, (size_t)rows * cols * sizeof(float));
    memcpy(H_rot, H_in_cols_x_cols, (size_t)cols * cols * sizeof(double));

    if (rot_mode != SIOQ_ROT_NONE) {
        const uint32_t rw = (rot_mode == SIOQ_ROT_HWIDE) ? sioq_rot_wide_width(cols) : 128u;
        sioq_gen_signs(rot_seed, cols, signs);
        for (uint32_t r = 0u; r < rows; ++r) {
            float *row = W_rot + (size_t)r * cols;
            for (uint32_t c = 0u; c < cols; ++c) row[c] *= signs[c];
            for (uint32_t b = 0u; b < cols; b += rw) sioq_fwht_1d(row + b, rw);
        }
        /* Rotate H_rot = Q_R^T * H * Q_R using block-rw FWHT in float64 */
        double *tmp = (double *)malloc((size_t)rw * sizeof(double));
        if (!tmp) {
            free(W_rot); free(H_rot); free(L); free(E_rot); free(signs);
            return SIOQ_ERR_OOM;
        }
        const double inv_s = 1.0 / sqrt((double)rw);
        for (uint32_t i = 0u; i < cols; ++i) {
            double *hr = H_rot + (size_t)i * cols;
            for (uint32_t j = 0u; j < cols; ++j) hr[j] *= (double)signs[j];
            for (uint32_t b = 0u; b < cols; b += rw) {
                memcpy(tmp, hr + b, (size_t)rw * sizeof(double));
                for (uint32_t h = 1u; h < rw; h <<= 1u) {
                    for (uint32_t p = 0u; p < rw; p += (h << 1u)) {
                        for (uint32_t k = 0u; k < h; ++k) {
                            const double u = tmp[p + k], v = tmp[p + k + h];
                            tmp[p + k] = u + v; tmp[p + k + h] = u - v;
                        }
                    }
                }
                for (uint32_t k = 0u; k < rw; ++k) hr[b + k] = tmp[k] * inv_s;
            }
        }
        for (uint32_t j = 0u; j < cols; ++j) {
            for (uint32_t i = 0u; i < cols; ++i) H_rot[(size_t)i * cols + j] *= (double)signs[i];
            for (uint32_t b = 0u; b < cols; b += rw) {
                for (uint32_t k = 0u; k < rw; ++k) tmp[k] = H_rot[(size_t)(b + k) * cols + j];
                for (uint32_t h = 1u; h < rw; h <<= 1u) {
                    for (uint32_t p = 0u; p < rw; p += (h << 1u)) {
                        for (uint32_t k = 0u; k < h; ++k) {
                            const double u = tmp[p + k], v = tmp[p + k + h];
                            tmp[p + k] = u + v; tmp[p + k + h] = u - v;
                        }
                    }
                }
                for (uint32_t k = 0u; k < rw; ++k) H_rot[(size_t)(b + k) * cols + j] = tmp[k] * inv_s;
            }
        }
        free(tmp);
    }

    const double dr = (damp_ratio > 0.0f) ? (double)damp_ratio : 0.01;
    const bool has_h = factor_damped_cholesky_live(H_rot, cols, dr, L);

    /* Compute initial per-row HSQ4 super-scales via standard MSE-clipped encoder, then run reverse
     * block-128 LDLQ feedback on W_rot so the packed HSQ4 codes compensate off-diagonal H_in error! */
    float *W_adj = (float *)malloc((size_t)rows * cols * sizeof(float));
    uint8_t *tmp_c = (uint8_t *)malloc((size_t)rows * (cols >> 1u));
    uint8_t *tmp_s = (uint8_t *)malloc((size_t)rows * 2u + (size_t)rows * (cols >> 5u));
    float *W_hat = (float *)malloc((size_t)rows * cols * sizeof(float));
    if (!W_adj || !tmp_c || !tmp_s || !W_hat) {
        free(W_adj); free(tmp_c); free(tmp_s); free(W_hat);
        free(W_rot); free(H_rot); free(L); free(E_rot); free(signs);
        return SIOQ_ERR_OOM;
    }
    memcpy(W_adj, W_rot, (size_t)rows * cols * sizeof(float));

    if (has_h) {
        /* 2-pass block-128 LDLQ refinement in the rotated domain */
        for (int pass = 0; pass < 2; ++pass) {
            sioq_hsq4_encode_packed(W_adj, rows, cols, scale_mode, SIOQ_ROT_NONE, 0ULL, tmp_c, tmp_s);
            sioq_hsq4_decode_packed(tmp_c, tmp_s, rows, cols, scale_mode, SIOQ_ROT_NONE, 0ULL, W_hat);
            for (size_t i = 0u; i < (size_t)rows * cols; ++i) {
                E_rot[i] = (double)W_rot[i] - (double)W_hat[i];
            }
            for (int tc_i = (int)nb - 2; tc_i >= 0; --tc_i) {
                const uint32_t tc = (uint32_t)tc_i;
                const uint32_t next_c = (tc + 1u) * 128u;
                const uint32_t rem_c = cols - next_c;
                double R_row[128];
                for (uint32_t r = 0u; r < rows; ++r) {
                    memset(R_row, 0, sizeof(R_row));
                    const double *er = E_rot + (size_t)r * cols + next_c;
                    for (uint32_t k = 0u; k < rem_c; ++k) {
                        const double ev = er[k];
                        const double *lk = L + (size_t)(next_c + k) * cols + (size_t)tc * 128u;
                        for (uint32_t c = 0u; c < 128u; ++c) R_row[c] += ev * lk[c];
                    }
                    solve_right_lower(1u, 128u, L + (size_t)(tc * 128u) * cols + (size_t)tc * 128u, cols, R_row, 128u);
                    float *wa = W_adj + (size_t)r * cols + (size_t)tc * 128u;
                    const float *wo = W_rot + (size_t)r * cols + (size_t)tc * 128u;
                    for (uint32_t c = 0u; c < 128u; ++c) wa[c] = wo[c] + (float)R_row[c];
                }
            }
        }
    }

    sioq_status_t st = sioq_hsq4_encode_packed(W_adj, rows, cols, scale_mode, SIOQ_ROT_NONE, 0ULL, out_codes, out_scales);

    free(W_adj); free(tmp_c); free(tmp_s); free(W_hat);
    free(W_rot); free(H_rot); free(L); free(E_rot); free(signs);
    return st;
}
