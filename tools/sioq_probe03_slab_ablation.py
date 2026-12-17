#!/usr/bin/env python3
"""
SiOQ Probe 0.3 — 128-Neuron Sorted Variable-Rate Slabs (CVQ W5) vs W1 2-Pass H_in/H_out LDLQ + ROW_U4_G128.

Gating probe for W5 (v0.9.7 opt-in slab descriptor):
  Arm 1 (W1 Baseline): Fixed-rate 2-pass monotone Gauss-Seidel two-sided H_in/H_out LDLQ
                       + ROW_U4_G128 + CPT-I8 (12-bit state, ROT_H128).
  Arm 2 (W5 Slabs):    128-neuron sorted variable-rate slabs (exact MCKP DP per 128-neuron slab
                       with rare-expert protection floor) + 2-pass H_in/H_out LDLQ + ROW_U4_G128
                       at EXACTLY matched total bytes (<= 0.1% delta including 16B/slab aux table).

Evaluates realistic SwiGLU MoE and sparse ReLU^2 MoE (up_proj, down_proj, and jointly co-permuted
coupled FFN block + multi-expert rare-expert floor verification) at 2.0, 2.5, 3.0 bpw.

Go gate (from SIOQ-CVQ-QUALITY-SPEED-PLAN.md):
  >= 10.0% proxy output logit KL reduction on top of W1 at matched bytes (<= 0.1% delta).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import platform
import random
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import sioq_convert as conv


# =============================================================================
# 1. Embedded C Accelerator (links directly to build/libsioq.dylib + Accelerate)
# =============================================================================

HELPER_C_SRC = r"""
#if defined(__APPLE__) && !defined(SIOQ_NO_ACCELERATE)
#define SIOQ_USE_ACCELERATE 1
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#else
#define SIOQ_USE_ACCELERATE 0
#endif

#include "sioq_trellis.h"
#include "sioq_math.h"
#include "sioq_hardening.h"

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static void dgemm_nn(uint32_t m, uint32_t n, uint32_t k,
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
        if (beta == 0.0) memset(ci, 0, (size_t)n * sizeof(double));
        else if (beta != 1.0) for (uint32_t j = 0u; j < n; ++j) ci[j] *= beta;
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

static void fwht128_1d_f64(double *x) {
    const double inv_sqrt128 = 0.08838834764831844298645463;
    for (uint32_t h = 1u; h < 128u; h <<= 1u) {
        const uint32_t step = h << 1u;
        for (uint32_t i = 0u; i < 128u; i += step) {
            for (uint32_t j = 0u; j < h; ++j) {
                double u = x[i + j];
                double v = x[i + j + h];
                x[i + j]     = u + v;
                x[i + j + h] = u - v;
            }
        }
    }
    for (uint32_t i = 0u; i < 128u; ++i) x[i] *= inv_sqrt128;
}

static void fwht128_2d_forward_f64(double *tile, const float *sL, const float *sR) {
    for (uint32_t r = 0u; r < 128u; ++r) {
        double *row = tile + (size_t)r * 128u;
        for (uint32_t c = 0u; c < 128u; ++c) row[c] *= (double)sR[c];
        fwht128_1d_f64(row);
    }
    double col[128];
    for (uint32_t c = 0u; c < 128u; ++c) {
        for (uint32_t r = 0u; r < 128u; ++r) col[r] = tile[(size_t)r * 128u + c] * (double)sL[r];
        fwht128_1d_f64(col);
        for (uint32_t r = 0u; r < 128u; ++r) tile[(size_t)r * 128u + c] = col[r];
    }
}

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
    for (uint32_t i = 0u; i < n; ++i) {
        double *li = L_out + (size_t)i * n;
        for (uint32_t j = 0u; j <= i; ++j) {
            const double *lj = L_out + (size_t)j * n;
            double sum = li[j];
            for (uint32_t p = 0u; p < j; ++p) sum -= li[p] * lj[p];
            if (i == j) {
                if (!(sum > 0.0)) return false;
                li[i] = sqrt(sum);
            } else {
                li[j] = sum / lj[j];
            }
        }
    }
    info = 0;
#endif
    if (info != 0) return false;
    for (uint32_t i = 0u; i < n; ++i) {
        for (uint32_t j = i + 1u; j < n; ++j) L_out[(size_t)i * n + j] = 0.0;
    }
    return true;
}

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
    for (int attempt = 0; attempt < 10; ++attempt) {
        memcpy(L_out, H_sym_inout, (size_t)n * n * sizeof(double));
        for (uint32_t i = 0u; i < n; ++i) L_out[(size_t)i * n + i] += damp;
        if (factor_spd_block(L_out, n, n, L_out)) {
            if (out_damp) *out_damp = damp;
            return true;
        }
        damp *= 4.0;
    }
    if (out_damp) *out_damp = 0.0;
    return false;
}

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

static sioq_status_t encode_tile_row_u4(const float *W_tgt,
                                        const float *W_orig_base, uint32_t cols,
                                        uint32_t r0, uint32_t tc,
                                        sioq_rate_q4_t rate_q4,
                                        bool open_chain,
                                        const float *lut, float cb_rms,
                                        const float *row_sup,
                                        float *cand_Q_128x128,
                                        double *cand_E_128x128) {
    sioq_trellis_cfg_t tcfg;
    tcfg.rate_q4 = rate_q4;
    tcfg.state_bits = 12u;
    tcfg.codebook = SIOQ_CB_CPT_I8;
    tcfg.open_chain = open_chain;
    tcfg.max_closures = open_chain ? 1u : 3u;
    tcfg.scale_override = 0.0f;

    uint32_t words[20];
    float q_dec[128];

    for (uint32_t lr = 0u; lr < 128u; ++lr) {
        const uint32_t gr = r0 + lr;
        const float *wt = W_tgt + (size_t)lr * 128u;
        const float sup = row_sup[gr];
        double ss = 0.0;
        for (uint32_t c = 0u; c < 128u; ++c) ss += (double)wt[c] * (double)wt[c];
        const float raw_sc = (float)sqrt(ss / 128.0) / cb_rms;
        int32_t m = (sup > 1e-12f) ? sioq_rne_clamp_i32(16.0f * raw_sc / sup, 1, 16) : 1;
        float sc = sup * ((float)m * 0.0625f);

        uint16_t seed = 0u;
        bool closed = false;
        sioq_status_t st = sioq_trellis_encode_128(wt, &tcfg, lut, sc, words, &seed, &closed);
        if (st != SIOQ_OK) return st;

        if (sc > 0.0f) {
            sioq_trellis_decode_128(words, seed, &tcfg, lut, 1.0f, q_dec);
            double num = 0.0, den = 0.0;
            for (uint32_t c = 0u; c < 128u; ++c) {
                num += (double)wt[c] * (double)q_dec[c];
                den += (double)q_dec[c] * (double)q_dec[c];
            }
            if (den > 1e-24 && num > 0.0) {
                const float ls_sc = (float)(num / den);
                int32_t m_ls = (sup > 1e-12f) ? sioq_rne_clamp_i32(16.0f * ls_sc / sup, 1, 16) : 1;
                const float sc_ls = sup * ((float)m_ls * 0.0625f);
                double e_old = 0.0, e_new = 0.0;
                for (uint32_t c = 0u; c < 128u; ++c) {
                    const double d0 = (double)wt[c] - (double)(q_dec[c] * sc);
                    const double d1 = (double)wt[c] - (double)(q_dec[c] * sc_ls);
                    e_old += d0 * d0;
                    e_new += d1 * d1;
                }
                if (e_new < e_old) sc = sc_ls;
            }
            for (uint32_t c = 0u; c < 128u; ++c) q_dec[c] *= sc;
        } else {
            sioq_trellis_decode_128(words, seed, &tcfg, lut, sc, q_dec);
        }

        memcpy(cand_Q_128x128 + (size_t)lr * 128u, q_dec, 128u * sizeof(float));
        const float *w_orig = W_orig_base + (size_t)gr * cols + (size_t)tc * 128u;
        double *er = cand_E_128x128 + (size_t)lr * 128u;
        for (uint32_t c = 0u; c < 128u; ++c) er[c] = (double)w_orig[c] - (double)q_dec[c];
    }
    return SIOQ_OK;
}

/* Per-slab 2-pass monotone Gauss-Seidel two-sided H_in/H_out LDLQ + ROW_U4_G128 + CPT-I8 (12b, ROT_H128).
 * slab_axis == 0: slab_rates[tr] applies to 128-row slab tr (up_proj).
 * slab_axis == 1: slab_rates[tc] applies to 128-col slab tc (down_proj).
 * Returns unrotated decoded W_hat [rows x cols] matching sioq_hessian_quantize_matrix_ex! */
int probe03_slab_ldlq_2sided(const float *W,
                             const double *H_in,
                             const double *H_out,
                             uint32_t rows, uint32_t cols,
                             const int32_t *slab_rates,
                             int32_t slab_axis,
                             uint32_t num_passes,
                             float damp_ratio,
                             uint64_t rot_seed_left,
                             uint64_t rot_seed_right,
                             float *out_W_hat) {
    if (!W || !H_in || !H_out || !slab_rates || !out_W_hat) return -1;
    if ((rows & 127u) != 0u || (cols & 127u) != 0u) return -2;

    const uint32_t tr_cnt = rows >> 7u;
    const uint32_t tc_cnt = cols >> 7u;
    const uint32_t n_states = 4096u;

    float  *lut      = (float  *)malloc((size_t)n_states * sizeof(float));
    float  *sL       = (float  *)malloc((size_t)rows * sizeof(float));
    float  *sR       = (float  *)malloc((size_t)cols * sizeof(float));
    float  *W_rot    = (float  *)malloc((size_t)rows * cols * sizeof(float));
    float  *Q_rot    = (float  *)calloc((size_t)rows * cols, sizeof(float));
    double *Hin_rot  = (double *)malloc((size_t)cols * cols * sizeof(double));
    double *Lin      = (double *)malloc((size_t)cols * cols * sizeof(double));
    double *Hout_rot = (double *)malloc((size_t)rows * rows * sizeof(double));
    double *Lout     = (double *)malloc((size_t)rows * rows * sizeof(double));
    double *E_rot    = (double *)calloc((size_t)rows * cols, sizeof(double));
    double *F_col    = (double *)calloc((size_t)rows * 128u, sizeof(double));
    double *R_tile   = (double *)malloc((size_t)(128u * 128u) * sizeof(double));
    double *O_tile   = (double *)malloc((size_t)(128u * 128u) * sizeof(double));
    double *h_tile   = (double *)malloc((size_t)(128u * 128u) * sizeof(double));
    float  *w_tile   = (float  *)malloc((size_t)(128u * 128u) * sizeof(float));
    float  *W_tgt    = (float  *)malloc((size_t)(128u * 128u) * sizeof(float));
    float  *row_sup  = (float  *)calloc((size_t)rows, sizeof(float));
    float  *cand_Q   = (float  *)malloc((size_t)(128u * 128u) * sizeof(float));
    double *cand_E   = (double *)malloc((size_t)(128u * 128u) * sizeof(double));

    if (!lut || !sL || !sR || !W_rot || !Q_rot || !Hin_rot || !Lin || !Hout_rot || !Lout ||
        !E_rot || !F_col || !R_tile || !O_tile || !h_tile || !w_tile || !W_tgt || !row_sup ||
        !cand_Q || !cand_E) {
        free(lut); free(sL); free(sR); free(W_rot); free(Q_rot); free(Hin_rot); free(Lin);
        free(Hout_rot); free(Lout); free(E_rot); free(F_col); free(R_tile); free(O_tile);
        free(h_tile); free(w_tile); free(W_tgt); free(row_sup); free(cand_Q); free(cand_E);
        return -3;
    }

    sioq_codebook_fill_lut12(SIOQ_CB_CPT_I8, lut);
    double cb_sq = 0.0;
    uint32_t cb_cnt = 0u;
    for (uint32_t i = 0u; i < n_states; i += 16u) {
        cb_sq += (double)lut[i] * (double)lut[i];
        cb_cnt++;
    }
    const float cb_rms = (float)sqrt(cb_sq / (double)cb_cnt);

    sioq_gen_signs(rot_seed_left, rows, sL);
    sioq_gen_signs(rot_seed_right, cols, sR);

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
    for (uint32_t bi = 0u; bi < tc_cnt; ++bi) {
        for (uint32_t bj = 0u; bj < tc_cnt; ++bj) {
            for (uint32_t r = 0u; r < 128u; ++r) {
                memcpy(h_tile + (size_t)r * 128u,
                       H_in + (size_t)(bi * 128u + r) * cols + (size_t)bj * 128u, 128u * sizeof(double));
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
                       H_out + (size_t)(bi * 128u + r) * rows + (size_t)bj * 128u, 128u * sizeof(double));
            }
            fwht128_2d_forward_f64(h_tile, sL + (size_t)bi * 128u, sL + (size_t)bj * 128u);
            for (uint32_t r = 0u; r < 128u; ++r) {
                memcpy(Hout_rot + (size_t)(bi * 128u + r) * rows + (size_t)bj * 128u,
                       h_tile + (size_t)r * 128u, 128u * sizeof(double));
            }
        }
    }

    double damp_in = 0.0, damp_out = 0.0;
    const bool has_hin  = factor_damped_cholesky_live_ex(Hin_rot, cols, (double)damp_ratio, Lin, &damp_in);
    const bool has_hout = factor_damped_cholesky_live_ex(Hout_rot, rows, (double)damp_ratio, Lout, &damp_out);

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
        const float raw_sup = (max_b * 1.03f <= 65504.0f) ? (max_b * 1.03f) : max_b;
        sioq_encode_scale_f16(raw_sup, &sup_h);
        row_sup[r] = sioq_f16_to_f32(sup_h);
    }

    int st = 0;

    /* Pass 1: reverse 2-sided block-128 LDLQ sweep */
    for (int tc_i = (int)tc_cnt - 1; tc_i >= 0 && st == 0; --tc_i) {
        const uint32_t tc = (uint32_t)tc_i;
        const uint32_t next_col = (tc + 1u) * 128u;
        const uint32_t rem_cols = cols - next_col;
        const double *Lin_bb = Lin + (size_t)(tc * 128u) * cols + (size_t)tc * 128u;
        memset(F_col, 0, (size_t)rows * 128u * sizeof(double));

        for (int tr_i = (int)tr_cnt - 1; tr_i >= 0 && st == 0; --tr_i) {
            const uint32_t tr = (uint32_t)tr_i;
            const uint32_t r0 = tr * 128u;
            const sioq_rate_q4_t rq = (sioq_rate_q4_t)((slab_axis == 0) ? slab_rates[tr] : slab_rates[tc]);

            memset(R_tile, 0, (size_t)(128u * 128u) * sizeof(double));
            if (has_hin && rem_cols > 0u) {
                dgemm_nn(128u, 128u, rem_cols,
                         E_rot + (size_t)r0 * cols + next_col, cols,
                         Lin + (size_t)next_col * cols + (size_t)tc * 128u, cols,
                         R_tile, 128u, 0.0);
            }
            memset(O_tile, 0, (size_t)(128u * 128u) * sizeof(double));
            if (has_hout && tr + 1u < tr_cnt) {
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
            if (has_hin && rem_cols > 0u) solve_right_lower(128u, 128u, Lin_bb, cols, R_solved, 128u);

            for (uint32_t r = 0u; r < 128u; ++r) {
                const float *wr = W_rot + (size_t)(r0 + r) * cols + (size_t)tc * 128u;
                for (uint32_t c = 0u; c < 128u; ++c) {
                    W_tgt[(size_t)r * 128u + c] = wr[c] + (float)(R_solved[(size_t)r * 128u + c] + O_tile[(size_t)r * 128u + c]);
                }
            }

            st = (int)encode_tile_row_u4(W_tgt, W_rot, cols, r0, tc, rq, false, lut, cb_rms, row_sup, cand_Q, cand_E);
            if (st != 0) break;

            for (uint32_t lr = 0u; lr < 128u; ++lr) {
                memcpy(Q_rot + (size_t)(r0 + lr) * cols + (size_t)tc * 128u, cand_Q + (size_t)lr * 128u, 128u * sizeof(float));
                memcpy(E_rot + (size_t)(r0 + lr) * cols + (size_t)tc * 128u, cand_E + (size_t)lr * 128u, 128u * sizeof(double));
            }
            if (has_hout) {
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

    /* Pass 2..num_passes: exact monotone Gauss-Seidel coordinate descent */
    if (st == 0 && num_passes >= 2u && has_hin) {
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
                dgemm_nn(rows, cols, cols, E_rot, cols, Hin_rot, cols, M, cols, 0.0);
                for (uint32_t pass = 1u; pass < num_passes && st == 0; ++pass) {
                    uint32_t accepted = 0u;
                    for (int tc_i = (int)tc_cnt - 1; tc_i >= 0 && st == 0; --tc_i) {
                        const uint32_t tc = (uint32_t)tc_i;
                        const double *H_bb = Hin_rot + (size_t)(tc * 128u) * cols + (size_t)tc * 128u;
                        const double *L_b  = Lin_diag + (size_t)tc * 128u * 128u;
                        for (int tr_i = (int)tr_cnt - 1; tr_i >= 0 && st == 0; --tr_i) {
                            const uint32_t tr = (uint32_t)tr_i;
                            const uint32_t r0 = tr * 128u;
                            const sioq_rate_q4_t rq = (sioq_rate_q4_t)((slab_axis == 0) ? slab_rates[tr] : slab_rates[tc]);

                            if (has_hout) {
                                dgemm_nn(128u, 128u, rows,
                                         Hout_rot + (size_t)r0 * rows, rows,
                                         M + (size_t)tc * 128u, cols,
                                         G_full, 128u, 0.0);
                            } else {
                                for (uint32_t r = 0u; r < 128u; ++r) {
                                    memcpy(G_full + (size_t)r * 128u,
                                           M + (size_t)(r0 + r) * cols + (size_t)tc * 128u, 128u * sizeof(double));
                                }
                            }
                            dgemm_nn(128u, 128u, 128u,
                                     E_rot + (size_t)r0 * cols + (size_t)tc * 128u, cols,
                                     H_bb, cols, tmp128, 128u, 0.0);
                            if (has_hout) {
                                dgemm_nn(128u, 128u, 128u,
                                         Hout_rot + (size_t)r0 * rows + (size_t)r0, rows,
                                         tmp128, 128u, A_self, 128u, 0.0);
                            } else {
                                memcpy(A_self, tmp128, (size_t)(128u * 128u) * sizeof(double));
                            }
                            for (size_t i = 0u; i < 128u * 128u; ++i) R_tile[i] = G_full[i] - A_self[i];

                            if (has_hout) {
                                const double *U_a = Lout_diag + (size_t)tr * 128u * 128u;
                                solve_left_lower(128u, 128u, U_a, 128u, R_tile, 128u);
                                solve_left_lower_T(128u, 128u, U_a, 128u, R_tile, 128u);
                            }
                            solve_right_lower_T(128u, 128u, L_b, 128u, R_tile, 128u);
                            solve_right_lower(128u, 128u, L_b, 128u, R_tile, 128u);

                            for (uint32_t r = 0u; r < 128u; ++r) {
                                const float *wr = W_rot + (size_t)(r0 + r) * cols + (size_t)tc * 128u;
                                for (uint32_t c = 0u; c < 128u; ++c) {
                                    W_tgt[(size_t)r * 128u + c] = wr[c] + (float)R_tile[(size_t)r * 128u + c];
                                }
                            }
                            st = (int)encode_tile_row_u4(W_tgt, W_rot, cols, r0, tc, rq, false, lut, cb_rms, row_sup, cand_Q, cand_E);
                            if (st != 0) break;

                            for (uint32_t r = 0u; r < 128u; ++r) {
                                const double *e_old = E_rot + (size_t)(r0 + r) * cols + (size_t)tc * 128u;
                                const double *e_new = cand_E + (size_t)r * 128u;
                                double *der = dE + (size_t)r * 128u;
                                for (uint32_t c = 0u; c < 128u; ++c) der[c] = e_new[c] - e_old[c];
                            }
                            dgemm_nn(128u, 128u, 128u, dE, 128u, H_bb, cols, tmp128, 128u, 0.0);
                            if (has_hout) {
                                dgemm_nn(128u, 128u, 128u,
                                         Hout_rot + (size_t)r0 * rows + (size_t)r0, rows,
                                         tmp128, 128u, A_self, 128u, 0.0);
                            } else {
                                memcpy(A_self, tmp128, (size_t)(128u * 128u) * sizeof(double));
                            }
                            double dL = 0.0;
                            for (size_t i = 0u; i < 128u * 128u; ++i) dL += dE[i] * (A_self[i] + 2.0 * G_full[i]);
                            if (dL < -1e-18) {
                                for (uint32_t lr = 0u; lr < 128u; ++lr) {
                                    memcpy(Q_rot + (size_t)(r0 + lr) * cols + (size_t)tc * 128u, cand_Q + (size_t)lr * 128u, 128u * sizeof(float));
                                    memcpy(E_rot + (size_t)(r0 + lr) * cols + (size_t)tc * 128u, cand_E + (size_t)lr * 128u, 128u * sizeof(double));
                                }
                                dgemm_nn(128u, cols, 128u,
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
        free(Lin_diag); free(Lout_diag); free(M); free(G_full); free(A_self); free(dE); free(tmp128);
    }

    /* Inverse 2D FWHT-128 -> unrotated out_W_hat */
    if (st == 0) {
        for (uint32_t tr = 0u; tr < tr_cnt; ++tr) {
            for (uint32_t tc = 0u; tc < tc_cnt; ++tc) {
                for (uint32_t r = 0u; r < 128u; ++r) {
                    memcpy(w_tile + (size_t)r * 128u,
                           Q_rot + (size_t)(tr * 128u + r) * cols + (size_t)tc * 128u, 128u * sizeof(float));
                }
                sioq_fwht128_2d_inverse(w_tile, sL + (size_t)tr * 128u, sR + (size_t)tc * 128u);
                for (uint32_t r = 0u; r < 128u; ++r) {
                    memcpy(out_W_hat + (size_t)(tr * 128u + r) * cols + (size_t)tc * 128u,
                           w_tile + (size_t)r * 128u, 128u * sizeof(float));
                }
            }
        }
    }

    free(lut); free(sL); free(sR); free(W_rot); free(Q_rot); free(Hin_rot); free(Lin);
    free(Hout_rot); free(Lout); free(E_rot); free(F_col); free(R_tile); free(O_tile);
    free(h_tile); free(w_tile); free(W_tgt); free(row_sup); free(cand_Q); free(cand_E);
    return st;
}

/* Measure exact empirical curvature-weighted distortion D_s(r) for each 128-neuron slab s
 * and each candidate rate r in cand_rates[0..n_rates-1] under CPT-I8 + ROW_U4_G128 + ROT_H128. */
int probe03_slab_distortion_table(const float *W,
                                  const double *H_in,
                                  const double *H_out,
                                  uint32_t rows, uint32_t cols,
                                  int32_t slab_axis,
                                  const int32_t *cand_rates,
                                  uint32_t n_rates,
                                  uint64_t rot_seed_left,
                                  uint64_t rot_seed_right,
                                  double *out_D_table) {
    const uint32_t tr_cnt = rows >> 7u;
    const uint32_t tc_cnt = cols >> 7u;
    const uint32_t n_slabs = (slab_axis == 0) ? tr_cnt : tc_cnt;
    const uint32_t n_states = 4096u;

    float  *lut     = (float  *)malloc((size_t)n_states * sizeof(float));
    float  *sL      = (float  *)malloc((size_t)rows * sizeof(float));
    float  *sR      = (float  *)malloc((size_t)cols * sizeof(float));
    float  *W_rot   = (float  *)malloc((size_t)rows * cols * sizeof(float));
    float  *row_sup = (float  *)calloc((size_t)rows, sizeof(float));
    float  *w_tile  = (float  *)malloc((size_t)(128u * 128u) * sizeof(float));
    float  *cand_Q  = (float  *)malloc((size_t)(128u * 128u) * sizeof(float));
    double *cand_E  = (double *)malloc((size_t)(128u * 128u) * sizeof(double));
    double *Hin_blk = (double *)malloc((size_t)tc_cnt * 128u * 128u * sizeof(double));
    double *Hout_blk= (double *)malloc((size_t)tr_cnt * 128u * 128u * sizeof(double));
    double *h_tile  = (double *)malloc((size_t)(128u * 128u) * sizeof(double));
    double *tmp1    = (double *)malloc((size_t)(128u * 128u) * sizeof(double));
    double *tmp2    = (double *)malloc((size_t)(128u * 128u) * sizeof(double));

    if (!lut || !sL || !sR || !W_rot || !row_sup || !w_tile || !cand_Q || !cand_E ||
        !Hin_blk || !Hout_blk || !h_tile || !tmp1 || !tmp2) {
        free(lut); free(sL); free(sR); free(W_rot); free(row_sup); free(w_tile);
        free(cand_Q); free(cand_E); free(Hin_blk); free(Hout_blk); free(h_tile);
        free(tmp1); free(tmp2);
        return -1;
    }

    sioq_codebook_fill_lut12(SIOQ_CB_CPT_I8, lut);
    double cb_sq = 0.0;
    uint32_t cb_cnt = 0u;
    for (uint32_t i = 0u; i < n_states; i += 16u) {
        cb_sq += (double)lut[i] * (double)lut[i];
        cb_cnt++;
    }
    const float cb_rms = (float)sqrt(cb_sq / (double)cb_cnt);

    sioq_gen_signs(rot_seed_left, rows, sL);
    sioq_gen_signs(rot_seed_right, cols, sR);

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
    for (uint32_t tc = 0u; tc < tc_cnt; ++tc) {
        for (uint32_t r = 0u; r < 128u; ++r) {
            memcpy(h_tile + (size_t)r * 128u,
                   H_in + (size_t)(tc * 128u + r) * cols + (size_t)tc * 128u, 128u * sizeof(double));
        }
        fwht128_2d_forward_f64(h_tile, sR + (size_t)tc * 128u, sR + (size_t)tc * 128u);
        memcpy(Hin_blk + (size_t)tc * 128u * 128u, h_tile, (size_t)(128u * 128u) * sizeof(double));
    }
    for (uint32_t tr = 0u; tr < tr_cnt; ++tr) {
        for (uint32_t r = 0u; r < 128u; ++r) {
            memcpy(h_tile + (size_t)r * 128u,
                   H_out + (size_t)(tr * 128u + r) * rows + (size_t)tr * 128u, 128u * sizeof(double));
        }
        fwht128_2d_forward_f64(h_tile, sL + (size_t)tr * 128u, sL + (size_t)tr * 128u);
        memcpy(Hout_blk + (size_t)tr * 128u * 128u, h_tile, (size_t)(128u * 128u) * sizeof(double));
    }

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
        sioq_encode_scale_f16((max_b * 1.03f <= 65504.0f) ? (max_b * 1.03f) : max_b, &sup_h);
        row_sup[r] = sioq_f16_to_f32(sup_h);
    }

    memset(out_D_table, 0, (size_t)n_slabs * n_rates * sizeof(double));
    for (uint32_t ri = 0u; ri < n_rates; ++ri) {
        const sioq_rate_q4_t rq = (sioq_rate_q4_t)cand_rates[ri];
        for (uint32_t tr = 0u; tr < tr_cnt; ++tr) {
            for (uint32_t tc = 0u; tc < tc_cnt; ++tc) {
                for (uint32_t r = 0u; r < 128u; ++r) {
                    memcpy(w_tile + (size_t)r * 128u,
                           W_rot + (size_t)(tr * 128u + r) * cols + (size_t)tc * 128u, 128u * sizeof(float));
                }
                encode_tile_row_u4(w_tile, W_rot, cols, tr * 128u, tc, rq, true, lut, cb_rms, row_sup, cand_Q, cand_E);
                /* Exact block-diagonal two-sided distortion tr(Hout_blk[tr] * E * Hin_blk[tc] * E^T) */
                dgemm_nn(128u, 128u, 128u, cand_E, 128u, Hin_blk + (size_t)tc * 128u * 128u, 128u, tmp1, 128u, 0.0);
                dgemm_nn(128u, 128u, 128u, Hout_blk + (size_t)tr * 128u * 128u, 128u, tmp1, 128u, tmp2, 128u, 0.0);
                double tr_val = 0.0;
                for (size_t i = 0u; i < 128u * 128u; ++i) tr_val += tmp2[i] * cand_E[i];
                const uint32_t s = (slab_axis == 0) ? tr : tc;
                out_D_table[(size_t)s * n_rates + ri] += (tr_val > 0.0) ? tr_val : 0.0;
            }
        }
    }

    free(lut); free(sL); free(sR); free(W_rot); free(row_sup); free(w_tile);
    free(cand_Q); free(cand_E); free(Hin_blk); free(Hout_blk); free(h_tile);
    free(tmp1); free(tmp2);
    return 0;
}

/* Exact two-sided distortion tr(H_out * E * H_in * E^T) and signal tr(H_out * W * H_in * W^T)
 * plus unweighted ||E||_F^2 and ||W||_F^2. */
void probe03_eval_2sided_metrics(const float *W_ref,
                                 const float *W_hat,
                                 const double *H_in,
                                 const double *H_out,
                                 uint32_t rows, uint32_t cols,
                                 double *out_metrics_4) {
    const size_t n = (size_t)rows * cols;
    double *Wd  = (double *)malloc(n * sizeof(double));
    double *Ed  = (double *)malloc(n * sizeof(double));
    double *T1  = (double *)malloc(n * sizeof(double));
    double *T2  = (double *)malloc(n * sizeof(double));
    double unw_sig = 0.0, unw_err = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        const double w = (double)W_ref[i];
        const double e = w - (double)W_hat[i];
        Wd[i] = w;
        Ed[i] = e;
        unw_sig += w * w;
        unw_err += e * e;
    }
    dgemm_nn(rows, cols, cols, Ed, cols, H_in, cols, T1, cols, 0.0);
    dgemm_nn(rows, cols, rows, H_out, rows, T1, cols, T2, cols, 0.0);
    double w_err = 0.0;
    for (size_t i = 0u; i < n; ++i) w_err += T2[i] * Ed[i];

    dgemm_nn(rows, cols, cols, Wd, cols, H_in, cols, T1, cols, 0.0);
    dgemm_nn(rows, cols, rows, H_out, rows, T1, cols, T2, cols, 0.0);
    double w_sig = 0.0;
    for (size_t i = 0u; i < n; ++i) w_sig += T2[i] * Wd[i];

    out_metrics_4[0] = (w_err > 0.0) ? w_err : 0.0;
    out_metrics_4[1] = (w_sig > 0.0) ? w_sig : 0.0;
    out_metrics_4[2] = unw_err;
    out_metrics_4[3] = unw_sig;
    free(Wd); free(Ed); free(T1); free(T2);
}

/* Fast FP64 GEMM C = A * B^T: A [M x K], B [N x K], C [M x N] */
void probe03_dgemm_nt(uint32_t m, uint32_t n, uint32_t k,
                      const double *A, const double *B, double *C) {
#if SIOQ_USE_ACCELERATE
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                (int)m, (int)n, (int)k,
                1.0, A, (int)k, B, (int)k, 0.0, C, (int)n);
#else
    for (uint32_t i = 0u; i < m; ++i) {
        for (uint32_t j = 0u; j < n; ++j) {
            double s = 0.0;
            const double *ai = A + (size_t)i * k;
            const double *bj = B + (size_t)j * k;
            for (uint32_t p = 0u; p < k; ++p) s += ai[p] * bj[p];
            C[(size_t)i * n + j] = s;
        }
    }
#endif
}

/* Fast FP64 Gram H = (1/B) * X^T * X where X is [B x D] */
void probe03_gram_f64(const double *X, uint32_t B, uint32_t D, double *H_out) {
    const double alpha = 1.0 / (double)B;
#if SIOQ_USE_ACCELERATE
    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                (int)D, (int)D, (int)B,
                alpha, X, (int)D, X, (int)D, 0.0, H_out, (int)D);
#else
    memset(H_out, 0, (size_t)D * D * sizeof(double));
    for (uint32_t b = 0u; b < B; ++b) {
        const double *xb = X + (size_t)b * D;
        for (uint32_t i = 0u; i < D; ++i) {
            const double xi = xb[i] * alpha;
            double *hi = H_out + (size_t)i * D;
            for (uint32_t j = 0u; j < D; ++j) hi[j] += xi * xb[j];
        }
    }
#endif
}

/* Compute exact residual Fisher H_res [D x D] = (1/B) sum_b gain^2 * U^T (diag(p_b) - p_b p_b^T) U,
 * where Z_ref = gain * R_ref * U^T (R_ref is [B x D], U is [V x D]). */
void probe03_residual_fisher(const double *R_ref, const double *U,
                             uint32_t B, uint32_t D, uint32_t V,
                             double gain, double *H_res_out) {
    double *Z = (double *)malloc((size_t)B * V * sizeof(double));
    double *p = (double *)malloc((size_t)V * sizeof(double));
    double *Up = (double *)malloc((size_t)D * sizeof(double));
    double *Wbuf = (double *)malloc((size_t)V * D * sizeof(double));
    memset(H_res_out, 0, (size_t)D * D * sizeof(double));

    probe03_dgemm_nt(B, V, D, R_ref, U, Z);
    const double invB = (gain * gain) / (double)B;

    /* Accumulate sum_b (diag(p_b) - p_b p_b^T) in V-space first:
     * Actually average Fisher weight matrix F_v = (1/B) sum_b (diag(p_b) - p_b p_b^T) is [V x V],
     * then H_res = gain^2 * U^T * F_v * U -> ONLY TWO GEMMs! */
    double *Fv = (double *)calloc((size_t)V * V, sizeof(double));
    for (uint32_t b = 0u; b < B; ++b) {
        const double *zb = Z + (size_t)b * V;
        double mx = -1e300;
        for (uint32_t v = 0u; v < V; ++v) {
            double val = zb[v] * gain;
            if (val > mx) mx = val;
        }
        double sp = 0.0;
        for (uint32_t v = 0u; v < V; ++v) {
            p[v] = exp(zb[v] * gain - mx);
            sp += p[v];
        }
        for (uint32_t v = 0u; v < V; ++v) p[v] /= sp;
        for (uint32_t v = 0u; v < V; ++v) {
            const double pv = p[v];
            Fv[(size_t)v * V + v] += pv * invB;
            double *fr = Fv + (size_t)v * V;
            const double m = pv * invB;
            for (uint32_t u = 0u; u < V; ++u) fr[u] -= m * p[u];
        }
    }
    /* Wbuf = Fv * U [V x D] */
    dgemm_nn(V, D, V, Fv, V, U, D, Wbuf, D, 0.0);
    /* H_res = U^T * Wbuf [D x D] */
#if SIOQ_USE_ACCELERATE
    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                (int)D, (int)D, (int)V,
                1.0, U, (int)D, Wbuf, (int)D, 0.0, H_res_out, (int)D);
#else
    for (uint32_t i = 0u; i < D; ++i) {
        for (uint32_t j = 0u; j < D; ++j) {
            double s = 0.0;
            for (uint32_t v = 0u; v < V; ++v) s += U[(size_t)v * D + i] * Wbuf[(size_t)v * D + j];
            H_res_out[(size_t)i * D + j] = s;
        }
    }
#endif
    /* Symmetrize */
    for (uint32_t i = 0u; i < D; ++i) {
        for (uint32_t j = i + 1u; j < D; ++j) {
            double a = 0.5 * (H_res_out[(size_t)i * D + j] + H_res_out[(size_t)j * D + i]);
            H_res_out[(size_t)i * D + j] = a;
            H_res_out[(size_t)j * D + i] = a;
        }
    }
    free(Z); free(p); free(Up); free(Wbuf); free(Fv);
}

/* Compute exact Gauss-Newton H_out_up [I x I] = (1/B) sum_b diag(d_b) * G_dn * diag(d_b),
 * where G_dn = W_down^T * H_res * W_down [I x I] and d_b [B x I].
 * Notice: (H_out_up)_{ij} = G_dn_{ij} * ((1/B) sum_b d_{bi} * d_{bj}) = G_dn \odot ((1/B) D^T D)! */
void probe03_up_hessian_out(const double *W_down, const double *H_res,
                            const double *D_act, uint32_t B, uint32_t D, uint32_t Inter,
                            double *H_out_up) {
    double *HW = (double *)malloc((size_t)D * Inter * sizeof(double));
    double *Gdn = (double *)malloc((size_t)Inter * Inter * sizeof(double));
    double *DD = (double *)malloc((size_t)Inter * Inter * sizeof(double));
    dgemm_nn(D, Inter, D, H_res, D, W_down, Inter, HW, Inter, 0.0);
#if SIOQ_USE_ACCELERATE
    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                (int)Inter, (int)Inter, (int)D,
                1.0, W_down, (int)Inter, HW, (int)Inter, 0.0, Gdn, (int)Inter);
#else
    for (uint32_t i = 0u; i < Inter; ++i) {
        for (uint32_t j = 0u; j < Inter; ++j) {
            double s = 0.0;
            for (uint32_t d = 0u; d < D; ++d) s += W_down[(size_t)d * Inter + i] * HW[(size_t)d * Inter + j];
            Gdn[(size_t)i * Inter + j] = s;
        }
    }
#endif
    probe03_gram_f64(D_act, B, Inter, DD);
    for (size_t idx = 0u; idx < (size_t)Inter * Inter; ++idx) {
        H_out_up[idx] = Gdn[idx] * DD[idx];
    }
    free(HW); free(Gdn); free(DD);
}

/* Exact FP64 mean KL(softmax(gain * R_ref * U^T) || softmax(gain * R_hat * U^T)) */
double probe03_logit_kl_f64(const double *R_ref, const double *R_hat,
                            const double *U, uint32_t B, uint32_t D, uint32_t V,
                            double gain) {
    double *Zr = (double *)malloc((size_t)B * V * sizeof(double));
    double *Zh = (double *)malloc((size_t)B * V * sizeof(double));
    probe03_dgemm_nt(B, V, D, R_ref, U, Zr);
    probe03_dgemm_nt(B, V, D, R_hat, U, Zh);

    double kl_sum = 0.0;
    double *pr = (double *)malloc((size_t)V * sizeof(double));
    double *ph = (double *)malloc((size_t)V * sizeof(double));
    for (uint32_t b = 0u; b < B; ++b) {
        const double *zr = Zr + (size_t)b * V;
        const double *zh = Zh + (size_t)b * V;
        double mr = -1e300, mh = -1e300;
        for (uint32_t v = 0u; v < V; ++v) {
            double vr = zr[v] * gain;
            double vh = zh[v] * gain;
            if (vr > mr) mr = vr;
            if (vh > mh) mh = vh;
        }
        double sr = 0.0, sh = 0.0;
        for (uint32_t v = 0u; v < V; ++v) {
            pr[v] = exp(zr[v] * gain - mr);
            ph[v] = exp(zh[v] * gain - mh);
            sr += pr[v];
            sh += ph[v];
        }
        double kl = 0.0;
        for (uint32_t v = 0u; v < V; ++v) {
            double pn = pr[v] / sr;
            double qn = ph[v] / sh;
            if (qn < 1e-300) qn = 1e-300;
            if (pn > 1e-300) kl += pn * log(pn / qn);
        }
        if (kl > 0.0) kl_sum += kl;
    }
    free(Zr); free(Zh); free(pr); free(ph);
    return kl_sum / (double)B;
}

/* Fast C symmetric matrix permutation H_out[i,j] = H_in[perm[i], perm[j]] */
void probe03_permute_sym_f64(const double *H_in, uint32_t n, const int32_t *perm, double *H_out) {
    for (uint32_t i = 0u; i < n; ++i) {
        const double *src_row = H_in + (size_t)perm[i] * n;
        double *dst_row = H_out + (size_t)i * n;
        for (uint32_t j = 0u; j < n; ++j) {
            dst_row[j] = src_row[perm[j]];
        }
    }
}

/* Forward FFN pass in FP64:
 *   mode == 0 (SwiGLU): h = SiLU(X * W_gate^T) * (X * W_up^T), Y = h * W_down^T
 *   mode == 1 (ReLU^2): u = ReLU(X * W_up^T + bias), h = u * u, Y = h * W_down^T
 * Optionally outputs H_act [B x I] and D_act [B x I] (exact local derivative wrt up_proj output). */
void probe03_ffn_forward(const double *X,
                         const double *W_up,
                         const double *W_gate,
                         const double *bias,
                         const double *W_down,
                         uint32_t B, uint32_t D, uint32_t Inter,
                         int32_t mode,
                         double *H_act_out,
                         double *D_act_out,
                         double *Y_out) {
    double *U_pre = (double *)malloc((size_t)B * Inter * sizeof(double));
    double *H_act = H_act_out ? H_act_out : (double *)malloc((size_t)B * Inter * sizeof(double));
    probe03_dgemm_nt(B, Inter, D, X, W_up, U_pre);

    if (mode == 0) {
        double *G_pre = (double *)malloc((size_t)B * Inter * sizeof(double));
        probe03_dgemm_nt(B, Inter, D, X, W_gate, G_pre);
        const size_t n = (size_t)B * Inter;
        for (size_t idx = 0u; idx < n; ++idx) {
            const double g = G_pre[idx];
            const double silu = g / (1.0 + exp(-g));
            H_act[idx] = silu * U_pre[idx];
            if (D_act_out) D_act_out[idx] = silu;
        }
        free(G_pre);
    } else {
        for (uint32_t b = 0u; b < B; ++b) {
            for (uint32_t i = 0u; i < Inter; ++i) {
                const size_t idx = (size_t)b * Inter + i;
                double v = U_pre[idx] + (bias ? bias[i] : 0.0);
                if (v > 0.0) {
                    H_act[idx] = v * v;
                    if (D_act_out) D_act_out[idx] = 2.0 * v;
                } else {
                    H_act[idx] = 0.0;
                    if (D_act_out) D_act_out[idx] = 0.0;
                }
            }
        }
    }
    probe03_dgemm_nt(B, D, Inter, H_act, W_down, Y_out);
    free(U_pre);
    if (!H_act_out) free(H_act);
}
"""


class Probe03Helper:
    """Compiles and loads the temporary C/Accelerate helper linked against build/libsioq.dylib."""

    def __init__(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory(prefix="sioq_probe03_")
        tmp = Path(self._tmpdir.name)
        c_path = tmp / "probe03_helper.c"
        ext = "dylib" if platform.system() == "Darwin" else "so"
        so_path = tmp / f"libprobe03_helper.{ext}"
        c_path.write_text(HELPER_C_SRC, encoding="utf-8")

        build_dir = REPO_ROOT / "build"
        static_lib = build_dir / "libsioq.a"
        cmd = [
            "cc", "-O3", "-shared", "-fPIC",
            f"-I{REPO_ROOT / 'include'}",
            f"-I{REPO_ROOT / 'src' / 'core'}",
            str(c_path),
        ]
        if static_lib.exists():
            cmd.append(str(static_lib))
        else:
            cmd.extend([f"-L{build_dir}", "-lsioq", f"-Wl,-rpath,{build_dir}"])
        cmd.extend(["-lm", "-o", str(so_path)])
        if platform.system() == "Darwin":
            cmd.extend(["-framework", "Accelerate"])
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Failed to compile probe03 helper:\n{proc.stderr}")

        self.lib = ctypes.CDLL(str(so_path))
        self._bind()

    def _bind(self) -> None:
        c_fp = ctypes.POINTER(ctypes.c_float)
        c_dp = ctypes.POINTER(ctypes.c_double)
        c_ip = ctypes.POINTER(ctypes.c_int32)

        self.lib.probe03_slab_ldlq_2sided.argtypes = [
            c_fp, c_dp, c_dp,
            ctypes.c_uint32, ctypes.c_uint32,
            c_ip, ctypes.c_int32, ctypes.c_uint32, ctypes.c_float,
            ctypes.c_uint64, ctypes.c_uint64, c_fp,
        ]
        self.lib.probe03_slab_ldlq_2sided.restype = ctypes.c_int

        self.lib.probe03_slab_distortion_table.argtypes = [
            c_fp, c_dp, c_dp,
            ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_int32, c_ip, ctypes.c_uint32,
            ctypes.c_uint64, ctypes.c_uint64, c_dp,
        ]
        self.lib.probe03_slab_distortion_table.restype = ctypes.c_int

        self.lib.probe03_eval_2sided_metrics.argtypes = [
            c_fp, c_fp, c_dp, c_dp,
            ctypes.c_uint32, ctypes.c_uint32, c_dp,
        ]
        self.lib.probe03_eval_2sided_metrics.restype = None

        self.lib.probe03_dgemm_nt.argtypes = [
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            c_dp, c_dp, c_dp,
        ]
        self.lib.probe03_dgemm_nt.restype = None

        self.lib.probe03_gram_f64.argtypes = [c_dp, ctypes.c_uint32, ctypes.c_uint32, c_dp]
        self.lib.probe03_gram_f64.restype = None

        self.lib.probe03_residual_fisher.argtypes = [
            c_dp, c_dp, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_double, c_dp,
        ]
        self.lib.probe03_residual_fisher.restype = None

        self.lib.probe03_up_hessian_out.argtypes = [
            c_dp, c_dp, c_dp, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, c_dp,
        ]
        self.lib.probe03_up_hessian_out.restype = None

        self.lib.probe03_logit_kl_f64.argtypes = [
            c_dp, c_dp, c_dp, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_double,
        ]
        self.lib.probe03_logit_kl_f64.restype = ctypes.c_double

        self.lib.probe03_ffn_forward.argtypes = [
            c_dp, c_dp, c_dp, c_dp, c_dp,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int32,
            c_dp, c_dp, c_dp,
        ]
        self.lib.probe03_ffn_forward.restype = None

        self.lib.probe03_permute_sym_f64.argtypes = [c_dp, ctypes.c_uint32, c_ip, c_dp]
        self.lib.probe03_permute_sym_f64.restype = None

    def close(self) -> None:
        self._tmpdir.cleanup()


# =============================================================================
# 2. Exact Multiple-Choice Knapsack Problem (MCKP) Solver
# =============================================================================

CANDIDATE_RATES_Q4: dict[int, list[int]] = {
    8:  [6, 7, 8, 9, 10, 12],          # target 2.00 bpw: 1.50 .. 3.00 bpw
    10: [7, 8, 9, 10, 11, 12, 14],     # target 2.50 bpw: 1.75 .. 3.50 bpw
    12: [8, 9, 10, 11, 12, 13, 14, 16], # target 3.00 bpw: 2.00 .. 4.00 bpw
}


def solve_mckp_exact(
    d_table: list[list[float]],
    cand_rates_q4: list[int],
    target_sum_q4: int,
    min_rate_q4: int | None = None,
) -> list[int]:
    """
    Exact DP for Multiple-Choice Knapsack Problem:
      minimize sum_s d_table[s][idx(r_s)]
      subject to sum_s r_s == target_sum_q4 and r_s >= min_rate_q4.
    """
    n_slabs = len(d_table)
    allowed = [
        (idx, r) for idx, r in enumerate(cand_rates_q4)
        if (min_rate_q4 is None or r >= min_rate_q4)
    ]
    if not allowed:
        raise ValueError("No allowed candidate rates after floor filter")

    inf = float("inf")
    dp: dict[int, float] = {0: 0.0}
    back: list[dict[int, tuple[int, int]]] = []

    for s in range(n_slabs):
        ndp: dict[int, float] = {}
        nb: dict[int, tuple[int, int]] = {}
        rem_slabs = n_slabs - 1 - s
        r_min = allowed[0][1]
        r_max = allowed[-1][1]
        for cur_sum, cur_cost in dp.items():
            for idx, r in allowed:
                ns = cur_sum + r
                if ns + rem_slabs * r_min > target_sum_q4:
                    continue
                if ns + rem_slabs * r_max < target_sum_q4:
                    continue
                nc = cur_cost + d_table[s][idx]
                if nc < ndp.get(ns, inf):
                    ndp[ns] = nc
                    nb[ns] = (cur_sum, r)
        dp = ndp
        back.append(nb)

    if target_sum_q4 not in dp:
        raise RuntimeError(f"MCKP infeasible for target_sum_q4={target_sum_q4}")

    chosen = [0] * n_slabs
    cur = target_sum_q4
    for s in range(n_slabs - 1, -1, -1):
        prev_sum, r = back[s][cur]
        chosen[s] = r
        cur = prev_sum
    assert sum(chosen) == target_sum_q4
    return chosen


# =============================================================================
# 3. Realistic MoE Layer & Correlated Calibration/Eval Generator
# =============================================================================

def _make_correlated_factors(dim: int, rank: int, rng: random.Random) -> tuple[list[float], list[float]]:
    """Build correlated covariance factor F [dim x rank] with Zipf spectrum + diagonal residual."""
    # Zipf singular values across latent factors + AR(1)-like local mixing
    f_mat = [0.0] * (dim * rank)
    for k in range(rank):
        sv = 2.6 * ((k + 1.0) ** -0.65)
        for d in range(dim):
            f_mat[d * rank + k] = rng.gauss(0.0, sv / math.sqrt(float(dim)))
    diag_std = [0.35 + 0.55 * ((d % 32) / 31.0) for d in range(dim)]
    return f_mat, diag_std


def _sample_correlated_inputs(
    helper: Probe03Helper,
    b_count: int,
    dim: int,
    rank: int,
    f_mat: list[float],
    diag_std: list[float],
    rng: random.Random,
) -> ctypes.Array:
    """Sample X [b_count x dim] with strong channel correlation & outlier spikes (condition ~200)."""
    z = (ctypes.c_double * (b_count * rank))(*[rng.gauss(0.0, 1.0) for _ in range(b_count * rank)])
    f_arr = (ctypes.c_double * (dim * rank))(*f_mat)
    x = (ctypes.c_double * (b_count * dim))()
    helper.lib.probe03_dgemm_nt(b_count, dim, rank, z, f_arr, x)
    # Add diagonal noise + realistic LLM activation outlier channels (~2% of dims)
    n_hot = max(2, dim // 48)
    for b in range(b_count):
        base = b * dim
        s2 = 0.0
        for d in range(dim):
            v = x[base + d] + rng.gauss(0.0, diag_std[d])
            if d < n_hot:
                v *= 3.2
            x[base + d] = v
            s2 += v * v
        inv_rms = 1.0 / math.sqrt(s2 / float(dim) + 1e-12)
        for d in range(dim):
            x[base + d] *= inv_rms
    return x


def build_moe_expert_instance(
    helper: Probe03Helper,
    arch: str,
    hidden_dim: int,
    inter_dim: int,
    vocab_dim: int,
    b_cal: int,
    b_eval: int,
    seed: int,
    importance_scale: float = 1.0,
) -> dict[str, Any]:
    """
    Generate a realistic SwiGLU or ReLU^2 MoE expert (W_up, W_gate, bias, W_down),
    correlated input stream X_cal / X_eval (zero overlap), downstream readout U,
    and exact Gauss-Newton two-sided calibration Hessians (H_in, H_out).
    """
    rng = random.Random(seed)
    mode = 0 if arch == "swiglu" else 1

    # 1. Heavy-tailed neuron importance spectrum (Zipf + lognormal, randomly permuted across 0..I-1)
    #    Matches published MoE intermediate neuron importance curves (top 15% carry >60% curvature).
    ranks = list(range(inter_dim))
    rng.shuffle(ranks)
    up_row_scale = [0.0] * inter_dim
    dn_col_scale = [0.0] * inter_dim
    relu2_bias = [0.0] * inter_dim

    for i in range(inter_dim):
        rk = ranks[i]
        # Power-law rank importance + lognormal scatter
        zipf_part = ((rk + 6.0) / float(inter_dim)) ** (-0.62 if arch == "swiglu" else -0.70)
        logn_part = math.exp(rng.gauss(0.0, 0.35))
        imp = zipf_part * logn_part
        # Normalize median scale nicely
        if arch == "swiglu":
            up_row_scale[i] = 0.032 * (imp ** 0.45)
            dn_col_scale[i] = 0.032 * (imp ** 0.55) * importance_scale
            relu2_bias[i] = 0.0
        else:
            # ReLU^2: ~85-90% sparsity per token, with heterogeneous firing threshold across neurons!
            # Top-importance neurons fire more frequently (~30-42%) and have stronger outgoing weights;
            # tail neurons fire rarely (~2-6%) and have weaker outgoing weights.
            frac = rk / float(max(1, inter_dim - 1))  # 0 = hottest, 1 = coldest
            # Pre-activation std is ~0.045 * sqrt(D) ~= 1.0 -> threshold in [0.25, 2.05] gives ~87-89% avg sparsity
            up_row_scale[i] = (0.042 if hidden_dim == 512 else 0.042 * math.sqrt(512.0 / hidden_dim)) * (0.75 + 0.55 * ((1.0 - frac) ** 1.5))
            dn_col_scale[i] = 0.024 * (imp ** 0.50) * importance_scale
            relu2_bias[i] = -(0.35 + 1.65 * (frac ** 0.85))

    # 2. Weights: W_up [I x D], W_gate [I x D], W_down [D x I]
    w_up_list = [0.0] * (inter_dim * hidden_dim)
    w_gate_list = [0.0] * (inter_dim * hidden_dim)
    w_down_list = [0.0] * (hidden_dim * inter_dim)

    for i in range(inter_dim):
        su = up_row_scale[i]
        sg = 0.036
        base = i * hidden_dim
        for d in range(hidden_dim):
            w_up_list[base + d] = rng.gauss(0.0, su)
            if mode == 0:
                w_gate_list[base + d] = rng.gauss(0.0, sg)

    for d in range(hidden_dim):
        base = d * inter_dim
        for i in range(inter_dim):
            w_down_list[base + i] = rng.gauss(0.0, dn_col_scale[i])

    # Normalize FFN output RMS relative to residual stream so residual+FFN has realistic SNR
    w_up_f64 = (ctypes.c_double * (inter_dim * hidden_dim))(*w_up_list)
    w_gate_f64 = (ctypes.c_double * (inter_dim * hidden_dim))(*w_gate_list)
    bias_f64 = (ctypes.c_double * inter_dim)(*relu2_bias)
    w_down_f64 = (ctypes.c_double * (hidden_dim * inter_dim))(*w_down_list)

    # 3. Correlated calibration & held-out evaluation inputs (zero overlap!)
    rank = min(48, hidden_dim // 4)
    f_mat, diag_std = _make_correlated_factors(hidden_dim, rank, rng)
    rng_cal = random.Random(seed ^ 0x11111111)
    rng_eval = random.Random(seed ^ 0x22222222)
    x_cal = _sample_correlated_inputs(helper, b_cal, hidden_dim, rank, f_mat, diag_std, rng_cal)
    x_eval = _sample_correlated_inputs(helper, b_eval, hidden_dim, rank, f_mat, diag_std, rng_eval)

    # Forward pass on cal to normalize W_down so ||Y_ffn||_rms ~= 0.65 * ||X||_rms
    h_cal = (ctypes.c_double * (b_cal * inter_dim))()
    d_cal = (ctypes.c_double * (b_cal * inter_dim))()
    y_cal = (ctypes.c_double * (b_cal * hidden_dim))()
    helper.lib.probe03_ffn_forward(
        x_cal, w_up_f64, w_gate_f64, bias_f64, w_down_f64,
        b_cal, hidden_dim, inter_dim, mode, h_cal, d_cal, y_cal,
    )
    y_rms = math.sqrt(sum(y_cal[k] * y_cal[k] for k in range(b_cal * hidden_dim)) / float(b_cal * hidden_dim) + 1e-12)
    scale_dn = 0.65 / y_rms
    for k in range(hidden_dim * inter_dim):
        w_down_list[k] *= scale_dn
        w_down_f64[k] = w_down_list[k]
    for k in range(b_cal * hidden_dim):
        y_cal[k] *= scale_dn

    # Measure empirical ReLU^2 sparsity on cal
    zero_cnt = sum(1 for k in range(b_cal * inter_dim) if h_cal[k] == 0.0)
    sparsity = zero_cnt / float(b_cal * inter_dim)

    # 4. Downstream correlated readout matrix U [V x D] (Zipf singular values -> correlated H_out!)
    u_list = [0.0] * (vocab_dim * hidden_dim)
    # Mix low-rank correlated directions + full-rank isotropic readout
    u_dir = [rng.gauss(0.0, 1.0) for _ in range(vocab_dim * rank)]
    for v in range(vocab_dim):
        for d in range(hidden_dim):
            # Project through f_mat for structured curvature correlation
            acc = 0.0
            for k in range(min(16, rank)):
                acc += u_dir[v * rank + k] * f_mat[d * rank + k]
            u_list[v * hidden_dim + d] = 0.7 * acc + rng.gauss(0.0, 1.0 / math.sqrt(float(hidden_dim)))
    u_f64 = (ctypes.c_double * (vocab_dim * hidden_dim))(*u_list)

    # Residual stream R_cal = X_cal + Y_cal; calibrate logit gain so std(logits) == 3.0
    r_cal = (ctypes.c_double * (b_cal * hidden_dim))(*[x_cal[k] + y_cal[k] for k in range(b_cal * hidden_dim)])
    z_tmp = (ctypes.c_double * (b_cal * vocab_dim))()
    helper.lib.probe03_dgemm_nt(b_cal, vocab_dim, hidden_dim, r_cal, u_f64, z_tmp)
    z_mean = sum(z_tmp[k] for k in range(b_cal * vocab_dim)) / float(b_cal * vocab_dim)
    z_var = sum((z_tmp[k] - z_mean) ** 2 for k in range(b_cal * vocab_dim)) / float(b_cal * vocab_dim)
    logit_gain = 3.0 / math.sqrt(z_var + 1e-12)

    # 5. Exact calibration Hessians (zero overlap with eval!)
    h_in_up = (ctypes.c_double * (hidden_dim * hidden_dim))()
    helper.lib.probe03_gram_f64(x_cal, b_cal, hidden_dim, h_in_up)

    h_in_dn = (ctypes.c_double * (inter_dim * inter_dim))()
    helper.lib.probe03_gram_f64(h_cal, b_cal, inter_dim, h_in_dn)

    h_res = (ctypes.c_double * (hidden_dim * hidden_dim))()
    helper.lib.probe03_residual_fisher(r_cal, u_f64, b_cal, hidden_dim, vocab_dim, logit_gain, h_res)

    h_out_up = (ctypes.c_double * (inter_dim * inter_dim))()
    helper.lib.probe03_up_hessian_out(w_down_f64, h_res, d_cal, b_cal, hidden_dim, inter_dim, h_out_up)

    # Held-out reference forward pass
    y_eval_ref = (ctypes.c_double * (b_eval * hidden_dim))()
    helper.lib.probe03_ffn_forward(
        x_eval, w_up_f64, w_gate_f64, bias_f64, w_down_f64,
        b_eval, hidden_dim, inter_dim, mode, None, None, y_eval_ref,
    )
    r_eval_ref = (ctypes.c_double * (b_eval * hidden_dim))(
        *[x_eval[k] + y_eval_ref[k] for k in range(b_eval * hidden_dim)]
    )

    return {
        "arch": arch,
        "mode": mode,
        "hidden_dim": hidden_dim,
        "inter_dim": inter_dim,
        "vocab_dim": vocab_dim,
        "b_cal": b_cal,
        "b_eval": b_eval,
        "sparsity": sparsity,
        "logit_gain": logit_gain,
        "W_up_f32": (ctypes.c_float * (inter_dim * hidden_dim))(*w_up_list),
        "W_up_f64": w_up_f64,
        "W_gate_f64": w_gate_f64,
        "bias_f64": bias_f64,
        "W_down_f32": (ctypes.c_float * (hidden_dim * inter_dim))(*w_down_list),
        "W_down_f64": w_down_f64,
        "U_f64": u_f64,
        "X_eval": x_eval,
        "R_eval_ref": r_eval_ref,
        "H_in_up": h_in_up,
        "H_out_up": h_out_up,
        "H_in_dn": h_in_dn,
        "H_out_dn": h_res,
    }


# =============================================================================
# 4. Permutation & Byte-Accounting Helpers
# =============================================================================

def permute_rows_f32(w: ctypes.Array, rows: int, cols: int, perm: list[int]) -> ctypes.Array:
    out = (ctypes.c_float * (rows * cols))()
    for new_r, old_r in enumerate(perm):
        dst = new_r * cols
        src = old_r * cols
        out[dst : dst + cols] = w[src : src + cols]
    return out


def unpermute_rows_f32(w: ctypes.Array, rows: int, cols: int, perm: list[int]) -> ctypes.Array:
    out = (ctypes.c_float * (rows * cols))()
    for new_r, old_r in enumerate(perm):
        src = new_r * cols
        dst = old_r * cols
        out[dst : dst + cols] = w[src : src + cols]
    return out


def permute_cols_f32(w: ctypes.Array, rows: int, cols: int, perm: list[int]) -> ctypes.Array:
    out = (ctypes.c_float * (rows * cols))()
    for r in range(rows):
        base = r * cols
        for new_c, old_c in enumerate(perm):
            out[base + new_c] = w[base + old_c]
    return out


def unpermute_cols_f32(w: ctypes.Array, rows: int, cols: int, perm: list[int]) -> ctypes.Array:
    out = (ctypes.c_float * (rows * cols))()
    for r in range(rows):
        base = r * cols
        for new_c, old_c in enumerate(perm):
            out[base + old_c] = w[base + new_c]
    return out


def permute_sym_f64(helper: Probe03Helper, h: ctypes.Array, n: int, perm: list[int]) -> ctypes.Array:
    out = (ctypes.c_double * (n * n))()
    p_arr = (ctypes.c_int32 * n)(*perm)
    helper.lib.probe03_permute_sym_f64(h, n, p_arr, out)
    return out


def compute_neuron_importance_joint(inst: dict[str, Any]) -> tuple[list[float], list[float], list[float]]:
    """
    Compute calibration-only per-neuron importance scores:
      - up_imp[i]  = sqrt(H_out_up[i,i]) * ||W_up[i,:]||_2 (or H_in-weighted row norm)
      - dn_imp[i]  = sqrt(H_in_dn[i,i])  * sqrt((W_down^T H_res W_down)[i,i])
      - joint_imp[i] = normalized up_imp[i] + normalized dn_imp[i]
    """
    I = inst["inter_dim"]
    D = inst["hidden_dim"]
    H_in_up = inst["H_in_up"]
    H_out_up = inst["H_out_up"]
    H_in_dn = inst["H_in_dn"]
    H_out_dn = inst["H_out_dn"]
    W_up = inst["W_up_f32"]
    W_dn = inst["W_down_f32"]

    h_in_up_diag = [max(0.0, H_in_up[d * D + d]) for d in range(D)]
    h_out_dn_diag = [max(0.0, H_out_dn[d * D + d]) for d in range(D)]

    up_imp = [0.0] * I
    dn_imp = [0.0] * I
    for i in range(I):
        base_u = i * D
        row_e = sum((W_up[base_u + d] ** 2) * h_in_up_diag[d] for d in range(D))
        up_imp[i] = math.sqrt(max(0.0, H_out_up[i * I + i]) * row_e + 1e-30)

        col_e = sum((W_dn[d * I + i] ** 2) * h_out_dn_diag[d] for d in range(D))
        dn_imp[i] = math.sqrt(max(0.0, H_in_dn[i * I + i]) * col_e + 1e-30)

    m_up = statistics.mean(up_imp) + 1e-30
    m_dn = statistics.mean(dn_imp) + 1e-30
    joint_imp = [up_imp[i] / m_up + dn_imp[i] / m_dn for i in range(I)]
    return up_imp, dn_imp, joint_imp


def exact_tensor_bytes(rows: int, cols: int, slab_rates_q4: list[int], slab_axis: int, has_slab_aux: bool) -> dict[str, int]:
    """Exact SIOQ_TIER_TRELLIS_I8 + ROW_U4_G128 byte accounting (+ 16B/slab aux table for W5)."""
    n_slabs = len(slab_rates_q4)
    if slab_axis == 0:
        assert n_slabs == rows // 128
        # Each 128-row slab has 4 supergroups of 32 rows x (cols/128) col-blocks x (rate_q4 * 128 B)
        payload = sum(4 * (cols // 128) * (r * 128) for r in slab_rates_q4)
    else:
        assert n_slabs == cols // 128
        # Each 128-col slab has (rows/32) supergroups x 1 col-block x (rate_q4 * 128 B)
        payload = sum((rows // 32) * (r * 128) for r in slab_rates_q4)
    nb = cols // 128
    scales = rows * 2 + rows * ((nb + 1) // 2)  # ROW_U4_G128 exact formula
    aux = (n_slabs * 16) if has_slab_aux else 0  # 16B packed sioq_slab_desc_t per slab
    return {"payload": payload, "scales": scales, "aux": aux, "total": payload + scales + aux}


# =============================================================================
# 5. Core Benchmark Evaluation (Arm 1 W1 vs Arm 2 W5)
# =============================================================================

def eval_single_projection(
    helper: Probe03Helper,
    inst: dict[str, Any],
    proj: str,
    target_rate_q4: int,
    perm: list[int],
    rot_seed_l: int,
    rot_seed_r: int,
    min_rate_q4: int | None = None,
) -> dict[str, Any]:
    """Compare Arm 1 (W1 fixed-rate) vs Arm 2 (W5 sorted 128-neuron MCKP slabs) on up_proj or down_proj."""
    I = inst["inter_dim"]
    D = inst["hidden_dim"]
    B_eval = inst["b_eval"]
    V = inst["vocab_dim"]
    mode = inst["mode"]
    gain = inst["logit_gain"]

    if proj == "up_proj":
        rows, cols = I, D
        slab_axis = 0
        W_ref = inst["W_up_f32"]
        H_in = inst["H_in_up"]
        H_out = inst["H_out_up"]
        W_perm = permute_rows_f32(W_ref, rows, cols, perm)
        H_in_perm = H_in
        H_out_perm = permute_sym_f64(helper, H_out, rows, perm)
    else:
        rows, cols = D, I
        slab_axis = 1
        W_ref = inst["W_down_f32"]
        H_in = inst["H_in_dn"]
        H_out = inst["H_out_dn"]
        W_perm = permute_cols_f32(W_ref, rows, cols, perm)
        H_in_perm = permute_sym_f64(helper, H_in, cols, perm)
        H_out_perm = H_out

    n_slabs = I // 128
    cand_q4 = CANDIDATE_RATES_Q4[target_rate_q4]
    fixed_rates = [target_rate_q4] * n_slabs

    # Arm 1: W1 Fixed-rate 2-pass H_in/H_out LDLQ + ROW_U4_G128 (original unsorted neuron order)
    W_hat_w1 = (ctypes.c_float * (rows * cols))()
    fixed_arr = (ctypes.c_int32 * n_slabs)(*fixed_rates)
    st = helper.lib.probe03_slab_ldlq_2sided(
        W_ref, H_in, H_out, rows, cols, fixed_arr, slab_axis, 2, 0.01, rot_seed_l, rot_seed_r, W_hat_w1,
    )
    if st != 0:
        raise RuntimeError(f"probe03_slab_ldlq_2sided (W1) failed: {st}")

    # Arm 2: W5 Sorted 128-neuron slabs -> empirical D_s(r) -> exact MCKP -> 2-pass H_in/H_out LDLQ
    cand_arr = (ctypes.c_int32 * len(cand_q4))(*cand_q4)
    d_flat = (ctypes.c_double * (n_slabs * len(cand_q4)))()
    st = helper.lib.probe03_slab_distortion_table(
        W_perm, H_in_perm, H_out_perm, rows, cols, slab_axis, cand_arr, len(cand_q4), rot_seed_l, rot_seed_r, d_flat,
    )
    if st != 0:
        raise RuntimeError(f"probe03_slab_distortion_table failed: {st}")
    d_table = [
        [float(d_flat[s * len(cand_q4) + ri]) for ri in range(len(cand_q4))]
        for s in range(n_slabs)
    ]
    slab_rates = solve_mckp_exact(d_table, cand_q4, n_slabs * target_rate_q4, min_rate_q4=min_rate_q4)
    slab_arr = (ctypes.c_int32 * n_slabs)(*slab_rates)

    W_hat_w5_perm = (ctypes.c_float * (rows * cols))()
    st = helper.lib.probe03_slab_ldlq_2sided(
        W_perm, H_in_perm, H_out_perm, rows, cols, slab_arr, slab_axis, 2, 0.01, rot_seed_l, rot_seed_r, W_hat_w5_perm,
    )
    if st != 0:
        raise RuntimeError(f"probe03_slab_ldlq_2sided (W5) failed: {st}")

    W_hat_w5 = (
        unpermute_rows_f32(W_hat_w5_perm, rows, cols, perm)
        if proj == "up_proj"
        else unpermute_cols_f32(W_hat_w5_perm, rows, cols, perm)
    )

    # Exact byte accounting
    b_w1 = exact_tensor_bytes(rows, cols, fixed_rates, slab_axis, has_slab_aux=False)
    b_w5 = exact_tensor_bytes(rows, cols, slab_rates, slab_axis, has_slab_aux=True)
    byte_delta_pct = (b_w5["total"] - b_w1["total"]) / float(b_w1["total"]) * 100.0

    # Exact two-sided distortion tr(H_out * E * H_in * E^T) & SQNR
    m1 = (ctypes.c_double * 4)()
    m5 = (ctypes.c_double * 4)()
    helper.lib.probe03_eval_2sided_metrics(W_ref, W_hat_w1, H_in, H_out, rows, cols, m1)
    helper.lib.probe03_eval_2sided_metrics(W_ref, W_hat_w5, H_in, H_out, rows, cols, m5)

    w1_dist, w_sig, w1_unw_err, unw_sig = float(m1[0]), float(m1[1]), float(m1[2]), float(m1[3])
    w5_dist, w5_unw_err = float(m5[0]), float(m5[2])
    w1_wsqnr = 10.0 * math.log10(w_sig / (w1_dist + 1e-30))
    w5_wsqnr = 10.0 * math.log10(w_sig / (w5_dist + 1e-30))
    w1_usqnr = 10.0 * math.log10(unw_sig / (w1_unw_err + 1e-30))
    w5_usqnr = 10.0 * math.log10(unw_sig / (w5_unw_err + 1e-30))
    dist_red_pct = (w1_dist - w5_dist) / (w1_dist + 1e-30) * 100.0

    # Held-out FP64 output logit KL (through real nonlinear FFN + residual stream!)
    def _eval_kl(w_hat_f32: ctypes.Array) -> float:
        w_f64 = (ctypes.c_double * (rows * cols))(*[float(w_hat_f32[k]) for k in range(rows * cols)])
        y_hat = (ctypes.c_double * (B_eval * D))()
        if proj == "up_proj":
            helper.lib.probe03_ffn_forward(
                inst["X_eval"], w_f64, inst["W_gate_f64"], inst["bias_f64"], inst["W_down_f64"],
                B_eval, D, I, mode, None, None, y_hat,
            )
        else:
            helper.lib.probe03_ffn_forward(
                inst["X_eval"], inst["W_up_f64"], inst["W_gate_f64"], inst["bias_f64"], w_f64,
                B_eval, D, I, mode, None, None, y_hat,
            )
        r_hat = (ctypes.c_double * (B_eval * D))(*[inst["X_eval"][k] + y_hat[k] for k in range(B_eval * D)])
        return float(helper.lib.probe03_logit_kl_f64(inst["R_eval_ref"], r_hat, inst["U_f64"], B_eval, D, V, gain))

    kl_w1 = _eval_kl(W_hat_w1)
    kl_w5 = _eval_kl(W_hat_w5)
    kl_red_pct = (kl_w1 - kl_w5) / (kl_w1 + 1e-30) * 100.0

    return {
        "W_hat_w1": W_hat_w1,
        "W_hat_w5": W_hat_w5,
        "slab_rates_q4": slab_rates,
        "slab_rates_bpw": [r / 4.0 for r in slab_rates],
        "bytes_w1": b_w1["total"],
        "bytes_w5": b_w5["total"],
        "byte_delta_pct": byte_delta_pct,
        "w1_dist_2s": w1_dist,
        "w5_dist_2s": w5_dist,
        "dist_2s_reduction_pct": dist_red_pct,
        "w1_wsqnr_db": w1_wsqnr,
        "w5_wsqnr_db": w5_wsqnr,
        "delta_wsqnr_db": w5_wsqnr - w1_wsqnr,
        "w1_usqnr_db": w1_usqnr,
        "w5_usqnr_db": w5_usqnr,
        "kl_w1": kl_w1,
        "kl_w5": kl_w5,
        "kl_reduction_pct": kl_red_pct,
    }


def eval_coupled_ffn_kl(
    helper: Probe03Helper,
    inst: dict[str, Any],
    w_up_f32: ctypes.Array,
    w_dn_f32: ctypes.Array,
) -> float:
    """Evaluate exact held-out FP64 logit KL when BOTH up_proj and down_proj are quantized."""
    I = inst["inter_dim"]
    D = inst["hidden_dim"]
    B_eval = inst["b_eval"]
    V = inst["vocab_dim"]
    wu64 = (ctypes.c_double * (I * D))(*[float(w_up_f32[k]) for k in range(I * D)])
    wd64 = (ctypes.c_double * (D * I))(*[float(w_dn_f32[k]) for k in range(D * I)])
    y_hat = (ctypes.c_double * (B_eval * D))()
    helper.lib.probe03_ffn_forward(
        inst["X_eval"], wu64, inst["W_gate_f64"], inst["bias_f64"], wd64,
        B_eval, D, I, inst["mode"], None, None, y_hat,
    )
    r_hat = (ctypes.c_double * (B_eval * D))(*[inst["X_eval"][k] + y_hat[k] for k in range(B_eval * D)])
    return float(helper.lib.probe03_logit_kl_f64(inst["R_eval_ref"], r_hat, inst["U_f64"], B_eval, D, V, inst["logit_gain"]))


def eval_rare_expert_floor_check(
    helper: Probe03Helper,
    arch: str,
    hidden_dim: int,
    inter_dim: int,
    vocab_dim: int,
    target_rate_q4: int,
    seed: int,
) -> dict[str, Any]:
    """
    Simulate 2 routed experts:
      - Generalist Expert 0 (routing weight 0.90)
      - Rare Specialist Expert 1 (routing weight 0.10)
    Compare:
      (a) W1 Fixed-Rate (both experts at target_rate_q4)
      (b) Naive Unfloored Cross-Expert MCKP (generalist starves rare specialist!)
      (c) W5 Per-Expert Budget-Floored MCKP (each expert preserves target_rate_q4 mean floor)
    """
    exp_gen = build_moe_expert_instance(helper, arch, hidden_dim, inter_dim, vocab_dim, max(1536, inter_dim + 512), 256, seed + 11)
    exp_rare = build_moe_expert_instance(helper, arch, hidden_dim, inter_dim, vocab_dim, max(1536, inter_dim + 512), 256, seed + 29)
    n_slabs = inter_dim // 128
    cand_q4 = CANDIDATE_RATES_Q4[target_rate_q4]
    cand_arr = (ctypes.c_int32 * len(cand_q4))(*cand_q4)

    # Sort each expert's down_proj neurons by importance
    _, dn_imp_g, _ = compute_neuron_importance_joint(exp_gen)
    _, dn_imp_r, _ = compute_neuron_importance_joint(exp_rare)
    perm_g = sorted(range(inter_dim), key=lambda i: dn_imp_g[i], reverse=True)
    perm_r = sorted(range(inter_dim), key=lambda i: dn_imp_r[i], reverse=True)

    # Measure distortion tables for both experts' down_proj
    def _dist_tbl(inst: dict[str, Any], perm: list[int], sl: int, sr: int) -> tuple[list[list[float]], ctypes.Array, ctypes.Array]:
        wp = permute_cols_f32(inst["W_down_f32"], hidden_dim, inter_dim, perm)
        hinp = permute_sym_f64(helper, inst["H_in_dn"], inter_dim, perm)
        df = (ctypes.c_double * (n_slabs * len(cand_q4)))()
        helper.lib.probe03_slab_distortion_table(
            wp, hinp, inst["H_out_dn"], hidden_dim, inter_dim, 1, cand_arr, len(cand_q4), sl, sr, df,
        )
        tbl = [[float(df[s * len(cand_q4) + ri]) for ri in range(len(cand_q4))] for s in range(n_slabs)]
        return tbl, wp, hinp

    sl0, sr0 = 0x510C001100000001 + seed, 0x510C002200000001 + seed
    sl1, sr1 = 0x510C003300000001 + seed, 0x510C004400000001 + seed
    tbl_g, wp_g, hinp_g = _dist_tbl(exp_gen, perm_g, sl0, sr0)
    tbl_r, wp_r, hinp_r = _dist_tbl(exp_rare, perm_r, sl1, sr1)

    # Unfloored cross-expert MCKP weighted by routing frequency (0.90 vs 0.10)
    combined_tbl = [
        [0.90 * v for v in row] for row in tbl_g
    ] + [
        [0.10 * v for v in row] for row in tbl_r
    ]
    unfloored_all = solve_mckp_exact(combined_tbl, cand_q4, 2 * n_slabs * target_rate_q4)
    unfloored_g, unfloored_r = unfloored_all[:n_slabs], unfloored_all[n_slabs:]

    # W5 Floored MCKP (each expert strictly keeps its own budget floor)
    floored_g = solve_mckp_exact(tbl_g, cand_q4, n_slabs * target_rate_q4)
    floored_r = solve_mckp_exact(tbl_r, cand_q4, n_slabs * target_rate_q4)

    def _run_dn_kl(inst: dict[str, Any], perm: list[int] | None, wp: ctypes.Array, hinp: ctypes.Array, rates: list[int], sl: int, sr: int) -> float:
        out_p = (ctypes.c_float * (hidden_dim * inter_dim))()
        rarr = (ctypes.c_int32 * n_slabs)(*rates)
        helper.lib.probe03_slab_ldlq_2sided(
            wp, hinp, inst["H_out_dn"], hidden_dim, inter_dim, rarr, 1, 2, 0.01, sl, sr, out_p,
        )
        w_hat = unpermute_cols_f32(out_p, hidden_dim, inter_dim, perm) if perm is not None else out_p
        w64 = (ctypes.c_double * (hidden_dim * inter_dim))(*[float(w_hat[k]) for k in range(hidden_dim * inter_dim)])
        yh = (ctypes.c_double * (inst["b_eval"] * hidden_dim))()
        helper.lib.probe03_ffn_forward(
            inst["X_eval"], inst["W_up_f64"], inst["W_gate_f64"], inst["bias_f64"], w64,
            inst["b_eval"], hidden_dim, inter_dim, inst["mode"], None, None, yh,
        )
        rh = (ctypes.c_double * (inst["b_eval"] * hidden_dim))(
            *[inst["X_eval"][k] + yh[k] for k in range(inst["b_eval"] * hidden_dim)]
        )
        return float(helper.lib.probe03_logit_kl_f64(inst["R_eval_ref"], rh, inst["U_f64"], inst["b_eval"], hidden_dim, vocab_dim, inst["logit_gain"]))

    fixed = [target_rate_q4] * n_slabs
    kl_g_w1 = _run_dn_kl(exp_gen, None, exp_gen["W_down_f32"], exp_gen["H_in_dn"], fixed, sl0, sr0)
    kl_r_w1 = _run_dn_kl(exp_rare, None, exp_rare["W_down_f32"], exp_rare["H_in_dn"], fixed, sl1, sr1)

    kl_g_unf = _run_dn_kl(exp_gen, perm_g, wp_g, hinp_g, unfloored_g, sl0, sr0)
    kl_r_unf = _run_dn_kl(exp_rare, perm_r, wp_r, hinp_r, unfloored_r, sl1, sr1)

    kl_g_fl = _run_dn_kl(exp_gen, perm_g, wp_g, hinp_g, floored_g, sl0, sr0)
    kl_r_fl = _run_dn_kl(exp_rare, perm_r, wp_r, hinp_r, floored_r, sl1, sr1)

    return {
        "arch": arch,
        "target_bpw": target_rate_q4 / 4.0,
        "generalist_mean_bpw_unfloored": sum(unfloored_g) / (4.0 * n_slabs),
        "rare_mean_bpw_unfloored": sum(unfloored_r) / (4.0 * n_slabs),
        "generalist_mean_bpw_floored": sum(floored_g) / (4.0 * n_slabs),
        "rare_mean_bpw_floored": sum(floored_r) / (4.0 * n_slabs),
        "generalist_kl_w1": kl_g_w1,
        "generalist_kl_unfloored": kl_g_unf,
        "generalist_kl_floored": kl_g_fl,
        "rare_kl_w1": kl_r_w1,
        "rare_kl_unfloored": kl_r_unf,
        "rare_kl_floored": kl_r_fl,
        "rare_kl_delta_unfloored_pct": (kl_r_unf - kl_r_w1) / (kl_r_w1 + 1e-30) * 100.0,
        "rare_kl_delta_floored_pct": (kl_r_fl - kl_r_w1) / (kl_r_w1 + 1e-30) * 100.0,
    }


# =============================================================================
# 6. Self-Test: Bit-Parity Verification Against libsioq.dylib
# =============================================================================

def run_self_test(helper: Probe03Helper) -> dict[str, Any]:
    """
    1. Verify our per-slab 2-pass LDLQ helper matches libsioq.dylib:sioq_hessian_quantize_matrix_ex
       when all slabs have identical rate_q4 (0.000000 max abs diff!).
    2. Verify MCKP exact budget conservation & byte delta <= 0.1%.
    """
    c_lib = conv.load_libsioq()
    c_lib.sioq_hessian_quantize_matrix_ex.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_uint32, ctypes.c_uint32,
        ctypes.POINTER(conv.SioqTrellisCfg),
        ctypes.POINTER(conv.SioqHessianCfg),
        ctypes.c_uint64, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(conv.SioqHessianStats),
    ]
    c_lib.sioq_hessian_quantize_matrix_ex.restype = ctypes.c_int

    c_lib.sioq_trellis_decode_matrix_g128.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_uint32, ctypes.c_uint32,
        ctypes.POINTER(conv.SioqTrellisCfg),
        ctypes.c_int, ctypes.c_int,
        ctypes.c_uint64, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_float),
    ]
    c_lib.sioq_trellis_decode_matrix_g128.restype = ctypes.c_int

    c_lib.sioq_trellis_g128_scale_bytes.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int]
    c_lib.sioq_trellis_g128_scale_bytes.restype = ctypes.c_size_t

    rows, cols = 256, 256
    rng = random.Random(42)
    W = (ctypes.c_float * (rows * cols))(*[rng.gauss(0.0, 0.04) for _ in range(rows * cols)])
    Hin = (ctypes.c_double * (cols * cols))()
    Hout = (ctypes.c_double * (rows * rows))()
    for i in range(cols):
        Hin[i * cols + i] = 1.0 + 0.3 * (i % 7)
        if i + 1 < cols:
            Hin[i * cols + (i + 1)] = 0.15
            Hin[(i + 1) * cols + i] = 0.15
    for i in range(rows):
        Hout[i * rows + i] = 1.0 + 0.4 * (i % 11)
        if i + 1 < rows:
            Hout[i * rows + (i + 1)] = 0.20
            Hout[(i + 1) * rows + i] = 0.20

    tcfg = conv.SioqTrellisCfg(
        rate_q4=12, state_bits=12, codebook=conv.SIOQ_CB_CPT_I8,
        open_chain=False, max_closures=3, scale_override=0.0,
    )
    hcfg = conv.SioqHessianCfg(
        damp_ratio=0.01, use_block_ldl=True, num_passes=2,
        scale_mode=conv.SIOQ_SCALE_TRELLIS_ROW_U4_G128, no_rotation=False, diag_h_out=None,
    )
    sg_bytes = c_lib.sioq_ring128_group_bytes(12)
    out_str = (ctypes.c_uint8 * ((rows // 32) * (cols // 128) * sg_bytes))()
    sc_bytes = c_lib.sioq_trellis_g128_scale_bytes(rows, cols, conv.SIOQ_SCALE_TRELLIS_ROW_U4_G128)
    out_sc = (ctypes.c_uint8 * sc_bytes)()
    stats = conv.SioqHessianStats()

    st = c_lib.sioq_hessian_quantize_matrix_ex(
        W, Hin, Hout, rows, cols, ctypes.byref(tcfg), ctypes.byref(hcfg),
        0x12345678, 0x87654321, out_str, out_sc, None, ctypes.byref(stats),
    )
    assert st == 0, f"libsioq ex failed: {st}"
    W_ref_lib = (ctypes.c_float * (rows * cols))()
    st = c_lib.sioq_trellis_decode_matrix_g128(
        out_str, out_sc, rows, cols, ctypes.byref(tcfg),
        conv.SIOQ_SCALE_TRELLIS_ROW_U4_G128, conv.SIOQ_ROT_H128,
        0x12345678, 0x87654321, W_ref_lib,
    )
    assert st == 0, f"libsioq decode failed: {st}"

    W_helper = (ctypes.c_float * (rows * cols))()
    rates = (ctypes.c_int32 * 2)(12, 12)
    st = helper.lib.probe03_slab_ldlq_2sided(
        W, Hin, Hout, rows, cols, rates, 0, 2, 0.01, 0x12345678, 0x87654321, W_helper,
    )
    assert st == 0, f"helper failed: {st}"
    max_diff = max(abs(float(W_ref_lib[k]) - float(W_helper[k])) for k in range(rows * cols))
    assert max_diff < 1e-6, f"Parity mismatch vs libsioq.dylib: max_diff={max_diff}"

    # Verify byte accounting <= 0.1% at 1024x512 across 2.0, 2.5, 3.0 bpw
    max_byte_delta_pct = 0.0
    for rq in (8, 10, 12):
        b1 = exact_tensor_bytes(1024, 512, [rq] * 8, 0, False)["total"]
        b5 = exact_tensor_bytes(1024, 512, [rq] * 8, 0, True)["total"]
        pct = (b5 - b1) / float(b1) * 100.0
        assert pct <= 0.1, f"Byte delta {pct:.4f}% exceeds 0.1% at rate_q4={rq}"
        max_byte_delta_pct = max(max_byte_delta_pct, pct)

    return {
        "libsioq_2pass_parity_max_abs_diff": max_diff,
        "parity_passed": max_diff < 1e-6,
        "max_aux_byte_delta_pct_at_1024x512": max_byte_delta_pct,
        "byte_match_passed": max_byte_delta_pct <= 0.1,
    }


# =============================================================================
# 7. Markdown Receipt Formatter & Main Driver
# =============================================================================

def render_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = []
    meta = report["meta"]
    verdict = report["verdict"]
    lines.append("# SiOQ Probe 0.3 Receipt — 128-Neuron Sorted Variable-Rate Slabs (CVQ W5) vs W1 2-Pass LDLQ")
    lines.append("")
    lines.append(f"- **Verdict:** **{verdict['decision']}** (`{verdict['reason']}`)")
    lines.append(f"- **Gate Threshold:** `>= {meta['kl_gate_pct']:.1f}%` proxy output logit KL reduction on top of W1 at matched bytes (`<= 0.1%` delta)")
    lines.append(f"- **Geometry:** `hidden={meta['hidden_dim']}`, `inter={meta['inter_dim']}` (`{meta['inter_dim'] // 128}` slabs × 128 neurons), `vocab={meta['vocab_dim']}`, `seeds={meta['seeds']}`")
    lines.append(f"- **Codec & Scales:** `CPT-I8` (64-LUT, `12b` state, `ROT_H128`) + `ROW_U4_G128` + 2-pass monotone Gauss-Seidel two-sided `H_in`/`H_out` LDLQ")
    lines.append(f"- **Self-Test Parity vs `libsioq.dylib`:** `max_abs_diff = {report['self_test']['libsioq_2pass_parity_max_abs_diff']:.3e}` (`PASS`), max byte delta = `{report['self_test']['max_aux_byte_delta_pct_at_1024x512']:.4f}%` (`<= 0.1%`)")
    lines.append("")

    lines.append("## 1. Coupled Co-Permuted MoE FFN Block (`up_proj + down_proj`, Zero Runtime Permutation)")
    lines.append("")
    lines.append("| Architecture | Target bpw | Byte Delta | W1 KL (mean ± sd) | W5 KL (mean ± sd) | KL Reduction (%) | Gate (`>= 10%`) |")
    lines.append("|---|---:|---:|---:|---:|---:|---|")
    for row in report["summary_coupled"]:
        g = "PASS" if row["kl_reduction_pct_mean"] >= meta["kl_gate_pct"] else "FAIL"
        lines.append(
            f"| `{row['arch']}` | {row['target_bpw']:.2f} | +{row['byte_delta_pct']:.4f}% | "
            f"{row['kl_w1_mean']:.6f} ± {row['kl_w1_sd']:.6f} | "
            f"{row['kl_w5_mean']:.6f} ± {row['kl_w5_sd']:.6f} | "
            f"**{row['kl_reduction_pct_mean']:+.2f}%** | {g} |"
        )
    lines.append("")

    lines.append("## 2. Per-Projection Breakdown (`up_proj` and `down_proj` Individually)")
    lines.append("")
    lines.append("| Arch | Proj | bpw | Byte Δ | 2S-Dist Red (%) | W1 wSQNR (dB) | W5 wSQNR (dB) | ΔwSQNR (dB) | W1 KL | W5 KL | KL Red (%) | Example Slab Rates (bpw) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for row in report["summary_per_proj"]:
        sr_str = ",".join(f"{x:.2f}" for x in row["example_slab_rates_bpw"])
        lines.append(
            f"| `{row['arch']}` | `{row['proj']}` | {row['target_bpw']:.2f} | +{row['byte_delta_pct']:.4f}% | "
            f"{row['dist_2s_reduction_pct_mean']:+.2f}% | "
            f"{row['w1_wsqnr_mean']:.2f} | {row['w5_wsqnr_mean']:.2f} | {row['delta_wsqnr_mean']:+.2f} | "
            f"{row['kl_w1_mean']:.6f} | {row['kl_w5_mean']:.6f} | **{row['kl_reduction_pct_mean']:+.2f}%** | `[{sr_str}]` |"
        )
    lines.append("")

    lines.append("## 3. Multi-Expert Rare-Expert Protection Floor Verification (`90%` Generalist / `10%` Rare Specialist)")
    lines.append("")
    lines.append("| Arch | Target bpw | Rare bpw (Unfloored) | Rare bpw (W5 Floored) | Rare KL Δ Unfloored | Rare KL Δ W5 Floored | Rare Expert Protected? |")
    lines.append("|---|---:|---:|---:|---:|---:|---|")
    for row in report["rare_expert_checks"]:
        prot = "YES" if row["rare_kl_delta_floored_pct"] < 0.0 and abs(row["rare_mean_bpw_floored"] - row["target_bpw"]) < 1e-6 else "NO"
        lines.append(
            f"| `{row['arch']}` | {row['target_bpw']:.2f} | {row['rare_mean_bpw_unfloored']:.3f} | "
            f"{row['rare_mean_bpw_floored']:.3f} | {row['rare_kl_delta_unfloored_pct']:+.2f}% | "
            f"**{row['rare_kl_delta_floored_pct']:+.2f}%** | {prot} |"
        )
    lines.append("")

    lines.append("## 4. Decision Summary")
    lines.append("")
    lines.append(f"- **Overall Coupled FFN Mean KL Reduction (SwiGLU + ReLU² across 2.0/2.5/3.0 bpw):** `{verdict['overall_coupled_kl_reduction_pct']:+.2f}%`")
    lines.append(f"- **SwiGLU Coupled Mean KL Reduction:** `{verdict['swiglu_coupled_kl_reduction_pct']:+.2f}%`")
    lines.append(f"- **ReLU² Coupled Mean KL Reduction:** `{verdict['relu2_coupled_kl_reduction_pct']:+.2f}%` (measured avg sparsity `{verdict['relu2_avg_sparsity_pct']:.1f}%`)")
    lines.append(f"- **Verdict:** **{verdict['decision']}** — {verdict['reason']}")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Run parity self-test and fast 1-seed check")
    parser.add_argument("--seeds", type=int, default=3, help="Number of random seeds per architecture (default 3)")
    parser.add_argument("--hidden", type=int, default=512, help="Hidden dimension D, multiple of 128 (default 512)")
    parser.add_argument("--inter", type=int, default=1024, help="Intermediate neuron count I, multiple of 128 (default 1024)")
    parser.add_argument("--vocab", type=int, default=256, help="Readout vocab size for FP64 logit KL (default 256)")
    parser.add_argument("--b-cal", type=int, default=2048, help="Calibration tokens (default 2048, >= 2*inter for full-rank H_in)")
    parser.add_argument("--b-eval", type=int, default=256, help="Held-out eval tokens (default 256)")
    parser.add_argument("--rates", type=str, default="2.0,2.5,3.0", help="Comma-separated target bpw list")
    parser.add_argument("--json-out", type=Path, default=None, help="Output JSON receipt path")
    parser.add_argument("--md-out", type=Path, default=None, help="Output Markdown receipt path")
    args = parser.parse_args(argv)

    t_start = time.perf_counter()
    helper = Probe03Helper()
    try:
        st_res = run_self_test(helper)
        print(
            f"[self-test] libsioq 2-pass parity max_abs_diff={st_res['libsioq_2pass_parity_max_abs_diff']:.3e} "
            f"(PASS), max_byte_delta={st_res['max_aux_byte_delta_pct_at_1024x512']:.4f}% (<= 0.1%)"
        )
        if args.self_test and args.json_out is None and args.md_out is None:
            args.seeds = 1
            args.b_cal = 256
            args.b_eval = 128

        rate_q4_list = [int(round(float(x.strip()) * 4.0)) for x in args.rates.split(",") if x.strip()]
        archs = ["swiglu", "relu2"]
        per_proj_records: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
        coupled_records: dict[tuple[str, int], list[dict[str, Any]]] = {}
        relu2_sparsities: list[float] = []

        for arch in archs:
            for s_idx in range(args.seeds):
                seed = (1000 if arch == "swiglu" else 5000) + s_idx * 131
                inst = build_moe_expert_instance(
                    helper, arch, args.hidden, args.inter, args.vocab, args.b_cal, args.b_eval, seed,
                )
                if arch == "relu2":
                    relu2_sparsities.append(inst["sparsity"])
                up_imp, dn_imp, joint_imp = compute_neuron_importance_joint(inst)
                # Single co-permutation for both up_proj rows and down_proj cols (zero runtime permutation!)
                perm_joint = sorted(range(args.inter), key=lambda i: joint_imp[i], reverse=True)

                for rq in rate_q4_list:
                    sl = 0x510C030000000001 + seed * 17 + rq
                    sr = 0x510C030000000002 + seed * 31 + rq

                    res_up = eval_single_projection(helper, inst, "up_proj", rq, perm_joint, sl, sr)
                    res_dn = eval_single_projection(helper, inst, "down_proj", rq, perm_joint, sl ^ 0xFF, sr ^ 0xFF)

                    kl_c_w1 = eval_coupled_ffn_kl(helper, inst, res_up["W_hat_w1"], res_dn["W_hat_w1"])
                    kl_c_w5 = eval_coupled_ffn_kl(helper, inst, res_up["W_hat_w5"], res_dn["W_hat_w5"])
                    kl_c_red = (kl_c_w1 - kl_c_w5) / (kl_c_w1 + 1e-30) * 100.0
                    tot_b1 = res_up["bytes_w1"] + res_dn["bytes_w1"]
                    tot_b5 = res_up["bytes_w5"] + res_dn["bytes_w5"]
                    c_bdelta = (tot_b5 - tot_b1) / float(tot_b1) * 100.0
                    assert c_bdelta <= 0.1, f"Coupled byte delta {c_bdelta:.4f}% > 0.1%"

                    for proj_name, res in (("up_proj", res_up), ("down_proj", res_dn)):
                        clean = {k: v for k, v in res.items() if not k.startswith("W_hat_")}
                        per_proj_records.setdefault((arch, proj_name, rq), []).append(clean)

                    coupled_records.setdefault((arch, rq), []).append({
                        "seed": seed,
                        "bytes_w1": tot_b1,
                        "bytes_w5": tot_b5,
                        "byte_delta_pct": c_bdelta,
                        "kl_w1": kl_c_w1,
                        "kl_w5": kl_c_w5,
                        "kl_reduction_pct": kl_c_red,
                    })
                    print(
                        f"  [{arch:<6} seed={seed} {rq/4.0:.2f}bpw] "
                        f"up KL red={res_up['kl_reduction_pct']:+6.2f}% (2S-dist {res_up['dist_2s_reduction_pct']:+6.2f}%) | "
                        f"dn KL red={res_dn['kl_reduction_pct']:+6.2f}% (2S-dist {res_dn['dist_2s_reduction_pct']:+6.2f}%) | "
                        f"coupled KL red={kl_c_red:+6.2f}% (byte Δ={c_bdelta:+.4f}%)"
                    )

        # Rare-expert protection floor checks (at 2.5 and 3.0 bpw for both archs)
        rare_checks: list[dict[str, Any]] = []
        for arch in archs:
            for rq in (10, 12):
                if rq in rate_q4_list:
                    rc = eval_rare_expert_floor_check(helper, arch, args.hidden, args.inter, args.vocab, rq, 9001)
                    rare_checks.append(rc)

        # Aggregate summaries
        summary_per_proj: list[dict[str, Any]] = []
        for arch in archs:
            for proj in ("up_proj", "down_proj"):
                for rq in rate_q4_list:
                    recs = per_proj_records[(arch, proj, rq)]
                    summary_per_proj.append({
                        "arch": arch,
                        "proj": proj,
                        "target_bpw": rq / 4.0,
                        "byte_delta_pct": recs[0]["byte_delta_pct"],
                        "dist_2s_reduction_pct_mean": statistics.mean(r["dist_2s_reduction_pct"] for r in recs),
                        "dist_2s_reduction_pct_sd": statistics.stdev(r["dist_2s_reduction_pct"] for r in recs) if len(recs) > 1 else 0.0,
                        "w1_wsqnr_mean": statistics.mean(r["w1_wsqnr_db"] for r in recs),
                        "w5_wsqnr_mean": statistics.mean(r["w5_wsqnr_db"] for r in recs),
                        "delta_wsqnr_mean": statistics.mean(r["delta_wsqnr_db"] for r in recs),
                        "w1_usqnr_mean": statistics.mean(r["w1_usqnr_db"] for r in recs),
                        "w5_usqnr_mean": statistics.mean(r["w5_usqnr_db"] for r in recs),
                        "kl_w1_mean": statistics.mean(r["kl_w1"] for r in recs),
                        "kl_w5_mean": statistics.mean(r["kl_w5"] for r in recs),
                        "kl_reduction_pct_mean": statistics.mean(r["kl_reduction_pct"] for r in recs),
                        "kl_reduction_pct_sd": statistics.stdev(r["kl_reduction_pct"] for r in recs) if len(recs) > 1 else 0.0,
                        "example_slab_rates_bpw": recs[0]["slab_rates_bpw"],
                    })

        summary_coupled: list[dict[str, Any]] = []
        for arch in archs:
            for rq in rate_q4_list:
                recs = coupled_records[(arch, rq)]
                summary_coupled.append({
                    "arch": arch,
                    "target_bpw": rq / 4.0,
                    "byte_delta_pct": recs[0]["byte_delta_pct"],
                    "kl_w1_mean": statistics.mean(r["kl_w1"] for r in recs),
                    "kl_w1_sd": statistics.stdev(r["kl_w1"] for r in recs) if len(recs) > 1 else 0.0,
                    "kl_w5_mean": statistics.mean(r["kl_w5"] for r in recs),
                    "kl_w5_sd": statistics.stdev(r["kl_w5"] for r in recs) if len(recs) > 1 else 0.0,
                    "kl_reduction_pct_mean": statistics.mean(r["kl_reduction_pct"] for r in recs),
                    "kl_reduction_pct_sd": statistics.stdev(r["kl_reduction_pct"] for r in recs) if len(recs) > 1 else 0.0,
                })

        kl_gate_pct = 10.0
        swiglu_mean = statistics.mean(r["kl_reduction_pct_mean"] for r in summary_coupled if r["arch"] == "swiglu")
        relu2_mean = statistics.mean(r["kl_reduction_pct_mean"] for r in summary_coupled if r["arch"] == "relu2")
        overall_mean = statistics.mean(r["kl_reduction_pct_mean"] for r in summary_coupled)
        pass_all = all(r["kl_reduction_pct_mean"] >= kl_gate_pct for r in summary_coupled)
        pass_overall = overall_mean >= kl_gate_pct

        if pass_all:
            decision = "GO"
            reason = (
                f"W5 128-neuron sorted slabs clear the >=10% KL reduction gate across EVERY architecture and rate "
                f"(overall {overall_mean:+.2f}%, SwiGLU {swiglu_mean:+.2f}%, ReLU^2 {relu2_mean:+.2f}%) at <=0.1% byte delta."
            )
        elif pass_overall:
            decision = "CONDITIONAL-GO"
            reason = (
                f"Overall coupled KL reduction ({overall_mean:+.2f}%) clears >=10%, "
                f"(SwiGLU {swiglu_mean:+.2f}%, ReLU^2 {relu2_mean:+.2f}%), though not every rate/arch cell clears 10%."
            )
        else:
            decision = "NO-GO"
            reason = (
                f"Coupled KL reduction ({overall_mean:+.2f}%; SwiGLU {swiglu_mean:+.2f}%, ReLU^2 {relu2_mean:+.2f}%) "
                f"falls short of the >=10% KL reduction gate on top of W1 2-pass LDLQ + ROW_U4_G128."
            )

        report = {
            "meta": {
                "probe": "Probe 0.3 — W5 128-Neuron Sorted Variable-Rate Slabs vs W1 2-Pass LDLQ",
                "hidden_dim": args.hidden,
                "inter_dim": args.inter,
                "vocab_dim": args.vocab,
                "b_cal": args.b_cal,
                "b_eval": args.b_eval,
                "seeds": args.seeds,
                "rates_bpw": [rq / 4.0 for rq in rate_q4_list],
                "kl_gate_pct": kl_gate_pct,
                "elapsed_sec": round(time.perf_counter() - t_start, 2),
            },
            "self_test": st_res,
            "summary_coupled": summary_coupled,
            "summary_per_proj": summary_per_proj,
            "rare_expert_checks": rare_checks,
            "verdict": {
                "decision": decision,
                "reason": reason,
                "overall_coupled_kl_reduction_pct": overall_mean,
                "swiglu_coupled_kl_reduction_pct": swiglu_mean,
                "relu2_coupled_kl_reduction_pct": relu2_mean,
                "relu2_avg_sparsity_pct": (statistics.mean(relu2_sparsities) * 100.0) if relu2_sparsities else 0.0,
            },
        }

        md_text = render_markdown(report)
        print("\n" + md_text)

        if args.json_out:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(f"Wrote JSON receipt: {args.json_out}")
        if args.md_out:
            args.md_out.parent.mkdir(parents=True, exist_ok=True)
            args.md_out.write_text(md_text, encoding="utf-8")
            print(f"Wrote Markdown receipt: {args.md_out}")
        return 0
    finally:
        helper.close()


if __name__ == "__main__":
    sys.exit(main())
