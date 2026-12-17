#ifndef SIOQ_TRELLIS_H
#define SIOQ_TRELLIS_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include "sioq_format.h"

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * SIOQ Trellis Quantizer & Router-Weighted Hessian LDL/GPTQ Error Feedback
 * -------------------------------------------------------------------------
 * Supports all 8 quarter-step rates (2.00..4.00 bpw) with intra-chain
 * alternating bit widths (+0.56..+0.87 dB over group mixing):
 *   2.00 {2,2,2,2}  2.25 {2,2,2,3}  2.50 {2,3,2,3}  2.75 {2,3,3,3}
 *   3.00 {3,3,3,3}  3.25 {3,3,3,4}  3.50 {3,4,3,4}  4.00 {4,4,4,4}
 *
 * Wire format uses closed 128-weight circular rings (SIOQ_TIER_TRELLIS_I8):
 *   0-byte seed overhead via tail-biting Viterbi (1 rotated open pass + pinned
 *   closure passes). `open_chain = true` is retained strictly for internal
 *   scale-search probing and diagnostic encoder benchmarks (not a wire tier).
 *
 * Both 12-bit (fast, 4096 states) and 16-bit (full SNR, 65536 states) supported.
 * ========================================================================= */

typedef struct {
    sioq_rate_q4_t  rate_q4;       /* SIOQ_RATE_075 .. SIOQ_RATE_500 */
    uint16_t        state_bits;    /* 12 or 16 */
    sioq_codebook_t codebook;      /* SIOQ_CB_POP25, SIOQ_CB_CPT_I8, or SIOQ_CB_CPT_FP8 */
    bool            open_chain;    /* false = closed ring128; true = 1-pass open chain */
    uint32_t        max_closures;  /* max pinned closure iterations for ring128 (default 3) */
    float           scale_override;/* 0.0f = auto-tune optimal scale via RMS/grid search */
} sioq_trellis_cfg_t;

typedef struct {
    double snr_db;
    double mse;
    float  scale;
    uint32_t closed_rings;
    uint32_t total_rings;
} sioq_trellis_stats_t;

/* Retrieve the 4-step repeating bit-width pattern {k0, k1, k2, k3} for rate_q4 */
void sioq_rate_pattern(sioq_rate_q4_t rate_q4, uint8_t pat[4]);

/* Encode a single 128-weight vector into packed bitstream words (nw = rate_q4 uint32s).
 * For open_chain=true, *out_init_state receives the optimal 16-bit initial seed.
 * For open_chain=false (closed ring128), *out_init_state receives the wrap state (implicit in bitstream). */
sioq_status_t sioq_trellis_encode_128(const float w128[128],
                                      const sioq_trellis_cfg_t *cfg,
                                      const float *lut,
                                      float scale,
                                      uint32_t *out_words,
                                      uint16_t *out_init_state,
                                      bool *out_closed);

/* Decode a single 128-weight vector from packed bitstream words back to float[128]. */
sioq_status_t sioq_trellis_decode_128(const uint32_t *words,
                                      uint16_t init_state,
                                      const sioq_trellis_cfg_t *cfg,
                                      const float *lut,
                                      float scale,
                                      float out_w128[128]);

/* Encode an entire 2D matrix W [rows x cols] (rows % 128 == 0, cols % 128 == 0):
 *   1. Applies 2D FWHT-128 with deterministic seeds (rot_seed_left, rot_seed_right) per 128x128 tile
 *   2. Computes 1 fp16 scale per 128x128 tile (0.001 bpw)
 *   3. Encodes each 32x128 lane super-group and packs into coalesced 128B stripes.
 * out_striped_bytes must be >= (rows/32) * (cols/128) * sioq_ring128_group_bytes(rate_q4).
 * out_tile_scales_f16 must have (rows/128) * (cols/128) elements.
 * out_open_seeds (only required if cfg->open_chain) has (rows) * (cols/128) uint16_t entries. */
sioq_status_t sioq_trellis_encode_matrix(const float *W,
                                         uint32_t rows, uint32_t cols,
                                         const sioq_trellis_cfg_t *cfg,
                                         uint64_t rot_seed_left,
                                         uint64_t rot_seed_right,
                                         uint8_t *out_striped,
                                         uint16_t *out_tile_scales_f16,
                                         uint16_t *out_open_seeds,
                                         sioq_trellis_stats_t *out_stats);

/* Decode an entire encoded matrix back to unrotated W_hat [rows x cols] for verification. */
sioq_status_t sioq_trellis_decode_matrix(const uint8_t *striped,
                                         const uint16_t *tile_scales_f16,
                                         const uint16_t *open_seeds,
                                         uint32_t rows, uint32_t cols,
                                         const sioq_trellis_cfg_t *cfg,
                                         uint64_t rot_seed_left,
                                         uint64_t rot_seed_right,
                                         float *out_W);

/* v0.9.3: Diagonal-Hessian weighted tail-biting Viterbi over a 128-weight vector (CurveTQ).
 * h128 may be NULL (falls back to uniform weights). */
sioq_status_t sioq_trellis_encode_128_weighted(const float w128[128],
                                               const float h128[128],
                                               const sioq_trellis_cfg_t *cfg,
                                               const float *lut,
                                               float scale,
                                               uint32_t *out_words,
                                               uint16_t *out_init_state,
                                               bool *out_closed);

/* v0.9.3: Rotation-free CurveTQ + CoS-VQ matrix trellis encoder/decoder (zero runtime FWHT).
 * Uses optional diagonal Hessian h_diag[cols] and CoS-VQ multi-probe scale envelope + LS refit
 * into standard SIOQ_TIER_TRELLIS_I8 striped ring128 layout (with rotation = SIOQ_ROT_NONE). */
sioq_status_t sioq_trellis_encode_matrix_curvetq(const float *W,
                                                 const float *h_diag,
                                                 uint32_t rows, uint32_t cols,
                                                 const sioq_trellis_cfg_t *cfg,
                                                 uint8_t *out_striped,
                                                 uint16_t *out_tile_scales_f16,
                                                 sioq_trellis_stats_t *out_stats);

sioq_status_t sioq_trellis_decode_matrix_norot(const uint8_t *striped,
                                               const uint16_t *tile_scales_f16,
                                               uint32_t rows, uint32_t cols,
                                               const sioq_trellis_cfg_t *cfg,
                                               float *out_W);

/* =========================================================================
 * Router-Weighted Hessian LDL^T / Block-GPTQ Error-Feedback Quantization
 * -------------------------------------------------------------------------
 * Given calibration activation Gram matrix H = sum_t r_t * x_t x_t^T [cols x cols]
 * (with optional router weights r_t for MoE experts), computes damped Cholesky/LDL^T
 * in the rotated (H_128 D_R) domain and performs block-wise error compensation
 * across 128-column blocks directly into SIOQ ring128 / open-chain trellis coding!
 * ========================================================================= */

typedef struct {
    float             damp_ratio;      /* diagonal damping fraction of mean(diag(H)), default 0.01f */
    bool              use_block_ldl;   /* true = LDL^T block feedback (QTIP/GPTQ style) */
    uint32_t          num_passes;      /* 0 or 1 = legacy 1-pass; >=2 = monotone Gauss-Seidel N-pass LDLQ */
    sioq_scale_mode_t scale_mode;      /* 0 or TILE128_FP16 = legacy; TRELLIS_ROW_U4_G128 (17) or G128_F16 (16) */
    bool              no_rotation;     /* false = ROT_H128 (default); true = ROT_NONE (CurveTQ) */
    const double     *diag_h_out;      /* optional [rows] diagonal output-channel weights when H_out == NULL */
    bool              use_rot_blocks;  /* v0.9.7 W4: honor explicit rot_in_log2/rot_out_log2 (supports 1-sided FWHT) */
    uint8_t           rot_in_log2;     /* v0.9.7 W4: 0 (identity) or 7 (FWHT-128) on cols axis */
    uint8_t           rot_out_log2;    /* v0.9.7 W4: 0 (identity) or 7 (FWHT-128) on rows axis */
    bool              row_contig_ring; /* v0.9.7 W4: emit SIOQ_TFLAG_ROW_CONTIG_RING layout instead of stripe32 */
} sioq_hessian_cfg_t;

typedef struct {
    double unweighted_snr_db;
    double hessian_weighted_snr_db;   /* 10*log10( tr(W H W^T) / tr((W-Wh) H (W-Wh)^T) ) */
    double proxy_mse_ratio;           /* weighted_mse(hessian) / weighted_mse(rtn_baseline) */
} sioq_hessian_stats_t;

/* Accumulate router-weighted Hessian H [cols x cols] += sum_{b=0..batch-1} router_w[b] * X[b]^T X[b]
 * X is [batch x cols] row-major; router_w may be NULL (uniform weight 1.0). */
sioq_status_t sioq_hessian_accumulate(const float *X,
                                      const float *router_w,
                                      uint32_t batch, uint32_t cols,
                                      double *H_inout);

/* Quantize matrix W [rows x cols] using Hessian H [cols x cols] error compensation
 * into the exact same SIOQ striped ring128 / open-chain format! */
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
                                           sioq_hessian_stats_t *out_stats);

/* v0.9.5: Two-sided H_in [cols x cols] + optional shared residual-stream H_out [rows x rows]
 * LDLQ trellis quantization with live-diagonal damping & dead-column zeroing (+0 B wire overhead).
 * H_out_rows_x_rows may be NULL (falls back to single-sided H_in LDLQ). */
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
                                                  sioq_hessian_stats_t *out_stats);

/* v0.9.6+ W1: Unified N-pass monotone Gauss-Seidel two-sided H_in/H_out LDLQ trellis encoder
 * supporting TILE128_FP16, TRELLIS_ROW_U4_G128 (17), and TRELLIS_G128_F16 (18), optional
 * ROT_NONE (CurveTQ), and optional diag_h_out fallback when full H_out is NULL.
 * out_scales byte capacity must match scale_mode:
 *   TILE128_FP16:    (rows/128)*(cols/128)*2 B
 *   ROW_U4_G128:     sioq_trellis_g128_scale_bytes(rows, cols, SIOQ_SCALE_TRELLIS_ROW_U4_G128)
 *   G128_F16:        sioq_trellis_g128_scale_bytes(rows, cols, SIOQ_SCALE_TRELLIS_G128_F16) */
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
                                              sioq_hessian_stats_t *out_stats);

/* v0.9.5: Full-matrix H_in [cols x cols] LDLQ error-feedback encoder for HSQ4 (Unif-G8 / Gauss-G16).
 * Uses live-diagonal damping & dead-column zeroing; emits standard wire-compatible SIOQ_TIER_HSQ4. */
sioq_status_t sioq_hsq4_hessian_encode_packed(const float *W,
                                              const double *H_in_cols_x_cols,
                                              uint32_t rows, uint32_t cols,
                                              sioq_scale_mode_t scale_mode,
                                              sioq_rotation_t rot_mode,
                                              uint64_t rot_seed,
                                              float damp_ratio,
                                              uint8_t *out_codes,
                                              uint8_t *out_scales);

/* v0.9.5: Per-K=128 block-scaled trellis matrix encoder/decoder supporting both:
 *   - SIOQ_SCALE_TRELLIS_G128_F16 (16):     [rows * (cols/128)] uint16_t FP16 scales (+0.125 bpw)
 *   - SIOQ_SCALE_TRELLIS_ROW_U4_G128 (17):  [rows FP16 super | rows * ((cols/128 + 1)/2) packed U4] (+0.03125 bpw)
 * Supports ROT_NONE (CurveTQ) and ROT_H128 (2-sided FWHT-128), plus optional h_diag[cols]. */
size_t sioq_trellis_g128_scale_bytes(uint32_t rows, uint32_t cols, sioq_scale_mode_t scale_mode);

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
                                              sioq_trellis_stats_t *out_stats);

sioq_status_t sioq_trellis_decode_matrix_g128(const uint8_t *striped,
                                              const uint8_t *scales,
                                              uint32_t rows, uint32_t cols,
                                              const sioq_trellis_cfg_t *cfg,
                                              sioq_scale_mode_t scale_mode,
                                              sioq_rotation_t rot_mode,
                                              uint64_t rot_seed_left,
                                              uint64_t rot_seed_right,
                                              float *out_W);

/* =========================================================================
 * SIOQ v0.9.7 CVQ W4: Sparse ReLU^2 down_proj Row-Contiguous Trellis & 1-Sided FWHT
 *   - SIOQ_TFLAG_ROW_CONTIG_RING (1 << 5): neuron-major contiguous ring128 layout
 *   - 1-sided output-only rotation under SIOQ_ROT_HWIDE (rot_in_log2=0, rot_out_log2=7)
 *   - Activation-folded sparse row-compacting down_proj reference (0-ULP vs dense)
 * ========================================================================= */
sioq_status_t sioq_ring128_stripe32_to_row_contig(const uint8_t *striped,
                                                  uint32_t rows, uint32_t cols,
                                                  sioq_rate_q4_t rate_q4,
                                                  uint8_t *out_row_contig);

sioq_status_t sioq_ring128_row_contig_to_stripe32(const uint8_t *row_contig,
                                                  uint32_t rows, uint32_t cols,
                                                  sioq_rate_q4_t rate_q4,
                                                  uint8_t *out_striped);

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
                                                 sioq_trellis_stats_t *out_stats);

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
                                                 float *out_W);

/* Activation-folded sparse ReLU^2 down_proj reference (neuron-major W_down_T [inter x hidden]).
 *   - pre_act:          [M x inter] input activations (if apply_relu2=true, applies max(x,0)^2;
 *                       if false, assumes pre-computed ReLU^2 activations >= 0).
 *   - w_codes:          CPT-I8 ring128 payload ([inter x hidden], row_contig_ring or stripe32).
 *   - neuron_scale_f16: [inter] per-neuron FP16 scales folded into active neurons once.
 *   - use_int8_act:     false = exact FP32 activation-folded ascending-row accumulation;
 *                       true  = Class A 0-ULP INT8xINT8->INT32 matching NAX/SM12x/GFX115x GPU kernels.
 *   - rot_out_h128:     if true, applies 1-sided inverse FWHT-128 with rot_seed_out to out_y[m, 0..H-1].
 *   - out_active_total: optional total active neuron count across all M tokens. */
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
                                          uint64_t *out_active_total);

/* =========================================================================
 * SIOQ v0.9.7 CVQ W5: 128-Neuron Variable-Rate Slab Trellis (SIOQ_TIER_SLAB_TRELLIS_I8 = 19)
 * ========================================================================= */
size_t sioq_slab_trellis_total_data_bytes(uint32_t rows, uint32_t cols,
                                          const uint16_t *slab_rates_q4);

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
                                       sioq_trellis_stats_t *out_stats);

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
                                       float *out_W);

/* =========================================================================
 * SIOQ v0.9.3: Tier 0 Zero-Wire-Change Encoder Upgrades (0% Runtime Cost)
 * -------------------------------------------------------------------------
 * 1. Qronos: Cross-Gram past-layer drift correction (W_star = W G^T H_tilde^{-1})
 *    followed by Schur-complement GPTQ column rounding.
 * 2. OSFP4 + Damped SoScale + Four-Over-Six (4/6): Wire-compatible NVFP4 encoder
 *    with optional diagonal channel smoothing & Hessian-damped E4M3 scale search.
 * 3. SINQ: Calibration-free 12-iteration Sinkhorn-Knopp dual-axis variance norm
 *    for cold / rare MoE experts with zero calibration tokens.
 * 4. GHA: Greedy block-balancing signed permutation for HI4 / HSQ4 preconditioning.
 * ========================================================================= */

sioq_status_t sioq_qronos_quantize(const float *W,
                                   const float *X_ref,
                                   const float *X_tilde,
                                   uint32_t rows, uint32_t cols, uint32_t batch,
                                   uint32_t bits, uint32_t group_size,
                                   float damp_ratio,
                                   float *out_W_hat);

sioq_status_t sioq_nvfp4_osfp4_encode(const float *W,
                                      const float *h_diag,
                                      uint32_t rows, uint32_t cols,
                                      bool use_osfp4_smooth,
                                      uint8_t *out_codes,
                                      uint8_t *out_scales_e4m3,
                                      float *out_tensor_scale,
                                      float *out_col_smooth);

sioq_status_t sioq_sinq_normalize(const float *W,
                                  uint32_t rows, uint32_t cols,
                                  uint32_t iters,
                                  float *out_W_norm,
                                  float *out_row_scales,
                                  float *out_col_scales);

sioq_status_t sioq_gha_optimize(const float *W,
                                uint32_t rows, uint32_t cols,
                                uint32_t block_size,
                                uint32_t *out_perm,
                                float *out_signs);

/* P5 Offline Packer Upgrade: CPT/POP25 Trellis G128 encoder with 8-candidate scale search
 * (1.0-1.5x) + strict FP64 imatrix-ALS alternating least-squares refinement for ROW_U4_G128
 * and G128_F16. When strict_even_only is true, rejects odd rate_q4 (e.g. 5,7,9,11,13)
 * and rejects unweighted rate_q4 == 4 (1.00 bpw without imatrix_diag). */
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
                                                  sioq_trellis_stats_t *out_stats);

#ifdef __cplusplus
}
#endif

#endif /* SIOQ_TRELLIS_H */
