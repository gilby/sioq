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
 * Two encoding topologies:
 *   1. Closed 128-weight circular rings (ring128): 0-byte seed overhead,
 *      tail-biting Viterbi (1 rotated open pass + pinned closure passes).
 *   2. 1-pass per-split-K-segment unterminated open chains (open_seg):
 *      +2-byte seed per (N, K/TF_SK) segment, 4x faster encoding, full open SNR.
 *
 * Both 12-bit (fast, 4096 states) and 16-bit (full SNR, 65536 states) supported.
 * ========================================================================= */

typedef struct {
    sioq_rate_q4_t  rate_q4;       /* SIOQ_RATE_200 .. SIOQ_RATE_400 */
    uint16_t        state_bits;    /* 12 or 16 */
    sioq_codebook_t codebook;      /* SIOQ_CB_EXL3_HASH16 or EXLR8 */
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

/* =========================================================================
 * Router-Weighted Hessian LDL^T / Block-GPTQ Error-Feedback Quantization
 * -------------------------------------------------------------------------
 * Given calibration activation Gram matrix H = sum_t r_t * x_t x_t^T [cols x cols]
 * (with optional router weights r_t for MoE experts), computes damped Cholesky/LDL^T
 * in the rotated (H_128 D_R) domain and performs block-wise error compensation
 * across 128-column blocks directly into SIOQ ring128 / open-chain trellis coding!
 * ========================================================================= */

typedef struct {
    float damp_ratio;      /* diagonal damping fraction of mean(diag(H)), default 0.01f */
    bool  use_block_ldl;   /* true = LDL^T block feedback (QTIP/GPTQ style) */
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

#ifdef __cplusplus
}
#endif

#endif /* SIOQ_TRELLIS_H */
