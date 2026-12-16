#ifndef SIOQ_GPU_ENC_H
#define SIOQ_GPU_ENC_H

#include <stdint.h>
#include <stddef.h>
#include "sioq_format.h"

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * SIOQ v5 Metal GPU Trellis Encoder C ABI (build/libsioq_gpu.dylib)
 * -------------------------------------------------------------------------
 * Full GPU pipeline:
 *   1. sioq_fwht128_2d_tile_gpu (exact 2D FWHT-128 + per-tile RMS fp16 scale)
 *   2. sioq_viterbi_encode_12b  (12-bit TG-resident Viterbi, nibble-packed BP)
 *   3. sioq_pack_stripes_gpu    (coalesced 32-lane uint4/uint2/uint stripes)
 *
 * Uses double-buffered async chunking over reusable Metal buffers with zero
 * per-call reallocations. Safe to call directly from Python ctypes.
 * ========================================================================= */

/* Create GPU encoder context and compile metal/sioq_viterbi_enc.metal.
 * If metal_dir is NULL or empty, auto-resolves relative to libsioq_gpu.dylib / CWD.
 * Returns NULL if no Metal device is available or shader compilation fails. */
void *sioq_gpu_enc_create(const char *metal_dir);

/* Release all Metal pipelines, command queues, and reusable buffers. */
void sioq_gpu_enc_destroy(void *ctx);

/* Encode a 2D row-major float32 matrix W [rows x cols] (rows % 128 == 0, cols % 128 == 0)
 * into SIOQ v5 P1 coalesced 32-lane stripes + per-128x128 tile fp16 scales.
 *   rate_q4   : quarter-step rate in {8,9,10,11,12,13,14,16}
 *   open_chain: 0 = 2-pass closed ring128 (0B seed overhead); 1 = 1-pass open_seg
 *   codebook  : 8 = SIOQ_CB_POP25
 *   out_open_seeds: required when open_chain != 0 (rows * (cols/128) uint16_t); NULL ok if 0
 *   out_snr_db: optional; if non-NULL, receives GPU-verified post-decode SNR in dB.
 * Returns SIOQ_OK (0) on success or negative sioq_status_t on error. */
int sioq_gpu_encode_matrix_p1(
    void *ctx,
    const float *W_rowmajor,
    uint32_t rows,
    uint32_t cols,
    uint16_t rate_q4,
    int open_chain,
    uint32_t codebook,
    uint64_t seed_left,
    uint64_t seed_right,
    uint8_t *out_packed_stripes,
    uint16_t *out_tile_scales_fp16,
    uint16_t *out_open_seeds,
    float *out_snr_db);

/* Extended encoder supporting state_bits in {12, 16} and optional closed-form
 * per-128x128-tile least-squares scale refit (ls_refit != 0).
 * Default sioq_gpu_encode_matrix_p1_slice uses state_bits=12, ls_refit=1. */
int sioq_gpu_encode_matrix_p1_ex(
    void *ctx,
    const float *W_rowmajor,
    uint32_t rows,
    uint32_t cols,
    uint32_t global_rows,
    uint32_t row_offset,
    uint16_t rate_q4,
    uint32_t state_bits,
    int open_chain,
    int ls_refit,
    uint32_t codebook,
    uint64_t seed_left,
    uint64_t seed_right,
    uint8_t *out_packed_stripes,
    uint16_t *out_tile_scales_fp16,
    uint16_t *out_open_seeds,
    double *out_sig_sum,
    double *out_err_sum,
    float *out_snr_db);

/* Encode a row-slice [row_offset .. row_offset + rows) of a larger matrix of
 * total height global_rows (all multiples of 128), matching signs_left[row_offset..]
 * bit-for-bit with encoding the full [global_rows x cols] matrix in one call.
 * Optionally returns raw (sig_sum, err_sum) for exact multi-slice SNR aggregation. */
int sioq_gpu_encode_matrix_p1_slice(
    void *ctx,
    const float *W_rowmajor,
    uint32_t rows,
    uint32_t cols,
    uint32_t global_rows,
    uint32_t row_offset,
    uint16_t rate_q4,
    int open_chain,
    uint32_t codebook,
    uint64_t seed_left,
    uint64_t seed_right,
    uint8_t *out_packed_stripes,
    uint16_t *out_tile_scales_fp16,
    uint16_t *out_open_seeds,
    double *out_sig_sum,
    double *out_err_sum,
    float *out_snr_db);

/* Encode a row-slice with exact per-expert diagonal Hessian (C_50 imatrix)
 * via GPU Majorization-Minimization Proximal Gradient Viterbi (monotonic L_H descent).
 * H_diag_per_expert: [rows / expert_out_dim, cols] float32 diagonal Hessian E[x_j^2].
 * prox_iters: number of proximal refinement iterations after initial Viterbi (e.g. 2). */
int sioq_gpu_encode_matrix_p1_hessian_slice(
    void *ctx,
    const float *W_rowmajor,
    const float *H_diag_per_expert,
    uint32_t expert_out_dim,
    uint32_t rows,
    uint32_t cols,
    uint32_t global_rows,
    uint32_t row_offset,
    uint16_t rate_q4,
    int open_chain,
    uint32_t codebook,
    uint32_t prox_iters,
    uint64_t seed_left,
    uint64_t seed_right,
    uint8_t *out_packed_stripes,
    uint16_t *out_tile_scales_fp16,
    uint16_t *out_open_seeds,
    double *out_sig_sum,
    double *out_err_sum,
    double *out_hsig_sum,
    double *out_herr_sum,
    float *out_snr_db);

/* Encode a stacked MoE expert bank W_experts [num_experts, out_dim, in_dim]
 * row-major contiguous into SIOQ v5 P1 striped format (rows = num_experts * out_dim). */
int sioq_gpu_encode_experts_p1(
    void *ctx,
    const float *W_experts,
    uint32_t num_experts,
    uint32_t out_dim,
    uint32_t in_dim,
    uint16_t rate_q4,
    int open_chain,
    uint32_t codebook,
    uint64_t seed_left,
    uint64_t seed_right,
    uint8_t *out_packed_stripes,
    uint16_t *out_tile_scales_fp16,
    uint16_t *out_open_seeds,
    float *out_snr_db);

/* Encode a 2D row-major float32 matrix W [rows x cols] (rows % 128 == 0, cols % 128 == 0)
 * using SiOQ v0.9.6 SIOQ_SCALE_TRELLIS_ROW_U4_G128 (per-row FP16 super + per-128 U4 micro-scale).
 * out_row_u4_scales must have size: rows * 2 + rows * ((cols / 128 + 1) / 2) bytes. */
int sioq_gpu_encode_matrix_p1_row_u4(
    void *ctx,
    const float *W_rowmajor,
    uint32_t rows,
    uint32_t cols,
    uint16_t rate_q4,
    uint32_t state_bits,
    int open_chain,
    uint32_t codebook,
    uint64_t seed_left,
    uint64_t seed_right,
    uint8_t *out_packed_stripes,
    uint8_t *out_row_u4_scales,
    uint16_t *out_open_seeds,
    float *out_snr_db);

#ifdef __cplusplus
}
#endif

#endif /* SIOQ_GPU_ENC_H */
