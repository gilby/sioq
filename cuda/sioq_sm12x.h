#ifndef SIOQ_SM12X_H
#define SIOQ_SM12X_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include "sioq_format.h"

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * SiOQ v0.8 Native CUDA sm12x (GB10 sm_121a / RTX 50 sm_120) Reader &
 * Mixed-Precision Kernels
 * -------------------------------------------------------------------------
 * Default: 64 MiB-chunked mmap (4096 B aligned) -> cudaMalloc + madvise(MADV_DONTNEED)
 *          for full DRAM roofline on layout_abi = 3 (SIOQ_ABI_NV_SM12X).
 * Opt-in:  SIOQ_MMAP_ZERO_COPY=1 enables cudaHostRegisterMapped zero-copy.
 * ========================================================================= */

typedef struct sioq_sm12x_reader sioq_sm12x_reader_t;

sioq_status_t sioq_sm12x_reader_open(const char *dir_path, sioq_sm12x_reader_t **out_reader);
void          sioq_sm12x_reader_close(sioq_sm12x_reader_t *r);
const sioq_reader_t *sioq_sm12x_reader_core(const sioq_sm12x_reader_t *r);

/* Returns zero-copy GPU device pointers into the host-registered mmap shard. */
sioq_status_t sioq_sm12x_tensor_dev_views(const sioq_sm12x_reader_t *r,
                                         const sioq_tensor_desc_t *desc,
                                         const void **out_dev_data,
                                         const void **out_dev_scales,
                                         const void **out_dev_aux);

/* 1. Exact Weight-Byte Pre-Shift INT8 MXFP4 (E2M1 + per-32 UE8M0)
 *    A_i8: [M, K] int8, act_scales: [M] float (optional, NULL -> 1.0f)
 *    W_codes: [N, K/2] uint8 (E2M1 nibbles), W_scales_ue8m0: [N, K/32] uint8
 *    Out: [M, N] float. 0-ULP exact vs CPU FP32 reference. */
cudaError_t sioq_sm12x_mxfp4_preshift_int8(
    const int8_t  *A_i8,
    const float   *act_scales,
    const uint8_t *W_codes,
    const uint8_t *W_scales_ue8m0,
    float         *Out,
    uint32_t       M,
    uint32_t       N,
    uint32_t       K,
    cudaStream_t   stream);

/* 2. Exact OCP NVFP4 (E2M1 + per-16 E4M3FN + global FP32 tensor scale)
 *    X_f32: [M, K] float (or exact BF16-widened FP32)
 *    W_codes: [N, K/2] uint8, W_scales_e4m3: [N, K/16] uint8
 *    Out: [M, N] float. */
cudaError_t sioq_sm12x_nvfp4_decode(
    const float   *X_f32,
    const uint8_t *W_codes,
    const uint8_t *W_scales_e4m3,
    float          tensor_scale,
    float         *Out,
    uint32_t       M,
    uint32_t       N,
    uint32_t       K,
    cudaStream_t   stream);

/* 3. Exact OCP FP6 E2M3 (6.25 bpw: 3 B / 4 weights + per-32 UE8M0 scales)
 *    X_f32: [M, K] float
 *    W_codes: [N, (K/4)*3] uint8, W_scales_ue8m0: [N, K/32] uint8
 *    Out: [M, N] float. */
cudaError_t sioq_sm12x_e2m3_decode(
    const float   *X_f32,
    const uint8_t *W_codes,
    const uint8_t *W_scales_ue8m0,
    float         *Out,
    uint32_t       M,
    uint32_t       N,
    uint32_t       K,
    cudaStream_t   stream);

/* 4. Fused GPU FWHT-128 + per-row INT8 quantization (for rotated INT8 activations)
 *    X_in: [M, K] float (K % 128 == 0), signs_in: [K] float (+1/-1)
 *    Out: A_i8 [M, K], act_row_scales [M], act_row_sums [M]. */
cudaError_t sioq_sm12x_fwht128_quant_i8(
    const float *X_in,
    const float *signs_in,
    int8_t      *A_i8,
    float       *act_row_scales,
    int32_t     *act_row_sums,
    uint32_t     M,
    uint32_t     K,
    cudaStream_t stream);

/* =========================================================================
 * SiOQ v0.9.0 Standardized Zero-Drain INT8 Tensor Core & POP25 Kernels
 * ========================================================================= */

/* 6. Wide-FWHT (rot_width <= 4096) + per-token symmetric INT8 quantization */
cudaError_t sioq_sm12x_act_rot_hwide_i8_tok(
    const float *X_in,
    const float *rot_signs,
    int8_t      *act_i8,
    float       *act_scale,
    uint32_t     M,
    uint32_t     K,
    uint32_t     rot_width,
    cudaStream_t stream);

/* 7. Zero-Drain HI8_ROW Tensor Core (mma.sync.m16n8k32.s8) prefill GEMM (0-ULP) */
cudaError_t sioq_sm12x_hi8_prefill_row(
    const int8_t   *act_i8,
    const float    *act_scale,
    const int8_t   *hi_codes,
    const uint16_t *hi_super_f16,
    float          *out_C,
    uint32_t        M,
    uint32_t        N,
    uint32_t        K,
    cudaStream_t    stream);

/* 8. Zero-Drain HI4_ROW_U4 (SIOQ_SCALE_HI4_ROW_U4=15) Tensor Core prefill GEMM (0-ULP)
 *    hi4_scales = [hi_super_f16 (N*2 B) | hi4_sub_u4 (N*K/32 B)] (aux_bytes = 0) */
cudaError_t sioq_sm12x_hi4_prefill_row(
    const int8_t  *act_i8,
    const float   *act_scale,
    const uint8_t *hi_codes,
    const uint8_t *hi4_scales,
    float         *out_C,
    uint32_t       M,
    uint32_t       N,
    uint32_t       K,
    cudaStream_t   stream);

/* 9. Direct-INT8 POP25 (SIOQ_CB_POP25=8, 2.0b closed ring128) Tensor Core prefill & dp4a decode (0-ULP) */
cudaError_t sioq_sm12x_pop25_prefill(
    const int8_t   *act_i8,
    const float    *act_scale,
    const uint32_t *w_words,
    const uint16_t *hi_super_f16,
    float          *out_C,
    uint32_t        M,
    uint32_t        N,
    uint32_t        K,
    cudaStream_t    stream);

cudaError_t sioq_sm12x_pop25_decode(
    const int8_t   *act_i8,
    const float    *act_scale,
    const uint32_t *w_words,
    const uint16_t *hi_super_f16,
    float          *out_y,
    uint32_t        N,
    uint32_t        K,
    cudaStream_t    stream);

/* 10. v0.9.5: Block-128 A8 Activation Quantizer (SIOQ_ACT_I8_BLK128 = 3, TP-invariant, 0-ULP) */
cudaError_t sioq_sm12x_act_rot_i8_blk128(
    const float  *X_f32,
    const float  *rot_signs,
    int8_t       *act_i8,
    float        *act_scales_blk128,
    uint32_t      M,
    uint32_t      K,
    uint32_t      rot_width,
    cudaStream_t  stream);

/* 11. v0.9.5: HI8 Tensor Core Prefill with SIOQ_ACT_I8_BLK128 (ascending-kb fp32 drain, 0-ULP) */
cudaError_t sioq_sm12x_hi8_prefill_blk128(
    const int8_t   *act_i8,
    const float    *act_scales_blk128,
    const int8_t   *hi_codes,
    const uint16_t *w_scales_f16,
    bool            w_per_blk128,
    float          *out_C,
    uint32_t        M,
    uint32_t        N,
    uint32_t        K,
    cudaStream_t    stream);

/* 12. v0.9.6: HSQ4-Unif-G8, HSQ4-Gauss-G16 (256B constant LUT), and HI6 (ROW/G128) Tensor Core Prefill (0-ULP) */
cudaError_t sioq_sm12x_hsq4_unif_g8_prefill(
    const int8_t  *act_i8,
    const float   *act_scale,
    const uint8_t *hsq_codes,
    const uint8_t *hsq_scales,
    float         *out_C,
    uint32_t       M,
    uint32_t       N,
    uint32_t       K,
    cudaStream_t   stream);

cudaError_t sioq_sm12x_hsq4_g16_prefill(
    const int8_t  *act_i8,
    const float   *act_scale,
    const uint8_t *hsq_codes,
    const uint8_t *hsq_scales,
    float         *out_C,
    uint32_t       M,
    uint32_t       N,
    uint32_t       K,
    cudaStream_t   stream);

cudaError_t sioq_sm12x_hi6_prefill(
    const int8_t   *act_i8,
    const float    *act_scale,
    const uint8_t  *hi6_codes,
    const uint16_t *w_scales_f16,
    bool            w_per_blk128,
    float          *out_C,
    uint32_t        M,
    uint32_t        N,
    uint32_t        K,
    cudaStream_t    stream);

/* 19. v0.9.6 (W4): Ephemeral load-time Blackwell 32x4x4 scale-factor atom swizzle / unswizzle.
 *     Keeps .sioq and .sioq-scales 100% canonical on disk; swizzles [N, K_blk] uint8 (UE8M0/E4M3FN)
 *     into padded [ceil(N/128), ceil(K_blk/4), 32, 4, 4] atom buffer in VRAM on model load. */
static inline size_t sioq_sm12x_sf_atom_bytes(uint32_t N, uint32_t K_blk) {
    const size_t n_tiles = ((size_t)N + 127u) / 128u;
    const size_t k_tiles = ((size_t)K_blk + 3u) / 4u;
    return n_tiles * k_tiles * 512u;
}

cudaError_t sioq_sm12x_swizzle_scales_32x4x4(
    const uint8_t *scales_canon,
    uint8_t       *scales_swizzled,
    uint32_t       N,
    uint32_t       K_blk,
    cudaStream_t   stream);

cudaError_t sioq_sm12x_unswizzle_scales_32x4x4(
    const uint8_t *scales_swizzled,
    uint8_t       *scales_canon,
    uint32_t       N,
    uint32_t       K_blk,
    cudaStream_t   stream);

/* 20. v0.9.6 (W5): Blackwell sm_121a Native Block-Scaled Tensor Core MMA Prefill Kernels:
 *     - sioq_sm12x_mxfp4_w4a8_prefill:    QMMA.SF.16832.F32.E4M3.E2M1.E8 (Class A, 32x4x4 UE8M0 scales)
 *     - sioq_sm12x_fp6_e2m3_w6a8_prefill: QMMA.SF.16832.F32.E4M3.E2M3.E8 (Class A, FP6_SPLIT_4_2 + 0x00410410 SWAR)
 *     - sioq_sm12x_nvfp4_w4a4_prefill:    OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X (opt-in Class B W4A4) */
cudaError_t sioq_sm12x_mxfp4_w4a8_prefill(
    const uint8_t *act_e4m3,
    const uint8_t *act_ue8m0_32x4x4,
    const uint8_t *w_e2m1_packed,
    const uint8_t *w_ue8m0_32x4x4,
    float         *out_C,
    uint32_t       M,
    uint32_t       N,
    uint32_t       K,
    cudaStream_t   stream);

cudaError_t sioq_sm12x_fp6_e2m3_w6a8_prefill(
    const uint8_t *act_e4m3,
    const uint8_t *act_ue8m0_32x4x4,
    const uint8_t *w_fp6_split42,
    const uint8_t *w_ue8m0_32x4x4,
    float         *out_C,
    uint32_t       M,
    uint32_t       N,
    uint32_t       K,
    cudaStream_t   stream);

cudaError_t sioq_sm12x_nvfp4_w4a4_prefill(
    const uint8_t *act_e2m1_packed,
    const uint8_t *act_e4m3_32x4x4,
    const uint8_t *w_e2m1_packed,
    const uint8_t *w_e4m3_32x4x4,
    float          global_scale,
    float         *out_C,
    uint32_t       M,
    uint32_t       N,
    uint32_t       K,
    cudaStream_t   stream);

/* 21. v0.9.6 (W6): Sub-4-Bit Capacity-Tier Coalesced Decode (0-ULP):
 *     - stripe32 POP25 & CPT-I8 (native sioq_stripe_pack_32x128 rate_q4=8, 8-warp K-split)
 *       sub_u4_g128 == NULL: row-only HI_ROW_F16; non-NULL: SIOQ_SCALE_TRELLIS_ROW_U4_G128.
 *     - PRQ-I8 (SIOQ_TIER_PRQ_I8=7, 2.00 bpw stateless 16-bit seed -> 8 int8, register-only). */
cudaError_t sioq_sm12x_pop25_decode_stripe32(
    const int8_t   *act_i8,
    const float    *act_scale,
    const uint32_t *w_striped,
    const uint16_t *hi_super_f16,
    const uint8_t  *sub_u4_g128,
    float          *out_y,
    uint32_t        N,
    uint32_t        K,
    cudaStream_t    stream);

cudaError_t sioq_sm12x_cpt_i8_decode_2b_stripe32(
    const int8_t   *act_i8,
    const float    *act_scale,
    const uint32_t *w_striped,
    const uint16_t *hi_super_f16,
    const uint8_t  *sub_u4_g128,
    float          *out_y,
    uint32_t        N,
    uint32_t        K,
    cudaStream_t    stream);

cudaError_t sioq_sm12x_prq_i8_decode(
    const int8_t   *act_i8,
    const float    *act_scale,
    const uint16_t *w_seeds,
    const uint16_t *row_scales_f16,
    float          *out_y,
    uint32_t        N,
    uint32_t        K,
    cudaStream_t    stream);

/* 22. v0.9.6 (W7.1): Warp-Indexed Lossless L0_BF16_TOP3 GEMV (0-bit exact BF16 lm_head!) */
cudaError_t sioq_sm12x_l0_bf16_top3_gemv(
    const float   *x_f32,
    const uint8_t *raw_sm,
    const uint8_t *exp_stream,
    float         *out_y,
    uint32_t       N,
    uint32_t       K,
    cudaStream_t   stream);

/* 23. v0.9.6 (W7.3): Blackwell Dual-QMMA.SF ROT_H128 + MXFP4 + RM(1,3) (4.78 bpw, Class A) */
cudaError_t sioq_sm12x_mxfp4_rm13_w4a8_prefill(
    const uint8_t  *act_e4m3,
    const uint8_t  *act_ue8m0_32x4x4,
    const uint8_t  *w_e2m1_packed,
    const uint8_t  *w_ue8m0_32x4x4,
    const uint8_t  *rm13_nibbles,
    const uint16_t *rm13_row_delta_f16,
    float          *out_C,
    uint32_t        M,
    uint32_t        N,
    uint32_t        K,
    cudaStream_t    stream);

/* 24. v0.9.7 (W3): Multi-Rate Byte-Aligned CPT-I8 Stripe32 Decode (rate_q4 in {8,9,10,11,12,13,14,16})
 *     scale_mode: 1=TILE128_FP16, 11=HI_ROW_F16, 16=TRELLIS_G128_F16, 17=TRELLIS_ROW_U4_G128 */
cudaError_t sioq_sm12x_cpt_i8_decode_stripe32_rate(
    const int8_t   *act_i8,
    const float    *act_scale,
    const uint32_t *w_striped,
    const uint8_t  *w_scales_raw,
    float          *out_y,
    uint32_t        N,
    uint32_t        K,
    uint32_t        rate_q4,
    uint32_t        scale_mode,
    cudaStream_t    stream);

/* 25. v0.9.7 (CVQ W4): Activation-Folded Sparse ReLU^2 down_proj Row-Compacting CPT-I8 Kernel (0-ULP)
 *     flags bit 0: 1 = SIOQ_TFLAG_ROW_CONTIG_RING, 0 = stripe32
 *     flags bit 1: 1 = apply ReLU^2(x) = max(x,0)^2, 0 = pre-ReLU^2 activations */
cudaError_t sioq_sm12x_cpt_i8_sparse_down(
    const float    *pre_act,
    const uint32_t *w_codes,
    const uint16_t *neuron_scale_f16,
    float          *out_y,
    uint32_t        M,
    uint32_t        inter,
    uint32_t        hidden,
    uint32_t        rate_q4,
    uint32_t        flags,
    cudaStream_t    stream);

#ifdef __cplusplus
}
#endif

#endif /* SIOQ_SM12X_H */
