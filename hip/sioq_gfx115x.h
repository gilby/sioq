#ifndef SIOQ_GFX115X_H
#define SIOQ_GFX115X_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <hip/hip_runtime.h>
#include "sioq_format.h"

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * SiOQ v0.7 Native ROCm/HIP gfx115x (AMD Strix Halo gfx1151, Wave32 WMMA)
 * Zero-Copy Reader & Mixed-Precision Kernels
 * -------------------------------------------------------------------------
 * Zero-copy mmap (4096 B aligned) + hipHostRegisterMapped binding for
 * layout_abi = 4 (SIOQ_ABI_AMD_GFX115X) .sioq shard directories on 115 GiB GTT.
 * ========================================================================= */

typedef struct sioq_gfx115x_reader sioq_gfx115x_reader_t;

sioq_status_t sioq_gfx115x_reader_open(const char *dir_path, sioq_gfx115x_reader_t **out_reader);
void          sioq_gfx115x_reader_close(sioq_gfx115x_reader_t *r);
const sioq_reader_t *sioq_gfx115x_reader_core(const sioq_gfx115x_reader_t *r);

sioq_status_t sioq_gfx115x_tensor_dev_views(const sioq_gfx115x_reader_t *r,
                                           const sioq_tensor_desc_t *desc,
                                           const void **out_dev_data,
                                           const void **out_dev_scales,
                                           const void **out_dev_aux);

/* 1. Wave32 Q4 Affine g64 (4.50 bpw: nibbles + per-64 packed fp16 (scale, bias))
 *    Uses 0x6400 magic pk_fma unpack for decode + v_wmma_f32_16x16x16_bf16_w32 for prefill. */
hipError_t sioq_gfx115x_q4_aff_g64(
    const float    *X_f32,
    const uint8_t  *W_codes,
    const uint32_t *W_sb_f16x2,
    float          *Out,
    uint32_t        M,
    uint32_t        N,
    uint32_t        K,
    hipStream_t     stream);

/* 2. Wave32 Q6 Affine g64 (6.50 bpw: 3B/4w + per-64 packed fp16 (scale, bias))
 *    Dense trunk / lm_head decode + v_wmma_f32_16x16x16_bf16_w32 prefill. */
hipError_t sioq_gfx115x_q6_aff_g64(
    const float    *X_f32,
    const uint8_t  *W_codes,
    const uint32_t *W_sb_f16x2,
    float          *Out,
    uint32_t        M,
    uint32_t        N,
    uint32_t        K,
    hipStream_t     stream);

/* 3. Wave32 Lossless NVFP4 SWAR (E2M1 + per-16 E4M3FN + tensor scale)
 *    Decode GEMV (0-ULP) + v_wmma_f32_16x16x16_bf16_w32 prefill. */
hipError_t sioq_gfx115x_nvfp4_swar(
    const float   *X_f32,
    const uint8_t *W_codes,
    const uint8_t *W_scales_e4m3,
    float          tensor_scale,
    float         *Out,
    uint32_t       M,
    uint32_t       N,
    uint32_t       K,
    hipStream_t    stream);

/* 5. Fused GPU FWHT-128 + per-row INT8 quantization (Wave32 butterfly) */
hipError_t sioq_gfx115x_fwht128_quant_i8(
    const float *X_in,
    const float *signs_in,
    int8_t      *A_i8,
    float       *act_row_scales,
    int32_t     *act_row_sums,
    uint32_t     M,
    uint32_t     K,
    hipStream_t  stream);

/* =========================================================================
 * SiOQ v0.9.0 Standardized Zero-Drain RDNA 3.5 iu8 WMMA & POP25 Kernels
 * ========================================================================= */

/* 6. Wide-FWHT (rot_width <= 4096) + per-token symmetric INT8 quantization */
hipError_t sioq_gfx115x_act_rot_hwide_i8_tok(
    const float *X_in,
    const float *rot_signs,
    int8_t      *act_i8,
    float       *act_scale,
    uint32_t     M,
    uint32_t     K,
    uint32_t     rot_width,
    hipStream_t  stream);

/* 7. Zero-Drain HI8_ROW iu8 WMMA prefill GEMM (0-ULP) */
hipError_t sioq_gfx115x_hi8_prefill_row(
    const int8_t   *act_i8,
    const float    *act_scale,
    const int8_t   *hi_codes,
    const uint16_t *hi_super_f16,
    float          *out_C,
    uint32_t        M,
    uint32_t        N,
    uint32_t        K,
    hipStream_t     stream);

/* 8. Zero-Drain HI4_ROW_U4 (SIOQ_SCALE_HI4_ROW_U4=15) iu8 WMMA prefill GEMM (0-ULP) */
hipError_t sioq_gfx115x_hi4_prefill_row(
    const int8_t  *act_i8,
    const float   *act_scale,
    const uint8_t *hi_codes,
    const uint8_t *hi4_scales,
    float         *out_C,
    uint32_t       M,
    uint32_t       N,
    uint32_t       K,
    hipStream_t    stream);

/* 9. Direct-INT8 POP25 (SIOQ_CB_POP25=8, 2.0b closed ring128) iu8 WMMA prefill & sudot4 decode (0-ULP) */
hipError_t sioq_gfx115x_pop25_prefill(
    const int8_t   *act_i8,
    const float    *act_scale,
    const uint32_t *w_words,
    const uint16_t *hi_super_f16,
    float          *out_C,
    uint32_t        M,
    uint32_t        N,
    uint32_t        K,
    hipStream_t     stream);

hipError_t sioq_gfx115x_pop25_decode(
    const int8_t   *act_i8,
    const float    *act_scale,
    const uint32_t *w_words,
    const uint16_t *hi_super_f16,
    float          *out_y,
    uint32_t        N,
    uint32_t        K,
    hipStream_t     stream);

/* =========================================================================
 * SiOQ v0.9.4 Native RDNA 3.5 HSQ4-Unif-G8 (iu8 WMMA) & W4A4 (iu4 WMMA, 106.7 TOPS)
 * ========================================================================= */

/* 10. Zero-Drain HSQ4-Unif-G8 (SIOQ_TIER_HSQ4=18, SIOQ_SCALE_HSQ4_ROW_U2_G8=14) iu8 WMMA prefill (0-ULP) */
hipError_t sioq_gfx115x_hsq4_unif_g8_prefill(
    const int8_t  *act_i8,
    const float   *act_scale,
    const uint8_t *w_codes,
    const uint8_t *hsq4_scales,
    float         *out_C,
    uint32_t       M,
    uint32_t       N,
    uint32_t       K,
    hipStream_t    stream);

/* 11. Native RDNA 3.5 W4A4 (v_wmma_i32_16x16x16_iu4_w32, 2x iu8 peak) Zero-Drain prefill GEMM (0-ULP).
 *     act_s4: [M, K/2] packed signed int4 nibbles (lo=even, hi=odd, 2's complement [-8..+7])
 *     w_s4  : [N, K/2] packed signed int4 nibbles (lo=even, hi=odd, 2's complement [-8..+7])
 *     C[m,n] = (float)(sum_k a_s4[m,k] * w_s4[n,k]) * act_scale[m] * f16(w_scale_f16[n]). */
hipError_t sioq_gfx115x_w4a4_iu4_prefill(
    const uint8_t  *act_s4,
    const float    *act_scale,
    const uint8_t  *w_s4,
    const uint16_t *w_scale_f16,
    float          *out_C,
    uint32_t        M,
    uint32_t        N,
    uint32_t        K,
    hipStream_t     stream);

/* 12. v0.9.5: Block-128 A8 Activation Quantizer (SIOQ_ACT_I8_BLK128 = 3, TP-invariant, 0-ULP) */
hipError_t sioq_gfx115x_act_rot_i8_blk128(
    const float *X_f32,
    const float *rot_signs,
    int8_t      *act_i8,
    float       *act_scales_blk128,
    uint32_t     M,
    uint32_t     K,
    uint32_t     rot_width,
    hipStream_t  stream);

/* 13. v0.9.5: HI8 iu8 WMMA Prefill with SIOQ_ACT_I8_BLK128 (ascending-kb fp32 drain, 0-ULP) */
hipError_t sioq_gfx115x_hi8_prefill_blk128(
    const int8_t   *act_i8,
    const float    *act_scales_blk128,
    const int8_t   *hi_codes,
    const uint16_t *w_scales_f16,
    bool            w_per_blk128,
    float          *out_C,
    uint32_t        M,
    uint32_t        N,
    uint32_t        K,
    hipStream_t     stream);

/* 14. v0.9.5: HSQ4-Unif-G8 iu8 WMMA Prefill with SIOQ_ACT_I8_BLK128 (ascending-kb fp32 drain, 0-ULP) */
hipError_t sioq_gfx115x_hsq4_unif_g8_prefill_blk128(
    const int8_t  *act_i8,
    const float   *act_scales_blk128,
    const uint8_t *w_codes,
    const uint8_t *hsq4_scales,
    float         *out_C,
    uint32_t       M,
    uint32_t       N,
    uint32_t       K,
    hipStream_t    stream);

/* 15. v0.9.6: HSQ4-Gauss-G16 (256B constant LUT) & Row-Planar HI6 (ROW + G128) iu8 WMMA Prefill (0-ULP) */
hipError_t sioq_gfx115x_hsq4_g16_prefill(
    const int8_t  *act_i8,
    const float   *act_scale,
    const uint8_t *w_codes,
    const uint8_t *hsq4_scales,
    float         *out_C,
    uint32_t       M,
    uint32_t       N,
    uint32_t       K,
    hipStream_t    stream);

hipError_t sioq_gfx115x_hi6_prefill(
    const int8_t   *act_i8,
    const float    *act_scale,
    const uint8_t  *hi6_codes,
    const uint16_t *w_scales_f16,
    bool            w_per_blk128,
    float          *out_C,
    uint32_t        M,
    uint32_t        N,
    uint32_t        K,
    hipStream_t     stream);

/* 16. v0.9.6: Missing Wave32 Decode Kernels (HI8, HSQ4-Unif-G8, HI6 ROW/G128; 0-ULP) */
hipError_t sioq_gfx115x_hi8_decode(
    const int8_t   *act_i8,
    const float    *act_scale,
    const int8_t   *hi_codes,
    const uint16_t *hi_super_f16,
    float          *out_y,
    uint32_t        N,
    uint32_t        K,
    hipStream_t     stream);

hipError_t sioq_gfx115x_hsq4_unif_g8_decode(
    const int8_t  *act_i8,
    const float   *act_scale,
    const uint8_t *w_codes,
    const uint8_t *hsq4_scales,
    float         *out_y,
    uint32_t       N,
    uint32_t       K,
    hipStream_t    stream);

hipError_t sioq_gfx115x_hi6_decode(
    const int8_t   *act_i8,
    const float    *act_scale,
    const uint8_t  *hi6_codes,
    const uint16_t *w_scales_f16,
    bool            w_per_blk128,
    float          *out_y,
    uint32_t        N,
    uint32_t        K,
    hipStream_t     stream);

/* 17. v0.9.6 (W6): Sub-4-Bit Capacity-Tier Coalesced Decode (0-ULP):
 *     - stripe32 POP25 & CPT-I8 (native sioq_stripe_pack_32x128 rate_q4=8, 8-wave K-split)
 *       sub_u4_g128 == NULL: row-only HI_ROW_F16; non-NULL: SIOQ_SCALE_TRELLIS_ROW_U4_G128.
 *     - PRQ-I8 (SIOQ_TIER_PRQ_I8=7, 2.00 bpw stateless 16-bit seed -> 8 int8, register-only). */
hipError_t sioq_gfx115x_pop25_decode_stripe32(
    const int8_t   *act_i8,
    const float    *act_scale,
    const uint32_t *w_striped,
    const uint16_t *hi_super_f16,
    const uint8_t  *sub_u4_g128,
    float          *out_y,
    uint32_t        N,
    uint32_t        K,
    hipStream_t     stream);

hipError_t sioq_gfx115x_cpt_i8_decode_2b_stripe32(
    const int8_t   *act_i8,
    const float    *act_scale,
    const uint32_t *w_striped,
    const uint16_t *hi_super_f16,
    const uint8_t  *sub_u4_g128,
    float          *out_y,
    uint32_t        N,
    uint32_t        K,
    hipStream_t     stream);

hipError_t sioq_gfx115x_prq_i8_decode(
    const int8_t   *act_i8,
    const float    *act_scale,
    const uint16_t *w_seeds,
    const uint16_t *row_scales_f16,
    float          *out_y,
    uint32_t        N,
    uint32_t        K,
    hipStream_t     stream);

/* 18. v0.9.6 (W7.1): Wave32 Warp-Indexed Lossless L0_BF16_TOP3 GEMV (0-bit exact BF16 lm_head!) */
hipError_t sioq_gfx115x_l0_bf16_top3_gemv(
    const float   *x_f32,
    const uint8_t *raw_sm,
    const uint8_t *exp_stream,
    float         *out_y,
    uint32_t       N,
    uint32_t       K,
    hipStream_t    stream);

/* 19. v0.9.7 (W3): Multi-Rate Byte-Aligned CPT-I8 Stripe32 Decode (rate_q4 in {8,9,10,11,12,13,14,16})
 *     scale_mode: 1=TILE128_FP16, 11=HI_ROW_F16, 16=TRELLIS_G128_F16, 17=TRELLIS_ROW_U4_G128 */
hipError_t sioq_gfx115x_cpt_i8_decode_stripe32_rate(
    const int8_t   *act_i8,
    const float    *act_scale,
    const uint32_t *w_striped,
    const uint8_t  *w_scales_raw,
    float          *out_y,
    uint32_t        N,
    uint32_t        K,
    uint32_t        rate_q4,
    uint32_t        scale_mode,
    hipStream_t     stream);

/* 20. v0.9.7 (CVQ W4): Activation-Folded Sparse ReLU^2 down_proj Row-Compacting CPT-I8 Kernel (0-ULP)
 *     flags bit 0: 1 = SIOQ_TFLAG_ROW_CONTIG_RING, 0 = stripe32
 *     flags bit 1: 1 = apply ReLU^2(x) = max(x,0)^2, 0 = pre-ReLU^2 activations */
hipError_t sioq_gfx115x_cpt_i8_sparse_down(
    const float    *pre_act,
    const uint32_t *w_codes,
    const uint16_t *neuron_scale_f16,
    float          *out_y,
    uint32_t        M,
    uint32_t        inter,
    uint32_t        hidden,
    uint32_t        rate_q4,
    uint32_t        flags,
    hipStream_t     stream);

#ifdef __cplusplus
}
#endif

#endif /* SIOQ_GFX115X_H */
