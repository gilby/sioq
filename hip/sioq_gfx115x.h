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

/* 3. Direct-INT8 SyAv t3 (3.0 bpw, 16x16 tiles) feeding native RDNA 3.5
 *    sdot4 (decode) & v_wmma_i32_16x16x16_iu8_w32 (prefill). 0-ULP exact vs CPU ref! */
hipError_t sioq_gfx115x_syav_iu8_wmma(
    const int8_t   *A_i8,
    const float    *act_row_scales,
    const int32_t  *act_row_sums,
    const uint32_t *W_tiles,
    const uint16_t *w_row_scales_f16,
    float           unit,
    float          *Out,
    uint32_t        M,
    uint32_t        N,
    uint32_t        K,
    hipStream_t     stream);

/* 4. Wave32 Lossless NVFP4 SWAR (E2M1 + per-16 E4M3FN + tensor scale)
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

#ifdef __cplusplus
}
#endif

#endif /* SIOQ_GFX115X_H */
