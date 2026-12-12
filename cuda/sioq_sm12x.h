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

/* 4. Direct-INT8 SyAv t3 (3.0 bpw, 16x16 tiles, 24 u32/tile) using __dp4a / mma.sync
 *    0-ULP exact vs sioq_u8_trellis_gemm_a8_ref(SIOQ_U8_CODE_T3, ...). */
cudaError_t sioq_sm12x_syav_int8(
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
    cudaStream_t    stream);

/* 5. Fused GPU FWHT-128 + per-row INT8 quantization (for SyAv rotated activations)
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

#ifdef __cplusplus
}
#endif

#endif /* SIOQ_SM12X_H */
