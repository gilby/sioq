// ============================================================================
// SiOQ v0.9.0 Metal 4.1 NAX Parity & Throughput Verification Harness
//   Verifies 0-ULP parity and measures real GPU TOPS / GB/s for:
//     - k_sioq_act_rot_hwide_i8_tok (Wide-FWHT up to 4096 + per-token INT8)
//     - k_sioq_hi8_prefill_row      (Zero-drain HI8_ROW Metal 4.1 NAX)
//     - k_sioq_hi4_prefill_row      (Zero-drain HI4_ROW_U4 Metal 4.1 NAX)
//     - k_sioq_pop25_prefill        (Direct-INT8 POP25 2.0b Metal 4.1 NAX)
//     - k_sioq_pop25_decode         (Direct-INT8 POP25 2.0b M=1 matvec)
// ============================================================================

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sioq_format.h"
#include "sioq_math.h"
#include "sioq_trellis.h"

typedef struct {
    uint32_t rows;
    uint32_t cols;
    uint32_t rot_width;
    uint32_t pad;
} SioqV09RotArgs;

typedef struct {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t rate_q4;
} SioqV09GemmArgs;

static uint64_t g_rng = 0x51090009CAFEBABEULL;
static uint64_t next_u64(void) {
    uint64_t x = g_rng;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    g_rng = x;
    return x;
}
static float next_gauss(void) {
    double a = 0.0;
    for (int i = 0; i < 12; ++i) a += (double)(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    return (float)(a - 6.0);
}

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name) {
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
        fprintf(stderr, "ERROR: Metal function %s not found\n", [name UTF8String]);
        exit(1);
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        fprintf(stderr, "ERROR: PSO %s failed: %s\n", [name UTF8String], [[err localizedDescription] UTF8String]);
        exit(1);
    }
    return pso;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        const char *shader_path = (argc > 1) ? argv[1] : "metal/sioq_hi_kernels.metal";
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            fprintf(stderr, "No Metal GPU device available.\n");
            return 1;
        }
        printf("=== SiOQ v0.9.3 Metal 4.1 NAX Verification & Benchmark ===\n");
        printf("Device: %s\n", [[dev name] UTF8String]);

        NSError *err = nil;
        NSString *src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:shader_path]
                                                  encoding:NSUTF8StringEncoding error:&err];
        if (!src) {
            fprintf(stderr, "ERROR: Cannot read %s: %s\n", shader_path, [[err localizedDescription] UTF8String]);
            return 1;
        }
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        if (@available(macOS 26.0, *)) {
            opts.languageVersion = MTLLanguageVersion4_0;
        }
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeSafe;
        }
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            fprintf(stderr, "ERROR: Metal compile failed:\n%s\n", [[err localizedDescription] UTF8String]);
            return 1;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        id<MTLComputePipelineState> pso_rot   = make_pso(dev, lib, @"k_sioq_act_rot_hwide_i8_tok");
        id<MTLComputePipelineState> pso_hi8   = make_pso(dev, lib, @"k_sioq_hi8_prefill_row");
        id<MTLComputePipelineState> pso_hi4   = make_pso(dev, lib, @"k_sioq_hi4_prefill_row");
        id<MTLComputePipelineState> pso_pop_p = make_pso(dev, lib, @"k_sioq_pop25_prefill");
        id<MTLComputePipelineState> pso_pop_d = make_pso(dev, lib, @"k_sioq_pop25_decode");
        id<MTLComputePipelineState> pso_hsq8_p = make_pso(dev, lib, @"k_sioq_hsq4_unif_g8_prefill");
        id<MTLComputePipelineState> pso_hsq8_d = make_pso(dev, lib, @"k_sioq_hsq4_unif_g8_decode");
        id<MTLComputePipelineState> pso_hsq16_p = make_pso(dev, lib, @"k_sioq_hsq4_g16_prefill");
        id<MTLComputePipelineState> pso_cpt_p  = make_pso(dev, lib, @"k_sioq_cpt_i8_prefill_2b");
        id<MTLComputePipelineState> pso_cpt_d  = make_pso(dev, lib, @"k_sioq_cpt_i8_decode_2b");
        id<MTLComputePipelineState> pso_rm13_p = make_pso(dev, lib, @"k_sioq_cpt_i8_rm13_prefill_2p5b");
        id<MTLComputePipelineState> pso_prq_p  = make_pso(dev, lib, @"k_sioq_prq_i8_prefill_2b");
        id<MTLComputePipelineState> pso_prq_d  = make_pso(dev, lib, @"k_sioq_prq_i8_decode_2b");
        id<MTLComputePipelineState> pso_rot_b128   = make_pso(dev, lib, @"k_sioq_act_rot_hwide_i8_blk128");
        id<MTLComputePipelineState> pso_hi8_b128   = make_pso(dev, lib, @"k_sioq_hi8_prefill_blk128");
        id<MTLComputePipelineState> pso_hsq8_b128  = make_pso(dev, lib, @"k_sioq_hsq4_unif_g8_prefill_blk128");
        id<MTLComputePipelineState> pso_cpt_b128   = make_pso(dev, lib, @"k_sioq_cpt_i8_prefill_2b_blk128");
        id<MTLComputePipelineState> pso_hi8_b128_c16  = make_pso(dev, lib, @"k_sioq_hi8_prefill_blk128_c16");
        id<MTLComputePipelineState> pso_hsq8_b128_c16 = make_pso(dev, lib, @"k_sioq_hsq4_unif_g8_prefill_blk128_c16");
        id<MTLComputePipelineState> pso_hi8_b512_c16  = make_pso(dev, lib, @"k_sioq_hi8_prefill_blk512_c16");
        id<MTLComputePipelineState> pso_cpt_d_s32     = make_pso(dev, lib, @"k_sioq_cpt_i8_decode_2b_stripe32");
        id<MTLComputePipelineState> pso_pop_d_s32     = make_pso(dev, lib, @"k_sioq_pop25_decode_stripe32");
        id<MTLComputePipelineState> pso_hi6_p         = make_pso(dev, lib, @"k_sioq_hi6_prefill");
        id<MTLComputePipelineState> pso_hi6_d         = make_pso(dev, lib, @"k_sioq_hi6_decode");

        // ------------------------------------------------------------------
        // 1. Parity Verification (M=64, N=128, K=512; Wide-FWHT rot_width=512)
        // ------------------------------------------------------------------
        const uint32_t pM = 64u, pN = 128u, pK = 512u;
        float *X = (float *)malloc((size_t)pM * pK * sizeof(float));
        float *signs = (float *)malloc((size_t)pK * sizeof(float));
        float *W = (float *)malloc((size_t)pN * pK * sizeof(float));
        for (size_t i = 0; i < (size_t)pM * pK; ++i) X[i] = next_gauss() * 0.25f;
        for (size_t i = 0; i < (size_t)pN * pK; ++i) W[i] = next_gauss() * 0.05f;
        sioq_gen_signs(0x51090009ULL, pK, signs);

        // 1a. Verify k_sioq_act_rot_hwide_i8_tok vs CPU sioq_rot_hwide_1d
        id<MTLBuffer> b_X = [dev newBufferWithBytes:X length:(size_t)pM * pK * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_S = [dev newBufferWithBytes:signs length:(size_t)pK * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_A = [dev newBufferWithLength:(size_t)pM * pK options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_AS = [dev newBufferWithLength:(size_t)pM * sizeof(float) options:MTLResourceStorageModeShared];
        SioqV09RotArgs ra = {pM, pK, sioq_rot_wide_width(pK), 0u};
        {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_rot];
            [enc setBuffer:b_X offset:0 atIndex:0];
            [enc setBuffer:b_S offset:0 atIndex:1];
            [enc setBuffer:b_A offset:0 atIndex:2];
            [enc setBuffer:b_AS offset:0 atIndex:3];
            [enc setBytes:&ra length:sizeof(ra) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, pM, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
        const int8_t *gpu_ai8 = (const int8_t *)[b_A contents];
        const float *gpu_asc = (const float *)[b_AS contents];
        int rot_max_diff = 0;
        for (uint32_t m = 0u; m < pM; ++m) {
            float row[512];
            for (uint32_t k = 0u; k < pK; ++k) row[k] = X[(size_t)m * pK + k] * signs[k];
            sioq_rot_hwide_1d(row, pK);
            float amax = 0.0f;
            for (uint32_t k = 0u; k < pK; ++k) amax = fmaxf(amax, fabsf(row[k]));
            float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
            for (uint32_t k = 0u; k < pK; ++k) {
                int q_cpu = (int)lrintf(fmaxf(-127.0f, fminf(127.0f, row[k] * inv)));
                int d = abs(q_cpu - (int)gpu_ai8[(size_t)m * pK + k]);
                if (d > rot_max_diff) rot_max_diff = d;
            }
        }
        printf("[PARITY] k_sioq_act_rot_hwide_i8_tok (K=%u, rw=%u): max_i8_diff=%d\n", pK, ra.rot_width, rot_max_diff);
        if (rot_max_diff > 1) return 2;

        // 1b. Verify k_sioq_hi8_prefill_row (0-ULP exact!)
        int8_t *hi8_c = (int8_t *)malloc((size_t)pN * pK);
        uint16_t *hi8_s = (uint16_t *)malloc((size_t)pN * sizeof(uint16_t));
        sioq_hi8_encode(W, pN, pK, SIOQ_SCALE_HI_ROW_F16, SIOQ_ROT_HWIDE, 0x51090009ULL, hi8_c, hi8_s);
        float *C_ref = (float *)malloc((size_t)pM * pN * sizeof(float));
        sioq_hi8_gemm_i8_ref(gpu_ai8, gpu_asc, hi8_c, hi8_s, SIOQ_SCALE_HI_ROW_F16, pM, pN, pK, C_ref);

        id<MTLBuffer> b_W8 = [dev newBufferWithBytes:hi8_c length:(size_t)pN * pK options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_S8 = [dev newBufferWithBytes:hi8_s length:(size_t)pN * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_C  = [dev newBufferWithLength:(size_t)pM * pN * sizeof(float) options:MTLResourceStorageModeShared];
        SioqV09GemmArgs ga = {pM, pN, pK, 8u};
        {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_hi8];
            [enc setBuffer:b_A offset:0 atIndex:0];
            [enc setBuffer:b_AS offset:0 atIndex:1];
            [enc setBuffer:b_W8 offset:0 atIndex:2];
            [enc setBuffer:b_S8 offset:0 atIndex:3];
            [enc setBuffer:b_C offset:0 atIndex:4];
            [enc setBytes:&ga length:sizeof(ga) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((pN + 63u) / 64u, (pM + 63u) / 64u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
        int hi8_mism = 0;
        float hi8_max_err = 0.0f;
        const float *gpu_c = (const float *)[b_C contents];
        for (size_t i = 0; i < (size_t)pM * pN; ++i) {
            if (memcmp(&gpu_c[i], &C_ref[i], sizeof(float)) != 0) {
                if (hi8_mism < 4) fprintf(stderr, "  hi8[%zu]: gpu=%.8g ref=%.8g\n", i, gpu_c[i], C_ref[i]);
                hi8_mism++;
                float d = fabsf(gpu_c[i] - C_ref[i]);
                if (d > hi8_max_err) hi8_max_err = d;
            }
        }
        printf("[PARITY] k_sioq_hi8_prefill_row: %d/%u bit mismatches, max_err=%.3e (0-ULP=%s)\n",
               hi8_mism, pM * pN, hi8_max_err, hi8_mism == 0 ? "PASS" : "FAIL");
        if (hi8_mism != 0) return 3;

        // 1c. Verify k_sioq_hi4_prefill_row (0-ULP exact!)
        uint8_t *hi4_c = (uint8_t *)malloc((size_t)pN * (pK >> 1u));
        size_t hi4_sb = sioq_hi4_scales_bytes(pN, pK, SIOQ_SCALE_HI4_ROW_U4);
        uint8_t *hi4_s = (uint8_t *)malloc(hi4_sb);
        sioq_hi4_encode_packed(W, pN, pK, SIOQ_SCALE_HI4_ROW_U4, SIOQ_ROT_HWIDE, 0x51090009ULL, true, hi4_c, hi4_s);
        sioq_hi4_gemm_i8_ref_packed(gpu_ai8, gpu_asc, hi4_c, hi4_s, SIOQ_SCALE_HI4_ROW_U4, pM, pN, pK, C_ref);
        id<MTLBuffer> b_W4 = [dev newBufferWithBytes:hi4_c length:(size_t)pN * (pK >> 1u) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_S4 = [dev newBufferWithBytes:hi4_s length:hi4_sb options:MTLResourceStorageModeShared];
        {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_hi4];
            [enc setBuffer:b_A offset:0 atIndex:0];
            [enc setBuffer:b_AS offset:0 atIndex:1];
            [enc setBuffer:b_W4 offset:0 atIndex:2];
            [enc setBuffer:b_S4 offset:0 atIndex:3];
            [enc setBuffer:b_C offset:0 atIndex:4];
            [enc setBytes:&ga length:sizeof(ga) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((pN + 63u) / 64u, (pM + 63u) / 64u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
        int hi4_mism = 0;
        for (size_t i = 0; i < (size_t)pM * pN; ++i) {
            if (memcmp(&gpu_c[i], &C_ref[i], sizeof(float)) != 0) hi4_mism++;
        }
        printf("[PARITY] k_sioq_hi4_prefill_row (zero-drain): %d/%u bit mismatches (0-ULP=%s)\n",
               hi4_mism, pM * pN, hi4_mism == 0 ? "PASS" : "FAIL");
        if (hi4_mism != 0) return 4;

        // 1d. Verify k_sioq_pop25_prefill & k_sioq_pop25_decode (0-ULP exact!)
        const uint32_t nb_p = pK >> 7u;
        uint32_t *pop_w = (uint32_t *)malloc((size_t)pN * nb_p * 8u * sizeof(uint32_t));
        uint16_t *pop_s = (uint16_t *)malloc((size_t)pN * sizeof(uint16_t));
        for (size_t i = 0; i < (size_t)pN * nb_p * 8u; ++i) pop_w[i] = (uint32_t)next_u64();
        for (uint32_t n = 0u; n < pN; ++n) pop_s[n] = sioq_f32_to_f16(0.02f + 0.001f * (float)(n & 15u));
        // CPU exact POP25 GEMM reference
        int8_t *pop_i8 = (int8_t *)malloc((size_t)pN * pK);
        for (uint32_t n = 0u; n < pN; ++n) {
            for (uint32_t b = 0u; b < nb_p; ++b) {
                const uint32_t *wd = pop_w + ((size_t)n * nb_p + b) * 8u;
                for (uint32_t ts = 0u; ts < 128u; ++ts) {
                    uint32_t bp = 256u - ((ts + 1u) * 2u);
                    uint32_t wi = bp >> 5u, bo = bp & 31u;
                    uint32_t val = wd[wi] >> bo;
                    if (bo + 16u > 32u) val |= wd[(wi + 1u) & 7u] << (32u - bo);
                    pop_i8[(size_t)n * pK + (b << 7u) + ts] = sioq_pop25_eval_i8((uint16_t)(val & 0xFFFFu));
                }
            }
        }
        sioq_hi8_gemm_i8_ref(gpu_ai8, gpu_asc, pop_i8, pop_s, SIOQ_SCALE_HI_ROW_F16, pM, pN, pK, C_ref);
        id<MTLBuffer> b_PW = [dev newBufferWithBytes:pop_w length:(size_t)pN * nb_p * 8u * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_PS = [dev newBufferWithBytes:pop_s length:(size_t)pN * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_pop_p];
            [enc setBuffer:b_A offset:0 atIndex:0];
            [enc setBuffer:b_AS offset:0 atIndex:1];
            [enc setBuffer:b_PW offset:0 atIndex:2];
            [enc setBuffer:b_PS offset:0 atIndex:3];
            [enc setBuffer:b_C offset:0 atIndex:4];
            [enc setBytes:&ga length:sizeof(ga) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((pN + 63u) / 64u, (pM + 63u) / 64u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
        int pop_p_mism = 0;
        for (size_t i = 0; i < (size_t)pM * pN; ++i) {
            if (memcmp(&gpu_c[i], &C_ref[i], sizeof(float)) != 0) pop_p_mism++;
        }
        id<MTLBuffer> b_Y1 = [dev newBufferWithLength:(size_t)pN * sizeof(float) options:MTLResourceStorageModeShared];
        {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_pop_d];
            [enc setBuffer:b_A offset:0 atIndex:0];
            [enc setBuffer:b_AS offset:0 atIndex:1];
            [enc setBuffer:b_PW offset:0 atIndex:2];
            [enc setBuffer:b_PS offset:0 atIndex:3];
            [enc setBuffer:b_Y1 offset:0 atIndex:4];
            [enc setBytes:&ga length:sizeof(ga) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(pN, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
        int pop_d_mism = 0;
        const float *gpu_y1 = (const float *)[b_Y1 contents];
        for (uint32_t n = 0u; n < pN; ++n) {
            if (memcmp(&gpu_y1[n], &C_ref[n], sizeof(float)) != 0) pop_d_mism++;
        }
        printf("[PARITY] k_sioq_pop25_prefill: %d/%u mismatches, k_sioq_pop25_decode: %d/%u mismatches (0-ULP=%s)\n",
               pop_p_mism, pM * pN, pop_d_mism, pN, (pop_p_mism == 0 && pop_d_mism == 0) ? "PASS" : "FAIL");
        if (pop_p_mism != 0 || pop_d_mism != 0) return 5;

        // 1e. Verify v0.9.3 HSQ4-Unif-G8 (Speed/Both 4b) Prefill + Decode (0-ULP)
        uint8_t *hsq8_c = (uint8_t *)malloc((size_t)pN * (pK >> 1u));
        uint8_t *hsq8_s = (uint8_t *)malloc(sioq_hsq4_scales_bytes(pN, pK, SIOQ_SCALE_HSQ4_ROW_U2_G8));
        sioq_hsq4_encode_packed(W, pN, pK, SIOQ_SCALE_HSQ4_ROW_U2_G8, SIOQ_ROT_H128, 0x51090093ULL, hsq8_c, hsq8_s);
        sioq_hsq4_gemm_i8_ref_packed(gpu_ai8, gpu_asc, hsq8_c, hsq8_s, SIOQ_SCALE_HSQ4_ROW_U2_G8, pM, pN, pK, C_ref);
        id<MTLBuffer> b_H8C = [dev newBufferWithBytes:hsq8_c length:(size_t)pN * (pK >> 1u) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_H8S = [dev newBufferWithBytes:hsq8_s length:sioq_hsq4_scales_bytes(pN, pK, SIOQ_SCALE_HSQ4_ROW_U2_G8) options:MTLResourceStorageModeShared];
        {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_hsq8_p];
            [enc setBuffer:b_A offset:0 atIndex:0];
            [enc setBuffer:b_AS offset:0 atIndex:1];
            [enc setBuffer:b_H8C offset:0 atIndex:2];
            [enc setBuffer:b_H8S offset:0 atIndex:3];
            [enc setBuffer:b_C offset:0 atIndex:4];
            [enc setBytes:&ga length:sizeof(ga) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((pN + 63u) / 64u, (pM + 63u) / 64u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }
        int hsq8_p_mism = 0;
        for (size_t i = 0; i < (size_t)pM * pN; ++i)
            if (memcmp(&gpu_c[i], &C_ref[i], sizeof(float)) != 0) hsq8_p_mism++;
        {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_hsq8_d];
            [enc setBuffer:b_A offset:0 atIndex:0];
            [enc setBuffer:b_AS offset:0 atIndex:1];
            [enc setBuffer:b_H8C offset:0 atIndex:2];
            [enc setBuffer:b_H8S offset:0 atIndex:3];
            [enc setBuffer:b_Y1 offset:0 atIndex:4];
            [enc setBytes:&ga length:sizeof(ga) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(pN, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }
        int hsq8_d_mism = 0;
        for (uint32_t n = 0u; n < pN; ++n)
            if (memcmp(&gpu_y1[n], &C_ref[n], sizeof(float)) != 0) hsq8_d_mism++;
        printf("[PARITY] k_sioq_hsq4_unif_g8_prefill: %d/%u, decode: %d/%u (0-ULP=%s)\n",
               hsq8_p_mism, pM * pN, hsq8_d_mism, pN, (hsq8_p_mism == 0 && hsq8_d_mism == 0) ? "PASS" : "FAIL");
        if (hsq8_p_mism != 0 || hsq8_d_mism != 0) return 6;

        // 1f. Verify v0.9.3 HSQ4-Gauss-G16-U4 (Quality 4b) Prefill (0-ULP)
        uint8_t *hsq16_c = (uint8_t *)malloc((size_t)pN * (pK >> 1u));
        uint8_t *hsq16_s = (uint8_t *)malloc(sioq_hsq4_scales_bytes(pN, pK, SIOQ_SCALE_HSQ4_ROW_U4_G16));
        sioq_hsq4_encode_packed(W, pN, pK, SIOQ_SCALE_HSQ4_ROW_U4_G16, SIOQ_ROT_H128, 0x51090093ULL, hsq16_c, hsq16_s);
        sioq_hsq4_gemm_i8_ref_packed(gpu_ai8, gpu_asc, hsq16_c, hsq16_s, SIOQ_SCALE_HSQ4_ROW_U4_G16, pM, pN, pK, C_ref);
        id<MTLBuffer> b_H16C = [dev newBufferWithBytes:hsq16_c length:(size_t)pN * (pK >> 1u) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_H16S = [dev newBufferWithBytes:hsq16_s length:sioq_hsq4_scales_bytes(pN, pK, SIOQ_SCALE_HSQ4_ROW_U4_G16) options:MTLResourceStorageModeShared];
        {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_hsq16_p];
            [enc setBuffer:b_A offset:0 atIndex:0];
            [enc setBuffer:b_AS offset:0 atIndex:1];
            [enc setBuffer:b_H16C offset:0 atIndex:2];
            [enc setBuffer:b_H16S offset:0 atIndex:3];
            [enc setBuffer:b_C offset:0 atIndex:4];
            [enc setBytes:&ga length:sizeof(ga) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((pN + 63u) / 64u, (pM + 63u) / 64u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }
        int hsq16_mism = 0;
        for (size_t i = 0; i < (size_t)pM * pN; ++i)
            if (memcmp(&gpu_c[i], &C_ref[i], sizeof(float)) != 0) hsq16_mism++;
        printf("[PARITY] k_sioq_hsq4_g16_prefill: %d/%u (0-ULP=%s)\n",
               hsq16_mism, pM * pN, (hsq16_mism == 0) ? "PASS" : "FAIL");
        if (hsq16_mism != 0) return 7;

        // 1g. Verify v0.9.3 CPT-I8 (2.0b) Prefill + Decode AND CPT-I8 + RM(1,3) (2.5b) Prefill (0-ULP)
        int8_t *cpt_i8 = (int8_t *)malloc((size_t)pN * pK);
        for (uint32_t n = 0u; n < pN; ++n) {
            for (uint32_t b = 0u; b < nb_p; ++b) {
                const uint32_t *wd = pop_w + ((size_t)n * nb_p + b) * 8u;
                for (uint32_t ts = 0u; ts < 128u; ++ts) {
                    uint32_t bp = 256u - ((ts + 1u) * 2u);
                    uint32_t wi = bp >> 5u, bo = bp & 31u;
                    uint32_t val = wd[wi] >> bo;
                    if (bo + 16u > 32u) val |= wd[(wi + 1u) & 7u] << (32u - bo);
                    cpt_i8[(size_t)n * pK + (b << 7u) + ts] = sioq_cpt_eval_i8((uint16_t)(val & 0xFFFFu));
                }
            }
        }
        sioq_hi8_gemm_i8_ref(gpu_ai8, gpu_asc, cpt_i8, pop_s, SIOQ_SCALE_HI_ROW_F16, pM, pN, pK, C_ref);
        {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_cpt_p];
            [enc setBuffer:b_A offset:0 atIndex:0];
            [enc setBuffer:b_AS offset:0 atIndex:1];
            [enc setBuffer:b_PW offset:0 atIndex:2];
            [enc setBuffer:b_PS offset:0 atIndex:3];
            [enc setBuffer:b_C offset:0 atIndex:4];
            [enc setBytes:&ga length:sizeof(ga) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((pN + 63u) / 64u, (pM + 63u) / 64u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }
        int cpt_p_mism = 0;
        for (size_t i = 0; i < (size_t)pM * pN; ++i)
            if (memcmp(&gpu_c[i], &C_ref[i], sizeof(float)) != 0) cpt_p_mism++;
        {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_cpt_d];
            [enc setBuffer:b_A offset:0 atIndex:0];
            [enc setBuffer:b_AS offset:0 atIndex:1];
            [enc setBuffer:b_PW offset:0 atIndex:2];
            [enc setBuffer:b_PS offset:0 atIndex:3];
            [enc setBuffer:b_Y1 offset:0 atIndex:4];
            [enc setBytes:&ga length:sizeof(ga) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(pN, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }
        int cpt_d_mism = 0;
        for (uint32_t n = 0u; n < pN; ++n)
            if (memcmp(&gpu_y1[n], &C_ref[n], sizeof(float)) != 0) cpt_d_mism++;
        printf("[PARITY] k_sioq_cpt_i8_prefill_2b: %d/%u, decode: %d/%u (0-ULP=%s)\n",
               cpt_p_mism, pM * pN, cpt_d_mism, pN, (cpt_p_mism == 0 && cpt_d_mism == 0) ? "PASS" : "FAIL");
        if (cpt_p_mism != 0 || cpt_d_mism != 0) return 8;

        // 1h. Verify CPT-I8 + RM(1,3) fused 2.50 bpw (0-ULP)
        uint8_t *rm_nib = (uint8_t *)malloc((size_t)pN * (pK >> 4u));
        int8_t  *rm_del = (int8_t *)malloc((size_t)pN);
        for (size_t i = 0; i < (size_t)pN * (pK >> 4u); ++i) rm_nib[i] = (uint8_t)(next_u64() & 0xFFu);
        for (uint32_t n = 0u; n < pN; ++n) rm_del[n] = (int8_t)(3 + (n & 7u));
        sioq_rm13_apply_plane_i8(rm_nib, rm_del, pN, pK, cpt_i8);
        sioq_hi8_gemm_i8_ref(gpu_ai8, gpu_asc, cpt_i8, pop_s, SIOQ_SCALE_HI_ROW_F16, pM, pN, pK, C_ref);
        id<MTLBuffer> b_RMN = [dev newBufferWithBytes:rm_nib length:(size_t)pN * (pK >> 4u) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_RMD = [dev newBufferWithBytes:rm_del length:(size_t)pN options:MTLResourceStorageModeShared];
        {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_rm13_p];
            [enc setBuffer:b_A offset:0 atIndex:0];
            [enc setBuffer:b_AS offset:0 atIndex:1];
            [enc setBuffer:b_PW offset:0 atIndex:2];
            [enc setBuffer:b_PS offset:0 atIndex:3];
            [enc setBuffer:b_C offset:0 atIndex:4];
            [enc setBytes:&ga length:sizeof(ga) atIndex:5];
            [enc setBuffer:b_RMN offset:0 atIndex:6];
            [enc setBuffer:b_RMD offset:0 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((pN + 63u) / 64u, (pM + 63u) / 64u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }
        int rm13_mism = 0;
        for (size_t i = 0; i < (size_t)pM * pN; ++i)
            if (memcmp(&gpu_c[i], &C_ref[i], sizeof(float)) != 0) rm13_mism++;
        printf("[PARITY] k_sioq_cpt_i8_rm13_prefill_2p5b: %d/%u (0-ULP=%s)\n",
               rm13_mism, pM * pN, (rm13_mism == 0) ? "PASS" : "FAIL");
        if (rm13_mism != 0) return 9;

        // 1i. Verify PRQ-I8 (Speed 2.0b) Prefill + Decode (0-ULP)
        uint16_t *prq_seeds = (uint16_t *)malloc((size_t)pN * (pK >> 3u) * sizeof(uint16_t));
        uint16_t *prq_s = (uint16_t *)malloc((size_t)pN * sizeof(uint16_t));
        sioq_prq_encode_i8(W, pN, pK, SIOQ_ROT_H128, 0x51090093ULL, 512u, prq_seeds, prq_s);
        sioq_prq_gemm_i8_ref(gpu_ai8, gpu_asc, prq_seeds, prq_s, pM, pN, pK, C_ref);
        id<MTLBuffer> b_PRQW = [dev newBufferWithBytes:prq_seeds length:(size_t)pN * (pK >> 3u) * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_PRQS = [dev newBufferWithBytes:prq_s length:(size_t)pN * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_prq_p];
            [enc setBuffer:b_A offset:0 atIndex:0];
            [enc setBuffer:b_AS offset:0 atIndex:1];
            [enc setBuffer:b_PRQW offset:0 atIndex:2];
            [enc setBuffer:b_PRQS offset:0 atIndex:3];
            [enc setBuffer:b_C offset:0 atIndex:4];
            [enc setBytes:&ga length:sizeof(ga) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((pN + 63u) / 64u, (pM + 63u) / 64u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }
        int prq_p_mism = 0;
        for (size_t i = 0; i < (size_t)pM * pN; ++i)
            if (memcmp(&gpu_c[i], &C_ref[i], sizeof(float)) != 0) prq_p_mism++;
        {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_prq_d];
            [enc setBuffer:b_A offset:0 atIndex:0];
            [enc setBuffer:b_AS offset:0 atIndex:1];
            [enc setBuffer:b_PRQW offset:0 atIndex:2];
            [enc setBuffer:b_PRQS offset:0 atIndex:3];
            [enc setBuffer:b_Y1 offset:0 atIndex:4];
            [enc setBytes:&ga length:sizeof(ga) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(pN, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }
        int prq_d_mism = 0;
        for (uint32_t n = 0u; n < pN; ++n)
            if (memcmp(&gpu_y1[n], &C_ref[n], sizeof(float)) != 0) prq_d_mism++;
        printf("[PARITY] k_sioq_prq_i8_prefill_2b: %d/%u, decode: %d/%u (0-ULP=%s)\n",
               prq_p_mism, pM * pN, prq_d_mism, pN, (prq_p_mism == 0 && prq_d_mism == 0) ? "PASS" : "FAIL");
        if (prq_p_mism != 0 || prq_d_mism != 0) return 10;

        // 1j. Verify v0.9.5 SIOQ_ACT_I8_BLK128 + HI8/HSQ4/CPT-G128 Direct-NAX Prefill (0-ULP exact!)
        {
            const uint32_t nb_b = pK >> 7u;
            // Inject zero block and tiny block in X_b128 to stress edge cases
            float *X_b = (float *)malloc((size_t)pM * pK * sizeof(float));
            memcpy(X_b, X, (size_t)pM * pK * sizeof(float));
            for (uint32_t j = 0u; j < 128u; ++j) X_b[1u * pK + 128u + j] = 0.0f;
            for (uint32_t j = 0u; j < 128u; ++j) X_b[2u * pK + 256u + j] *= 1e-18f;
            id<MTLBuffer> b_Xb   = [dev newBufferWithBytes:X_b length:(size_t)pM * pK * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_Ab   = [dev newBufferWithLength:(size_t)pM * pK options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_ASb  = [dev newBufferWithLength:(size_t)pM * nb_b * sizeof(float) options:MTLResourceStorageModeShared];
            SioqV09RotArgs ra_b  = {pM, pK, 128u, 0u};
            {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso_rot_b128];
                [enc setBuffer:b_Xb offset:0 atIndex:0];
                [enc setBuffer:b_S offset:0 atIndex:1];
                [enc setBuffer:b_Ab offset:0 atIndex:2];
                [enc setBuffer:b_ASb offset:0 atIndex:3];
                [enc setBytes:&ra_b length:sizeof(ra_b) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(1, pM, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            int8_t *cpu_ab = (int8_t *)malloc((size_t)pM * pK);
            float *cpu_asb = (float *)malloc((size_t)pM * nb_b * sizeof(float));
            sioq_act_quant_rot_i8_blk128(X_b, pM, pK, SIOQ_ROT_H128, 0x51090009ULL, cpu_ab, cpu_asb);
            const int8_t *gpu_ab = (const int8_t *)[b_Ab contents];
            const float *gpu_asb = (const float *)[b_ASb contents];
            int b128_rot_diff = 0;
            for (size_t i = 0; i < (size_t)pM * pK; ++i) {
                int d = abs((int)cpu_ab[i] - (int)gpu_ab[i]);
                if (d > b128_rot_diff) b128_rot_diff = d;
            }
            printf("[PARITY] k_sioq_act_rot_hwide_i8_blk128 (H128 + zero/tiny): max_i8_diff=%d\n", b128_rot_diff);
            if (b128_rot_diff > 1) return 11;

            // HI8 blk128 parity (0-ULP vs sioq_gemm_i8_blk128_ref)
            float *hi8_sf32 = (float *)malloc((size_t)pN * sizeof(float));
            for (uint32_t n = 0u; n < pN; ++n) hi8_sf32[n] = sioq_f16_to_f32(hi8_s[n]);
            sioq_gemm_i8_blk128_ref(gpu_ab, gpu_asb, hi8_c, hi8_sf32, false, pM, pN, pK, C_ref);
            SioqV09GemmArgs ga_b0 = {pM, pN, pK, 0u};
            {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso_hi8_b128];
                [enc setBuffer:b_Ab offset:0 atIndex:0];
                [enc setBuffer:b_ASb offset:0 atIndex:1];
                [enc setBuffer:b_W8 offset:0 atIndex:2];
                [enc setBuffer:b_S8 offset:0 atIndex:3];
                [enc setBuffer:b_C offset:0 atIndex:4];
                [enc setBytes:&ga_b0 length:sizeof(ga_b0) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((pN + 63u) / 64u, (pM + 63u) / 64u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            int hi8_b_mism = 0;
            for (size_t i = 0; i < (size_t)pM * pN; ++i) {
                if (memcmp(&gpu_c[i], &C_ref[i], sizeof(float)) != 0) hi8_b_mism++;
            }
            printf("[PARITY] k_sioq_hi8_prefill_blk128: %d/%u bit mismatches (0-ULP=%s)\n",
                   hi8_b_mism, pM * pN, hi8_b_mism == 0 ? "PASS" : "FAIL");
            if (hi8_b_mism != 0) return 12;

            // HI8 blk128 c16 parity (0-ULP, grid M/32)
            {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso_hi8_b128_c16];
                [enc setBuffer:b_Ab offset:0 atIndex:0];
                [enc setBuffer:b_ASb offset:0 atIndex:1];
                [enc setBuffer:b_W8 offset:0 atIndex:2];
                [enc setBuffer:b_S8 offset:0 atIndex:3];
                [enc setBuffer:b_C offset:0 atIndex:4];
                [enc setBytes:&ga_b0 length:sizeof(ga_b0) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((pN + 63u) / 64u, (pM + 63u) / 64u, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            int hi8_c16_mism = 0;
            for (size_t i = 0; i < (size_t)pM * pN; ++i) {
                if (memcmp(&gpu_c[i], &C_ref[i], sizeof(float)) != 0) hi8_c16_mism++;
            }
            printf("[PARITY] k_sioq_hi8_prefill_blk128_c16: %d/%u bit mismatches (0-ULP=%s)\n",
                   hi8_c16_mism, pM * pN, hi8_c16_mism == 0 ? "PASS" : "FAIL");
            if (hi8_c16_mism != 0) return 15;

            // HSQ4-Unif-G8 blk128 parity (0-ULP)
            int8_t *hsq8_w = (int8_t *)malloc((size_t)pN * pK);
            float *hsq8_sf32 = (float *)malloc((size_t)pN * sizeof(float));
            const uint16_t *hsq8_sup = (const uint16_t *)hsq8_s;
            const uint8_t *hsq8_sub = hsq8_s + (size_t)pN * 2u;
            for (uint32_t n = 0u; n < pN; ++n) {
                hsq8_sf32[n] = sioq_f16_to_f32(hsq8_sup[n]);
                for (uint32_t g = 0u; g < (pK >> 3u); ++g) {
                    uint8_t cg = (hsq8_sub[(size_t)n * (pK >> 5u) + (g >> 2u)] >> ((g & 3u) * 2u)) & 3u;
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        uint32_t cidx = g * 8u + j;
                        uint8_t by = hsq8_c[(size_t)n * (pK >> 1u) + (cidx >> 1u)];
                        uint8_t q4 = (cidx & 1u) ? (by >> 4u) : (by & 0x0Fu);
                        hsq8_w[(size_t)n * pK + cidx] = sioq_hsq4_unif_g8_to_i8(q4, cg);
                    }
                }
            }
            sioq_gemm_i8_blk128_ref(gpu_ab, gpu_asb, hsq8_w, hsq8_sf32, false, pM, pN, pK, C_ref);
            {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso_hsq8_b128];
                [enc setBuffer:b_Ab offset:0 atIndex:0];
                [enc setBuffer:b_ASb offset:0 atIndex:1];
                [enc setBuffer:b_H8C offset:0 atIndex:2];
                [enc setBuffer:b_H8S offset:0 atIndex:3];
                [enc setBuffer:b_C offset:0 atIndex:4];
                [enc setBytes:&ga_b0 length:sizeof(ga_b0) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((pN + 63u) / 64u, (pM + 63u) / 64u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            int hsq8_b_mism = 0;
            for (size_t i = 0; i < (size_t)pM * pN; ++i) {
                if (memcmp(&gpu_c[i], &C_ref[i], sizeof(float)) != 0) hsq8_b_mism++;
            }
            printf("[PARITY] k_sioq_hsq4_unif_g8_prefill_blk128: %d/%u bit mismatches (0-ULP=%s)\n",
                   hsq8_b_mism, pM * pN, hsq8_b_mism == 0 ? "PASS" : "FAIL");
            if (hsq8_b_mism != 0) return 13;

            // HSQ4-Unif-G8 blk128 c16 parity (0-ULP, grid M/32)
            {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso_hsq8_b128_c16];
                [enc setBuffer:b_Ab offset:0 atIndex:0];
                [enc setBuffer:b_ASb offset:0 atIndex:1];
                [enc setBuffer:b_H8C offset:0 atIndex:2];
                [enc setBuffer:b_H8S offset:0 atIndex:3];
                [enc setBuffer:b_C offset:0 atIndex:4];
                [enc setBytes:&ga_b0 length:sizeof(ga_b0) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((pN + 63u) / 64u, (pM + 63u) / 64u, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            int hsq8_c16_mism = 0;
            for (size_t i = 0; i < (size_t)pM * pN; ++i) {
                if (memcmp(&gpu_c[i], &C_ref[i], sizeof(float)) != 0) hsq8_c16_mism++;
            }
            printf("[PARITY] k_sioq_hsq4_unif_g8_prefill_blk128_c16: %d/%u bit mismatches (0-ULP=%s)\n",
                   hsq8_c16_mism, pM * pN, hsq8_c16_mism == 0 ? "PASS" : "FAIL");
            if (hsq8_c16_mism != 0) return 16;

            // CPT-I8 blk128 parity for BOTH ROW_U4_G128 (pad=0) and G128_F16 (pad=1) (0-ULP!)
            // Note: cpt_i8 was mutated in-place by step 1h (RM13), so reconstruct clean CPT-I8 weights from pop_w
            int8_t *cpt_clean = (int8_t *)malloc((size_t)pN * pK);
            for (uint32_t n = 0u; n < pN; ++n) {
                for (uint32_t b = 0u; b < nb_b; ++b) {
                    const uint32_t *wd = pop_w + ((size_t)n * nb_b + b) * 8u;
                    for (uint32_t ts = 0u; ts < 128u; ++ts) {
                        uint32_t bp = 256u - ((ts + 1u) * 2u);
                        uint32_t wi = bp >> 5u, bo = bp & 31u;
                        uint32_t val = wd[wi] >> bo;
                        if (bo + 16u > 32u) val |= wd[(wi + 1u) & 7u] << (32u - bo);
                        cpt_clean[(size_t)n * pK + (b << 7u) + ts] = sioq_cpt_eval_i8((uint16_t)(val & 0xFFFFu));
                    }
                }
            }
            const uint32_t sub_rb = (nb_b + 1u) >> 1u;
            uint8_t *cpt_u4_sc = (uint8_t *)malloc((size_t)pN * 2u + (size_t)pN * sub_rb);
            uint16_t *cpt_f16_sc = (uint16_t *)malloc((size_t)pN * nb_b * sizeof(uint16_t));
            float *cpt_u4_f32 = (float *)malloc((size_t)pN * nb_b * sizeof(float));
            float *cpt_f16_f32 = (float *)malloc((size_t)pN * nb_b * sizeof(float));
            uint16_t *u4_sup = (uint16_t *)cpt_u4_sc;
            uint8_t *u4_sub = cpt_u4_sc + (size_t)pN * 2u;
            for (uint32_t n = 0u; n < pN; ++n) {
                u4_sup[n] = sioq_f32_to_f16(0.03f + 0.002f * (float)(n & 7u));
                float sup = sioq_f16_to_f32(u4_sup[n]);
                for (uint32_t sb = 0u; sb < sub_rb; ++sb) u4_sub[(size_t)n * sub_rb + sb] = 0u;
                for (uint32_t kb = 0u; kb < nb_b; ++kb) {
                    uint8_t nib = (uint8_t)((n * 3u + kb * 5u) & 0x0Fu);
                    if (kb & 1u) u4_sub[(size_t)n * sub_rb + (kb >> 1u)] |= (uint8_t)(nib << 4u);
                    else         u4_sub[(size_t)n * sub_rb + (kb >> 1u)] |= nib;
                    cpt_u4_f32[(size_t)n * nb_b + kb] = sup * ((float)(nib + 1u) * 0.0625f);
                    cpt_f16_sc[(size_t)n * nb_b + kb] = sioq_f32_to_f16(0.01f + 0.005f * (float)((n + kb) & 7u));
                    cpt_f16_f32[(size_t)n * nb_b + kb] = sioq_f16_to_f32(cpt_f16_sc[(size_t)n * nb_b + kb]);
                }
            }
            id<MTLBuffer> b_CU4  = [dev newBufferWithBytes:cpt_u4_sc length:(size_t)pN * 2u + (size_t)pN * sub_rb options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_CF16 = [dev newBufferWithBytes:cpt_f16_sc length:(size_t)pN * nb_b * sizeof(uint16_t) options:MTLResourceStorageModeShared];

            // ROW_U4_G128 (pad=0)
            sioq_gemm_i8_blk128_ref(gpu_ab, gpu_asb, cpt_clean, cpt_u4_f32, true, pM, pN, pK, C_ref);
            {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso_cpt_b128];
                [enc setBuffer:b_Ab offset:0 atIndex:0];
                [enc setBuffer:b_ASb offset:0 atIndex:1];
                [enc setBuffer:b_PW offset:0 atIndex:2];
                [enc setBuffer:b_CU4 offset:0 atIndex:3];
                [enc setBuffer:b_C offset:0 atIndex:4];
                [enc setBytes:&ga_b0 length:sizeof(ga_b0) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((pN + 63u) / 64u, (pM + 63u) / 64u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            int cpt_u4_mism = 0;
            for (size_t i = 0; i < (size_t)pM * pN; ++i) {
                if (memcmp(&gpu_c[i], &C_ref[i], sizeof(float)) != 0) cpt_u4_mism++;
            }

            // G128_F16 (pad=1)
            sioq_gemm_i8_blk128_ref(gpu_ab, gpu_asb, cpt_clean, cpt_f16_f32, true, pM, pN, pK, C_ref);
            SioqV09GemmArgs ga_b1 = {pM, pN, pK, 1u};
            {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso_cpt_b128];
                [enc setBuffer:b_Ab offset:0 atIndex:0];
                [enc setBuffer:b_ASb offset:0 atIndex:1];
                [enc setBuffer:b_PW offset:0 atIndex:2];
                [enc setBuffer:b_CF16 offset:0 atIndex:3];
                [enc setBuffer:b_C offset:0 atIndex:4];
                [enc setBytes:&ga_b1 length:sizeof(ga_b1) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((pN + 63u) / 64u, (pM + 63u) / 64u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            int cpt_f16_mism = 0;
            for (size_t i = 0; i < (size_t)pM * pN; ++i) {
                if (memcmp(&gpu_c[i], &C_ref[i], sizeof(float)) != 0) cpt_f16_mism++;
            }
            printf("[PARITY] k_sioq_cpt_i8_prefill_2b_blk128: ROW_U4_G128=%d/%u, G128_F16=%d/%u (0-ULP=%s)\n",
                   cpt_u4_mism, pM * pN, cpt_f16_mism, pM * pN,
                   (cpt_u4_mism == 0 && cpt_f16_mism == 0) ? "PASS" : "FAIL");
            free(X_b); free(cpu_ab); free(cpu_asb); free(hi8_sf32); free(hsq8_w); free(hsq8_sf32);
            free(cpt_clean); free(cpt_u4_sc); free(cpt_f16_sc); free(cpt_u4_f32); free(cpt_f16_f32);
            if (cpt_u4_mism != 0 || cpt_f16_mism != 0) return 14;
        }

        // 1k. Verify v0.9.6 32-row stripe-major coalesced CPT-I8 & POP25 decode (0-ULP)
        {
            const uint32_t nb_s = pK >> 7u;
            const uint32_t n_sg = pN >> 5u;
            uint32_t *w_striped = (uint32_t *)malloc((size_t)n_sg * nb_s * 256u * sizeof(uint32_t));
            uint32_t lane_words[32u * 8u];
            for (uint32_t sgr = 0u; sgr < n_sg; ++sgr) {
                for (uint32_t kb = 0u; kb < nb_s; ++kb) {
                    for (uint32_t l = 0u; l < 32u; ++l) {
                        memcpy(lane_words + l * 8u, pop_w + ((size_t)(sgr * 32u + l) * nb_s + kb) * 8u, 8u * sizeof(uint32_t));
                    }
                    sioq_stripe_pack_32x128(lane_words, SIOQ_RATE_200, w_striped + ((size_t)sgr * nb_s + kb) * 256u);
                }
            }
            id<MTLBuffer> b_PWS = [dev newBufferWithBytes:w_striped length:(size_t)n_sg * nb_s * 256u * sizeof(uint32_t) options:MTLResourceStorageModeShared];

            // POP25 stripe32 parity
            sioq_hi8_gemm_i8_ref(gpu_ai8, gpu_asc, pop_i8, pop_s, SIOQ_SCALE_HI_ROW_F16, pM, pN, pK, C_ref);
            {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso_pop_d_s32];
                [enc setBuffer:b_A offset:0 atIndex:0];
                [enc setBuffer:b_AS offset:0 atIndex:1];
                [enc setBuffer:b_PWS offset:0 atIndex:2];
                [enc setBuffer:b_PS offset:0 atIndex:3];
                [enc setBuffer:b_Y1 offset:0 atIndex:4];
                [enc setBytes:&ga length:sizeof(ga) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(n_sg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            int pop_s32_mism = 0;
            for (uint32_t n = 0u; n < pN; ++n)
                if (memcmp(&gpu_y1[n], &C_ref[n], sizeof(float)) != 0) pop_s32_mism++;

            // CPT-I8 stripe32 parity (reconstruct clean CPT-I8 ref)
            int8_t *cpt_ref_w = (int8_t *)malloc((size_t)pN * pK);
            for (uint32_t n = 0u; n < pN; ++n) {
                for (uint32_t b = 0u; b < nb_s; ++b) {
                    const uint32_t *wd = pop_w + ((size_t)n * nb_s + b) * 8u;
                    for (uint32_t ts = 0u; ts < 128u; ++ts) {
                        uint32_t bp = 256u - ((ts + 1u) * 2u);
                        uint32_t wi = bp >> 5u, bo = bp & 31u;
                        uint32_t val = wd[wi] >> bo;
                        if (bo + 16u > 32u) val |= wd[(wi + 1u) & 7u] << (32u - bo);
                        cpt_ref_w[(size_t)n * pK + (b << 7u) + ts] = sioq_cpt_eval_i8((uint16_t)(val & 0xFFFFu));
                    }
                }
            }
            sioq_hi8_gemm_i8_ref(gpu_ai8, gpu_asc, cpt_ref_w, pop_s, SIOQ_SCALE_HI_ROW_F16, pM, pN, pK, C_ref);
            {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso_cpt_d_s32];
                [enc setBuffer:b_A offset:0 atIndex:0];
                [enc setBuffer:b_AS offset:0 atIndex:1];
                [enc setBuffer:b_PWS offset:0 atIndex:2];
                [enc setBuffer:b_PS offset:0 atIndex:3];
                [enc setBuffer:b_Y1 offset:0 atIndex:4];
                [enc setBytes:&ga length:sizeof(ga) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(n_sg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            int cpt_s32_mism = 0;
            for (uint32_t n = 0u; n < pN; ++n)
                if (memcmp(&gpu_y1[n], &C_ref[n], sizeof(float)) != 0) cpt_s32_mism++;
            printf("[PARITY] stripe32 decode (0 tg_lut, 0 simd_sum): POP25=%d/%u, CPT-I8=%d/%u (0-ULP=%s)\n",
                   pop_s32_mism, pN, cpt_s32_mism, pN, (pop_s32_mism == 0 && cpt_s32_mism == 0) ? "PASS" : "FAIL");
            free(w_striped); free(cpt_ref_w);
            if (pop_s32_mism != 0 || cpt_s32_mism != 0) return 17;
        }

        // 1l. Verify v0.9.6 Row-Planar HI6 (ROW & G128) Direct-NAX Prefill + Decode (0-ULP)
        {
            const size_t hi6_cb = (size_t)pN * ((size_t)pK * 3u / 4u);
            uint8_t *hi6_c = (uint8_t *)malloc(hi6_cb);
            uint16_t *hi6_s = (uint16_t *)malloc((size_t)pN * (pK >> 7u) * sizeof(uint16_t));
            int hi6_m[4] = {0, 0, 0, 0};
            for (int mode = 0; mode < 2; ++mode) {
                sioq_scale_mode_t sm = mode ? SIOQ_SCALE_HI_G128_F16 : SIOQ_SCALE_HI_ROW_F16;
                sioq_hi6_encode(W, pN, pK, sm, SIOQ_ROT_HWIDE, 0x51090009ULL, hi6_c, hi6_s);
                sioq_hi6_gemm_i8_ref(gpu_ai8, gpu_asc, hi6_c, hi6_s, sm, pM, pN, pK, C_ref);
                id<MTLBuffer> b_W6 = [dev newBufferWithBytes:hi6_c length:hi6_cb options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_S6 = [dev newBufferWithBytes:hi6_s length:(size_t)pN * (mode ? (pK >> 7u) : 1u) * sizeof(uint16_t) options:MTLResourceStorageModeShared];
                SioqV09GemmArgs ga6 = {pM, pN, pK, (uint32_t)mode};
                {
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso_hi6_p];
                    [enc setBuffer:b_A offset:0 atIndex:0];
                    [enc setBuffer:b_AS offset:0 atIndex:1];
                    [enc setBuffer:b_W6 offset:0 atIndex:2];
                    [enc setBuffer:b_S6 offset:0 atIndex:3];
                    [enc setBuffer:b_C offset:0 atIndex:4];
                    [enc setBytes:&ga6 length:sizeof(ga6) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((pN + 63u) / 64u, (pM + 63u) / 64u, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                }
                for (size_t i = 0; i < (size_t)pM * pN; ++i)
                    if (memcmp(&gpu_c[i], &C_ref[i], sizeof(float)) != 0) hi6_m[mode * 2 + 0]++;
                {
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso_hi6_d];
                    [enc setBuffer:b_A offset:0 atIndex:0];
                    [enc setBuffer:b_AS offset:0 atIndex:1];
                    [enc setBuffer:b_W6 offset:0 atIndex:2];
                    [enc setBuffer:b_S6 offset:0 atIndex:3];
                    [enc setBuffer:b_Y1 offset:0 atIndex:4];
                    [enc setBytes:&ga6 length:sizeof(ga6) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((pN + 3u) / 4u, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                }
                for (uint32_t n = 0u; n < pN; ++n)
                    if (memcmp(&gpu_y1[n], &C_ref[n], sizeof(float)) != 0) hi6_m[mode * 2 + 1]++;
            }
            printf("[PARITY] k_sioq_hi6 (v0.9.6): ROW_P=%d/%u ROW_D=%d/%u G128_P=%d/%u G128_D=%d/%u (0-ULP=%s)\n",
                   hi6_m[0], pM * pN, hi6_m[1], pN, hi6_m[2], pM * pN, hi6_m[3], pN,
                   (hi6_m[0] == 0 && hi6_m[1] == 0 && hi6_m[2] == 0 && hi6_m[3] == 0) ? "PASS" : "FAIL");
            free(hi6_c); free(hi6_s);
            if (hi6_m[0] || hi6_m[1] || hi6_m[2] || hi6_m[3]) return 18;
        }

        // ------------------------------------------------------------------
        // 2. Throughput Benchmark (M=512, N=4096, K=4096 prefill; M=1 decode)
        // ------------------------------------------------------------------
        const uint32_t bM = 512u, bN = 4096u, bK = 4096u;
        const double ops = 2.0 * (double)bM * (double)bN * (double)bK;
        id<MTLBuffer> bb_A    = [dev newBufferWithLength:(size_t)bM * bK options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb_AS   = [dev newBufferWithLength:(size_t)bM * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb_W8   = [dev newBufferWithLength:(size_t)bN * bK options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb_W6   = [dev newBufferWithLength:(size_t)bN * ((size_t)bK * 3u / 4u) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb_S8   = [dev newBufferWithLength:(size_t)bN * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb_W4   = [dev newBufferWithLength:(size_t)bN * (bK >> 1u) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb_S4   = [dev newBufferWithLength:sioq_hi4_scales_bytes(bN, bK, SIOQ_SCALE_HI4_ROW_U4) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb_PW   = [dev newBufferWithLength:(size_t)bN * (bK >> 7u) * 8u * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb_PRQ  = [dev newBufferWithLength:(size_t)bN * (bK >> 3u) * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb_RMN  = [dev newBufferWithLength:(size_t)bN * (bK >> 4u) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb_RMD  = [dev newBufferWithLength:(size_t)bN options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb_C    = [dev newBufferWithLength:(size_t)bM * bN * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb_Y1   = [dev newBufferWithLength:(size_t)bN * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb_ASb  = [dev newBufferWithLength:(size_t)bM * (bK >> 7u) * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb_CU4  = [dev newBufferWithLength:(size_t)bN * 2u + (size_t)bN * (((bK >> 7u) + 1u) >> 1u) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb_CF16 = [dev newBufferWithLength:(size_t)bN * (bK >> 7u) * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        SioqV09GemmArgs bga = {bM, bN, bK, 8u};
        SioqV09GemmArgs bga_b0 = {bM, bN, bK, 0u};
        SioqV09GemmArgs bga_b1 = {bM, bN, bK, 1u};

        const int warmup = 3, iters = 15;
        id<MTLComputePipelineState> psos[18] = {
            pso_hi8, pso_hi4, pso_hsq8_p, pso_hsq16_p, pso_pop_p, pso_cpt_p, pso_rm13_p, pso_prq_p,
            pso_hi8_b128, pso_hsq8_b128, pso_cpt_b128, pso_cpt_b128,
            pso_hi8_b128_c16, pso_hi8_b128_c16, pso_hsq8_b128_c16, pso_hi8_b512_c16,
            pso_hi6_p, pso_hi6_p
        };
        id<MTLBuffer> asb[18] = {
            bb_AS, bb_AS, bb_AS, bb_AS, bb_AS, bb_AS, bb_AS, bb_AS,
            bb_ASb, bb_ASb, bb_ASb, bb_ASb,
            bb_ASb, bb_ASb, bb_ASb, bb_ASb,
            bb_AS, bb_AS
        };
        id<MTLBuffer> wb[18] = {
            bb_W8, bb_W4, bb_W4, bb_W4, bb_PW, bb_PW, bb_PW, bb_PRQ,
            bb_W8, bb_W4, bb_PW, bb_PW,
            bb_W8, bb_W8, bb_W4, bb_W8,
            bb_W6, bb_W6
        };
        id<MTLBuffer> sb[18] = {
            bb_S8, bb_S4, bb_S4, bb_S4, bb_S8, bb_S8, bb_S8, bb_S8,
            bb_S8, bb_S4, bb_CU4, bb_CF16,
            bb_S8, bb_CF16, bb_S4, bb_S8,
            bb_S8, bb_CF16
        };
        const uint32_t tile_m[18] = {
            64, 64, 64, 64, 64, 64, 64, 64,
            64, 64, 64, 64,
            64, 64, 64, 32,
            64, 64
        };
        const uint32_t tg_sz[18] = {
            128, 128, 128, 128, 128, 128, 128, 128,
            128, 128, 128, 128,
            256, 256, 256, 128,
            256, 256
        };
        const char *names[18] = {
            "k_sioq_hi8_prefill_row",
            "k_sioq_hi4_prefill_row",
            "k_sioq_hsq4_unif_g8_prefill",
            "k_sioq_hsq4_g16_prefill (v0.9.6)",
            "k_sioq_pop25_prefill (Direct-NAX)",
            "k_sioq_cpt_i8_prefill_2b",
            "k_sioq_cpt_i8_rm13_prefill_2p5b",
            "k_sioq_prq_i8_prefill_2b",
            "k_sioq_hi8_prefill_blk128 (v0.9.5)",
            "k_sioq_hsq4_g8_blk128 (v0.9.5)",
            "k_sioq_cpt2b_row_u4_g128 (v0.9.5)",
            "k_sioq_cpt2b_g128_f16 (v0.9.5)",
            "k_sioq_hi8_blk128_c16 ROW (v0.9.6)",
            "k_sioq_hi8_blk128_c16 G128(v0.9.6)",
            "k_sioq_hsq4_g8_b128_c16   (v0.9.6)",
            "k_sioq_hi8_blk512_c16 ROW (probe)",
            "k_sioq_hi6_prefill ROW    (v0.9.6)",
            "k_sioq_hi6_prefill G128   (v0.9.6)"
        };

        for (int k = 0; k < 18; ++k) {
            SioqV09GemmArgs cur_ga = (k < 8) ? bga : ((k == 11 || k == 13 || k == 17) ? bga_b1 : bga_b0);
            const uint32_t gm = (bM + tile_m[k] - 1u) / tile_m[k];
            for (int w = 0; w < warmup; ++w) {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:psos[k]];
                [enc setBuffer:bb_A offset:0 atIndex:0];
                [enc setBuffer:asb[k] offset:0 atIndex:1];
                [enc setBuffer:wb[k] offset:0 atIndex:2];
                [enc setBuffer:sb[k] offset:0 atIndex:3];
                [enc setBuffer:bb_C offset:0 atIndex:4];
                [enc setBytes:&cur_ga length:sizeof(cur_ga) atIndex:5];
                if (k == 6) {
                    [enc setBuffer:bb_RMN offset:0 atIndex:6];
                    [enc setBuffer:bb_RMD offset:0 atIndex:7];
                }
                [enc dispatchThreadgroups:MTLSizeMake(bN / 64u, gm, 1)
                    threadsPerThreadgroup:MTLSizeMake(tg_sz[k], 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            double best_s = 1e9;
            for (int it = 0; it < iters; ++it) {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:psos[k]];
                [enc setBuffer:bb_A offset:0 atIndex:0];
                [enc setBuffer:asb[k] offset:0 atIndex:1];
                [enc setBuffer:wb[k] offset:0 atIndex:2];
                [enc setBuffer:sb[k] offset:0 atIndex:3];
                [enc setBuffer:bb_C offset:0 atIndex:4];
                [enc setBytes:&cur_ga length:sizeof(cur_ga) atIndex:5];
                if (k == 6) {
                    [enc setBuffer:bb_RMN offset:0 atIndex:6];
                    [enc setBuffer:bb_RMD offset:0 atIndex:7];
                }
                [enc dispatchThreadgroups:MTLSizeMake(bN / 64u, gm, 1)
                    threadsPerThreadgroup:MTLSizeMake(tg_sz[k], 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                double dt = [cb GPUEndTime] - [cb GPUStartTime];
                if (dt > 0.0 && dt < best_s) best_s = dt;
            }
            printf("[BENCH M=512 4096x4096] %-34s : %.3f ms (%.2f TOPS)\n",
                   names[k], best_s * 1e3, (ops / best_s) / 1e12);
        }

        // M=1 Decode latency (cached + Cold-DRAM 512 MiB ring > SLC!)
        id<MTLComputePipelineState> dpsos[7] = {
            pso_hsq8_d, pso_hi6_d, pso_pop_d, pso_pop_d_s32, pso_cpt_d, pso_cpt_d_s32, pso_prq_d
        };
        id<MTLBuffer> dwb[7] = {bb_W4, bb_W6, bb_PW, bb_PW, bb_PW, bb_PW, bb_PRQ};
        id<MTLBuffer> dsb[7] = {bb_S4, bb_CF16, bb_S8, bb_S8, bb_S8, bb_S8, bb_S8};
        const uint32_t dgrid[7] = {bN, bN / 4u, bN, bN / 32u, bN, bN / 32u, bN};
        const uint32_t dtg[7]   = {32, 128, 32, 256, 32, 256, 32};
        const char *dnames[7] = {
            "k_sioq_hsq4_unif_g8_decode",
            "k_sioq_hi6_decode G128 (v0.9.6)",
            "k_sioq_pop25_decode (v0.9.5)",
            "k_sioq_pop25_decode_s32 (v0.9.6)",
            "k_sioq_cpt_i8_decode_2b (v0.9.5)",
            "k_sioq_cpt_i8_decode_s32(v0.9.6)",
            "k_sioq_prq_i8_decode_2b"
        };
        for (int k = 0; k < 7; ++k) {
            SioqV09GemmArgs dga = (k == 1) ? bga_b1 : bga;
            for (int w = 0; w < warmup; ++w) {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:dpsos[k]];
                [enc setBuffer:bb_A offset:0 atIndex:0];
                [enc setBuffer:bb_AS offset:0 atIndex:1];
                [enc setBuffer:dwb[k] offset:0 atIndex:2];
                [enc setBuffer:dsb[k] offset:0 atIndex:3];
                [enc setBuffer:bb_Y1 offset:0 atIndex:4];
                [enc setBytes:&dga length:sizeof(dga) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(dgrid[k], 1, 1) threadsPerThreadgroup:MTLSizeMake(dtg[k], 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            double best_s = 1e9;
            for (int it = 0; it < iters; ++it) {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:dpsos[k]];
                [enc setBuffer:bb_A offset:0 atIndex:0];
                [enc setBuffer:bb_AS offset:0 atIndex:1];
                [enc setBuffer:dwb[k] offset:0 atIndex:2];
                [enc setBuffer:dsb[k] offset:0 atIndex:3];
                [enc setBuffer:bb_Y1 offset:0 atIndex:4];
                [enc setBytes:&dga length:sizeof(dga) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(dgrid[k], 1, 1) threadsPerThreadgroup:MTLSizeMake(dtg[k], 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                double dt = [cb GPUEndTime] - [cb GPUStartTime];
                if (dt > 0.0 && dt < best_s) best_s = dt;
            }
            printf("[BENCH M=1 CACHED 4096^2] %-32s : %.1f us\n", dnames[k], best_s * 1e6);
        }

        // Probe 0.5: Cold-DRAM M=1 ring (> 512 MiB > 96 MiB SLC)
        {
            const uint32_t R = 64u; // 64 x 8.9 MiB = 570 MiB (HSQ4), 64 x 4.2 MiB = 268 MiB (2b) -> use 128 slots for 2b (> 536 MiB)!
            const size_t w4_bytes = (size_t)bN * (bK >> 1u);
            const size_t s4_bytes = sioq_hi4_scales_bytes(bN, bK, SIOQ_SCALE_HI4_ROW_U4);
            const size_t pw_bytes = (size_t)bN * (bK >> 7u) * 8u * sizeof(uint32_t);
            const size_t s8_bytes = (size_t)bN * sizeof(uint16_t);
            const uint32_t R2 = 128u;
            id<MTLBuffer> ring_w4 = [dev newBufferWithLength:(size_t)R * w4_bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> ring_s4 = [dev newBufferWithLength:(size_t)R * s4_bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> ring_pw = [dev newBufferWithLength:(size_t)R2 * pw_bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> ring_s8 = [dev newBufferWithLength:(size_t)R2 * s8_bytes options:MTLResourceStorageModeShared];
            memset([ring_w4 contents], 0x5A, (size_t)R * w4_bytes);
            memset([ring_pw contents], 0x3C, (size_t)R2 * pw_bytes);

            id<MTLComputePipelineState> cpsos[4] = {pso_hsq8_d, pso_pop_d_s32, pso_cpt_d_s32, pso_prq_d};
            const char *cnames[4] = {
                "COLD HSQ4-Unif-G8 (4.25b)",
                "COLD POP25 stripe32 (2.00b)",
                "COLD CPT-I8 stripe32 (2.00b)",
                "COLD PRQ-I8 (2.00b)"
            };
            const uint32_t cgrid[4] = {bN, bN / 32u, bN / 32u, bN};
            const uint32_t ctg[4]   = {32, 256, 256, 32};
            const double cbytes[4] = {
                (double)(w4_bytes + s4_bytes), (double)(pw_bytes + s8_bytes),
                (double)(pw_bytes + s8_bytes), (double)(pw_bytes + s8_bytes)
            };
            for (int k = 0; k < 4; ++k) {
                const uint32_t slots = (k == 0) ? R : R2;
                const size_t wstride = (k == 0) ? w4_bytes : pw_bytes;
                const size_t sstride = (k == 0) ? s4_bytes : s8_bytes;
                id<MTLBuffer> rw = (k == 0) ? ring_w4 : ring_pw;
                id<MTLBuffer> rs = (k == 0) ? ring_s4 : ring_s8;
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:cpsos[k]];
                [enc setBuffer:bb_A offset:0 atIndex:0];
                [enc setBuffer:bb_AS offset:0 atIndex:1];
                [enc setBuffer:bb_Y1 offset:0 atIndex:4];
                [enc setBytes:&bga length:sizeof(bga) atIndex:5];
                for (uint32_t s = 0u; s < slots; ++s) {
                    [enc setBuffer:rw offset:(NSUInteger)s * wstride atIndex:2];
                    [enc setBuffer:rs offset:(NSUInteger)s * sstride atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(cgrid[k], 1, 1) threadsPerThreadgroup:MTLSizeMake(ctg[k], 1, 1)];
                }
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                double per_mat_s = ([cb GPUEndTime] - [cb GPUStartTime]) / (double)slots;
                printf("[BENCH M=1 COLD-DRAM >512M] %-28s : %.1f us (%.1f GB/s)\n",
                       cnames[k], per_mat_s * 1e6, (cbytes[k] / per_mat_s) / 1e9);
            }
        }

        // W7.1: Warp-Indexed Lossless L0_BF16_TOP3 GEMV Parity + Cold-DRAM lm_head (150144 x 2048) Benchmark
        {
            id<MTLComputePipelineState> pso_l0_gemv = make_pso(dev, lib, @"k_sioq_l0_bf16_top3_gemv");
            id<MTLComputePipelineState> pso_bf16_bl = make_pso(dev, lib, @"k_sioq_bf16_gemv_baseline");
            if (!pso_l0_gemv || !pso_bf16_bl) return 21;

            // 1. Exact parity on pN x pK (128 x 512)
            const size_t p_el = (size_t)pN * pK;
            uint16_t *w_bf16 = (uint16_t *)malloc(p_el * sizeof(uint16_t));
            for (size_t i = 0; i < p_el; ++i) {
                float v = W[i];
                uint32_t u; memcpy(&u, &v, 4);
                w_bf16[i] = (uint16_t)(u >> 16u);
            }
            uint8_t *raw_sm = (uint8_t *)malloc(p_el);
            size_t cap = sioq_l0_bf16_top3_max_exp_bytes(p_el);
            uint8_t *exp_st = (uint8_t *)malloc(cap);
            size_t exp_b = 0;
            sioq_l0_bf16_top3_encode(w_bf16, p_el, raw_sm, exp_st, cap, &exp_b);
            float *y_l0_ref = (float *)malloc((size_t)pN * sizeof(float));
            sioq_l0_bf16_top3_gemv_ref(X, raw_sm, exp_st, exp_b, pN, pK, y_l0_ref);

            id<MTLBuffer> b_x0  = [dev newBufferWithBytes:X length:(size_t)pK * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_sm  = [dev newBufferWithBytes:raw_sm length:p_el options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_exp = [dev newBufferWithBytes:exp_st length:exp_b options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_bf  = [dev newBufferWithBytes:w_bf16 length:p_el * 2u options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_yo  = [dev newBufferWithLength:(size_t)pN * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_yb  = [dev newBufferWithLength:(size_t)pN * sizeof(float) options:MTLResourceStorageModeShared];
            SioqV09GemmArgs l0_a = {1u, pN, pK, 0u};
            {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso_l0_gemv];
                [enc setBuffer:b_x0 offset:0 atIndex:0];
                [enc setBuffer:b_sm offset:0 atIndex:1];
                [enc setBuffer:b_exp offset:0 atIndex:2];
                [enc setBuffer:b_yo offset:0 atIndex:3];
                [enc setBytes:&l0_a length:sizeof(l0_a) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((pN + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc setComputePipelineState:pso_bf16_bl];
                [enc setBuffer:b_x0 offset:0 atIndex:0];
                [enc setBuffer:b_bf offset:0 atIndex:1];
                [enc setBuffer:b_yb offset:0 atIndex:2];
                [enc setBytes:&l0_a length:sizeof(l0_a) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((pN + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            const float *gy_l0 = (const float *)[b_yo contents];
            const float *gy_bf = (const float *)[b_yb contents];
            float max_err = 0.0f;
            int exact_bf16_mism = 0;
            for (uint32_t n = 0; n < pN; ++n) {
                float e = fabsf(gy_l0[n] - y_l0_ref[n]);
                if (e > max_err) max_err = e;
                if (memcmp(&gy_l0[n], &gy_bf[n], 4) != 0) exact_bf16_mism++;
            }
            printf("[PARITY W7.1] k_sioq_l0_bf16_top3_gemv: max_abs_err=%.3e vs FP64 ref, %d/%u bit mismatches vs GPU BF16 (0-ULP=%s)\n",
                   max_err, exact_bf16_mism, pN, exact_bf16_mism == 0 ? "PASS" : "FAIL");
            if (max_err > 1e-4f || exact_bf16_mism != 0) return 22;
            free(w_bf16); free(raw_sm); free(exp_st); free(y_l0_ref);

            // 2. Real lm_head cold-DRAM benchmark: N=150144, K=2048 (~586.5 MiB BF16 -> ~407 MiB L0_BF16_TOP3!)
            const uint32_t lmN = 150144u, lmK = 2048u;
            const size_t lm_el = (size_t)lmN * lmK;
            uint16_t *lm_bf = (uint16_t *)malloc(lm_el * sizeof(uint16_t));
            for (size_t i = 0; i < lm_el; ++i) {
                // Realistic Gaussian BF16 weights (std ~ 0.02, concentrated in 3 top exponents ~85%)
                uint64_t r = next_u64();
                uint16_t mant = (uint16_t)(r & 0x7Fu);
                uint16_t sgn = (uint16_t)((r >> 7u) & 1u);
                uint32_t p = (uint32_t)((r >> 8u) & 255u);
                uint16_t exp = (p < 110u) ? 121u : ((p < 185u) ? 120u : ((p < 225u) ? 119u : (uint16_t)(115u + (p & 7u))));
                lm_bf[i] = (uint16_t)((sgn << 15u) | (exp << 7u) | mant);
            }
            uint8_t *lm_sm = (uint8_t *)malloc(lm_el);
            size_t lm_cap = sioq_l0_bf16_top3_max_exp_bytes(lm_el);
            uint8_t *lm_exp = (uint8_t *)malloc(lm_cap);
            size_t lm_exp_b = 0;
            sioq_l0_bf16_top3_encode(lm_bf, lm_el, lm_sm, lm_exp, lm_cap, &lm_exp_b);
            const double l0_bpw = (double)(lm_el + lm_exp_b) * 8.0 / (double)lm_el;

            id<MTLBuffer> m_x   = [dev newBufferWithLength:(size_t)lmK * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> m_bf  = [dev newBufferWithBytes:lm_bf length:lm_el * 2u options:MTLResourceStorageModeShared];
            id<MTLBuffer> m_sm  = [dev newBufferWithBytes:lm_sm length:lm_el options:MTLResourceStorageModeShared];
            id<MTLBuffer> m_exp = [dev newBufferWithBytes:lm_exp length:lm_exp_b options:MTLResourceStorageModeShared];
            id<MTLBuffer> m_y   = [dev newBufferWithLength:(size_t)lmN * sizeof(float) options:MTLResourceStorageModeShared];
            SioqV09GemmArgs lm_a = {1u, lmN, lmK, 0u};
            double best_bf = 1e9, best_l0 = 1e9;
            for (int it = 0; it < 6; ++it) {
                id<MTLCommandBuffer> cb1 = [q commandBuffer];
                id<MTLComputeCommandEncoder> e1 = [cb1 computeCommandEncoder];
                [e1 setComputePipelineState:pso_bf16_bl];
                [e1 setBuffer:m_x offset:0 atIndex:0]; [e1 setBuffer:m_bf offset:0 atIndex:1];
                [e1 setBuffer:m_y offset:0 atIndex:2]; [e1 setBytes:&lm_a length:sizeof(lm_a) atIndex:3];
                [e1 dispatchThreadgroups:MTLSizeMake((lmN + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e1 endEncoding]; [cb1 commit]; [cb1 waitUntilCompleted];
                double dt1 = [cb1 GPUEndTime] - [cb1 GPUStartTime];
                if (it >= 2 && dt1 < best_bf) best_bf = dt1;

                id<MTLCommandBuffer> cb2 = [q commandBuffer];
                id<MTLComputeCommandEncoder> e2 = [cb2 computeCommandEncoder];
                [e2 setComputePipelineState:pso_l0_gemv];
                [e2 setBuffer:m_x offset:0 atIndex:0]; [e2 setBuffer:m_sm offset:0 atIndex:1];
                [e2 setBuffer:m_exp offset:0 atIndex:2]; [e2 setBuffer:m_y offset:0 atIndex:3];
                [e2 setBytes:&lm_a length:sizeof(lm_a) atIndex:4];
                [e2 dispatchThreadgroups:MTLSizeMake((lmN + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e2 endEncoding]; [cb2 commit]; [cb2 waitUntilCompleted];
                double dt2 = [cb2 GPUEndTime] - [cb2 GPUStartTime];
                if (it >= 2 && dt2 < best_l0) best_l0 = dt2;
            }
            printf("[BENCH W7.1 lm_head 150144x2048] Uncompressed BF16 (16.00 bpw) : %.3f ms (%.1f GB/s)\n",
                   best_bf * 1e3, ((double)(lm_el * 2u) / best_bf) / 1e9);
            printf("[BENCH W7.1 lm_head 150144x2048] L0_BF16_TOP3 (%.2f bpw, 0-ULP): %.3f ms (%.1f GB/s, %.2fx speedup)\n",
                   l0_bpw, best_l0 * 1e3, ((double)(lm_el + lm_exp_b) / best_l0) / 1e9, best_bf / best_l0);
            free(lm_bf); free(lm_sm); free(lm_exp);
        }

        free(X); free(signs); free(W); free(hi8_c); free(hi8_s);
        free(C_ref); free(hi4_c); free(hi4_s); free(pop_w); free(pop_s); free(pop_i8);
        free(hsq8_c); free(hsq8_s); free(hsq16_c); free(hsq16_s);
        free(cpt_i8); free(rm_nib); free(rm_del); free(prq_seeds); free(prq_s);
        printf("=== ALL METAL 4.1 NAX v0.9.6 KERNELS VERIFIED (0-ULP + W7.1) ===\n");
        return 0;
    }
}
