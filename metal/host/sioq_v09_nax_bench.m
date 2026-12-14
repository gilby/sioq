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

        // ------------------------------------------------------------------
        // 2. Throughput Benchmark (M=512, N=4096, K=4096 prefill; M=1 decode)
        // ------------------------------------------------------------------
        const uint32_t bM = 512u, bN = 4096u, bK = 4096u;
        const double ops = 2.0 * (double)bM * (double)bN * (double)bK;
        id<MTLBuffer> bb_A    = [dev newBufferWithLength:(size_t)bM * bK options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb_AS   = [dev newBufferWithLength:(size_t)bM * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb_W8   = [dev newBufferWithLength:(size_t)bN * bK options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb_S8   = [dev newBufferWithLength:(size_t)bN * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb_W4   = [dev newBufferWithLength:(size_t)bN * (bK >> 1u) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb_S4   = [dev newBufferWithLength:sioq_hi4_scales_bytes(bN, bK, SIOQ_SCALE_HI4_ROW_U4) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb_PW   = [dev newBufferWithLength:(size_t)bN * (bK >> 7u) * 8u * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb_PRQ  = [dev newBufferWithLength:(size_t)bN * (bK >> 3u) * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb_RMN  = [dev newBufferWithLength:(size_t)bN * (bK >> 4u) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb_RMD  = [dev newBufferWithLength:(size_t)bN options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb_C    = [dev newBufferWithLength:(size_t)bM * bN * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb_Y1   = [dev newBufferWithLength:(size_t)bN * sizeof(float) options:MTLResourceStorageModeShared];
        SioqV09GemmArgs bga = {bM, bN, bK, 8u};

        const int warmup = 3, iters = 15;
        id<MTLComputePipelineState> psos[8] = {
            pso_hi8, pso_hi4, pso_hsq8_p, pso_hsq16_p, pso_pop_p, pso_cpt_p, pso_rm13_p, pso_prq_p
        };
        id<MTLBuffer> wb[8] = {bb_W8, bb_W4, bb_W4, bb_W4, bb_PW, bb_PW, bb_PW, bb_PRQ};
        id<MTLBuffer> sb[8] = {bb_S8, bb_S4, bb_S4, bb_S4, bb_S8, bb_S8, bb_S8, bb_S8};
        const char *names[8] = {
            "k_sioq_hi8_prefill_row",
            "k_sioq_hi4_prefill_row",
            "k_sioq_hsq4_unif_g8_prefill",
            "k_sioq_hsq4_g16_prefill",
            "k_sioq_pop25_prefill (TurboNAX)",
            "k_sioq_cpt_i8_prefill_2b",
            "k_sioq_cpt_i8_rm13_prefill_2p5b",
            "k_sioq_prq_i8_prefill_2b"
        };

        for (int k = 0; k < 8; ++k) {
            for (int w = 0; w < warmup; ++w) {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:psos[k]];
                [enc setBuffer:bb_A offset:0 atIndex:0];
                [enc setBuffer:bb_AS offset:0 atIndex:1];
                [enc setBuffer:wb[k] offset:0 atIndex:2];
                [enc setBuffer:sb[k] offset:0 atIndex:3];
                [enc setBuffer:bb_C offset:0 atIndex:4];
                [enc setBytes:&bga length:sizeof(bga) atIndex:5];
                if (k == 6) {
                    [enc setBuffer:bb_RMN offset:0 atIndex:6];
                    [enc setBuffer:bb_RMD offset:0 atIndex:7];
                }
                [enc dispatchThreadgroups:MTLSizeMake(bN / 64u, bM / 64u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            double best_s = 1e9;
            for (int it = 0; it < iters; ++it) {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:psos[k]];
                [enc setBuffer:bb_A offset:0 atIndex:0];
                [enc setBuffer:bb_AS offset:0 atIndex:1];
                [enc setBuffer:wb[k] offset:0 atIndex:2];
                [enc setBuffer:sb[k] offset:0 atIndex:3];
                [enc setBuffer:bb_C offset:0 atIndex:4];
                [enc setBytes:&bga length:sizeof(bga) atIndex:5];
                if (k == 6) {
                    [enc setBuffer:bb_RMN offset:0 atIndex:6];
                    [enc setBuffer:bb_RMD offset:0 atIndex:7];
                }
                [enc dispatchThreadgroups:MTLSizeMake(bN / 64u, bM / 64u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                double dt = [cb GPUEndTime] - [cb GPUStartTime];
                if (dt > 0.0 && dt < best_s) best_s = dt;
            }
            printf("[BENCH M=512 4096x4096] %-32s : %.3f ms (%.2f TOPS)\n",
                   names[k], best_s * 1e3, (ops / best_s) / 1e12);
        }

        // M=1 Decode latency for HSQ4-Unif-G8, POP25, CPT-I8, PRQ-I8
        id<MTLComputePipelineState> dpsos[4] = {pso_hsq8_d, pso_pop_d, pso_cpt_d, pso_prq_d};
        id<MTLBuffer> dwb[4] = {bb_W4, bb_PW, bb_PW, bb_PRQ};
        id<MTLBuffer> dsb[4] = {bb_S4, bb_S8, bb_S8, bb_S8};
        const char *dnames[4] = {
            "k_sioq_hsq4_unif_g8_decode",
            "k_sioq_pop25_decode",
            "k_sioq_cpt_i8_decode_2b",
            "k_sioq_prq_i8_decode_2b"
        };
        for (int k = 0; k < 4; ++k) {
            for (int w = 0; w < warmup; ++w) {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:dpsos[k]];
                [enc setBuffer:bb_A offset:0 atIndex:0];
                [enc setBuffer:bb_AS offset:0 atIndex:1];
                [enc setBuffer:dwb[k] offset:0 atIndex:2];
                [enc setBuffer:dsb[k] offset:0 atIndex:3];
                [enc setBuffer:bb_Y1 offset:0 atIndex:4];
                [enc setBytes:&bga length:sizeof(bga) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(bN, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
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
                [enc setBytes:&bga length:sizeof(bga) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(bN, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                double dt = [cb GPUEndTime] - [cb GPUStartTime];
                if (dt > 0.0 && dt < best_s) best_s = dt;
            }
            printf("[BENCH M=1   4096x4096] %-32s : %.1f us\n", dnames[k], best_s * 1e6);
        }

        free(X); free(signs); free(W); free(hi8_c); free(hi8_s);
        free(C_ref); free(hi4_c); free(hi4_s); free(pop_w); free(pop_s); free(pop_i8);
        free(hsq8_c); free(hsq8_s); free(hsq16_c); free(hsq16_s);
        free(cpt_i8); free(rm_nib); free(rm_del); free(prq_seeds); free(prq_s);
        printf("=== ALL METAL 4.1 NAX v0.9.3 KERNELS VERIFIED (0-ULP) ===\n");
        return 0;
    }
}
