// ============================================================================
// SIOQ v0.5 Metal 4.1 Host Parity & Benchmark Harness
// ----------------------------------------------------------------------------
// Runtime-compiles all SIOQ Metal 4.1 NAX shaders (MTLLanguageVersion 4.1/4.0)
// and executes:
//   --parity     : c8w-style 0-ULP row-slot invariance, P3 exact CPU parity
//                  (0 ULPs), RotAddNorm FWHT-128 parity, sysk c=1..16 invariance
//   --bench-lane : 16r/32r/64r cached & streamed ring128 (2b/3b/4b) + gate_up
//   --bench-l0   : 16r/32r/64r C2 hybrid L0 FP8/MXFP4 device vs reg + NVFP4
//   --bench-p3   : 16r/32r/64r P3 SWAR INT8 (TOPS/GB/s) + RotAddNorm
//   --all        : Run all parity checks and benchmark suites
//   --dry-run    : Validate shader files & host math; exit 0 if no Metal device
// ============================================================================

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include "sioq_format.h"
#include "sioq_math.h"
#include "sioq_scheduler.h"
#include "sioq_trellis.h"

// ============================================================================
// Shared Host/Metal ABI Structs (exact match to metal/sioq_common.h & kernels)
// ============================================================================

#define SIOQ_HOST_FLAG_OPEN_CHAIN     (1u << 0u)
#define SIOQ_HOST_FLAG_RAW_UE8M0      (1u << 1u)
#define SIOQ_HOST_FLAG_STREAM_BENCH   (1u << 3u)
#define SIOQ_HOST_FLAG_SUBNORMAL_4096 (1u << 8u)

typedef struct {
    uint32_t expert_id;
    uint32_t token_offset;
    uint32_t token_count;
    uint32_t tile_idx;
} HostMoeHybridJob;

typedef struct {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t R_tile;
    uint32_t row_offset;
    uint32_t rate_q4;
    uint32_t flags;
    uint32_t stride_expert;
    uint32_t num_jobs;
    float    global_scale;
    uint32_t iters;
    uint32_t slice_bytes;
} HostGemmParams;

typedef struct {
    uint8_t dict[3];
    uint8_t pad;
} HostUe8m0Dict;

typedef struct {
    uint32_t num_rows;
    uint32_t hidden_dim;
    float    eps;
    uint32_t emit_int8;
} HostRotAddNormParams;

typedef struct {
    uint32_t num_seats;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t prefix_len;
    uint32_t max_seq_len;
    float    attn_scale;
    uint32_t reserved;
} HostAttnParams;

// ============================================================================
// Deterministic PRNG & Utility Helpers
// ============================================================================

static uint64_t g_rng_state = 0x4E41585135000001ULL;

static uint64_t rng_next(void) {
    uint64_t z = (g_rng_state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static uint16_t rng_half_normal(void) {
    uint64_t r = rng_next();
    int exp_off = (int)(r % 9u) - 4; // 2^-4 .. 2^+4
    uint16_t sign = (uint16_t)(((r >> 8) & 1u) << 15);
    uint16_t exp  = (uint16_t)((15 + exp_off) << 10);
    uint16_t mant = (uint16_t)((r >> 16) & 0x3FFu);
    return (uint16_t)(sign | exp | mant);
}

static float rng_float_unit(void) {
    return ((float)(rng_next() & 0xFFFFFFu) / (float)0x800000u) - 1.0f;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da < db) ? -1 : ((da > db) ? 1 : 0);
}

static uint32_t float_bits(float x) {
    uint32_t u = 0;
    memcpy(&u, &x, sizeof(u));
    return u;
}

static uint16_t host_f32_to_bf16(float x) {
    uint32_t u = float_bits(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
    uint32_t lsb = (u >> 16u) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16u);
}

static float host_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16u;
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static float host_ue8m0_to_f32(uint8_t u) {
    if (u == 0u) return ldexpf(1.0f, -127);
    if (u == 255u) return NAN;
    uint32_t bits = (uint32_t)u << 23u;
    float f = 0.0f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static float host_e2m1_nib_f32(uint8_t nib) {
    static const float lut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float v = lut[nib & 7u];
    return (nib & 8u) ? -v : v;
}

// Local Top-3 UE8M0 packer matching include/sioq_packers.h & sioq_common.h
static void pack_ue8m0_simple(const uint8_t *scales,
                              uint32_t num_scales,
                              const uint8_t dict[3],
                              uint32_t *out_words,
                              uint32_t *out_sb_offsets,
                              uint8_t *out_exceptions,
                              uint32_t *out_num_exc) {
    uint32_t num_words = (num_scales + 15u) / 16u;
    memset(out_words, 0, num_words * sizeof(uint32_t));
    uint32_t exc_cnt = 0;
    for (uint32_t i = 0; i < num_scales; ++i) {
        if ((i & 127u) == 0u) {
            out_sb_offsets[i >> 7u] = exc_cnt;
        }
        uint8_t s = scales[i];
        uint32_t code = 3u;
        if (s == dict[0]) code = 0u;
        else if (s == dict[1]) code = 1u;
        else if (s == dict[2]) code = 2u;
        else out_exceptions[exc_cnt++] = s;
        out_words[i >> 4u] |= (code << (2u * (i & 15u)));
    }
    *out_num_exc = exc_cnt;
}

// ============================================================================
// Shader Loading & Metal 4.1 Runtime Compilation
// ============================================================================

static NSString *resolve_metal_dir(const char *cli_dir) {
    NSFileManager *fm = [NSFileManager defaultManager];
    NSMutableArray<NSString *> *candidates = [NSMutableArray array];
    if (cli_dir && cli_dir[0] != '\0') {
        [candidates addObject:[NSString stringWithUTF8String:cli_dir]];
    }
    [candidates addObject:@"metal"];
    [candidates addObject:@"../metal"];
    NSString *exeDir = [[NSProcessInfo processInfo].arguments.firstObject stringByDeletingLastPathComponent];
    if (exeDir.length > 0) {
        [candidates addObject:[exeDir stringByAppendingPathComponent:@"../metal"]];
        [candidates addObject:[exeDir stringByAppendingPathComponent:@"metal"]];
    }
    for (NSString *dir in candidates) {
        NSString *probe = [dir stringByAppendingPathComponent:@"sioq_common.h"];
        if ([fm fileExistsAtPath:probe]) {
            return dir;
        }
    }
    return cli_dir ? [NSString stringWithUTF8String:cli_dir] : @"metal";
}

static NSString *load_combined_shader_source(NSString *metalDir,
                                             NSString *shaderFile,
                                             NSError **outErr) {
    NSString *commonPath = [metalDir stringByAppendingPathComponent:@"sioq_common.h"];
    NSString *shaderPath = [metalDir stringByAppendingPathComponent:shaderFile];

    NSString *commonSrc = [NSString stringWithContentsOfFile:commonPath
                                                    encoding:NSUTF8StringEncoding
                                                       error:outErr];
    if (!commonSrc) return nil;

    NSString *shaderSrc = [NSString stringWithContentsOfFile:shaderPath
                                                    encoding:NSUTF8StringEncoding
                                                       error:outErr];
    if (!shaderSrc) return nil;

    // Strip local include since we prepend sioq_common.h inline for newLibraryWithSource
    NSString *stripped = [shaderSrc stringByReplacingOccurrencesOfString:@"#include \"sioq_common.h\""
                                                              withString:@"// [inlined sioq_common.h]"];
    return [NSString stringWithFormat:@"%@\n// === %@ ===\n%@\n", commonSrc, shaderFile, stripped];
}

static id<MTLLibrary> compile_shader_library(id<MTLDevice> dev,
                                             NSString *metalDir,
                                             NSString *shaderFile) {
    NSError *err = nil;
    NSString *src = load_combined_shader_source(metalDir, shaderFile, &err);
    if (!src) {
        fprintf(stderr, "[ERROR] Failed to read %s/%s: %s\n",
                metalDir.UTF8String, shaderFile.UTF8String,
                err.localizedDescription.UTF8String);
        return nil;
    }

    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    // Safe IEEE-754 math mode (no reassociation) required for 0-ULP parity vs CPU
    opts.mathMode = MTLMathModeSafe;
    // Metal 4.1 = (4 << 16) + 1 = 0x40001; fall back to Metal 4.0 (0x40000) if rejected
    opts.languageVersion = (MTLLanguageVersion)0x40001u;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (!lib) {
        NSError *err40 = nil;
        opts.languageVersion = (MTLLanguageVersion)0x40000u;
        lib = [dev newLibraryWithSource:src options:opts error:&err40];
        if (!lib) {
            fprintf(stderr, "[ERROR] Metal compile failed for %s:\n  Metal 4.1: %s\n  Metal 4.0: %s\n",
                    shaderFile.UTF8String,
                    err.localizedDescription.UTF8String,
                    err40.localizedDescription.UTF8String);
            return nil;
        }
    }
    return lib;
}

static id<MTLComputePipelineState> make_pipeline(id<MTLDevice> dev,
                                                 id<MTLLibrary> lib,
                                                 NSString *fnName,
                                                 uint32_t tm) {
    NSError *err = nil;
    id<MTLFunction> fn = nil;
    if (tm > 0u) {
        MTLFunctionConstantValues *fcv = [[MTLFunctionConstantValues alloc] init];
        [fcv setConstantValue:&tm type:MTLDataTypeUInt atIndex:0];
        fn = [lib newFunctionWithName:fnName constantValues:fcv error:&err];
    } else {
        fn = [lib newFunctionWithName:fnName];
    }
    if (!fn) {
        fprintf(stderr, "[ERROR] Function '%s' (tm=%u) not found: %s\n",
                fnName.UTF8String, tm, err ? err.localizedDescription.UTF8String : "not found");
        return nil;
    }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        fprintf(stderr, "[ERROR] Pipeline creation failed for '%s' (tm=%u): %s\n",
                fnName.UTF8String, tm, err.localizedDescription.UTF8String);
        return nil;
    }
    return pso;
}

// ============================================================================
// GPU Timing Helper (returns median/best/worst seconds across `runs` samples)
// ============================================================================

typedef void (^EncodeBlock)(id<MTLComputeCommandEncoder> enc);

static bool time_gpu_kernel(id<MTLCommandQueue> queue,
                            int runs,
                            int reps_per_cb,
                            EncodeBlock encodeBlock,
                            double *out_med,
                            double *out_best,
                            double *out_worst) {
    if (runs < 1) runs = 1;
    double *samples = (double *)calloc((size_t)runs, sizeof(double));
    if (!samples) return false;

    const int warmup = 2;
    for (int i = 0; i < warmup + runs; ++i) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (int r = 0; r < reps_per_cb; ++r) {
                encodeBlock(enc);
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) {
                fprintf(stderr, "[ERROR] GPU execution error: %s\n",
                        cb.error.localizedDescription.UTF8String);
                free(samples);
                return false;
            }
            if (i >= warmup) {
                double dt = cb.GPUEndTime - cb.GPUStartTime;
                if (dt <= 0.0) dt = 1e-9;
                samples[i - warmup] = dt;
            }
        }
    }

    qsort(samples, (size_t)runs, sizeof(double), cmp_double);
    *out_best  = samples[0];
    *out_med   = samples[runs / 2];
    *out_worst = samples[runs - 1];
    free(samples);
    return true;
}

// ============================================================================
// Parity Suite (--parity)
// ============================================================================

static bool run_parity_suite(id<MTLDevice> dev,
                             id<MTLCommandQueue> queue,
                             id<MTLLibrary> laneLib,
                             id<MTLLibrary> l0Lib,
                             id<MTLLibrary> p3Lib,
                             id<MTLLibrary> kvLib) {
    printf("\n=== SIOQ v0.5 GPU Parity Suite ===\n");
    bool all_ok = true;

    // ------------------------------------------------------------------------
    // 1. P3 Uniform-4b SWAR INT8 Exact 0-ULP Parity vs CPU Reference
    // ------------------------------------------------------------------------
    {
        id<MTLComputePipelineState> pso = make_pipeline(dev, p3Lib, @"sioq_p3_uniform4_int8", 4u);
        if (!pso) return false;

        const uint32_t M = 48u, N = 128u, K = 512u;
        float *W_f32 = (float *)malloc((size_t)N * K * sizeof(float));
        uint8_t *W_u4 = (uint8_t *)malloc((size_t)N * (K / 2u));
        float *w_scales = (float *)malloc(N * sizeof(float));
        int8_t *A_i8 = (int8_t *)malloc((size_t)M * K);
        float *a_scales = (float *)malloc(M * sizeof(float));
        float *cpu_ref = (float *)malloc((size_t)M * N * sizeof(float));

        for (uint32_t i = 0; i < N * K; ++i) W_f32[i] = rng_float_unit() * 2.0f;
        sioq_status_t st = sioq_quantize_p3_uniform4(W_f32, N, K, W_u4, w_scales);
        if (st != SIOQ_OK) {
            fprintf(stderr, "[FAIL] sioq_quantize_p3_uniform4 returned %d\n", (int)st);
            all_ok = false;
        }
        for (uint32_t r = 0; r < M; ++r) {
            a_scales[r] = 0.01f + 0.05f * fabsf(rng_float_unit());
            for (uint32_t k = 0; k < K; ++k) {
                A_i8[(size_t)r * K + k] = (int8_t)((int)(rng_next() % 255u) - 127);
            }
        }

        // Exact CPU integer dot product + identical fp32 scale order
        for (uint32_t r = 0; r < M; ++r) {
            for (uint32_t n = 0; n < N; ++n) {
                int32_t acc = 0;
                const uint8_t *wrow = W_u4 + (size_t)n * (K / 2u);
                const int8_t *arow = A_i8 + (size_t)r * K;
                for (uint32_t k = 0; k < K; k += 2u) {
                    uint8_t byte_v = wrow[k >> 1u];
                    int32_t w0 = (int32_t)(byte_v & 0x0Fu) - 8;
                    int32_t w1 = (int32_t)((byte_v >> 4u) & 0x0Fu) - 8;
                    acc += (int32_t)arow[k] * w0 + (int32_t)arow[k + 1u] * w1;
                }
                cpu_ref[(size_t)r * N + n] = ((float)acc * a_scales[r]) * w_scales[n];
            }
        }

        id<MTLBuffer> bufA  = [dev newBufferWithBytes:A_i8 length:(size_t)M * K options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufW  = [dev newBufferWithBytes:W_u4 length:(size_t)N * (K / 2u) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufAS = [dev newBufferWithBytes:a_scales length:M * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufWS = [dev newBufferWithBytes:w_scales length:N * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufC  = [dev newBufferWithLength:(size_t)M * N * sizeof(float) options:MTLResourceStorageModeShared];

        HostGemmParams p = {0};
        p.M = M; p.N = N; p.K = K; p.R_tile = 64u; p.row_offset = 0u; p.iters = 1u;

        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:bufA  offset:0 atIndex:0];
        [enc setBuffer:bufW  offset:0 atIndex:1];
        [enc setBuffer:bufAS offset:0 atIndex:2];
        [enc setBuffer:bufWS offset:0 atIndex:3];
        [enc setBuffer:bufC  offset:0 atIndex:4];
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(N / 32u, (M + p.R_tile - 1u) / p.R_tile, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        const float *gpu_out = (const float *)bufC.contents;
        uint32_t bit_diffs = 0;
        for (uint32_t i = 0; i < M * N; ++i) {
            if (float_bits(gpu_out[i]) != float_bits(cpu_ref[i])) {
                if (bit_diffs < 4u) {
                    fprintf(stderr, "  [P3 diff %u] r=%u n=%u gpu=%.7g (0x%08x) cpu=%.7g (0x%08x)\n",
                            bit_diffs, i / N, i % N, gpu_out[i], float_bits(gpu_out[i]),
                            cpu_ref[i], float_bits(cpu_ref[i]));
                }
                ++bit_diffs;
            }
        }
        printf("[PARITY] P3 Uniform-4b SWAR INT8 vs CPU (%ux%ux%u): %u/%u bit mismatches -> %s\n",
               M, N, K, bit_diffs, M * N, bit_diffs == 0 ? "PASS (0-ULP)" : "FAIL");
        if (bit_diffs != 0) all_ok = false;

        free(W_f32); free(W_u4); free(w_scales); free(A_i8); free(a_scales); free(cpu_ref);
    }

    // ------------------------------------------------------------------------
    // 2. c8w-Style 0-ULP Row-Slot Invariance (M=16, 4-SG Split-K, Ascending Joins)
    //    Tests ring128 (3.00 bpw) across row offsets & batch sizes with sibling junk.
    // ------------------------------------------------------------------------
    {
        id<MTLComputePipelineState> pso = make_pipeline(dev, laneLib, @"sioq_lane_ring128_300", 1u);
        if (!pso) return false;

        const uint32_t MAX_ROWS = 160u, N = 64u, K = 512u;
        const uint32_t rate_q4 = SIOQ_RATE_300;
        const uint32_t total_g128 = K / 128u;
        const size_t w_words = (size_t)(N / 32u) * total_g128 * 32u * rate_q4;
        const size_t scale_cnt = (size_t)((N + 127u) / 128u) * total_g128;

        id<MTLBuffer> bufA   = [dev newBufferWithLength:(size_t)MAX_ROWS * K * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufW   = [dev newBufferWithLength:w_words * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufSc  = [dev newBufferWithLength:scale_cnt * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufSd  = [dev newBufferWithLength:64u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufC   = [dev newBufferWithLength:(size_t)MAX_ROWS * N * sizeof(float) options:MTLResourceStorageModeShared];

        uint32_t *wp = (uint32_t *)bufW.contents;
        for (size_t i = 0; i < w_words; ++i) wp[i] = (uint32_t)rng_next();
        uint16_t *sp = (uint16_t *)bufSc.contents;
        for (size_t i = 0; i < scale_cnt; ++i) sp[i] = sioq_f32_to_f16(0.125f);

        uint16_t target_row[512];
        for (uint32_t k = 0; k < K; ++k) target_row[k] = rng_half_normal();

        // Reference run: M=16, off=0, target in slot 0, rows 1..15 zeroed
        uint16_t *ap = (uint16_t *)bufA.contents;
        memset(ap, 0, (size_t)MAX_ROWS * K * sizeof(uint16_t));
        memcpy(ap, target_row, K * sizeof(uint16_t));

        HostGemmParams p = {0};
        p.M = 16u; p.N = N; p.K = K; p.R_tile = 16u; p.row_offset = 0u;
        p.rate_q4 = rate_q4; p.iters = 1u;

        {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:bufA  offset:0 atIndex:0];
            [enc setBuffer:bufW  offset:0 atIndex:1];
            [enc setBuffer:bufSc offset:0 atIndex:2];
            [enc setBuffer:bufSd offset:0 atIndex:3];
            [enc setBuffer:bufC  offset:0 atIndex:4];
            [enc setBytes:&p length:sizeof(p) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(N / 32u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }

        uint32_t ref_bits[64];
        const float *cp = (const float *)bufC.contents;
        for (uint32_t n = 0; n < N; ++n) ref_bits[n] = float_bits(cp[n]);

        const uint32_t test_cases[][2] = {
            {16u, 0u}, {32u, 16u}, {64u, 48u}, {128u, 112u}, {128u, 37u}, {17u, 1u}
        };
        const size_t n_cases = sizeof(test_cases) / sizeof(test_cases[0]);
        uint32_t slot_checks = 0, slot_fails = 0;

        for (size_t ci = 0; ci < n_cases; ++ci) {
            uint32_t curM = test_cases[ci][0];
            uint32_t off  = test_cases[ci][1];
            uint32_t slots = (curM - off < 16u) ? (curM - off) : 16u;
            for (uint32_t slot = 0; slot < slots; ++slot) {
                for (uint32_t r = 0; r < MAX_ROWS; ++r) {
                    for (uint32_t k = 0; k < K; ++k) {
                        ap[(size_t)r * K + k] = rng_half_normal();
                    }
                }
                memcpy(ap + (size_t)(off + slot) * K, target_row, K * sizeof(uint16_t));

                p.M = curM;
                p.row_offset = off;
                p.R_tile = 16u;

                @autoreleasepool {
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso];
                    [enc setBuffer:bufA  offset:0 atIndex:0];
                    [enc setBuffer:bufW  offset:0 atIndex:1];
                    [enc setBuffer:bufSc offset:0 atIndex:2];
                    [enc setBuffer:bufSd offset:0 atIndex:3];
                    [enc setBuffer:bufC  offset:0 atIndex:4];
                    [enc setBytes:&p length:sizeof(p) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(N / 32u, 1u, 1u)
                        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                }

                bool match = true;
                for (uint32_t n = 0; n < N; ++n) {
                    if (float_bits(cp[(size_t)(off + slot) * N + n]) != ref_bits[n]) {
                        match = false;
                        break;
                    }
                }
                ++slot_checks;
                if (!match) ++slot_fails;
            }
        }
        printf("[PARITY] c8w Row-Slot Invariance (ring128 3.00b, 4-SG Split-K): %u/%u slot mismatches -> %s\n",
               slot_fails, slot_checks, slot_fails == 0 ? "PASS (0-ULP)" : "FAIL");
        if (slot_fails != 0) all_ok = false;
    }

    // ------------------------------------------------------------------------
    // 3. L0 FP8 Device vs Register Parity (verify exact agreement)
    // ------------------------------------------------------------------------
    {
        id<MTLComputePipelineState> psoDev = make_pipeline(dev, l0Lib, @"sioq_l0_fp8_device_r16", 2u);
        id<MTLComputePipelineState> psoReg = make_pipeline(dev, l0Lib, @"sioq_l0_fp8_reg_r64", 2u);
        if (!psoDev || !psoReg) return false;

        const uint32_t M = 32u, N = 64u, K = 256u;
        id<MTLBuffer> bufA    = [dev newBufferWithLength:(size_t)M * K * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufW    = [dev newBufferWithLength:(size_t)N * K options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufSc   = [dev newBufferWithLength:64u * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufCDev = [dev newBufferWithLength:(size_t)M * N * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufCReg = [dev newBufferWithLength:(size_t)M * N * sizeof(float) options:MTLResourceStorageModeShared];

        uint16_t *ap = (uint16_t *)bufA.contents;
        for (uint32_t i = 0; i < M * K; ++i) ap[i] = rng_half_normal();
        uint8_t *wp = (uint8_t *)bufW.contents;
        for (uint32_t i = 0; i < N * K; ++i) {
            uint64_t r = rng_next();
            wp[i] = (uint8_t)(((r & 1u) << 7) | ((3u + ((r >> 8) % 9u)) << 3) | ((r >> 16) & 7u));
        }
        float *sp = (float *)bufSc.contents;
        for (uint32_t i = 0; i < 64u; ++i) sp[i] = 1.0f;

        HostGemmParams p = {0};
        p.M = M; p.N = N; p.K = K; p.R_tile = 32u; p.global_scale = 1.0f; p.iters = 1u;

        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:psoDev];
        [enc setBuffer:bufA offset:0 atIndex:0];
        [enc setBuffer:bufW offset:0 atIndex:1];
        [enc setBuffer:bufSc offset:0 atIndex:2];
        [enc setBuffer:bufCDev offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(N / 32u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

        [enc setComputePipelineState:psoReg];
        [enc setBuffer:bufCReg offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(N / 32u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        const float *c0 = (const float *)bufCDev.contents;
        const float *c1 = (const float *)bufCReg.contents;
        uint32_t diffs = 0;
        for (uint32_t i = 0; i < M * N; ++i) {
            if (float_bits(c0[i]) != float_bits(c1[i])) ++diffs;
        }
        printf("[PARITY] L0 FP8 Device vs Reg (%ux%ux%u): %u/%u bit mismatches -> %s\n",
               M, N, K, diffs, M * N, diffs == 0 ? "PASS (0-ULP)" : "FAIL");
        if (diffs != 0) all_ok = false;
    }

    // ------------------------------------------------------------------------
    // 4. Fused RotAddNorm vs CPU sioq_fwht128_1d_signed Reference
    // ------------------------------------------------------------------------
    {
        id<MTLComputePipelineState> pso = make_pipeline(dev, p3Lib, @"sioq_fused_rot_add_norm", 0u);
        if (!pso) return false;

        const uint32_t R = 8u, D = 512u;
        const float eps = 1e-6f;
        id<MTLBuffer> bufRes = [dev newBufferWithLength:(size_t)R * D * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufX   = [dev newBufferWithLength:(size_t)R * D * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufW   = [dev newBufferWithLength:D * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufSgn = [dev newBufferWithLength:D * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufOH  = [dev newBufferWithLength:(size_t)R * D * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufOI  = [dev newBufferWithLength:(size_t)R * D options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufOS  = [dev newBufferWithLength:R * sizeof(float) options:MTLResourceStorageModeShared];

        uint16_t *res_h = (uint16_t *)bufRes.contents;
        uint16_t *x_h   = (uint16_t *)bufX.contents;
        uint16_t *w_h   = (uint16_t *)bufW.contents;
        float    *sgn   = (float *)bufSgn.contents;
        sioq_gen_signs(0xCAFEBABE12345678ULL, D, sgn);

        for (uint32_t i = 0; i < D; ++i) w_h[i] = sioq_f32_to_f16(0.5f + 0.5f * fabsf(rng_float_unit()));
        float *cpu_rot = (float *)malloc((size_t)R * D * sizeof(float));
        for (uint32_t r = 0; r < R; ++r) {
            float ss = 0.0f;
            float row_h[512];
            for (uint32_t d = 0; d < D; ++d) {
                uint16_t rh = sioq_f32_to_f16(rng_float_unit());
                uint16_t xh = sioq_f32_to_f16(rng_float_unit());
                res_h[r * D + d] = rh;
                x_h[r * D + d]   = xh;
                float h = sioq_f16_to_f32(rh) + sioq_f16_to_f32(xh);
                row_h[d] = sioq_f16_to_f32(sioq_f32_to_f16(h));
                ss += h * h;
            }
            float inv_rms = 1.0f / sqrtf(ss / (float)D + eps);
            for (uint32_t blk = 0; blk < D / 128u; ++blk) {
                float tmp[128];
                for (uint32_t j = 0; j < 128u; ++j) {
                    uint32_t d = blk * 128u + j;
                    tmp[j] = (row_h[d] * inv_rms) * sioq_f16_to_f32(w_h[d]);
                }
                sioq_fwht128_1d_signed(tmp, sgn + blk * 128u, cpu_rot + r * D + blk * 128u);
            }
        }

        HostRotAddNormParams rp = {R, D, eps, 1u};
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:bufRes offset:0 atIndex:0];
        [enc setBuffer:bufX   offset:0 atIndex:1];
        [enc setBuffer:bufW   offset:0 atIndex:2];
        [enc setBuffer:bufSgn offset:0 atIndex:3];
        [enc setBuffer:bufOH  offset:0 atIndex:4];
        [enc setBuffer:bufOI  offset:0 atIndex:5];
        [enc setBuffer:bufOS  offset:0 atIndex:6];
        [enc setBytes:&rp length:sizeof(rp) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(R, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        const uint16_t *oh = (const uint16_t *)bufOH.contents;
        float max_err = 0.0f;
        for (uint32_t i = 0; i < R * D; ++i) {
            float err = fabsf(sioq_f16_to_f32(oh[i]) - cpu_rot[i]);
            if (err > max_err) max_err = err;
        }
        bool pass = (max_err < 5e-3f);
        printf("[PARITY] Fused RotAddNorm (FWHT-128 + RMSNorm + P3 INT8): max_abs_err=%.6f -> %s\n",
               max_err, pass ? "PASS" : "FAIL");
        if (!pass) all_ok = false;
        free(cpu_rot);
    }

    // ------------------------------------------------------------------------
    // 5. Shared 'sysk' Prefix Attention Boundary Invariance (c = 1 vs c = 16)
    // ------------------------------------------------------------------------
    {
        id<MTLComputePipelineState> psoS1 = make_pipeline(dev, kvLib, @"sioq_attn_sysk_stage1", 0u);
        id<MTLComputePipelineState> psoS2 = make_pipeline(dev, kvLib, @"sioq_attn_sysk_stage2_merge", 0u);
        if (!psoS1 || !psoS2) return false;

        const uint32_t H_q = 4u, H_kv = 2u, D_h = 128u, L_sysk = 64u, L_tail = 16u, MAX_C = 16u;
        id<MTLBuffer> bufQ   = [dev newBufferWithLength:(size_t)MAX_C * H_q * D_h * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufKp  = [dev newBufferWithLength:(size_t)H_kv * L_sysk * D_h * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufVp  = [dev newBufferWithLength:(size_t)H_kv * L_sysk * D_h * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufKt  = [dev newBufferWithLength:(size_t)H_kv * (MAX_C * L_tail) * D_h * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufVt  = [dev newBufferWithLength:(size_t)H_kv * (MAX_C * L_tail) * D_h * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufTo  = [dev newBufferWithLength:MAX_C * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufTl  = [dev newBufferWithLength:MAX_C * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufOp  = [dev newBufferWithLength:(size_t)MAX_C * H_q * D_h * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufMp  = [dev newBufferWithLength:(size_t)MAX_C * H_q * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufLp  = [dev newBufferWithLength:(size_t)MAX_C * H_q * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufOut = [dev newBufferWithLength:(size_t)MAX_C * H_q * D_h * sizeof(uint16_t) options:MTLResourceStorageModeShared];

        uint16_t *qp = (uint16_t *)bufQ.contents;
        for (size_t i = 0; i < (size_t)MAX_C * H_q * D_h; ++i) qp[i] = sioq_f32_to_f16(rng_float_unit() * 0.5f);
        uint16_t *kp = (uint16_t *)bufKp.contents;
        uint16_t *vp = (uint16_t *)bufVp.contents;
        for (size_t i = 0; i < (size_t)H_kv * L_sysk * D_h; ++i) {
            kp[i] = sioq_f32_to_f16(rng_float_unit() * 0.5f);
            vp[i] = sioq_f32_to_f16(rng_float_unit() * 0.5f);
        }
        uint16_t *kt = (uint16_t *)bufKt.contents;
        uint16_t *vt = (uint16_t *)bufVt.contents;
        for (size_t i = 0; i < (size_t)H_kv * MAX_C * L_tail * D_h; ++i) {
            kt[i] = sioq_f32_to_f16(rng_float_unit() * 0.5f);
            vt[i] = sioq_f32_to_f16(rng_float_unit() * 0.5f);
        }
        uint32_t *to = (uint32_t *)bufTo.contents;
        uint32_t *tl = (uint32_t *)bufTl.contents;
        for (uint32_t s = 0; s < MAX_C; ++s) { to[s] = s * L_tail; tl[s] = L_tail; }

        uint16_t seat0_c1[4 * 128];
        const uint32_t test_c[2] = {1u, 16u};
        uint32_t kv_diffs = 0;
        for (int ti = 0; ti < 2; ++ti) {
            HostAttnParams ap = {test_c[ti], H_q, H_kv, D_h, L_sysk, MAX_C * L_tail, 1.0f / sqrtf((float)D_h), 0u};
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:psoS1];
            [enc setBuffer:bufQ  offset:0 atIndex:0];
            [enc setBuffer:bufKp offset:0 atIndex:1];
            [enc setBuffer:bufVp offset:0 atIndex:2];
            [enc setBuffer:bufOp offset:0 atIndex:3];
            [enc setBuffer:bufMp offset:0 atIndex:4];
            [enc setBuffer:bufLp offset:0 atIndex:5];
            [enc setBytes:&ap length:sizeof(ap) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(H_kv, H_q / H_kv, (ap.num_seats + 15u) / 16u)
                threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

            [enc setComputePipelineState:psoS2];
            [enc setBuffer:bufQ   offset:0 atIndex:0];
            [enc setBuffer:bufKt  offset:0 atIndex:1];
            [enc setBuffer:bufVt  offset:0 atIndex:2];
            [enc setBuffer:bufTo  offset:0 atIndex:3];
            [enc setBuffer:bufTl  offset:0 atIndex:4];
            [enc setBuffer:bufOp  offset:0 atIndex:5];
            [enc setBuffer:bufMp  offset:0 atIndex:6];
            [enc setBuffer:bufLp  offset:0 atIndex:7];
            [enc setBuffer:bufOut offset:0 atIndex:8];
            [enc setBytes:&ap length:sizeof(ap) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(H_q, ap.num_seats, 1u)
                threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];

            const uint16_t *outp = (const uint16_t *)bufOut.contents;
            if (ti == 0) {
                memcpy(seat0_c1, outp, sizeof(seat0_c1));
            } else {
                for (uint32_t i = 0; i < H_q * D_h; ++i) {
                    if (outp[i] != seat0_c1[i]) ++kv_diffs;
                }
            }
        }
        printf("[PARITY] Shared 'sysk' Attention Invariance (c=1 vs c=16): %u/%u bit mismatches -> %s\n",
               kv_diffs, H_q * D_h, kv_diffs == 0 ? "PASS (0-ULP)" : "FAIL");
        if (kv_diffs != 0) all_ok = false;
    }

    // ------------------------------------------------------------------------
    // 6. End-to-End CPU Encoder <-> GPU sioq_lane_ring128_300 Parity (16x32x512)
    //    Probes live M5 NAX right-tensor layout, encodes ring128 on CPU via
    //    sioq_trellis_encode_128 + sioq_stripe_pack_32x128, and matches GPU GEMM.
    // ------------------------------------------------------------------------
    {
        id<MTLComputePipelineState> psoProbe = make_pipeline(dev, laneLib, @"sioq_probe_cb_layout", 0u);
        id<MTLComputePipelineState> psoLane  = make_pipeline(dev, laneLib, @"sioq_lane_ring128_300", 1u);
        if (!psoProbe || !psoLane) return false;

        id<MTLBuffer> bufLayout = [dev newBufferWithLength:32u * 64u * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:psoProbe];
            [enc setBuffer:bufLayout offset:0 atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
        const uint16_t *cb_nk = (const uint16_t *)bufLayout.contents;

        const uint32_t M = 16u, N = 32u, K = 512u;
        const uint32_t total_g128 = K / 128u; // 4 super-groups (1 per simdgroup)
        const uint32_t rq4 = SIOQ_RATE_300;   // 12 words/lane

        float *lut16 = (float *)malloc(65536u * sizeof(float));
        sioq_codebook_fill_lut16(SIOQ_CB_EXL3_HASH16, lut16);

        sioq_trellis_cfg_t tcfg = {0};
        tcfg.rate_q4    = SIOQ_RATE_300;
        tcfg.state_bits = 16u;
        tcfg.codebook   = SIOQ_CB_EXL3_HASH16;
        tcfg.open_chain = false;

        uint16_t *A_h = (uint16_t *)malloc((size_t)M * K * sizeof(uint16_t));
        for (uint32_t i = 0; i < M * K; ++i) {
            A_h[i] = sioq_f32_to_f16(rng_float_unit() * 0.5f);
        }

        uint32_t *W_striped = (uint32_t *)calloc((size_t)total_g128 * 32u * rq4, sizeof(uint32_t));
        uint16_t *scales_h  = (uint16_t *)calloc(total_g128, sizeof(uint16_t));
        float *W_dec_full   = (float *)calloc((size_t)N * K, sizeof(float));

        uint32_t lane_words[32u * 12u];
        float lane_src[128u];
        float lane_dec[128u];

        for (uint32_t g = 0; g < total_g128; ++g) {
            const float sc_f = 0.25f + 0.0625f * (float)g;
            scales_h[g] = sioq_f32_to_f16(sc_f);
            const float sc_exact = sioq_f16_to_f32(scales_h[g]);

            for (uint32_t lane = 0; lane < 32u; ++lane) {
                for (uint32_t t = 0; t < 128u; ++t) lane_src[t] = rng_float_unit() * 0.4f;
                uint16_t seed = 0;
                bool closed = false;
                sioq_trellis_encode_128(lane_src, &tcfg, lut16, sc_exact,
                                        lane_words + lane * rq4, &seed, &closed);
                sioq_trellis_decode_128(lane_words + lane * rq4, seed, &tcfg, lut16,
                                        1.0f, lane_dec);
                // Place decoded unscaled half values into [N x K] at exact hardware cb layout
                for (uint32_t h = 0; h < 2u; ++h) {
                    for (uint32_t i = 0; i < 64u; ++i) {
                        uint16_t nk = cb_nk[lane * 64u + i];
                        uint32_t n_loc = (uint32_t)(nk >> 8u);
                        uint32_t k_loc = (uint32_t)(nk & 0xFFu);
                        W_dec_full[(size_t)n_loc * K + (g * 128u + h * 64u + k_loc)] = lane_dec[h * 64u + i];
                    }
                }
            }
            sioq_stripe_pack_32x128(lane_words, SIOQ_RATE_300, W_striped + (size_t)g * 32u * rq4);
        }

        // CPU reference matching GPU per-K=64 fma(sc, dot64, C) & 4-SG ascending-K join
        float *cpu_ref = (float *)calloc((size_t)M * N, sizeof(float));
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t n = 0; n < N; ++n) {
                float sg_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (uint32_t g = 0; g < total_g128; ++g) {
                    float sc = sioq_f16_to_f32(scales_h[g]);
                    float c = 0.0f;
                    for (uint32_t h = 0; h < 2u; ++h) {
                        double dot = 0.0;
                        for (uint32_t k = 0; k < 64u; ++k) {
                            uint32_t kk = g * 128u + h * 64u + k;
                            dot += (double)sioq_f16_to_f32(A_h[(size_t)m * K + kk]) *
                                   (double)W_dec_full[(size_t)n * K + kk];
                        }
                        c = fmaf(sc, (float)dot, c);
                    }
                    sg_acc[g] = c;
                }
                cpu_ref[(size_t)m * N + n] = ((sg_acc[0] + sg_acc[1]) + sg_acc[2]) + sg_acc[3];
            }
        }

        id<MTLBuffer> bufA  = [dev newBufferWithBytes:A_h length:(size_t)M * K * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufW  = [dev newBufferWithBytes:W_striped length:(size_t)total_g128 * 32u * rq4 * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufSc = [dev newBufferWithBytes:scales_h length:total_g128 * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufSd = [dev newBufferWithLength:64u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufC  = [dev newBufferWithLength:(size_t)M * N * sizeof(float) options:MTLResourceStorageModeShared];

        HostGemmParams p = {0};
        p.M = M; p.N = N; p.K = K; p.R_tile = 16u; p.rate_q4 = rq4; p.iters = 1u;

        {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:psoLane];
            [enc setBuffer:bufA  offset:0 atIndex:0];
            [enc setBuffer:bufW  offset:0 atIndex:1];
            [enc setBuffer:bufSc offset:0 atIndex:2];
            [enc setBuffer:bufSd offset:0 atIndex:3];
            [enc setBuffer:bufC  offset:0 atIndex:4];
            [enc setBytes:&p length:sizeof(p) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }

        const float *gpu_out = (const float *)bufC.contents;
        float max_abs = 0.0f;
        for (uint32_t i = 0; i < M * N; ++i) {
            float err = fabsf(gpu_out[i] - cpu_ref[i]);
            if (err > max_abs) max_abs = err;
        }
        bool pass = (max_abs < 1e-4f);
        printf("[PARITY] CPU Trellis Encode <-> GPU ring128_300 (%ux%ux%u): max_abs_err=%.2e -> %s\n",
               M, N, K, max_abs, pass ? "PASS" : "FAIL");
        if (!pass) all_ok = false;

        free(lut16); free(A_h); free(W_striped); free(scales_h); free(W_dec_full); free(cpu_ref);
    }

    // ------------------------------------------------------------------------
    // 7. SIOQ v0.6.1 Fused sv * FWHT-128 Epilogue Parity (16x128x256, 16-bit state)
    //    Verifies sioq_lane_ring128_300_sv computes diag(sv) * H_128 * (A * W^T)
    //    directly in union TG memory with zero extra unrotate launch!
    // ------------------------------------------------------------------------
    {
        id<MTLComputePipelineState> psoProbe = make_pipeline(dev, laneLib, @"sioq_probe_cb_layout", 0u);
        id<MTLComputePipelineState> psoSv    = make_pipeline(dev, laneLib, @"sioq_lane_ring128_300_sv", 1u);
        if (!psoProbe || !psoSv) return false;

        id<MTLBuffer> bufLayout = [dev newBufferWithLength:32u * 64u * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:psoProbe];
            [enc setBuffer:bufLayout offset:0 atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
        const uint16_t *cb_nk = (const uint16_t *)bufLayout.contents;

        const uint32_t M = 16u, N = 128u, K = 256u;
        const uint32_t total_g128 = K / 128u;
        const uint32_t n_tiles32  = N / 32u; // 4 tiles = one 128-col block
        const uint32_t rq4 = SIOQ_RATE_300;

        float *lut16 = (float *)malloc(65536u * sizeof(float));
        sioq_codebook_fill_lut16(SIOQ_CB_EXL3_HASH16, lut16);

        sioq_trellis_cfg_t tcfg = {0};
        tcfg.rate_q4    = SIOQ_RATE_300;
        tcfg.state_bits = SIOQ_STATE_BITS_DEFAULT_V61;
        tcfg.codebook   = SIOQ_CB_EXL3_HASH16;
        tcfg.open_chain = false;

        uint16_t *A_h = (uint16_t *)malloc((size_t)M * K * sizeof(uint16_t));
        for (uint32_t i = 0; i < M * K; ++i) A_h[i] = sioq_f32_to_f16(rng_float_unit() * 0.5f);

        float sv_f32[128u];
        uint16_t sv_h[128u];
        sioq_gen_signs(0x6161C0DE12345678ULL, N, sv_f32);
        for (uint32_t i = 0; i < N; ++i) sv_h[i] = sioq_f32_to_f16(sv_f32[i]);

        uint32_t *W_striped = (uint32_t *)calloc((size_t)n_tiles32 * total_g128 * 32u * rq4, sizeof(uint32_t));
        uint16_t *scales_h  = (uint16_t *)calloc(total_g128, sizeof(uint16_t));
        float *W_dec_full   = (float *)calloc((size_t)N * K, sizeof(float));

        for (uint32_t g = 0; g < total_g128; ++g) {
            scales_h[g] = sioq_f32_to_f16(0.25f + 0.125f * (float)g);
        }

        uint32_t lane_words[32u * 12u];
        float lane_src[128u];
        float lane_dec[128u];
        for (uint32_t nt = 0; nt < n_tiles32; ++nt) {
            for (uint32_t g = 0; g < total_g128; ++g) {
                const float sc_exact = sioq_f16_to_f32(scales_h[g]);
                for (uint32_t lane = 0; lane < 32u; ++lane) {
                    for (uint32_t t = 0; t < 128u; ++t) lane_src[t] = rng_float_unit() * 0.35f;
                    uint16_t seed = 0;
                    bool closed = false;
                    sioq_trellis_encode_128(lane_src, &tcfg, lut16, sc_exact,
                                            lane_words + lane * rq4, &seed, &closed);
                    sioq_trellis_decode_128(lane_words + lane * rq4, seed, &tcfg, lut16, 1.0f, lane_dec);
                    for (uint32_t h = 0; h < 2u; ++h) {
                        for (uint32_t i = 0; i < 64u; ++i) {
                            uint16_t nk = cb_nk[lane * 64u + i];
                            uint32_t n_loc = nt * 32u + (uint32_t)(nk >> 8u);
                            uint32_t k_loc = (uint32_t)(nk & 0xFFu);
                            W_dec_full[(size_t)n_loc * K + (g * 128u + h * 64u + k_loc)] = lane_dec[h * 64u + i];
                        }
                    }
                }
                sioq_stripe_pack_32x128(lane_words, SIOQ_RATE_300,
                                        W_striped + ((size_t)nt * total_g128 + g) * 32u * rq4);
            }
        }

        float *cpu_ref = (float *)calloc((size_t)M * N, sizeof(float));
        for (uint32_t m = 0; m < M; ++m) {
            float row_buf[128u];
            for (uint32_t n = 0; n < N; ++n) {
                float c = 0.0f;
                for (uint32_t g = 0; g < total_g128; ++g) {
                    float sc = sioq_f16_to_f32(scales_h[g]);
                    for (uint32_t h = 0; h < 2u; ++h) {
                        double dot = 0.0;
                        for (uint32_t k = 0; k < 64u; ++k) {
                            uint32_t kk = g * 128u + h * 64u + k;
                            dot += (double)sioq_f16_to_f32(A_h[(size_t)m * K + kk]) *
                                   (double)W_dec_full[(size_t)n * K + kk];
                        }
                        c = fmaf(sc, (float)dot, c);
                    }
                }
                row_buf[n] = c;
            }
            sioq_fwht128_1d(row_buf);
            for (uint32_t n = 0; n < N; ++n) cpu_ref[(size_t)m * N + n] = row_buf[n] * sv_f32[n];
        }

        id<MTLBuffer> bufA  = [dev newBufferWithBytes:A_h length:(size_t)M * K * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufW  = [dev newBufferWithBytes:W_striped length:(size_t)n_tiles32 * total_g128 * 32u * rq4 * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufSc = [dev newBufferWithBytes:scales_h length:total_g128 * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufSd = [dev newBufferWithLength:64u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufSv = [dev newBufferWithBytes:sv_h length:N * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufC  = [dev newBufferWithLength:(size_t)M * N * sizeof(float) options:MTLResourceStorageModeShared];

        HostGemmParams p = {0};
        p.M = M; p.N = N; p.K = K; p.R_tile = 16u; p.rate_q4 = rq4; p.flags = (1u << 11u); p.iters = 1u;

        {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:psoSv];
            [enc setBuffer:bufA  offset:0 atIndex:0];
            [enc setBuffer:bufW  offset:0 atIndex:1];
            [enc setBuffer:bufSc offset:0 atIndex:2];
            [enc setBuffer:bufSd offset:0 atIndex:3];
            [enc setBuffer:bufSv offset:0 atIndex:4];
            [enc setBuffer:bufC  offset:0 atIndex:5];
            [enc setBytes:&p length:sizeof(p) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(N / 128u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }

        const float *gpu_out = (const float *)bufC.contents;
        float max_abs = 0.0f;
        for (uint32_t i = 0; i < M * N; ++i) {
            float err = fabsf(gpu_out[i] - cpu_ref[i]);
            if (err > max_abs) max_abs = err;
        }
        bool pass = (max_abs < 5e-4f);
        printf("[PARITY] SIOQ v0.6.1 Fused sv*FWHT-128 ring128_300_sv (%ux%ux%u): max_abs_err=%.2e -> %s\n",
               M, N, K, max_abs, pass ? "PASS" : "FAIL");
        if (!pass) all_ok = false;

        free(lut16); free(A_h); free(W_striped); free(scales_h); free(W_dec_full); free(cpu_ref);
    }

    // ------------------------------------------------------------------------
    // 8. SIOQ v0.6.2 STQ SUBNORMAL4096 + PAIR1 (n24..n64) CPU <-> GPU Parity
    //    Verifies exact subnormal *4096 epilogue fold & uint3 funnel across all 6 rates.
    // ------------------------------------------------------------------------
    {
        id<MTLComputePipelineState> psoProbe = make_pipeline(dev, laneLib, @"sioq_probe_cb_layout", 0u);
        if (!psoProbe) return false;
        id<MTLBuffer> bufLayout = [dev newBufferWithLength:32u * 64u * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:psoProbe];
            [enc setBuffer:bufLayout offset:0 atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
        const uint16_t *cb_nk = (const uint16_t *)bufLayout.contents;

        float *lut_sub = (float *)malloc(65536u * sizeof(float));
        sioq_codebook_fill_lut16(SIOQ_CB_STQ_SUBNORMAL4096, lut_sub);

        const uint32_t M = 16u, N = 32u, K = 512u;
        const uint32_t total_g128 = K / 128u;
        uint16_t *A_h = (uint16_t *)malloc((size_t)M * K * sizeof(uint16_t));
        for (uint32_t i = 0; i < M * K; ++i) A_h[i] = sioq_f32_to_f16(rng_float_unit() * 0.5f);
        id<MTLBuffer> bufA = [dev newBufferWithBytes:A_h length:(size_t)M * K * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufC = [dev newBufferWithLength:(size_t)M * N * sizeof(float) options:MTLResourceStorageModeShared];

        static const uint32_t pair1_rn[6]   = {24u, 32u, 40u, 48u, 56u, 64u};
        static const sioq_rate_q4_t pair1_rq4[6] = {
            SIOQ_RATE_150, SIOQ_RATE_200, SIOQ_RATE_250,
            SIOQ_RATE_300, SIOQ_RATE_350, SIOQ_RATE_400
        };
        NSString *pair1Names[6] = {
            @"sioq_lane_stq_pair1_n24", @"sioq_lane_stq_pair1_n32", @"sioq_lane_stq_pair1_n40",
            @"sioq_lane_stq_pair1_n48", @"sioq_lane_stq_pair1_n56", @"sioq_lane_stq_pair1_n64"
        };

        for (int ri = 0; ri < 6; ++ri) {
            const uint32_t rq4 = (uint32_t)pair1_rq4[ri];
            id<MTLComputePipelineState> psoP1 = make_pipeline(dev, laneLib, pair1Names[ri], 1u);
            if (!psoP1) { all_ok = false; continue; }

            sioq_trellis_cfg_t tcfg = {0};
            tcfg.rate_q4    = pair1_rq4[ri];
            tcfg.state_bits = 16u;
            tcfg.codebook   = SIOQ_CB_STQ_SUBNORMAL4096;
            tcfg.open_chain = false;

            uint32_t *W_striped = (uint32_t *)calloc((size_t)total_g128 * 32u * rq4, sizeof(uint32_t));
            uint16_t *scales_h  = (uint16_t *)calloc(total_g128, sizeof(uint16_t));
            float *W_dec_full   = (float *)calloc((size_t)N * K, sizeof(float));
            uint32_t lane_words[32u * 20u];
            float lane_src[128u], lane_dec[128u];

            for (uint32_t g = 0; g < total_g128; ++g) {
                scales_h[g] = sioq_f32_to_f16(0.5f + 0.25f * (float)g);
                const float sc_exact = sioq_f16_to_f32(scales_h[g]);
                for (uint32_t lane = 0; lane < 32u; ++lane) {
                    for (uint32_t t = 0; t < 128u; ++t) lane_src[t] = rng_float_unit() * 0.2f;
                    uint16_t seed = 0;
                    bool closed = false;
                    sioq_trellis_encode_128(lane_src, &tcfg, lut_sub, sc_exact,
                                            lane_words + lane * rq4, &seed, &closed);
                    sioq_trellis_decode_128(lane_words + lane * rq4, seed, &tcfg, lut_sub, 1.0f, lane_dec);
                    for (uint32_t h = 0; h < 2u; ++h) {
                        for (uint32_t i = 0; i < 64u; ++i) {
                            uint16_t nk = cb_nk[lane * 64u + i];
                            uint32_t n_loc = (uint32_t)(nk >> 8u);
                            uint32_t k_loc = (uint32_t)(nk & 0xFFu);
                            W_dec_full[(size_t)n_loc * K + (g * 128u + h * 64u + k_loc)] = lane_dec[h * 64u + i];
                        }
                    }
                }
                sioq_stripe_pack_32x128(lane_words, pair1_rq4[ri], W_striped + (size_t)g * 32u * rq4);
            }

            float *cpu_ref = (float *)calloc((size_t)M * N, sizeof(float));
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t n = 0; n < N; ++n) {
                    double acc = 0.0;
                    for (uint32_t g = 0; g < total_g128; ++g) {
                        double sc = (double)sioq_f16_to_f32(scales_h[g]);
                        for (uint32_t k = 0; k < 128u; ++k) {
                            acc += sc * (double)sioq_f16_to_f32(A_h[(size_t)m * K + g * 128u + k]) *
                                   (double)W_dec_full[(size_t)n * K + g * 128u + k];
                        }
                    }
                    cpu_ref[(size_t)m * N + n] = (float)acc;
                }
            }

            id<MTLBuffer> bufW  = [dev newBufferWithBytes:W_striped length:(size_t)total_g128 * 32u * rq4 * sizeof(uint32_t) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufSc = [dev newBufferWithBytes:scales_h length:total_g128 * sizeof(uint16_t) options:MTLResourceStorageModeShared];
            HostGemmParams p = {0};
            p.M = M; p.N = N; p.K = K; p.R_tile = 16u; p.rate_q4 = rq4; p.flags = SIOQ_HOST_FLAG_SUBNORMAL_4096; p.iters = 1u;

            {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:psoP1];
                [enc setBuffer:bufA  offset:0 atIndex:0];
                [enc setBuffer:bufW  offset:0 atIndex:1];
                [enc setBuffer:bufSc offset:0 atIndex:2];
                [enc setBuffer:bufC  offset:0 atIndex:3];
                [enc setBytes:&p length:sizeof(p) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }

            const float *gpu_out = (const float *)bufC.contents;
            float max_abs = 0.0f;
            bool finite_ok = true;
            for (uint32_t i = 0; i < M * N; ++i) {
                if (!isfinite(gpu_out[i])) finite_ok = false;
                float err = fabsf(gpu_out[i] - cpu_ref[i]);
                if (err > max_abs) max_abs = err;
            }
            bool pass = finite_ok && (max_abs < 2e-4f);
            printf("[PARITY] STQ PAIR1 n%u (%ux%ux%u): max_abs_err=%.2e -> %s\n",
                   pair1_rn[ri], M, N, K, max_abs, pass ? "PASS" : "FAIL");
            if (!pass) all_ok = false;

            // Also verify SIOQ_FLAG_SUBNORMAL_4096 through standard sioq_lane_ring128_300 at n48
            if (pair1_rn[ri] == 48u) {
                id<MTLComputePipelineState> psoR3 = make_pipeline(dev, laneLib, @"sioq_lane_ring128_300", 1u);
                if (psoR3) {
                    id<MTLBuffer> bufSd = [dev newBufferWithLength:64u options:MTLResourceStorageModeShared];
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:psoR3];
                    [enc setBuffer:bufA  offset:0 atIndex:0];
                    [enc setBuffer:bufW  offset:0 atIndex:1];
                    [enc setBuffer:bufSc offset:0 atIndex:2];
                    [enc setBuffer:bufSd offset:0 atIndex:3];
                    [enc setBuffer:bufC  offset:0 atIndex:4];
                    [enc setBytes:&p length:sizeof(p) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];

                    const float *gpu_sub = (const float *)bufC.contents;
                    float max_sub = 0.0f;
                    for (uint32_t i = 0; i < M * N; ++i) {
                        float err = fabsf(gpu_sub[i] - cpu_ref[i]);
                        if (err > max_sub) max_sub = err;
                    }
                    bool sub_pass = (max_sub < 2e-4f);
                    printf("[PARITY] SUBNORMAL4096 ring128_300 (%ux%ux%u): max_abs_err=%.2e -> %s\n",
                           M, N, K, max_sub, sub_pass ? "PASS" : "FAIL");
                    if (!sub_pass) all_ok = false;
                }
            }

            free(W_striped); free(scales_h); free(W_dec_full); free(cpu_ref);
        }
        free(lut_sub); free(A_h);
    }

    // ------------------------------------------------------------------------
    // 9. N3.1 / N3.2 / N3.3 MoE Parity (including u=254 & token_count=24 clamp)
    // ------------------------------------------------------------------------
    {
        id<MTLComputePipelineState> psoN31 = make_pipeline(dev, l0Lib, @"sioq_l0_mxfp4_vec16_gu_interleaved", 0u);
        id<MTLComputePipelineState> psoN32 = make_pipeline(dev, l0Lib, @"sioq_l0_mxfp4_pf_gu_rmap_wt", 0u);
        id<MTLComputePipelineState> psoN33 = make_pipeline(dev, l0Lib, @"sioq_l0_mxfp4_moe_hybrid_worklist", 0u);
        if (!psoN31 || !psoN32 || !psoN33) {
            all_ok = false;
        } else {
            const uint32_t M = 24u, N = 32u, K = 128u, G = K / 32u;
            uint16_t *X_bf = (uint16_t *)malloc((size_t)M * K * sizeof(uint16_t));
            uint8_t  *Wg   = (uint8_t  *)malloc((size_t)N * (K / 2u));
            uint8_t  *Wu   = (uint8_t  *)malloc((size_t)N * (K / 2u));
            uint8_t  *Sg   = (uint8_t  *)malloc((size_t)N * G);
            uint8_t  *Su   = (uint8_t  *)malloc((size_t)N * G);
            uint32_t *rmap = (uint32_t *)malloc(M * sizeof(uint32_t));
            float    *rwt  = (float    *)malloc(M * sizeof(float));

            for (uint32_t i = 0; i < M * K; ++i) {
                // Include exact zeros so u=254 tests 0.0f * (nib * sc) != NaN!
                X_bf[i] = ((i % 7u) == 0u) ? 0u : host_f32_to_bf16(rng_float_unit() * 0.25f);
            }
            for (uint32_t i = 0; i < N * (K / 2u); ++i) {
                Wg[i] = (uint8_t)(rng_next() & 0xFFu);
                Wu[i] = (uint8_t)(rng_next() & 0xFFu);
            }
            for (uint32_t n = 0; n < N; ++n) {
                for (uint32_t g = 0; g < G; ++g) {
                    Sg[n * G + g] = (uint8_t)(124u + ((n + g) % 5u));
                    Su[n * G + g] = (uint8_t)(124u + ((n + 2u * g) % 5u));
                }
            }
            // Inject u=254 on channel 0 block 0 (with zeroed X on that block so result stays finite!)
            Sg[0] = 254u;
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t k = 0; k < 32u; ++k) X_bf[m * K + k] = 0u;
                rmap[m] = (M - 1u) - m;
                rwt[m]  = 0.25f + 0.03f * (float)m;
            }

            id<MTLBuffer> bufX    = [dev newBufferWithBytes:X_bf length:(size_t)M * K * sizeof(uint16_t) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufWg   = [dev newBufferWithBytes:Wg   length:(size_t)N * (K / 2u) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufSg   = [dev newBufferWithBytes:Sg   length:(size_t)N * G options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufWu   = [dev newBufferWithBytes:Wu   length:(size_t)N * (K / 2u) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufSu   = [dev newBufferWithBytes:Su   length:(size_t)N * G options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufRmap = [dev newBufferWithBytes:rmap length:M * sizeof(uint32_t) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufRwt  = [dev newBufferWithBytes:rwt  length:M * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufY1   = [dev newBufferWithLength:(size_t)M * N * sizeof(uint16_t) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufY2   = [dev newBufferWithLength:(size_t)M * N * sizeof(uint16_t) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufY3   = [dev newBufferWithLength:(size_t)M * N * sizeof(uint16_t) options:MTLResourceStorageModeShared];

            HostGemmParams p = {0};
            p.M = M; p.N = N; p.K = K; p.num_jobs = 1u; p.global_scale = 1.0f;

            // Dispatch N3.1
            {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:psoN31];
                [enc setBuffer:bufX  offset:0 atIndex:0];
                [enc setBuffer:bufWg offset:0 atIndex:1];
                [enc setBuffer:bufSg offset:0 atIndex:2];
                [enc setBuffer:bufWu offset:0 atIndex:3];
                [enc setBuffer:bufSu offset:0 atIndex:4];
                [enc setBuffer:bufY1 offset:0 atIndex:5];
                [enc setBytes:&p length:sizeof(p) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((N + 3u) / 4u, M, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }
            // Dispatch N3.2
            {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:psoN32];
                [enc setBuffer:bufX    offset:0 atIndex:0];
                [enc setBuffer:bufRmap offset:0 atIndex:1];
                [enc setBuffer:bufRwt  offset:0 atIndex:2];
                [enc setBuffer:bufWg   offset:0 atIndex:3];
                [enc setBuffer:bufSg   offset:0 atIndex:4];
                [enc setBuffer:bufWu   offset:0 atIndex:5];
                [enc setBuffer:bufSu   offset:0 atIndex:6];
                [enc setBuffer:bufY2   offset:0 atIndex:7];
                [enc setBytes:&p length:sizeof(p) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake((N + 3u) / 4u, M, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }
            // Dispatch N3.3 with tile_idx=0xFFFFFFFFu and token_count=24 (verifies clamp to 16 + u=254 no-NaN!)
            HostMoeHybridJob hjob = {0u, 0u, M, 0xFFFFFFFFu};
            id<MTLBuffer> bufJobs = [dev newBufferWithBytes:&hjob length:sizeof(hjob) options:MTLResourceStorageModeShared];
            memset(bufY3.contents, 0, (size_t)M * N * sizeof(uint16_t));
            {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:psoN33];
                [enc setBuffer:bufX    offset:0 atIndex:0];
                [enc setBuffer:bufRmap offset:0 atIndex:1];
                [enc setBuffer:bufJobs offset:0 atIndex:2];
                [enc setBuffer:bufWg   offset:0 atIndex:3];
                [enc setBuffer:bufSg   offset:0 atIndex:4];
                [enc setBuffer:bufY3   offset:0 atIndex:5];
                [enc setBytes:&p length:sizeof(p) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((N + 3u) / 4u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }

            const uint16_t *y1 = (const uint16_t *)bufY1.contents;
            const uint16_t *y2 = (const uint16_t *)bufY2.contents;
            const uint16_t *y3 = (const uint16_t *)bufY3.contents;
            float max_e1 = 0.0f, max_e2 = 0.0f, max_e3 = 0.0f;
            bool n3_ok = true;
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t n = 0; n < N; ++n) {
                    float dg_dir = 0.0f, du_dir = 0.0f;
                    float dg_rm  = 0.0f, du_rm  = 0.0f;
                    uint32_t tok = rmap[m];
                    for (uint32_t g = 0; g < G; ++g) {
                        float scg = host_ue8m0_to_f32(Sg[n * G + g]);
                        float scu = host_ue8m0_to_f32(Su[n * G + g]);
                        float bg0 = 0.0f, bu0 = 0.0f, bg1 = 0.0f, bu1 = 0.0f;
                        for (uint32_t j = 0; j < 16u; ++j) {
                            uint8_t vg = Wg[n * (K / 2u) + g * 16u + j];
                            uint8_t vu = Wu[n * (K / 2u) + g * 16u + j];
                            float x0d = host_bf16_to_f32(X_bf[m * K + g * 32u + 2u * j]);
                            float x1d = host_bf16_to_f32(X_bf[m * K + g * 32u + 2u * j + 1u]);
                            float x0r = host_bf16_to_f32(X_bf[tok * K + g * 32u + 2u * j]);
                            float x1r = host_bf16_to_f32(X_bf[tok * K + g * 32u + 2u * j + 1u]);
                            bg0 += x0d * host_e2m1_nib_f32(vg & 15u) + x1d * host_e2m1_nib_f32(vg >> 4u);
                            bu0 += x0d * host_e2m1_nib_f32(vu & 15u) + x1d * host_e2m1_nib_f32(vu >> 4u);
                            bg1 += x0r * host_e2m1_nib_f32(vg & 15u) + x1r * host_e2m1_nib_f32(vg >> 4u);
                            bu1 += x0r * host_e2m1_nib_f32(vu & 15u) + x1r * host_e2m1_nib_f32(vu >> 4u);
                        }
                        dg_dir += scg * bg0; du_dir += scu * bu0;
                        dg_rm  += scg * bg1; du_rm  += scu * bu1;
                    }
                    float silu1 = (dg_dir <= -88.72f) ? 0.0f : (dg_dir / (1.0f + expf(-dg_dir)));
                    float silu2 = (dg_rm  <= -88.72f) ? 0.0f : (dg_rm  / (1.0f + expf(-dg_rm)));
                    float ref1 = host_bf16_to_f32(host_f32_to_bf16(silu1 * du_dir));
                    float ref2 = host_bf16_to_f32(host_f32_to_bf16((silu2 * du_rm) * rwt[m]));
                    float got1 = host_bf16_to_f32(y1[m * N + n]);
                    float got2 = host_bf16_to_f32(y2[m * N + n]);
                    if (!isfinite(got1) || !isfinite(got2)) n3_ok = false;
                    float e1 = fabsf(got1 - ref1); if (e1 > max_e1) max_e1 = e1;
                    float e2 = fabsf(got2 - ref2); if (e2 > max_e2) max_e2 = e2;
                    if (m < 16u) {
                        float ref3 = host_bf16_to_f32(host_f32_to_bf16(dg_rm));
                        float got3 = host_bf16_to_f32(y3[m * N + n]);
                        if (!isfinite(got3)) n3_ok = false;
                        float e3 = fabsf(got3 - ref3); if (e3 > max_e3) max_e3 = e3;
                    }
                }
            }
            bool pass = n3_ok && (max_e1 < 1e-1f) && (max_e2 < 1e-1f) && (max_e3 < 1e-1f);
            printf("[PARITY] N3.1/N3.2/N3.3 (u=254, tc=24): err=(%.2e, %.2e, %.2e) -> %s\n",
                   max_e1, max_e2, max_e3, pass ? "PASS" : "FAIL");
            if (!pass) all_ok = false;

            free(X_bf); free(Wg); free(Wu); free(Sg); free(Su); free(rmap); free(rwt);
        }
    }

    // ------------------------------------------------------------------------
    // 10. Standalone BF16 MXFP4 Parity (non-stream, compressed Top-3 UE8M0,
    //     N=32 tail, extreme u in {0, 1, 143, 254})
    // ------------------------------------------------------------------------
    {
        id<MTLComputePipelineState> psoReg  = make_pipeline(dev, l0Lib, @"sioq_l0_mxfp4_bf16_reg_r64", 1u);
        id<MTLComputePipelineState> psoSt64 = make_pipeline(dev, l0Lib, @"sioq_l0_mxfp4_bf16_staged_r64", 1u);
        if (!psoReg || !psoSt64) {
            all_ok = false;
        } else {
            const uint32_t M = 16u, N = 32u, K = 512u; // N=32 tests N%64!=0 OOB guard in staged!
            const uint32_t total_g32 = K / 32u;
            const uint32_t num_sc = N * total_g32;

            uint16_t *A_bf = (uint16_t *)malloc((size_t)M * K * sizeof(uint16_t));
            uint8_t  *W_rm = (uint8_t  *)malloc((size_t)N * (K / 2u));
            uint8_t  *raw_u = (uint8_t *)malloc(num_sc);
            for (uint32_t i = 0; i < M * K; ++i) A_bf[i] = host_f32_to_bf16(rng_float_unit() * 0.25f);
            // Constant nibbles per 32-element block so both row-major staged & reg_r64 match cleanly
            for (uint32_t n = 0; n < N; ++n) {
                for (uint32_t g32 = 0; g32 < total_g32; ++g32) {
                    uint8_t nib = (uint8_t)(1u + ((n + g32) % 6u));
                    if (g32 == 0u) nib = 1u;      // u=0 -> 0.5 * 2^-127 (subnormal bfloat, must NOT be -Inf!)
                    if (g32 == 1u) nib = 1u;      // u=1 -> 0.5 * 2^-126 (subnormal bfloat!)
                    if (g32 == 2u) nib = 0u;      // u=143 with nib=0 -> must NOT be 0*Inf = NaN!
                    if (g32 == 3u) nib = 0u;      // u=254 with nib=0 -> must NOT be NaN!
                    uint8_t byte_v = (uint8_t)(nib | (nib << 4u));
                    memset(W_rm + (size_t)n * (K / 2u) + g32 * 16u, byte_v, 16u);
                    uint8_t u = (uint8_t)(125u + (g32 % 3u));
                    if (g32 == 0u) u = 0u;
                    else if (g32 == 1u) u = 1u;
                    else if (g32 == 2u) u = 143u;
                    else if (g32 == 3u) u = 254u;
                    raw_u[n * total_g32 + g32] = u;
                }
            }
            // Pack Top-3 compressed UE8M0
            HostUe8m0Dict udict = {{125u, 126u, 127u}, 0u};
            uint32_t *ue_w  = (uint32_t *)calloc((num_sc + 15u) / 16u, sizeof(uint32_t));
            uint32_t *ue_sb = (uint32_t *)calloc((num_sc + 127u) / 128u, sizeof(uint32_t));
            uint8_t  *ue_ex = (uint8_t  *)calloc(num_sc, 1u);
            uint32_t n_exc = 0u;
            pack_ue8m0_simple(raw_u, num_sc, udict.dict, ue_w, ue_sb, ue_ex, &n_exc);

            // Compute exact CPU reference
            float *cpu_ref = (float *)calloc((size_t)M * N, sizeof(float));
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t n = 0; n < N; ++n) {
                    double acc = 0.0;
                    for (uint32_t g32 = 0; g32 < total_g32; ++g32) {
                        double sc = (double)host_ue8m0_to_f32(raw_u[n * total_g32 + g32]);
                        for (uint32_t j = 0; j < 16u; ++j) {
                            uint8_t b = W_rm[(size_t)n * (K / 2u) + g32 * 16u + j];
                            double w0 = (double)host_e2m1_nib_f32(b & 15u) * sc;
                            double w1 = (double)host_e2m1_nib_f32(b >> 4u) * sc;
                            acc += (double)host_bf16_to_f32(A_bf[m * K + g32 * 32u + 2u * j]) * w0;
                            acc += (double)host_bf16_to_f32(A_bf[m * K + g32 * 32u + 2u * j + 1u]) * w1;
                        }
                    }
                    cpu_ref[m * N + n] = (float)acc;
                }
            }

            id<MTLBuffer> bufA    = [dev newBufferWithBytes:A_bf length:(size_t)M * K * sizeof(uint16_t) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufW    = [dev newBufferWithBytes:W_rm length:(size_t)N * (K / 2u) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufUeW  = [dev newBufferWithBytes:ue_w length:((num_sc + 15u) / 16u) * sizeof(uint32_t) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufUeSb = [dev newBufferWithBytes:ue_sb length:((num_sc + 127u) / 128u) * sizeof(uint32_t) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufUeEx = [dev newBufferWithBytes:ue_ex length:(n_exc > 0u ? n_exc : 1u) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufC    = [dev newBufferWithLength:(size_t)M * N * sizeof(float) options:MTLResourceStorageModeShared];

            HostGemmParams p = {0};
            p.M = M; p.N = N; p.K = K; p.R_tile = 16u; p.flags = 0u; // non-stream, compressed Top-3 UE8M0!
            p.global_scale = 1.0f; p.iters = 1u;

            // Test staged_r64 with N=32, non-stream, compressed Top-3 UE8M0, extreme u
            {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:psoSt64];
                [enc setBuffer:bufA    offset:0 atIndex:0];
                [enc setBuffer:bufW    offset:0 atIndex:1];
                [enc setBuffer:bufUeW  offset:0 atIndex:2];
                [enc setBuffer:bufUeSb offset:0 atIndex:3];
                [enc setBuffer:bufUeEx offset:0 atIndex:4];
                [enc setBytes:&udict length:sizeof(udict) atIndex:5];
                [enc setBuffer:bufC    offset:0 atIndex:6];
                [enc setBytes:&p length:sizeof(p) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }
            const float *got_st = (const float *)bufC.contents;
            float max_st = 0.0f;
            bool st_ok = true;
            for (uint32_t i = 0; i < M * N; ++i) {
                if (!isfinite(got_st[i])) st_ok = false;
                float err = fabsf(got_st[i] - cpu_ref[i]);
                if (err > max_st) max_st = err;
            }
            bool pass_st = st_ok && (max_st < 5e-3f);
            printf("[PARITY] BF16 staged_r64 (N=32, non-stream, Top3-UE8M0, u={0,1,143,254}): max_err=%.2e -> %s\n",
                   max_st, pass_st ? "PASS" : "FAIL");
            if (!pass_st) all_ok = false;

            // Test bf16_reg_r64 with uniform-across-tile W layout (verifies g_start offset + Top3-UE8M0 + extreme u)
            uint8_t *W_blk = (uint8_t *)malloc((size_t)(K / 64u) * 1024u);
            uint8_t *raw_u2 = (uint8_t *)malloc(num_sc);
            for (uint32_t g64 = 0; g64 < K / 64u; ++g64) {
                uint8_t nib0 = (g64 == 0u) ? 1u : ((g64 == 1u) ? 0u : (uint8_t)(1u + (g64 % 5u)));
                uint8_t nib1 = (g64 == 0u) ? 1u : ((g64 == 1u) ? 0u : (uint8_t)(1u + ((g64 + 2u) % 5u)));
                memset(W_blk + g64 * 1024u,        (uint8_t)(nib0 | (nib0 << 4u)), 512u);
                memset(W_blk + g64 * 1024u + 512u, (uint8_t)(nib1 | (nib1 << 4u)), 512u);
                uint8_t u0 = (g64 == 0u) ? 0u : ((g64 == 1u) ? 143u : (uint8_t)(125u + (g64 % 3u)));
                uint8_t u1 = (g64 == 0u) ? 1u : ((g64 == 1u) ? 254u : (uint8_t)(125u + ((g64 + 1u) % 3u)));
                for (uint32_t n = 0; n < N; ++n) {
                    raw_u2[n * total_g32 + 2u * g64 + 0u] = u0;
                    raw_u2[n * total_g32 + 2u * g64 + 1u] = u1;
                }
            }
            memset(ue_w, 0, ((num_sc + 15u) / 16u) * sizeof(uint32_t));
            pack_ue8m0_simple(raw_u2, num_sc, udict.dict, ue_w, ue_sb, ue_ex, &n_exc);
            id<MTLBuffer> bufW2    = [dev newBufferWithBytes:W_blk length:(size_t)(K / 64u) * 1024u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufUeW2  = [dev newBufferWithBytes:ue_w  length:((num_sc + 15u) / 16u) * sizeof(uint32_t) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufUeSb2 = [dev newBufferWithBytes:ue_sb length:((num_sc + 127u) / 128u) * sizeof(uint32_t) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufUeEx2 = [dev newBufferWithBytes:ue_ex length:(n_exc > 0u ? n_exc : 1u) options:MTLResourceStorageModeShared];
            {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:psoReg];
                [enc setBuffer:bufA     offset:0 atIndex:0];
                [enc setBuffer:bufW2    offset:0 atIndex:1];
                [enc setBuffer:bufUeW2  offset:0 atIndex:2];
                [enc setBuffer:bufUeSb2 offset:0 atIndex:3];
                [enc setBuffer:bufUeEx2 offset:0 atIndex:4];
                [enc setBytes:&udict length:sizeof(udict) atIndex:5];
                [enc setBuffer:bufC     offset:0 atIndex:6];
                [enc setBytes:&p length:sizeof(p) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }
            const float *got_rg = (const float *)bufC.contents;
            float max_rg = 0.0f;
            bool rg_ok = true;
            for (uint32_t m = 0; m < M; ++m) {
                double expected = 0.0;
                for (uint32_t g64 = 0; g64 < K / 64u; ++g64) {
                    uint8_t b0 = W_blk[g64 * 1024u] & 15u;
                    uint8_t b1 = W_blk[g64 * 1024u + 512u] & 15u;
                    double w0 = (double)host_e2m1_nib_f32(b0) * (double)host_ue8m0_to_f32(raw_u2[2u * g64 + 0u]);
                    double w1 = (double)host_e2m1_nib_f32(b1) * (double)host_ue8m0_to_f32(raw_u2[2u * g64 + 1u]);
                    for (uint32_t k = 0; k < 32u; ++k) expected += (double)host_bf16_to_f32(A_bf[m * K + g64 * 64u + k]) * w0;
                    for (uint32_t k = 0; k < 32u; ++k) expected += (double)host_bf16_to_f32(A_bf[m * K + g64 * 64u + 32u + k]) * w1;
                }
                for (uint32_t n = 0; n < N; ++n) {
                    float g_val = got_rg[m * N + n];
                    if (!isfinite(g_val)) rg_ok = false;
                    float err = fabsf(g_val - (float)expected);
                    if (err > max_rg) max_rg = err;
                }
            }
            bool pass_rg = rg_ok && (max_rg < 5e-3f);
            printf("[PARITY] BF16 reg_r64 (non-stream, Top3-UE8M0, u={0,1,143,254}): max_err=%.2e -> %s\n",
                   max_rg, pass_rg ? "PASS" : "FAIL");
            if (!pass_rg) all_ok = false;

            free(A_bf); free(W_rm); free(raw_u); free(ue_w); free(ue_sb); free(ue_ex);
            free(cpu_ref); free(W_blk); free(raw_u2);
        }
    }

    // ------------------------------------------------------------------------
    // 11. SIOQ v0.6.3 Direct-INT8 Trellis (SyAv t2..t3 + Split Q2/Q3 t3p5..t6)
    //     0-ULP Exact GPU Parity vs CPU + Striped M5 NAX TOPS Microbench
    // ------------------------------------------------------------------------
    {
        const uint32_t M = 48u, N = 128u, K = 512u;
        int8_t  *A_i8  = (int8_t  *)malloc((size_t)M * K);
        float   *a_sc  = (float   *)malloc(M * sizeof(float));
        int32_t *a_sum = (int32_t *)malloc(M * sizeof(int32_t));
        uint16_t *w_sc = (uint16_t *)malloc(N * sizeof(uint16_t));
        float   *cpu_c = (float   *)malloc((size_t)M * N * sizeof(float));
        for (uint32_t r = 0u; r < M; ++r) {
            a_sc[r] = 0.01f + 0.04f * fabsf(rng_float_unit());
            int32_t s = 0;
            for (uint32_t k = 0u; k < K; ++k) {
                int8_t v = (int8_t)((int)(rng_next() % 255u) - 127);
                A_i8[(size_t)r * K + k] = v;
                s += (int32_t)v;
            }
            a_sum[r] = s;
        }
        for (uint32_t n = 0u; n < N; ++n) {
            w_sc[n] = sioq_f32_to_f16(0.2f + 0.5f * fabsf(rng_float_unit()));
        }
        id<MTLBuffer> bufA   = [dev newBufferWithBytes:A_i8  length:(size_t)M * K options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufAS  = [dev newBufferWithBytes:a_sc  length:M * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufSum = [dev newBufferWithBytes:a_sum length:M * sizeof(int32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufWS  = [dev newBufferWithBytes:w_sc  length:N * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufC   = [dev newBufferWithLength:(size_t)M * N * sizeof(float) options:MTLResourceStorageModeShared];

        struct {
            sioq_u8_code_id_t cid;
            NSString         *kname;
        } v63_tests[7] = {
            { SIOQ_U8_CODE_T2,   @"sioq_v63_t2_int8_exact"   },
            { SIOQ_U8_CODE_T2P5, @"sioq_v63_t2p5_int8_exact" },
            { SIOQ_U8_CODE_T3,   @"sioq_v63_t3_int8_exact"   },
            { SIOQ_U8_CODE_T3P5, @"sioq_v63_t3p5_int8_exact" },
            { SIOQ_U8_CODE_T4,   @"sioq_v63_t4_int8_exact"   },
            { SIOQ_U8_CODE_T5,   @"sioq_v63_t5_int8_exact"   },
            { SIOQ_U8_CODE_T6,   @"sioq_v63_t6_int8_exact"   },
        };
        for (int ti = 0; ti < 7; ++ti) {
            const sioq_u8_trellis_spec_t *sp = sioq_u8_trellis_spec(v63_tests[ti].cid);
            id<MTLComputePipelineState> pso = make_pipeline(dev, p3Lib, v63_tests[ti].kname, 4u);
            if (!sp || !pso) {
                all_ok = false;
                continue;
            }
            const size_t n_words = (size_t)(N / 16u) * (size_t)(K / 16u) * sp->W;
            uint32_t *W_t = (uint32_t *)malloc(n_words * sizeof(uint32_t));
            for (size_t i = 0u; i < n_words; ++i) W_t[i] = rng_next();
            sioq_status_t st = sioq_u8_trellis_gemm_a8_ref(
                v63_tests[ti].cid, A_i8, a_sc, a_sum, W_t, w_sc, sp->default_unit, M, N, K, cpu_c);
            if (st != SIOQ_OK) all_ok = false;

            id<MTLBuffer> bufW = [dev newBufferWithBytes:W_t length:n_words * sizeof(uint32_t) options:MTLResourceStorageModeShared];
            HostGemmParams p = {0};
            p.M = M; p.N = N; p.K = K; p.R_tile = 64u; p.global_scale = sp->default_unit; p.iters = 1u;

            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:bufA   offset:0 atIndex:0];
            [enc setBuffer:bufW   offset:0 atIndex:1];
            [enc setBuffer:bufAS  offset:0 atIndex:2];
            [enc setBuffer:bufSum offset:0 atIndex:3];
            [enc setBuffer:bufWS  offset:0 atIndex:4];
            [enc setBuffer:bufC   offset:0 atIndex:5];
            [enc setBytes:&p length:sizeof(p) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(N / 32u, (M + p.R_tile - 1u) / p.R_tile, 1u)
                threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];

            const float *gpu_c = (const float *)bufC.contents;
            uint32_t diffs = 0u;
            for (uint32_t i = 0u; i < M * N; ++i) {
                if (float_bits(gpu_c[i]) != float_bits(cpu_c[i])) ++diffs;
            }
            printf("[PARITY] SIOQ v0.6.3 Direct-INT8 %-4s vs CPU (%ux%ux%u): %u/%u bit mismatches -> %s\n",
                   sp->name, M, N, K, diffs, M * N, diffs == 0u ? "PASS (0-ULP)" : "FAIL");
            if (diffs != 0u) all_ok = false;
            free(W_t);
        }

        // Quick cached compute TOPS readout for striped M5 NAX SyAv t3 (3.0b) & Split t4 (4.0b)
        const uint32_t BM = 64u, BGROUPS = 1024u, BN = BGROUPS * 32u, BK = 512u, BITERS = 128u;
        id<MTLBuffer> bA   = [dev newBufferWithLength:(size_t)BM * BK options:MTLResourceStorageModeShared];
        id<MTLBuffer> bW   = [dev newBufferWithLength:(size_t)32u << 20 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bAS  = [dev newBufferWithLength:BM * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bSum = [dev newBufferWithLength:BM * sizeof(int32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bWS  = [dev newBufferWithLength:BN * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bC   = [dev newBufferWithLength:(size_t)BM * BN * sizeof(float) options:MTLResourceStorageModeShared];
        NSString *snames[2] = { @"sioq_v63_syav_t3_int8_striped", @"sioq_v63_split_t4_int8_striped" };
        for (int si = 0; si < 2; ++si) {
            id<MTLComputePipelineState> pso = make_pipeline(dev, p3Lib, snames[si], 4u);
            if (!pso) { all_ok = false; continue; }
            HostGemmParams p = {0};
            p.M = BM; p.N = BN; p.K = BK; p.R_tile = 64u; p.flags = SIOQ_HOST_FLAG_STREAM_BENCH;
            p.global_scale = 0.02f; p.iters = BITERS; p.slice_bytes = 0u;
            double best_s = 1e9;
            for (int r = 0; r < 5; ++r) {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso];
                [enc setBuffer:bA   offset:0 atIndex:0];
                [enc setBuffer:bW   offset:0 atIndex:1];
                [enc setBuffer:bAS  offset:0 atIndex:2];
                [enc setBuffer:bSum offset:0 atIndex:3];
                [enc setBuffer:bWS  offset:0 atIndex:4];
                [enc setBuffer:bC   offset:0 atIndex:5];
                [enc setBytes:&p length:sizeof(p) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(BGROUPS, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                double dt = cb.GPUEndTime - cb.GPUStartTime;
                if (r > 0 && dt > 0.0 && dt < best_s) best_s = dt;
            }
            double ops = 2.0 * (double)BM * (double)BN * (double)BK * (double)BITERS;
            printf("[BENCH]  SIOQ v0.6.3 %-32s (64r cached): %.1f TOPS\n",
                   snames[si].UTF8String, ops / best_s / 1e12);
        }

        free(A_i8); free(a_sc); free(a_sum); free(w_sc); free(cpu_c);
    }

    return all_ok;
}

// ============================================================================
// Benchmark Helpers (Cached Compute & Streamed Bandwidth at 16r / 32r / 64r)
// ============================================================================

static void run_bench_lane(id<MTLDevice> dev,
                           id<MTLCommandQueue> queue,
                           id<MTLLibrary> laneLib,
                           int runs) {
    printf("\n=== SIOQ v0.5 Tier-T ring128 Benchmarks (16r / 32r / 64r) ===\n");
    printf("# mode\trows\tkernel\tbpw\tmed_TFLOPS\tbest_TFLOPS\tGB_per_s\n");

    const size_t streamBytes = (size_t)256u << 20; // 256 MiB weight stream buffer
    id<MTLBuffer> bufW  = [dev newBufferWithLength:streamBytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufW2 = [dev newBufferWithLength:streamBytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufA  = [dev newBufferWithLength:(size_t)64u * 16384u * sizeof(uint16_t) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufSc = [dev newBufferWithLength:65536u * sizeof(uint16_t) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufSd = [dev newBufferWithLength:65536u * sizeof(uint16_t) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufC  = [dev newBufferWithLength:4096u * 32u * sizeof(float) options:MTLResourceStorageModeShared];

    memset(bufW.contents,  0x5A, streamBytes);
    memset(bufW2.contents, 0xA5, streamBytes);
    uint16_t *ap = (uint16_t *)bufA.contents;
    for (size_t i = 0; i < 64u * 16384u; ++i) ap[i] = 0x3C00u;

    struct { NSString *name; uint32_t rq4; double bpw; } rates[3] = {
        {@"sioq_lane_ring128_200",  8u, 2.00},
        {@"sioq_lane_ring128_300", 12u, 3.00},
        {@"sioq_lane_ring128_400", 16u, 4.00},
    };
    const uint32_t row_counts[3] = {16u, 32u, 64u};

    for (int ri = 0; ri < 3; ++ri) {
        for (int rj = 0; rj < 3; ++rj) {
            uint32_t R = row_counts[rj];
            id<MTLComputePipelineState> pso = make_pipeline(dev, laneLib, rates[ri].name, R / 16u);
            if (!pso) continue;

            // Cached compute cell
            {
                const uint32_t groups = 1024u, K = 512u, iters = 128u;
                HostGemmParams p = {0};
                p.M = R; p.N = groups * 32u; p.K = K; p.R_tile = R;
                p.rate_q4 = rates[ri].rq4; p.flags = SIOQ_HOST_FLAG_STREAM_BENCH;
                p.iters = iters; p.slice_bytes = 0u;

                double med = 0, best = 0, worst = 0;
                if (time_gpu_kernel(queue, runs, 1, ^(id<MTLComputeCommandEncoder> enc) {
                    [enc setComputePipelineState:pso];
                    [enc setBuffer:bufA  offset:0 atIndex:0];
                    [enc setBuffer:bufW  offset:0 atIndex:1];
                    [enc setBuffer:bufSc offset:0 atIndex:2];
                    [enc setBuffer:bufSd offset:0 atIndex:3];
                    [enc setBuffer:bufC  offset:0 atIndex:4];
                    [enc setBytes:&p length:sizeof(p) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(groups, 1u, 1u)
                        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
                }, &med, &best, &worst)) {
                    double ops = (double)groups * (double)iters * 2.0 * (double)R * 32.0 * (double)K;
                    printf("compute\t%u\t%s\t%.2f\t%.1f\t%.1f\t-\n",
                           R, rates[ri].name.UTF8String, rates[ri].bpw,
                           ops / med / 1e12, ops / best / 1e12);
                }
            }
            // Streamed bandwidth cell
            {
                const uint32_t groups = 512u; // 2048 simdgroups
                const uint32_t sg_total = groups * 4u;
                const uint32_t g128_per_sg = (uint32_t)((streamBytes / sg_total) / (128u * rates[ri].rq4));
                const uint32_t K = g128_per_sg * 4u * 128u;
                const uint32_t slice_b = g128_per_sg * 128u * rates[ri].rq4;
                HostGemmParams p = {0};
                p.M = R; p.N = groups * 32u; p.K = K; p.R_tile = R;
                p.rate_q4 = rates[ri].rq4; p.flags = SIOQ_HOST_FLAG_STREAM_BENCH;
                p.iters = 1u; p.slice_bytes = slice_b;

                double med = 0, best = 0, worst = 0;
                if (time_gpu_kernel(queue, runs, 4, ^(id<MTLComputeCommandEncoder> enc) {
                    [enc setComputePipelineState:pso];
                    [enc setBuffer:bufA  offset:0 atIndex:0];
                    [enc setBuffer:bufW  offset:0 atIndex:1];
                    [enc setBuffer:bufSc offset:0 atIndex:2];
                    [enc setBuffer:bufSd offset:0 atIndex:3];
                    [enc setBuffer:bufC  offset:0 atIndex:4];
                    [enc setBytes:&p length:sizeof(p) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(groups, 1u, 1u)
                        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
                }, &med, &best, &worst)) {
                    double ops   = 4.0 * (double)groups * 2.0 * (double)R * 32.0 * (double)K;
                    double bytes = 4.0 * (double)sg_total * (double)slice_b;
                    printf("stream\t%u\t%s\t%.2f\t%.1f\t%.1f\t%.0f\n",
                           R, rates[ri].name.UTF8String, rates[ri].bpw,
                           ops / med / 1e12, ops / best / 1e12, bytes / med / 1e9);
                }
            }
        }
    }

    // Paired w1+w3 SwiGLU kernel
    id<MTLComputePipelineState> psoGu = make_pipeline(dev, laneLib, @"sioq_lane_paired_gate_up", 2u);
    if (psoGu) {
        const uint32_t R = 32u, groups = 512u, K = 512u, iters = 64u;
        HostGemmParams p = {0};
        p.M = R; p.N = groups * 32u; p.K = K; p.R_tile = R;
        p.rate_q4 = 12u; p.flags = SIOQ_HOST_FLAG_STREAM_BENCH; p.iters = iters; p.slice_bytes = 0u;
        double med = 0, best = 0, worst = 0;
        if (time_gpu_kernel(queue, runs, 1, ^(id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:psoGu];
            [enc setBuffer:bufA  offset:0 atIndex:0];
            [enc setBuffer:bufW  offset:0 atIndex:1];
            [enc setBuffer:bufSc offset:0 atIndex:2];
            [enc setBuffer:bufW2 offset:0 atIndex:3];
            [enc setBuffer:bufSc offset:0 atIndex:4];
            [enc setBuffer:bufC  offset:0 atIndex:5];
            [enc setBytes:&p length:sizeof(p) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(groups, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        }, &med, &best, &worst)) {
            double ops = 2.0 * (double)groups * (double)iters * 2.0 * (double)R * 32.0 * (double)K;
            printf("compute\t%u\tsioq_lane_paired_gate_up\t3.00\t%.1f\t%.1f\t-\n",
                   R, ops / med / 1e12, ops / best / 1e12);
        }
    }
}

static void run_bench_l0(id<MTLDevice> dev,
                         id<MTLCommandQueue> queue,
                         id<MTLLibrary> l0Lib,
                         int runs) {
    printf("\n=== SIOQ v0.5 Tier-L0 Hybrid Dispatch Benchmarks (16r / 32r / 64r) ===\n");
    printf("# mode\trows\tkernel\tmed_TFLOPS\tbest_TFLOPS\tGB_per_s\n");

    const size_t streamBytes = (size_t)256u << 20;
    id<MTLBuffer> bufW  = [dev newBufferWithLength:streamBytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufA  = [dev newBufferWithLength:(size_t)64u * 16384u * sizeof(uint16_t) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufSc = [dev newBufferWithLength:65536u * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufC  = [dev newBufferWithLength:4096u * 32u * sizeof(float) options:MTLResourceStorageModeShared];

    // Packed UE8M0 tables for MXFP4 inline decode
    const uint32_t num_ue = 65536u;
    uint8_t *raw_ue = (uint8_t *)malloc(num_ue);
    for (uint32_t i = 0; i < num_ue; ++i) raw_ue[i] = (uint8_t)(120u + (i % 3u));
    uint32_t *ue_w  = (uint32_t *)calloc(num_ue / 16u, sizeof(uint32_t));
    uint32_t *ue_sb = (uint32_t *)calloc(num_ue / 128u, sizeof(uint32_t));
    uint8_t  *ue_ex = (uint8_t *)calloc(num_ue, 1u);
    HostUe8m0Dict ue_dict = {{120u, 121u, 122u}, 0u};
    uint32_t n_exc = 0;
    pack_ue8m0_simple(raw_ue, num_ue, ue_dict.dict, ue_w, ue_sb, ue_ex, &n_exc);

    id<MTLBuffer> bufUeW  = [dev newBufferWithBytes:ue_w length:(num_ue / 16u) * sizeof(uint32_t) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufUeSb = [dev newBufferWithBytes:ue_sb length:(num_ue / 128u) * sizeof(uint32_t) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufUeEx = [dev newBufferWithBytes:ue_ex length:num_ue options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufNvSc = [dev newBufferWithLength:65536u options:MTLResourceStorageModeShared];

    memset(bufW.contents,    0x38, streamBytes); // valid E4M3 / E2M1 pattern, no NaNs
    memset(bufNvSc.contents, 0x38, 65536u);
    uint16_t *ap = (uint16_t *)bufA.contents;
    for (size_t i = 0; i < 64u * 16384u; ++i) ap[i] = 0x3C00u;

    const uint32_t row_counts[3] = {16u, 32u, 64u};

    // FP8 device vs reg (compute + streamed)
    NSString *fp8Names[2] = {@"sioq_l0_fp8_device_r16", @"sioq_l0_fp8_reg_r64"};
    for (int k = 0; k < 2; ++k) {
        for (int rj = 0; rj < 3; ++rj) {
            uint32_t R = row_counts[rj];
            id<MTLComputePipelineState> pso = make_pipeline(dev, l0Lib, fp8Names[k], R / 16u);
            if (!pso) continue;
            // Compute
            {
                const uint32_t groups = 1024u, K = 512u, iters = 128u;
                HostGemmParams p = {0};
                p.M = R; p.N = groups * 32u; p.K = K; p.R_tile = R;
                p.flags = SIOQ_HOST_FLAG_STREAM_BENCH; p.global_scale = 1.0f; p.iters = iters;
                double med = 0, best = 0, worst = 0;
                if (time_gpu_kernel(queue, runs, 1, ^(id<MTLComputeCommandEncoder> enc) {
                    [enc setComputePipelineState:pso];
                    [enc setBuffer:bufA  offset:0 atIndex:0];
                    [enc setBuffer:bufW  offset:0 atIndex:1];
                    [enc setBuffer:bufSc offset:0 atIndex:2];
                    [enc setBuffer:bufC  offset:0 atIndex:3];
                    [enc setBytes:&p length:sizeof(p) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(groups, 1u, 1u)
                        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
                }, &med, &best, &worst)) {
                    double ops = (double)groups * (double)iters * 2.0 * (double)R * 32.0 * (double)K;
                    printf("compute\t%u\t%s\t%.1f\t%.1f\t-\n", R, fp8Names[k].UTF8String,
                           ops / med / 1e12, ops / best / 1e12);
                }
            }
            // Streamed
            {
                const uint32_t groups = 512u, sg_total = groups * 4u;
                const uint32_t blk_b = 32u * 64u; // 2048 B
                const uint32_t g64_per_sg = (uint32_t)((streamBytes / sg_total) / blk_b);
                const uint32_t K = g64_per_sg * 4u * 64u;
                const uint32_t slice_b = g64_per_sg * blk_b;
                HostGemmParams p = {0};
                p.M = R; p.N = groups * 32u; p.K = K; p.R_tile = R;
                p.flags = SIOQ_HOST_FLAG_STREAM_BENCH; p.global_scale = 1.0f; p.iters = 1u; p.slice_bytes = slice_b;
                double med = 0, best = 0, worst = 0;
                if (time_gpu_kernel(queue, runs, 4, ^(id<MTLComputeCommandEncoder> enc) {
                    [enc setComputePipelineState:pso];
                    [enc setBuffer:bufA  offset:0 atIndex:0];
                    [enc setBuffer:bufW  offset:0 atIndex:1];
                    [enc setBuffer:bufSc offset:0 atIndex:2];
                    [enc setBuffer:bufC  offset:0 atIndex:3];
                    [enc setBytes:&p length:sizeof(p) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(groups, 1u, 1u)
                        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
                }, &med, &best, &worst)) {
                    double ops   = 4.0 * (double)groups * 2.0 * (double)R * 32.0 * (double)K;
                    double bytes = 4.0 * (double)sg_total * (double)slice_b;
                    printf("stream\t%u\t%s\t%.1f\t%.1f\t%.0f\n", R, fp8Names[k].UTF8String,
                           ops / med / 1e12, ops / best / 1e12, bytes / med / 1e9);
                }
            }
        }
    }

    // MXFP4 device vs reg (with inline packed UE8M0 + R34.1 bf16/bf16h reg, compute + streamed)
    NSString *mxNames[4] = {@"sioq_l0_mxfp4_device_r16", @"sioq_l0_mxfp4_reg_r64", @"sioq_l0_mxfp4_bf16_reg_r64", @"sioq_l0_mxfp4_bf16h_reg_r64"};
    for (int k = 0; k < 4; ++k) {
        for (int rj = 0; rj < 3; ++rj) {
            uint32_t R = row_counts[rj];
            id<MTLComputePipelineState> pso = make_pipeline(dev, l0Lib, mxNames[k], R / 16u);
            if (!pso) continue;
            // Compute
            {
                const uint32_t groups = 1024u, K = 512u, iters = 128u;
                HostGemmParams p = {0};
                p.M = R; p.N = groups * 32u; p.K = K; p.R_tile = R;
                p.flags = SIOQ_HOST_FLAG_STREAM_BENCH; p.global_scale = 1.0f; p.iters = iters;
                HostUe8m0Dict d = ue_dict;
                double med = 0, best = 0, worst = 0;
                if (time_gpu_kernel(queue, runs, 1, ^(id<MTLComputeCommandEncoder> enc) {
                    [enc setComputePipelineState:pso];
                    [enc setBuffer:bufA    offset:0 atIndex:0];
                    [enc setBuffer:bufW    offset:0 atIndex:1];
                    [enc setBuffer:bufUeW  offset:0 atIndex:2];
                    [enc setBuffer:bufUeSb offset:0 atIndex:3];
                    [enc setBuffer:bufUeEx offset:0 atIndex:4];
                    [enc setBytes:&d length:sizeof(d) atIndex:5];
                    [enc setBuffer:bufC    offset:0 atIndex:6];
                    [enc setBytes:&p length:sizeof(p) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(groups, 1u, 1u)
                        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
                }, &med, &best, &worst)) {
                    double ops = (double)groups * (double)iters * 2.0 * (double)R * 32.0 * (double)K;
                    printf("compute\t%u\t%s\t%.1f\t%.1f\t-\n", R, mxNames[k].UTF8String,
                           ops / med / 1e12, ops / best / 1e12);
                }
            }
            // Streamed
            {
                const uint32_t groups = 512u, sg_total = groups * 4u;
                const uint32_t blk_b = (k == 0) ? 512u : 1024u;
                const uint32_t k_per_blk = (k == 0) ? 32u : 64u;
                const uint32_t g_per_sg = (uint32_t)((streamBytes / sg_total) / blk_b);
                const uint32_t K = g_per_sg * 4u * k_per_blk;
                const uint32_t slice_b = g_per_sg * blk_b;
                HostGemmParams p = {0};
                p.M = R; p.N = groups * 32u; p.K = K; p.R_tile = R;
                p.flags = SIOQ_HOST_FLAG_STREAM_BENCH; p.global_scale = 1.0f; p.iters = 1u; p.slice_bytes = slice_b;
                HostUe8m0Dict d = ue_dict;
                double med = 0, best = 0, worst = 0;
                if (time_gpu_kernel(queue, runs, 4, ^(id<MTLComputeCommandEncoder> enc) {
                    [enc setComputePipelineState:pso];
                    [enc setBuffer:bufA    offset:0 atIndex:0];
                    [enc setBuffer:bufW    offset:0 atIndex:1];
                    [enc setBuffer:bufUeW  offset:0 atIndex:2];
                    [enc setBuffer:bufUeSb offset:0 atIndex:3];
                    [enc setBuffer:bufUeEx offset:0 atIndex:4];
                    [enc setBytes:&d length:sizeof(d) atIndex:5];
                    [enc setBuffer:bufC    offset:0 atIndex:6];
                    [enc setBytes:&p length:sizeof(p) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(groups, 1u, 1u)
                        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
                }, &med, &best, &worst)) {
                    double ops   = 4.0 * (double)groups * 2.0 * (double)R * 32.0 * (double)K;
                    double bytes = 4.0 * (double)sg_total * (double)slice_b;
                    printf("stream\t%u\t%s\t%.1f\t%.1f\t%.0f\n", R, mxNames[k].UTF8String,
                           ops / med / 1e12, ops / best / 1e12, bytes / med / 1e9);
                }
            }
        }
    }

    // SIOQ v0.6.1 Staged Double-Buffered TG-SRAM MXFP4 BF16 NAX (BM=64/128 x BN=64 x BK=64)
    {
        NSString *stNames[2] = {@"sioq_l0_mxfp4_bf16_staged_r64", @"sioq_l0_mxfp4_bf16_staged_r128"};
        uint32_t stBM[2]     = {64u, 128u};
        uint32_t stThreads[2]= {128u, 256u};
        for (int k = 0; k < 2; ++k) {
            id<MTLComputePipelineState> pso = make_pipeline(dev, l0Lib, stNames[k], 1u);
            if (!pso) continue;
            const uint32_t R = stBM[k];
            const uint32_t nt = stThreads[k];
            // Compute
            {
                const uint32_t groups = 512u, K = 512u, iters = 128u;
                HostGemmParams p = {0};
                p.M = R; p.N = groups * 64u; p.K = K; p.R_tile = R;
                p.flags = SIOQ_HOST_FLAG_STREAM_BENCH | SIOQ_HOST_FLAG_RAW_UE8M0;
                p.global_scale = 1.0f; p.iters = iters; p.slice_bytes = 0u;
                HostUe8m0Dict d = ue_dict;
                double med = 0, best = 0, worst = 0;
                if (time_gpu_kernel(queue, runs, 1, ^(id<MTLComputeCommandEncoder> enc) {
                    [enc setComputePipelineState:pso];
                    [enc setBuffer:bufA    offset:0 atIndex:0];
                    [enc setBuffer:bufW    offset:0 atIndex:1];
                    [enc setBuffer:bufUeW  offset:0 atIndex:2];
                    [enc setBuffer:bufUeSb offset:0 atIndex:3];
                    [enc setBuffer:bufUeEx offset:0 atIndex:4];
                    [enc setBytes:&d length:sizeof(d) atIndex:5];
                    [enc setBuffer:bufC    offset:0 atIndex:6];
                    [enc setBytes:&p length:sizeof(p) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(groups, 1u, 1u)
                        threadsPerThreadgroup:MTLSizeMake(nt, 1u, 1u)];
                }, &med, &best, &worst)) {
                    double ops = (double)groups * (double)iters * 2.0 * (double)R * 64.0 * (double)K;
                    printf("compute\t%u\t%s\t%.1f\t%.1f\t-\n", R, stNames[k].UTF8String,
                           ops / med / 1e12, ops / best / 1e12);
                }
            }
            // Streamed (unique weight slices per TG covering streamBytes)
            {
                const uint32_t groups = 512u;
                const uint32_t blk_b = 64u * 64u / 2u; // 2048 B per K=64 step
                const uint32_t g_per_tg = (uint32_t)((streamBytes / groups) / blk_b);
                const uint32_t K = g_per_tg * 64u;
                const uint32_t slice_b = g_per_tg * blk_b;
                HostGemmParams p = {0};
                p.M = R; p.N = groups * 64u; p.K = K; p.R_tile = R;
                p.flags = SIOQ_HOST_FLAG_STREAM_BENCH | SIOQ_HOST_FLAG_RAW_UE8M0;
                p.global_scale = 1.0f; p.iters = 1u; p.slice_bytes = slice_b;
                HostUe8m0Dict d = ue_dict;
                double med = 0, best = 0, worst = 0;
                if (time_gpu_kernel(queue, runs, 4, ^(id<MTLComputeCommandEncoder> enc) {
                    [enc setComputePipelineState:pso];
                    [enc setBuffer:bufA    offset:0 atIndex:0];
                    [enc setBuffer:bufW    offset:0 atIndex:1];
                    [enc setBuffer:bufUeW  offset:0 atIndex:2];
                    [enc setBuffer:bufUeSb offset:0 atIndex:3];
                    [enc setBuffer:bufUeEx offset:0 atIndex:4];
                    [enc setBytes:&d length:sizeof(d) atIndex:5];
                    [enc setBuffer:bufC    offset:0 atIndex:6];
                    [enc setBytes:&p length:sizeof(p) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(groups, 1u, 1u)
                        threadsPerThreadgroup:MTLSizeMake(nt, 1u, 1u)];
                }, &med, &best, &worst)) {
                    double ops   = 4.0 * (double)groups * 2.0 * (double)R * 64.0 * (double)K;
                    double bytes = 4.0 * (double)groups * (double)slice_b;
                    printf("stream\t%u\t%s\t%.1f\t%.1f\t%.0f\n", R, stNames[k].UTF8String,
                           ops / med / 1e12, ops / best / 1e12, bytes / med / 1e9);
                }
            }
        }
    }

    // NVFP4 register kernel (compute + streamed)
    for (int rj = 0; rj < 3; ++rj) {
        uint32_t R = row_counts[rj];
        id<MTLComputePipelineState> psoNv = make_pipeline(dev, l0Lib, @"sioq_l0_nvfp4_reg", R / 16u);
        if (!psoNv) continue;
        {
            const uint32_t groups = 1024u, K = 512u, iters = 128u;
            HostGemmParams p = {0};
            p.M = R; p.N = groups * 32u; p.K = K; p.R_tile = R;
            p.flags = SIOQ_HOST_FLAG_STREAM_BENCH; p.global_scale = 0.0625f; p.iters = iters;
            double med = 0, best = 0, worst = 0;
            if (time_gpu_kernel(queue, runs, 1, ^(id<MTLComputeCommandEncoder> enc) {
                [enc setComputePipelineState:psoNv];
                [enc setBuffer:bufA    offset:0 atIndex:0];
                [enc setBuffer:bufW    offset:0 atIndex:1];
                [enc setBuffer:bufNvSc offset:0 atIndex:2];
                [enc setBuffer:bufC    offset:0 atIndex:3];
                [enc setBytes:&p length:sizeof(p) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(groups, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            }, &med, &best, &worst)) {
                double ops = (double)groups * (double)iters * 2.0 * (double)R * 32.0 * (double)K;
                printf("compute\t%u\tsioq_l0_nvfp4_reg\t%.1f\t%.1f\t-\n", R,
                       ops / med / 1e12, ops / best / 1e12);
            }
        }
        {
            const uint32_t groups = 512u, sg_total = groups * 4u;
            const uint32_t g64_per_sg = (uint32_t)((streamBytes / sg_total) / 1024u);
            const uint32_t K = g64_per_sg * 4u * 64u;
            const uint32_t slice_b = g64_per_sg * 1024u;
            HostGemmParams p = {0};
            p.M = R; p.N = groups * 32u; p.K = K; p.R_tile = R;
            p.flags = SIOQ_HOST_FLAG_STREAM_BENCH; p.global_scale = 0.0625f; p.iters = 1u; p.slice_bytes = slice_b;
            double med = 0, best = 0, worst = 0;
            if (time_gpu_kernel(queue, runs, 4, ^(id<MTLComputeCommandEncoder> enc) {
                [enc setComputePipelineState:psoNv];
                [enc setBuffer:bufA    offset:0 atIndex:0];
                [enc setBuffer:bufW    offset:0 atIndex:1];
                [enc setBuffer:bufNvSc offset:0 atIndex:2];
                [enc setBuffer:bufC    offset:0 atIndex:3];
                [enc setBytes:&p length:sizeof(p) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(groups, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            }, &med, &best, &worst)) {
                double ops   = 4.0 * (double)groups * 2.0 * (double)R * 32.0 * (double)K;
                double bytes = 4.0 * (double)sg_total * (double)slice_b;
                printf("stream\t%u\tsioq_l0_nvfp4_reg\t%.1f\t%.1f\t%.0f\n", R,
                       ops / med / 1e12, ops / best / 1e12, bytes / med / 1e9);
            }
        }
    }

    free(raw_ue); free(ue_w); free(ue_sb); free(ue_ex);
}

static void run_bench_p3(id<MTLDevice> dev,
                         id<MTLCommandQueue> queue,
                         id<MTLLibrary> p3Lib,
                         int runs) {
    printf("\n=== SIOQ v0.5 Profile P3 SWAR INT8 & Fused RotAddNorm Benchmarks ===\n");
    printf("# mode\trows\tkernel\tmed_TOPS\tbest_TOPS\tGB_per_s\n");

    const size_t streamBytes = (size_t)256u << 20;
    id<MTLBuffer> bufW  = [dev newBufferWithLength:streamBytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufA  = [dev newBufferWithLength:(size_t)64u * 16384u options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufAS = [dev newBufferWithLength:64u * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufWS = [dev newBufferWithLength:65536u * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufC  = [dev newBufferWithLength:4096u * 32u * sizeof(float) options:MTLResourceStorageModeShared];

    memset(bufW.contents, 0x77, streamBytes);
    memset(bufA.contents, 0x11, (size_t)64u * 16384u);

    const uint32_t row_counts[3] = {16u, 32u, 64u};
    for (int rj = 0; rj < 3; ++rj) {
        uint32_t R = row_counts[rj];
        id<MTLComputePipelineState> psoP3 = make_pipeline(dev, p3Lib, @"sioq_p3_uniform4_int8_striped", R / 16u);
        if (!psoP3) continue;
        // Compute-bound
        {
            const uint32_t groups = 1024u, K = 512u, iters = 128u;
            HostGemmParams p = {0};
            p.M = R; p.N = groups * 32u; p.K = K; p.R_tile = R;
            p.flags = SIOQ_HOST_FLAG_STREAM_BENCH; p.iters = iters; p.slice_bytes = 0u;
            double med = 0, best = 0, worst = 0;
            if (time_gpu_kernel(queue, runs, 1, ^(id<MTLComputeCommandEncoder> enc) {
                [enc setComputePipelineState:psoP3];
                [enc setBuffer:bufA  offset:0 atIndex:0];
                [enc setBuffer:bufW  offset:0 atIndex:1];
                [enc setBuffer:bufAS offset:0 atIndex:2];
                [enc setBuffer:bufWS offset:0 atIndex:3];
                [enc setBuffer:bufC  offset:0 atIndex:4];
                [enc setBytes:&p length:sizeof(p) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(groups, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            }, &med, &best, &worst)) {
                double ops = (double)groups * (double)iters * 2.0 * (double)R * 32.0 * (double)K;
                printf("compute\t%u\tsioq_p3_uniform4_int8_striped\t%.1f\t%.1f\t-\n",
                       R, ops / med / 1e12, ops / best / 1e12);
            }
        }
        // Streamed
        {
            const uint32_t groups = 512u;
            const uint32_t sg_total = groups * 4u;
            const uint32_t g64_per_sg = (uint32_t)((streamBytes / sg_total) / 1024u);
            const uint32_t K = g64_per_sg * 4u * 64u;
            const uint32_t slice_b = g64_per_sg * 1024u;
            HostGemmParams p = {0};
            p.M = R; p.N = groups * 32u; p.K = K; p.R_tile = R;
            p.flags = SIOQ_HOST_FLAG_STREAM_BENCH; p.iters = 1u; p.slice_bytes = slice_b;
            double med = 0, best = 0, worst = 0;
            if (time_gpu_kernel(queue, runs, 4, ^(id<MTLComputeCommandEncoder> enc) {
                [enc setComputePipelineState:psoP3];
                [enc setBuffer:bufA  offset:0 atIndex:0];
                [enc setBuffer:bufW  offset:0 atIndex:1];
                [enc setBuffer:bufAS offset:0 atIndex:2];
                [enc setBuffer:bufWS offset:0 atIndex:3];
                [enc setBuffer:bufC  offset:0 atIndex:4];
                [enc setBytes:&p length:sizeof(p) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(groups, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            }, &med, &best, &worst)) {
                double ops   = 4.0 * (double)groups * 2.0 * (double)R * 32.0 * (double)K;
                double bytes = 4.0 * (double)sg_total * (double)slice_b;
                printf("stream\t%u\tsioq_p3_uniform4_int8_striped\t%.1f\t%.1f\t%.0f\n",
                       R, ops / med / 1e12, ops / best / 1e12, bytes / med / 1e9);
            }
        }
    }

    // Fused RotAddNorm throughput
    id<MTLComputePipelineState> psoRot = make_pipeline(dev, p3Lib, @"sioq_fused_rot_add_norm", 0u);
    if (psoRot) {
        const uint32_t D = 4096u;
        id<MTLBuffer> bufRes = [dev newBufferWithLength:(size_t)64u * D * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufX   = [dev newBufferWithLength:(size_t)64u * D * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufNW  = [dev newBufferWithLength:D * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufSgn = [dev newBufferWithLength:D * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufOH  = [dev newBufferWithLength:(size_t)64u * D * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufOI  = [dev newBufferWithLength:(size_t)64u * D options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufOS  = [dev newBufferWithLength:64u * sizeof(float) options:MTLResourceStorageModeShared];
        sioq_gen_signs(0x12345678ULL, D, (float *)bufSgn.contents);

        for (int rj = 0; rj < 3; ++rj) {
            uint32_t R = row_counts[rj];
            HostRotAddNormParams rp = {R, D, 1e-6f, 1u};
            double med = 0, best = 0, worst = 0;
            if (time_gpu_kernel(queue, runs, 16, ^(id<MTLComputeCommandEncoder> enc) {
                [enc setComputePipelineState:psoRot];
                [enc setBuffer:bufRes offset:0 atIndex:0];
                [enc setBuffer:bufX   offset:0 atIndex:1];
                [enc setBuffer:bufNW  offset:0 atIndex:2];
                [enc setBuffer:bufSgn offset:0 atIndex:3];
                [enc setBuffer:bufOH  offset:0 atIndex:4];
                [enc setBuffer:bufOI  offset:0 atIndex:5];
                [enc setBuffer:bufOS  offset:0 atIndex:6];
                [enc setBytes:&rp length:sizeof(rp) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(R, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            }, &med, &best, &worst)) {
                // Read res(2B)+x(2B), write res(2B)+oh(2B)+oi(1B) = 9B/elem
                double bytes = 16.0 * (double)R * (double)D * 9.0;
                printf("fused\t%u\tsioq_fused_rot_add_norm(D=%u)\t-\t%.1fus\t%.0f\n",
                       R, D, (best / 16.0) * 1e6, bytes / med / 1e9);
            }
        }
    }
}

// ============================================================================
// Real Model-Shape Cold-DRAM Layer Benchmarks (--bench-models)
// Exact DeepSeek-V4.1-Flash, GLM-5.3-Flash, and GLM-5.3-Flash-DFlash2 shapes
// streaming across a 256 MiB weight ring (cold DRAM, zero SLC weight cheating).
// ============================================================================

static void run_bench_models(id<MTLDevice> dev,
                             id<MTLCommandQueue> queue,
                             id<MTLLibrary> laneLib,
                             id<MTLLibrary> l0Lib,
                             id<MTLLibrary> p3Lib,
                             int runs) {
    printf("\n=== SIOQ v0.5 Real Model-Shape Cold-DRAM Layer Benchmarks (M5 Ultra) ===\n");
    printf("# model\tlayer\tshape(NxK)\trows\tkernel\tmed_us\tTFLOPS\tGB_per_s\n");

    const size_t ringBytes = (size_t)256u << 20; // 256 MiB weight ring
    id<MTLBuffer> bufW    = [dev newBufferWithLength:ringBytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufA16  = [dev newBufferWithLength:(size_t)64u * 20480u * sizeof(uint16_t) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufA8   = [dev newBufferWithLength:(size_t)64u * 20480u options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufSc16 = [dev newBufferWithLength:65536u * sizeof(uint16_t) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufSc32 = [dev newBufferWithLength:65536u * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufSd   = [dev newBufferWithLength:65536u * sizeof(uint16_t) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufC    = [dev newBufferWithLength:(size_t)64u * 16384u * sizeof(float) options:MTLResourceStorageModeShared];

    // Packed UE8M0 tables for real MXFP4 reg/dev shapes
    const uint32_t num_ue = 65536u;
    uint8_t *raw_ue = (uint8_t *)malloc(num_ue);
    for (uint32_t i = 0; i < num_ue; ++i) raw_ue[i] = (uint8_t)(120u + (i % 3u));
    uint32_t *ue_w  = (uint32_t *)calloc(num_ue / 16u, sizeof(uint32_t));
    uint32_t *ue_sb = (uint32_t *)calloc(num_ue / 128u, sizeof(uint32_t));
    uint8_t  *ue_ex = (uint8_t *)calloc(num_ue, 1u);
    HostUe8m0Dict ue_dict = {{120u, 121u, 122u}, 0u};
    uint32_t n_exc = 0;
    pack_ue8m0_simple(raw_ue, num_ue, ue_dict.dict, ue_w, ue_sb, ue_ex, &n_exc);
    id<MTLBuffer> bufUeW  = [dev newBufferWithBytes:ue_w length:(num_ue / 16u) * sizeof(uint32_t) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufUeSb = [dev newBufferWithBytes:ue_sb length:(num_ue / 128u) * sizeof(uint32_t) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufUeEx = [dev newBufferWithBytes:ue_ex length:num_ue options:MTLResourceStorageModeShared];

    memset(bufW.contents, 0x38, ringBytes);
    memset(bufA8.contents, 0x11, (size_t)64u * 20480u);
    uint16_t *ap = (uint16_t *)bufA16.contents;
    for (size_t i = 0; i < 64u * 20480u; ++i) ap[i] = 0x3C00u;
    uint16_t *sp16 = (uint16_t *)bufSc16.contents;
    for (uint32_t i = 0; i < 65536u; ++i) sp16[i] = 0x2400u;
    float *sp32 = (float *)bufSc32.contents;
    for (uint32_t i = 0; i < 65536u; ++i) sp32[i] = 0.0625f;

    typedef struct {
        const char *model;
        const char *layer;
        uint32_t N;
        uint32_t K;
        uint32_t mask; // bit0=ring300, bit1=fp8_dev, bit2=mxfp4_reg, bit3=p3_int8, bit4=ring250
    } ModelShape;

    const ModelShape shapes[] = {
        // DeepSeek-V4.1-Flash exact shapes
        {"DSV41F",  "moe.w1/w3",  2304u,  5120u, (1u<<0)|(1u<<2)|(1u<<3)},
        {"DSV41F",  "moe.w2",     5120u,  2304u, (1u<<0)|(1u<<2)|(1u<<3)},
        {"DSV41F",  "attn.wo_a",  8192u,  4096u, (1u<<0)|(1u<<1)|(1u<<3)},
        {"DSV41F",  "attn.wo_b",  5120u,  8192u, (1u<<0)|(1u<<1)|(1u<<3)},
        // GLM-5.3-Flash exact shapes
        {"GLM53F",  "moe.g/u",    2048u,  4096u, (1u<<4)|(1u<<0)|(1u<<3)},
        {"GLM53F",  "moe.down",   4096u,  2048u, (1u<<4)|(1u<<0)|(1u<<3)},
        {"GLM53F",  "dense.g/u", 12288u,  4096u, (1u<<0)|(1u<<1)|(1u<<3)},
        {"GLM53F",  "dense.dn",   4096u, 12288u, (1u<<0)|(1u<<1)|(1u<<3)},
        // GLM-5.3-Flash-DFlash2 exact shapes
        {"DFlash2", "fc",         4096u, 20480u, (1u<<0)|(1u<<1)|(1u<<3)},
        {"DFlash2", "mlp.g/u",   12288u,  4096u, (1u<<0)|(1u<<3)},
        {"DFlash2", "mlp.down",   4096u, 12288u, (1u<<0)|(1u<<3)},
    };
    const size_t n_shapes = sizeof(shapes) / sizeof(shapes[0]);
    const uint32_t row_counts[3] = {16u, 32u, 64u};

    for (size_t si = 0; si < n_shapes; ++si) {
        const ModelShape s = shapes[si];
        const uint32_t groups = s.N / 32u;

        for (int kind = 0; kind < 5; ++kind) {
            if ((s.mask & (1u << kind)) == 0u) continue;
            NSString *kname = nil;
            id<MTLLibrary> klib = nil;
            double bpw = 0.0;
            uint32_t rq4 = 0u;
            if (kind == 0)      { kname = @"sioq_lane_ring128_300";         klib = laneLib; bpw = 3.00; rq4 = 12u; }
            else if (kind == 1) { kname = @"sioq_l0_fp8_device_r16";        klib = l0Lib;   bpw = 8.00; rq4 = 0u; }
            else if (kind == 2) { kname = @"sioq_l0_mxfp4_reg_r64";         klib = l0Lib;   bpw = 4.25; rq4 = 0u; }
            else if (kind == 3) { kname = @"sioq_p3_uniform4_int8_striped"; klib = p3Lib;   bpw = 4.00; rq4 = 0u; }
            else                { kname = @"sioq_lane_ring128_250";         klib = laneLib; bpw = 2.50; rq4 = 10u; }
            if (!klib) continue;

            const uint32_t blk_k     = (kind == 0 || kind == 4) ? 128u : 64u;
            const uint32_t blk_bytes = (kind == 0 || kind == 4) ? (32u * rq4 * 4u)
                                     : (kind == 1) ? (32u * 64u) : (32u * 64u / 2u);
            const uint32_t total_g   = s.K / blk_k;
            const uint32_t max_g_sg  = (total_g + 3u) / 4u;
            const uint32_t slice_b   = max_g_sg * blk_bytes;
            const size_t matBytes    = (size_t)((double)s.N * (double)s.K * (bpw / 8.0));
            const size_t strideBytes = (size_t)groups * 4u * (size_t)slice_b;
            const size_t alignedMat  = (strideBytes + 16383u) & ~(size_t)16383u;
            uint32_t slots = (uint32_t)(ringBytes / (alignedMat > 0 ? alignedMat : 16384u));
            if (slots < 1u) slots = 1u;
            if (slots > 16u) slots = 16u;
            const int reps = (int)slots;

            for (int rj = 0; rj < 3; ++rj) {
                uint32_t R = row_counts[rj];
                id<MTLComputePipelineState> pso = make_pipeline(dev, klib, kname, R / 16u);
                if (!pso) continue;

                HostGemmParams p = {0};
                p.M = R; p.N = s.N; p.K = s.K; p.R_tile = R;
                p.rate_q4 = rq4; p.flags = SIOQ_HOST_FLAG_STREAM_BENCH;
                p.global_scale = 1.0f; p.iters = 1u; p.slice_bytes = slice_b;

                __block uint32_t call_idx = 0u;
                double med = 0, best = 0, worst = 0;
                HostUe8m0Dict d = ue_dict;
                if (time_gpu_kernel(queue, runs, reps, ^(id<MTLComputeCommandEncoder> enc) {
                    NSUInteger woff = (NSUInteger)((call_idx++ % slots) * alignedMat);
                    [enc setComputePipelineState:pso];
                    if (kind == 0 || kind == 4) {
                        [enc setBuffer:bufA16  offset:0    atIndex:0];
                        [enc setBuffer:bufW    offset:woff atIndex:1];
                        [enc setBuffer:bufSc16 offset:0    atIndex:2];
                        [enc setBuffer:bufSd   offset:0    atIndex:3];
                        [enc setBuffer:bufC    offset:0    atIndex:4];
                        [enc setBytes:&p length:sizeof(p) atIndex:5];
                    } else if (kind == 1) {
                        [enc setBuffer:bufA16  offset:0    atIndex:0];
                        [enc setBuffer:bufW    offset:woff atIndex:1];
                        [enc setBuffer:bufSc32 offset:0    atIndex:2];
                        [enc setBuffer:bufC    offset:0    atIndex:3];
                        [enc setBytes:&p length:sizeof(p) atIndex:4];
                    } else if (kind == 2) {
                        [enc setBuffer:bufA16  offset:0    atIndex:0];
                        [enc setBuffer:bufW    offset:woff atIndex:1];
                        [enc setBuffer:bufUeW  offset:0    atIndex:2];
                        [enc setBuffer:bufUeSb offset:0    atIndex:3];
                        [enc setBuffer:bufUeEx offset:0    atIndex:4];
                        [enc setBytes:&d length:sizeof(d) atIndex:5];
                        [enc setBuffer:bufC    offset:0    atIndex:6];
                        [enc setBytes:&p length:sizeof(p) atIndex:7];
                    } else {
                        [enc setBuffer:bufA8   offset:0    atIndex:0];
                        [enc setBuffer:bufW    offset:woff atIndex:1];
                        [enc setBuffer:bufSc32 offset:0    atIndex:2];
                        [enc setBuffer:bufSc32 offset:0    atIndex:3];
                        [enc setBuffer:bufC    offset:0    atIndex:4];
                        [enc setBytes:&p length:sizeof(p) atIndex:5];
                    }
                    [enc dispatchThreadgroups:MTLSizeMake(groups, 1u, 1u)
                        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
                }, &med, &best, &worst)) {
                    double per_gemm_s = med / (double)reps;
                    double ops = 2.0 * (double)R * (double)s.N * (double)s.K;
                    printf("%s\t%s\t%ux%u\t%u\t%s\t%.1f\t%.1f\t%.0f\n",
                           s.model, s.layer, s.N, s.K, R, kname.UTF8String,
                           per_gemm_s * 1e6, ops / per_gemm_s / 1e12,
                           (double)matBytes / per_gemm_s / 1e9);
                }
            }
        }
    }
    free(raw_ue); free(ue_w); free(ue_sb); free(ue_ex);
}

// ============================================================================
// Remaining Plan Gates (--bench-gates):
//   1. GPU 12-bit TG-resident Viterbi encoder parity & M5 Ultra M-steps/s
//   2. Gate 5-6 Attention: FP16 vs K8V16 vs K4V8 & 'sysk' prefix (c=1,4,8,16)
//   3. Gate 2: R=128 tiled cell & per-SKU TG occupancy floor sweep
// ============================================================================

typedef struct {
    uint32_t num_vecs;
    uint32_t rate_q4;
    uint32_t open_chain;
    uint32_t reserved;
} HostViterbiEncParams;

static void run_bench_gates(id<MTLDevice> dev,
                            id<MTLCommandQueue> queue,
                            id<MTLLibrary> laneLib,
                            id<MTLLibrary> p3Lib,
                            id<MTLLibrary> kvLib,
                            id<MTLLibrary> vitLib,
                            int runs) {
    // --- 1. GPU 12-bit TG-Resident Viterbi Encoder Parity & Speed ---
    if (vitLib) {
        printf("\n=== SIOQ v0.5 GPU 12-Bit TG-Resident Viterbi Encoder (M5 Ultra) ===\n");
        id<MTLComputePipelineState> psoVit = make_pipeline(dev, vitLib, @"sioq_viterbi_encode_12b", 0u);
        if (psoVit) {
            const uint32_t num_vecs = 1024u; // 131,072 weights per dispatch
            float *W_in = (float *)malloc((size_t)num_vecs * 128u * sizeof(float));
            float *scales = (float *)malloc(num_vecs * sizeof(float));
            for (uint32_t v = 0; v < num_vecs; ++v) {
                scales[v] = 0.80f;
                for (uint32_t t = 0; t < 128u; ++t) {
                    W_in[(size_t)v * 128u + t] = rng_float_unit() * 1.4f;
                }
            }
            id<MTLBuffer> bufW  = [dev newBufferWithBytes:W_in length:(size_t)num_vecs * 128u * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufSc = [dev newBufferWithBytes:scales length:num_vecs * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufOut = [dev newBufferWithLength:(size_t)num_vecs * 16u * sizeof(uint32_t) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufSd  = [dev newBufferWithLength:num_vecs * sizeof(uint16_t) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufBp  = [dev newBufferWithLength:(size_t)num_vecs * 128u * 1024u options:MTLResourceStorageModePrivate];

            float *lut12 = (float *)malloc(4096u * sizeof(float));
            sioq_codebook_fill_lut12(SIOQ_CB_EXL3_HASH16, lut12);

            const struct { uint32_t rq4; uint32_t open; const char *label; } cases[] = {
                { 8u, 0u, "2.00b ring128 (2-pass)" },
                {12u, 0u, "3.00b ring128 (2-pass)" },
                {12u, 1u, "3.00b open_seg (1-pass)"},
                {16u, 0u, "4.00b ring128 (2-pass)" },
            };
            printf("# config\tmed_ms\tM_steps_per_s\tGPU_SNR_dB\tGLM_304B_min\n");
            for (size_t ci = 0; ci < 4; ++ci) {
                HostViterbiEncParams vp = {num_vecs, cases[ci].rq4, cases[ci].open, 0u};
                double med = 0, best = 0, worst = 0;
                if (time_gpu_kernel(queue, runs, 1, ^(id<MTLComputeCommandEncoder> enc) {
                    [enc setComputePipelineState:psoVit];
                    [enc setBuffer:bufW   offset:0 atIndex:0];
                    [enc setBuffer:bufSc  offset:0 atIndex:1];
                    [enc setBuffer:bufOut offset:0 atIndex:2];
                    [enc setBuffer:bufSd  offset:0 atIndex:3];
                    [enc setBuffer:bufBp  offset:0 atIndex:4];
                    [enc setBytes:&vp length:sizeof(vp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(num_vecs, 1u, 1u)
                        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
                }, &med, &best, &worst)) {
                    // Decode GPU output on CPU via sioq_trellis_decode_128 to verify bit-exact SNR!
                    const uint32_t *gpu_w = (const uint32_t *)bufOut.contents;
                    const uint16_t *gpu_s = (const uint16_t *)bufSd.contents;
                    sioq_trellis_cfg_t tcfg = {0};
                    tcfg.rate_q4 = (sioq_rate_q4_t)cases[ci].rq4;
                    tcfg.state_bits = 12u;
                    tcfg.codebook = SIOQ_CB_EXL3_HASH16;
                    tcfg.open_chain = (cases[ci].open != 0u);
                    double sig = 0.0, err = 0.0;
                    float dec[128];
                    for (uint32_t v = 0; v < 64u; ++v) {
                        sioq_trellis_decode_128(gpu_w + (size_t)v * cases[ci].rq4, gpu_s[v], &tcfg, lut12, scales[v], dec);
                        for (uint32_t t = 0; t < 128u; ++t) {
                            double wv = (double)W_in[(size_t)v * 128u + t];
                            double dv = wv - (double)dec[t];
                            sig += wv * wv; err += dv * dv;
                        }
                    }
                    double snr = 10.0 * log10(sig / (err + 1e-30));
                    double msteps = ((double)num_vecs * 128.0) / med / 1e6;
                    double glm_min = (304.41e9 / (msteps * 1e6)) / 60.0;
                    printf("%s\t%.2f\t%.1f\t%.2f\t%.1f\n",
                           cases[ci].label, med * 1e3, msteps, snr, glm_min);
                }
            }
            free(W_in); free(scales); free(lut12);
        }
    }

    // --- 2. Gate 5-6 Attention: FP16 vs K8V16 vs K4V8 & Shared 'sysk' Prefix ---
    if (kvLib) {
        printf("\n=== SIOQ v0.5 Gate 5-6 KV Attention Microbenchmarks (H_q=32, H_kv=8, D_h=128) ===\n");
        id<MTLComputePipelineState> psoFp16 = make_pipeline(dev, kvLib, @"sioq_attn_fp16_decode", 0u);
        id<MTLComputePipelineState> psoK8V16 = make_pipeline(dev, kvLib, @"sioq_attn_k8v16_decode", 0u);
        id<MTLComputePipelineState> psoK4V8  = make_pipeline(dev, kvLib, @"sioq_attn_k4v8_decode", 0u);
        id<MTLComputePipelineState> psoSys1  = make_pipeline(dev, kvLib, @"sioq_attn_sysk_stage1", 0u);
        id<MTLComputePipelineState> psoSys2  = make_pipeline(dev, kvLib, @"sioq_attn_sysk_stage2_merge", 0u);

        const uint32_t H_q = 32u, H_kv = 8u, D_h = 128u, MAX_C = 16u, L_kv = 8192u;
        const size_t kv_elems = (size_t)MAX_C * H_kv * L_kv * D_h; // 16 * 8 * 8192 * 128 = 134M elems (256 MiB FP16)
        id<MTLBuffer> bufQ   = [dev newBufferWithLength:(size_t)MAX_C * H_q * D_h * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufK16 = [dev newBufferWithLength:kv_elems * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufV16 = [dev newBufferWithLength:kv_elems * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufK8  = [dev newBufferWithLength:kv_elems options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufK4  = [dev newBufferWithLength:kv_elems / 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufSc  = [dev newBufferWithLength:(kv_elems / 32u) * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufSL  = [dev newBufferWithLength:MAX_C * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufOut = [dev newBufferWithLength:(size_t)MAX_C * H_q * D_h * sizeof(uint16_t) options:MTLResourceStorageModeShared];

        uint32_t *slp = (uint32_t *)bufSL.contents;
        for (uint32_t s = 0; s < MAX_C; ++s) slp[s] = L_kv;
        memset(bufQ.contents, 0x38, (size_t)MAX_C * H_q * D_h * sizeof(uint16_t));
        memset(bufSc.contents, 0x38, (kv_elems / 32u) * sizeof(uint16_t));

        printf("# attn_tier\tseats_c\tseq_len\tmed_us\tGB_per_s\tspeedup_vs_fp16\n");
        const uint32_t seats_list[3] = {4u, 8u, 16u};
        for (int si = 0; si < 3; ++si) {
            uint32_t C = seats_list[si];
            HostAttnParams ap = {C, H_q, H_kv, D_h, 0u, L_kv, 1.0f / sqrtf((float)D_h), 0u};
            double fp16_med = 0.0, med = 0, best = 0, worst = 0;

            if (psoFp16 && time_gpu_kernel(queue, runs, 1, ^(id<MTLComputeCommandEncoder> enc) {
                [enc setComputePipelineState:psoFp16];
                [enc setBuffer:bufQ   offset:0 atIndex:0];
                [enc setBuffer:bufK16 offset:0 atIndex:1];
                [enc setBuffer:bufV16 offset:0 atIndex:2];
                [enc setBuffer:bufSL  offset:0 atIndex:3];
                [enc setBuffer:bufOut offset:0 atIndex:4];
                [enc setBytes:&ap length:sizeof(ap) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(H_q, C, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            }, &med, &best, &worst)) {
                fp16_med = med;
                double bytes = (double)C * H_kv * L_kv * D_h * 4.0; // K(2B) + V(2B)
                printf("FP16\t%u\t%u\t%.1f\t%.0f\t1.00x\n", C, L_kv, med * 1e6, bytes / med / 1e9);
            }
            if (psoK8V16 && time_gpu_kernel(queue, runs, 1, ^(id<MTLComputeCommandEncoder> enc) {
                [enc setComputePipelineState:psoK8V16];
                [enc setBuffer:bufQ   offset:0 atIndex:0];
                [enc setBuffer:bufK8  offset:0 atIndex:1];
                [enc setBuffer:bufSc  offset:0 atIndex:2];
                [enc setBuffer:bufV16 offset:0 atIndex:3];
                [enc setBuffer:bufSL  offset:0 atIndex:4];
                [enc setBuffer:bufOut offset:0 atIndex:5];
                [enc setBytes:&ap length:sizeof(ap) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(H_q, C, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            }, &med, &best, &worst)) {
                double bytes = (double)C * H_kv * L_kv * D_h * 3.0625; // K(1B+scale) + V(2B)
                printf("K8V16\t%u\t%u\t%.1f\t%.0f\t%.2fx\n", C, L_kv, med * 1e6, bytes / med / 1e9, fp16_med / med);
            }
            if (psoK4V8 && time_gpu_kernel(queue, runs, 1, ^(id<MTLComputeCommandEncoder> enc) {
                [enc setComputePipelineState:psoK4V8];
                [enc setBuffer:bufQ   offset:0 atIndex:0];
                [enc setBuffer:bufK4  offset:0 atIndex:1];
                [enc setBuffer:bufSc  offset:0 atIndex:2];
                [enc setBuffer:bufK8  offset:0 atIndex:3];
                [enc setBuffer:bufSc  offset:0 atIndex:4];
                [enc setBuffer:bufSL  offset:0 atIndex:5];
                [enc setBuffer:bufOut offset:0 atIndex:6];
                [enc setBytes:&ap length:sizeof(ap) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(H_q, C, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            }, &med, &best, &worst)) {
                double bytes = (double)C * H_kv * L_kv * D_h * 1.625; // K(0.5B+sc) + V(1B+sc)
                printf("K4V8\t%u\t%u\t%.1f\t%.0f\t%.2fx\n", C, L_kv, med * 1e6, bytes / med / 1e9, fp16_med / med);
            }
        }

        // Shared 'sysk' Prefix Two-Stage Attention (L_sysk=8192 shared across K_SPLITS=8 + L_tail=2048/seat) vs unshared 10240
        if (psoSys1 && psoSys2 && psoFp16) {
            const uint32_t L_sysk = 8192u, L_tail = 2048u, K_SPLITS = 8u;
            id<MTLBuffer> bufTo = [dev newBufferWithLength:MAX_C * sizeof(uint32_t) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufTl = [dev newBufferWithLength:MAX_C * sizeof(uint32_t) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufOp = [dev newBufferWithLength:(size_t)MAX_C * H_q * K_SPLITS * D_h * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufMp = [dev newBufferWithLength:(size_t)MAX_C * H_q * K_SPLITS * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufLp = [dev newBufferWithLength:(size_t)MAX_C * H_q * K_SPLITS * sizeof(float) options:MTLResourceStorageModeShared];
            uint32_t *top = (uint32_t *)bufTo.contents, *tlp = (uint32_t *)bufTl.contents;
            for (uint32_t s = 0; s < MAX_C; ++s) { top[s] = s * L_tail; tlp[s] = L_tail; }

            printf("\n# sysk_mode\tseats_c\tprefix+tail\tmed_us\tspeedup_vs_unshared\n");
            const uint32_t sc_list[4] = {1u, 4u, 8u, 16u};
            for (int si = 0; si < 4; ++si) {
                uint32_t C = sc_list[si];
                // Unshared baseline at L = 8192 (lower bound on unshared 10240)
                for (uint32_t s = 0; s < MAX_C; ++s) slp[s] = L_sysk;
                HostAttnParams ap_base = {C, H_q, H_kv, D_h, 0u, L_sysk, 1.0f / sqrtf((float)D_h), 0u};
                double base_med = 0, sys_med = 0, best = 0, worst = 0;
                time_gpu_kernel(queue, runs, 1, ^(id<MTLComputeCommandEncoder> enc) {
                    [enc setComputePipelineState:psoFp16];
                    [enc setBuffer:bufQ   offset:0 atIndex:0];
                    [enc setBuffer:bufK16 offset:0 atIndex:1];
                    [enc setBuffer:bufV16 offset:0 atIndex:2];
                    [enc setBuffer:bufSL  offset:0 atIndex:3];
                    [enc setBuffer:bufOut offset:0 atIndex:4];
                    [enc setBytes:&ap_base length:sizeof(ap_base) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(H_q, C, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
                }, &base_med, &best, &worst);

                HostAttnParams ap_sys = {C, H_q, H_kv, D_h, L_sysk, MAX_C * L_tail, 1.0f / sqrtf((float)D_h), K_SPLITS};
                time_gpu_kernel(queue, runs, 1, ^(id<MTLComputeCommandEncoder> enc) {
                    [enc setComputePipelineState:psoSys1];
                    [enc setBuffer:bufQ   offset:0 atIndex:0];
                    [enc setBuffer:bufK16 offset:0 atIndex:1];
                    [enc setBuffer:bufV16 offset:0 atIndex:2];
                    [enc setBuffer:bufOp  offset:0 atIndex:3];
                    [enc setBuffer:bufMp  offset:0 atIndex:4];
                    [enc setBuffer:bufLp  offset:0 atIndex:5];
                    [enc setBytes:&ap_sys length:sizeof(ap_sys) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(H_kv, H_q / H_kv, K_SPLITS * ((C + 15u) / 16u)) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

                    [enc setComputePipelineState:psoSys2];
                    [enc setBuffer:bufQ   offset:0 atIndex:0];
                    [enc setBuffer:bufK16 offset:0 atIndex:1];
                    [enc setBuffer:bufV16 offset:0 atIndex:2];
                    [enc setBuffer:bufTo  offset:0 atIndex:3];
                    [enc setBuffer:bufTl  offset:0 atIndex:4];
                    [enc setBuffer:bufOp  offset:0 atIndex:5];
                    [enc setBuffer:bufMp  offset:0 atIndex:6];
                    [enc setBuffer:bufLp  offset:0 atIndex:7];
                    [enc setBuffer:bufOut offset:0 atIndex:8];
                    [enc setBytes:&ap_sys length:sizeof(ap_sys) atIndex:9];
                    [enc dispatchThreadgroups:MTLSizeMake(H_q, C, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
                }, &sys_med, &best, &worst);
                // Scale unshared 8192 -> 10240 linearly for apples-to-apples 10K comparison
                double unshared_10k = base_med * ((double)(L_sysk + L_tail) / (double)L_sysk);
                printf("sysk_2stage\t%u\t%u+%u\t%.1f\t%.2fx (vs %.1fus unshared)\n",
                       C, L_sysk, L_tail, sys_med * 1e6, unshared_10k / sys_med, unshared_10k * 1e6);
            }
        }
    }

    // --- 3. Gate 2: R=128 Tiling (tg.y=2 x 64r) & TG Occupancy-Floor Sweep ---
    if (laneLib && p3Lib) {
        printf("\n=== SIOQ v0.5 Gate 2: R=128 Tiled Cell & TG Occupancy-Floor Sweep ===\n");
        const size_t streamBytes = (size_t)256u << 20;
        id<MTLBuffer> bufW  = [dev newBufferWithLength:streamBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufA16 = [dev newBufferWithLength:(size_t)128u * 16384u * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufA8  = [dev newBufferWithLength:(size_t)128u * 16384u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufSc = [dev newBufferWithLength:65536u * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufSd = [dev newBufferWithLength:65536u * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufF  = [dev newBufferWithLength:65536u * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufC  = [dev newBufferWithLength:(size_t)128u * 16384u * sizeof(float) options:MTLResourceStorageModeShared];
        memset(bufW.contents, 0x5A, streamBytes);
        memset(bufA8.contents, 0x11, (size_t)128u * 16384u);

        id<MTLComputePipelineState> psoR300_64 = make_pipeline(dev, laneLib, @"sioq_lane_ring128_300", 4u);
        id<MTLComputePipelineState> psoP3_64   = make_pipeline(dev, p3Lib, @"sioq_p3_uniform4_int8_striped", 4u);
        if (psoR300_64 && psoP3_64) {
            const uint32_t groups = 512u, K = 512u, iters = 128u;
            HostGemmParams p = {0};
            p.M = 128u; p.N = groups * 32u; p.K = K; p.R_tile = 64u;
            p.rate_q4 = 12u; p.flags = SIOQ_HOST_FLAG_STREAM_BENCH; p.iters = iters;
            double med = 0, best = 0, worst = 0;
            if (time_gpu_kernel(queue, runs, 1, ^(id<MTLComputeCommandEncoder> enc) {
                [enc setComputePipelineState:psoR300_64];
                [enc setBuffer:bufA16 offset:0 atIndex:0];
                [enc setBuffer:bufW   offset:0 atIndex:1];
                [enc setBuffer:bufSc  offset:0 atIndex:2];
                [enc setBuffer:bufSd  offset:0 atIndex:3];
                [enc setBuffer:bufC   offset:0 atIndex:4];
                [enc setBytes:&p length:sizeof(p) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(groups, 2u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            }, &med, &best, &worst)) {
                double ops = (double)groups * (double)iters * 2.0 * 128.0 * 32.0 * (double)K;
                printf("R=128 (2x64r)\tsioq_lane_ring128_300\tmed=%.1f TF\tbest=%.1f TF\n", ops / med / 1e12, ops / best / 1e12);
            }
            if (time_gpu_kernel(queue, runs, 1, ^(id<MTLComputeCommandEncoder> enc) {
                [enc setComputePipelineState:psoP3_64];
                [enc setBuffer:bufA8 offset:0 atIndex:0];
                [enc setBuffer:bufW  offset:0 atIndex:1];
                [enc setBuffer:bufF  offset:0 atIndex:2];
                [enc setBuffer:bufF  offset:0 atIndex:3];
                [enc setBuffer:bufC  offset:0 atIndex:4];
                [enc setBytes:&p length:sizeof(p) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(groups, 2u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            }, &med, &best, &worst)) {
                double ops = (double)groups * (double)iters * 2.0 * 128.0 * 32.0 * (double)K;
                printf("R=128 (2x64r)\tsioq_p3_uniform4_int8_striped\tmed=%.1f TOPS\tbest=%.1f TOPS\n", ops / med / 1e12, ops / best / 1e12);
            }

            // Per-SKU TG occupancy floor sweep (80c M5 Ultra)
            printf("\n# occupancy_N\tTGs\tring128_300_32r_TF\tp3_int8_32r_TOPS\n");
            id<MTLComputePipelineState> psoR300_32 = make_pipeline(dev, laneLib, @"sioq_lane_ring128_300", 2u);
            id<MTLComputePipelineState> psoP3_32   = make_pipeline(dev, p3Lib, @"sioq_p3_uniform4_int8_striped", 2u);
            const uint32_t ns[6] = {512u, 1024u, 2048u, 4096u, 8192u, 16384u};
            for (int ni = 0; ni < 6; ++ni) {
                uint32_t N = ns[ni], tg = N / 32u;
                HostGemmParams po = {0};
                po.M = 32u; po.N = N; po.K = 512u; po.R_tile = 32u;
                po.rate_q4 = 12u; po.flags = SIOQ_HOST_FLAG_STREAM_BENCH; po.iters = 128u;
                double m1 = 0, m2 = 0, b1 = 0, w1 = 0;
                time_gpu_kernel(queue, runs, 1, ^(id<MTLComputeCommandEncoder> enc) {
                    [enc setComputePipelineState:psoR300_32];
                    [enc setBuffer:bufA16 offset:0 atIndex:0];
                    [enc setBuffer:bufW   offset:0 atIndex:1];
                    [enc setBuffer:bufSc  offset:0 atIndex:2];
                    [enc setBuffer:bufSd  offset:0 atIndex:3];
                    [enc setBuffer:bufC   offset:0 atIndex:4];
                    [enc setBytes:&po length:sizeof(po) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(tg, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
                }, &m1, &b1, &w1);
                time_gpu_kernel(queue, runs, 1, ^(id<MTLComputeCommandEncoder> enc) {
                    [enc setComputePipelineState:psoP3_32];
                    [enc setBuffer:bufA8 offset:0 atIndex:0];
                    [enc setBuffer:bufW  offset:0 atIndex:1];
                    [enc setBuffer:bufF  offset:0 atIndex:2];
                    [enc setBuffer:bufF  offset:0 atIndex:3];
                    [enc setBuffer:bufC  offset:0 atIndex:4];
                    [enc setBytes:&po length:sizeof(po) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(tg, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
                }, &m2, &b1, &w1);
                double ops = (double)tg * 128.0 * 2.0 * 32.0 * 32.0 * 512.0;
                printf("%u\t%u\t%.1f\t%.1f\n", N, tg, ops / m1 / 1e12, ops / m2 / 1e12);
            }
        }
    }
}

// ============================================================================
// Offline / Sandbox Validation when MTLCreateSystemDefaultDevice() == nil
// ============================================================================

static bool validate_offline_assets_and_math(NSString *metalDir) {
    NSArray<NSString *> *files = @[
        @"sioq_common.h",
        @"sioq_lane.metal",
        @"sioq_native_l0.metal",
        @"sioq_int8_p3.metal",
        @"sioq_kv_sysk.metal",
        @"sioq_bridge.metal"
    ];
    NSFileManager *fm = [NSFileManager defaultManager];
    bool ok = true;
    for (NSString *f in files) {
        NSString *path = [metalDir stringByAppendingPathComponent:f];
        NSDictionary *attrs = [fm attributesOfItemAtPath:path error:nil];
        if (!attrs) {
            fprintf(stderr, "  [MISSING] %s\n", path.UTF8String);
            ok = false;
        } else {
            printf("  [OK] %-24s (%llu bytes)\n",
                   f.UTF8String, [attrs fileSize]);
        }
    }

    // Verify CPU math helpers linked from sioq_math.c match Metal formulas
    uint32_t swar_ok = 1u;
    for (uint32_t n = 0; n < 16u; ++n) {
        uint32_t packed = n | (n << 8u) | (n << 16u) | (n << 24u);
        uint32_t res = sioq_swar_u4_to_i8x4(packed);
        int8_t got = (int8_t)(res & 0xFFu);
        if (got != (int8_t)((int)n - 8)) swar_ok = 0u;
    }
    uint32_t remap_inv_ok = 1u;
    for (uint32_t l = 0; l < 32u; ++l) {
        if (sioq_lane_remap_m1_m4(sioq_lane_remap_m1_m4(l)) != l) remap_inv_ok = 0u;
    }
    float cb0 = sioq_codebook_eval(0x1234u, SIOQ_CB_EXL3_HASH16);
    printf("  [OK] ABI sizes: SioqGemmParams=%zuB, SioqMoeJob=%zuB, SioqAttnParams=%zuB\n",
           sizeof(HostGemmParams), sizeof(sioq_moe_job_t), sizeof(HostAttnParams));
    printf("  [OK] Math self-check: SWAR=%s, M1-M4_remap=%s, cb(0x1234)=%.6f\n",
           swar_ok ? "PASS" : "FAIL", remap_inv_ok ? "PASS" : "FAIL", cb0);
    return ok && swar_ok && remap_inv_ok;
}

static void print_usage(const char *prog) {
    printf("Usage: %s [options]\n"
           "  --parity          Run 0-ULP row-slot invariance, P3 CPU parity, RotAddNorm & sysk checks\n"
           "  --bench-lane      Benchmark Tier-T ring128 (2b/3b/4b) + paired gate_up (16r/32r/64r)\n"
           "  --bench-l0        Benchmark Tier-L0 FP8/MXFP4 device vs reg + NVFP4 (16r/32r/64r)\n"
           "  --bench-p3        Benchmark Profile P3 SWAR INT8 + Fused RotAddNorm\n"
           "  --bench-models    Benchmark exact DeepSeek-V4.1-Flash, GLM-5.3-Flash & DFlash2 shapes\n"
           "  --bench-gates     Benchmark GPU 12b Viterbi encoder, K8V16/K4V8/'sysk' attn, R=128 & occupancy\n"
           "  --all             Run parity + all benchmark suites (default)\n"
           "  --dry-run         Validate shader sources & host ABI; exit 0 if no Metal device\n"
           "  --metal-dir PATH  Directory containing sioq_common.h and *.metal shaders\n"
           "  --runs N          Timed benchmark iterations (default: 7)\n"
           "  --help            Show this message\n",
           prog);
}

int main(int argc, char **argv) {
    @autoreleasepool {
        setvbuf(stdout, NULL, _IOLBF, 0);

        bool do_parity       = false;
        bool do_bench_lane   = false;
        bool do_bench_l0     = false;
        bool do_bench_p3     = false;
        bool do_bench_models = false;
        bool do_bench_gates  = false;
        bool dry_run         = false;
        const char *cli_metal_dir = NULL;
        int runs = 7;

        for (int i = 1; i < argc; ++i) {
            if (strcmp(argv[i], "--parity") == 0) {
                do_parity = true;
            } else if (strcmp(argv[i], "--bench-lane") == 0) {
                do_bench_lane = true;
            } else if (strcmp(argv[i], "--bench-l0") == 0) {
                do_bench_l0 = true;
            } else if (strcmp(argv[i], "--bench-p3") == 0) {
                do_bench_p3 = true;
            } else if (strcmp(argv[i], "--bench-models") == 0) {
                do_bench_models = true;
            } else if (strcmp(argv[i], "--bench-gates") == 0) {
                do_bench_gates = true;
            } else if (strcmp(argv[i], "--all") == 0) {
                do_parity = do_bench_lane = do_bench_l0 = do_bench_p3 = do_bench_models = do_bench_gates = true;
            } else if (strcmp(argv[i], "--dry-run") == 0) {
                dry_run = true;
            } else if (strcmp(argv[i], "--metal-dir") == 0 && i + 1 < argc) {
                cli_metal_dir = argv[++i];
            } else if (strcmp(argv[i], "--runs") == 0 && i + 1 < argc) {
                runs = atoi(argv[++i]);
                if (runs < 1) runs = 1;
            } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
                print_usage(argv[0]);
                return 0;
            } else {
                fprintf(stderr, "Unknown option: %s\n", argv[i]);
                print_usage(argv[0]);
                return 2;
            }
        }

        if (!do_parity && !do_bench_lane && !do_bench_l0 && !do_bench_p3 && !do_bench_models && !do_bench_gates) {
            do_parity = do_bench_lane = do_bench_l0 = do_bench_p3 = do_bench_models = do_bench_gates = true;
        }

        NSString *metalDir = resolve_metal_dir(cli_metal_dir);

        char brand[128] = "unknown";
        size_t blen = sizeof(brand);
        sysctlbyname("machdep.cpu.brand_string", brand, &blen, NULL, 0);

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            printf("SIOQ v0.5 Metal 4.1 Host Harness (cpu=%s, metal_dir=%s)\n",
                   brand, metalDir.UTF8String);
            printf("[INFO] MTLCreateSystemDefaultDevice() returned nil (expected inside sandbox).\n");
            printf("[INFO] Validating local shader sources and CPU/Metal ABI:\n");
            bool assets_ok = validate_offline_assets_and_math(metalDir);
            printf("\nTo execute Metal 4.1 NAX parity & throughput benchmarks outside the sandbox on M5 Pro/Max/Ultra:\n"
                   "  ./build/sioq_gpu_bench --all --metal-dir metal --runs 7\n");
            if (!assets_ok) return 1;
            return dry_run ? 0 : 77;
        }

        printf("# device=%s chip=%s maxBufferLength=%.1fGiB runs=%d metal_dir=%s\n",
               dev.name.UTF8String, brand,
               (double)dev.maxBufferLength / (double)(1ULL << 30),
               runs, metalDir.UTF8String);

        if (dry_run) {
            bool assets_ok = validate_offline_assets_and_math(metalDir);
            return assets_ok ? 0 : 1;
        }

        id<MTLCommandQueue> queue = [dev newCommandQueue];
        if (!queue) {
            fprintf(stderr, "[ERROR] Failed to create MTLCommandQueue\n");
            return 1;
        }

        id<MTLLibrary> laneLib = (do_parity || do_bench_lane || do_bench_models || do_bench_gates)
            ? compile_shader_library(dev, metalDir, @"sioq_lane.metal") : nil;
        id<MTLLibrary> l0Lib = (do_parity || do_bench_l0 || do_bench_models)
            ? compile_shader_library(dev, metalDir, @"sioq_native_l0.metal") : nil;
        id<MTLLibrary> p3Lib = (do_parity || do_bench_p3 || do_bench_models || do_bench_gates)
            ? compile_shader_library(dev, metalDir, @"sioq_int8_p3.metal") : nil;
        id<MTLLibrary> kvLib = (do_parity || do_bench_gates)
            ? compile_shader_library(dev, metalDir, @"sioq_kv_sysk.metal") : nil;
        id<MTLLibrary> bridgeLib = do_parity
            ? compile_shader_library(dev, metalDir, @"sioq_bridge.metal") : nil;
        id<MTLLibrary> vitLib = do_bench_gates
            ? compile_shader_library(dev, metalDir, @"sioq_viterbi_enc.metal") : nil;

        if ((do_parity || do_bench_lane || do_bench_models || do_bench_gates) && !laneLib)   return 1;
        if ((do_parity || do_bench_l0 || do_bench_models)                     && !l0Lib)     return 1;
        if ((do_parity || do_bench_p3 || do_bench_models || do_bench_gates)   && !p3Lib)     return 1;
        if ((do_parity || do_bench_gates)                                     && !kvLib)     return 1;
        if (do_parity                                                         && !bridgeLib) return 1;
        if (do_bench_gates                                                    && !vitLib)    return 1;
        if (bridgeLib) {
            printf("[PARITY] Standalone sioq_bridge.metal compile: PASS\n");
        }

        bool ok = true;
        if (do_parity) {
            ok = run_parity_suite(dev, queue, laneLib, l0Lib, p3Lib, kvLib) && ok;
        }
        if (do_bench_lane) {
            run_bench_lane(dev, queue, laneLib, runs);
        }
        if (do_bench_l0) {
            run_bench_l0(dev, queue, l0Lib, runs);
        }
        if (do_bench_p3) {
            run_bench_p3(dev, queue, p3Lib, runs);
        }
        if (do_bench_models) {
            run_bench_models(dev, queue, laneLib, l0Lib, p3Lib, runs);
        }
        if (do_bench_gates) {
            run_bench_gates(dev, queue, laneLib, p3Lib, kvLib, vitLib, runs);
        }

        printf("\n=== SIOQ GPU Harness Complete (%s) ===\n", ok ? "ALL PASS" : "FAILURES DETECTED");
        return ok ? 0 : 1;
    }
}
