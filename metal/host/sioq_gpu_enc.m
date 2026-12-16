// ============================================================================
// SIOQ v5 Metal GPU Trellis Encoder Host Library (build/libsioq_gpu.dylib)
// ----------------------------------------------------------------------------
// Exposes clean C ABI (`include/sioq_gpu_enc.h`) callable from C and Python
// ctypes. Drives all 3 kernels in `metal/sioq_viterbi_enc.metal`:
//   1. sioq_fwht128_2d_tile_gpu
//   2. sioq_viterbi_encode_12b
//   3. sioq_pack_stripes_gpu
// with double-buffered async chunking over reusable Metal buffers (zero
// per-call reallocations after warm-up).
// ============================================================================

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <dlfcn.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sioq_format.h"
#include "sioq_gpu_enc.h"
#include "sioq_math.h"

// ============================================================================
// Host <-> Metal ABI Structs (exact match to metal/sioq_viterbi_enc.metal)
// ============================================================================

typedef struct {
    uint32_t rows;
    uint32_t cols;
    uint32_t row_offset;
    float    scale_mult;
} HostFwht2dParams;

typedef struct {
    uint32_t num_vecs;
    uint32_t rate_q4;
    uint32_t open_chain;
    uint32_t codebook;
} HostViterbiEncParams;

typedef struct {
    uint32_t num_groups;
    uint32_t rate_q4;
    uint32_t tc_count;
    uint32_t open_chain;
    uint32_t codebook;
    uint32_t compute_snr;
    uint32_t state_bits;
    uint32_t pad1;
} HostPackStripesParams;

typedef struct {
    uint32_t tr_count;
    uint32_t tc_count;
    uint32_t rate_q4;
    uint32_t open_chain;
    uint32_t codebook;
    uint32_t state_bits;
    uint32_t pad0;
    uint32_t pad1;
} HostLsRefitParams;

typedef struct {
    float sig;
    float err;
} HostFloat2;

typedef struct {
    uint32_t num_vecs;
    uint32_t rate_q4;
    uint32_t tc_count;
    uint32_t cols;
    uint32_t expert_out_dim;
    uint32_t open_chain;
    uint32_t codebook;
    uint32_t is_init;
} HostHessianProxParams;

typedef struct {
    uint32_t rows;
    uint32_t tc_count;
    float    scale_mult;
    uint32_t pad0;
} HostRowU4G128Params;

// ============================================================================
// Encoder Context (Reusable Buffers & Pipelines)
// ============================================================================

#define SIOQ_GPU_NUM_SLOTS 2

typedef struct {
    __strong id<MTLCommandBuffer> cb;
    uint32_t row_start;     // Relative to current call's W_rowmajor
    uint32_t chunk_rows;
    uint32_t num_tiles;
    uint32_t num_groups;
    size_t   striped_bytes;
    size_t   seeds_count;
    bool     active;
} SioqChunkJob;

typedef struct {
    __strong id<MTLDevice>               device;
    __strong id<MTLCommandQueue>         queue;
    __strong id<MTLLibrary>              library;
    __strong id<MTLComputePipelineState> psoFwht;
    __strong id<MTLComputePipelineState> psoViterbi;
    __strong id<MTLComputePipelineState> psoViterbi16;
    __strong id<MTLComputePipelineState> psoLsRefit;
    __strong id<MTLComputePipelineState> psoPack;
    __strong id<MTLComputePipelineState> psoHessianProx;
    __strong id<MTLComputePipelineState> psoRowU4Scales;

    // Reusable double-buffered host-shared I/O slots
    uint32_t cap_vecs;
    uint32_t cap_tiles;
    uint32_t cap_groups;
    size_t   cap_bp_bytes;
    size_t   cap_cost16_bytes;
    size_t   cap_hdiag_bytes;

    __strong id<MTLBuffer> bufWIn[SIOQ_GPU_NUM_SLOTS];
    __strong id<MTLBuffer> bufStriped[SIOQ_GPU_NUM_SLOTS];
    __strong id<MTLBuffer> bufTileScalesF16[SIOQ_GPU_NUM_SLOTS];
    __strong id<MTLBuffer> bufSeedsOut[SIOQ_GPU_NUM_SLOTS];
    __strong id<MTLBuffer> bufSnrOut[SIOQ_GPU_NUM_SLOTS];
    __strong id<MTLBuffer> bufHDiag[SIOQ_GPU_NUM_SLOTS];
    __strong id<MTLBuffer> bufHSnrOut[SIOQ_GPU_NUM_SLOTS];
    __strong id<MTLBuffer> bufRowSupF16[SIOQ_GPU_NUM_SLOTS];
    __strong id<MTLBuffer> bufRowU4[SIOQ_GPU_NUM_SLOTS];

    // Reusable private GPU intermediates (serial queue => 1 shared set across slots)
    __strong id<MTLBuffer> bufWRotVecs;
    __strong id<MTLBuffer> bufWTarget;
    __strong id<MTLBuffer> bufVecScalesF32;
    __strong id<MTLBuffer> bufWordsOut;
    __strong id<MTLBuffer> bufSeedsRaw;
    __strong id<MTLBuffer> bufWordsBest;
    __strong id<MTLBuffer> bufSeedsBest;
    __strong id<MTLBuffer> bufLossBest;
    __strong id<MTLBuffer> bufBpScratch;
    __strong id<MTLBuffer> bufCost16Scratch;

    // Cached FWHT sign vectors (avoid regenerating/re-uploading identical seeds)
    uint64_t cached_seed_l;
    uint32_t cached_len_l;
    __strong id<MTLBuffer> bufSignsL;

    uint64_t cached_seed_r;
    uint32_t cached_len_r;
    __strong id<MTLBuffer> bufSignsR;

    // Target chunk size in 128-weight vectors
    uint32_t target_chunk_vecs;

    // Codebook RMS cache (indexed by sioq_codebook_t, 0..8)
    float cb_rms[10];
} SioqGpuEncCtx;

static bool valid_gpu_codebook(uint32_t codebook) {
    return codebook == (uint32_t)SIOQ_CB_POP25 || codebook == (uint32_t)SIOQ_CB_CPT_I8;
}

// ============================================================================
// Helpers: Shader Resolution, Compilation & Buffer Management
// ============================================================================

static bool valid_rate_q4(uint16_t rate_q4) {
    switch (rate_q4) {
        case 8u: case 9u: case 10u: case 11u:
        case 12u: case 13u: case 14u: case 16u:
            return true;
        default:
            return false;
    }
}

// Empirically matched scale multiplier relative to (tile_rms / cb_rms) for
// Gaussian 2D-FWHT-128 rotated tiles across quarter-step rates.
static float optimal_scale_mult(const SioqGpuEncCtx *c, uint32_t codebook, uint16_t rate_q4, uint32_t state_bits) {
    const float cb_rms = (codebook < 10u && c->cb_rms[codebook] > 0.0f) ? c->cb_rms[codebook] : 2.44949f;
    float opt = 1.08f;
    if (state_bits == 16u) {
        switch (rate_q4) {
            case  8u: opt = 1.02f; break;
            case  9u: opt = 1.03f; break;
            case 10u: opt = 1.03f; break;
            case 11u: opt = 1.00f; break;
            case 12u: opt = 0.94f; break;
            case 13u: opt = 0.88f; break;
            case 14u: opt = 0.86f; break;
            case 16u: opt = 0.78f; break;
            default:  opt = 0.94f; break;
        }
    } else {
        switch (rate_q4) {
            case  8u: opt = 1.00f; break;
            case  9u: opt = 1.03f; break;
            case 10u: opt = 1.05f; break;
            case 11u: opt = 1.07f; break;
            case 12u: opt = 1.06f; break;
            case 13u: opt = 1.00f; break;
            case 14u: opt = 0.90f; break;
            case 16u: opt = 0.78f; break;
            default:  opt = 1.00f; break;
        }
    }
    return opt / cb_rms;
}

static NSString *resolve_metal_dir(const char *hint_dir) {
    NSFileManager *fm = [NSFileManager defaultManager];
    NSMutableArray<NSString *> *candidates = [NSMutableArray array];

    if (hint_dir && hint_dir[0] != '\0') {
        [candidates addObject:[NSString stringWithUTF8String:hint_dir]];
    }

    // Resolve relative to libsioq_gpu.dylib location (e.g., build/../metal)
    Dl_info dlinfo;
    if (dladdr((const void *)&sioq_gpu_enc_create, &dlinfo) != 0 && dlinfo.dli_fname) {
        NSString *libPath = [NSString stringWithUTF8String:dlinfo.dli_fname];
        NSString *libDir  = [libPath stringByDeletingLastPathComponent];
        [candidates addObject:[libDir stringByAppendingPathComponent:@"../metal"]];
        [candidates addObject:[libDir stringByAppendingPathComponent:@"metal"]];
    }

    [candidates addObject:@"metal"];
    [candidates addObject:@"../metal"];

    for (NSString *dir in candidates) {
        NSString *probe = [dir stringByAppendingPathComponent:@"sioq_viterbi_enc.metal"];
        if ([fm fileExistsAtPath:probe]) {
            return dir;
        }
    }
    return hint_dir ? [NSString stringWithUTF8String:hint_dir] : @"metal";
}

static id<MTLLibrary> compile_viterbi_library(id<MTLDevice> dev, NSString *metalDir) {
    NSError *err = nil;
    NSString *commonPath = [metalDir stringByAppendingPathComponent:@"sioq_common.h"];
    NSString *shaderPath = [metalDir stringByAppendingPathComponent:@"sioq_viterbi_enc.metal"];

    NSString *commonSrc = [NSString stringWithContentsOfFile:commonPath
                                                    encoding:NSUTF8StringEncoding
                                                       error:&err];
    if (!commonSrc) {
        fprintf(stderr, "[sioq_gpu_enc] Failed to read %s: %s\n",
                commonPath.UTF8String, err.localizedDescription.UTF8String);
        return nil;
    }
    NSString *shaderSrc = [NSString stringWithContentsOfFile:shaderPath
                                                    encoding:NSUTF8StringEncoding
                                                       error:&err];
    if (!shaderSrc) {
        fprintf(stderr, "[sioq_gpu_enc] Failed to read %s: %s\n",
                shaderPath.UTF8String, err.localizedDescription.UTF8String);
        return nil;
    }

    NSString *stripped = [shaderSrc stringByReplacingOccurrencesOfString:@"#include \"sioq_common.h\""
                                                              withString:@"// [inlined sioq_common.h]"];
    NSString *combined = [NSString stringWithFormat:@"%@\n// === sioq_viterbi_enc.metal ===\n%@\n",
                          commonSrc, stripped];

    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.mathMode = MTLMathModeSafe;
    // Try Metal 4.1 -> Metal 4.0 -> default (supports M1-M5 transparently)
    opts.languageVersion = (MTLLanguageVersion)0x40001u;
    id<MTLLibrary> lib = [dev newLibraryWithSource:combined options:opts error:&err];
    if (!lib) {
        NSError *err40 = nil;
        opts.languageVersion = (MTLLanguageVersion)0x40000u;
        lib = [dev newLibraryWithSource:combined options:opts error:&err40];
        if (!lib) {
            NSError *errDef = nil;
            MTLCompileOptions *defOpts = [[MTLCompileOptions alloc] init];
            lib = [dev newLibraryWithSource:combined options:defOpts error:&errDef];
            if (!lib) {
                fprintf(stderr, "[sioq_gpu_enc] Metal shader compile failed:\n  4.1: %s\n  4.0: %s\n  def: %s\n",
                        err.localizedDescription.UTF8String,
                        err40.localizedDescription.UTF8String,
                        errDef.localizedDescription.UTF8String);
                return nil;
            }
        }
    }
    return lib;
}

static id<MTLComputePipelineState> build_pso(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name) {
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
        fprintf(stderr, "[sioq_gpu_enc] Kernel '%s' not found in library\n", name.UTF8String);
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        fprintf(stderr, "[sioq_gpu_enc] Pipeline creation failed for '%s': %s\n",
                name.UTF8String, err.localizedDescription.UTF8String);
        return nil;
    }
    return pso;
}

static bool ensure_chunk_buffers(SioqGpuEncCtx *c, uint32_t need_vecs, size_t need_bp_bytes) {
    if (need_vecs > c->cap_vecs) {
        uint32_t new_vecs   = (need_vecs < c->target_chunk_vecs) ? c->target_chunk_vecs : need_vecs;
        uint32_t new_groups = (new_vecs + 31u) / 32u;
        uint32_t new_tiles  = (new_vecs + 127u) / 128u;

        const size_t w_bytes       = (size_t)new_vecs * 128u * sizeof(float);
        const size_t striped_bytes = (size_t)new_vecs * 16u * sizeof(uint32_t);
        const size_t tscale_bytes  = (size_t)new_tiles * sizeof(uint16_t);
        const size_t seeds_bytes   = (size_t)new_vecs * sizeof(uint16_t);
        const size_t snr_bytes     = (size_t)new_groups * sizeof(HostFloat2);
        const size_t vscale_bytes  = (size_t)new_vecs * sizeof(float);

        for (int s = 0; s < SIOQ_GPU_NUM_SLOTS; ++s) {
            c->bufWIn[s]           = [c->device newBufferWithLength:w_bytes       options:MTLResourceStorageModeShared];
            c->bufStriped[s]       = [c->device newBufferWithLength:striped_bytes options:MTLResourceStorageModeShared];
            c->bufTileScalesF16[s] = [c->device newBufferWithLength:tscale_bytes  options:MTLResourceStorageModeShared];
            c->bufSeedsOut[s]      = [c->device newBufferWithLength:seeds_bytes   options:MTLResourceStorageModeShared];
            c->bufSnrOut[s]        = [c->device newBufferWithLength:snr_bytes     options:MTLResourceStorageModeShared];
            c->bufHSnrOut[s]       = [c->device newBufferWithLength:(size_t)new_vecs * sizeof(HostFloat2) options:MTLResourceStorageModeShared];
            c->bufRowSupF16[s]     = [c->device newBufferWithLength:(size_t)new_vecs * sizeof(uint16_t) options:MTLResourceStorageModeShared];
            c->bufRowU4[s]         = [c->device newBufferWithLength:(size_t)new_vecs options:MTLResourceStorageModeShared];
            if (!c->bufWIn[s] || !c->bufStriped[s] || !c->bufTileScalesF16[s] ||
                !c->bufSeedsOut[s] || !c->bufSnrOut[s] || !c->bufHSnrOut[s] ||
                !c->bufRowSupF16[s] || !c->bufRowU4[s]) {
                return false;
            }
        }

        c->bufWRotVecs    = [c->device newBufferWithLength:w_bytes       options:MTLResourceStorageModePrivate];
        c->bufWTarget     = [c->device newBufferWithLength:w_bytes       options:MTLResourceStorageModePrivate];
        c->bufVecScalesF32 = [c->device newBufferWithLength:vscale_bytes options:MTLResourceStorageModePrivate];
        c->bufWordsOut    = [c->device newBufferWithLength:striped_bytes options:MTLResourceStorageModePrivate];
        c->bufSeedsRaw    = [c->device newBufferWithLength:seeds_bytes   options:MTLResourceStorageModePrivate];
        c->bufWordsBest   = [c->device newBufferWithLength:striped_bytes options:MTLResourceStorageModePrivate];
        c->bufSeedsBest   = [c->device newBufferWithLength:seeds_bytes   options:MTLResourceStorageModePrivate];
        c->bufLossBest    = [c->device newBufferWithLength:vscale_bytes  options:MTLResourceStorageModePrivate];
        if (!c->bufWRotVecs || !c->bufWTarget || !c->bufVecScalesF32 ||
            !c->bufWordsOut || !c->bufSeedsRaw || !c->bufWordsBest ||
            !c->bufSeedsBest || !c->bufLossBest) {
            return false;
        }

        c->cap_vecs   = new_vecs;
        c->cap_tiles  = new_tiles;
        c->cap_groups = new_groups;
    }

    if (need_bp_bytes > c->cap_bp_bytes) {
        c->bufBpScratch = [c->device newBufferWithLength:need_bp_bytes options:MTLResourceStorageModePrivate];
        if (!c->bufBpScratch) {
            return false;
        }
        c->cap_bp_bytes = need_bp_bytes;
    }
    return true;
}

static bool ensure_signs(SioqGpuEncCtx *c,
                         uint64_t seed_l, uint32_t len_l,
                         uint64_t seed_r, uint32_t len_r) {
    if (!c->bufSignsL || c->cached_seed_l != seed_l || c->cached_len_l < len_l) {
        size_t bytes = (size_t)len_l * sizeof(float);
        if (!c->bufSignsL || c->bufSignsL.length < bytes) {
            c->bufSignsL = [c->device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            if (!c->bufSignsL) return false;
        }
        sioq_gen_signs(seed_l, len_l, (float *)c->bufSignsL.contents);
        c->cached_seed_l = seed_l;
        c->cached_len_l  = len_l;
    }

    if (!c->bufSignsR || c->cached_seed_r != seed_r || c->cached_len_r < len_r) {
        size_t bytes = (size_t)len_r * sizeof(float);
        if (!c->bufSignsR || c->bufSignsR.length < bytes) {
            c->bufSignsR = [c->device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            if (!c->bufSignsR) return false;
        }
        sioq_gen_signs(seed_r, len_r, (float *)c->bufSignsR.contents);
        c->cached_seed_r = seed_r;
        c->cached_len_r  = len_r;
    }
    return true;
}

// ============================================================================
// Public C ABI Implementation
// ============================================================================

void *sioq_gpu_enc_create(const char *metal_dir) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            return NULL;
        }
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        if (!queue) {
            return NULL;
        }
        NSString *dir = resolve_metal_dir(metal_dir);
        id<MTLLibrary> lib = compile_viterbi_library(dev, dir);
        if (!lib) {
            return NULL;
        }

        id<MTLComputePipelineState> psoFwht        = build_pso(dev, lib, @"sioq_fwht128_2d_tile_gpu");
        id<MTLComputePipelineState> psoViterbi     = build_pso(dev, lib, @"sioq_viterbi_encode_12b");
        id<MTLComputePipelineState> psoViterbi16   = build_pso(dev, lib, @"sioq_viterbi_encode_16b");
        id<MTLComputePipelineState> psoLsRefit     = build_pso(dev, lib, @"sioq_tile_ls_refit_gpu");
        id<MTLComputePipelineState> psoPack        = build_pso(dev, lib, @"sioq_pack_stripes_gpu");
        id<MTLComputePipelineState> psoHessianProx = build_pso(dev, lib, @"sioq_hessian_prox_step_gpu");
        id<MTLComputePipelineState> psoRowU4Scales = build_pso(dev, lib, @"sioq_row_u4_g128_scales_gpu");
        if (!psoFwht || !psoViterbi || !psoViterbi16 || !psoLsRefit || !psoPack || !psoHessianProx || !psoRowU4Scales) {
            return NULL;
        }

        SioqGpuEncCtx *c = (SioqGpuEncCtx *)calloc(1u, sizeof(SioqGpuEncCtx));
        if (!c) {
            return NULL;
        }
        c->device         = dev;
        c->queue          = queue;
        c->library        = lib;
        c->psoFwht        = psoFwht;
        c->psoViterbi     = psoViterbi;
        c->psoViterbi16   = psoViterbi16;
        c->psoLsRefit     = psoLsRefit;
        c->psoPack        = psoPack;
        c->psoHessianProx = psoHessianProx;
        c->psoRowU4Scales = psoRowU4Scales;

        // Precompute exact 12-bit codebook RMS for POP25 (SIOQ_CB_POP25 = 8)
        float lut[4096];
        sioq_codebook_fill_lut12(SIOQ_CB_POP25, lut);
        double ss = 0.0;
        for (int i = 0; i < 4096; ++i) {
            double v = (double)lut[i];
            ss += v * v;
        }
        c->cb_rms[SIOQ_CB_POP25] = (float)sqrt(ss / 4096.0);
        sioq_codebook_fill_lut12(SIOQ_CB_CPT_I8, lut);
        double ss_cpt = 0.0;
        for (int i = 0; i < 4096; ++i) {
            double v = (double)lut[i];
            ss_cpt += v * v;
        }
        c->cb_rms[SIOQ_CB_CPT_I8] = (float)sqrt(ss_cpt / 4096.0);

        // Choose chunk target based on GPU working set (16,384 vecs saturates 80c M5 Ultra!)
        const uint64_t ws = dev.recommendedMaxWorkingSetSize;
        c->target_chunk_vecs = (ws >= (32ULL << 30)) ? 16384u : 8192u;

        // Pre-warm reusable buffers for standard 3.00b chunk (bp_stride=256 => 512 MiB @ 16384 vecs)
        size_t init_bp = (size_t)c->target_chunk_vecs * 128u * 256u;
        if (!ensure_chunk_buffers(c, c->target_chunk_vecs, init_bp)) {
            // Fall back to smaller chunk if memory constrained
            c->target_chunk_vecs = 4096u;
            init_bp = (size_t)c->target_chunk_vecs * 128u * 256u;
            if (!ensure_chunk_buffers(c, c->target_chunk_vecs, init_bp)) {
                sioq_gpu_enc_destroy(c);
                return NULL;
            }
        }
        return (void *)c;
    }
}

void sioq_gpu_enc_destroy(void *ctx) {
    if (!ctx) return;
    @autoreleasepool {
        SioqGpuEncCtx *c = (SioqGpuEncCtx *)ctx;
        for (int s = 0; s < SIOQ_GPU_NUM_SLOTS; ++s) {
            c->bufWIn[s] = nil;
            c->bufStriped[s] = nil;
            c->bufTileScalesF16[s] = nil;
            c->bufSeedsOut[s] = nil;
            c->bufSnrOut[s] = nil;
            c->bufHDiag[s] = nil;
            c->bufHSnrOut[s] = nil;
        }
        c->bufWRotVecs = nil;
        c->bufWTarget = nil;
        c->bufVecScalesF32 = nil;
        c->bufWordsOut = nil;
        c->bufSeedsRaw = nil;
        c->bufWordsBest = nil;
        c->bufSeedsBest = nil;
        c->bufLossBest = nil;
        c->bufBpScratch = nil;
        c->bufCost16Scratch = nil;
        c->bufSignsL = nil;
        c->bufSignsR = nil;
        c->psoFwht = nil;
        c->psoViterbi = nil;
        c->psoViterbi16 = nil;
        c->psoLsRefit = nil;
        c->psoPack = nil;
        c->psoHessianProx = nil;
        c->library = nil;
        c->queue = nil;
        c->device = nil;
        free(c);
    }
}

static int drain_slot(SioqGpuEncCtx *c,
                      SioqChunkJob *job,
                      int slot,
                      uint32_t tc_count,
                      size_t group_bytes,
                      int open_chain,
                      bool want_snr,
                      uint8_t *out_packed_stripes,
                      uint16_t *out_tile_scales_fp16,
                      uint16_t *out_open_seeds,
                      double *acc_sig,
                      double *acc_err) {
    if (!job->active) {
        return SIOQ_OK;
    }
    [job->cb waitUntilCompleted];
    NSError *err = job->cb.error;
    job->cb = nil;
    job->active = false;
    if (err) {
        fprintf(stderr, "[sioq_gpu_enc] Metal command buffer error: %s\n",
                err.localizedDescription.UTF8String);
        return SIOQ_ERR_IO;
    }

    const size_t sg_off = (size_t)(job->row_start >> 5u) * (size_t)tc_count;
    memcpy(out_packed_stripes + sg_off * group_bytes,
           c->bufStriped[slot].contents,
           job->striped_bytes);

    const size_t tile_off = (size_t)(job->row_start >> 7u) * (size_t)tc_count;
    memcpy(out_tile_scales_fp16 + tile_off,
           c->bufTileScalesF16[slot].contents,
           (size_t)job->num_tiles * sizeof(uint16_t));

    if (open_chain && out_open_seeds) {
        const size_t seed_off = (size_t)job->row_start * (size_t)tc_count;
        memcpy(out_open_seeds + seed_off,
               c->bufSeedsOut[slot].contents,
               job->seeds_count * sizeof(uint16_t));
    }

    if (want_snr) {
        const HostFloat2 *snr = (const HostFloat2 *)c->bufSnrOut[slot].contents;
        for (uint32_t g = 0; g < job->num_groups; ++g) {
            *acc_sig += (double)snr[g].sig;
            *acc_err += (double)snr[g].err;
        }
    }
    return SIOQ_OK;
}

static bool ensure_cost16_buffer(SioqGpuEncCtx *c, size_t need_bytes) {
    if (need_bytes > c->cap_cost16_bytes) {
        c->bufCost16Scratch = [c->device newBufferWithLength:need_bytes options:MTLResourceStorageModePrivate];
        if (!c->bufCost16Scratch) {
            return false;
        }
        c->cap_cost16_bytes = need_bytes;
    }
    return true;
}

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
    float *out_snr_db)
{
    if (!ctx || !W_rowmajor || !out_packed_stripes || !out_tile_scales_fp16) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (rows == 0u || cols == 0u || (rows & 127u) != 0u || (cols & 127u) != 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if ((row_offset & 127u) != 0u || row_offset + rows > global_rows) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (state_bits != 12u && state_bits != 16u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (!valid_rate_q4(rate_q4) || !valid_gpu_codebook(codebook)) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (open_chain && !out_open_seeds) {
        return SIOQ_ERR_INVALID_ARG;
    }

    @autoreleasepool {
        SioqGpuEncCtx *c = (SioqGpuEncCtx *)ctx;
        const uint32_t tc_count    = cols >> 7u;
        const size_t   group_bytes = (size_t)rate_q4 * 128u;
        const uint32_t bp_stride   = (state_bits == 16u)
            ? ((rate_q4 == 16u) ? 2048u : ((rate_q4 >= 12u) ? 4096u : 8192u))
            : ((rate_q4 == 16u) ? 128u  : ((rate_q4 >= 12u) ? 256u  : 512u));

        const uint32_t chunk_vec_cap = (state_bits == 16u)
            ? ((c->target_chunk_vecs >= 16384u) ? 1024u : 512u)
            : c->target_chunk_vecs;

        uint32_t max_tr_chunk = chunk_vec_cap / cols;
        if (max_tr_chunk == 0u) {
            max_tr_chunk = 1u;
        }
        const uint32_t total_tr = rows >> 7u;
        if (max_tr_chunk > total_tr) {
            max_tr_chunk = total_tr;
        }

        const uint32_t max_chunk_vecs = max_tr_chunk * cols;
        const size_t   need_bp_bytes  = (size_t)max_chunk_vecs * 128u * (size_t)bp_stride;

        if (!ensure_chunk_buffers(c, max_chunk_vecs, need_bp_bytes)) {
            return SIOQ_ERR_OOM;
        }
        if (state_bits == 16u) {
            const size_t need_cost16 = (size_t)max_chunk_vecs * 2u * 65536u * sizeof(uint16_t);
            if (!ensure_cost16_buffer(c, need_cost16)) {
                return SIOQ_ERR_OOM;
            }
        }
        if (!ensure_signs(c, seed_left, global_rows, seed_right, cols)) {
            return SIOQ_ERR_OOM;
        }

        const bool  want_snr   = (out_snr_db != NULL || out_sig_sum != NULL || out_err_sum != NULL);
        const float scale_mult = optimal_scale_mult(c, codebook, rate_q4, state_bits);

        SioqChunkJob jobs[SIOQ_GPU_NUM_SLOTS];
        memset(jobs, 0, sizeof(jobs));

        double acc_sig = 0.0;
        double acc_err = 0.0;
        int    slot    = 0;

        for (uint32_t tr0 = 0u; tr0 < total_tr; tr0 += max_tr_chunk) {
            uint32_t chunk_tr = total_tr - tr0;
            if (chunk_tr > max_tr_chunk) {
                chunk_tr = max_tr_chunk;
            }
            const uint32_t row0       = tr0 << 7u;
            const uint32_t chunk_rows = chunk_tr << 7u;
            const uint32_t chunk_vecs = chunk_tr * cols;
            const uint32_t num_tiles  = chunk_tr * tc_count;
            const uint32_t num_groups = (chunk_rows >> 5u) * tc_count;

            int rc = drain_slot(c, &jobs[slot], slot, tc_count, group_bytes,
                                open_chain, want_snr,
                                out_packed_stripes, out_tile_scales_fp16, out_open_seeds,
                                &acc_sig, &acc_err);
            if (rc != SIOQ_OK) {
                int other = slot ^ 1;
                if (jobs[other].active) {
                    [jobs[other].cb waitUntilCompleted];
                    jobs[other].cb = nil;
                    jobs[other].active = false;
                }
                return rc;
            }

            memcpy(c->bufWIn[slot].contents,
                   W_rowmajor + (size_t)row0 * (size_t)cols,
                   (size_t)chunk_rows * (size_t)cols * sizeof(float));

            id<MTLCommandBuffer> cb = [c->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            // Pass 1: 2D FWHT-128 + initial per-tile RMS scale
            HostFwht2dParams fp = {
                .rows       = chunk_rows,
                .cols       = cols,
                .row_offset = row_offset + row0,
                .scale_mult = scale_mult
            };
            [enc setComputePipelineState:c->psoFwht];
            [enc setBuffer:c->bufWIn[slot]           offset:0 atIndex:0];
            [enc setBuffer:c->bufSignsL              offset:0 atIndex:1];
            [enc setBuffer:c->bufSignsR              offset:0 atIndex:2];
            [enc setBuffer:c->bufWRotVecs            offset:0 atIndex:3];
            [enc setBuffer:c->bufTileScalesF16[slot] offset:0 atIndex:4];
            [enc setBuffer:c->bufVecScalesF32        offset:0 atIndex:5];
            [enc setBytes:&fp length:sizeof(fp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(tc_count, chunk_tr, 1u)
                threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

            // Pass 2: 12-bit or 16-bit Viterbi Trellis Encoder
            HostViterbiEncParams vp = {
                .num_vecs   = chunk_vecs,
                .rate_q4    = (uint32_t)rate_q4,
                .open_chain = open_chain ? 1u : 0u,
                .codebook   = codebook
            };
            if (state_bits == 16u) {
                [enc setComputePipelineState:c->psoViterbi16];
                [enc setBuffer:c->bufWRotVecs      offset:0 atIndex:0];
                [enc setBuffer:c->bufVecScalesF32  offset:0 atIndex:1];
                [enc setBuffer:c->bufWordsOut      offset:0 atIndex:2];
                [enc setBuffer:c->bufSeedsRaw      offset:0 atIndex:3];
                [enc setBuffer:c->bufBpScratch     offset:0 atIndex:4];
                [enc setBuffer:c->bufCost16Scratch offset:0 atIndex:5];
                [enc setBytes:&vp length:sizeof(vp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(chunk_vecs, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            } else {
                [enc setComputePipelineState:c->psoViterbi];
                [enc setBuffer:c->bufWRotVecs     offset:0 atIndex:0];
                [enc setBuffer:c->bufVecScalesF32 offset:0 atIndex:1];
                [enc setBuffer:c->bufWordsOut     offset:0 atIndex:2];
                [enc setBuffer:c->bufSeedsRaw     offset:0 atIndex:3];
                [enc setBuffer:c->bufBpScratch    offset:0 atIndex:4];
                [enc setBytes:&vp length:sizeof(vp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(chunk_vecs, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            }

            // Pass 2.5: Exact Closed-Form Per-Tile Least-Squares Scale Refit
            if (ls_refit != 0) {
                HostLsRefitParams lp = {
                    .tr_count   = chunk_tr,
                    .tc_count   = tc_count,
                    .rate_q4    = (uint32_t)rate_q4,
                    .open_chain = open_chain ? 1u : 0u,
                    .codebook   = codebook,
                    .state_bits = state_bits,
                    .pad0       = 0u,
                    .pad1       = 0u
                };
                [enc setComputePipelineState:c->psoLsRefit];
                [enc setBuffer:c->bufWRotVecs            offset:0 atIndex:0];
                [enc setBuffer:c->bufWordsOut            offset:0 atIndex:1];
                [enc setBuffer:c->bufSeedsRaw            offset:0 atIndex:2];
                [enc setBuffer:c->bufTileScalesF16[slot] offset:0 atIndex:3];
                [enc setBuffer:c->bufVecScalesF32        offset:0 atIndex:4];
                [enc setBytes:&lp length:sizeof(lp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(tc_count, chunk_tr, 1u)
                    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            }

            // Pass 3: Coalesced 32-Lane Stripe Packer + Open-Seed Reorder + Optional GPU SNR
            HostPackStripesParams pp = {
                .num_groups  = num_groups,
                .rate_q4     = (uint32_t)rate_q4,
                .tc_count    = tc_count,
                .open_chain  = open_chain ? 1u : 0u,
                .codebook    = codebook,
                .compute_snr = want_snr ? 1u : 0u,
                .state_bits  = state_bits,
                .pad1        = 0u
            };
            [enc setComputePipelineState:c->psoPack];
            [enc setBuffer:c->bufWordsOut       offset:0 atIndex:0];
            [enc setBuffer:c->bufSeedsRaw       offset:0 atIndex:1];
            [enc setBuffer:c->bufStriped[slot]  offset:0 atIndex:2];
            [enc setBuffer:c->bufSeedsOut[slot] offset:0 atIndex:3];
            [enc setBuffer:c->bufWRotVecs       offset:0 atIndex:4];
            [enc setBuffer:c->bufVecScalesF32   offset:0 atIndex:5];
            [enc setBuffer:c->bufSnrOut[slot]   offset:0 atIndex:6];
            [enc setBytes:&pp length:sizeof(pp) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((num_groups + 3u) / 4u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

            [enc endEncoding];
            [cb commit];

            jobs[slot].cb            = cb;
            jobs[slot].row_start     = row0;
            jobs[slot].chunk_rows    = chunk_rows;
            jobs[slot].num_tiles     = num_tiles;
            jobs[slot].num_groups    = num_groups;
            jobs[slot].striped_bytes = (size_t)num_groups * group_bytes;
            jobs[slot].seeds_count   = (size_t)chunk_rows * (size_t)tc_count;
            jobs[slot].active        = true;

            slot ^= 1;
        }

        for (int i = 0; i < SIOQ_GPU_NUM_SLOTS; ++i) {
            int s = (slot + i) % SIOQ_GPU_NUM_SLOTS;
            int rc = drain_slot(c, &jobs[s], s, tc_count, group_bytes,
                                open_chain, want_snr,
                                out_packed_stripes, out_tile_scales_fp16, out_open_seeds,
                                &acc_sig, &acc_err);
            if (rc != SIOQ_OK) {
                return rc;
            }
        }

        if (out_sig_sum) *out_sig_sum = acc_sig;
        if (out_err_sum) *out_err_sum = acc_err;
        if (out_snr_db) {
            if (acc_sig <= 0.0) {
                *out_snr_db = 0.0f;
            } else if (acc_err <= 0.0) {
                *out_snr_db = 100.0f;
            } else {
                *out_snr_db = (float)(10.0 * log10(acc_sig / acc_err));
            }
        }
        return SIOQ_OK;
    }
}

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
    float *out_snr_db)
{
    return sioq_gpu_encode_matrix_p1_ex(
        ctx, W_rowmajor, rows, cols, global_rows, row_offset,
        rate_q4, 12u, open_chain, 1, codebook, seed_left, seed_right,
        out_packed_stripes, out_tile_scales_fp16, out_open_seeds,
        out_sig_sum, out_err_sum, out_snr_db);
}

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
    float *out_snr_db)
{
    return sioq_gpu_encode_matrix_p1_slice(
        ctx, W_rowmajor, rows, cols, rows, 0u,
        rate_q4, open_chain, codebook, seed_left, seed_right,
        out_packed_stripes, out_tile_scales_fp16, out_open_seeds,
        NULL, NULL, out_snr_db);
}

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
    float *out_snr_db)
{
    if (num_experts == 0u || out_dim == 0u || in_dim == 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    const uint64_t total_rows64 = (uint64_t)num_experts * (uint64_t)out_dim;
    if (total_rows64 > UINT32_MAX) {
        return SIOQ_ERR_OVERFLOW;
    }
    return sioq_gpu_encode_matrix_p1_slice(
        ctx, W_experts, (uint32_t)total_rows64, in_dim, (uint32_t)total_rows64, 0u,
        rate_q4, open_chain, codebook, seed_left, seed_right,
        out_packed_stripes, out_tile_scales_fp16, out_open_seeds,
        NULL, NULL, out_snr_db);
}

static bool ensure_hdiag_buffers(SioqGpuEncCtx *c, size_t need_bytes) {
    if (need_bytes > c->cap_hdiag_bytes) {
        for (int s = 0; s < SIOQ_GPU_NUM_SLOTS; ++s) {
            c->bufHDiag[s] = [c->device newBufferWithLength:need_bytes options:MTLResourceStorageModeShared];
            if (!c->bufHDiag[s]) return false;
        }
        c->cap_hdiag_bytes = need_bytes;
    }
    return true;
}

static int drain_hessian_slot(SioqGpuEncCtx *c,
                              SioqChunkJob *job,
                              int slot,
                              uint32_t tc_count,
                              size_t group_bytes,
                              int open_chain,
                              bool want_snr,
                              uint8_t *out_packed_stripes,
                              uint16_t *out_tile_scales_fp16,
                              uint16_t *out_open_seeds,
                              double *acc_sig,
                              double *acc_err,
                              double *acc_hsig,
                              double *acc_herr) {
    if (!job->active) {
        return SIOQ_OK;
    }
    const uint32_t chunk_vecs = job->num_groups * 32u;
    int rc = drain_slot(c, job, slot, tc_count, group_bytes,
                        open_chain, want_snr,
                        out_packed_stripes, out_tile_scales_fp16, out_open_seeds,
                        acc_sig, acc_err);
    if (rc != SIOQ_OK) return rc;
    if (acc_hsig || acc_herr) {
        const HostFloat2 *hsnr = (const HostFloat2 *)c->bufHSnrOut[slot].contents;
        double hs = 0.0, he = 0.0;
        for (uint32_t v = 0; v < chunk_vecs; ++v) {
            hs += (double)hsnr[v].sig;
            he += (double)hsnr[v].err;
        }
        if (acc_hsig) *acc_hsig += hs;
        if (acc_herr) *acc_herr += he;
    }
    return SIOQ_OK;
}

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
    float *out_snr_db)
{
    if (!H_diag_per_expert) {
        return sioq_gpu_encode_matrix_p1_slice(
            ctx, W_rowmajor, rows, cols, global_rows, row_offset,
            rate_q4, open_chain, codebook, seed_left, seed_right,
            out_packed_stripes, out_tile_scales_fp16, out_open_seeds,
            out_sig_sum, out_err_sum, out_snr_db);
    }
    if (!ctx || !W_rowmajor || !out_packed_stripes || !out_tile_scales_fp16) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (rows == 0u || cols == 0u || (rows & 127u) != 0u || (cols & 127u) != 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (expert_out_dim == 0u || (expert_out_dim & 127u) != 0u || (rows % expert_out_dim) != 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if ((row_offset & 127u) != 0u || row_offset + rows > global_rows) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (!valid_rate_q4(rate_q4) || !valid_gpu_codebook(codebook)) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (open_chain && !out_open_seeds) {
        return SIOQ_ERR_INVALID_ARG;
    }

    @autoreleasepool {
        SioqGpuEncCtx *c = (SioqGpuEncCtx *)ctx;
        const uint32_t tc_count    = cols >> 7u;
        const size_t   group_bytes = (size_t)rate_q4 * 128u;
        const uint32_t bp_stride   = (rate_q4 == 16u) ? 128u : ((rate_q4 >= 12u) ? 256u : 512u);

        const uint32_t total_exps = rows / expert_out_dim;
        const uint32_t vecs_per_exp = expert_out_dim * tc_count;
        uint32_t max_exp_chunk = c->target_chunk_vecs / vecs_per_exp;
        if (max_exp_chunk == 0u) max_exp_chunk = 1u;
        if (max_exp_chunk > total_exps) max_exp_chunk = total_exps;

        const uint32_t max_chunk_vecs = max_exp_chunk * vecs_per_exp;
        const size_t   need_bp_bytes  = (size_t)max_chunk_vecs * 128u * (size_t)bp_stride;
        const size_t   need_hd_bytes  = (size_t)max_exp_chunk * (size_t)cols * sizeof(float);

        if (!ensure_chunk_buffers(c, max_chunk_vecs, need_bp_bytes)) {
            return SIOQ_ERR_OOM;
        }
        if (!ensure_hdiag_buffers(c, need_hd_bytes)) {
            return SIOQ_ERR_OOM;
        }
        if (!ensure_signs(c, seed_left, global_rows, seed_right, cols)) {
            return SIOQ_ERR_OOM;
        }

        const bool  want_snr   = (out_snr_db != NULL || out_sig_sum != NULL || out_err_sum != NULL);
        const float scale_mult = optimal_scale_mult(c, codebook, rate_q4, 12u);

        SioqChunkJob jobs[SIOQ_GPU_NUM_SLOTS];
        memset(jobs, 0, sizeof(jobs));

        double acc_sig = 0.0, acc_err = 0.0;
        double acc_hsig = 0.0, acc_herr = 0.0;
        int slot = 0;

        for (uint32_t e0 = 0u; e0 < total_exps; e0 += max_exp_chunk) {
            uint32_t chunk_exps = total_exps - e0;
            if (chunk_exps > max_exp_chunk) chunk_exps = max_exp_chunk;

            const uint32_t row0       = e0 * expert_out_dim;
            const uint32_t chunk_rows = chunk_exps * expert_out_dim;
            const uint32_t chunk_tr   = chunk_rows >> 7u;
            const uint32_t chunk_vecs = chunk_rows * tc_count;
            const uint32_t num_tiles  = chunk_tr * tc_count;
            const uint32_t num_groups = (chunk_rows >> 5u) * tc_count;

            int rc = drain_hessian_slot(c, &jobs[slot], slot, tc_count, group_bytes,
                                        open_chain, want_snr,
                                        out_packed_stripes, out_tile_scales_fp16, out_open_seeds,
                                        &acc_sig, &acc_err, &acc_hsig, &acc_herr);
            if (rc != SIOQ_OK) {
                int other = slot ^ 1;
                if (jobs[other].active) {
                    [jobs[other].cb waitUntilCompleted];
                    jobs[other].cb = nil;
                    jobs[other].active = false;
                }
                return rc;
            }

            memcpy(c->bufWIn[slot].contents,
                   W_rowmajor + (size_t)row0 * (size_t)cols,
                   (size_t)chunk_rows * (size_t)cols * sizeof(float));
            memcpy(c->bufHDiag[slot].contents,
                   H_diag_per_expert + (size_t)e0 * (size_t)cols,
                   (size_t)chunk_exps * (size_t)cols * sizeof(float));

            id<MTLCommandBuffer> cb = [c->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            // Pass 1: 2D FWHT-128 + per-tile RMS scale
            HostFwht2dParams fp = {
                .rows       = chunk_rows,
                .cols       = cols,
                .row_offset = row_offset + row0,
                .scale_mult = scale_mult
            };
            [enc setComputePipelineState:c->psoFwht];
            [enc setBuffer:c->bufWIn[slot]           offset:0 atIndex:0];
            [enc setBuffer:c->bufSignsL              offset:0 atIndex:1];
            [enc setBuffer:c->bufSignsR              offset:0 atIndex:2];
            [enc setBuffer:c->bufWRotVecs            offset:0 atIndex:3];
            [enc setBuffer:c->bufTileScalesF16[slot] offset:0 atIndex:4];
            [enc setBuffer:c->bufVecScalesF32        offset:0 atIndex:5];
            [enc setBytes:&fp length:sizeof(fp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(tc_count, chunk_tr, 1u)
                threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

            // Pass 2 (iter 0): Initial unweighted Viterbi on W_rot_vecs
            HostViterbiEncParams vp = {
                .num_vecs   = chunk_vecs,
                .rate_q4    = (uint32_t)rate_q4,
                .open_chain = open_chain ? 1u : 0u,
                .codebook   = codebook
            };
            [enc setComputePipelineState:c->psoViterbi];
            [enc setBuffer:c->bufWRotVecs     offset:0 atIndex:0];
            [enc setBuffer:c->bufVecScalesF32 offset:0 atIndex:1];
            [enc setBuffer:c->bufWordsOut     offset:0 atIndex:2];
            [enc setBuffer:c->bufSeedsRaw     offset:0 atIndex:3];
            [enc setBuffer:c->bufBpScratch    offset:0 atIndex:4];
            [enc setBytes:&vp length:sizeof(vp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(chunk_vecs, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

            // Pass 2b (iter 0): Record initial best + compute proximal target W_target
            HostHessianProxParams hp = {
                .num_vecs       = chunk_vecs,
                .rate_q4        = (uint32_t)rate_q4,
                .tc_count       = tc_count,
                .cols           = cols,
                .expert_out_dim = expert_out_dim,
                .open_chain     = open_chain ? 1u : 0u,
                .codebook       = codebook,
                .is_init        = 1u
            };
            [enc setComputePipelineState:c->psoHessianProx];
            [enc setBuffer:c->bufWRotVecs       offset:0 atIndex:0];
            [enc setBuffer:c->bufVecScalesF32   offset:0 atIndex:1];
            [enc setBuffer:c->bufHDiag[slot]    offset:0 atIndex:2];
            [enc setBuffer:c->bufWordsOut       offset:0 atIndex:3];
            [enc setBuffer:c->bufSeedsRaw       offset:0 atIndex:4];
            [enc setBuffer:c->bufWordsBest      offset:0 atIndex:5];
            [enc setBuffer:c->bufSeedsBest      offset:0 atIndex:6];
            [enc setBuffer:c->bufLossBest       offset:0 atIndex:7];
            [enc setBuffer:c->bufWTarget        offset:0 atIndex:8];
            [enc setBuffer:c->bufHSnrOut[slot]  offset:0 atIndex:9];
            [enc setBytes:&hp length:sizeof(hp) atIndex:10];
            [enc dispatchThreadgroups:MTLSizeMake((chunk_vecs + 3u) / 4u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

            // Proximal Hessian refinement iterations (strictly monotonic L_H descent!)
            hp.is_init = 0u;
            for (uint32_t it = 0u; it < prox_iters; ++it) {
                [enc setComputePipelineState:c->psoViterbi];
                [enc setBuffer:c->bufWTarget      offset:0 atIndex:0];
                [enc setBuffer:c->bufVecScalesF32 offset:0 atIndex:1];
                [enc setBuffer:c->bufWordsOut     offset:0 atIndex:2];
                [enc setBuffer:c->bufSeedsRaw     offset:0 atIndex:3];
                [enc setBuffer:c->bufBpScratch    offset:0 atIndex:4];
                [enc setBytes:&vp length:sizeof(vp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(chunk_vecs, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

                [enc setComputePipelineState:c->psoHessianProx];
                [enc setBuffer:c->bufWRotVecs       offset:0 atIndex:0];
                [enc setBuffer:c->bufVecScalesF32   offset:0 atIndex:1];
                [enc setBuffer:c->bufHDiag[slot]    offset:0 atIndex:2];
                [enc setBuffer:c->bufWordsOut       offset:0 atIndex:3];
                [enc setBuffer:c->bufSeedsRaw       offset:0 atIndex:4];
                [enc setBuffer:c->bufWordsBest      offset:0 atIndex:5];
                [enc setBuffer:c->bufSeedsBest      offset:0 atIndex:6];
                [enc setBuffer:c->bufLossBest       offset:0 atIndex:7];
                [enc setBuffer:c->bufWTarget        offset:0 atIndex:8];
                [enc setBuffer:c->bufHSnrOut[slot]  offset:0 atIndex:9];
                [enc setBytes:&hp length:sizeof(hp) atIndex:10];
                [enc dispatchThreadgroups:MTLSizeMake((chunk_vecs + 3u) / 4u, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            }

            // Pass 3: Pack winning Hessian-optimal words_best / seeds_best into coalesced stripes
            HostPackStripesParams pp = {
                .num_groups  = num_groups,
                .rate_q4     = (uint32_t)rate_q4,
                .tc_count    = tc_count,
                .open_chain  = open_chain ? 1u : 0u,
                .codebook    = codebook,
                .compute_snr = want_snr ? 1u : 0u,
                .state_bits  = 12u,
                .pad1        = 0u
            };
            [enc setComputePipelineState:c->psoPack];
            [enc setBuffer:c->bufWordsBest      offset:0 atIndex:0];
            [enc setBuffer:c->bufSeedsBest      offset:0 atIndex:1];
            [enc setBuffer:c->bufStriped[slot]  offset:0 atIndex:2];
            [enc setBuffer:c->bufSeedsOut[slot] offset:0 atIndex:3];
            [enc setBuffer:c->bufWRotVecs       offset:0 atIndex:4];
            [enc setBuffer:c->bufVecScalesF32   offset:0 atIndex:5];
            [enc setBuffer:c->bufSnrOut[slot]   offset:0 atIndex:6];
            [enc setBytes:&pp length:sizeof(pp) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((num_groups + 3u) / 4u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

            [enc endEncoding];
            [cb commit];

            jobs[slot].cb            = cb;
            jobs[slot].row_start     = row0;
            jobs[slot].chunk_rows    = chunk_rows;
            jobs[slot].num_tiles     = num_tiles;
            jobs[slot].num_groups    = num_groups;
            jobs[slot].striped_bytes = (size_t)num_groups * group_bytes;
            jobs[slot].seeds_count   = (size_t)chunk_rows * (size_t)tc_count;
            jobs[slot].active        = true;

            slot ^= 1;
        }

        for (int i = 0; i < SIOQ_GPU_NUM_SLOTS; ++i) {
            int s = (slot + i) % SIOQ_GPU_NUM_SLOTS;
            int rc = drain_hessian_slot(c, &jobs[s], s, tc_count, group_bytes,
                                        open_chain, want_snr,
                                        out_packed_stripes, out_tile_scales_fp16, out_open_seeds,
                                        &acc_sig, &acc_err, &acc_hsig, &acc_herr);
            if (rc != SIOQ_OK) return rc;
        }

        if (out_sig_sum)  *out_sig_sum  = acc_sig;
        if (out_err_sum)  *out_err_sum  = acc_err;
        if (out_hsig_sum) *out_hsig_sum = acc_hsig;
        if (out_herr_sum) *out_herr_sum = acc_herr;
        if (out_snr_db) {
            if (acc_hsig > 0.0 && acc_herr > 0.0) {
                *out_snr_db = (float)(10.0 * log10(acc_hsig / acc_herr));
            } else if (acc_sig > 0.0 && acc_err > 0.0) {
                *out_snr_db = (float)(10.0 * log10(acc_sig / acc_err));
            } else {
                *out_snr_db = 0.0f;
            }
        }
        return SIOQ_OK;
    }
}

static int drain_row_u4_slot(SioqGpuEncCtx *c,
                             SioqChunkJob *job,
                             int slot,
                             uint32_t total_rows,
                             uint32_t tc_count,
                             size_t group_bytes,
                             int open_chain,
                             bool want_snr,
                             uint8_t *out_packed_stripes,
                             uint8_t *out_row_u4_scales,
                             uint16_t *out_open_seeds,
                             double *acc_sig,
                             double *acc_err) {
    if (!job->active) return SIOQ_OK;
    [job->cb waitUntilCompleted];
    NSError *err = job->cb.error;
    job->cb = nil;
    job->active = false;
    if (err) {
        fprintf(stderr, "[sioq_gpu_enc] Metal command buffer error (row_u4): %s\n",
                err.localizedDescription.UTF8String);
        return SIOQ_ERR_IO;
    }

    const size_t sg_off = (size_t)(job->row_start >> 5u) * (size_t)tc_count;
    memcpy(out_packed_stripes + sg_off * group_bytes,
           c->bufStriped[slot].contents,
           job->striped_bytes);

    const size_t sub_rb = (size_t)((tc_count + 1u) >> 1u);
    uint8_t *dst_sup = out_row_u4_scales + (size_t)job->row_start * sizeof(uint16_t);
    uint8_t *dst_u4  = out_row_u4_scales + (size_t)total_rows * sizeof(uint16_t) + (size_t)job->row_start * sub_rb;
    memcpy(dst_sup, c->bufRowSupF16[slot].contents, (size_t)job->chunk_rows * sizeof(uint16_t));
    memcpy(dst_u4,  c->bufRowU4[slot].contents,     (size_t)job->chunk_rows * sub_rb);

    if (open_chain && out_open_seeds) {
        const size_t seed_off = (size_t)job->row_start * (size_t)tc_count;
        memcpy(out_open_seeds + seed_off,
               c->bufSeedsOut[slot].contents,
               job->seeds_count * sizeof(uint16_t));
    }
    if (want_snr) {
        const HostFloat2 *snr = (const HostFloat2 *)c->bufSnrOut[slot].contents;
        for (uint32_t g = 0; g < job->num_groups; ++g) {
            *acc_sig += (double)snr[g].sig;
            *acc_err += (double)snr[g].err;
        }
    }
    return SIOQ_OK;
}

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
    float *out_snr_db)
{
    if (!ctx || !W_rowmajor || !out_packed_stripes || !out_row_u4_scales) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (rows == 0u || cols == 0u || (rows & 127u) != 0u || (cols & 127u) != 0u || (cols >> 7u) > 256u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (state_bits != 12u && state_bits != 16u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (!valid_rate_q4(rate_q4) || !valid_gpu_codebook(codebook)) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (open_chain && !out_open_seeds) {
        return SIOQ_ERR_INVALID_ARG;
    }

    @autoreleasepool {
        SioqGpuEncCtx *c = (SioqGpuEncCtx *)ctx;
        const uint32_t tc_count    = cols >> 7u;
        const size_t   group_bytes = (size_t)rate_q4 * 128u;
        const uint32_t bp_stride   = (state_bits == 16u)
            ? ((rate_q4 == 16u) ? 2048u : ((rate_q4 >= 12u) ? 4096u : 8192u))
            : ((rate_q4 == 16u) ? 128u  : ((rate_q4 >= 12u) ? 256u  : 512u));

        const uint32_t chunk_vec_cap = (state_bits == 16u)
            ? ((c->target_chunk_vecs >= 16384u) ? 1024u : 512u)
            : c->target_chunk_vecs;
        uint32_t max_tr_chunk = chunk_vec_cap / cols;
        if (max_tr_chunk == 0u) max_tr_chunk = 1u;
        const uint32_t total_tr = rows >> 7u;
        if (max_tr_chunk > total_tr) max_tr_chunk = total_tr;

        const uint32_t max_chunk_vecs = max_tr_chunk * cols;
        const size_t   need_bp_bytes  = (size_t)max_chunk_vecs * 128u * (size_t)bp_stride;
        if (!ensure_chunk_buffers(c, max_chunk_vecs, need_bp_bytes)) return SIOQ_ERR_OOM;
        if (state_bits == 16u) {
            const size_t need_cost16 = (size_t)max_chunk_vecs * 2u * 65536u * sizeof(uint16_t);
            if (!ensure_cost16_buffer(c, need_cost16)) return SIOQ_ERR_OOM;
        }
        if (!ensure_signs(c, seed_left, rows, seed_right, cols)) return SIOQ_ERR_OOM;

        const bool  want_snr   = (out_snr_db != NULL);
        const float scale_mult = optimal_scale_mult(c, codebook, rate_q4, state_bits);

        SioqChunkJob jobs[SIOQ_GPU_NUM_SLOTS];
        memset(jobs, 0, sizeof(jobs));
        double acc_sig = 0.0, acc_err = 0.0;
        int slot = 0;

        for (uint32_t tr0 = 0u; tr0 < total_tr; tr0 += max_tr_chunk) {
            uint32_t chunk_tr = total_tr - tr0;
            if (chunk_tr > max_tr_chunk) chunk_tr = max_tr_chunk;
            const uint32_t row0       = tr0 << 7u;
            const uint32_t chunk_rows = chunk_tr << 7u;
            const uint32_t chunk_vecs = chunk_tr * cols;
            const uint32_t num_tiles  = chunk_tr * tc_count;
            const uint32_t num_groups = (chunk_rows >> 5u) * tc_count;

            int rc = drain_row_u4_slot(c, &jobs[slot], slot, rows, tc_count, group_bytes,
                                       open_chain, want_snr,
                                       out_packed_stripes, out_row_u4_scales, out_open_seeds,
                                       &acc_sig, &acc_err);
            if (rc != SIOQ_OK) {
                int other = slot ^ 1;
                if (jobs[other].active) {
                    [jobs[other].cb waitUntilCompleted];
                    jobs[other].cb = nil;
                    jobs[other].active = false;
                }
                return rc;
            }

            memcpy(c->bufWIn[slot].contents,
                   W_rowmajor + (size_t)row0 * (size_t)cols,
                   (size_t)chunk_rows * (size_t)cols * sizeof(float));

            id<MTLCommandBuffer> cb = [c->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            // Pass 1: 2D FWHT-128 -> bufWRotVecs
            HostFwht2dParams fp = { .rows = chunk_rows, .cols = cols, .row_offset = row0, .scale_mult = scale_mult };
            [enc setComputePipelineState:c->psoFwht];
            [enc setBuffer:c->bufWIn[slot]           offset:0 atIndex:0];
            [enc setBuffer:c->bufSignsL              offset:0 atIndex:1];
            [enc setBuffer:c->bufSignsR              offset:0 atIndex:2];
            [enc setBuffer:c->bufWRotVecs            offset:0 atIndex:3];
            [enc setBuffer:c->bufTileScalesF16[slot] offset:0 atIndex:4];
            [enc setBuffer:c->bufVecScalesF32        offset:0 atIndex:5];
            [enc setBytes:&fp length:sizeof(fp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(tc_count, chunk_tr, 1u)
                threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

            // Pass 1.5: Per-(row, tc) ROW_U4_G128 scales -> bufRowSupF16, bufRowU4, bufVecScalesF32
            HostRowU4G128Params rp = { .rows = chunk_rows, .tc_count = tc_count, .scale_mult = scale_mult, .pad0 = 0u };
            [enc setComputePipelineState:c->psoRowU4Scales];
            [enc setBuffer:c->bufWRotVecs         offset:0 atIndex:0];
            [enc setBuffer:c->bufRowSupF16[slot]  offset:0 atIndex:1];
            [enc setBuffer:c->bufRowU4[slot]      offset:0 atIndex:2];
            [enc setBuffer:c->bufVecScalesF32     offset:0 atIndex:3];
            [enc setBytes:&rp length:sizeof(rp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(chunk_rows, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

            // Pass 2: Viterbi Trellis Encoder (reads per-vector bufVecScalesF32!)
            HostViterbiEncParams vp = {
                .num_vecs = chunk_vecs, .rate_q4 = (uint32_t)rate_q4,
                .open_chain = open_chain ? 1u : 0u, .codebook = codebook
            };
            if (state_bits == 16u) {
                [enc setComputePipelineState:c->psoViterbi16];
                [enc setBuffer:c->bufWRotVecs      offset:0 atIndex:0];
                [enc setBuffer:c->bufVecScalesF32  offset:0 atIndex:1];
                [enc setBuffer:c->bufWordsOut      offset:0 atIndex:2];
                [enc setBuffer:c->bufSeedsRaw      offset:0 atIndex:3];
                [enc setBuffer:c->bufBpScratch     offset:0 atIndex:4];
                [enc setBuffer:c->bufCost16Scratch offset:0 atIndex:5];
                [enc setBytes:&vp length:sizeof(vp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(chunk_vecs, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            } else {
                [enc setComputePipelineState:c->psoViterbi];
                [enc setBuffer:c->bufWRotVecs     offset:0 atIndex:0];
                [enc setBuffer:c->bufVecScalesF32 offset:0 atIndex:1];
                [enc setBuffer:c->bufWordsOut     offset:0 atIndex:2];
                [enc setBuffer:c->bufSeedsRaw     offset:0 atIndex:3];
                [enc setBuffer:c->bufBpScratch    offset:0 atIndex:4];
                [enc setBytes:&vp length:sizeof(vp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(chunk_vecs, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            }

            // Pass 3: Coalesced 32-Lane Stripe Packer + GPU SNR against per-vector bufVecScalesF32
            HostPackStripesParams pp = {
                .num_groups = num_groups, .rate_q4 = (uint32_t)rate_q4, .tc_count = tc_count,
                .open_chain = open_chain ? 1u : 0u, .codebook = codebook,
                .compute_snr = want_snr ? 1u : 0u, .state_bits = state_bits, .pad1 = 0u
            };
            [enc setComputePipelineState:c->psoPack];
            [enc setBuffer:c->bufWordsOut       offset:0 atIndex:0];
            [enc setBuffer:c->bufSeedsRaw       offset:0 atIndex:1];
            [enc setBuffer:c->bufStriped[slot]  offset:0 atIndex:2];
            [enc setBuffer:c->bufSeedsOut[slot] offset:0 atIndex:3];
            [enc setBuffer:c->bufWRotVecs       offset:0 atIndex:4];
            [enc setBuffer:c->bufVecScalesF32   offset:0 atIndex:5];
            [enc setBuffer:c->bufSnrOut[slot]   offset:0 atIndex:6];
            [enc setBytes:&pp length:sizeof(pp) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((num_groups + 3u) / 4u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

            [enc endEncoding];
            [cb commit];

            jobs[slot].cb            = cb;
            jobs[slot].row_start     = row0;
            jobs[slot].chunk_rows    = chunk_rows;
            jobs[slot].num_tiles     = num_tiles;
            jobs[slot].num_groups    = num_groups;
            jobs[slot].striped_bytes = (size_t)num_groups * group_bytes;
            jobs[slot].seeds_count   = (size_t)chunk_rows * (size_t)tc_count;
            jobs[slot].active        = true;

            slot ^= 1;
        }

        for (int i = 0; i < SIOQ_GPU_NUM_SLOTS; ++i) {
            int s = (slot + i) % SIOQ_GPU_NUM_SLOTS;
            int rc = drain_row_u4_slot(c, &jobs[s], s, rows, tc_count, group_bytes,
                                       open_chain, want_snr,
                                       out_packed_stripes, out_row_u4_scales, out_open_seeds,
                                       &acc_sig, &acc_err);
            if (rc != SIOQ_OK) return rc;
        }

        if (out_snr_db) {
            *out_snr_db = (acc_sig > 0.0 && acc_err > 0.0) ? (float)(10.0 * log10(acc_sig / acc_err)) : 0.0f;
        }
        return SIOQ_OK;
    }
}
