// ============================================================================
// SiOQ v0.9.2 Model-Agnostic CUDA GPU POP25 Trellis Encoder (build/libsioq_gpu.so)
// ----------------------------------------------------------------------------
// Implements the exact C ABI of `include/sioq_gpu_enc.h` for NVIDIA GPUs
// (sm_80 / sm_89 / sm_90 / sm_100 / sm_121a), bit-compatible with CPU
// `sioq_trellis_decode_matrix()` and Metal `metal/host/sioq_gpu_enc.m`:
//   1. sioq_fwht128_2d_tile_cuda   : Exact 2D FWHT-128 + per-tile RMS fp16 scale
//   2. sioq_viterbi_encode_12b_cuda: 12-bit SMEM-resident Viterbi (4,096 states)
//   3. sioq_viterbi_encode_16b_cuda: 16-bit procedural-POP25 Viterbi (65,536 states)
//   4. sioq_tile_ls_refit_cuda     : Closed-form per-128x128-tile LS scale refit
//   5. sioq_pack_stripes_cuda      : Coalesced 32-lane uint4/uint2/uint stripe packer
//   6. sioq_hessian_prox_step_cuda : Exact diagonal-Hessian proximal Viterbi step
// ============================================================================

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "sioq_format.h"
#include "sioq_gpu_enc.h"
#include "sioq_math.h"

#define SIOQ_CUDA_CHECK(call)                                                      \
    do {                                                                           \
        cudaError_t _e = (call);                                                   \
        if (_e != cudaSuccess) {                                                   \
            fprintf(stderr, "[sioq_gpu_enc.cu] CUDA error at %s:%d: %s\n",         \
                    __FILE__, __LINE__, cudaGetErrorString(_e));                   \
            return SIOQ_ERR_IO;                                                    \
        }                                                                          \
    } while (0)

// ============================================================================
// Device Helpers: POP25 Codebook, Warp FWHT-128, Bit Windows
// ============================================================================

__device__ __forceinline__ int8_t sioq_pop25_eval_i8_dev(uint16_t state16) {
    uint32_t m = (uint32_t(state16) * 0xCBAC1FEDu + 0x9E3779B9u) >> 8u;
    return int8_t(__popc(m) - 12);
}

__constant__ int8_t c_sioq_cpt_lut_i8[64] = {
    -120, -105, -95, -88, -82, -77, -72, -68,
     -64,  -60, -57, -54, -51, -48, -45, -42,
     -39,  -36, -34, -31, -29, -26, -24, -21,
     -19,  -16, -13, -11,  -8,  -6,  -3,   0,
       3,    6,   8,  11,  13,  16,  19,  21,
      24,   26,  29,  31,  34,  36,  39,  42,
      45,   48,  51,  54,  57,  60,  64,  68,
      72,   77,  82,  88,  95, 105, 120,   0
};

__device__ __forceinline__ int8_t sioq_cpt_eval_i8_dev(uint16_t state16) {
    const uint32_t u1 = (uint32_t(state16) * 0x9E3779B1u + 0x243F6A88u) >> 27u;
    const uint32_t u2 = (uint32_t(state16) * 0x85EBCA77u + 0xB7E15162u) >> 27u;
    return c_sioq_cpt_lut_i8[u1 + u2];
}

__device__ __forceinline__ int8_t sioq_cb_eval_i8_dev(uint16_t state16, uint32_t codebook) {
    return (codebook == uint32_t(SIOQ_CB_CPT_I8))
        ? sioq_cpt_eval_i8_dev(state16)
        : sioq_pop25_eval_i8_dev(state16);
}

__device__ __forceinline__ float sioq_eval_codebook_f32_dev(uint32_t st, uint32_t state_bits) {
    uint16_t s16 = (state_bits == 16u) ? uint16_t(st) : uint16_t(st << 4u);
    return float(sioq_pop25_eval_i8_dev(s16));
}

__device__ __forceinline__ void sioq_rate_pat_dev(uint32_t rate_q4, uint32_t pat[4]) {
    switch (rate_q4) {
        case  8u: pat[0] = 2u; pat[1] = 2u; pat[2] = 2u; pat[3] = 2u; break;
        case  9u: pat[0] = 2u; pat[1] = 2u; pat[2] = 2u; pat[3] = 3u; break;
        case 10u: pat[0] = 2u; pat[1] = 3u; pat[2] = 2u; pat[3] = 3u; break;
        case 11u: pat[0] = 2u; pat[1] = 3u; pat[2] = 3u; pat[3] = 3u; break;
        case 12u: pat[0] = 3u; pat[1] = 3u; pat[2] = 3u; pat[3] = 3u; break;
        case 13u: pat[0] = 3u; pat[1] = 3u; pat[2] = 3u; pat[3] = 4u; break;
        case 14u: pat[0] = 3u; pat[1] = 4u; pat[2] = 3u; pat[3] = 4u; break;
        default:  pat[0] = 4u; pat[1] = 4u; pat[2] = 4u; pat[3] = 4u; break;
    }
}

__device__ __forceinline__ uint32_t sioq_read_nbits_dev(const uint32_t *wd, uint32_t bit_pos, uint32_t k) {
    uint32_t widx = bit_pos >> 5u;
    uint32_t boff = bit_pos & 31u;
    uint32_t val = wd[widx] >> boff;
    if (boff + k > 32u) {
        val |= wd[widx + 1u] << (32u - boff);
    }
    return val & ((1u << k) - 1u);
}

__device__ __forceinline__ uint32_t sioq_read_window_ring_dev(
    const uint32_t *wd, uint32_t nw, uint32_t bit_pos, uint32_t state_bits)
{
    uint32_t widx = bit_pos >> 5u;
    uint32_t boff = bit_pos & 31u;
    uint32_t val = wd[widx] >> boff;
    if (boff + state_bits > 32u) {
        uint32_t w1 = wd[(widx + 1u < nw) ? (widx + 1u) : 0u];
        val |= w1 << (32u - boff);
    }
    return val & ((1u << state_bits) - 1u);
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_min(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fminf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

// Exact normalized 128-point Sylvester FWHT across 1 warp (4 elements per lane)
__device__ __forceinline__ float4 sioq_warp_fwht128(float4 v, uint32_t lane) {
    // Stage 0 (stride 1 inside float4)
    float a0 = v.x + v.y, b0 = v.x - v.y;
    float a1 = v.z + v.w, b1 = v.z - v.w;
    // Stage 1 (stride 2 inside float4)
    float4 x = make_float4(a0 + a1, b0 + b1, a0 - a1, b0 - b1);
    // Stages 2..6 (inter-lane butterfly via __shfl_xor_sync)
    #pragma unroll
    for (uint32_t mask = 1u; mask <= 16u; mask <<= 1u) {
        float px = __shfl_xor_sync(0xFFFFFFFFu, x.x, mask);
        float py = __shfl_xor_sync(0xFFFFFFFFu, x.y, mask);
        float pz = __shfl_xor_sync(0xFFFFFFFFu, x.z, mask);
        float pw = __shfl_xor_sync(0xFFFFFFFFu, x.w, mask);
        if ((lane & mask) != 0u) {
            x.x = px - x.x;
            x.y = py - x.y;
            x.z = pz - x.z;
            x.w = pw - x.w;
        } else {
            x.x = x.x + px;
            x.y = x.y + py;
            x.z = x.z + pz;
            x.w = x.w + pw;
        }
    }
    constexpr float INV_SQRT128 = 0.08838834764831845f;
    return make_float4(x.x * INV_SQRT128, x.y * INV_SQRT128, x.z * INV_SQRT128, x.w * INV_SQRT128);
}

// ============================================================================
// 1. Exact 2D FWHT-128 + Per-Tile RMS Scale Kernel (1 block = 128 threads/tile)
// ============================================================================

__global__ void sioq_fwht128_2d_tile_cuda(
    const float *__restrict__ W_in,
    const float *__restrict__ signs_left,
    const float *__restrict__ signs_right,
    float       *__restrict__ W_rot_vecs,
    uint16_t    *__restrict__ tile_scales_f16,
    float       *__restrict__ vec_scales_f32,
    uint32_t rows,
    uint32_t cols,
    uint32_t row_offset,
    float    scale_mult)
{
    const uint32_t tc = blockIdx.x;
    const uint32_t tr = blockIdx.y;
    const uint32_t tc_count = cols >> 7u;
    const uint32_t tr_count = rows >> 7u;
    if (tc >= tc_count || tr >= tr_count) return;

    const uint32_t tid  = threadIdx.x;
    const uint32_t sgi  = tid >> 5u;
    const uint32_t lane = tid & 31u;

    __shared__ float tg_strip[128][33];
    __shared__ float tg_sL[128];
    __shared__ float tg_sR[128];
    __shared__ float tg_red[4];

    tg_sL[tid] = signs_left[row_offset + tr * 128u + tid];
    tg_sR[tid] = signs_right[tc * 128u + tid];
    __syncthreads();

    const float4 sr4 = make_float4(
        tg_sR[lane * 4u + 0u], tg_sR[lane * 4u + 1u],
        tg_sR[lane * 4u + 2u], tg_sR[lane * 4u + 3u]);

    for (uint32_t r = sgi; r < 128u; r += 4u) {
        const size_t src_off = size_t(tr * 128u + r) * size_t(cols) + size_t(tc * 128u);
        const float4 w4 = reinterpret_cast<const float4 *>(W_in + src_off)[lane];
        const float4 prod = make_float4(w4.x * sr4.x, w4.y * sr4.y, w4.z * sr4.z, w4.w * sr4.w);
        const float4 rot_r = sioq_warp_fwht128(prod, lane);
        const uint32_t sg_idx  = (tr * 4u + (r >> 5u)) * tc_count + tc;
        const uint32_t vec_idx = sg_idx * 32u + (r & 31u);
        reinterpret_cast<float4 *>(W_rot_vecs + size_t(vec_idx) * 128u)[lane] = rot_r;
    }
    __syncthreads();

    const uint32_t r0 = lane * 4u;
    const float4 sl4 = make_float4(tg_sL[r0 + 0u], tg_sL[r0 + 1u], tg_sL[r0 + 2u], tg_sL[r0 + 3u]);
    float local_sum_sq = 0.0f;

    for (uint32_t c_blk = 0u; c_blk < 128u; c_blk += 32u) {
        for (uint32_t r = sgi; r < 128u; r += 4u) {
            const uint32_t sg_idx  = (tr * 4u + (r >> 5u)) * tc_count + tc;
            const uint32_t vec_idx = sg_idx * 32u + (r & 31u);
            tg_strip[r][lane] = W_rot_vecs[size_t(vec_idx) * 128u + size_t(c_blk + lane)];
        }
        __syncthreads();

        for (uint32_t c = sgi; c < 32u; c += 4u) {
            const float4 col4 = make_float4(
                tg_strip[r0 + 0u][c] * sl4.x,
                tg_strip[r0 + 1u][c] * sl4.y,
                tg_strip[r0 + 2u][c] * sl4.z,
                tg_strip[r0 + 3u][c] * sl4.w);
            const float4 rot_c = sioq_warp_fwht128(col4, lane);
            local_sum_sq += rot_c.x * rot_c.x + rot_c.y * rot_c.y + rot_c.z * rot_c.z + rot_c.w * rot_c.w;
            tg_strip[r0 + 0u][c] = rot_c.x;
            tg_strip[r0 + 1u][c] = rot_c.y;
            tg_strip[r0 + 2u][c] = rot_c.z;
            tg_strip[r0 + 3u][c] = rot_c.w;
        }
        __syncthreads();

        for (uint32_t r = sgi; r < 128u; r += 4u) {
            const uint32_t sg_idx  = (tr * 4u + (r >> 5u)) * tc_count + tc;
            const uint32_t vec_idx = sg_idx * 32u + (r & 31u);
            W_rot_vecs[size_t(vec_idx) * 128u + size_t(c_blk + lane)] = tg_strip[r][lane];
        }
        __syncthreads();
    }

    const float sg_sq = warp_sum(local_sum_sq);
    if (lane == 0u) tg_red[sgi] = sg_sq;
    __syncthreads();

    const float total_sq = (tg_red[0] + tg_red[1]) + (tg_red[2] + tg_red[3]);
    const float rms = sqrtf(total_sq * (1.0f / 16384.0f));
    const __half sc_h = __float2half_rn(rms * scale_mult);
    const float  sc_f = __half2float(sc_h);

    if (tid == 0u) {
        tile_scales_f16[tr * tc_count + tc] = __half_as_ushort(sc_h);
    }
    const uint32_t out_sg_idx  = (tr * 4u + (tid >> 5u)) * tc_count + tc;
    const uint32_t out_vec_idx = out_sg_idx * 32u + (tid & 31u);
    vec_scales_f32[out_vec_idx] = sc_f;
}

// ============================================================================
// 2. 12-Bit SMEM-Resident Viterbi Encoder (128 threads/block, 1 block/vector)
// ============================================================================

template <uint32_t K_BITS>
__device__ __forceinline__ float sioq_viterbi_step_12b_cuda(
    const __half *cost_cur,
    __half       *cost_nxt,
    const __half *tg_lut,
    uint8_t      *bp_row,
    float         wn,
    float         step_shift,
    bool          write_bp,
    uint32_t      tid)
{
    constexpr uint32_t K = 1u << K_BITS;
    constexpr uint32_t M = 4096u >> K_BITS;
    constexpr uint32_t M_HALF = M >> 1u;
    constexpr uint32_t PAIRS_PER_T = M_HALF >> 7u;

    const __half2 *cur2 = reinterpret_cast<const __half2 *>(cost_cur);
    float my_min = 60000.0f;

    #pragma unroll
    for (uint32_t p = 0u; p < PAIRS_PER_T; ++p) {
        const uint32_t byte_idx = p * 128u + tid;
        const float2 c0 = __half22float2(cur2[byte_idx]);
        float b0 = c0.x, b1 = c0.y;
        uint32_t hi0 = 0u, hi1 = 0u;

        #pragma unroll
        for (uint32_t hi = 1u; hi < K; ++hi) {
            const float2 vc = __half22float2(cur2[byte_idx + hi * M_HALF]);
            if (vc.x < b0) { b0 = vc.x; hi0 = hi; }
            if (vc.y < b1) { b1 = vc.y; hi1 = hi; }
        }

        if (write_bp) {
            bp_row[byte_idx] = uint8_t(hi0 | (hi1 << 4u));
        }

        const bool ok0 = (b0 < 50000.0f);
        const bool ok1 = (b1 < 50000.0f);
        const float bc0 = ok0 ? fmaxf(0.0f, b0 - step_shift) : 60000.0f;
        const float bc1 = ok1 ? fmaxf(0.0f, b1 - step_shift) : 60000.0f;

        const uint32_t s_base0 = (byte_idx << 1u) << K_BITS;
        const uint32_t s_base1 = s_base0 + K;

        if (ok0) {
            #pragma unroll
            for (uint32_t q = 0u; q < K; ++q) {
                const float d = wn - __half2float(tg_lut[s_base0 + q]);
                const float c = fminf(49000.0f, fmaf(d, d, bc0));
                cost_nxt[s_base0 + q] = __float2half_rn(c);
                my_min = fminf(my_min, c);
            }
        } else {
            #pragma unroll
            for (uint32_t q = 0u; q < K; ++q) cost_nxt[s_base0 + q] = __float2half_rn(60000.0f);
        }

        if (ok1) {
            #pragma unroll
            for (uint32_t q = 0u; q < K; ++q) {
                const float d = wn - __half2float(tg_lut[s_base1 + q]);
                const float c = fminf(49000.0f, fmaf(d, d, bc1));
                cost_nxt[s_base1 + q] = __float2half_rn(c);
                my_min = fminf(my_min, c);
            }
        } else {
            #pragma unroll
            for (uint32_t q = 0u; q < K; ++q) cost_nxt[s_base1 + q] = __float2half_rn(60000.0f);
        }
    }
    return my_min;
}

__global__ void sioq_viterbi_encode_12b_cuda(
    const float *__restrict__ W_in,
    const float *__restrict__ scales,
    uint32_t    *__restrict__ words_out,
    uint16_t    *__restrict__ seeds_out,
    uint8_t     *__restrict__ bp_scratch,
    uint32_t num_vecs,
    uint32_t rate_q4,
    uint32_t open_chain)
{
    const uint32_t tgid = blockIdx.x;
    if (tgid >= num_vecs) return;

    const uint32_t tid  = threadIdx.x;
    const uint32_t sgi  = tid >> 5u;
    const uint32_t lane = tid & 31u;

    __shared__ __half   tg_lut[4096];
    __shared__ __half   tg_cost[2][4096];
    __shared__ float    tg_w[128];
    __shared__ float    tg_min_val[128];
    __shared__ uint32_t tg_min_idx[128];
    __shared__ float    tg_sg_min[2][4];
    __shared__ uint32_t tg_pinned_state;

    for (uint32_t s = tid; s < 4096u; s += 128u) {
        tg_lut[s] = __float2half_rn(float(sioq_pop25_eval_i8_dev(uint16_t(s << 4u))));
    }

    const float sc = scales[tgid];
    const float inv_sc = (sc > 1e-30f) ? (1.0f / sc) : 0.0f;
    tg_w[tid] = W_in[size_t(tgid) * 128u + size_t(tid)] * inv_sc;
    __syncthreads();

    uint32_t pat[4];
    sioq_rate_pat_dev(rate_q4, pat);
    const uint32_t nw = rate_q4;
    const uint32_t bp_stride = (nw == 16u) ? 128u : ((nw >= 12u) ? 256u : 512u);
    const size_t bp_vec_base = size_t(tgid) * (128u * size_t(bp_stride));

    const uint32_t num_passes = (open_chain != 0u) ? 1u : 2u;
    uint32_t pinned_state = 0u;

    for (uint32_t pass = 0u; pass < num_passes; ++pass) {
        for (uint32_t s = tid; s < 4096u; s += 128u) {
            tg_cost[0][s] = (pass == 0u || s == pinned_state)
                ? __float2half_rn(0.0f) : __float2half_rn(60000.0f);
        }
        if (tid < 4u) {
            tg_sg_min[0][tid] = 0.0f;
            tg_sg_min[1][tid] = 0.0f;
        }
        __syncthreads();

        uint32_t cur = 0u;
        const bool ring_p0 = (open_chain == 0u && pass == 0u);

        for (uint32_t step = 0u; step < 128u; ++step) {
            const uint32_t t_eff = ring_p0 ? ((step + 64u) & 127u) : step;
            const uint32_t k = pat[t_eff & 3u];
            const float wn = tg_w[t_eff];
            const uint32_t nxt = 1u - cur;
            const bool write_bp = (pass == num_passes - 1u) || (ring_p0 && step >= 64u);
            const float step_shift = fminf(fminf(tg_sg_min[cur][0], tg_sg_min[cur][1]),
                                           fminf(tg_sg_min[cur][2], tg_sg_min[cur][3]));
            uint8_t *bp_row = bp_scratch + bp_vec_base + size_t(t_eff) * size_t(bp_stride);

            float my_min;
            if (k == 3u) {
                my_min = sioq_viterbi_step_12b_cuda<3u>(tg_cost[cur], tg_cost[nxt], tg_lut, bp_row, wn, step_shift, write_bp, tid);
            } else if (k == 4u) {
                my_min = sioq_viterbi_step_12b_cuda<4u>(tg_cost[cur], tg_cost[nxt], tg_lut, bp_row, wn, step_shift, write_bp, tid);
            } else {
                my_min = sioq_viterbi_step_12b_cuda<2u>(tg_cost[cur], tg_cost[nxt], tg_lut, bp_row, wn, step_shift, write_bp, tid);
            }
            const float sg_m = warp_min(my_min);
            if (lane == 0u) tg_sg_min[nxt][sgi] = sg_m;
            cur = nxt;
            __syncthreads();
        }

        if (pass == 0u) {
            float lmin = 1e30f;
            uint32_t lidx = 0u;
            for (uint32_t s = tid; s < 4096u; s += 128u) {
                const float v = __half2float(tg_cost[cur][s]);
                if (v < lmin) { lmin = v; lidx = s; }
            }
            tg_min_val[tid] = lmin;
            tg_min_idx[tid] = lidx;
            __syncthreads();

            for (uint32_t stride = 64u; stride > 0u; stride >>= 1u) {
                if (tid < stride && tg_min_val[tid + stride] < tg_min_val[tid]) {
                    tg_min_val[tid] = tg_min_val[tid + stride];
                    tg_min_idx[tid] = tg_min_idx[tid + stride];
                }
                __syncthreads();
            }

            if (ring_p0) {
                if (tid == 0u) {
                    uint32_t s = tg_min_idx[0];
                    for (int t = 63; t >= 0; --t) {
                        const uint32_t k = pat[uint32_t(t) & 3u];
                        const uint32_t base = s >> k;
                        const uint8_t bpb = bp_scratch[bp_vec_base + size_t(t) * size_t(bp_stride) + size_t(base >> 1u)];
                        const uint32_t hi = ((base & 1u) != 0u) ? uint32_t(bpb >> 4u) : uint32_t(bpb & 0x0Fu);
                        s = base | (hi << (12u - k));
                    }
                    tg_pinned_state = s & 0x0FFFu;
                }
                __syncthreads();
                pinned_state = tg_pinned_state;
            } else {
                pinned_state = tg_min_idx[0];
            }
        }
    }

    if (tid == 0u) {
        uint8_t sym[128];
        uint32_t s = pinned_state;
        for (int t = 127; t >= 0; --t) {
            const uint32_t k = pat[uint32_t(t) & 3u];
            sym[t] = uint8_t(s & ((1u << k) - 1u));
            const uint32_t base = s >> k;
            const uint8_t bpb = bp_scratch[bp_vec_base + size_t(t) * size_t(bp_stride) + size_t(base >> 1u)];
            const uint32_t hi = ((base & 1u) != 0u) ? uint32_t(bpb >> 4u) : uint32_t(bpb & 0x0Fu);
            s = base | (hi << (12u - k));
        }
        seeds_out[tgid] = uint16_t(s & 0x0FFFu);

        uint32_t out_w[16] = {0};
        const bool rev_win = (open_chain == 0u);
        const uint32_t total_bits = nw * 32u;
        uint32_t end_bit = 0u;
        for (uint32_t t = 0u; t < 128u; ++t) {
            const uint32_t k = pat[t & 3u];
            const uint32_t u = uint32_t(sym[t]) & ((1u << k) - 1u);
            const uint32_t bit_pos = rev_win ? (total_bits - (end_bit + k)) : end_bit;
            const uint32_t widx = bit_pos >> 5u;
            const uint32_t boff = bit_pos & 31u;
            out_w[widx] |= (u << boff);
            if (boff + k > 32u) out_w[widx + 1u] |= (u >> (32u - boff));
            end_bit += k;
        }
        uint32_t *dst = words_out + size_t(tgid) * size_t(nw);
        for (uint32_t w = 0u; w < nw; ++w) dst[w] = out_w[w];
    }
}

// ============================================================================
// 3. 16-Bit (65,536-State) Procedural-POP25 Viterbi Encoder (256 threads/block)
// ============================================================================

template <uint32_t K_BITS>
__device__ __forceinline__ float sioq_viterbi_step_16b_cuda(
    const __half *cost_cur,
    __half       *cost_nxt,
    uint8_t      *bp_row,
    float         wn,
    float         step_shift,
    bool          write_bp,
    uint32_t      tid)
{
    constexpr uint32_t K = 1u << K_BITS;
    constexpr uint32_t M = 65536u >> K_BITS;
    constexpr uint32_t M_HALF = M >> 1u;
    constexpr uint32_t PAIRS_PER_T = M_HALF >> 8u;

    const __half2 *cur2 = reinterpret_cast<const __half2 *>(cost_cur);
    float my_min = 60000.0f;

    for (uint32_t p = 0u; p < PAIRS_PER_T; ++p) {
        const uint32_t byte_idx = p * 256u + tid;
        const float2 c0 = __half22float2(cur2[byte_idx]);
        float b0 = c0.x, b1 = c0.y;
        uint32_t hi0 = 0u, hi1 = 0u;

        #pragma unroll
        for (uint32_t hi = 1u; hi < K; ++hi) {
            const float2 vc = __half22float2(cur2[byte_idx + hi * M_HALF]);
            if (vc.x < b0) { b0 = vc.x; hi0 = hi; }
            if (vc.y < b1) { b1 = vc.y; hi1 = hi; }
        }

        if (write_bp) bp_row[byte_idx] = uint8_t(hi0 | (hi1 << 4u));

        const bool ok0 = (b0 < 50000.0f);
        const bool ok1 = (b1 < 50000.0f);
        const float bc0 = ok0 ? fmaxf(0.0f, b0 - step_shift) : 60000.0f;
        const float bc1 = ok1 ? fmaxf(0.0f, b1 - step_shift) : 60000.0f;

        const uint32_t s_base0 = (byte_idx << 1u) << K_BITS;
        const uint32_t s_base1 = s_base0 + K;

        if (ok0) {
            #pragma unroll
            for (uint32_t q = 0u; q < K; ++q) {
                const float d = wn - float(sioq_pop25_eval_i8_dev(uint16_t(s_base0 + q)));
                const float c = fminf(49000.0f, fmaf(d, d, bc0));
                cost_nxt[s_base0 + q] = __float2half_rn(c);
                my_min = fminf(my_min, c);
            }
        } else {
            #pragma unroll
            for (uint32_t q = 0u; q < K; ++q) cost_nxt[s_base0 + q] = __float2half_rn(60000.0f);
        }

        if (ok1) {
            #pragma unroll
            for (uint32_t q = 0u; q < K; ++q) {
                const float d = wn - float(sioq_pop25_eval_i8_dev(uint16_t(s_base1 + q)));
                const float c = fminf(49000.0f, fmaf(d, d, bc1));
                cost_nxt[s_base1 + q] = __float2half_rn(c);
                my_min = fminf(my_min, c);
            }
        } else {
            #pragma unroll
            for (uint32_t q = 0u; q < K; ++q) cost_nxt[s_base1 + q] = __float2half_rn(60000.0f);
        }
    }
    return my_min;
}

__global__ void sioq_viterbi_encode_16b_cuda(
    const float *__restrict__ W_in,
    const float *__restrict__ scales,
    uint32_t    *__restrict__ words_out,
    uint16_t    *__restrict__ seeds_out,
    uint8_t     *__restrict__ bp_scratch,
    __half      *__restrict__ cost_scratch,
    uint32_t num_vecs,
    uint32_t rate_q4,
    uint32_t open_chain)
{
    const uint32_t tgid = blockIdx.x;
    if (tgid >= num_vecs) return;

    const uint32_t tid  = threadIdx.x;
    const uint32_t sgi  = tid >> 5u;
    const uint32_t lane = tid & 31u;

    __shared__ float    tg_w[128];
    __shared__ float    tg_min_val[256];
    __shared__ uint32_t tg_min_idx[256];
    __shared__ float    tg_sg_min[2][8];
    __shared__ uint32_t tg_pinned_state;

    const float sc = scales[tgid];
    const float inv_sc = (sc > 1e-30f) ? (1.0f / sc) : 0.0f;
    if (tid < 128u) tg_w[tid] = W_in[size_t(tgid) * 128u + size_t(tid)] * inv_sc;
    __syncthreads();

    uint32_t pat[4];
    sioq_rate_pat_dev(rate_q4, pat);
    const uint32_t nw = rate_q4;
    const uint32_t bp_stride = (nw == 16u) ? 2048u : ((nw >= 12u) ? 4096u : 8192u);
    const size_t bp_vec_base = size_t(tgid) * (128u * size_t(bp_stride));
    __half *cost0 = cost_scratch + size_t(tgid) * 131072u;
    __half *cost1 = cost0 + 65536u;

    const uint32_t num_passes = (open_chain != 0u) ? 1u : 2u;
    uint32_t pinned_state = 0u;

    for (uint32_t pass = 0u; pass < num_passes; ++pass) {
        for (uint32_t s = tid; s < 65536u; s += 256u) {
            cost0[s] = (pass == 0u || s == pinned_state)
                ? __float2half_rn(0.0f) : __float2half_rn(60000.0f);
        }
        if (tid < 8u) {
            tg_sg_min[0][tid] = 0.0f;
            tg_sg_min[1][tid] = 0.0f;
        }
        __syncthreads();

        uint32_t cur = 0u;
        const bool ring_p0 = (open_chain == 0u && pass == 0u);

        for (uint32_t step = 0u; step < 128u; ++step) {
            const uint32_t t_eff = ring_p0 ? ((step + 64u) & 127u) : step;
            const uint32_t k = pat[t_eff & 3u];
            const float wn = tg_w[t_eff];
            const uint32_t nxt = 1u - cur;
            const bool write_bp = (pass == num_passes - 1u) || (ring_p0 && step >= 64u);
            const float m0 = fminf(fminf(tg_sg_min[cur][0], tg_sg_min[cur][1]),
                                   fminf(tg_sg_min[cur][2], tg_sg_min[cur][3]));
            const float m1 = fminf(fminf(tg_sg_min[cur][4], tg_sg_min[cur][5]),
                                   fminf(tg_sg_min[cur][6], tg_sg_min[cur][7]));
            const float step_shift = fminf(m0, m1);

            const __half *c_in  = (cur == 0u) ? cost0 : cost1;
            __half       *c_out = (nxt == 0u) ? cost0 : cost1;
            uint8_t      *bp_row = bp_scratch + bp_vec_base + size_t(t_eff) * size_t(bp_stride);

            float my_min;
            if (k == 3u) {
                my_min = sioq_viterbi_step_16b_cuda<3u>(c_in, c_out, bp_row, wn, step_shift, write_bp, tid);
            } else if (k == 4u) {
                my_min = sioq_viterbi_step_16b_cuda<4u>(c_in, c_out, bp_row, wn, step_shift, write_bp, tid);
            } else {
                my_min = sioq_viterbi_step_16b_cuda<2u>(c_in, c_out, bp_row, wn, step_shift, write_bp, tid);
            }
            const float sg_m = warp_min(my_min);
            if (lane == 0u) tg_sg_min[nxt][sgi] = sg_m;
            cur = nxt;
            __syncthreads();
        }

        if (pass == 0u) {
            const __half *c_final = (cur == 0u) ? cost0 : cost1;
            float lmin = 1e30f;
            uint32_t lidx = 0u;
            for (uint32_t s = tid; s < 65536u; s += 256u) {
                const float v = __half2float(c_final[s]);
                if (v < lmin) { lmin = v; lidx = s; }
            }
            tg_min_val[tid] = lmin;
            tg_min_idx[tid] = lidx;
            __syncthreads();

            for (uint32_t stride = 128u; stride > 0u; stride >>= 1u) {
                if (tid < stride && tg_min_val[tid + stride] < tg_min_val[tid]) {
                    tg_min_val[tid] = tg_min_val[tid + stride];
                    tg_min_idx[tid] = tg_min_idx[tid + stride];
                }
                __syncthreads();
            }

            if (ring_p0) {
                if (tid == 0u) {
                    uint32_t s = tg_min_idx[0];
                    for (int t = 63; t >= 0; --t) {
                        const uint32_t k = pat[uint32_t(t) & 3u];
                        const uint32_t base = s >> k;
                        const uint8_t bpb = bp_scratch[bp_vec_base + size_t(t) * size_t(bp_stride) + size_t(base >> 1u)];
                        const uint32_t hi = ((base & 1u) != 0u) ? uint32_t(bpb >> 4u) : uint32_t(bpb & 0x0Fu);
                        s = base | (hi << (16u - k));
                    }
                    tg_pinned_state = s & 0xFFFFu;
                }
                __syncthreads();
                pinned_state = tg_pinned_state;
            } else {
                pinned_state = tg_min_idx[0];
            }
        }
    }

    if (tid == 0u) {
        uint8_t sym[128];
        uint32_t s = pinned_state;
        for (int t = 127; t >= 0; --t) {
            const uint32_t k = pat[uint32_t(t) & 3u];
            sym[t] = uint8_t(s & ((1u << k) - 1u));
            const uint32_t base = s >> k;
            const uint8_t bpb = bp_scratch[bp_vec_base + size_t(t) * size_t(bp_stride) + size_t(base >> 1u)];
            const uint32_t hi = ((base & 1u) != 0u) ? uint32_t(bpb >> 4u) : uint32_t(bpb & 0x0Fu);
            s = base | (hi << (16u - k));
        }
        seeds_out[tgid] = uint16_t(s & 0xFFFFu);

        uint32_t out_w[16] = {0};
        const bool rev_win = (open_chain == 0u);
        const uint32_t total_bits = nw * 32u;
        uint32_t end_bit = 0u;
        for (uint32_t t = 0u; t < 128u; ++t) {
            const uint32_t k = pat[t & 3u];
            const uint32_t u = uint32_t(sym[t]) & ((1u << k) - 1u);
            const uint32_t bit_pos = rev_win ? (total_bits - (end_bit + k)) : end_bit;
            const uint32_t widx = bit_pos >> 5u;
            const uint32_t boff = bit_pos & 31u;
            out_w[widx] |= (u << boff);
            if (boff + k > 32u) out_w[widx + 1u] |= (u >> (32u - boff));
            end_bit += k;
        }
        uint32_t *dst = words_out + size_t(tgid) * size_t(nw);
        for (uint32_t w = 0u; w < nw; ++w) dst[w] = out_w[w];
    }
}

// ============================================================================
// 4. Exact Per-128x128-Tile Least-Squares Scale Refit Kernel
// ============================================================================

__global__ void sioq_tile_ls_refit_cuda(
    const float    *__restrict__ W_rot_vecs,
    const uint32_t *__restrict__ words_in,
    const uint16_t *__restrict__ seeds_in,
    uint16_t       *__restrict__ tile_scales_f16,
    float          *__restrict__ vec_scales_f32,
    uint32_t tr_count,
    uint32_t tc_count,
    uint32_t rate_q4,
    uint32_t open_chain,
    uint32_t state_bits)
{
    const uint32_t tc = blockIdx.x;
    const uint32_t tr = blockIdx.y;
    if (tc >= tc_count || tr >= tr_count) return;

    const uint32_t tid  = threadIdx.x;
    const uint32_t sgi  = tid >> 5u;
    const uint32_t lane = tid & 31u;

    const uint32_t nw = rate_q4;
    const uint32_t s_bits = (state_bits == 16u) ? 16u : 12u;
    const uint32_t s_mask = (1u << s_bits) - 1u;

    const uint32_t sg_idx  = (tr * 4u + (tid >> 5u)) * tc_count + tc;
    const uint32_t vec_idx = sg_idx * 32u + (tid & 31u);

    uint32_t wd[16];
    const uint32_t *wptr = words_in + size_t(vec_idx) * size_t(nw);
    for (uint32_t w = 0u; w < nw; ++w) wd[w] = wptr[w];

    uint32_t pat[4];
    sioq_rate_pat_dev(nw, pat);

    const float *w_ref = W_rot_vecs + size_t(vec_idx) * 128u;
    float dot_wq = 0.0f, dot_qq = 0.0f;

    if (open_chain != 0u) {
        uint32_t st = uint32_t(seeds_in[vec_idx]) & s_mask;
        uint32_t bp = 0u;
        for (uint32_t t = 0u; t < 128u; ++t) {
            const uint32_t k = pat[t & 3u];
            const uint32_t u = sioq_read_nbits_dev(wd, bp, k);
            st = ((st << k) | u) & s_mask;
            const float qv = sioq_eval_codebook_f32_dev(st, s_bits);
            const float wv = w_ref[t];
            dot_wq = fmaf(wv, qv, dot_wq);
            dot_qq = fmaf(qv, qv, dot_qq);
            bp += k;
        }
    } else {
        const uint32_t total_bits = nw * 32u;
        uint32_t end_bit = 0u;
        for (uint32_t t = 0u; t < 128u; ++t) {
            const uint32_t k = pat[t & 3u];
            end_bit += k;
            const uint32_t rev_pos = total_bits - end_bit;
            const uint32_t st = sioq_read_window_ring_dev(wd, nw, rev_pos, s_bits);
            const float qv = sioq_eval_codebook_f32_dev(st, s_bits);
            const float wv = w_ref[t];
            dot_wq = fmaf(wv, qv, dot_wq);
            dot_qq = fmaf(qv, qv, dot_qq);
        }
    }

    __shared__ float tg_wq[4], tg_qq[4];
    const float sg_wq = warp_sum(dot_wq);
    const float sg_qq = warp_sum(dot_qq);
    if (lane == 0u) { tg_wq[sgi] = sg_wq; tg_qq[sgi] = sg_qq; }
    __syncthreads();

    const float tot_wq = (tg_wq[0] + tg_wq[1]) + (tg_wq[2] + tg_wq[3]);
    const float tot_qq = (tg_qq[0] + tg_qq[1]) + (tg_qq[2] + tg_qq[3]);
    const uint32_t tile_idx = tr * tc_count + tc;
    __half sc_h = __ushort_as_half(tile_scales_f16[tile_idx]);
    if (tot_qq > 1e-12f && tot_wq > 0.0f) {
        const float opt_sc = tot_wq / tot_qq;
        if (isfinite(opt_sc) && opt_sc > 0.0f && opt_sc <= 65504.0f) {
            sc_h = __float2half_rn(opt_sc);
        }
    }
    if (tid == 0u) tile_scales_f16[tile_idx] = __half_as_ushort(sc_h);
    vec_scales_f32[vec_idx] = __half2float(sc_h);
}

// ============================================================================
// 5. Coalesced 32-Lane Stripe Packer + Open-Seed Reorder + Optional GPU SNR
// ============================================================================

__global__ void sioq_pack_stripes_cuda(
    const uint32_t *__restrict__ words_in,
    const uint16_t *__restrict__ seeds_in,
    uint32_t       *__restrict__ striped_out,
    uint16_t       *__restrict__ open_seeds_out,
    const float    *__restrict__ W_rot_vecs,
    const float    *__restrict__ vec_scales_f32,
    float2         *__restrict__ group_snr_out,
    uint32_t num_groups,
    uint32_t rate_q4,
    uint32_t tc_count,
    uint32_t open_chain,
    uint32_t compute_snr,
    uint32_t state_bits)
{
    const uint32_t sgi  = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t gid  = blockIdx.x * 4u + sgi;
    if (gid >= num_groups) return;

    const uint32_t nw = rate_q4;
    const uint32_t group_words = 32u * nw;
    const size_t vec_idx = size_t(gid) * 32u + size_t(lane);
    const uint32_t *src = words_in + vec_idx * size_t(nw);
    uint32_t *dst = striped_out + size_t(gid) * size_t(group_words);

    uint32_t wd[16];
    for (uint32_t w = 0u; w < nw; ++w) wd[w] = src[w];

    uint32_t w_off = 0u, out_off = 0u;
    const uint32_t n_vec4 = nw >> 2u;
    for (uint32_t s = 0u; s < n_vec4; ++s) {
        reinterpret_cast<uint4 *>(dst + out_off)[lane] =
            make_uint4(wd[w_off + 0u], wd[w_off + 1u], wd[w_off + 2u], wd[w_off + 3u]);
        w_off += 4u;
        out_off += 128u;
    }
    if ((nw & 2u) != 0u) {
        reinterpret_cast<uint2 *>(dst + out_off)[lane] = make_uint2(wd[w_off + 0u], wd[w_off + 1u]);
        w_off += 2u;
        out_off += 64u;
    }
    if ((nw & 1u) != 0u) {
        dst[out_off + lane] = wd[w_off];
    }

    const uint16_t seed_v = seeds_in[vec_idx];
    if (open_chain != 0u && tc_count > 0u) {
        const uint32_t n_tile = gid / tc_count;
        const uint32_t tc     = gid % tc_count;
        const uint32_t local_r = n_tile * 32u + lane;
        open_seeds_out[size_t(local_r) * size_t(tc_count) + size_t(tc)] = seed_v;
    }

    if (compute_snr != 0u) {
        const uint32_t s_bits = (state_bits == 16u) ? 16u : 12u;
        const uint32_t s_mask = (1u << s_bits) - 1u;
        uint32_t pat[4];
        sioq_rate_pat_dev(nw, pat);
        const float sc = vec_scales_f32[vec_idx];
        const float *w_ref = W_rot_vecs + vec_idx * 128u;

        float sig = 0.0f, err = 0.0f;
        if (open_chain != 0u) {
            uint32_t st = uint32_t(seed_v) & s_mask;
            uint32_t bp = 0u;
            for (uint32_t t = 0u; t < 128u; ++t) {
                const uint32_t k = pat[t & 3u];
                const uint32_t u = sioq_read_nbits_dev(wd, bp, k);
                st = ((st << k) | u) & s_mask;
                const float w_hat = sioq_eval_codebook_f32_dev(st, s_bits) * sc;
                const float rv = w_ref[t];
                const float d = rv - w_hat;
                sig += rv * rv;
                err += d * d;
                bp += k;
            }
        } else {
            const uint32_t total_bits = nw * 32u;
            uint32_t end_bit = 0u;
            for (uint32_t t = 0u; t < 128u; ++t) {
                const uint32_t k = pat[t & 3u];
                end_bit += k;
                const uint32_t rev_pos = total_bits - end_bit;
                const uint32_t st = sioq_read_window_ring_dev(wd, nw, rev_pos, s_bits);
                const float w_hat = sioq_eval_codebook_f32_dev(st, s_bits) * sc;
                const float rv = w_ref[t];
                const float d = rv - w_hat;
                sig += rv * rv;
                err += d * d;
            }
        }
        const float sg_sig = warp_sum(sig);
        const float sg_err = warp_sum(err);
        if (lane == 0u) group_snr_out[gid] = make_float2(sg_sig, sg_err);
    }
}

// ============================================================================
// 6. Diagonal-Hessian Proximal Gradient Viterbi Step (12-bit, Monotonic L_H)
// ============================================================================

__device__ __forceinline__ float4 sioq_decode_vec4_12b_cuda(
    const uint32_t *words_vec, uint16_t seed_v, float sc,
    uint32_t rate_q4, uint32_t open_chain, uint32_t lane)
{
    uint32_t wd[16];
    for (uint32_t w = 0u; w < rate_q4; ++w) wd[w] = words_vec[w];
    uint32_t pat[4];
    sioq_rate_pat_dev(rate_q4, pat);
    float out[4];
    const uint32_t t0 = lane * 4u;
    if (open_chain != 0u) {
        uint32_t st = uint32_t(seed_v) & 0x0FFFu;
        uint32_t bp = 0u;
        for (uint32_t t = 0u; t < t0 + 4u; ++t) {
            const uint32_t k = pat[t & 3u];
            const uint32_t u = sioq_read_nbits_dev(wd, bp, k);
            st = ((st << k) | u) & 0x0FFFu;
            if (t >= t0) out[t - t0] = sioq_eval_codebook_f32_dev(st, 12u) * sc;
            bp += k;
        }
    } else {
        const uint32_t total_bits = rate_q4 * 32u;
        const uint32_t bits_per_4 = pat[0] + pat[1] + pat[2] + pat[3];
        uint32_t end_bit = lane * bits_per_4;
        for (uint32_t i = 0u; i < 4u; ++i) {
            end_bit += pat[i];
            const uint32_t rev_pos = total_bits - end_bit;
            const uint32_t st = sioq_read_window_ring_dev(wd, rate_q4, rev_pos, 12u);
            out[i] = sioq_eval_codebook_f32_dev(st, 12u) * sc;
        }
    }
    return make_float4(out[0], out[1], out[2], out[3]);
}

__global__ void sioq_hessian_prox_step_cuda(
    const float    *__restrict__ W_rot_vecs,
    const float    *__restrict__ vec_scales_f32,
    const float    *__restrict__ H_diag_chunk,
    const uint32_t *__restrict__ words_cand,
    const uint16_t *__restrict__ seeds_cand,
    uint32_t       *__restrict__ words_best,
    uint16_t       *__restrict__ seeds_best,
    float          *__restrict__ loss_best,
    float          *__restrict__ W_target_out,
    float2         *__restrict__ hsig_herr_out,
    uint32_t num_vecs,
    uint32_t rate_q4,
    uint32_t tc_count,
    uint32_t cols,
    uint32_t expert_out_dim,
    uint32_t open_chain,
    uint32_t is_init)
{
    const uint32_t sgi     = threadIdx.x >> 5u;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t vec_idx = blockIdx.x * 4u + sgi;
    if (vec_idx >= num_vecs) return;

    const uint32_t sg_idx   = vec_idx >> 5u;
    const uint32_t tc       = sg_idx % tc_count;
    const uint32_t row_band = sg_idx / tc_count;
    const uint32_t local_r  = row_band * 32u + (vec_idx & 31u);
    const uint32_t exp_loc  = local_r / expert_out_dim;

    const float sc = vec_scales_f32[vec_idx];
    const float4 w_orig4 = reinterpret_cast<const float4 *>(W_rot_vecs + size_t(vec_idx) * 128u)[lane];
    const float4 h4 = reinterpret_cast<const float4 *>(H_diag_chunk + size_t(exp_loc) * size_t(cols) + size_t(tc) * 128u)[lane];

    const uint32_t *wc_ptr = words_cand + size_t(vec_idx) * size_t(rate_q4);
    const uint16_t seed_c  = seeds_cand[vec_idx];
    const float4 w_hat_c4  = sioq_decode_vec4_12b_cuda(wc_ptr, seed_c, sc, rate_q4, open_chain, lane);

    const float4 diff_c = make_float4(w_hat_c4.x - w_orig4.x, w_hat_c4.y - w_orig4.y,
                                      w_hat_c4.z - w_orig4.z, w_hat_c4.w - w_orig4.w);
    const float4 r_unrot_c4 = sioq_warp_fwht128(diff_c, lane);
    const float4 w_unrot4   = sioq_warp_fwht128(w_orig4, lane);

    const float herr_c = warp_sum(h4.x * r_unrot_c4.x * r_unrot_c4.x +
                                  h4.y * r_unrot_c4.y * r_unrot_c4.y +
                                  h4.z * r_unrot_c4.z * r_unrot_c4.z +
                                  h4.w * r_unrot_c4.w * r_unrot_c4.w);
    const float hsig_v = warp_sum(h4.x * w_unrot4.x * w_unrot4.x +
                                  h4.y * w_unrot4.y * w_unrot4.y +
                                  h4.z * w_unrot4.z * w_unrot4.z +
                                  h4.w * w_unrot4.w * w_unrot4.w);

    bool accept = (is_init != 0u) || (herr_c < loss_best[vec_idx]);
    float4 w_hat_use4 = w_hat_c4;
    float4 r_unrot_use4 = r_unrot_c4;
    float herr_use = herr_c;

    if (accept) {
        uint32_t *wb_ptr = words_best + size_t(vec_idx) * size_t(rate_q4);
        if (lane < rate_q4) wb_ptr[lane] = wc_ptr[lane];
        if (lane == 0u) {
            seeds_best[vec_idx] = seed_c;
            loss_best[vec_idx]  = herr_c;
            hsig_herr_out[vec_idx] = make_float2(hsig_v, herr_c);
        }
    } else {
        const uint32_t *wb_ptr = words_best + size_t(vec_idx) * size_t(rate_q4);
        w_hat_use4 = sioq_decode_vec4_12b_cuda(wb_ptr, seeds_best[vec_idx], sc, rate_q4, open_chain, lane);
        const float4 d_use = make_float4(w_hat_use4.x - w_orig4.x, w_hat_use4.y - w_orig4.y,
                                         w_hat_use4.z - w_orig4.z, w_hat_use4.w - w_orig4.w);
        r_unrot_use4 = sioq_warp_fwht128(d_use, lane);
        herr_use = loss_best[vec_idx];
        if (lane == 0u) hsig_herr_out[vec_idx] = make_float2(hsig_v, herr_use);
    }

    const float h_mean = fmaxf(1e-20f, warp_sum(h4.x + h4.y + h4.z + h4.w) * (1.0f / 128.0f));
    const float inv_hm = 1.0f / h_mean;
    const float4 h_step = make_float4(
        fminf(4.0f, sqrtf(fmaxf(h4.x * inv_hm, 0.0f)) * 1.2f),
        fminf(4.0f, sqrtf(fmaxf(h4.y * inv_hm, 0.0f)) * 1.2f),
        fminf(4.0f, sqrtf(fmaxf(h4.z * inv_hm, 0.0f)) * 1.2f),
        fminf(4.0f, sqrtf(fmaxf(h4.w * inv_hm, 0.0f)) * 1.2f));
    const float4 scaled_r = make_float4(
        h_step.x * r_unrot_use4.x, h_step.y * r_unrot_use4.y,
        h_step.z * r_unrot_use4.z, h_step.w * r_unrot_use4.w);
    const float4 grad4 = sioq_warp_fwht128(scaled_r, lane);
    const float4 z4 = make_float4(
        w_hat_use4.x - grad4.x, w_hat_use4.y - grad4.y,
        w_hat_use4.z - grad4.z, w_hat_use4.w - grad4.w);
    reinterpret_cast<float4 *>(W_target_out + size_t(vec_idx) * 128u)[lane] = z4;
}

// ============================================================================
// Host Context & Public C ABI (`include/sioq_gpu_enc.h`)
// ============================================================================

struct SioqCudaEncCtx {
    cudaStream_t stream;
    uint32_t target_chunk_vecs;
    uint32_t cap_vecs;
    size_t   cap_bp_bytes;
    size_t   cap_cost16_bytes;
    size_t   cap_hdiag_bytes;

    float    *d_W_in;
    float    *d_W_rot;
    float    *d_W_target;
    uint16_t *d_tile_scales;
    float    *d_vec_scales;
    uint32_t *d_words_out;
    uint16_t *d_seeds_raw;
    uint32_t *d_words_best;
    uint16_t *d_seeds_best;
    float    *d_loss_best;
    uint32_t *d_striped;
    uint16_t *d_seeds_out;
    float2   *d_snr_out;
    float2   *d_hsnr_out;
    uint8_t  *d_bp_scratch;
    __half   *d_cost16_scratch;
    float    *d_hdiag;

    uint64_t cached_seed_l;
    uint32_t cached_len_l;
    float   *d_signs_l;

    uint64_t cached_seed_r;
    uint32_t cached_len_r;
    float   *d_signs_r;

    float cb_rms_pop25;
};

static bool valid_rate_q4(uint16_t r) {
    switch (r) {
        case 8u: case 9u: case 10u: case 11u:
        case 12u: case 13u: case 14u: case 16u:
            return true;
        default:
            return false;
    }
}

static float optimal_scale_mult_cuda(const SioqCudaEncCtx *c, uint16_t rate_q4, uint32_t state_bits) {
    const float cb_rms = (c->cb_rms_pop25 > 0.0f) ? c->cb_rms_pop25 : 2.44949f;
    float opt = 1.00f;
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

static void free_chunk_bufs(SioqCudaEncCtx *c) {
    cudaFree(c->d_W_in);        c->d_W_in = nullptr;
    cudaFree(c->d_W_rot);       c->d_W_rot = nullptr;
    cudaFree(c->d_W_target);    c->d_W_target = nullptr;
    cudaFree(c->d_tile_scales); c->d_tile_scales = nullptr;
    cudaFree(c->d_vec_scales);  c->d_vec_scales = nullptr;
    cudaFree(c->d_words_out);   c->d_words_out = nullptr;
    cudaFree(c->d_seeds_raw);   c->d_seeds_raw = nullptr;
    cudaFree(c->d_words_best);  c->d_words_best = nullptr;
    cudaFree(c->d_seeds_best);  c->d_seeds_best = nullptr;
    cudaFree(c->d_loss_best);   c->d_loss_best = nullptr;
    cudaFree(c->d_striped);     c->d_striped = nullptr;
    cudaFree(c->d_seeds_out);   c->d_seeds_out = nullptr;
    cudaFree(c->d_snr_out);     c->d_snr_out = nullptr;
    cudaFree(c->d_hsnr_out);    c->d_hsnr_out = nullptr;
    c->cap_vecs = 0u;
}

static bool ensure_cuda_buffers(SioqCudaEncCtx *c, uint32_t need_vecs, size_t need_bp, size_t need_cost16) {
    if (need_vecs > c->cap_vecs) {
        free_chunk_bufs(c);
        const uint32_t nv = (need_vecs < c->target_chunk_vecs) ? c->target_chunk_vecs : need_vecs;
        const uint32_t ng = (nv + 31u) / 32u;
        const uint32_t nt = (nv + 127u) / 128u;
        if (cudaMalloc(&c->d_W_in,        size_t(nv) * 128u * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&c->d_W_rot,       size_t(nv) * 128u * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&c->d_W_target,    size_t(nv) * 128u * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&c->d_tile_scales, size_t(nt) * sizeof(uint16_t)) != cudaSuccess ||
            cudaMalloc(&c->d_vec_scales,  size_t(nv) * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&c->d_words_out,   size_t(nv) * 16u * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&c->d_seeds_raw,   size_t(nv) * sizeof(uint16_t)) != cudaSuccess ||
            cudaMalloc(&c->d_words_best,  size_t(nv) * 16u * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&c->d_seeds_best,  size_t(nv) * sizeof(uint16_t)) != cudaSuccess ||
            cudaMalloc(&c->d_loss_best,   size_t(nv) * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&c->d_striped,     size_t(nv) * 16u * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&c->d_seeds_out,   size_t(nv) * sizeof(uint16_t)) != cudaSuccess ||
            cudaMalloc(&c->d_snr_out,     size_t(ng) * sizeof(float2)) != cudaSuccess ||
            cudaMalloc(&c->d_hsnr_out,    size_t(nv) * sizeof(float2)) != cudaSuccess) {
            free_chunk_bufs(c);
            return false;
        }
        c->cap_vecs = nv;
    }
    if (need_bp > c->cap_bp_bytes) {
        cudaFree(c->d_bp_scratch);
        c->d_bp_scratch = nullptr;
        c->cap_bp_bytes = 0u;
        if (cudaMalloc(&c->d_bp_scratch, need_bp) != cudaSuccess) return false;
        c->cap_bp_bytes = need_bp;
    }
    if (need_cost16 > c->cap_cost16_bytes) {
        cudaFree(c->d_cost16_scratch);
        c->d_cost16_scratch = nullptr;
        c->cap_cost16_bytes = 0u;
        if (cudaMalloc(&c->d_cost16_scratch, need_cost16) != cudaSuccess) return false;
        c->cap_cost16_bytes = need_cost16;
    }
    return true;
}

static bool ensure_cuda_signs(SioqCudaEncCtx *c, uint64_t seed_l, uint32_t len_l, uint64_t seed_r, uint32_t len_r) {
    if (!c->d_signs_l || c->cached_seed_l != seed_l || c->cached_len_l < len_l) {
        float *tmp = (float *)malloc(size_t(len_l) * sizeof(float));
        if (!tmp) return false;
        sioq_gen_signs(seed_l, len_l, tmp);
        if (c->cached_len_l < len_l || !c->d_signs_l) {
            cudaFree(c->d_signs_l);
            c->d_signs_l = nullptr;
            if (cudaMalloc(&c->d_signs_l, size_t(len_l) * sizeof(float)) != cudaSuccess) {
                free(tmp);
                return false;
            }
        }
        cudaError_t err = cudaMemcpyAsync(c->d_signs_l, tmp, size_t(len_l) * sizeof(float), cudaMemcpyHostToDevice, c->stream);
        cudaStreamSynchronize(c->stream);
        free(tmp);
        if (err != cudaSuccess) return false;
        c->cached_seed_l = seed_l;
        c->cached_len_l  = len_l;
    }
    if (!c->d_signs_r || c->cached_seed_r != seed_r || c->cached_len_r < len_r) {
        float *tmp = (float *)malloc(size_t(len_r) * sizeof(float));
        if (!tmp) return false;
        sioq_gen_signs(seed_r, len_r, tmp);
        if (c->cached_len_r < len_r || !c->d_signs_r) {
            cudaFree(c->d_signs_r);
            c->d_signs_r = nullptr;
            if (cudaMalloc(&c->d_signs_r, size_t(len_r) * sizeof(float)) != cudaSuccess) {
                free(tmp);
                return false;
            }
        }
        cudaError_t err = cudaMemcpyAsync(c->d_signs_r, tmp, size_t(len_r) * sizeof(float), cudaMemcpyHostToDevice, c->stream);
        cudaStreamSynchronize(c->stream);
        free(tmp);
        if (err != cudaSuccess) return false;
        c->cached_seed_r = seed_r;
        c->cached_len_r  = len_r;
    }
    return true;
}

extern "C" {

void *sioq_gpu_enc_create(const char *metal_dir) {
    (void)metal_dir;
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        return nullptr;
    }
    SioqCudaEncCtx *c = (SioqCudaEncCtx *)calloc(1u, sizeof(SioqCudaEncCtx));
    if (!c) return nullptr;
    if (cudaStreamCreate(&c->stream) != cudaSuccess) {
        free(c);
        return nullptr;
    }
    float lut[4096];
    sioq_codebook_fill_lut12(SIOQ_CB_POP25, lut);
    double ss = 0.0;
    for (int i = 0; i < 4096; ++i) ss += double(lut[i]) * double(lut[i]);
    c->cb_rms_pop25 = float(sqrt(ss / 4096.0));
    c->target_chunk_vecs = 8192u;
    return (void *)c;
}

void sioq_gpu_enc_destroy(void *ctx) {
    if (!ctx) return;
    SioqCudaEncCtx *c = (SioqCudaEncCtx *)ctx;
    free_chunk_bufs(c);
    cudaFree(c->d_bp_scratch);
    cudaFree(c->d_cost16_scratch);
    cudaFree(c->d_hdiag);
    cudaFree(c->d_signs_l);
    cudaFree(c->d_signs_r);
    if (c->stream) cudaStreamDestroy(c->stream);
    free(c);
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
    if (!ctx || !W_rowmajor || !out_packed_stripes || !out_tile_scales_fp16) return SIOQ_ERR_INVALID_ARG;
    if (rows == 0u || cols == 0u || (rows & 127u) != 0u || (cols & 127u) != 0u) return SIOQ_ERR_INVALID_ARG;
    if ((row_offset & 127u) != 0u || row_offset + rows > global_rows) return SIOQ_ERR_INVALID_ARG;
    if (state_bits != 12u && state_bits != 16u) return SIOQ_ERR_INVALID_ARG;
    if (!valid_rate_q4(rate_q4) || codebook != uint32_t(SIOQ_CB_POP25)) return SIOQ_ERR_INVALID_ARG;
    if (open_chain && !out_open_seeds) return SIOQ_ERR_INVALID_ARG;

    SioqCudaEncCtx *c = (SioqCudaEncCtx *)ctx;
    const uint32_t tc_count    = cols >> 7u;
    const size_t   group_bytes = size_t(rate_q4) * 128u;
    const uint32_t bp_stride   = (state_bits == 16u)
        ? ((rate_q4 == 16u) ? 2048u : ((rate_q4 >= 12u) ? 4096u : 8192u))
        : ((rate_q4 == 16u) ? 128u  : ((rate_q4 >= 12u) ? 256u  : 512u));

    const uint32_t chunk_vec_cap = (state_bits == 16u) ? 512u : c->target_chunk_vecs;
    uint32_t max_tr_chunk = chunk_vec_cap / cols;
    if (max_tr_chunk == 0u) max_tr_chunk = 1u;
    const uint32_t total_tr = rows >> 7u;
    if (max_tr_chunk > total_tr) max_tr_chunk = total_tr;

    const uint32_t max_chunk_vecs = max_tr_chunk * cols;
    const size_t   need_bp        = size_t(max_chunk_vecs) * 128u * size_t(bp_stride);
    const size_t   need_cost16    = (state_bits == 16u) ? (size_t(max_chunk_vecs) * 2u * 65536u * sizeof(__half)) : 0u;

    if (!ensure_cuda_buffers(c, max_chunk_vecs, need_bp, need_cost16)) return SIOQ_ERR_OOM;
    if (!ensure_cuda_signs(c, seed_left, global_rows, seed_right, cols)) return SIOQ_ERR_OOM;

    const bool  want_snr   = (out_snr_db != nullptr || out_sig_sum != nullptr || out_err_sum != nullptr);
    const float scale_mult = optimal_scale_mult_cuda(c, rate_q4, state_bits);
    float2 *h_snr = want_snr ? (float2 *)malloc(size_t((max_chunk_vecs + 31u) / 32u) * sizeof(float2)) : nullptr;
    if (want_snr && !h_snr) return SIOQ_ERR_OOM;

    double acc_sig = 0.0, acc_err = 0.0;

    for (uint32_t tr0 = 0u; tr0 < total_tr; tr0 += max_tr_chunk) {
        const uint32_t chunk_tr   = (total_tr - tr0 < max_tr_chunk) ? (total_tr - tr0) : max_tr_chunk;
        const uint32_t row0       = tr0 << 7u;
        const uint32_t chunk_rows = chunk_tr << 7u;
        const uint32_t chunk_vecs = chunk_tr * cols;
        const uint32_t num_tiles  = chunk_tr * tc_count;
        const uint32_t num_groups = (chunk_rows >> 5u) * tc_count;

        SIOQ_CUDA_CHECK(cudaMemcpyAsync(
            c->d_W_in, W_rowmajor + size_t(row0) * size_t(cols),
            size_t(chunk_rows) * size_t(cols) * sizeof(float),
            cudaMemcpyHostToDevice, c->stream));

        sioq_fwht128_2d_tile_cuda<<<dim3(tc_count, chunk_tr, 1u), 128u, 0u, c->stream>>>(
            c->d_W_in, c->d_signs_l, c->d_signs_r, c->d_W_rot, c->d_tile_scales, c->d_vec_scales,
            chunk_rows, cols, row_offset + row0, scale_mult);

        if (state_bits == 16u) {
            sioq_viterbi_encode_16b_cuda<<<chunk_vecs, 256u, 0u, c->stream>>>(
                c->d_W_rot, c->d_vec_scales, c->d_words_out, c->d_seeds_raw,
                c->d_bp_scratch, c->d_cost16_scratch, chunk_vecs, rate_q4, open_chain ? 1u : 0u);
        } else {
            sioq_viterbi_encode_12b_cuda<<<chunk_vecs, 128u, 0u, c->stream>>>(
                c->d_W_rot, c->d_vec_scales, c->d_words_out, c->d_seeds_raw,
                c->d_bp_scratch, chunk_vecs, rate_q4, open_chain ? 1u : 0u);
        }

        if (ls_refit != 0) {
            sioq_tile_ls_refit_cuda<<<dim3(tc_count, chunk_tr, 1u), 128u, 0u, c->stream>>>(
                c->d_W_rot, c->d_words_out, c->d_seeds_raw, c->d_tile_scales, c->d_vec_scales,
                chunk_tr, tc_count, rate_q4, open_chain ? 1u : 0u, state_bits);
        }

        sioq_pack_stripes_cuda<<<(num_groups + 3u) / 4u, 128u, 0u, c->stream>>>(
            c->d_words_out, c->d_seeds_raw, c->d_striped, c->d_seeds_out,
            c->d_W_rot, c->d_vec_scales, c->d_snr_out,
            num_groups, rate_q4, tc_count, open_chain ? 1u : 0u, want_snr ? 1u : 0u, state_bits);

        const size_t sg_off   = size_t(row0 >> 5u) * size_t(tc_count);
        const size_t tile_off = size_t(row0 >> 7u) * size_t(tc_count);
        SIOQ_CUDA_CHECK(cudaMemcpyAsync(
            out_packed_stripes + sg_off * group_bytes, c->d_striped,
            size_t(num_groups) * group_bytes, cudaMemcpyDeviceToHost, c->stream));
        SIOQ_CUDA_CHECK(cudaMemcpyAsync(
            out_tile_scales_fp16 + tile_off, c->d_tile_scales,
            size_t(num_tiles) * sizeof(uint16_t), cudaMemcpyDeviceToHost, c->stream));
        if (open_chain && out_open_seeds) {
            SIOQ_CUDA_CHECK(cudaMemcpyAsync(
                out_open_seeds + size_t(row0) * size_t(tc_count), c->d_seeds_out,
                size_t(chunk_rows) * size_t(tc_count) * sizeof(uint16_t),
                cudaMemcpyDeviceToHost, c->stream));
        }
        if (want_snr) {
            SIOQ_CUDA_CHECK(cudaMemcpyAsync(
                h_snr, c->d_snr_out, size_t(num_groups) * sizeof(float2),
                cudaMemcpyDeviceToHost, c->stream));
        }
        SIOQ_CUDA_CHECK(cudaStreamSynchronize(c->stream));
        if (want_snr) {
            for (uint32_t g = 0u; g < num_groups; ++g) {
                acc_sig += double(h_snr[g].x);
                acc_err += double(h_snr[g].y);
            }
        }
    }

    free(h_snr);
    if (out_sig_sum) *out_sig_sum = acc_sig;
    if (out_err_sum) *out_err_sum = acc_err;
    if (out_snr_db) {
        *out_snr_db = (acc_sig <= 0.0) ? 0.0f : ((acc_err <= 0.0) ? 100.0f : float(10.0 * log10(acc_sig / acc_err)));
    }
    return SIOQ_OK;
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
        nullptr, nullptr, out_snr_db);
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
    if (num_experts == 0u || out_dim == 0u || in_dim == 0u) return SIOQ_ERR_INVALID_ARG;
    const uint64_t total_rows = uint64_t(num_experts) * uint64_t(out_dim);
    if (total_rows > UINT32_MAX) return SIOQ_ERR_OVERFLOW;
    return sioq_gpu_encode_matrix_p1_slice(
        ctx, W_experts, uint32_t(total_rows), in_dim, uint32_t(total_rows), 0u,
        rate_q4, open_chain, codebook, seed_left, seed_right,
        out_packed_stripes, out_tile_scales_fp16, out_open_seeds,
        nullptr, nullptr, out_snr_db);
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
    if (!ctx || !W_rowmajor || !out_packed_stripes || !out_tile_scales_fp16) return SIOQ_ERR_INVALID_ARG;
    if (rows == 0u || cols == 0u || (rows & 127u) != 0u || (cols & 127u) != 0u) return SIOQ_ERR_INVALID_ARG;
    if (expert_out_dim == 0u || (expert_out_dim & 127u) != 0u || (rows % expert_out_dim) != 0u) return SIOQ_ERR_INVALID_ARG;
    if ((row_offset & 127u) != 0u || row_offset + rows > global_rows) return SIOQ_ERR_INVALID_ARG;
    if (!valid_rate_q4(rate_q4) || codebook != uint32_t(SIOQ_CB_POP25)) return SIOQ_ERR_INVALID_ARG;
    if (open_chain && !out_open_seeds) return SIOQ_ERR_INVALID_ARG;

    SioqCudaEncCtx *c = (SioqCudaEncCtx *)ctx;
    const uint32_t tc_count     = cols >> 7u;
    const size_t   group_bytes  = size_t(rate_q4) * 128u;
    const uint32_t bp_stride    = (rate_q4 == 16u) ? 128u : ((rate_q4 >= 12u) ? 256u : 512u);
    const uint32_t total_exps   = rows / expert_out_dim;
    const uint32_t vecs_per_exp = expert_out_dim * tc_count;
    uint32_t max_exp_chunk = c->target_chunk_vecs / vecs_per_exp;
    if (max_exp_chunk == 0u) max_exp_chunk = 1u;
    if (max_exp_chunk > total_exps) max_exp_chunk = total_exps;

    const uint32_t max_chunk_vecs = max_exp_chunk * vecs_per_exp;
    const size_t   need_bp        = size_t(max_chunk_vecs) * 128u * size_t(bp_stride);
    const size_t   need_hd        = size_t(max_exp_chunk) * size_t(cols) * sizeof(float);

    if (!ensure_cuda_buffers(c, max_chunk_vecs, need_bp, 0u)) return SIOQ_ERR_OOM;
    if (need_hd > c->cap_hdiag_bytes) {
        cudaFree(c->d_hdiag);
        c->d_hdiag = nullptr;
        c->cap_hdiag_bytes = 0u;
        if (cudaMalloc(&c->d_hdiag, need_hd) != cudaSuccess) return SIOQ_ERR_OOM;
        c->cap_hdiag_bytes = need_hd;
    }
    if (!ensure_cuda_signs(c, seed_left, global_rows, seed_right, cols)) return SIOQ_ERR_OOM;

    const bool  want_snr   = (out_snr_db != nullptr || out_sig_sum != nullptr || out_err_sum != nullptr);
    const bool  want_hsnr  = (out_snr_db != nullptr || out_hsig_sum != nullptr || out_herr_sum != nullptr);
    const float scale_mult = optimal_scale_mult_cuda(c, rate_q4, 12u);

    float2 *h_snr  = want_snr  ? (float2 *)malloc(size_t((max_chunk_vecs + 31u) / 32u) * sizeof(float2)) : nullptr;
    float2 *h_hsnr = want_hsnr ? (float2 *)malloc(size_t(max_chunk_vecs) * sizeof(float2)) : nullptr;
    if ((want_snr && !h_snr) || (want_hsnr && !h_hsnr)) {
        free(h_snr);
        free(h_hsnr);
        return SIOQ_ERR_OOM;
    }

    double acc_sig = 0.0, acc_err = 0.0, acc_hsig = 0.0, acc_herr = 0.0;

    for (uint32_t e0 = 0u; e0 < total_exps; e0 += max_exp_chunk) {
        const uint32_t chunk_exps = (total_exps - e0 < max_exp_chunk) ? (total_exps - e0) : max_exp_chunk;
        const uint32_t row0       = e0 * expert_out_dim;
        const uint32_t chunk_rows = chunk_exps * expert_out_dim;
        const uint32_t chunk_tr   = chunk_rows >> 7u;
        const uint32_t chunk_vecs = chunk_rows * tc_count;
        const uint32_t num_tiles  = chunk_tr * tc_count;
        const uint32_t num_groups = (chunk_rows >> 5u) * tc_count;

        SIOQ_CUDA_CHECK(cudaMemcpyAsync(
            c->d_W_in, W_rowmajor + size_t(row0) * size_t(cols),
            size_t(chunk_rows) * size_t(cols) * sizeof(float), cudaMemcpyHostToDevice, c->stream));
        SIOQ_CUDA_CHECK(cudaMemcpyAsync(
            c->d_hdiag, H_diag_per_expert + size_t(e0) * size_t(cols),
            size_t(chunk_exps) * size_t(cols) * sizeof(float), cudaMemcpyHostToDevice, c->stream));

        sioq_fwht128_2d_tile_cuda<<<dim3(tc_count, chunk_tr, 1u), 128u, 0u, c->stream>>>(
            c->d_W_in, c->d_signs_l, c->d_signs_r, c->d_W_rot, c->d_tile_scales, c->d_vec_scales,
            chunk_rows, cols, row_offset + row0, scale_mult);

        sioq_viterbi_encode_12b_cuda<<<chunk_vecs, 128u, 0u, c->stream>>>(
            c->d_W_rot, c->d_vec_scales, c->d_words_out, c->d_seeds_raw,
            c->d_bp_scratch, chunk_vecs, rate_q4, open_chain ? 1u : 0u);

        sioq_hessian_prox_step_cuda<<<(chunk_vecs + 3u) / 4u, 128u, 0u, c->stream>>>(
            c->d_W_rot, c->d_vec_scales, c->d_hdiag, c->d_words_out, c->d_seeds_raw,
            c->d_words_best, c->d_seeds_best, c->d_loss_best, c->d_W_target, c->d_hsnr_out,
            chunk_vecs, rate_q4, tc_count, cols, expert_out_dim, open_chain ? 1u : 0u, 1u);

        for (uint32_t it = 0u; it < prox_iters; ++it) {
            sioq_viterbi_encode_12b_cuda<<<chunk_vecs, 128u, 0u, c->stream>>>(
                c->d_W_target, c->d_vec_scales, c->d_words_out, c->d_seeds_raw,
                c->d_bp_scratch, chunk_vecs, rate_q4, open_chain ? 1u : 0u);
            sioq_hessian_prox_step_cuda<<<(chunk_vecs + 3u) / 4u, 128u, 0u, c->stream>>>(
                c->d_W_rot, c->d_vec_scales, c->d_hdiag, c->d_words_out, c->d_seeds_raw,
                c->d_words_best, c->d_seeds_best, c->d_loss_best, c->d_W_target, c->d_hsnr_out,
                chunk_vecs, rate_q4, tc_count, cols, expert_out_dim, open_chain ? 1u : 0u, 0u);
        }

        sioq_pack_stripes_cuda<<<(num_groups + 3u) / 4u, 128u, 0u, c->stream>>>(
            c->d_words_best, c->d_seeds_best, c->d_striped, c->d_seeds_out,
            c->d_W_rot, c->d_vec_scales, c->d_snr_out,
            num_groups, rate_q4, tc_count, open_chain ? 1u : 0u, want_snr ? 1u : 0u, 12u);

        const size_t sg_off   = size_t(row0 >> 5u) * size_t(tc_count);
        const size_t tile_off = size_t(row0 >> 7u) * size_t(tc_count);
        SIOQ_CUDA_CHECK(cudaMemcpyAsync(
            out_packed_stripes + sg_off * group_bytes, c->d_striped,
            size_t(num_groups) * group_bytes, cudaMemcpyDeviceToHost, c->stream));
        SIOQ_CUDA_CHECK(cudaMemcpyAsync(
            out_tile_scales_fp16 + tile_off, c->d_tile_scales,
            size_t(num_tiles) * sizeof(uint16_t), cudaMemcpyDeviceToHost, c->stream));
        if (open_chain && out_open_seeds) {
            SIOQ_CUDA_CHECK(cudaMemcpyAsync(
                out_open_seeds + size_t(row0) * size_t(tc_count), c->d_seeds_out,
                size_t(chunk_rows) * size_t(tc_count) * sizeof(uint16_t),
                cudaMemcpyDeviceToHost, c->stream));
        }
        if (want_snr) {
            SIOQ_CUDA_CHECK(cudaMemcpyAsync(
                h_snr, c->d_snr_out, size_t(num_groups) * sizeof(float2), cudaMemcpyDeviceToHost, c->stream));
        }
        if (want_hsnr) {
            SIOQ_CUDA_CHECK(cudaMemcpyAsync(
                h_hsnr, c->d_hsnr_out, size_t(chunk_vecs) * sizeof(float2), cudaMemcpyDeviceToHost, c->stream));
        }
        SIOQ_CUDA_CHECK(cudaStreamSynchronize(c->stream));
        if (want_snr) {
            for (uint32_t g = 0u; g < num_groups; ++g) {
                acc_sig += double(h_snr[g].x);
                acc_err += double(h_snr[g].y);
            }
        }
        if (want_hsnr) {
            for (uint32_t v = 0u; v < chunk_vecs; ++v) {
                acc_hsig += double(h_hsnr[v].x);
                acc_herr += double(h_hsnr[v].y);
            }
        }
    }

    free(h_snr);
    free(h_hsnr);
    if (out_sig_sum)  *out_sig_sum  = acc_sig;
    if (out_err_sum)  *out_err_sum  = acc_err;
    if (out_hsig_sum) *out_hsig_sum = acc_hsig;
    if (out_herr_sum) *out_herr_sum = acc_herr;
    if (out_snr_db) {
        if (acc_hsig > 0.0 && acc_herr > 0.0) {
            *out_snr_db = float(10.0 * log10(acc_hsig / acc_herr));
        } else if (acc_sig > 0.0 && acc_err > 0.0) {
            *out_snr_db = float(10.0 * log10(acc_sig / acc_err));
        } else {
            *out_snr_db = 0.0f;
        }
    }
    return SIOQ_OK;
}

/* v0.9.5: Direct-device 12-bit closed ring-128 Viterbi batch encoder for POP25 & CPT-I8
 * across all quarter-step rates rate_q4 in {8,9,10,11,12,13,14,16} (2.00..4.00 bpw).
 * Accepts CUDA device pointers directly from PyTorch / native callers; emits exact
 * ring-128 bit-packed words AND exact decoded INT8 weights (0-ULP identical to CPU). */
__global__ void sioq_viterbi_encode_12b_cb_cuda(
    const float *__restrict__ W_in,
    const float *__restrict__ scales,
    uint32_t    *__restrict__ words_out,
    int8_t      *__restrict__ deq_i8_out,
    uint8_t     *__restrict__ bp_scratch,
    uint32_t num_vecs,
    uint32_t rate_q4,
    uint32_t codebook)
{
    const uint32_t tgid = blockIdx.x;
    if (tgid >= num_vecs) return;

    const uint32_t tid  = threadIdx.x;
    const uint32_t sgi  = tid >> 5u;
    const uint32_t lane = tid & 31u;

    __shared__ __half   tg_lut[4096];
    __shared__ __half   tg_cost[2][4096];
    __shared__ float    tg_w[128];
    __shared__ float    tg_min_val[128];
    __shared__ uint32_t tg_min_idx[128];
    __shared__ float    tg_sg_min[2][4];
    __shared__ uint32_t tg_pinned_state;
    __shared__ uint32_t tg_words[16];

    for (uint32_t s = tid; s < 4096u; s += 128u) {
        tg_lut[s] = __float2half_rn(float(sioq_cb_eval_i8_dev(uint16_t(s << 4u), codebook)));
    }

    const float sc = scales[tgid];
    const float inv_sc = (sc > 1e-30f) ? (1.0f / sc) : 0.0f;
    tg_w[tid] = W_in[size_t(tgid) * 128u + size_t(tid)] * inv_sc;
    __syncthreads();

    uint32_t pat[4];
    sioq_rate_pat_dev(rate_q4, pat);
    const uint32_t nw = rate_q4;
    const uint32_t bp_stride = (nw == 16u) ? 128u : ((nw >= 12u) ? 256u : 512u);
    const size_t bp_vec_base = size_t(tgid) * (128u * size_t(bp_stride));

    uint32_t pinned_state = 0u;
    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        for (uint32_t s = tid; s < 4096u; s += 128u) {
            tg_cost[0][s] = (pass == 0u || s == pinned_state)
                ? __float2half_rn(0.0f) : __float2half_rn(60000.0f);
        }
        if (tid < 4u) {
            tg_sg_min[0][tid] = 0.0f;
            tg_sg_min[1][tid] = 0.0f;
        }
        __syncthreads();

        uint32_t cur = 0u;
        const bool ring_p0 = (pass == 0u);
        for (uint32_t step = 0u; step < 128u; ++step) {
            const uint32_t t_eff = ring_p0 ? ((step + 64u) & 127u) : step;
            const uint32_t k = pat[t_eff & 3u];
            const float wn = tg_w[t_eff];
            const uint32_t nxt = 1u - cur;
            const bool write_bp = (pass == 1u) || (ring_p0 && step >= 64u);
            const float step_shift = fminf(fminf(tg_sg_min[cur][0], tg_sg_min[cur][1]),
                                           fminf(tg_sg_min[cur][2], tg_sg_min[cur][3]));
            uint8_t *bp_row = bp_scratch + bp_vec_base + size_t(t_eff) * size_t(bp_stride);

            float my_min;
            if (k == 3u) {
                my_min = sioq_viterbi_step_12b_cuda<3u>(tg_cost[cur], tg_cost[nxt], tg_lut, bp_row, wn, step_shift, write_bp, tid);
            } else if (k == 4u) {
                my_min = sioq_viterbi_step_12b_cuda<4u>(tg_cost[cur], tg_cost[nxt], tg_lut, bp_row, wn, step_shift, write_bp, tid);
            } else {
                my_min = sioq_viterbi_step_12b_cuda<2u>(tg_cost[cur], tg_cost[nxt], tg_lut, bp_row, wn, step_shift, write_bp, tid);
            }
            const float sg_m = warp_min(my_min);
            if (lane == 0u) tg_sg_min[nxt][sgi] = sg_m;
            cur = nxt;
            __syncthreads();
        }

        if (pass == 0u) {
            float lmin = 1e30f;
            uint32_t lidx = 0u;
            for (uint32_t s = tid; s < 4096u; s += 128u) {
                const float v = __half2float(tg_cost[cur][s]);
                if (v < lmin) { lmin = v; lidx = s; }
            }
            tg_min_val[tid] = lmin;
            tg_min_idx[tid] = lidx;
            __syncthreads();
            for (uint32_t stride = 64u; stride > 0u; stride >>= 1u) {
                if (tid < stride && tg_min_val[tid + stride] < tg_min_val[tid]) {
                    tg_min_val[tid] = tg_min_val[tid + stride];
                    tg_min_idx[tid] = tg_min_idx[tid + stride];
                }
                __syncthreads();
            }
            if (tid == 0u) {
                uint32_t s = tg_min_idx[0];
                for (int t = 63; t >= 0; --t) {
                    const uint32_t k = pat[uint32_t(t) & 3u];
                    const uint32_t base = s >> k;
                    const uint8_t bpb = bp_scratch[bp_vec_base + size_t(t) * size_t(bp_stride) + size_t(base >> 1u)];
                    const uint32_t hi = ((base & 1u) != 0u) ? uint32_t(bpb >> 4u) : uint32_t(bpb & 0x0Fu);
                    s = base | (hi << (12u - k));
                }
                tg_pinned_state = s & 0x0FFFu;
            }
            __syncthreads();
            pinned_state = tg_pinned_state;
        }
    }

    if (tid == 0u) {
        uint8_t sym[128];
        uint32_t s = pinned_state;
        for (int t = 127; t >= 0; --t) {
            const uint32_t k = pat[uint32_t(t) & 3u];
            sym[t] = uint8_t(s & ((1u << k) - 1u));
            const uint32_t base = s >> k;
            const uint8_t bpb = bp_scratch[bp_vec_base + size_t(t) * size_t(bp_stride) + size_t(base >> 1u)];
            const uint32_t hi = ((base & 1u) != 0u) ? uint32_t(bpb >> 4u) : uint32_t(bpb & 0x0Fu);
            s = base | (hi << (12u - k));
        }
        uint32_t out_w[16] = {0};
        const uint32_t total_bits = nw * 32u;
        uint32_t end_bit = 0u;
        for (uint32_t t = 0u; t < 128u; ++t) {
            const uint32_t k = pat[t & 3u];
            const uint32_t u = uint32_t(sym[t]) & ((1u << k) - 1u);
            const uint32_t bit_pos = total_bits - (end_bit + k);
            const uint32_t widx = bit_pos >> 5u;
            const uint32_t boff = bit_pos & 31u;
            out_w[widx] |= (u << boff);
            if (boff + k > 32u) out_w[widx + 1u] |= (u >> (32u - boff));
            end_bit += k;
        }
        for (uint32_t w = 0u; w < nw; ++w) tg_words[w] = out_w[w];
        if (words_out) {
            uint32_t *dst = words_out + size_t(tgid) * size_t(nw);
            for (uint32_t w = 0u; w < nw; ++w) dst[w] = out_w[w];
        }
    }
    __syncthreads();

    if (deq_i8_out) {
        /* Exact ring-128 decode for element tid (0..127) matching CPU sioq_trellis_decode */
        const uint32_t total_bits = nw * 32u;
        uint32_t end_bit = (tid >> 2u) * rate_q4;
        for (uint32_t j = 0u; j <= (tid & 3u); ++j) end_bit += pat[j];
        const uint32_t bit_pos = total_bits - end_bit;
        const uint32_t st12 = sioq_read_window_ring_dev(tg_words, nw, bit_pos, 12u);
        deq_i8_out[size_t(tgid) * 128u + size_t(tid)] = sioq_cb_eval_i8_dev(uint16_t(st12 << 4u), codebook);
    }
}

int sioq_gpu_viterbi_12b_dev_batch(
    const float *d_W_vecs,
    const float *d_scales,
    uint32_t num_vecs,
    uint32_t rate_q4,
    uint32_t codebook,
    uint32_t *d_words_out,
    int8_t   *d_deq_i8_out)
{
    if (!d_W_vecs || !d_scales || num_vecs == 0u || !valid_rate_q4(rate_q4)) return SIOQ_ERR_INVALID_ARG;
    if (codebook != uint32_t(SIOQ_CB_POP25) && codebook != uint32_t(SIOQ_CB_CPT_I8)) return SIOQ_ERR_INVALID_ARG;

    const uint32_t bp_stride = (rate_q4 == 16u) ? 128u : ((rate_q4 >= 12u) ? 256u : 512u);
    const uint32_t chunk_cap = 16384u; /* <= 1 GiB scratch even at bp_stride=512 */
    const uint32_t alloc_vecs = (num_vecs < chunk_cap) ? num_vecs : chunk_cap;
    uint8_t *d_bp = nullptr;
    SIOQ_CUDA_CHECK(cudaMalloc(&d_bp, size_t(alloc_vecs) * 128u * size_t(bp_stride)));

    for (uint32_t off = 0u; off < num_vecs; off += alloc_vecs) {
        const uint32_t cur_n = (off + alloc_vecs <= num_vecs) ? alloc_vecs : (num_vecs - off);
        sioq_viterbi_encode_12b_cb_cuda<<<cur_n, 128u>>>(
            d_W_vecs + size_t(off) * 128u,
            d_scales + size_t(off),
            d_words_out ? (d_words_out + size_t(off) * size_t(rate_q4)) : nullptr,
            d_deq_i8_out ? (d_deq_i8_out + size_t(off) * 128u) : nullptr,
            d_bp, cur_n, rate_q4, codebook);
        SIOQ_CUDA_CHECK(cudaGetLastError());
    }
    SIOQ_CUDA_CHECK(cudaDeviceSynchronize());
    cudaFree(d_bp);
    return SIOQ_OK;
}

} // extern "C"
