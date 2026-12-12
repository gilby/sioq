// Ultra-fast GB10 CUDA quantizer for Qwen4-35B-A3B SiOQ v0.9 Spark packs:
//   1. FWHT-128 (exact match to flashnext_batch.cu:tf_sioq_fwht128_bf16) + per-block MSE-clipped NVFP4
//   2. OCP FP6 E2M3 (6.25 bpw, per-32 UE8M0 with 2-level MSE search, 3B/4-weights packed matching E2M3Experts.readCode6)
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>
#include <stdio.h>

namespace {

__device__ __forceinline__ float splitmix_sign(uint64_t seed, int k) {
  const uint64_t chunk = static_cast<uint64_t>(k >> 6);
  uint64_t z = seed + (chunk + 1ull) * 0x9E3779B97F4A7C15ull;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  const uint64_t bits = z ^ (z >> 31);
  return ((bits >> (k & 63)) & 1ull) ? 1.0f : -1.0f;
}

// In-place or out-of-place FWHT-128 on BF16 rows -> FP32 rows (matches tf_sioq_fwht128_bf16 signs & scaling bit-for-bit).
__global__ void k_bf16_to_f32_fwht128(
    const uint16_t* __restrict__ in_bf16,
    float* __restrict__ out_f32,
    int rows,
    int cols,
    uint64_t seed) {
  const int row = blockIdx.x;
  const int blk = blockIdx.y;
  if (row >= rows) return;
  const int lane = threadIdx.x & 31;
  const int k0 = blk * 128 + lane * 4;
  const size_t off = static_cast<size_t>(row) * cols + k0;

  auto b2f = [](uint16_t h) -> float {
    uint32_t u = static_cast<uint32_t>(h) << 16;
    return __uint_as_float(u);
  };

  float v0 = b2f(in_bf16[off + 0]);
  float v1 = b2f(in_bf16[off + 1]);
  float v2 = b2f(in_bf16[off + 2]);
  float v3 = b2f(in_bf16[off + 3]);

  if (seed != 0ull) {
    v0 *= splitmix_sign(seed, k0 + 0);
    v1 *= splitmix_sign(seed, k0 + 1);
    v2 *= splitmix_sign(seed, k0 + 2);
    v3 *= splitmix_sign(seed, k0 + 3);
    // Stage 1 & 2 in registers
    const float a0 = v0 + v1, b0 = v0 - v1;
    const float a1 = v2 + v3, b1 = v2 - v3;
    v0 = a0 + a1; v1 = b0 + b1; v2 = a0 - a1; v3 = b0 - b1;
    // Stages 3..7 across 32 warp lanes
#pragma unroll
    for (int d = 1; d <= 16; d <<= 1) {
      const float o0 = __shfl_xor_sync(0xffffffffu, v0, d);
      const float o1 = __shfl_xor_sync(0xffffffffu, v1, d);
      const float o2 = __shfl_xor_sync(0xffffffffu, v2, d);
      const float o3 = __shfl_xor_sync(0xffffffffu, v3, d);
      if ((lane & d) == 0) {
        v0 += o0; v1 += o1; v2 += o2; v3 += o3;
      } else {
        v0 = o0 - v0; v1 = o1 - v1; v2 = o2 - v2; v3 = o3 - v3;
      }
    }
    constexpr float inv_sqrt128 = 0.08838834764831845f;
    v0 *= inv_sqrt128; v1 *= inv_sqrt128; v2 *= inv_sqrt128; v3 *= inv_sqrt128;
  }

  out_f32[off + 0] = v0;
  out_f32[off + 1] = v1;
  out_f32[off + 2] = v2;
  out_f32[off + 3] = v3;
}

// Compute per-expert global amax for E experts of (rows_per_exp * cols) floats.
__global__ void k_expert_amax(
    const float* __restrict__ w,
    float* __restrict__ out_amax,
    int n_experts,
    int elems_per_exp) {
  const int e = blockIdx.x;
  if (e >= n_experts) return;
  const float* base = w + static_cast<size_t>(e) * elems_per_exp;
  float mx = 0.0f;
  for (int i = threadIdx.x; i < elems_per_exp; i += blockDim.x) {
    float a = fabsf(base[i]);
    if (a > mx) mx = a;
  }
  __shared__ float sm[256];
  sm[threadIdx.x] = mx;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (threadIdx.x < s && sm[threadIdx.x + s] > sm[threadIdx.x]) sm[threadIdx.x] = sm[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) out_amax[e] = sm[0];
}

// Exact positive E4M3FN encoding (0..126 -> finite non-negative E4M3FN).
__device__ __forceinline__ float e4m3_val(uint8_t c) {
  const int e = (c >> 3) & 0xF;
  const int m = c & 7;
  if (e == 0) return ldexpf(static_cast<float>(m), -9);
  if (e == 15 && m == 7) return 448.0f;
  return ldexpf(static_cast<float>(8 + m), e - 10);
}

__device__ __forceinline__ uint8_t f32_to_e4m3_pos(float x) {
  if (!(x > 0.0f)) return 0;
  if (x >= 448.0f) return 0x7E;
  // Binary search in 0..126 (monotonic!)
  int lo = 0, hi = 126;
  while (lo < hi) {
    int mid = (lo + hi) >> 1;
    if (e4m3_val(static_cast<uint8_t>(mid)) < x) lo = mid + 1;
    else hi = mid;
  }
  if (lo > 0) {
    float v0 = e4m3_val(static_cast<uint8_t>(lo - 1));
    float v1 = e4m3_val(static_cast<uint8_t>(lo));
    if (fabsf(x - v0) <= fabsf(v1 - x)) return static_cast<uint8_t>(lo - 1);
  }
  return static_cast<uint8_t>(lo);
}

__device__ __forceinline__ uint8_t quant_fp4_code(float u, float& qval) {
  const uint8_t sign = (u < 0.0f) ? 8u : 0u;
  const float a = fabsf(u);
  uint8_t idx;
  float mag;
  if (a < 0.25f)      { idx = 0; mag = 0.0f; }
  else if (a < 0.75f) { idx = 1; mag = 0.5f; }
  else if (a < 1.25f) { idx = 2; mag = 1.0f; }
  else if (a < 1.75f) { idx = 3; mag = 1.5f; }
  else if (a < 2.5f)  { idx = 4; mag = 2.0f; }
  else if (a < 3.5f)  { idx = 5; mag = 3.0f; }
  else if (a < 5.0f)  { idx = 6; mag = 4.0f; }
  else                { idx = 7; mag = 6.0f; }
  qval = (sign ? -mag : mag);
  return sign | idx;
}

// Quantize E * rows_per_exp rows of width K into NVFP4 codes [E, R, K/2] U8 and scales [E, R, K/16] U8 (E4M3FN)
// with per-16-element block MSE scale clipping. 1 thread = 1 block of 16 elements!
__global__ void k_quant_nvfp4_mse(
    const float* __restrict__ w,
    const float* __restrict__ exp_global,
    uint8_t* __restrict__ out_codes,
    uint8_t* __restrict__ out_scales,
    int n_experts,
    int rows_per_exp,
    int K) {
  const int blk_per_row = K >> 4;
  const size_t total_blks = static_cast<size_t>(n_experts) * rows_per_exp * blk_per_row;
  const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (gid >= total_blks) return;

  const int e = static_cast<int>(gid / (static_cast<size_t>(rows_per_exp) * blk_per_row));
  const float glob = exp_global[e];
  const float* x = w + gid * 16;

  float v[16];
  float bmax = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    v[i] = x[i];
    float a = fabsf(v[i]);
    if (a > bmax) bmax = a;
  }

  uint8_t best_sc = 0;
  if (bmax > 0.0f && glob > 0.0f) {
    const float s_raw = bmax / (6.0f * glob);
    const uint8_t c_top = f32_to_e4m3_pos(s_raw);
    // Evaluate exact E4M3FN candidates from c_top down to max(1, c_top - 6) for optimal per-block MSE!
    float best_err = 1e38f;
    const int lo_c = (static_cast<int>(c_top) > 6) ? (static_cast<int>(c_top) - 6) : 1;
    const int hi_c = (static_cast<int>(c_top) < 126) ? (static_cast<int>(c_top) + 1) : 126;
    for (int c = lo_c; c <= hi_c; ++c) {
      const float sc = e4m3_val(static_cast<uint8_t>(c)) * glob;
      const float inv_sc = 1.0f / sc;
      float err = 0.0f;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        float qv;
        quant_fp4_code(v[i] * inv_sc, qv);
        float d = v[i] - qv * sc;
        err += d * d;
      }
      if (err < best_err) {
        best_err = err;
        best_sc = static_cast<uint8_t>(c);
      }
    }
  }

  out_scales[gid] = best_sc;
  const float sc = e4m3_val(best_sc) * glob;
  const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  uint8_t* dst = out_codes + gid * 8;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float q0, q1;
    uint8_t c0 = quant_fp4_code(v[2 * i + 0] * inv_sc, q0);
    uint8_t c1 = quant_fp4_code(v[2 * i + 1] * inv_sc, q1);
    dst[i] = static_cast<uint8_t>(c0 | (c1 << 4));
  }
}

// OCP FP6 E2M3 exact nearest encoder (matches experts_e2m3.cu::e2m3_to_f32 bit-for-bit).
__device__ __forceinline__ float e2m3_mag(int idx) {
  const int e = (idx >> 3) & 3;
  const int m = idx & 7;
  if (e == 0) return static_cast<float>(m) * 0.125f;
  return ldexpf(static_cast<float>(8 + m), e - 4);
}

__device__ __forceinline__ uint8_t quant_e2m3_code(float u, float& qval) {
  const uint8_t sign = (u < 0.0f) ? 32u : 0u;
  const float a = fabsf(u);
  int idx;
  if (a <= 1.0f) {
    idx = static_cast<int>(rintf(a * 8.0f)); // 0..8, step 0.125
  } else if (a <= 2.0f) {
    idx = 8 + static_cast<int>(rintf((a - 1.0f) * 8.0f)); // 8..16, step 0.125
  } else if (a <= 4.0f) {
    idx = 16 + static_cast<int>(rintf((a - 2.0f) * 4.0f)); // 16..24, step 0.25
  } else if (a < 7.5f) {
    idx = 24 + static_cast<int>(rintf((a - 4.0f) * 2.0f)); // 24..31, step 0.5
  } else {
    idx = 31;
  }
  if (idx < 0) idx = 0;
  if (idx > 31) idx = 31;
  const float mag = e2m3_mag(idx);
  qval = sign ? -mag : mag;
  return static_cast<uint8_t>(sign | idx);
}

// Quantize rows of width K into SiOQ row-major OCP FP6 E2M3 ([total_rows, K*3/4] U8, 3B/4-weights)
// and UE8M0 scales ([total_rows, K/32] U8) with 2-level UE8M0 MSE search. 1 thread = 1 group of 32 weights!
__global__ void k_quant_e2m3_mse(
    const float* __restrict__ w,
    uint8_t* __restrict__ out_codes,
    uint8_t* __restrict__ out_scales,
    int total_rows,
    int K) {
  const int g_per_row = K >> 5;
  const size_t total_g = static_cast<size_t>(total_rows) * g_per_row;
  const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (gid >= total_g) return;

  const float* x = w + gid * 32;
  float v[32];
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    v[i] = x[i];
    float a = fabsf(v[i]);
    if (a > amax) amax = a;
  }

  uint8_t best_ue = 0;
  if (amax > 0.0f) {
    // Smallest power-of-2 scale s = 2^(e-127) with 7.5 * s >= amax
    int exp_unbiased = static_cast<int>(ceilf(log2f(amax / 7.5f)));
    int e_hi = exp_unbiased + 127;
    if (e_hi < 1) e_hi = 1;
    if (e_hi > 254) e_hi = 254;
    int e_lo = (e_hi > 1) ? (e_hi - 1) : 1;

    float best_err = 1e38f;
    for (int e = e_lo; e <= e_hi; ++e) {
      const float sc = ldexpf(1.0f, e - 127);
      const float inv_sc = ldexpf(1.0f, 127 - e);
      float err = 0.0f;
#pragma unroll
      for (int i = 0; i < 32; ++i) {
        float qv;
        quant_e2m3_code(v[i] * inv_sc, qv);
        float d = v[i] - qv * sc;
        err += d * d;
      }
      if (err < best_err) {
        best_err = err;
        best_ue = static_cast<uint8_t>(e);
      }
    }
  }

  out_scales[gid] = best_ue;
  const float inv_sc = (best_ue > 0) ? ldexpf(1.0f, 127 - static_cast<int>(best_ue)) : 0.0f;
  uint8_t* dst = out_codes + gid * 24; // 32 weights * 6 bits = 24 bytes
#pragma unroll
  for (int g4 = 0; g4 < 8; ++g4) {
    float dummy;
    uint32_t c0 = quant_e2m3_code(v[4 * g4 + 0] * inv_sc, dummy);
    uint32_t c1 = quant_e2m3_code(v[4 * g4 + 1] * inv_sc, dummy);
    uint32_t c2 = quant_e2m3_code(v[4 * g4 + 2] * inv_sc, dummy);
    uint32_t c3 = quant_e2m3_code(v[4 * g4 + 3] * inv_sc, dummy);
    uint32_t bits24 = c0 | (c1 << 6) | (c2 << 12) | (c3 << 18);
    dst[3 * g4 + 0] = static_cast<uint8_t>(bits24 & 0xFFu);
    dst[3 * g4 + 1] = static_cast<uint8_t>((bits24 >> 8) & 0xFFu);
    dst[3 * g4 + 2] = static_cast<uint8_t>((bits24 >> 16) & 0xFFu);
  }
}

} // namespace

extern "C" {

// Quantize [E, R, K] BF16 -> NVFP4 codes [E, R, K/2] U8, scales [E, R, K/16] U8, globals [E] F32.
// If seed != 0, applies exact FWHT-128 matching tf_sioq_fwht128_bf16 first.
int qwen4_quant_nvfp4(
    const uint16_t* h_bf16,
    int E, int R, int K,
    uint64_t seed,
    uint8_t* h_codes,
    uint8_t* h_scales,
    float* h_globals) {
  const size_t total_elems = static_cast<size_t>(E) * R * K;
  uint16_t* d_bf16 = nullptr;
  float* d_f32 = nullptr;
  float* d_glob = nullptr;
  uint8_t* d_codes = nullptr;
  uint8_t* d_scales = nullptr;

  if (cudaMalloc(&d_bf16, total_elems * 2) != cudaSuccess) return 1;
  if (cudaMalloc(&d_f32, total_elems * 4) != cudaSuccess) { cudaFree(d_bf16); return 2; }
  if (cudaMalloc(&d_glob, E * 4) != cudaSuccess) { cudaFree(d_bf16); cudaFree(d_f32); return 3; }
  if (cudaMalloc(&d_codes, total_elems / 2) != cudaSuccess) { cudaFree(d_bf16); cudaFree(d_f32); cudaFree(d_glob); return 4; }
  if (cudaMalloc(&d_scales, total_elems / 16) != cudaSuccess) { cudaFree(d_bf16); cudaFree(d_f32); cudaFree(d_glob); cudaFree(d_codes); return 5; }

  cudaMemcpy(d_bf16, h_bf16, total_elems * 2, cudaMemcpyHostToDevice);
  dim3 g_rot(E * R, K / 128, 1);
  k_bf16_to_f32_fwht128<<<g_rot, 32>>>(d_bf16, d_f32, E * R, K, seed);
  if (cudaGetLastError() != cudaSuccess) { cudaFree(d_scales); cudaFree(d_codes); cudaFree(d_glob); cudaFree(d_f32); cudaFree(d_bf16); return 6; }
  k_expert_amax<<<E, 256>>>(d_f32, d_glob, E, R * K);
  if (cudaGetLastError() != cudaSuccess) { cudaFree(d_scales); cudaFree(d_codes); cudaFree(d_glob); cudaFree(d_f32); cudaFree(d_bf16); return 7; }
  cudaMemcpy(h_globals, d_glob, E * 4, cudaMemcpyDeviceToHost);
  for (int e = 0; e < E; ++e) {
    float am = h_globals[e];
    h_globals[e] = (am > 0.0f) ? (am / (6.0f * 448.0f)) : 1.0f;
  }
  cudaMemcpy(d_glob, h_globals, E * 4, cudaMemcpyHostToDevice);

  const size_t total_blks = total_elems / 16;
  const int tpb = 256;
  const int nblk = static_cast<int>((total_blks + tpb - 1) / tpb);
  k_quant_nvfp4_mse<<<nblk, tpb>>>(d_f32, d_glob, d_codes, d_scales, E, R, K);

  cudaMemcpy(h_codes, d_codes, total_elems / 2, cudaMemcpyDeviceToHost);
  cudaMemcpy(h_scales, d_scales, total_elems / 16, cudaMemcpyDeviceToHost);
  cudaError_t err = cudaDeviceSynchronize();

  cudaFree(d_scales); cudaFree(d_codes); cudaFree(d_glob); cudaFree(d_f32); cudaFree(d_bf16);
  return (err == cudaSuccess) ? 0 : 10;
}

// Quantize [E, R, K] BF16 -> OCP FP6 E2M3 codes [E, R, K*3/4] U8, UE8M0 scales [E, R, K/32] U8.
int qwen4_quant_e2m3(
    const uint16_t* h_bf16,
    int E, int R, int K,
    uint64_t seed,
    uint8_t* h_codes,
    uint8_t* h_scales) {
  const size_t total_elems = static_cast<size_t>(E) * R * K;
  const size_t code_bytes = (total_elems / 4) * 3;
  const size_t scale_bytes = total_elems / 32;
  uint16_t* d_bf16 = nullptr;
  float* d_f32 = nullptr;
  uint8_t* d_codes = nullptr;
  uint8_t* d_scales = nullptr;

  if (cudaMalloc(&d_bf16, total_elems * 2) != cudaSuccess) return 1;
  if (cudaMalloc(&d_f32, total_elems * 4) != cudaSuccess) { cudaFree(d_bf16); return 2; }
  if (cudaMalloc(&d_codes, code_bytes) != cudaSuccess) { cudaFree(d_bf16); cudaFree(d_f32); return 3; }
  if (cudaMalloc(&d_scales, scale_bytes) != cudaSuccess) { cudaFree(d_bf16); cudaFree(d_f32); cudaFree(d_codes); return 4; }

  cudaMemcpy(d_bf16, h_bf16, total_elems * 2, cudaMemcpyHostToDevice);
  dim3 g_rot(E * R, K / 128, 1);
  k_bf16_to_f32_fwht128<<<g_rot, 32>>>(d_bf16, d_f32, E * R, K, seed);
  if (cudaGetLastError() != cudaSuccess) { cudaFree(d_scales); cudaFree(d_codes); cudaFree(d_f32); cudaFree(d_bf16); return 6; }

  const size_t total_g = total_elems / 32;
  const int tpb = 256;
  const int nblk = static_cast<int>((total_g + tpb - 1) / tpb);
  k_quant_e2m3_mse<<<nblk, tpb>>>(d_f32, d_codes, d_scales, E * R, K);

  cudaMemcpy(h_codes, d_codes, code_bytes, cudaMemcpyDeviceToHost);
  cudaMemcpy(h_scales, d_scales, scale_bytes, cudaMemcpyDeviceToHost);
  cudaError_t err = cudaDeviceSynchronize();

  cudaFree(d_scales); cudaFree(d_codes); cudaFree(d_f32); cudaFree(d_bf16);
  return (err == cudaSuccess) ? 0 : 10;
}

} // extern "C"
