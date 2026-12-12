#include "sioq_sm12x.h"
#include "sioq_math.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

#define CUDA_OK(call) do { cudaError_t _e = (call); if (_e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %d\n", cudaGetErrorString(_e), __LINE__); return 1; } } while (0)

int main(void) {
    cudaDeviceProp prop;
    CUDA_OK(cudaGetDeviceProperties(&prop, 0));
    printf("=== SiOQ v0.9.0 CUDA Tensor Core Verification & Benchmark ===\n");
    printf("Device: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);

    const uint32_t pM = 64u, pN = 128u, pK = 512u;
    float *hX = (float *)malloc((size_t)pM * pK * sizeof(float));
    float *hS = (float *)malloc((size_t)pK * sizeof(float));
    float *hW = (float *)malloc((size_t)pN * pK * sizeof(float));
    for (size_t i = 0; i < (size_t)pM * pK; ++i) hX[i] = next_gauss() * 0.25f;
    for (size_t i = 0; i < (size_t)pN * pK; ++i) hW[i] = next_gauss() * 0.05f;
    sioq_gen_signs(0x51090009ULL, pK, hS);

    float *dX, *dS, *dAS, *dC, *dY1;
    int8_t *dA;
    CUDA_OK(cudaMalloc(&dX, (size_t)pM * pK * sizeof(float)));
    CUDA_OK(cudaMalloc(&dS, (size_t)pK * sizeof(float)));
    CUDA_OK(cudaMalloc(&dA, (size_t)pM * pK));
    CUDA_OK(cudaMalloc(&dAS, (size_t)pM * sizeof(float)));
    CUDA_OK(cudaMalloc(&dC, (size_t)pM * pN * sizeof(float)));
    CUDA_OK(cudaMalloc(&dY1, (size_t)pN * sizeof(float)));
    CUDA_OK(cudaMemcpy(dX, hX, (size_t)pM * pK * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(dS, hS, (size_t)pK * sizeof(float), cudaMemcpyHostToDevice));

    CUDA_OK(sioq_sm12x_act_rot_hwide_i8_tok(dX, dS, dA, dAS, pM, pK, sioq_rot_wide_width(pK), 0));
    CUDA_OK(cudaDeviceSynchronize());

    int8_t *hA = (int8_t *)malloc((size_t)pM * pK);
    float *hAS = (float *)malloc((size_t)pM * sizeof(float));
    CUDA_OK(cudaMemcpy(hA, dA, (size_t)pM * pK, cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(hAS, dAS, (size_t)pM * sizeof(float), cudaMemcpyDeviceToHost));

    int rot_max_diff = 0;
    for (uint32_t m = 0u; m < pM; ++m) {
        float row[512];
        for (uint32_t k = 0u; k < pK; ++k) row[k] = hX[(size_t)m * pK + k] * hS[k];
        sioq_rot_hwide_1d(row, pK);
        float amax = 0.0f;
        for (uint32_t k = 0u; k < pK; ++k) amax = fmaxf(amax, fabsf(row[k]));
        float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
        for (uint32_t k = 0u; k < pK; ++k) {
            int q_cpu = (int)lrintf(fmaxf(-127.0f, fminf(127.0f, row[k] * inv)));
            int d = abs(q_cpu - (int)hA[(size_t)m * pK + k]);
            if (d > rot_max_diff) rot_max_diff = d;
        }
    }
    printf("[PARITY] k_sioq_act_rot_hwide_i8_tok (K=%u): max_i8_diff=%d\n", pK, rot_max_diff);
    if (rot_max_diff > 1) return 2;

    float *hC_gpu = (float *)malloc((size_t)pM * pN * sizeof(float));
    float *hC_ref = (float *)malloc((size_t)pM * pN * sizeof(float));

    // HI8_ROW
    int8_t *hi8_c = (int8_t *)malloc((size_t)pN * pK);
    uint16_t *hi8_s = (uint16_t *)malloc((size_t)pN * sizeof(uint16_t));
    sioq_hi8_encode(hW, pN, pK, SIOQ_SCALE_HI_ROW_F16, SIOQ_ROT_HWIDE, 0x51090009ULL, hi8_c, hi8_s);
    sioq_hi8_gemm_i8_ref(hA, hAS, hi8_c, hi8_s, SIOQ_SCALE_HI_ROW_F16, pM, pN, pK, hC_ref);
    int8_t *dW8; uint16_t *dS8;
    CUDA_OK(cudaMalloc(&dW8, (size_t)pN * pK));
    CUDA_OK(cudaMalloc(&dS8, (size_t)pN * sizeof(uint16_t)));
    CUDA_OK(cudaMemcpy(dW8, hi8_c, (size_t)pN * pK, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(dS8, hi8_s, (size_t)pN * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_OK(sioq_sm12x_hi8_prefill_row(dA, dAS, dW8, dS8, dC, pM, pN, pK, 0));
    CUDA_OK(cudaMemcpy(hC_gpu, dC, (size_t)pM * pN * sizeof(float), cudaMemcpyDeviceToHost));
    int mism = 0;
    for (size_t i = 0; i < (size_t)pM * pN; ++i) if (memcmp(&hC_gpu[i], &hC_ref[i], 4) != 0) mism++;
    printf("[PARITY] k_sioq_hi8_prefill_row: %d/%u bit mismatches (0-ULP=%s)\n", mism, pM * pN, mism == 0 ? "PASS" : "FAIL");
    if (mism != 0) return 3;

    // HI4_ROW_U4
    uint8_t *hi4_c = (uint8_t *)malloc((size_t)pN * (pK >> 1u));
    size_t hi4_sb = sioq_hi4_scales_bytes(pN, pK, SIOQ_SCALE_HI4_ROW_U4);
    uint8_t *hi4_s = (uint8_t *)malloc(hi4_sb);
    sioq_hi4_encode_packed(hW, pN, pK, SIOQ_SCALE_HI4_ROW_U4, SIOQ_ROT_HWIDE, 0x51090009ULL, true, hi4_c, hi4_s);
    sioq_hi4_gemm_i8_ref_packed(hA, hAS, hi4_c, hi4_s, SIOQ_SCALE_HI4_ROW_U4, pM, pN, pK, hC_ref);
    uint8_t *dW4, *dS4;
    CUDA_OK(cudaMalloc(&dW4, (size_t)pN * (pK >> 1u)));
    CUDA_OK(cudaMalloc(&dS4, hi4_sb));
    CUDA_OK(cudaMemcpy(dW4, hi4_c, (size_t)pN * (pK >> 1u), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(dS4, hi4_s, hi4_sb, cudaMemcpyHostToDevice));
    CUDA_OK(sioq_sm12x_hi4_prefill_row(dA, dAS, dW4, dS4, dC, pM, pN, pK, 0));
    CUDA_OK(cudaMemcpy(hC_gpu, dC, (size_t)pM * pN * sizeof(float), cudaMemcpyDeviceToHost));
    mism = 0;
    for (size_t i = 0; i < (size_t)pM * pN; ++i) if (memcmp(&hC_gpu[i], &hC_ref[i], 4) != 0) mism++;
    printf("[PARITY] k_sioq_hi4_prefill_row (zero-drain): %d/%u bit mismatches (0-ULP=%s)\n", mism, pM * pN, mism == 0 ? "PASS" : "FAIL");
    if (mism != 0) return 4;

    // POP25 prefill + decode
    const uint32_t nb = pK >> 7u;
    uint32_t *pop_w = (uint32_t *)malloc((size_t)pN * nb * 8u * sizeof(uint32_t));
    uint16_t *pop_s = (uint16_t *)malloc((size_t)pN * sizeof(uint16_t));
    for (size_t i = 0; i < (size_t)pN * nb * 8u; ++i) pop_w[i] = (uint32_t)next_u64();
    for (uint32_t n = 0u; n < pN; ++n) pop_s[n] = sioq_f32_to_f16(0.02f + 0.001f * (float)(n & 15u));
    int8_t *pop_i8 = (int8_t *)malloc((size_t)pN * pK);
    for (uint32_t n = 0u; n < pN; ++n) {
        for (uint32_t b = 0u; b < nb; ++b) {
            const uint32_t *wd = pop_w + ((size_t)n * nb + b) * 8u;
            for (uint32_t ts = 0u; ts < 128u; ++ts) {
                uint32_t bp = 256u - ((ts + 1u) * 2u);
                uint32_t wi = bp >> 5u, bo = bp & 31u;
                uint32_t val = wd[wi] >> bo;
                if (bo + 16u > 32u) val |= wd[(wi + 1u) & 7u] << (32u - bo);
                pop_i8[(size_t)n * pK + (b << 7u) + ts] = sioq_pop25_eval_i8((uint16_t)(val & 0xFFFFu));
            }
        }
    }
    sioq_hi8_gemm_i8_ref(hA, hAS, pop_i8, pop_s, SIOQ_SCALE_HI_ROW_F16, pM, pN, pK, hC_ref);
    uint32_t *dPW; uint16_t *dPS;
    CUDA_OK(cudaMalloc(&dPW, (size_t)pN * nb * 8u * sizeof(uint32_t)));
    CUDA_OK(cudaMalloc(&dPS, (size_t)pN * sizeof(uint16_t)));
    CUDA_OK(cudaMemcpy(dPW, pop_w, (size_t)pN * nb * 8u * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(dPS, pop_s, (size_t)pN * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_OK(sioq_sm12x_pop25_prefill(dA, dAS, dPW, dPS, dC, pM, pN, pK, 0));
    CUDA_OK(cudaMemcpy(hC_gpu, dC, (size_t)pM * pN * sizeof(float), cudaMemcpyDeviceToHost));
    int pm = 0, dm = 0;
    for (size_t i = 0; i < (size_t)pM * pN; ++i) if (memcmp(&hC_gpu[i], &hC_ref[i], 4) != 0) pm++;
    CUDA_OK(sioq_sm12x_pop25_decode(dA, dAS, dPW, dPS, dY1, pN, pK, 0));
    float *hY1 = (float *)malloc((size_t)pN * sizeof(float));
    CUDA_OK(cudaMemcpy(hY1, dY1, (size_t)pN * sizeof(float), cudaMemcpyDeviceToHost));
    for (uint32_t n = 0u; n < pN; ++n) if (memcmp(&hY1[n], &hC_ref[n], 4) != 0) dm++;
    printf("[PARITY] k_sioq_pop25_prefill: %d/%u, k_sioq_pop25_decode: %d/%u (0-ULP=%s)\n",
           pm, pM * pN, dm, pN, (pm == 0 && dm == 0) ? "PASS" : "FAIL");
    if (pm != 0 || dm != 0) return 5;

    // Benchmark M=512, 4096x4096
    const uint32_t bM = 512u, bN = 4096u, bK = 4096u;
    const double ops = 2.0 * (double)bM * (double)bN * (double)bK;
    int8_t *bA, *bW8; float *bAS, *bC; uint16_t *bS8; uint8_t *bW4, *bS4; uint32_t *bPW;
    CUDA_OK(cudaMalloc(&bA, (size_t)bM * bK));
    CUDA_OK(cudaMalloc(&bAS, (size_t)bM * sizeof(float)));
    CUDA_OK(cudaMalloc(&bW8, (size_t)bN * bK));
    CUDA_OK(cudaMalloc(&bS8, (size_t)bN * sizeof(uint16_t)));
    CUDA_OK(cudaMalloc(&bW4, (size_t)bN * (bK >> 1u)));
    CUDA_OK(cudaMalloc(&bS4, sioq_hi4_scales_bytes(bN, bK, SIOQ_SCALE_HI4_ROW_U4)));
    CUDA_OK(cudaMalloc(&bPW, (size_t)bN * (bK >> 7u) * 8u * sizeof(uint32_t)));
    CUDA_OK(cudaMalloc(&bC, (size_t)bM * bN * sizeof(float)));

    cudaEvent_t ev0, ev1;
    CUDA_OK(cudaEventCreate(&ev0)); CUDA_OK(cudaEventCreate(&ev1));
    const int iters = 20;
    for (int mode = 0; mode < 3; ++mode) {
        for (int w = 0; w < 3; ++w) {
            if (mode == 0) sioq_sm12x_hi8_prefill_row(bA, bAS, bW8, bS8, bC, bM, bN, bK, 0);
            else if (mode == 1) sioq_sm12x_hi4_prefill_row(bA, bAS, bW4, bS4, bC, bM, bN, bK, 0);
            else sioq_sm12x_pop25_prefill(bA, bAS, bPW, bS8, bC, bM, bN, bK, 0);
        }
        CUDA_OK(cudaDeviceSynchronize());
        CUDA_OK(cudaEventRecord(ev0));
        for (int it = 0; it < iters; ++it) {
            if (mode == 0) sioq_sm12x_hi8_prefill_row(bA, bAS, bW8, bS8, bC, bM, bN, bK, 0);
            else if (mode == 1) sioq_sm12x_hi4_prefill_row(bA, bAS, bW4, bS4, bC, bM, bN, bK, 0);
            else sioq_sm12x_pop25_prefill(bA, bAS, bPW, bS8, bC, bM, bN, bK, 0);
        }
        CUDA_OK(cudaEventRecord(ev1));
        CUDA_OK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_OK(cudaEventElapsedTime(&ms, ev0, ev1));
        const char *nm[3] = {"k_sioq_hi8_prefill_row", "k_sioq_hi4_prefill_row", "k_sioq_pop25_prefill"};
        double avg_s = (ms / (double)iters) * 1e-3;
        printf("[BENCH M=512 4096x4096] %-24s : %.3f ms (%.2f TOPS)\n", nm[mode], avg_s * 1e3, (ops / avg_s) / 1e12);
    }
    printf("=== ALL CUDA v0.9 KERNELS VERIFIED (0-ULP) ===\n");
    return 0;
}
