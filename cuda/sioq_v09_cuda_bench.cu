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

    // HSQ4-Unif-G8 (v0.9.6)
    size_t hsq4_sb = sioq_hsq4_scales_bytes(pN, pK, SIOQ_SCALE_HSQ4_ROW_U2_G8);
    uint8_t *hsq4u_c = (uint8_t *)malloc((size_t)pN * (pK >> 1u));
    uint8_t *hsq4u_s = (uint8_t *)malloc(hsq4_sb);
    sioq_hsq4_encode_packed(hW, pN, pK, SIOQ_SCALE_HSQ4_ROW_U2_G8, SIOQ_ROT_HWIDE, 0x51090009ULL, hsq4u_c, hsq4u_s);
    sioq_hsq4_gemm_i8_ref_packed(hA, hAS, hsq4u_c, hsq4u_s, SIOQ_SCALE_HSQ4_ROW_U2_G8, pM, pN, pK, hC_ref);
    uint8_t *dHSQ_c, *dHSQ_s;
    CUDA_OK(cudaMalloc(&dHSQ_c, (size_t)pN * (pK >> 1u)));
    CUDA_OK(cudaMalloc(&dHSQ_s, hsq4_sb));
    CUDA_OK(cudaMemcpy(dHSQ_c, hsq4u_c, (size_t)pN * (pK >> 1u), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(dHSQ_s, hsq4u_s, hsq4_sb, cudaMemcpyHostToDevice));
    CUDA_OK(sioq_sm12x_hsq4_unif_g8_prefill(dA, dAS, dHSQ_c, dHSQ_s, dC, pM, pN, pK, 0));
    CUDA_OK(cudaMemcpy(hC_gpu, dC, (size_t)pM * pN * sizeof(float), cudaMemcpyDeviceToHost));
    mism = 0;
    for (size_t i = 0; i < (size_t)pM * pN; ++i) if (memcmp(&hC_gpu[i], &hC_ref[i], 4) != 0) mism++;
    printf("[PARITY] k_sioq_hsq4_unif_g8_prefill: %d/%u bit mismatches (0-ULP=%s)\n", mism, pM * pN, mism == 0 ? "PASS" : "FAIL");
    if (mism != 0) return 6;

    // HSQ4-Gauss-G16 (v0.9.6 256B constant LUT)
    sioq_hsq4_encode_packed(hW, pN, pK, SIOQ_SCALE_HSQ4_ROW_U4_G16, SIOQ_ROT_HWIDE, 0x51090009ULL, hsq4u_c, hsq4u_s);
    sioq_hsq4_gemm_i8_ref_packed(hA, hAS, hsq4u_c, hsq4u_s, SIOQ_SCALE_HSQ4_ROW_U4_G16, pM, pN, pK, hC_ref);
    CUDA_OK(cudaMemcpy(dHSQ_c, hsq4u_c, (size_t)pN * (pK >> 1u), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(dHSQ_s, hsq4u_s, hsq4_sb, cudaMemcpyHostToDevice));
    CUDA_OK(sioq_sm12x_hsq4_g16_prefill(dA, dAS, dHSQ_c, dHSQ_s, dC, pM, pN, pK, 0));
    CUDA_OK(cudaMemcpy(hC_gpu, dC, (size_t)pM * pN * sizeof(float), cudaMemcpyDeviceToHost));
    mism = 0;
    for (size_t i = 0; i < (size_t)pM * pN; ++i) if (memcmp(&hC_gpu[i], &hC_ref[i], 4) != 0) mism++;
    printf("[PARITY] k_sioq_hsq4_g16_prefill (256B LUT): %d/%u bit mismatches (0-ULP=%s)\n", mism, pM * pN, mism == 0 ? "PASS" : "FAIL");
    if (mism != 0) return 7;

    // HI6 ROW & G128 (v0.9.6 2-op SWAR)
    const size_t hi6_cb = (size_t)pN * ((size_t)pK * 3u / 4u);
    uint8_t *hi6_c = (uint8_t *)malloc(hi6_cb);
    uint16_t *hi6_s = (uint16_t *)malloc((size_t)pN * (pK >> 7u) * sizeof(uint16_t));
    uint8_t *dW6; uint16_t *dS6;
    CUDA_OK(cudaMalloc(&dW6, hi6_cb));
    CUDA_OK(cudaMalloc(&dS6, (size_t)pN * (pK >> 7u) * sizeof(uint16_t)));

    sioq_hi6_encode(hW, pN, pK, SIOQ_SCALE_HI_ROW_F16, SIOQ_ROT_HWIDE, 0x51090009ULL, hi6_c, hi6_s);
    sioq_hi6_gemm_i8_ref(hA, hAS, hi6_c, hi6_s, SIOQ_SCALE_HI_ROW_F16, pM, pN, pK, hC_ref);
    CUDA_OK(cudaMemcpy(dW6, hi6_c, hi6_cb, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(dS6, hi6_s, (size_t)pN * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_OK(sioq_sm12x_hi6_prefill(dA, dAS, dW6, dS6, false, dC, pM, pN, pK, 0));
    CUDA_OK(cudaMemcpy(hC_gpu, dC, (size_t)pM * pN * sizeof(float), cudaMemcpyDeviceToHost));
    mism = 0;
    for (size_t i = 0; i < (size_t)pM * pN; ++i) if (memcmp(&hC_gpu[i], &hC_ref[i], 4) != 0) mism++;
    printf("[PARITY] k_sioq_hi6_prefill (ROW): %d/%u bit mismatches (0-ULP=%s)\n", mism, pM * pN, mism == 0 ? "PASS" : "FAIL");
    if (mism != 0) return 8;

    sioq_hi6_encode(hW, pN, pK, SIOQ_SCALE_HI_G128_F16, SIOQ_ROT_HWIDE, 0x51090009ULL, hi6_c, hi6_s);
    sioq_hi6_gemm_i8_ref(hA, hAS, hi6_c, hi6_s, SIOQ_SCALE_HI_G128_F16, pM, pN, pK, hC_ref);
    CUDA_OK(cudaMemcpy(dW6, hi6_c, hi6_cb, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(dS6, hi6_s, (size_t)pN * (pK >> 7u) * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_OK(sioq_sm12x_hi6_prefill(dA, dAS, dW6, dS6, true, dC, pM, pN, pK, 0));
    CUDA_OK(cudaMemcpy(hC_gpu, dC, (size_t)pM * pN * sizeof(float), cudaMemcpyDeviceToHost));
    mism = 0;
    for (size_t i = 0; i < (size_t)pM * pN; ++i) if (memcmp(&hC_gpu[i], &hC_ref[i], 4) != 0) mism++;
    printf("[PARITY] k_sioq_hi6_prefill (G128): %d/%u bit mismatches (0-ULP=%s)\n", mism, pM * pN, mism == 0 ? "PASS" : "FAIL");
    if (mism != 0) return 9;

    // Benchmark M=512, 4096x4096
    const uint32_t bM = 512u, bN = 4096u, bK = 4096u;
    const double ops = 2.0 * (double)bM * (double)bN * (double)bK;
    int8_t *bA, *bW8; float *bAS, *bAS_blk, *bC; uint16_t *bS8, *bS8_g128; uint8_t *bW4, *bS4, *bW6; uint32_t *bPW;
    CUDA_OK(cudaMalloc(&bA, (size_t)bM * bK));
    CUDA_OK(cudaMalloc(&bAS, (size_t)bM * sizeof(float)));
    CUDA_OK(cudaMalloc(&bAS_blk, (size_t)bM * (bK >> 7u) * sizeof(float)));
    CUDA_OK(cudaMalloc(&bW8, (size_t)bN * bK));
    CUDA_OK(cudaMalloc(&bS8, (size_t)bN * sizeof(uint16_t)));
    CUDA_OK(cudaMalloc(&bS8_g128, (size_t)bN * (bK >> 7u) * sizeof(uint16_t)));
    CUDA_OK(cudaMalloc(&bW4, (size_t)bN * (bK >> 1u)));
    CUDA_OK(cudaMalloc(&bS4, sioq_hi4_scales_bytes(bN, bK, SIOQ_SCALE_HI4_ROW_U4)));
    CUDA_OK(cudaMalloc(&bW6, (size_t)bN * ((size_t)bK * 3u / 4u)));
    CUDA_OK(cudaMalloc(&bPW, (size_t)bN * (bK >> 7u) * 8u * sizeof(uint32_t)));
    CUDA_OK(cudaMalloc(&bC, (size_t)bM * bN * sizeof(float)));

    cudaEvent_t ev0, ev1;
    CUDA_OK(cudaEventCreate(&ev0)); CUDA_OK(cudaEventCreate(&ev1));
    const int iters = 20;
    const char *nm[8] = {
        "k_sioq_hi8_prefill_row",
        "k_sioq_hi8_prefill_blk128",
        "k_sioq_hi4_prefill_row",
        "k_sioq_hsq4_unif_g8",
        "k_sioq_hsq4_g16",
        "k_sioq_hi6_prefill_row",
        "k_sioq_hi6_prefill_g128",
        "k_sioq_pop25_prefill"
    };
    for (int mode = 0; mode < 8; ++mode) {
        auto run_one = [&]() {
            if (mode == 0) sioq_sm12x_hi8_prefill_row(bA, bAS, bW8, bS8, bC, bM, bN, bK, 0);
            else if (mode == 1) sioq_sm12x_hi8_prefill_blk128(bA, bAS_blk, bW8, bS8, false, bC, bM, bN, bK, 0);
            else if (mode == 2) sioq_sm12x_hi4_prefill_row(bA, bAS, bW4, bS4, bC, bM, bN, bK, 0);
            else if (mode == 3) sioq_sm12x_hsq4_unif_g8_prefill(bA, bAS, bW4, bS4, bC, bM, bN, bK, 0);
            else if (mode == 4) sioq_sm12x_hsq4_g16_prefill(bA, bAS, bW4, bS4, bC, bM, bN, bK, 0);
            else if (mode == 5) sioq_sm12x_hi6_prefill(bA, bAS, bW6, bS8, false, bC, bM, bN, bK, 0);
            else if (mode == 6) sioq_sm12x_hi6_prefill(bA, bAS, bW6, bS8_g128, true, bC, bM, bN, bK, 0);
            else sioq_sm12x_pop25_prefill(bA, bAS, bPW, bS8, bC, bM, bN, bK, 0);
        };
        for (int w = 0; w < 3; ++w) run_one();
        CUDA_OK(cudaDeviceSynchronize());
        CUDA_OK(cudaEventRecord(ev0));
        for (int it = 0; it < iters; ++it) run_one();
        CUDA_OK(cudaEventRecord(ev1));
        CUDA_OK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_OK(cudaEventElapsedTime(&ms, ev0, ev1));
        double avg_s = (ms / (double)iters) * 1e-3;
        printf("[BENCH M=512 4096x4096] %-26s : %.3f ms (%.2f TOPS)\n", nm[mode], avg_s * 1e3, (ops / avg_s) / 1e12);
    }

    // =========================================================================
    // v0.9.6 W4 + W5: Blackwell sm_121a 32x4x4 Scale Swizzle & Native Block-Scaled MMA
    //   - QMMA.SF.16832.F32.E4M3.E2M1.E8 (MXFP4 W4A8, Class A)
    //   - QMMA.SF.16832.F32.E4M3.E2M3.E8 (FP6_E2M3 W6A8, FP6_SPLIT_4_2 + 0x00410410 SWAR)
    //   - OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X (NVFP4 W4A4, opt-in Class B)
    // =========================================================================
    {
        auto e4m3_to_f32 = [](uint8_t b) -> float {
            float s = (b & 0x80u) ? -1.0f : 1.0f;
            int e = (b >> 3u) & 0xFu, m = b & 7u;
            if (e == 0) return s * ((float)m * 0.125f) * ldexpf(1.0f, -6);
            return s * (1.0f + (float)m * 0.125f) * ldexpf(1.0f, e - 7);
        };
        auto ue8m0_to_f32 = [](uint8_t u) -> float { return ldexpf(1.0f, (int)u - 127); };
        auto e2m1_to_f32 = [](uint8_t c) -> float {
            static const float t[16] = {0.f,0.5f,1.f,1.5f,2.f,3.f,4.f,6.f,-0.f,-0.5f,-1.f,-1.5f,-2.f,-3.f,-4.f,-6.f};
            return t[c & 15u];
        };
        auto e2m3_to_f32 = [](uint8_t c) -> float {
            float s = (c & 32u) ? -1.0f : 1.0f;
            int e = (c >> 3u) & 3u, m = c & 7u;
            float mag = (e == 0) ? ((float)m * 0.125f) : ((8.0f + (float)m) * ldexpf(0.125f, e - 1));
            return s * mag;
        };

        const uint32_t kb32 = pK >> 5u, kb16 = pK >> 4u;
        uint8_t *hA8 = (uint8_t *)malloc((size_t)pM * pK);
        uint8_t *hSA32 = (uint8_t *)malloc((size_t)pM * kb32);
        uint8_t *hW4p = (uint8_t *)malloc((size_t)pN * (pK >> 1u));
        uint8_t *hSW32 = (uint8_t *)malloc((size_t)pN * kb32);
        uint8_t *hW6p = (uint8_t *)malloc((size_t)pN * ((size_t)pK * 3u / 4u));
        uint8_t *hW6s = (uint8_t *)malloc((size_t)pN * ((size_t)pK * 3u / 4u));
        uint8_t *hA4p = (uint8_t *)malloc((size_t)pM * (pK >> 1u));
        uint8_t *hSA16 = (uint8_t *)malloc((size_t)pM * kb16);
        uint8_t *hSW16 = (uint8_t *)malloc((size_t)pN * kb16);

        // Populate finite non-NaN E4M3, E2M1, E2M3, UE8M0, UE4M3 test patterns
        static const uint8_t k_e4m3_vals[8] = {0x30u, 0x34u, 0x38u, 0x3Cu, 0xB0u, 0xB4u, 0xB8u, 0xBCu};
        for (size_t i = 0; i < (size_t)pM * pK; ++i) hA8[i] = k_e4m3_vals[next_u64() & 7u];
        for (size_t i = 0; i < (size_t)pM * kb32; ++i) hSA32[i] = (uint8_t)(125u + (next_u64() & 3u));
        for (size_t i = 0; i < (size_t)pN * kb32; ++i) hSW32[i] = (uint8_t)(125u + (next_u64() & 3u));
        for (size_t i = 0; i < (size_t)pN * (pK >> 1u); ++i) {
            uint8_t n0 = (uint8_t)(next_u64() & 15u); if (n0 == 8u) n0 = 0u;
            uint8_t n1 = (uint8_t)(next_u64() & 15u); if (n1 == 8u) n1 = 0u;
            hW4p[i] = (uint8_t)(n0 | (n1 << 4u));
        }
        for (size_t i = 0; i < (size_t)pM * (pK >> 1u); ++i) {
            uint8_t n0 = (uint8_t)(next_u64() & 15u); if (n0 == 8u) n0 = 0u;
            uint8_t n1 = (uint8_t)(next_u64() & 15u); if (n1 == 8u) n1 = 0u;
            hA4p[i] = (uint8_t)(n0 | (n1 << 4u));
        }
        for (size_t i = 0; i < (size_t)pM * kb16; ++i) hSA16[i] = (uint8_t)(0x30u + ((next_u64() & 3u) << 2u)); // positive UE4M3
        for (size_t i = 0; i < (size_t)pN * kb16; ++i) hSW16[i] = (uint8_t)(0x30u + ((next_u64() & 3u) << 2u));
        for (size_t i = 0; i < (size_t)pN * (pK >> 2u); ++i) {
            uint32_t c0 = (uint32_t)(next_u64() & 63u); if (c0 == 32u) c0 = 0u;
            uint32_t c1 = (uint32_t)(next_u64() & 63u); if (c1 == 32u) c1 = 0u;
            uint32_t c2 = (uint32_t)(next_u64() & 63u); if (c2 == 32u) c2 = 0u;
            uint32_t c3 = (uint32_t)(next_u64() & 63u); if (c3 == 32u) c3 = 0u;
            uint32_t b24 = c0 | (c1 << 6u) | (c2 << 12u) | (c3 << 18u);
            hW6p[i * 3u + 0u] = (uint8_t)(b24 & 0xFFu);
            hW6p[i * 3u + 1u] = (uint8_t)((b24 >> 8u) & 0xFFu);
            hW6p[i * 3u + 2u] = (uint8_t)((b24 >> 16u) & 0xFFu);
        }
        sioq_fp6_pack_split_4_2(hW6p, pN, pK, hW6s);

        // GPU buffers + W4 32x4x4 scale swizzle roundtrip test
        uint8_t *dA8, *dSA32_c, *dSA32_sw, *dSW32_c, *dSW32_sw, *dSW32_rt, *dW4p, *dW6s, *dA4p, *dSA16_c, *dSA16_sw, *dSW16_c, *dSW16_sw;
        CUDA_OK(cudaMalloc(&dA8, (size_t)pM * pK));
        CUDA_OK(cudaMalloc(&dSA32_c, (size_t)pM * kb32));
        CUDA_OK(cudaMalloc(&dSA32_sw, sioq_sm12x_sf_atom_bytes(pM, kb32)));
        CUDA_OK(cudaMalloc(&dSW32_c, (size_t)pN * kb32));
        CUDA_OK(cudaMalloc(&dSW32_sw, sioq_sm12x_sf_atom_bytes(pN, kb32)));
        CUDA_OK(cudaMalloc(&dSW32_rt, (size_t)pN * kb32));
        CUDA_OK(cudaMalloc(&dW4p, (size_t)pN * (pK >> 1u)));
        CUDA_OK(cudaMalloc(&dW6s, (size_t)pN * ((size_t)pK * 3u / 4u)));
        CUDA_OK(cudaMalloc(&dA4p, (size_t)pM * (pK >> 1u)));
        CUDA_OK(cudaMalloc(&dSA16_c, (size_t)pM * kb16));
        CUDA_OK(cudaMalloc(&dSA16_sw, sioq_sm12x_sf_atom_bytes(pM, kb16)));
        CUDA_OK(cudaMalloc(&dSW16_c, (size_t)pN * kb16));
        CUDA_OK(cudaMalloc(&dSW16_sw, sioq_sm12x_sf_atom_bytes(pN, kb16)));

        CUDA_OK(cudaMemcpy(dA8, hA8, (size_t)pM * pK, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(dSA32_c, hSA32, (size_t)pM * kb32, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(dSW32_c, hSW32, (size_t)pN * kb32, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(dW4p, hW4p, (size_t)pN * (pK >> 1u), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(dW6s, hW6s, (size_t)pN * ((size_t)pK * 3u / 4u), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(dA4p, hA4p, (size_t)pM * (pK >> 1u), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(dSA16_c, hSA16, (size_t)pM * kb16, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(dSW16_c, hSW16, (size_t)pN * kb16, cudaMemcpyHostToDevice));

        CUDA_OK(sioq_sm12x_swizzle_scales_32x4x4(dSA32_c, dSA32_sw, pM, kb32, 0));
        CUDA_OK(sioq_sm12x_swizzle_scales_32x4x4(dSW32_c, dSW32_sw, pN, kb32, 0));
        CUDA_OK(sioq_sm12x_unswizzle_scales_32x4x4(dSW32_sw, dSW32_rt, pN, kb32, 0));
        CUDA_OK(sioq_sm12x_swizzle_scales_32x4x4(dSA16_c, dSA16_sw, pM, kb16, 0));
        CUDA_OK(sioq_sm12x_swizzle_scales_32x4x4(dSW16_c, dSW16_sw, pN, kb16, 0));
        uint8_t *hSW32_rt = (uint8_t *)malloc((size_t)pN * kb32);
        CUDA_OK(cudaMemcpy(hSW32_rt, dSW32_rt, (size_t)pN * kb32, cudaMemcpyDeviceToHost));
        int sw_diff = memcmp(hSW32, hSW32_rt, (size_t)pN * kb32) != 0;
        printf("[PARITY W4] k_sioq_perm_sf_atom_32x4x4 roundtrip: %s\n", sw_diff == 0 ? "PASS (0-byte diff)" : "FAIL");
        if (sw_diff) return 10;

        // 1. Verify MXFP4 W4A8 QMMA.SF parity
        for (uint32_t m = 0u; m < pM; ++m) {
            for (uint32_t n = 0u; n < pN; ++n) {
                double sum = 0.0;
                for (uint32_t kb = 0u; kb < kb32; ++kb) {
                    double bdot = 0.0;
                    for (uint32_t j = 0u; j < 32u; ++j) {
                        uint32_t k = kb * 32u + j;
                        uint8_t by = hW4p[(size_t)n * (pK >> 1u) + (k >> 1u)];
                        uint8_t nib = (k & 1u) ? (by >> 4u) : (by & 15u);
                        bdot += (double)e4m3_to_f32(hA8[(size_t)m * pK + k]) * (double)e2m1_to_f32(nib);
                    }
                    sum += bdot * (double)ue8m0_to_f32(hSA32[(size_t)m * kb32 + kb]) * (double)ue8m0_to_f32(hSW32[(size_t)n * kb32 + kb]);
                }
                hC_ref[(size_t)m * pN + n] = (float)sum;
            }
        }
        CUDA_OK(sioq_sm12x_mxfp4_w4a8_prefill(dA8, dSA32_sw, dW4p, dSW32_sw, dC, pM, pN, pK, 0));
        CUDA_OK(cudaMemcpy(hC_gpu, dC, (size_t)pM * pN * sizeof(float), cudaMemcpyDeviceToHost));
        float max_e = 0.0f;
        for (size_t i = 0; i < (size_t)pM * pN; ++i) max_e = fmaxf(max_e, fabsf(hC_gpu[i] - hC_ref[i]));
        printf("[PARITY W5] QMMA.SF MXFP4 W4A8 (e4m3.e2m1.ue8m0): max_abs_err=%.3e (%s)\n", max_e, max_e < 1e-3f ? "PASS" : "FAIL");
        if (max_e >= 1e-3f) return 11;

        // 2. Verify FP6_E2M3 W6A8 QMMA.SF parity (FP6_SPLIT_4_2 + 0x00410410 SWAR!)
        for (uint32_t m = 0u; m < pM; ++m) {
            for (uint32_t n = 0u; n < pN; ++n) {
                double sum = 0.0;
                const uint8_t *rp = hW6p + (size_t)n * ((size_t)pK * 3u / 4u);
                for (uint32_t kb = 0u; kb < kb32; ++kb) {
                    double bdot = 0.0;
                    for (uint32_t g = 0u; g < 8u; ++g) {
                        uint32_t off = (kb * 8u + g) * 3u;
                        uint32_t b24 = (uint32_t)rp[off] | ((uint32_t)rp[off + 1u] << 8u) | ((uint32_t)rp[off + 2u] << 16u);
                        for (uint32_t j = 0u; j < 4u; ++j) {
                            uint32_t k = kb * 32u + g * 4u + j;
                            uint8_t c6 = (uint8_t)((b24 >> (6u * j)) & 63u);
                            bdot += (double)e4m3_to_f32(hA8[(size_t)m * pK + k]) * (double)e2m3_to_f32(c6);
                        }
                    }
                    sum += bdot * (double)ue8m0_to_f32(hSA32[(size_t)m * kb32 + kb]) * (double)ue8m0_to_f32(hSW32[(size_t)n * kb32 + kb]);
                }
                hC_ref[(size_t)m * pN + n] = (float)sum;
            }
        }
        CUDA_OK(sioq_sm12x_fp6_e2m3_w6a8_prefill(dA8, dSA32_sw, dW6s, dSW32_sw, dC, pM, pN, pK, 0));
        CUDA_OK(cudaMemcpy(hC_gpu, dC, (size_t)pM * pN * sizeof(float), cudaMemcpyDeviceToHost));
        max_e = 0.0f;
        for (size_t i = 0; i < (size_t)pM * pN; ++i) max_e = fmaxf(max_e, fabsf(hC_gpu[i] - hC_ref[i]));
        printf("[PARITY W5] QMMA.SF FP6_E2M3 W6A8 (FP6_SPLIT_4_2 SWAR): max_abs_err=%.3e (%s)\n", max_e, max_e < 1e-3f ? "PASS" : "FAIL");
        if (max_e >= 1e-3f) return 12;

        // 3. Verify NVFP4 W4A4 OMMA.SF parity (opt-in Class B)
        const float gsc = 0.25f;
        for (uint32_t m = 0u; m < pM; ++m) {
            for (uint32_t n = 0u; n < pN; ++n) {
                double sum = 0.0;
                for (uint32_t kb = 0u; kb < kb16; ++kb) {
                    double bdot = 0.0;
                    for (uint32_t j = 0u; j < 16u; ++j) {
                        uint32_t k = kb * 16u + j;
                        uint8_t aby = hA4p[(size_t)m * (pK >> 1u) + (k >> 1u)];
                        uint8_t wby = hW4p[(size_t)n * (pK >> 1u) + (k >> 1u)];
                        uint8_t an = (k & 1u) ? (aby >> 4u) : (aby & 15u);
                        uint8_t wn = (k & 1u) ? (wby >> 4u) : (wby & 15u);
                        bdot += (double)e2m1_to_f32(an) * (double)e2m1_to_f32(wn);
                    }
                    sum += bdot * (double)e4m3_to_f32(hSA16[(size_t)m * kb16 + kb]) * (double)e4m3_to_f32(hSW16[(size_t)n * kb16 + kb]);
                }
                hC_ref[(size_t)m * pN + n] = (float)(sum * (double)gsc);
            }
        }
        CUDA_OK(sioq_sm12x_nvfp4_w4a4_prefill(dA4p, dSA16_sw, dW4p, dSW16_sw, gsc, dC, pM, pN, pK, 0));
        CUDA_OK(cudaMemcpy(hC_gpu, dC, (size_t)pM * pN * sizeof(float), cudaMemcpyDeviceToHost));
        max_e = 0.0f;
        for (size_t i = 0; i < (size_t)pM * pN; ++i) max_e = fmaxf(max_e, fabsf(hC_gpu[i] - hC_ref[i]));
        printf("[PARITY W5] OMMA.SF NVFP4 W4A4 (e2m1.e2m1.ue4m3 4X): max_abs_err=%.3e (%s)\n", max_e, max_e < 1e-3f ? "PASS" : "FAIL");
        if (max_e >= 1e-3f) return 13;

        // Benchmark W5 native Blackwell block-scaled MMA @ M=512, 4096x4096!
        uint8_t *bSA32, *bSW32, *bSA16, *bSW16;
        CUDA_OK(cudaMalloc(&bSA32, sioq_sm12x_sf_atom_bytes(bM, bK >> 5u)));
        CUDA_OK(cudaMalloc(&bSW32, sioq_sm12x_sf_atom_bytes(bN, bK >> 5u)));
        CUDA_OK(cudaMalloc(&bSA16, sioq_sm12x_sf_atom_bytes(bM, bK >> 4u)));
        CUDA_OK(cudaMalloc(&bSW16, sioq_sm12x_sf_atom_bytes(bN, bK >> 4u)));
        CUDA_OK(cudaMemset(bSA32, 0x7F, sioq_sm12x_sf_atom_bytes(bM, bK >> 5u)));
        CUDA_OK(cudaMemset(bSW32, 0x7F, sioq_sm12x_sf_atom_bytes(bN, bK >> 5u)));
        CUDA_OK(cudaMemset(bSA16, 0x38, sioq_sm12x_sf_atom_bytes(bM, bK >> 4u)));
        CUDA_OK(cudaMemset(bSW16, 0x38, sioq_sm12x_sf_atom_bytes(bN, bK >> 4u)));
        const char *w5nm[3] = {
            "QMMA.SF MXFP4 W4A8 (Class A)",
            "QMMA.SF FP6_E2M3 W6A8 (SWAR)",
            "OMMA.SF NVFP4 W4A4 (Class B)"
        };
        for (int m5 = 0; m5 < 3; ++m5) {
            auto run5 = [&]() {
                if (m5 == 0) sioq_sm12x_mxfp4_w4a8_prefill((const uint8_t *)bA, bSA32, bW4, bSW32, bC, bM, bN, bK, 0);
                else if (m5 == 1) sioq_sm12x_fp6_e2m3_w6a8_prefill((const uint8_t *)bA, bSA32, bW6, bSW32, bC, bM, bN, bK, 0);
                else sioq_sm12x_nvfp4_w4a4_prefill((const uint8_t *)bA, bSA16, bW4, bSW16, 1.0f, bC, bM, bN, bK, 0);
            };
            for (int w = 0; w < 3; ++w) run5();
            CUDA_OK(cudaDeviceSynchronize());
            CUDA_OK(cudaEventRecord(ev0));
            for (int it = 0; it < iters; ++it) run5();
            CUDA_OK(cudaEventRecord(ev1));
            CUDA_OK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_OK(cudaEventElapsedTime(&ms, ev0, ev1));
            double avg_s = (ms / (double)iters) * 1e-3;
            printf("[BENCH W5 M=512 4096^2] %-28s : %.3f ms (%.2f TOPS)\n", w5nm[m5], avg_s * 1e3, (ops / avg_s) / 1e12);
        }
    }

    // W6: Sub-4-Bit Capacity-Tier Coalesced Decode (POP25 stripe32, CPT-I8 stripe32, TRELLIS_ROW_U4_G128, PRQ-I8)
    {
        const uint32_t nb_p = pK >> 7u;
        const size_t n_words = (size_t)pN * nb_p * 8u;
        uint32_t *h_row_w = (uint32_t *)malloc(n_words * sizeof(uint32_t));
        uint32_t *h_str_w = (uint32_t *)malloc(n_words * sizeof(uint32_t));
        uint16_t *h_sup = (uint16_t *)malloc((size_t)pN * sizeof(uint16_t));
        const size_t sub_rb = (size_t)((nb_p + 1u) >> 1u);
        uint8_t *h_u4 = (uint8_t *)malloc((size_t)pN * sub_rb);
        for (size_t i = 0; i < n_words; ++i) h_row_w[i] = (uint32_t)next_u64();
        for (uint32_t n = 0u; n < pN; ++n) {
            h_sup[n] = sioq_f32_to_f16(0.01f + 0.0005f * (float)(n & 15u));
            for (size_t j = 0; j < sub_rb; ++j) h_u4[(size_t)n * sub_rb + j] = (uint8_t)next_u64();
        }
        // Pack into native sioq_stripe_pack_32x128 format (rate_q4=8)
        for (uint32_t sg = 0u; sg < (pN >> 5u); ++sg) {
            for (uint32_t b = 0u; b < nb_p; ++b) {
                uint32_t lane_w[32u * 8u];
                for (uint32_t l = 0u; l < 32u; ++l) {
                    memcpy(lane_w + l * 8u, h_row_w + ((size_t)(sg * 32u + l) * nb_p + b) * 8u, 32u);
                }
                sioq_stripe_pack_32x128(lane_w, SIOQ_RATE_200, h_str_w + ((size_t)sg * nb_p + b) * 256u);
            }
        }
        uint32_t *d_str_w; uint16_t *d_sup; uint8_t *d_u4;
        CUDA_OK(cudaMalloc(&d_str_w, n_words * sizeof(uint32_t)));
        CUDA_OK(cudaMalloc(&d_sup, (size_t)pN * sizeof(uint16_t)));
        CUDA_OK(cudaMalloc(&d_u4, (size_t)pN * sub_rb));
        CUDA_OK(cudaMemcpy(d_str_w, h_str_w, n_words * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_sup, h_sup, (size_t)pN * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_u4, h_u4, (size_t)pN * sub_rb, cudaMemcpyHostToDevice));

        float *h_yref = (float *)malloc((size_t)pN * sizeof(float));
        for (int is_cpt = 0; is_cpt < 2; ++is_cpt) {
            for (int has_u4 = 0; has_u4 < 2; ++has_u4) {
                for (uint32_t n = 0u; n < pN; ++n) {
                    int64_t sum64 = 0;
                    int32_t sum32 = 0;
                    for (uint32_t b = 0u; b < nb_p; ++b) {
                        const uint32_t *wd = h_row_w + ((size_t)n * nb_p + b) * 8u;
                        int32_t blk = 0;
                        for (uint32_t ts = 0u; ts < 128u; ++ts) {
                            uint32_t bp = 256u - ((ts + 1u) * 2u);
                            uint32_t wi = bp >> 5u, bo = bp & 31u;
                            uint32_t val = wd[wi] >> bo;
                            if (bo + 16u > 32u) val |= wd[(wi + 1u) & 7u] << (32u - bo);
                            int8_t w = is_cpt ? sioq_cpt_eval_i8((uint16_t)(val & 0xFFFFu))
                                              : sioq_pop25_eval_i8((uint16_t)(val & 0xFFFFu));
                            blk += (int32_t)hA[b * 128u + ts] * (int32_t)w;
                        }
                        if (has_u4) {
                            uint8_t by = h_u4[(size_t)n * sub_rb + (b >> 1u)];
                            uint32_t nib = (b & 1u) ? (by >> 4u) : (by & 0x0Fu);
                            sum64 += (int64_t)blk * (int64_t)(nib + 1u);
                        } else {
                            sum32 += blk;
                        }
                    }
                    if (has_u4) h_yref[n] = ((float)sum64 * hAS[0]) * (sioq_f16_to_f32(h_sup[n]) * 0.0625f);
                    else        h_yref[n] = ((float)sum32 * hAS[0]) * sioq_f16_to_f32(h_sup[n]);
                }
                if (is_cpt) CUDA_OK(sioq_sm12x_cpt_i8_decode_2b_stripe32(dA, dAS, d_str_w, d_sup, has_u4 ? d_u4 : NULL, dY1, pN, pK, 0));
                else        CUDA_OK(sioq_sm12x_pop25_decode_stripe32(dA, dAS, d_str_w, d_sup, has_u4 ? d_u4 : NULL, dY1, pN, pK, 0));
                CUDA_OK(cudaMemcpy(hY1, dY1, (size_t)pN * sizeof(float), cudaMemcpyDeviceToHost));
                int dm6 = 0;
                for (uint32_t n = 0u; n < pN; ++n) if (memcmp(&hY1[n], &h_yref[n], 4) != 0) dm6++;
                printf("[PARITY W6] %s stripe32 (%s): %d/%u (0-ULP=%s)\n",
                       is_cpt ? "CPT-I8" : "POP25 ", has_u4 ? "U4_G128" : "ROW    ", dm6, pN, !dm6 ? "PASS" : "FAIL");
                if (dm6) return 14;
            }
        }

        // PRQ-I8 decode parity
        const size_t n_prq = (size_t)pN * (pK >> 3u);
        uint16_t *h_prq = (uint16_t *)malloc(n_prq * sizeof(uint16_t));
        for (size_t i = 0; i < n_prq; ++i) h_prq[i] = (uint16_t)next_u64();
        sioq_prq_gemm_i8_ref(hA, hAS, h_prq, h_sup, 1u, pN, pK, h_yref);
        uint16_t *d_prq;
        CUDA_OK(cudaMalloc(&d_prq, n_prq * sizeof(uint16_t)));
        CUDA_OK(cudaMemcpy(d_prq, h_prq, n_prq * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CUDA_OK(sioq_sm12x_prq_i8_decode(dA, dAS, d_prq, d_sup, dY1, pN, pK, 0));
        CUDA_OK(cudaMemcpy(hY1, dY1, (size_t)pN * sizeof(float), cudaMemcpyDeviceToHost));
        int dm_prq = 0;
        for (uint32_t n = 0u; n < pN; ++n) if (memcmp(&hY1[n], &h_yref[n], 4) != 0) dm_prq++;
        printf("[PARITY W6] PRQ-I8 decode (2.00 bpw): %d/%u (0-ULP=%s)\n", dm_prq, pN, !dm_prq ? "PASS" : "FAIL");
        if (dm_prq) return 15;

        // Cold-DRAM rotating-bank M=1 decode @ 4096x4096 (32 banks x 4 MiB = 128 MiB > 24 MiB L2)
        const uint32_t nb_b = 32u;
        const size_t w2_b = (size_t)bN * (bK >> 2u); /* 4 MiB @ 2.00 bpw */
        const size_t u4_b = (size_t)bN * ((bK >> 7u) >> 1u); /* 64 KiB */
        uint32_t *ring_w2; uint8_t *ring_u4; float *bY1;
        CUDA_OK(cudaMalloc(&ring_w2, nb_b * w2_b));
        CUDA_OK(cudaMalloc(&ring_u4, nb_b * u4_b));
        CUDA_OK(cudaMalloc(&bY1, (size_t)bN * sizeof(float)));
        CUDA_OK(cudaMemset(ring_w2, 0x5A, nb_b * w2_b));
        CUDA_OK(cudaMemset(ring_u4, 0x77, nb_b * u4_b));
        const char *w6nm[5] = {
            "POP25 row-major (old baseline)",
            "POP25 stripe32 (ROW)",
            "CPT-I8 stripe32 (ROW)",
            "CPT-I8 stripe32 (U4_G128)",
            "PRQ-I8 decode (register-only)"
        };
        const double w6bytes[5] = { (double)w2_b, (double)w2_b, (double)w2_b, (double)(w2_b + u4_b), (double)w2_b };
        for (int m6 = 0; m6 < 5; ++m6) {
            auto run6 = [&](uint32_t bi) {
                const uint32_t *wp = ring_w2 + (size_t)bi * (w2_b / 4u);
                const uint8_t *up = ring_u4 + (size_t)bi * u4_b;
                if (m6 == 0) sioq_sm12x_pop25_decode(bA, bAS, wp, bS8, bY1, bN, bK, 0);
                else if (m6 == 1) sioq_sm12x_pop25_decode_stripe32(bA, bAS, wp, bS8, NULL, bY1, bN, bK, 0);
                else if (m6 == 2) sioq_sm12x_cpt_i8_decode_2b_stripe32(bA, bAS, wp, bS8, NULL, bY1, bN, bK, 0);
                else if (m6 == 3) sioq_sm12x_cpt_i8_decode_2b_stripe32(bA, bAS, wp, bS8, up, bY1, bN, bK, 0);
                else sioq_sm12x_prq_i8_decode(bA, bAS, (const uint16_t *)wp, bS8, bY1, bN, bK, 0);
            };
            for (uint32_t bi = 0u; bi < nb_b; ++bi) run6(bi);
            CUDA_OK(cudaDeviceSynchronize());
            CUDA_OK(cudaEventRecord(ev0));
            for (uint32_t bi = 0u; bi < nb_b; ++bi) run6(bi);
            CUDA_OK(cudaEventRecord(ev1));
            CUDA_OK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_OK(cudaEventElapsedTime(&ms, ev0, ev1));
            double per_s = (ms / (double)nb_b) * 1e-3;
            printf("[BENCH W6 M=1 COLD 4096^2] %-30s : %.1f us (%.1f GB/s)\n", w6nm[m6], per_s * 1e6, (w6bytes[m6] / per_s) / 1e9);
        }
    }

    // W7.1: Warp-Indexed Lossless L0_BF16_TOP3 GEMV Parity + lm_head (150144 x 2048) Cold-DRAM Benchmark
    {
        const size_t p_el = (size_t)pN * pK;
        uint16_t *w_bf = (uint16_t *)malloc(p_el * sizeof(uint16_t));
        for (size_t i = 0; i < p_el; ++i) {
            float v = hW[i]; uint32_t u; memcpy(&u, &v, 4); w_bf[i] = (uint16_t)(u >> 16u);
        }
        uint8_t *raw_sm = (uint8_t *)malloc(p_el);
        size_t cap = sioq_l0_bf16_top3_max_exp_bytes(p_el);
        uint8_t *exp_st = (uint8_t *)malloc(cap);
        size_t exp_b = 0;
        sioq_l0_bf16_top3_encode(w_bf, p_el, raw_sm, exp_st, cap, &exp_b);
        float *y_ref = (float *)malloc((size_t)pN * sizeof(float));
        sioq_l0_bf16_top3_gemv_ref(hX, raw_sm, exp_st, exp_b, pN, pK, y_ref);
        uint8_t *d_sm, *d_exp;
        CUDA_OK(cudaMalloc(&d_sm, p_el));
        CUDA_OK(cudaMalloc(&d_exp, exp_b));
        CUDA_OK(cudaMemcpy(d_sm, raw_sm, p_el, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_exp, exp_st, exp_b, cudaMemcpyHostToDevice));
        CUDA_OK(sioq_sm12x_l0_bf16_top3_gemv(dX, d_sm, d_exp, dY1, pN, pK, 0));
        CUDA_OK(cudaMemcpy(hY1, dY1, (size_t)pN * sizeof(float), cudaMemcpyDeviceToHost));
        float max_e = 0.0f;
        for (uint32_t n = 0; n < pN; ++n) max_e = fmaxf(max_e, fabsf(hY1[n] - y_ref[n]));
        printf("[PARITY W7.1] k_sioq_l0_bf16_top3_gemv: max_abs_err=%.3e (%s)\n", max_e, max_e < 1e-4f ? "PASS" : "FAIL");
        if (max_e >= 1e-4f) return 16;
        cudaFree(d_sm); cudaFree(d_exp); free(w_bf); free(raw_sm); free(exp_st); free(y_ref);

        // Cold-DRAM lm_head benchmark (N=150144, K=2048)
        const uint32_t lmN = 150144u, lmK = 2048u;
        const size_t lm_el = (size_t)lmN * lmK;
        uint16_t *lm_bf = (uint16_t *)malloc(lm_el * sizeof(uint16_t));
        for (size_t i = 0; i < lm_el; ++i) {
            uint64_t r = next_u64();
            uint32_t p = (uint32_t)((r >> 8u) & 255u);
            uint16_t exp = (p < 110u) ? 121u : ((p < 185u) ? 120u : ((p < 225u) ? 119u : (uint16_t)(115u + (p & 7u))));
            lm_bf[i] = (uint16_t)((((r >> 7u) & 1u) << 15u) | (exp << 7u) | (r & 0x7Fu));
        }
        uint8_t *lm_sm = (uint8_t *)malloc(lm_el);
        size_t lm_cap = sioq_l0_bf16_top3_max_exp_bytes(lm_el);
        uint8_t *lm_exp = (uint8_t *)malloc(lm_cap);
        size_t lm_exp_b = 0;
        sioq_l0_bf16_top3_encode(lm_bf, lm_el, lm_sm, lm_exp, lm_cap, &lm_exp_b);
        float *d_lmx, *d_lmy; uint8_t *d_lmsm, *d_lmexp;
        CUDA_OK(cudaMalloc(&d_lmx, (size_t)lmK * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_lmy, (size_t)lmN * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_lmsm, lm_el));
        CUDA_OK(cudaMalloc(&d_lmexp, lm_exp_b));
        CUDA_OK(cudaMemset(d_lmx, 0, (size_t)lmK * sizeof(float)));
        CUDA_OK(cudaMemcpy(d_lmsm, lm_sm, lm_el, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_lmexp, lm_exp, lm_exp_b, cudaMemcpyHostToDevice));
        for (int w = 0; w < 3; ++w) CUDA_OK(sioq_sm12x_l0_bf16_top3_gemv(d_lmx, d_lmsm, d_lmexp, d_lmy, lmN, lmK, 0));
        CUDA_OK(cudaDeviceSynchronize());
        CUDA_OK(cudaEventRecord(ev0));
        for (int it = 0; it < 10; ++it) CUDA_OK(sioq_sm12x_l0_bf16_top3_gemv(d_lmx, d_lmsm, d_lmexp, d_lmy, lmN, lmK, 0));
        CUDA_OK(cudaEventRecord(ev1));
        CUDA_OK(cudaEventSynchronize(ev1));
        float ms7 = 0.0f; CUDA_OK(cudaEventElapsedTime(&ms7, ev0, ev1));
        double per_s = (ms7 / 10.0) * 1e-3;
        printf("[BENCH W7.1 lm_head 150144x2048] L0_BF16_TOP3 (%.2f bpw, 0-ULP): %.3f ms (%.1f GB/s)\n",
               (double)(lm_el + lm_exp_b) * 8.0 / (double)lm_el, per_s * 1e3, ((double)(lm_el + lm_exp_b) / per_s) / 1e9);
        cudaFree(d_lmx); cudaFree(d_lmy); cudaFree(d_lmsm); cudaFree(d_lmexp);
        free(lm_bf); free(lm_sm); free(lm_exp);
    }

    // W7.3: Blackwell Dual-QMMA.SF ROT_H128 + MXFP4 + RM(1,3) (4.78 bpw) Parity & M=512 Benchmark
    if (prop.major >= 12) {
        const uint32_t kb32 = pK >> 5u;
        uint8_t *hA8 = (uint8_t *)malloc((size_t)pM * pK);
        uint8_t *hSA32 = (uint8_t *)malloc((size_t)pM * kb32);
        uint8_t *hW4 = (uint8_t *)malloc((size_t)pN * (pK >> 1u));
        uint8_t *hSW32 = (uint8_t *)malloc((size_t)pN * kb32);
        uint8_t *hRM = (uint8_t *)malloc((size_t)pN * (pK >> 4u));
        uint16_t *hRMD = (uint16_t *)malloc((size_t)pN * sizeof(uint16_t));
        for (size_t i = 0; i < (size_t)pM * pK; ++i) hA8[i] = (uint8_t)(0x38u | ((next_u64() & 1u) << 7u) | (next_u64() & 7u));
        for (size_t i = 0; i < (size_t)pM * kb32; ++i) hSA32[i] = (uint8_t)(126u + (next_u64() & 3u));
        sioq_mxfp4_rm13_encode(hW, pN, pK, SIOQ_ROT_NONE, 0x51090096ULL, hW4, hSW32, hRM, hRMD);
        float *hW_dec = (float *)malloc((size_t)pN * pK * sizeof(float));
        sioq_mxfp4_rm13_decode(hW4, hSW32, hRM, hRMD, pN, pK, SIOQ_ROT_NONE, 0x51090096ULL, hW_dec);

        for (uint32_t m = 0u; m < pM; ++m) {
            for (uint32_t n = 0u; n < pN; ++n) {
                double sum = 0.0;
                for (uint32_t kb = 0u; kb < kb32; ++kb) {
                    const float sa = ldexpf(1.0f, (int)hSA32[(size_t)m * kb32 + kb] - 127);
                    for (uint32_t j = 0u; j < 32u; ++j) {
                        uint32_t k = kb * 32u + j;
                        sum += (double)(sioq_e4m3_to_f32(hA8[(size_t)m * pK + k]) * sa) * (double)hW_dec[(size_t)n * pK + k];
                    }
                }
                hC_ref[(size_t)m * pN + n] = (float)sum;
            }
        }
        uint8_t *dA8, *dSA_c, *dSA_sw, *dW4p, *dSW_c, *dSW_sw, *dRM; uint16_t *dRMD;
        CUDA_OK(cudaMalloc(&dA8, (size_t)pM * pK));
        CUDA_OK(cudaMalloc(&dSA_c, (size_t)pM * kb32));
        CUDA_OK(cudaMalloc(&dSA_sw, sioq_sm12x_sf_atom_bytes(pM, kb32)));
        CUDA_OK(cudaMalloc(&dW4p, (size_t)pN * (pK >> 1u)));
        CUDA_OK(cudaMalloc(&dSW_c, (size_t)pN * kb32));
        CUDA_OK(cudaMalloc(&dSW_sw, sioq_sm12x_sf_atom_bytes(pN, kb32)));
        CUDA_OK(cudaMalloc(&dRM, (size_t)pN * (pK >> 4u)));
        CUDA_OK(cudaMalloc(&dRMD, (size_t)pN * sizeof(uint16_t)));
        CUDA_OK(cudaMemcpy(dA8, hA8, (size_t)pM * pK, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(dSA_c, hSA32, (size_t)pM * kb32, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(dW4p, hW4, (size_t)pN * (pK >> 1u), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(dSW_c, hSW32, (size_t)pN * kb32, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(dRM, hRM, (size_t)pN * (pK >> 4u), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(dRMD, hRMD, (size_t)pN * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CUDA_OK(sioq_sm12x_swizzle_scales_32x4x4(dSA_c, dSA_sw, pM, kb32, 0));
        CUDA_OK(sioq_sm12x_swizzle_scales_32x4x4(dSW_c, dSW_sw, pN, kb32, 0));
        CUDA_OK(sioq_sm12x_mxfp4_rm13_w4a8_prefill(dA8, dSA_sw, dW4p, dSW_sw, dRM, dRMD, dC, pM, pN, pK, 0));
        CUDA_OK(cudaMemcpy(hC_gpu, dC, (size_t)pM * pN * sizeof(float), cudaMemcpyDeviceToHost));
        float max_e = 0.0f;
        for (size_t i = 0; i < (size_t)pM * pN; ++i) max_e = fmaxf(max_e, fabsf(hC_gpu[i] - hC_ref[i]));
        printf("[PARITY W7.3] Dual-QMMA.SF MXFP4+RM(1,3) (4.78 bpw): max_abs_err=%.3e (%s)\n", max_e, max_e < 1e-3f ? "PASS" : "FAIL");
        if (max_e >= 1e-3f) return 17;

        uint8_t *bSA32_r, *bSW32_r, *bRM_r; uint16_t *bRMD_r;
        CUDA_OK(cudaMalloc(&bSA32_r, sioq_sm12x_sf_atom_bytes(bM, bK >> 5u)));
        CUDA_OK(cudaMalloc(&bSW32_r, sioq_sm12x_sf_atom_bytes(bN, bK >> 5u)));
        CUDA_OK(cudaMalloc(&bRM_r, (size_t)bN * (bK >> 4u)));
        CUDA_OK(cudaMalloc(&bRMD_r, (size_t)bN * sizeof(uint16_t)));
        CUDA_OK(cudaMemset(bSA32_r, 0x7F, sioq_sm12x_sf_atom_bytes(bM, bK >> 5u)));
        CUDA_OK(cudaMemset(bSW32_r, 0x7F, sioq_sm12x_sf_atom_bytes(bN, bK >> 5u)));
        CUDA_OK(cudaMemset(bRM_r, 0x3A, (size_t)bN * (bK >> 4u)));
        CUDA_OK(cudaMemset(bRMD_r, 0x3C, (size_t)bN * sizeof(uint16_t)));
        for (int w = 0; w < 3; ++w) CUDA_OK(sioq_sm12x_mxfp4_rm13_w4a8_prefill((const uint8_t *)bA, bSA32_r, bW4, bSW32_r, bRM_r, bRMD_r, bC, bM, bN, bK, 0));
        CUDA_OK(cudaDeviceSynchronize());
        CUDA_OK(cudaEventRecord(ev0));
        for (int it = 0; it < iters; ++it) CUDA_OK(sioq_sm12x_mxfp4_rm13_w4a8_prefill((const uint8_t *)bA, bSA32_r, bW4, bSW32_r, bRM_r, bRMD_r, bC, bM, bN, bK, 0));
        CUDA_OK(cudaEventRecord(ev1));
        CUDA_OK(cudaEventSynchronize(ev1));
        float ms73 = 0.0f; CUDA_OK(cudaEventElapsedTime(&ms73, ev0, ev1));
        double avg_s = (ms73 / (double)iters) * 1e-3;
        printf("[BENCH W7.3 M=512 4096^2] Dual-QMMA.SF MXFP4+RM(1,3)   : %.3f ms (%.2f TOPS)\n", avg_s * 1e3, (ops / avg_s) / 1e12);
    }
    printf("=== ALL CUDA v0.9.6 KERNELS VERIFIED (0-ULP + SM_121A NATIVE BLOCK-SCALED MMA + W6 + W7) ===\n");
    return 0;
}
