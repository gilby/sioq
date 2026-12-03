#pragma STDC FP_CONTRACT OFF
#define _POSIX_C_SOURCE 200809L

#include "sioq_format.h"
#include "sioq_math.h"

#include <CommonCrypto/CommonDigest.h>
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

/* =========================================================================
 * SIOQ v0.6 L0 Pack Builder (DeepSeek-V4.1-Flash-SIOQ-L0 -> L0-v6)
 * -------------------------------------------------------------------------
 * Given a directory populated via APFS CoW clones (`cp -c`) of v0.5 L0 shards
 * (model-00000..00017.sioq) and non_expert.safetensors:
 *   1. Reads `head.weight` (BF16 [vocab, hidden]) from non_expert.safetensors
 *   2. Quantizes exact symmetric per-32 INT8 + coalesced f16 scales + strict
 *      Cauchy-Schwarz err_l2 (bit-identical to dspark_head.zig:i8BlockRows)
 *   3. Writes shard `model-00018.sioq` (16 KiB-aligned codes/scales/err_l2)
 *   4. Appends `lm_head.i8h` (SIOQ_TIER_I8_HEAD) to shard 0's tensor table
 *   5. Upgrades all 19 shard headers to "SIOQ0001" v0.6.0 with v0.6 flags + CRC32C
 *   6. Verifies the entire 19-shard pack via `sioq_reader_open` (+ optional CRC)
 * ========================================================================= */

typedef struct {
    const uint16_t *w;
    size_t          k;
    uint8_t        *codes;
    uint16_t       *scales_f16;
    float          *err_l2;
    size_t          first_br;
    size_t          last_br;
} i8_job_t;

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static void *i8_worker(void *arg) {
    const i8_job_t *job = (const i8_job_t *)arg;
    const size_t k = job->k;
    const size_t G = k / 32u;
    for (size_t br = job->first_br; br < job->last_br; br++) {
        for (size_t r = 0; r < 32u; r++) {
            const size_t row = br * 32u + r;
            const uint16_t *w_row = job->w + row * k;
            uint8_t *c_row = job->codes + row * k;
            double sq_err = 0.0;
            double sq_w = 0.0;
            for (size_t g = 0; g < G; g++) {
                const uint16_t *blk = w_row + g * 32u;
                uint8_t *out_blk = c_row + g * 32u;
                float vals[32];
                float amax = 0.0f;
                for (size_t j = 0; j < 32u; j++) {
                    float vf = bf16_to_f32(blk[j]);
                    if (!isfinite(vf)) vf = 0.0f;
                    vals[j] = vf;
                    float av = fabsf(vf);
                    if (av > amax) amax = av;
                    sq_w += (double)vf * (double)vf;
                }
                uint16_t sc_bits = 0u;
                if (amax > 0.0f && isfinite(amax)) {
                    float raw_sc = amax / 127.0f;
                    sc_bits = sioq_f32_to_f16(raw_sc);
                    if (sioq_f16_to_f32(sc_bits) == 0.0f) {
                        sc_bits = 1u; /* smallest positive f16 subnormal */
                    }
                    float sc_f32 = sioq_f16_to_f32(sc_bits);
                    float inv_sc = 1.0f / sc_f32;
                    for (size_t j = 0; j < 32u; j++) {
                        float qf = roundf(vals[j] * inv_sc);
                        if (qf < -127.0f) qf = -127.0f;
                        if (qf > 127.0f) qf = 127.0f;
                        int8_t qi = (int8_t)qf;
                        out_blk[j] = (uint8_t)qi;
                        double d = (double)vals[j] - (double)qi * (double)sc_f32;
                        sq_err += d * d;
                    }
                } else {
                    memset(out_blk, 0, 32u);
                }
                job->scales_f16[(br * G + g) * 32u + r] = sc_bits;
            }
            job->err_l2[row] = (float)(sqrt(sq_err) * 1.005 + sqrt(sq_w) * 2.0e-4 + 1.0e-5);
        }
    }
    return NULL;
}

static inline uint8_t e2m1_encode(float v) {
    uint8_t sign = (v < 0.0f) ? 8u : 0u;
    float a = fabsf(v);
    uint8_t mag = (a < 0.25f) ? 0u : (a < 0.75f) ? 1u : (a < 1.25f) ? 2u : (a < 1.75f) ? 3u
                : (a < 2.50f) ? 4u : (a < 3.50f) ? 5u : (a < 5.00f) ? 6u : 7u;
    return (uint8_t)(sign | mag);
}

static inline float e2m1_decode(uint8_t nib) {
    static const float k_lut[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };
    float v = k_lut[nib & 7u];
    return (nib & 8u) ? -v : v;
}

/* Exact bit-identical port of dspark_head.zig:fp4BlockRows (6-pt MSE alpha grid + err_l2) */
static void *fp4_worker(void *arg) {
    const i8_job_t *job = (const i8_job_t *)arg;
    const size_t k = job->k;
    const size_t G = k / 32u;
    const size_t row_wbytes = k / 2u;
    static const float k_alphas[6] = { 0.72f, 0.78f, 0.84f, 0.90f, 0.96f, 1.00f };
    for (size_t br = job->first_br; br < job->last_br; br++) {
        for (size_t r = 0; r < 32u; r++) {
            const size_t row = br * 32u + r;
            const uint16_t *w_row = job->w + row * k;
            uint8_t *c_row = job->codes + row * row_wbytes;
            double sq_err = 0.0;
            double sq_w = 0.0;
            for (size_t g = 0; g < G; g++) {
                const uint16_t *blk = w_row + g * 32u;
                float vals[32];
                float amax = 0.0f;
                for (size_t j = 0; j < 32u; j++) {
                    float vf = bf16_to_f32(blk[j]);
                    if (!isfinite(vf)) vf = 0.0f;
                    vals[j] = vf;
                    float av = fabsf(vf);
                    if (av > amax) amax = av;
                    sq_w += (double)vf * (double)vf;
                }
                uint16_t best_sc_bits = 0u;
                double best_mse = INFINITY;
                uint8_t best_q[32];
                memset(best_q, 0, sizeof(best_q));
                if (amax > 0.0f && isfinite(amax)) {
                    for (size_t ai = 0; ai < 6u; ai++) {
                        uint16_t cand_bits = sioq_f32_to_f16(amax * k_alphas[ai] / 6.0f);
                        float cand_f32 = sioq_f16_to_f32(cand_bits);
                        if (cand_f32 <= 0.0f) continue;
                        float inv_sc = 1.0f / cand_f32;
                        double mse = 0.0;
                        uint8_t cur_q[32];
                        for (size_t j = 0; j < 32u; j++) {
                            uint8_t q = e2m1_encode(vals[j] * inv_sc);
                            cur_q[j] = q;
                            double d = (double)vals[j] - (double)(e2m1_decode(q) * cand_f32);
                            mse += d * d;
                        }
                        if (mse < best_mse) {
                            best_mse = mse;
                            best_sc_bits = cand_bits;
                            memcpy(best_q, cur_q, 32u);
                        }
                    }
                    sq_err += best_mse;
                }
                job->scales_f16[(br * G + g) * 32u + r] = best_sc_bits;
                for (size_t j = 0; j < 32u; j += 2u) {
                    c_row[g * 16u + (j >> 1u)] = (uint8_t)(best_q[j] | (uint8_t)(best_q[j + 1u] << 4u));
                }
            }
            job->err_l2[row] = (float)(sqrt(sq_err) * 1.002 + sqrt(sq_w) * 1.0e-4 + 1.0e-5);
        }
    }
    return NULL;
}

static int hex_nibble(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

static int parse_hex32(const char *hex, uint8_t out[32]) {
    if (!hex || strlen(hex) != 64u) return -1;
    for (size_t i = 0; i < 32u; i++) {
        unsigned char c0 = (unsigned char)hex[i * 2u];
        unsigned char c1 = (unsigned char)hex[i * 2u + 1u];
        if (!isxdigit(c0) || !isxdigit(c1)) return -1;
        int hi = hex_nibble((char)c0);
        int lo = hex_nibble((char)c1);
        if (hi < 0 || lo < 0) return -1;
        out[i] = (uint8_t)((hi << 4) | lo);
    }
    return 0;
}

static int write_all_at(int fd, uint64_t off, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    const size_t max_chunk = (size_t)256u << 20;
    size_t done = 0;
    while (done < len) {
        size_t step = (len - done > max_chunk) ? max_chunk : (len - done);
        ssize_t n = pwrite(fd, p + done, step, (off_t)(off + done));
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return -1;
        }
        done += (size_t)n;
    }
    return 0;
}

static int write_zeros_at(int fd, uint64_t off, uint64_t len) {
    static const uint8_t z[4096] = {0};
    uint64_t done = 0;
    while (done < len) {
        size_t step = (len - done > sizeof(z)) ? sizeof(z) : (size_t)(len - done);
        if (write_all_at(fd, off + done, z, step) != 0) return -1;
        done += step;
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "Usage: %s <v6_dir> <head_offset> <vocab> <hidden> [--with-fp4h] [--source-sha256 <64-hex>] [--verify-all]\n", argv[0]);
        return 2;
    }
    const char *dir = argv[1];
    uint64_t head_off = strtoull(argv[2], NULL, 10);
    uint32_t vocab = (uint32_t)strtoul(argv[3], NULL, 10);
    uint32_t hidden = (uint32_t)strtoul(argv[4], NULL, 10);
    int verify_all = 0;
    int with_fp4h = 0;
    int has_src_sha = 0;
    uint8_t src_sha256[32];
    memset(src_sha256, 0, sizeof(src_sha256));
    for (int ai = 5; ai < argc; ai++) {
        if (strcmp(argv[ai], "--verify-all") == 0) {
            verify_all = 1;
        } else if (strcmp(argv[ai], "--with-fp4h") == 0) {
            with_fp4h = 1;
        } else if (strcmp(argv[ai], "--source-sha256") == 0) {
            if (ai + 1 >= argc || parse_hex32(argv[++ai], src_sha256) != 0) {
                fprintf(stderr, "Invalid --source-sha256 (need 64 hex chars)\n");
                return 2;
            }
            has_src_sha = 1;
        } else {
            fprintf(stderr, "Unknown CLI flag: %s\n", argv[ai]);
            return 2;
        }
    }

    if (vocab == 0u || hidden == 0u || (vocab % 32u) != 0u || (hidden % 32u) != 0u) {
        fprintf(stderr, "vocab=%u hidden=%u must be positive multiples of 32\n", vocab, hidden);
        return 1;
    }

    /* 1. Read and validate existing shard 0 header & descriptor table BEFORE mutating any file */
    char p0[1024];
    snprintf(p0, sizeof(p0), "%s/model-00000.sioq", dir);
    int fd0 = open(p0, O_RDWR);
    if (fd0 < 0) { perror("open shard 0"); return 1; }
    struct stat st0;
    if (fstat(fd0, &st0) != 0 || st0.st_size < (off_t)sizeof(sioq_file_header_t)) {
        perror("fstat shard 0");
        close(fd0);
        return 1;
    }
    sioq_file_header_t hdr0;
    if (pread(fd0, &hdr0, sizeof(hdr0), 0) != (ssize_t)sizeof(hdr0)) {
        perror("read hdr0"); close(fd0); return 1;
    }
    if (hdr0.magic != SIOQ_MAGIC_V5 && hdr0.magic != SIOQ_MAGIC_V6) {
        fprintf(stderr, "Bad shard 0 magic: 0x%llx\n", (unsigned long long)hdr0.magic);
        close(fd0);
        return 1;
    }
    if (hdr0.shard_count == 0u || hdr0.shard_count >= SIOQ_MAX_SHARDS) {
        fprintf(stderr, "Invalid shard_count: %u\n", hdr0.shard_count);
        close(fd0);
        return 1;
    }
    if (hdr0.payload_bytes > UINT64_MAX - hdr0.payload_offset ||
        hdr0.tensor_table_offset < hdr0.payload_offset + hdr0.payload_bytes) {
        fprintf(stderr, "Shard 0 tensor table precedes payload end (cannot append safely)\n");
        close(fd0);
        return 1;
    }
    uint32_t old_shards = hdr0.shard_count;
    uint32_t old_tensors = hdr0.tensor_count;
    uint64_t old_table_bytes = (uint64_t)old_tensors * (uint64_t)sizeof(sioq_tensor_desc_t);
    if (hdr0.tensor_table_offset > (uint64_t)st0.st_size ||
        old_table_bytes > (uint64_t)st0.st_size - hdr0.tensor_table_offset) {
        fprintf(stderr, "Shard 0 tensor table out of bounds\n");
        close(fd0);
        return 1;
    }
    /* Check existing lm_head.i8h / lm_head.fp4h (supports both v5->v0.6.3 and v0.6.0->v0.6.3 upgrade!) */
    int has_i8h = 0;
    int has_fp4h = 0;
    sioq_tensor_desc_t *all_descs = NULL;
    if (old_tensors > 0u) {
        all_descs = (sioq_tensor_desc_t *)calloc((size_t)old_tensors + 2u, sizeof(sioq_tensor_desc_t));
        if (!all_descs) {
            fprintf(stderr, "OOM reading shard 0 tensor table\n");
            close(fd0);
            return 1;
        }
        if (pread(fd0, all_descs, (size_t)old_table_bytes, (off_t)hdr0.tensor_table_offset) !=
            (ssize_t)old_table_bytes) {
            perror("read existing tensor table");
            free(all_descs);
            close(fd0);
            return 1;
        }
        for (uint32_t ti = 0u; ti < old_tensors; ti++) {
            if (strncmp(all_descs[ti].name, "lm_head.i8h", SIOQ_MAX_NAME_LEN) == 0) has_i8h = 1;
            if (strncmp(all_descs[ti].name, "lm_head.fp4h", SIOQ_MAX_NAME_LEN) == 0) has_fp4h = 1;
        }
    } else {
        all_descs = (sioq_tensor_desc_t *)calloc(2u, sizeof(sioq_tensor_desc_t));
        if (!all_descs) { close(fd0); return 1; }
    }
    const int add_i8h = !has_i8h;
    const int add_fp4h = (with_fp4h && !has_fp4h);
    if (!has_src_sha) {
        memcpy(src_sha256, hdr0.source_sha256, 32u);
        uint8_t acc = 0u;
        for (size_t i = 0; i < 32u; i++) acc |= src_sha256[i];
        if (acc == 0u) {
            /* Fallback: compute deterministic source_sha256 from config.json */
            char pcfg[1024];
            snprintf(pcfg, sizeof(pcfg), "%s/config.json", dir);
            int fdc = open(pcfg, O_RDONLY);
            if (fdc >= 0) {
                CC_SHA256_CTX sctx;
                CC_SHA256_Init(&sctx);
                uint8_t cbuf[4096];
                ssize_t nr;
                while ((nr = read(fdc, cbuf, sizeof(cbuf))) > 0) {
                    CC_SHA256_Update(&sctx, cbuf, (CC_LONG)nr);
                }
                CC_SHA256_Final(src_sha256, &sctx);
                close(fdc);
            }
        }
    }
    uint32_t added_tensors = (uint32_t)(add_i8h + add_fp4h);
    uint32_t new_shard_idx = old_shards;
    uint32_t new_shards = added_tensors > 0u ? (old_shards + 1u) : old_shards;
    printf("[v0.6.3] Upgrading %s: %u shards (%u tensors) -> %u shards (%u tensors, add_i8h=%d add_fp4h=%d)\n",
           dir, old_shards, old_tensors, new_shards, old_tensors + added_tensors, add_i8h, add_fp4h);

    /* 2. mmap head.weight BF16 from non_expert.safetensors (only if quantizing i8h or fp4h) */
    size_t wbytes = (size_t)((uint64_t)vocab * (uint64_t)hidden);
    size_t sbytes = (size_t)vocab * (size_t)(hidden / 32u) * 2u;
    size_t ebytes = (size_t)vocab * 4u;
    size_t fp4_wbytes = (size_t)vocab * (size_t)(hidden / 2u);
    uint8_t *codes = NULL;
    uint16_t *scales = NULL;
    float *err_l2 = NULL;
    uint8_t *fp4_codes = NULL;
    uint16_t *fp4_scales = NULL;
    float *fp4_err = NULL;

    if (added_tensors > 0u) {
        char pne[1024];
        snprintf(pne, sizeof(pne), "%s/non_expert.safetensors", dir);
        int fdne = open(pne, O_RDONLY);
        if (fdne < 0) { perror("open non_expert.safetensors"); free(all_descs); close(fd0); return 1; }
        struct stat stne;
        if (fstat(fdne, &stne) != 0 || stne.st_size <= 0) {
            perror("fstat non_expert"); close(fdne); free(all_descs); close(fd0); return 1;
        }
        void *ne_map = mmap(NULL, (size_t)stne.st_size, PROT_READ, MAP_PRIVATE, fdne, 0);
        close(fdne);
        if (ne_map == MAP_FAILED) { perror("mmap non_expert"); free(all_descs); close(fd0); return 1; }

        uint64_t wbytes64 = (uint64_t)vocab * (uint64_t)hidden;
        if (wbytes64 > UINT64_MAX / 2ULL ||
            head_off > (uint64_t)stne.st_size ||
            wbytes64 * 2ULL > (uint64_t)stne.st_size - head_off) {
            fprintf(stderr, "head.weight out of bounds\n");
            munmap(ne_map, (size_t)stne.st_size);
            free(all_descs);
            close(fd0);
            return 1;
        }
        const uint16_t *head_bf16 = (const uint16_t *)((const uint8_t *)ne_map + head_off);
        const size_t n_br = vocab / 32u;
        const size_t n_thr = 16u;
        pthread_t thrs[16];
        i8_job_t jobs[16];
        size_t per = (n_br + n_thr - 1u) / n_thr;

        if (add_i8h) {
            codes = (uint8_t *)malloc(wbytes);
            scales = (uint16_t *)malloc(sbytes);
            err_l2 = (float *)malloc(ebytes);
            if (!codes || !scales || !err_l2) {
                fprintf(stderr, "OOM allocating I8Head buffers\n");
                return 1;
            }
            size_t created = 0u;
            for (size_t i = 0; i < n_thr; i++) {
                size_t a = i * per;
                size_t b = (a + per < n_br) ? (a + per) : n_br;
                if (a > n_br) a = n_br;
                jobs[i] = (i8_job_t){ head_bf16, hidden, codes, scales, err_l2, a, b };
                if (pthread_create(&thrs[i], NULL, i8_worker, &jobs[i]) != 0) return 1;
                created++;
            }
            for (size_t i = 0; i < created; i++) pthread_join(thrs[i], NULL);
            printf("[v0.6.3] Quantized lm_head.i8h (%ux%u): codes=%zu B, scales=%zu B, err_l2=%zu B\n",
                   vocab, hidden, wbytes, sbytes, ebytes);
        }
        if (add_fp4h) {
            fp4_codes = (uint8_t *)malloc(fp4_wbytes);
            fp4_scales = (uint16_t *)malloc(sbytes);
            fp4_err = (float *)malloc(ebytes);
            if (!fp4_codes || !fp4_scales || !fp4_err) {
                fprintf(stderr, "OOM allocating FP4Head buffers\n");
                return 1;
            }
            size_t created = 0u;
            for (size_t i = 0; i < n_thr; i++) {
                size_t a = i * per;
                size_t b = (a + per < n_br) ? (a + per) : n_br;
                if (a > n_br) a = n_br;
                jobs[i] = (i8_job_t){ head_bf16, hidden, fp4_codes, fp4_scales, fp4_err, a, b };
                if (pthread_create(&thrs[i], NULL, fp4_worker, &jobs[i]) != 0) return 1;
                created++;
            }
            for (size_t i = 0; i < created; i++) pthread_join(thrs[i], NULL);
            printf("[v0.6.3] Quantized lm_head.fp4h (%ux%u): codes=%zu B, scales=%zu B, err_l2=%zu B\n",
                   vocab, hidden, fp4_wbytes, sbytes, ebytes);
        }
        munmap(ne_map, (size_t)stne.st_size);
    }

    /* 4. Write new shard (if adding tensors) and populate appended descriptors */
    uint32_t cur_tensors = old_tensors;
    uint64_t new_shard_end = 0ULL;
    if (added_tensors > 0u) {
        char pnew[1024];
        snprintf(pnew, sizeof(pnew), "%s/model-%05u.sioq", dir, new_shard_idx);
        int fdn = open(pnew, O_RDWR | O_CREAT | O_TRUNC, 0644);
        if (fdn < 0) { perror("create new shard"); return 1; }

        uint64_t end_pos = SIOQ_PAGE_ALIGN;
        if (write_zeros_at(fdn, 0, SIOQ_PAGE_ALIGN) != 0) { perror("write hdr pad"); return 1; }

        if (add_i8h) {
            uint64_t data_off  = sioq_align_up(end_pos, SIOQ_PAGE_ALIGN);
            uint64_t scale_off = sioq_align_up(data_off + wbytes, SIOQ_PAGE_ALIGN);
            uint64_t aux_off   = sioq_align_up(scale_off + sbytes, SIOQ_PAGE_ALIGN);
            if (write_zeros_at(fdn, end_pos, data_off - end_pos) != 0 ||
                write_all_at(fdn, data_off, codes, wbytes) != 0 ||
                write_zeros_at(fdn, data_off + wbytes, scale_off - (data_off + wbytes)) != 0 ||
                write_all_at(fdn, scale_off, scales, sbytes) != 0 ||
                write_zeros_at(fdn, scale_off + sbytes, aux_off - (scale_off + sbytes)) != 0 ||
                write_all_at(fdn, aux_off, err_l2, ebytes) != 0) {
                perror("write i8h to new shard");
                return 1;
            }
            uint32_t crc = 0u;
            crc = sioq_crc32c(codes, wbytes, crc);
            crc = sioq_crc32c(scales, sbytes, crc);
            crc = sioq_crc32c(err_l2, ebytes, crc);
            free(codes); free(scales); free(err_l2);
            end_pos = aux_off + ebytes;

            sioq_tensor_desc_t td;
            memset(&td, 0, sizeof(td));
            snprintf(td.name, sizeof(td.name), "lm_head.i8h");
            td.shard_index = new_shard_idx;
            td.tier = (uint32_t)SIOQ_TIER_I8_HEAD;
            td.act_mode = (uint32_t)SIOQ_ACT_BF16;
            td.rotation = (uint32_t)SIOQ_ROT_NONE;
            td.scale_mode = (uint32_t)SIOQ_SCALE_G32_FP16_I8HEAD;
            td.rate_q4 = 32u;
            td.rows = vocab; td.cols = hidden; td.num_experts = 1u; td.split_k_groups = 1u;
            td.data_offset = data_off; td.data_bytes = wbytes;
            td.scale_offset = scale_off; td.scale_bytes = sbytes;
            td.aux_offset = aux_off; td.aux_bytes = ebytes;
            td.payload_crc32 = crc;
            all_descs[cur_tensors++] = td;
        }
        if (add_fp4h) {
            uint64_t fp4_data_off  = sioq_align_up(end_pos, SIOQ_PAGE_ALIGN);
            uint64_t fp4_scale_off = sioq_align_up(fp4_data_off + fp4_wbytes, SIOQ_PAGE_ALIGN);
            uint64_t fp4_aux_off   = sioq_align_up(fp4_scale_off + sbytes, SIOQ_PAGE_ALIGN);
            if (write_zeros_at(fdn, end_pos, fp4_data_off - end_pos) != 0 ||
                write_all_at(fdn, fp4_data_off, fp4_codes, fp4_wbytes) != 0 ||
                write_zeros_at(fdn, fp4_data_off + fp4_wbytes, fp4_scale_off - (fp4_data_off + fp4_wbytes)) != 0 ||
                write_all_at(fdn, fp4_scale_off, fp4_scales, sbytes) != 0 ||
                write_zeros_at(fdn, fp4_scale_off + sbytes, fp4_aux_off - (fp4_scale_off + sbytes)) != 0 ||
                write_all_at(fdn, fp4_aux_off, fp4_err, ebytes) != 0) {
                perror("write fp4h to new shard");
                return 1;
            }
            uint32_t fp4_crc = 0u;
            fp4_crc = sioq_crc32c(fp4_codes, fp4_wbytes, fp4_crc);
            fp4_crc = sioq_crc32c(fp4_scales, sbytes, fp4_crc);
            fp4_crc = sioq_crc32c(fp4_err, ebytes, fp4_crc);
            free(fp4_codes); free(fp4_scales); free(fp4_err);
            end_pos = fp4_aux_off + ebytes;

            sioq_tensor_desc_t tdf;
            memset(&tdf, 0, sizeof(tdf));
            snprintf(tdf.name, sizeof(tdf.name), "lm_head.fp4h");
            tdf.shard_index = new_shard_idx;
            tdf.tier = (uint32_t)SIOQ_TIER_FP4_HEAD;
            tdf.act_mode = (uint32_t)SIOQ_ACT_BF16;
            tdf.rotation = (uint32_t)SIOQ_ROT_NONE;
            tdf.scale_mode = (uint32_t)SIOQ_SCALE_G32_FP16_FP4HEAD;
            tdf.rate_q4 = 16u;
            tdf.rows = vocab; tdf.cols = hidden; tdf.num_experts = 1u; tdf.split_k_groups = 1u;
            tdf.data_offset = fp4_data_off; tdf.data_bytes = fp4_wbytes;
            tdf.scale_offset = fp4_scale_off; tdf.scale_bytes = sbytes;
            tdf.aux_offset = fp4_aux_off; tdf.aux_bytes = ebytes;
            tdf.payload_crc32 = fp4_crc;
            all_descs[cur_tensors++] = tdf;
        }
        new_shard_end = end_pos;
        close(fdn);
    }

    /* 5. Compute deterministic provenance-independent v0.6.3 weights_sha256 over all tensors */
    uint8_t weights_sha256[32];
    {
        /* Sort indices by tensor name for layout-independent weight identity */
        uint32_t *order = (uint32_t *)malloc((size_t)cur_tensors * sizeof(uint32_t));
        for (uint32_t i = 0u; i < cur_tensors; i++) order[i] = i;
        for (uint32_t i = 0u; i < cur_tensors; i++) {
            for (uint32_t j = i + 1u; j < cur_tensors; j++) {
                if (strncmp(all_descs[order[j]].name, all_descs[order[i]].name, SIOQ_MAX_NAME_LEN) < 0) {
                    uint32_t tmp = order[i]; order[i] = order[j]; order[j] = tmp;
                }
            }
        }
        CC_SHA256_CTX wctx;
        CC_SHA256_Init(&wctx);
        for (uint32_t i = 0u; i < cur_tensors; i++) {
            const sioq_tensor_desc_t *d = &all_descs[order[i]];
            CC_SHA256_Update(&wctx, d->name, (CC_LONG)strnlen(d->name, SIOQ_MAX_NAME_LEN));
            uint32_t meta32[7] = { d->tier, d->rows, d->cols, d->num_experts, d->rate_q4, d->codebook, d->payload_crc32 };
            uint64_t meta64[3] = { d->data_bytes, d->scale_bytes, d->aux_bytes };
            CC_SHA256_Update(&wctx, meta32, (CC_LONG)sizeof(meta32));
            CC_SHA256_Update(&wctx, meta64, (CC_LONG)sizeof(meta64));
        }
        CC_SHA256_Final(weights_sha256, &wctx);
        free(order);
    }

    const uint32_t v6_flags = hdr0.flags |
                              SIOQ_HDR_FLAG_ZERO_ULP |
                              SIOQ_HDR_FLAG_K64_ASC |
                              SIOQ_HDR_FLAG_I8_HEAD |
                              SIOQ_HDR_FLAG_WOA_MXFP8_EXACT |
                              SIOQ_HDR_FLAG_WEIGHTS_SHA256 |
                              ((with_fp4h || has_fp4h) ? SIOQ_HDR_FLAG_FP4_HEAD : 0u);

    /* Append new descriptors to shard 0 */
    if (added_tensors > 0u) {
        uint64_t append_off = hdr0.tensor_table_offset + (uint64_t)old_tensors * sizeof(sioq_tensor_desc_t);
        if (write_all_at(fd0, append_off, &all_descs[old_tensors],
                         (size_t)added_tensors * sizeof(sioq_tensor_desc_t)) != 0) {
            perror("append descriptors");
            return 1;
        }
        /* Write header of new shard */
        char pnew[1024];
        snprintf(pnew, sizeof(pnew), "%s/model-%05u.sioq", dir, new_shard_idx);
        int fdn = open(pnew, O_RDWR);
        if (fdn < 0) { perror("reopen new shard"); return 1; }
        sioq_file_header_t hdrn;
        memset(&hdrn, 0, sizeof(hdrn));
        hdrn.magic = SIOQ_MAGIC_V6;
        hdrn.version_major = SIOQ_VERSION_MAJOR_V6;
        hdrn.version_minor = SIOQ_VERSION_MINOR;
        hdrn.header_bytes = (uint32_t)sizeof(hdrn);
        hdrn.profile = (uint32_t)SIOQ_PROFILE_L0_LOSSLESS;
        hdrn.shard_index = new_shard_idx;
        hdrn.shard_count = new_shards;
        hdrn.tensor_count = 0u;
        hdrn.max_shard_bytes = hdr0.max_shard_bytes;
        hdrn.tensor_table_offset = 0ULL;
        hdrn.payload_offset = SIOQ_PAGE_ALIGN;
        hdrn.payload_bytes = new_shard_end - SIOQ_PAGE_ALIGN;
        hdrn.flags = v6_flags;
        memcpy(hdrn.source_sha256, src_sha256, 32u);
        memcpy(hdrn.weights_sha256, weights_sha256, 32u);
        hdrn.header_crc32 = sioq_crc32c(&hdrn, sizeof(hdrn), 0u);
        if (write_all_at(fdn, 0, &hdrn, sizeof(hdrn)) != 0) { perror("write hdrn"); return 1; }
        close(fdn);
    }
    free(all_descs);

    /* 6. Upgrade headers of shards 0..old_shards-1 to SIOQ v0.6.3 */
    hdr0.magic = SIOQ_MAGIC_V6;
    hdr0.version_major = SIOQ_VERSION_MAJOR_V6;
    hdr0.version_minor = SIOQ_VERSION_MINOR;
    hdr0.shard_count = new_shards;
    hdr0.tensor_count = cur_tensors;
    hdr0.flags |= v6_flags;
    memcpy(hdr0.source_sha256, src_sha256, 32u);
    memcpy(hdr0.weights_sha256, weights_sha256, 32u);
    hdr0.header_crc32 = 0u;
    hdr0.header_crc32 = sioq_crc32c(&hdr0, sizeof(hdr0), 0u);
    if (write_all_at(fd0, 0, &hdr0, sizeof(hdr0)) != 0) { perror("write hdr0"); return 1; }
    close(fd0);

    for (uint32_t s = 1u; s < old_shards; s++) {
        char ps[1024];
        snprintf(ps, sizeof(ps), "%s/model-%05u.sioq", dir, s);
        int fds = open(ps, O_RDWR);
        if (fds < 0) { perror("open shard"); return 1; }
        sioq_file_header_t hdrs;
        if (pread(fds, &hdrs, sizeof(hdrs), 0) != (ssize_t)sizeof(hdrs)) {
            perror("read hdrs"); close(fds); return 1;
        }
        hdrs.magic = SIOQ_MAGIC_V6;
        hdrs.version_major = SIOQ_VERSION_MAJOR_V6;
        hdrs.version_minor = SIOQ_VERSION_MINOR;
        hdrs.shard_count = new_shards;
        hdrs.flags |= v6_flags;
        memcpy(hdrs.source_sha256, src_sha256, 32u);
        memcpy(hdrs.weights_sha256, weights_sha256, 32u);
        hdrs.header_crc32 = 0u;
        hdrs.header_crc32 = sioq_crc32c(&hdrs, sizeof(hdrs), 0u);
        if (write_all_at(fds, 0, &hdrs, sizeof(hdrs)) != 0) {
            perror("write hdrs"); close(fds); return 1;
        }
        close(fds);
    }

    /* 7. Open and verify with libsioq */
    sioq_reader_t *r = NULL;
    sioq_status_t st = sioq_reader_open(dir, &r);
    if (st != SIOQ_OK) {
        fprintf(stderr, "sioq_reader_open failed: %d\n", (int)st);
        return 1;
    }
    const sioq_tensor_desc_t *found = sioq_reader_find_tensor(r, "lm_head.i8h");
    if (!found || found->tier != SIOQ_TIER_I8_HEAD) {
        fprintf(stderr, "lm_head.i8h verification failed!\n");
        sioq_reader_close(r);
        return 1;
    }
    const sioq_tensor_desc_t *found_fp4 = sioq_reader_find_tensor(r, "lm_head.fp4h");
    printf("[v0.6.3] Verified open: version=%u.%u shards=%u tensors=%u flags=0x%x lm_head.i8h=shard%u lm_head.fp4h=%s\n",
           sioq_reader_version_major(r),
           sioq_reader_version_minor(r),
           sioq_reader_shard_count(r),
           sioq_reader_tensor_count(r),
           sioq_reader_flags(r),
           found->shard_index,
           found_fp4 ? "present" : "absent");
    printf("[v0.6.3] weights_sha256=");
    for (size_t i = 0; i < 32u; i++) printf("%02x", weights_sha256[i]);
    printf("\n");
    if (verify_all) {
        printf("[v0.6] Running full CRC32C verify across all %u tensors...\n", sioq_reader_tensor_count(r));
        st = sioq_reader_verify_all(r);
        if (st != SIOQ_OK) {
            fprintf(stderr, "sioq_reader_verify_all FAILED: %d\n", (int)st);
            sioq_reader_close(r);
            return 1;
        }
        printf("[v0.6] Full CRC32C verification PASSED!\n");
    }
    sioq_reader_close(r);
    return 0;
}
